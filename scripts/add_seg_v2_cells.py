"""Append §11 (Stage 1 segmentation v2) to notebooks/stage1_segmentation.ipynb, before §10 (test, run once).

Usage: python make_s11.py <notebook>   (idempotent: an existing §11 is replaced)
"""
import json
import sys

MD, CODE = 'markdown', 'code'
CELLS = []


def cell(kind, text):
    CELLS.append((kind, text.strip('\n')))


cell(MD, r'''
## §11 · Segmentation v2 (Stage 1): phone photos (orientation → page-level words → lines → straight crops)

Segmentation v1 (§4–§9) assumes a clean upright scan: line detector → word detector inside each line crop.
On phone photos the line detector was the bottleneck, and page deskew is unreliable near ±12°.
Segmentation v2 never rotates the page except by quarter turns:

1. **Orientation** (r000/r090/r180/r270): YOLOv8s-cls on 512 px squares (`bornova.preprocess.orient`).
2. **Words on the whole page**: YOLOv8s at imgsz 1280, trained on BN-HTRd train + BanglaWriting train with
   phone-like augmentation (`phone_aug.WORDS`). Very large handwriting: a second pass on a 2× canvas, both
   scales united, duplicate fragments removed (`page_words.detect_words`).
3. **Lines without rotating the page**: mutual nearest left/right neighbours, fragment merge, a second pass in a
   de-skewed coordinate frame, then a robust straight or quadratic fit per line → an angle **per word**, so
   clockwise, anticlockwise and curved lines on the same page are all handled (`layout.layout`).
4. **Straight crops** in reading order, and optionally a clean white page with matras aligned (`layout.compose_page`).

Datasets and weights live on Drive; each cell skips work whose output already exists (`RETRAIN_SEG_V2 = False`).
Everything here is measured on **val** only. Test numbers come once, in §10.
''')

cell(CODE, r'''
# §11.0 setup: needs §0 and §1 (cells [2] and [4]); page_gold comes from §9's source without running §9
import ast, glob, json, math, os, shutil, time, zipfile, warnings
import numpy as np, cv2, pandas as pd, yaml
warnings.filterwarnings("ignore")

DATA, RUNS = f"{FYDP}/03_Data", f"{FYDP}/04_Runs"
BW = "/content/bw/raw/raw"
RETRAIN_SEG_V2 = False
ORIENT_RUN = f"{RUNS}/orient/v8s_cls_512"
PAGEW_RUN = f"{RUNS}/yolo_page_words/v8s_page1280"
SEG_V2_OUT = f"{RUNS}/seg_v2"; os.makedirs(SEG_V2_OUT, exist_ok=True)

if not os.path.exists(BW):
    zipfile.ZipFile(f"{DATA}/BanglaWriting_v1.zip").extractall("/content/bw")
    for inner in ["raw", "converted"]:
        zipfile.ZipFile(f"/content/bw/{inner}.zip").extractall(f"/content/bw/{inner}")
BW_SPLIT = pd.read_csv(f"{DATA}/bw_split.csv", dtype=str)            # writer-disjoint 160/40/60, seed 2026

if "page_gold" not in globals():                                       # defined in §9; take it from the source
    _nb = json.load(open(f"{CODE}/notebooks/stage1_segmentation.ipynb", encoding="utf-8"))
    _src = next("".join(c["source"]) for c in _nb["cells"] if "def page_gold" in "".join(c["source"]))
    for node in ast.parse(_src).body:                                  # only page_gold and crop_by, nothing else
        seg = ast.get_source_segment(_src, node)
        if (isinstance(node, ast.FunctionDef) and node.name == "page_gold") or seg.startswith("crop_by"):
            exec(seg, globals())

from bornova.preprocess import layout as LY, orient as OR, phone_aug as PA
from bornova.preprocess.page_words import detect_words
from bornova.preprocess.page_eval import iou_counts, centre_counts, match_pairs, drop_struck, prf_counts, pair_f1
from bornova.train_progress import progress_callback

def bw_boxes(page_id):
    """BanglaWriting boxes in file order with labels. '*' marks a struck-out word."""
    d = json.load(open(f"{BW}/{page_id}.json", encoding="utf-8"))
    return [([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)], s["label"])
            for s in d["shapes"] for (x1, y1), (x2, y2) in [s["points"]]]

def bw_gold(page_id):
    """(words, struck-out boxes): struck-out words are kept for training but not scored."""
    G = bw_boxes(page_id)
    return [b for b, l in G if "*" not in l], [b for b, l in G if "*" in l]

def val_pages():
    """Stream val pages one at a time (holding all pages in RAM crashed Colab): (dataset, name, page, gold, struck)."""
    for pr in [r for r in rows if r["kind"] == "page" and r["split"] == "val"]:
        page, _, gold = page_gold(pr)
        if gold is not None:
            yield "BN-HTRd", stem(pr["image"]), page, [list(map(float, g)) for g in gold], []
    for p in BW_SPLIT[BW_SPLIT.split == "val"].page_id:
        G, S = bw_gold(p)
        yield "BanglaWriting", p, cv2.imread(f"{BW}/{p}.jpg"), G, S

def train_args(run_dir, fallback):
    """Hyper-parameters of the earlier run (its args.yaml), so a retrain repeats it exactly."""
    f = f"{run_dir}/args.yaml"
    a = yaml.safe_load(open(f)) if os.path.exists(f) else fallback
    keep = ["epochs", "patience", "imgsz", "batch", "optimizer", "lr0", "lrf", "momentum", "weight_decay",
            "warmup_epochs", "cos_lr", "close_mosaic", "mosaic", "mixup", "degrees", "translate", "scale",
            "fliplr", "flipud", "hsv_h", "hsv_s", "hsv_v", "erasing", "auto_augment", "seed", "deterministic",
            "rect", "max_det", "workers", "amp"]
    return a.get("model", fallback["model"]), {k: a[k] for k in keep if k in a}
print("val pages:", sum(1 for r in rows if r["kind"] == "page" and r["split"] == "val"), "BN-HTRd +",
      int((BW_SPLIT.split == "val").sum()), "BanglaWriting")
''')

cell(MD, r'''
### §11.1 Orientation data (`orient_ds_v1.zip`)
Every upright page (BN-HTRd + BanglaWriting, same writer-disjoint splits) → phone-like version (`phone_aug.ORIENT`:
coloured ink, show-through, ±15° skew, table background with perspective, lighting, blur, JPEG; a quarter stay
scan-like) → the four quarter turns → 512 px square without cropping. train 2 versions per page, val/test 1.
One fixed seed per page, so a rebuild is pixel-identical (checked by `tests/test_seg_v2_orient_aug.py`).
''')

cell(CODE, r'''
# §11.1 build or restore the orientation dataset (CPU, ~20 min to build; ~1 min to restore)
OUT_OR = "/content/orient_ds"
ZIP_OR = f"{DATA}/orient_ds_v1.zip"
ROT = {"r000": 0, "r090": 1, "r180": 2, "r270": 3}                    # r090 = page turned 90° clockwise
N_AUG_OR = {"train": 2, "val": 1, "test": 1}

def load_small(p, m=1100):
    im = cv2.imread(p); h, w = im.shape[:2]; s = m / max(h, w)
    return cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else im

if os.path.exists(ZIP_OR) and not RETRAIN_SEG_V2:
    if not os.path.exists(OUT_OR):
        zipfile.ZipFile(ZIP_OR).extractall(OUT_OR)
else:
    pages_or = [(os.path.join(R, r["image"]), r["split"], "bh") for r in rows if r["kind"] == "page"]
    pages_or += [(f"{BW}/{p}.jpg", s, "bw") for p, s in zip(BW_SPLIT.page_id, BW_SPLIT.split)]
    shutil.rmtree(OUT_OR, ignore_errors=True)
    for sp in N_AUG_OR:
        for c in ROT: os.makedirs(f"{OUT_OR}/{sp}/{c}", exist_ok=True)
    others = [p for p, s, _ in pages_or if s == "train"]
    t0 = time.time()
    for k, (p, sp, src) in enumerate(pages_or):
        rng = np.random.RandomState(k)
        im = load_small(p)
        name = f"{src}_{os.path.splitext(os.path.basename(p))[0]}"
        for a in range(N_AUG_OR[sp]):
            other = load_small(others[rng.randint(len(others))], 600)
            base, _ = PA.phone_like(im, None, other, rng, **PA.ORIENT)
            for c, q in ROT.items():
                cv2.imwrite(f"{OUT_OR}/{sp}/{c}/{name}_{a}.jpg", OR.to_square(OR.rotate(base, q)),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
        if (k + 1) % 200 == 0: print(f"{k+1}/{len(pages_or)} pages | {(time.time()-t0)/60:.1f} min")
    shutil.make_archive("/content/orient_ds_v1", "zip", OUT_OR); shutil.copy("/content/orient_ds_v1.zip", ZIP_OR)
for sp in N_AUG_OR:
    print(sp, {c: len(os.listdir(f"{OUT_OR}/{sp}/{c}")) for c in ROT})      # expect train 1612, val 114, test 126 per class
''')

cell(MD, r'''
### §11.2 Orientation classifier (YOLOv8s-cls, 512 px)
29 Nov run: best epoch 5, 39 min on T4. val 456/456, test 503/504 (one r270 read as r090; test was looked at once).
''')

cell(CODE, r'''
# §11.2 train (skipped when weights exist) and check on val
ORIENT_W = f"{ORIENT_RUN}/weights/best.pt"
if RETRAIN_SEG_V2 or not os.path.exists(ORIENT_W):
    from ultralytics import YOLO
    base, hp = train_args(ORIENT_RUN, dict(model="yolov8s-cls.pt", epochs=30, patience=10, imgsz=512, batch=64, seed=0))
    m = YOLO(base); m.add_callback("on_fit_epoch_end", progress_callback("metrics/accuracy_top1"))
    m.train(data=OUT_OR, project=f"{RUNS}/orient", name="v8s_cls_512_rerun", exist_ok=False, **hp)
    ORIENT_W = f"{RUNS}/orient/v8s_cls_512_rerun/weights/best.pt"
clf = OR.OrientationClassifier(ORIENT_W)
ok = n = 0
for c, q in ROT.items():
    for f in sorted(glob.glob(f"{OUT_OR}/val/{c}/*.jpg")):
        n += 1; ok += clf.predict(cv2.imread(f))[0] == q
print(f"orientation val accuracy: {ok}/{n} = {ok/n:.3f}")
''')

cell(MD, r'''
### §11.3 Page-level word data (`page_words_v1.zip`)
train: BN-HTRd train pages (word boxes moved from line crops to the page, `page_gold`) + BanglaWriting train
(struck-out words kept as boxes), each page as 1 near-clean (±2°) + 2 phone-like versions (`phone_aug.WORDS`, ±8°);
boxes move with the same transforms. val: the real val pages, untouched. Long side ≤ 1600 px.
Pages are streamed from disk (keeping all ~640 full pages in RAM crashed the session).
''')

cell(CODE, r'''
# §11.3 build or restore the page-level word dataset (CPU, ~30 min to build)
OUT_PW = "/content/pw_ds"
ZIP_PW = f"{DATA}/page_words_v1.zip"
N_AUG_PW = {"train": 3, "val": 1}

def page_refs(split):
    """(name, loader) for every usable page, in the order of the 29 Nov build: BN-HTRd first, then BanglaWriting."""
    refs = []                                    # (name, image path, gold-box loader)
    for pr in [r for r in rows if r["kind"] == "page" and r["split"] == split]:
        if page_gold(pr)[2] is not None:
            refs.append(("bh_" + stem(pr["image"]), f"{R}/{pr['image']}", lambda pr=pr: page_gold(pr)[2]))
    for p in BW_SPLIT[BW_SPLIT.split == split].page_id:          # all boxes, struck-out ones too
        refs.append(("bw_" + p, f"{BW}/{p}.jpg", lambda p=p: [b for b, _ in bw_boxes(p)]))
    return refs

def save_yolo(im, boxes, sp, name):
    H, W = im.shape[:2]
    cv2.imwrite(f"{OUT_PW}/{sp}/images/{name}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    open(f"{OUT_PW}/{sp}/labels/{name}.txt", "w").write("".join(l + "\n" for l in PA.yolo_lines(boxes, W, H)))

if os.path.exists(ZIP_PW) and not RETRAIN_SEG_V2:
    if not os.path.exists(OUT_PW):
        zipfile.ZipFile(ZIP_PW).extractall(OUT_PW)
else:
    shutil.rmtree(OUT_PW, ignore_errors=True)
    for sp in N_AUG_PW:
        for d in ["images", "labels"]: os.makedirs(f"{OUT_PW}/{sp}/{d}", exist_ok=True)
    t0 = time.time()
    for sp in N_AUG_PW:
        refs = page_refs(sp); nb = 0
        for k, (name, path, load) in enumerate(refs):
            rng = np.random.RandomState(10_000 + k if sp == "val" else k)
            page, gold = cv2.imread(path), [list(map(float, g)) for g in load()]
            page, gold = PA.shrink(page, gold, 1600)
            if sp == "val":
                save_yolo(page, gold, sp, name); nb += len(gold); continue
            for a in range(N_AUG_PW[sp]):
                other = cv2.imread(refs[rng.randint(len(refs))][1])      # full-size page for show-through
                im, bx = PA.phone_like(page, gold, other, rng, clean=(a == 0), **PA.WORDS)
                save_yolo(im, bx, sp, f"{name}_{a}"); nb += len(bx)
            if (k + 1) % 200 == 0: print(f"  {sp} {k+1}/{len(refs)} | {(time.time()-t0)/60:.1f} min")
        print(sp, len(refs), "pages,", nb, "boxes")
    shutil.make_archive("/content/page_words_v1", "zip", OUT_PW); shutil.copy("/content/page_words_v1.zip", ZIP_PW)
open(f"{OUT_PW}/data.yaml", "w").write(f"path: {OUT_PW}\ntrain: train/images\nval: val/images\nnames:\n  0: word\n")
print({sp: len(os.listdir(f"{OUT_PW}/{sp}/images")) for sp in N_AUG_PW})   # expect train 2403, val 112
''')

cell(MD, r'''
### §11.4 Page-level word detector (YOLOv8s, imgsz 1280)
29 Nov run: val mAP50 0.953, P 0.937, R 0.939; best epoch 32, early stop at 47, 1.95 h on T4.
''')

cell(CODE, r'''
# §11.4 train (skipped when weights exist)
from ultralytics import YOLO
PAGEW_W = f"{PAGEW_RUN}/weights/best.pt"
if RETRAIN_SEG_V2 or not os.path.exists(PAGEW_W):
    base, hp = train_args(PAGEW_RUN, dict(model="yolov8s.pt", epochs=60, patience=15, imgsz=1280, batch=8, seed=0))
    m = YOLO(base); m.add_callback("on_fit_epoch_end", progress_callback())
    m.train(data=f"{OUT_PW}/data.yaml", project=f"{RUNS}/yolo_page_words", name="v8s_page1280_rerun", exist_ok=False, **hp)
    PAGEW_W = f"{RUNS}/yolo_page_words/v8s_page1280_rerun/weights/best.pt"
page_det = YOLO(PAGEW_W)
print("page detector:", PAGEW_W)
''')

cell(MD, r'''
### §11.5 Segmentation v1 vs segmentation v2 on the same 112 val pages, and the confidence threshold
Segmentation v1 = §9 pipeline (line detector → words in line crops). Struck-out BanglaWriting words (`*`) are not
scored, and predictions centred on them are ignored. The threshold is chosen once over all val pages.
Caveat: the segmentation v2 detector was trained on BanglaWriting train pages (other writers); segmentation v1 never saw BanglaWriting.
''')

cell(CODE, r'''
# §11.5 (GPU ~10 min)
from bornova.preprocess.yolo_lines import YoloLineDetector
from bornova.preprocess.yolo_words import YoloWordDetector, segment_page
line_det_v1 = YoloLineDetector(f"{RUNS}/yolo_lines/v8s_e60/weights/best.pt", imgsz=1024)
word_det_v1 = YoloWordDetector(f"{RUNS}/yolo_words/v8s_pack8_e60/weights/best.pt", imgsz=1024, conf=0.35, min_ar=18)

CONFS = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
recs, t0 = [], time.time()
for k, (ds, name, page, G, struck) in enumerate(val_pages()):
    ts = time.time(); old = drop_struck([list(map(float, w["box"])) for w in segment_page(page, line_det_v1, word_det_v1)], struck)
    t_old = time.time() - ts
    ts = time.time(); r = page_det.predict(page, imgsz=1280, conf=min(CONFS), max_det=1000, verbose=False)[0]
    t_new = time.time() - ts
    B, Sc = r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy()
    rec = {"ds": ds, "page": name, "t_old": t_old, "t_new": t_new,
           "old_iou": iou_counts(old, G), "old_c": centre_counts(old, G)}
    for c in CONFS:
        P = drop_struck([b for b, s in zip(B, Sc) if s >= c], struck)
        rec[f"new{c}_iou"], rec[f"new{c}_c"] = iou_counts(P, G), centre_counts(P, G)
    recs.append(rec)
    if (k + 1) % 40 == 0: print(f"{k+1} pages | {(time.time()-t0)/60:.1f} min")

D5 = pd.DataFrame(recs)
tot5 = lambda df, col: np.sum(np.stack(df[col].values), axis=0)
CONF_SEG_V2 = max(CONFS, key=lambda c: prf_counts(tot5(D5, f"new{c}_iou"))[2])
print(f"\nconf chosen on val: {CONF_SEG_V2}")
S5 = {}
for ds in ["BN-HTRd", "BanglaWriting", "all"]:
    df = D5 if ds == "all" else D5[D5.ds == ds]
    for meth, col in [("seg v1", "old"), ("seg v2", f"new{CONF_SEG_V2}")]:
        p, r_, f_ = prf_counts(tot5(df, f"{col}_iou")); fc = prf_counts(tot5(df, f"{col}_c"))[2]
        S5[f"{ds}/{meth}"] = dict(P=round(p, 3), R=round(r_, 3), F1_iou50=round(f_, 3), F1_centre=round(fc, 3))
        print(f"{ds:14s} {len(df):4d} pages | {meth:6s} | IoU P {p:.3f} R {r_:.3f} F1 {f_:.3f} | centre F1 {fc:.3f}")
print(f"seconds per page: seg v1 {D5.t_old.mean():.2f}, seg v2 {D5.t_new.mean():.2f}")
json.dump({"conf": CONF_SEG_V2, "summary": S5, "sec_seg_v1": D5.t_old.mean(), "sec_seg_v2": D5.t_new.mean()},
          open(f"{SEG_V2_OUT}/s11_5_seg_v1_vs_seg_v2.json", "w"), indent=2)
''')

cell(MD, r'''
### §11.6 Clean-up rules, one at a time (val)
Rules tried for junk boxes: duplicate fragments inside a larger box (`contain`), nearly empty boxes (`min_ink`),
short boxes touching the border (`edge`), and two-scale detection for very large writing (`big`).
29 Nov finding: `min_ink` deleted real punctuation in BanglaWriting (recall 0.966 → 0.920), `edge` also hurt a little;
`contain` with a minimum fragment size (≥ 0.15 of the larger box) and the two-scale union are kept —
these are the `detect_words` defaults.
''')

cell(CODE, r'''
# §11.6 ablation (GPU ~15 min)
NONE = dict(contain=None, min_ink=None, edge=None)
V6 = {"none":                 dict(NONE, big=9.9),
      "fragments only":       dict(NONE, contain=0.6, big=9.9),
      "empty only":           dict(NONE, min_ink=0.03, big=9.9),
      "border only":          dict(NONE, edge=0.01, big=9.9),
      "two scales":           dict(NONE, big=0.10),
      "two scales+fragments": dict(big=0.10)}                          # = detect_words defaults
cnt6 = {(ds, v): np.zeros(3) for ds in ["BN-HTRd", "BanglaWriting"] for v in V6}
cnt6c = {k: np.zeros(3) for k in cnt6}; zoomed6 = dict.fromkeys(V6, 0)
for k, (ds, name, page, G, struck) in enumerate(val_pages()):
    for v, kw in V6.items():
        P, info = detect_words(page_det, page, conf=CONF_SEG_V2, **kw); zoomed6[v] += info["zoomed"]
        P = drop_struck(P.tolist(), struck)
        cnt6[(ds, v)] += iou_counts(P, G); cnt6c[(ds, v)] += centre_counts(P, G)
    if (k + 1) % 40 == 0: print(f"{k+1} pages")
S6 = {}
for ds in ["BN-HTRd", "BanglaWriting"]:
    for v in V6:
        p, r_, f_ = prf_counts(cnt6[(ds, v)]); fc = prf_counts(cnt6c[(ds, v)])[2]
        S6[f"{ds}/{v}"] = dict(P=round(p, 3), R=round(r_, 3), F1_iou50=round(f_, 3), F1_centre=round(fc, 3))
        print(f"{ds:14s} {v:22s} | IoU P {p:.3f} R {r_:.3f} F1 {f_:.3f} | centre F1 {fc:.3f}")
print("pages where the second scale ran:", {v: z for v, z in zoomed6.items() if z})
json.dump(S6, open(f"{SEG_V2_OUT}/s11_6_cleanup_ablation.json", "w"), indent=2)
''')

cell(MD, r'''
### §11.7 Lines, reading order and angles (BN-HTRd val)
Gold reading order comes from the line crops: word *i* of line *l*. Score = F1 of neighbouring word pairs
(a pair is right when both words are in the same predicted line, next to each other, in the right order), plus the
share of pages whose line order is fully right. Measured with gold boxes (the layout step alone) and with the
detector's boxes, on straight pages, pages turned ±5° and ±10° (random sign per page) and a wave warp.
''')

cell(CODE, r'''
# §11.7 (GPU ~10 min)
from bornova.preprocess.robust import rot, rot_boxes, corrupt

def page_gold_lines(pr):
    """Page, gold word boxes, gold line index and position in line (from the line crops)."""
    page = cv2.imread(f"{R}/{pr['image']}"); H, W = page.shape[:2]
    lines = read_yolo(f"{R}/{pr['label']}", W, H)
    ps = stem(pr["image"]).rstrip("-")
    ks = sorted([s for s in crop_by if s.rsplit("_", 1)[0] == ps], key=lambda s: int(s.rsplit("_", 1)[1]))
    if len(ks) != len(lines): return None
    for order in (lines, sorted(lines, key=lambda b: (b[1] + b[3]) / 2)):
        gold, gli, ok = [], [], True
        for li, (lb, s) in enumerate(zip(order, ks)):
            cr = crop_by[s]; cw, ch = cv2.imread(f"{R}/{cr['image']}").shape[1::-1]
            bw_, bh_ = lb[2] - lb[0], lb[3] - lb[1]
            if bw_ <= 0 or bh_ <= 0 or abs(math.log((cw / ch) / (bw_ / bh_))) > 0.08: ok = False; break
            sx, sy = bw_ / cw, bh_ / ch
            ws = [(lb[0] + a * sx, lb[1] + b * sy, lb[0] + c * sx, lb[1] + d * sy)
                  for a, b, c, d in read_yolo(f"{R}/{cr['label']}", cw, ch)]
            gold += ws; gli += [li] * len(ws)
        if ok:
            G, gl = np.array(gold, float), np.array(gli)
            pos = np.zeros(len(G), int)
            for l in set(gli):
                idx = np.where(gl == l)[0]; pos[idx[np.argsort((G[idx, 0] + G[idx, 2]) / 2)]] = np.arange(len(idx))
            return page, G, gl, pos
    return None

def distort(cond, page, G, rng):
    if cond == "straight": return page, G
    if cond.startswith("skew"):
        deg = float(cond.split()[1]) * (1 if rng.random() < 0.5 else -1)
        img, M = rot(page, deg); return img, np.array(rot_boxes(G, M, img.shape[1], img.shape[0]), float)
    img, g = corrupt("warp", page, [tuple(b) for b in G], rng); return img, np.array(g, float)

CONDS7 = ["straight", "skew 5", "skew 10", "warp"]
acc7 = {c: {"gold": np.zeros(3), "det": np.zeros(3), "order": [0, 0]} for c in CONDS7}
example7 = None
val_bh = [r for r in rows if r["kind"] == "page" and r["split"] == "val"]
for k, pr in enumerate(val_bh):
    res = page_gold_lines(pr)
    if res is None: continue
    page, G0, gl, pos = res
    for ci, cond in enumerate(CONDS7):
        img, G = distort(cond, page, G0, np.random.default_rng(1000 * k + ci))
        L = LY.layout(G)
        s = pair_f1([o["idx"] for o in L], gl, pos); acc7[cond]["gold"] += [s["tp"], s["pred"], s["gold"]]
        firsts = [np.median(gl[o["idx"]]) for o in L if len(o["idx"]) > 1]
        acc7[cond]["order"][0] += int(firsts == sorted(firsts)); acc7[cond]["order"][1] += 1
        P = page_det.predict(img, imgsz=1280, conf=0.35, max_det=1000, verbose=False)[0].boxes.xyxy.cpu().numpy()
        Ld = LY.layout(P); m = match_pairs(P.tolist(), G.tolist())
        s = pair_f1([[m[i] for i in o["idx"] if i in m] for o in Ld], gl, pos)
        acc7[cond]["det"] += [s["tp"], s["pred"], s["gold"]]
        if cond == "warp" and example7 is None: example7 = (img, P, Ld)
pf1 = lambda t: 2 * t[0] / max(t[1] + t[2], 1)
S7 = {c: dict(gold_boxes=round(pf1(a["gold"]), 3), detector_boxes=round(pf1(a["det"]), 3),
              line_order=f'{a["order"][0]}/{a["order"][1]}') for c, a in acc7.items()}
print(f'{"condition":10s} | {"gold boxes":>10s} | {"detector boxes":>14s} | line order')
for c, v in S7.items(): print(f'{c:10s} | {v["gold_boxes"]:10.3f} | {v["detector_boxes"]:14.3f} | {v["line_order"]}')
json.dump(S7, open(f"{SEG_V2_OUT}/s11_7_layout.json", "w"), indent=2)

import matplotlib.pyplot as plt, matplotlib.patches as mpatches
img, P, Ld = example7; cols = plt.cm.tab10(np.linspace(0, 1, 10))
fig, axs = plt.subplots(1, 2, figsize=(20, 12)); axs[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
for li, o in enumerate(Ld):
    for q in o["idx"]:
        x1, y1, x2, y2 = P[q]; axs[0].add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=cols[li % 10], lw=1.5))
axs[1].imshow(LY.compose_page(LY.word_crops(img, P, Ld)), cmap="gray")
for a, t in zip(axs, ["detector + lines (one colour per line)", "straightened words on a clean page"]): a.set_title(t); a.axis("off")
plt.tight_layout(); plt.show()
''')

cell(MD, r'''
### §11.8 Own phone photos (optional, not a score)
Full segmentation v2 pipeline (`PhonePagePipeline`) on uploaded photos. Photos of people's handwriting need their
consent and no personal information; they are not saved anywhere by this cell.
''')

cell(CODE, r'''
# §11.8
RUN_PHOTOS = False
if RUN_PHOTOS:
    from google.colab import files
    import matplotlib.pyplot as plt, matplotlib.patches as mpatches
    from bornova.preprocess.seg_v2_pipeline import PhonePagePipeline
    cols = plt.cm.tab10(np.linspace(0, 1, 10))
    pipe = PhonePagePipeline(ORIENT_W, PAGEW_W, conf=globals().get("CONF_SEG_V2", 0.35))
    up = files.upload()
    fig, axs = plt.subplots(2, len(up), figsize=(5 * len(up), 10), squeeze=False)
    for j, (name, data) in enumerate(up.items()):
        out = pipe(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR))
        print(f"{name}: {out['orientation']} ({out['orientation_conf']:.2f}) | words {len(out['boxes'])} | "
              f"lines {len(out['lines'])} | two scales {out['zoomed']}")
        axs[0, j].imshow(cv2.cvtColor(out["page"], cv2.COLOR_BGR2RGB))
        for li, o in enumerate(out["lines"]):
            for q in o["idx"]:
                x1, y1, x2, y2 = out["boxes"][q]
                axs[0, j].add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=cols[li % 10], lw=1.5))
        if out["clean"] is not None: axs[1, j].imshow(out["clean"], cmap="gray")
        for a in axs[:, j]: a.axis("off")
    plt.tight_layout(); plt.show()
''')


def to_cell(kind, text):
    lines = text.split('\n')
    src = [l + '\n' for l in lines[:-1]] + [lines[-1]]
    c = {'cell_type': kind, 'metadata': {}, 'source': src}
    if kind == CODE:
        c.update(execution_count=None, outputs=[])
    return c


def main(path):
    nb = json.load(open(path, encoding='utf-8'))
    cells = [c for c in nb['cells'] if not ''.join(c['source']).lstrip().startswith(('## §11', '# §11', '### §11'))]
    at = next(i for i, c in enumerate(cells) if ''.join(c['source']).startswith('## §10'))
    nb['cells'] = cells[:at] + [to_cell(k, t) for k, t in CELLS] + cells[at:]
    json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'{path}: {len(nb["cells"])} cells, §11 = cells {at}..{at + len(CELLS) - 1}')


if __name__ == '__main__':
    main(sys.argv[1])
