# PW2-৩: দ্বিতীয় দফার detector-এর মূল্যায়ন (val only; T4, ~১৫–২০ মিনিট)
#  ক) প্রতিটা epoch-কে val-এ শব্দের IoU F1 দিয়ে মাপা → সেরা epoch আর conf বাছাই (ultralytics-এর দুই-ক্লাস গড় নয়)
#  খ) পুরনো (প্রথম দফা) বনাম নতুন, পুরো pipeline (detect_words), নতুন নিয়মে:
#     মোট F1, যতিচিহ্ন নিজের বাক্স পেল কিনা, পুরো কাটা শব্দে বাক্স পড়ল কিনা, শব্দের চিহ্ন বাক্সের বাইরে থাকল কিনা
#  গ) কঠিন val: val পাতায় মার্জিন / রুল / নিচে দাগ / কাটা দাগ এঁকে ফোনের ছবির মতো করে (seed আলাদা)
# নিয়ম: BanglaWriting-এ শুধু "*" = পুরো কাটা শব্দ (গোনা হয় না, এর ওপর বসা বাক্সও না); "রপ্তানি*" = শব্দ (গোনা হয়)
import os, json, glob, time, inspect
import numpy as np, cv2, pandas as pd
from IPython import get_ipython

# ---------- ০) প্রস্তুতি: মূল notebook-এর সেল [২], [৪], §11.0 ----------
NB_PATH = "/content/Bornova-Ai/notebooks/stage1_segmentation.ipynb"
if not os.path.exists(NB_PATH):
    from google.colab import drive, userdata
    import subprocess
    drive.mount("/content/drive")
    _A = f"https://{userdata.get('GITHUB_TOKEN')}@github.com/shahariyar987/Bornova-Ai.git"
    subprocess.run(["git", "clone", "-q", _A, "/content/Bornova-Ai"], check=True)
    subprocess.run(["git", "-C", "/content/Bornova-Ai", "remote", "set-url", "origin",
                    "https://github.com/shahariyar987/Bornova-Ai.git"], check=True)
import json as _j
_cells = _j.load(open(NB_PATH, encoding="utf-8"))["cells"]
_src = lambda start: next("".join(c["source"]) for c in _cells if "".join(c["source"]).startswith(start))
if "rows" not in globals():
    for start in ["import os, sys, subprocess, zipfile", "import csv, glob, json, math"]:
        assert get_ipython().run_cell(_src(start)).success, f"error in the cell starting {start!r}"
assert get_ipython().run_cell(_src("# §11.0 setup")).success, "error in §11.0"
import importlib
import bornova.preprocess.page_words as _pw, bornova.preprocess.page_eval as _pe
importlib.reload(_pw); importlib.reload(_pe)
assert hasattr(_pe, "cut_marks") and "word_class" in inspect.signature(_pw.detect_words).parameters, \
    "repo-তে দ্বিতীয় দফার কোড নেই: আগে rubayet/seg-v2-detector-round2 PR merge করো, তারপর Runtime → Restart session করে আবার চালাও"
from bornova.preprocess.page_words import detect_words
from bornova.preprocess.page_eval import (iou_counts, centre_counts, drop_struck, prf_counts, is_punct,
                                          punct_found, struck_hits, cut_marks)
from bornova.preprocess import hard_aug as HA, phone_aug as PA
import torch
from ultralytics import YOLO
assert torch.cuda.is_available(), "GPU নেই: Runtime → Change runtime type → T4 GPU"

OLD_W = f"{RUNS}/yolo_page_words/v8s_page1280/weights/best.pt"
NEW_DIR = f"{RUNS}/yolo_page_words/v8s_page1280_hard/weights"
OUT_DIR = f"{RUNS}/seg_v2/round2"; os.makedirs(OUT_DIR, exist_ok=True)
CONFS = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]

# ---------- ১) val পাতা একবার পড়ে PNG-তে রাখা (RAM বাঁচাতে), নতুন নিয়মে gold ----------
CACHE = "/content/val_pages"; os.makedirs(CACHE, exist_ok=True)
VAL = []                                    # (ds, name, words, struck, punct)
t0 = time.time()
for pr in [r for r in rows if r["kind"] == "page" and r["split"] == "val"]:
    page, _, gold = page_gold(pr)
    if gold is None: continue
    name = "bh_" + stem(pr["image"])
    if not os.path.exists(f"{CACHE}/{name}.png"): cv2.imwrite(f"{CACHE}/{name}.png", page)
    VAL.append(("BN-HTRd", name, [list(map(float, g)) for g in gold], [], []))
for p in BW_SPLIT[BW_SPLIT.split == "val"].page_id:
    G = bw_boxes(p)
    name = "bw_" + p
    if not os.path.exists(f"{CACHE}/{name}.png"): cv2.imwrite(f"{CACHE}/{name}.png", cv2.imread(f"{BW}/{p}.jpg"))
    words = [list(map(float, b)) for b, l in G if l.replace("*", "").strip() != ""]
    struck = [list(map(float, b)) for b, l in G if l.replace("*", "").strip() == ""]
    punct = [list(map(float, b)) for b, l in G if is_punct(l)]
    VAL.append(("BanglaWriting", name, words, struck, punct))
load = lambda name: cv2.imread(f"{CACHE}/{name}.png")
print(f"val: {sum(v[0]=='BN-HTRd' for v in VAL)} BN-HTRd + {sum(v[0]=='BanglaWriting' for v in VAL)} BanglaWriting পাতা | "
      f"শব্দ {sum(len(v[2]) for v in VAL):,} | পুরো কাটা {sum(len(v[3]) for v in VAL)} | যতিচিহ্ন (BW) {sum(len(v[4]) for v in VAL)} | "
      f"{(time.time()-t0)/60:.1f} মিনিট")

def iou_matrix(P, G):
    P, G = np.asarray(P, float).reshape(-1, 4), np.asarray(G, float).reshape(-1, 4)
    ix = np.clip(np.minimum(P[:, None, 2], G[None, :, 2]) - np.maximum(P[:, None, 0], G[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(P[:, None, 3], G[None, :, 3]) - np.maximum(P[:, None, 1], G[None, :, 1]), 0, None)
    inter = ix * iy
    ap = (P[:, 2] - P[:, 0]) * (P[:, 3] - P[:, 1]); ag = (G[:, 2] - G[:, 0]) * (G[:, 3] - G[:, 1])
    return inter / np.maximum(ap[:, None] + ag[None, :] - inter, 1e-9)

def fast_counts(M, keep, thr=0.5):
    """iou_counts-এর মতোই এক-এক মিল (বড় IoU আগে), শুধু দ্রুত: M = IoU (pred × gold), keep = কোন pred রাখা।"""
    M = M[keep]
    a, b = np.where(M >= thr)
    order = np.argsort(-M[a, b], kind="stable")
    up, ug, tp = set(), set(), 0
    for k in order:
        if a[k] not in up and b[k] not in ug:
            up.add(a[k]); ug.add(b[k]); tp += 1
    return np.array([tp, M.shape[0] - tp, M.shape[1] - tp])

def centred_on(P, S):
    P = np.asarray(P, float).reshape(-1, 4)
    if not len(S): return np.zeros(len(P), bool)
    S = np.asarray(S, float).reshape(-1, 4)
    cx, cy = (P[:, 0] + P[:, 2]) / 2, (P[:, 1] + P[:, 3]) / 2
    return ((cx[:, None] >= S[None, :, 0]) & (cx[:, None] <= S[None, :, 2]) &
            (cy[:, None] >= S[None, :, 1]) & (cy[:, None] <= S[None, :, 3])).any(1)

# ---------- ২) ক) প্রতিটা epoch, কাঁচা detector (conf ০.১৫ থেকে), শব্দের IoU F1 ----------
EP = sorted(glob.glob(f"{NEW_DIR}/epoch*.pt"), key=lambda f: int(os.path.basename(f)[5:-3]))
# ultralytics epochN.pt-এ N শূন্য থেকে গোনে: epoch0.pt = training-এর ১ নম্বর epoch
MODELS = {"round 1": (OLD_W, None)}
MODELS.update({f"epoch {int(os.path.basename(f)[5:-3]) + 1}": (f, 0) for f in EP})
print(f"মডেল: {len(MODELS)} (পুরনো ১ + নতুনের {len(EP)} epoch)")
loaded = {k: YOLO(w) for k, (w, _) in MODELS.items()}

cnt = {(k, c): np.zeros(3) for k in MODELS for c in CONFS}
t0 = time.time()
for i, (ds, name, G, S, _) in enumerate(VAL):
    page = load(name)
    for k, (w, wc) in MODELS.items():
        kw = {"agnostic_nms": True} if wc is not None else {}
        r = loaded[k].predict(page, imgsz=1280, conf=min(CONFS), max_det=1000, verbose=False, **kw)[0]
        P = r.boxes.xyxy.cpu().numpy(); sc = r.boxes.conf.cpu().numpy()
        if wc is not None:
            m = r.boxes.cls.cpu().numpy() == wc; P, sc = P[m], sc[m]
        ok = ~centred_on(P, S)                       # পুরো কাটা শব্দের ওপর বসা বাক্স গোনা হয় না
        M = iou_matrix(P, G)
        for c in CONFS:
            cnt[(k, c)] += fast_counts(M, ok & (sc >= c))
    if (i + 1) % 28 == 0: print(f"  {i+1}/{len(VAL)} পাতা | {(time.time()-t0)/60:.1f} মিনিট")

rows_sel = []
for k in MODELS:
    best_c = max(CONFS, key=lambda c: prf_counts(cnt[(k, c)])[2])
    p, r_, f = prf_counts(cnt[(k, best_c)])
    rows_sel.append(dict(model=k, conf=best_c, P=round(p, 4), R=round(r_, 4), F1=round(f, 4)))
SEL = pd.DataFrame(rows_sel)
SEL.to_csv(f"{OUT_DIR}/epoch_selection.csv", index=False)
new_only = SEL[SEL.model != "round 1"]
best = new_only.loc[new_only.F1.idxmax()]
old = SEL[SEL.model == "round 1"].iloc[0]
print("\nনতুনের প্রতিটা epoch (val, শব্দের IoU F1, সেরা conf-এ):")
print(new_only.to_string(index=False))
print(f"\nপুরনো (round 1): F1 {old.F1:.4f} (conf {old.conf})")
print(f"বাছাই: {best.model}, conf {best.conf}, F1 {best.F1:.4f}  (ultralytics বেছেছিল epoch 25)")
CHOSEN_W, CONF_NEW, CONF_OLD = MODELS[best.model][0], float(best.conf), float(old.conf)
import shutil; shutil.copy(CHOSEN_W, f"{NEW_DIR}/chosen.pt")
del loaded; torch.cuda.empty_cache()

# ---------- ৩) খ) পুরো pipeline: পুরনো বনাম বাছাই করা নতুন ----------
DETS = {"round 1": (YOLO(OLD_W), None, CONF_OLD), "round 2": (YOLO(CHOSEN_W), 0, CONF_NEW)}
def zero(): return {k: np.zeros(n, int) for k, n in [("iou", 3), ("c", 3), ("punct", 2), ("struck", 2), ("cut", 4)]}
R2 = {(d, ds): zero() for d in DETS for ds in ["BN-HTRd", "BanglaWriting"]}
t0 = time.time()
for i, (ds, name, G, S, PU) in enumerate(VAL):
    page = load(name); gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    for d, (m, wc, cf) in DETS.items():
        P, _ = detect_words(m, page, conf=cf, word_class=wc)
        P = P.tolist(); Pk = drop_struck(P, S)
        z = R2[(d, ds)]
        z["iou"] += iou_counts(Pk, G); z["c"] += centre_counts(Pk, G)
        z["punct"] += punct_found(Pk, PU); z["struck"] += struck_hits(P, S); z["cut"] += cut_marks(gray, Pk, G)
    if (i + 1) % 28 == 0: print(f"  {i+1}/{len(VAL)} পাতা | {(time.time()-t0)/60:.1f} মিনিট")

def table(R, dsets, title):
    print(f"\n{title}")
    print(f'{"ডেটা":14s} {"detector":8s} | {"IoU P":>6s} {"R":>6s} {"F1":>6s} | {"কেন্দ্র F1":>9s} | {"যতিচিহ্ন":>12s} | '
          f'{"কাটা শব্দে বাক্স":>15s} | {"চিহ্ন বাইরে: উপর / নিচ / পাশ":>28s}')
    out = {}
    for ds in dsets:
        for d in DETS:
            z = R[(d, ds)]; p, r_, f = prf_counts(z["iou"]); fc = prf_counts(z["c"])[2]
            pu = f'{z["punct"][0]}/{z["punct"][1]}' if z["punct"][1] else "–"
            st = f'{z["struck"][0]}/{z["struck"][1]}' if z["struck"][1] else "–"
            n = max(z["cut"][0], 1); cut = f'{z["cut"][1]/n:.1%} / {z["cut"][2]/n:.1%} / {z["cut"][3]/n:.1%}'
            print(f"{ds:14s} {d:8s} | {p:6.3f} {r_:6.3f} {f:6.3f} | {fc:9.3f} | {pu:>12s} | {st:>15s} | {cut:>28s}")
            out[f"{ds}/{d}"] = dict(P=p, R=r_, F1=f, F1_centre=fc, punct=z["punct"].tolist(), struck=z["struck"].tolist(),
                                    cut_pairs=int(z["cut"][0]), cut_top=int(z["cut"][1]), cut_bottom=int(z["cut"][2]), cut_side=int(z["cut"][3]))
    return out
S_REAL = table(R2, ["BN-HTRd", "BanglaWriting"], "আসল val পাতা (পুরো pipeline: দুই মাপ + টুকরো বাদ)")

# ---------- ৪) গ) কঠিন val: আঁকা মার্জিন, রুল, নিচে দাগ, কাটা দাগ + ফোনের ছবি (training-এর seed থেকে আলাদা) ----------
R3 = {(d, ds): zero() for d in DETS for ds in ["BN-HTRd", "BanglaWriting"]}
junk = {d: 0 for d in DETS}
t0 = time.time()
for i, (ds, name, G, S, PU) in enumerate(VAL):
    rng = np.random.RandomState(70_000 + i)
    page = load(name)
    boxes, cls = G + S, [0] * len(G) + [1] * len(S)
    page, boxes = PA.shrink(page, boxes, 1600)
    im, b, c = HA.add_hard(page, boxes, cls, rng, p_strike=0.5, p_ruled=0.5, p_margin=0.6, p_under=0.4)
    other = PA.shrink(load(VAL[(i + 7) % len(VAL)][1]), [], 1600)[0]
    im, b, c = HA.phone_like_cls(im, b, c, other, rng, **PA.WORDS)
    Gh = [x for x, k in zip(b, c) if k == 0]; Sh = [x for x, k in zip(b, c) if k == 1]
    for d, (m, wc, cf) in DETS.items():
        P, _ = detect_words(m, im, conf=cf, word_class=wc)
        P = P.tolist(); Pk = drop_struck(P, Sh)
        z = R3[(d, ds)]
        cts = iou_counts(Pk, Gh); z["iou"] += cts; z["c"] += centre_counts(Pk, Gh)
        z["struck"] += struck_hits(P, Sh)
        junk[d] += int(sum(1 for p in Pk if not any(
            min(p[2], g[2]) > max(p[0], g[0]) and min(p[3], g[3]) > max(p[1], g[1]) for g in Gh)))   # কোনো শব্দ ছোঁয় না
    if (i + 1) % 28 == 0: print(f"  {i+1}/{len(VAL)} পাতা | {(time.time()-t0)/60:.1f} মিনিট")
S_HARD = table(R3, ["BN-HTRd", "BanglaWriting"], "কঠিন val (আঁকা মার্জিন / রুল / দাগ / কাটা + ফোনের ছবি)")
print(f"কোনো শব্দ ছোঁয় না এমন বাক্স (জঞ্জাল), {len(VAL)} পাতায় মোট:", junk)

json.dump(dict(rule="BanglaWriting: only '*' is struck (not scored); 'word*' is a word", confs=CONFS,
               chosen=dict(model=best.model, weights=CHOSEN_W, conf=CONF_NEW, F1_raw=float(best.F1)),
               round1=dict(conf=CONF_OLD, F1_raw=float(old.F1)),
               real=S_REAL, hard=S_HARD, hard_junk_boxes=junk),
          open(f"{OUT_DIR}/round2_vs_round1_val.json", "w"), indent=2, default=float)
print("\nরাখা হলো:", OUT_DIR)
