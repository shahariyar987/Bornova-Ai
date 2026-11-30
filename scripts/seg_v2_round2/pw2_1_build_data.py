# Segmentation v2, page detector round 2: training data (page_words_v2_hard.zip).
# Colab cell, CPU runtime, ~40 min. Builds the data exactly as used on 30 Nov 2026
# (that run was this cell with the old '*' rule followed by pw2_1b_fix_labels.py, which rebuilt the
# BanglaWriting pages with the same seeds; the result is identical to running this corrected cell once).
# Classes: 0 word (including BanglaWriting words with a small correction, e.g. "রপ্তানি*"),
#          1 struck (BanglaWriting label "*" only, plus synthetic strike-throughs).

# ---------- ১) মূল notebook-এর প্রস্তুতি: সেল [২] (Drive, repo, BN-HTRd), [৪] (ভাগ), §11.0 (BanglaWriting, page_gold) ----------
import json, os, sys, time, shutil, zipfile
from IPython import get_ipython
NB_PATH = "/content/Bornova-Ai/notebooks/stage1_segmentation.ipynb"
if not os.path.exists(NB_PATH):
    from google.colab import drive, userdata
    import subprocess
    drive.mount("/content/drive")
    _A = f"https://{userdata.get('GITHUB_TOKEN')}@github.com/shahariyar987/Bornova-Ai.git"
    subprocess.run(["git", "clone", "-q", _A, "/content/Bornova-Ai"], check=True)
    subprocess.run(["git", "-C", "/content/Bornova-Ai", "remote", "set-url", "origin",
                    "https://github.com/shahariyar987/Bornova-Ai.git"], check=True)
_cells = json.load(open(NB_PATH, encoding="utf-8"))["cells"]
_src = lambda start: next("".join(c["source"]) for c in _cells if "".join(c["source"]).startswith(start))
if "rows" not in globals():
    for start in ["import os, sys, subprocess, zipfile", "import csv, glob, json, math"]:
        assert get_ipython().run_cell(_src(start)).success, f"error in the cell starting {start!r}"
assert get_ipython().run_cell(_src("# §11.0 setup")).success, "error in §11.0"
import importlib, numpy as np, cv2
from bornova.preprocess import hard_aug as HA, phone_aug as PA
importlib.reload(HA)

# ---------- ২) পাতার তালিকা: শব্দ = ০, কাটা শব্দ (*) = ১ ----------
def refs_for(split):
    out = []
    for pr in [r for r in rows if r["kind"] == "page" and r["split"] == split]:
        if page_gold(pr)[2] is not None:
            out.append(("bh_" + stem(pr["image"]), f"{R}/{pr['image']}",
                        lambda pr=pr: ([list(map(float, g)) for g in page_gold(pr)[2]], None)))
    for p in BW_SPLIT[BW_SPLIT.split == split].page_id:
        out.append(("bw_" + p, f"{BW}/{p}.jpg",
                    lambda p=p: ([b for b, _ in bw_boxes(p)], [int(l.replace("*", "").strip() == "") for _, l in bw_boxes(p)])))
    return out

def load_ref(path, load):
    page = cv2.imread(path)
    boxes, cls = load()
    boxes = [list(map(float, b)) for b in boxes]
    cls = [0] * len(boxes) if cls is None else list(cls)
    page, boxes = PA.shrink(page, boxes, 1600)
    return page, boxes, cls

OUT = "/content/pw2_ds"
ZIP = f"{DATA}/page_words_v2_hard.zip"
N_BLANK = 160
def save(img, boxes, cls, sp, name):
    H, W = img.shape[:2]
    cv2.imwrite(f"{OUT}/{sp}/images/{name}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    open(f"{OUT}/{sp}/labels/{name}.txt", "w").write("".join(l + "\n" for l in HA.yolo_lines_cls(boxes, cls, W, H)))

# ---------- ৩) বানানো (CPU, ~৪৫ মিনিট) ----------
shutil.rmtree(OUT, ignore_errors=True)
for sp in ["train", "val"]:
    for d in ["images", "labels"]: os.makedirs(f"{OUT}/{sp}/{d}", exist_ok=True)
stats, t0 = {}, time.time()
for sp in ["train", "val"]:
    refs = refs_for(sp)
    n_img, n_cls = 0, np.zeros(2, int)
    for k, (name, path, load) in enumerate(refs):
        page, boxes, cls = load_ref(path, load)
        if sp == "val":                                   # val: আসল পাতা, কিছু যোগ করা হয়নি
            save(page, boxes, cls, sp, name); n_img += 1; n_cls += np.bincount(cls, minlength=2); continue
        rng = np.random.RandomState(20_000 + k)
        other = PA.shrink(cv2.imread(refs[rng.randint(len(refs))][1]), [], 1600)[0]
        for a, (im, b, c) in enumerate(HA.train_versions(page, boxes, cls, other, rng)):
            save(im, b, c, sp, f"{name}_{a}"); n_img += 1; n_cls += np.bincount(c, minlength=2)
        if (k + 1) % 100 == 0:
            el = (time.time() - t0) / 60
            print(f"  train {k+1}/{len(refs)} | {el:.0f} মিনিট | বাকি ~{el / (k+1) * (len(refs) - k - 1):.0f} মিনিট")
    if sp == "train":                                     # শব্দ ছাড়া পাতা: শুধু রুল, মার্জিন, ছাপ
        for i in range(N_BLANK):
            rng = np.random.RandomState(90_000 + i)
            other = PA.shrink(cv2.imread(refs[rng.randint(len(refs))][1]), [], 1600)[0]
            im, _, _ = HA.phone_like_cls(HA.blank_page(rng, other=other), [], [], other, rng, **PA.WORDS)
            save(im, [], [], sp, f"blank_{i:03d}"); n_img += 1
    stats[sp] = (len(refs), n_img, n_cls.tolist())
for sp, (np_, ni, nc) in stats.items():
    print(f"{sp}: {np_} পাতা → {ni} ছবি | শব্দ {nc[0]:,} | কাটা শব্দ {nc[1]:,}")
print(f"সময়: {(time.time()-t0)/60:.0f} মিনিট")
open(f"{OUT}/data.yaml", "w").write(f"path: {OUT}\ntrain: train/images\nval: val/images\nnames:\n  0: word\n  1: struck\n")

# ---------- ৪) চোখে দেখা: সবুজ = শব্দ, লাল = কাটা শব্দ ----------
import glob, matplotlib.pyplot as plt, matplotlib.patches as mpatches
picks = [sorted(glob.glob(f"{OUT}/train/images/bw_*_{a}.jpg"))[7] for a in (1, 2, 3)] + sorted(glob.glob(f"{OUT}/train/images/blank_*.jpg"))[:1]
fig, axs = plt.subplots(1, 4, figsize=(22, 8))
for ax, f in zip(axs, picks):
    im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB); H, W = im.shape[:2]; ax.imshow(im)
    for line in open(f.replace("/images/", "/labels/").replace(".jpg", ".txt")):
        c, cx, cy, w, h = map(float, line.split())
        ax.add_patch(mpatches.Rectangle(((cx-w/2)*W, (cy-h/2)*H), w*W, h*H, fill=False, ec="r" if c else "lime", lw=1))
    ax.set_title(os.path.basename(f), fontsize=9); ax.axis("off")
plt.tight_layout(); plt.show()

shutil.make_archive("/content/page_words_v2_hard", "zip", OUT)
shutil.copy("/content/page_words_v2_hard.zip", ZIP)
print("Drive-এ রাখা হলো:", ZIP, round(os.path.getsize(ZIP) / 1e6), "MB")
