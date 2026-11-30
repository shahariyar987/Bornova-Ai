# PW2-১খ: BanglaWriting-এর লেবেল ঠিক করা — শুধু "*" = কাটা শব্দ; "রপ্তানি*"-এর মতো লেখাসহ * = শব্দ (সংশোধন আছে, পড়া যায়)
# একই session-এ চালাও (PW2-১-এর সব কিছু memory-তে আর /content/pw2_ds-এ আছে)। CPU, ~১০ মিনিট।
import os, glob, time, shutil, numpy as np, cv2

def is_struck(label):
    """পুরো শব্দ কাটা = লেবেলে * ছাড়া আর কিছু নেই।"""
    return label.replace("*", "").strip() == ""

# কত বাক্সের ক্লাস বদলাচ্ছে
n_alone = n_text = 0
for p in BW_SPLIT.page_id:
    for _, l in bw_boxes(p):
        if "*" in l:
            n_alone += is_struck(l); n_text += not is_struck(l)
print(f"BanglaWriting-এ *: শুধু * {n_alone}টা (কাটা শব্দ থাকবে), লেখাসহ * {n_text}টা (এখন থেকে শব্দ)")

def refs_for(split):                                          # আগের মতোই, শুধু BanglaWriting-এর ক্লাস ঠিক করা
    out = []
    for pr in [r for r in rows if r["kind"] == "page" and r["split"] == split]:
        if page_gold(pr)[2] is not None:
            out.append(("bh_" + stem(pr["image"]), f"{R}/{pr['image']}",
                        lambda pr=pr: ([list(map(float, g)) for g in page_gold(pr)[2]], None)))
    for p in BW_SPLIT[BW_SPLIT.split == split].page_id:
        out.append(("bw_" + p, f"{BW}/{p}.jpg",
                    lambda p=p: ([b for b, _ in bw_boxes(p)], [int(is_struck(l)) for _, l in bw_boxes(p)])))
    return out

t0 = time.time()
for sp in ["train", "val"]:
    refs = refs_for(sp)                                       # ক্রম আগের মতোই, তাই seed-ও একই
    for k, (name, path, load) in enumerate(refs):
        if not name.startswith("bw_"):
            continue
        olds = [name] if sp == "val" else [f"{name}_{a}" for a in range(4)]   # হুবহু নাম, অন্য পাতা যেন না মোছে
        for o in olds:
            for f in [f"{OUT}/{sp}/images/{o}.jpg", f"{OUT}/{sp}/labels/{o}.txt"]:
                if os.path.exists(f): os.remove(f)
        page, boxes, cls = load_ref(path, load)
        if sp == "val":
            save(page, boxes, cls, sp, name); continue
        rng = np.random.RandomState(20_000 + k)
        other = PA.shrink(cv2.imread(refs[rng.randint(len(refs))][1]), [], 1600)[0]
        for a, (im, b, c) in enumerate(HA.train_versions(page, boxes, cls, other, rng)):
            save(im, b, c, sp, f"{name}_{a}")
    print(f"{sp} শেষ | {(time.time()-t0)/60:.1f} মিনিট")

# মোট হিসাব আবার
for sp in ["train", "val"]:
    cnt = np.zeros(2, int)
    for f in glob.glob(f"{OUT}/{sp}/labels/*.txt"):
        for line in open(f):
            cnt[int(line.split()[0])] += 1
    print(f"{sp}: {len(os.listdir(f'{OUT}/{sp}/images'))} ছবি | শব্দ {cnt[0]:,} | কাটা শব্দ {cnt[1]:,}")

# একই পাতা আবার দেখা: "বাংলাদেশের", "রপ্তানি", "সুতরাং" এখন সবুজ হওয়ার কথা
import matplotlib.pyplot as plt, matplotlib.patches as mpatches
fig, axs = plt.subplots(1, 2, figsize=(16, 10))
for ax, f in zip(axs, [f"{OUT}/train/images/bw_119_18_1_1.jpg", f"{OUT}/train/images/bw_119_18_1_2.jpg"]):
    im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB); H, W = im.shape[:2]; ax.imshow(im)
    for line in open(f.replace("/images/", "/labels/").replace(".jpg", ".txt")):
        c, cx, cy, w, h = map(float, line.split())
        ax.add_patch(mpatches.Rectangle(((cx-w/2)*W, (cy-h/2)*H), w*W, h*H, fill=False, ec="r" if c else "lime", lw=1))
    ax.set_title(os.path.basename(f)); ax.axis("off")
plt.tight_layout(); plt.show()

shutil.make_archive("/content/page_words_v2_hard", "zip", OUT)
shutil.copy("/content/page_words_v2_hard.zip", ZIP)
print("Drive-এ নতুন করে রাখা হলো:", ZIP, round(os.path.getsize(ZIP) / 1e6), "MB")
