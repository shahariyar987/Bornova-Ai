# PW-২: পুরো পাতার word detector-এর training ডেটা (CPU-র কাজ, ~২০–৩০ মিনিট)
import os, json, math, shutil, time, ast, zipfile, numpy as np, cv2, pandas as pd
from IPython import get_ipython

# ---------- ০) প্রস্তুতি: মূল notebook-এর সেল [২], [৪] (rows, crops, R, stem, read_yolo) আর BanglaWriting ----------
if 'rows' not in globals():
    _cells = json.load(open('/content/Bornova-Ai/notebooks/stage1_segmentation.ipynb', encoding='utf-8'))['cells']
    for n in [2, 4]:
        assert get_ipython().run_cell(''.join(_cells[n]['source'])).success, f'সেল [{n}]-এ error'
if not os.path.exists('/content/bw/raw/raw'):
    zipfile.ZipFile('/content/drive/MyDrive/FYDP/03_Data/BanglaWriting_v1.zip').extractall('/content/bw')
    for inner in ['raw', 'converted']:
        zipfile.ZipFile(f'/content/bw/{inner}.zip').extractall(f'/content/bw/{inner}')

NB   = '/content/Bornova-Ai/notebooks/stage1_segmentation.ipynb'
BW   = '/content/bw/raw/raw'
DATA = '/content/drive/MyDrive/FYDP/03_Data'
OUT  = '/content/pw_ds'
MAXS = 1600                                   # পাতার লম্বা দিক সর্বোচ্চ এত px
N_AUG = {'train': 3, 'val': 1}                # train: ১টা প্রায়-পরিষ্কার + ২টা ফোনের মতো; val: আসল পাতা

# ---------- ১) মূল notebook থেকে page_gold আর crop_by হুবহু নেওয়া ----------
src = ''.join(json.load(open(NB, encoding='utf-8'))['cells'][20]['source'])
for node in ast.parse(src).body:
    seg = ast.get_source_segment(src, node)
    if (isinstance(node, ast.FunctionDef) and node.name == 'page_gold') or seg.startswith('crop_by'):
        exec(seg, globals())

def bh_pages(split):
    out, bad = [], 0
    for pr in [r for r in rows if r['kind'] == 'page' and r['split'] == split]:
        page, _, gold = page_gold(pr)
        if gold is None: bad += 1; continue
        out.append(('bh_' + stem(pr['image']), page, [list(map(float, g)) for g in gold]))
    return out, bad

def bw_pages(split):
    S = pd.read_csv(f'{DATA}/bw_split.csv', dtype=str)
    out = []
    for p in S[S.split == split].page_id:
        d = json.load(open(f'{BW}/{p}.json', encoding='utf-8'))
        g = [[min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
             for s in d['shapes'] for (x1, y1), (x2, y2) in [s['points']]]   # কাটাকাটিসহ সব শব্দ
        out.append(('bw_' + p, cv2.imread(f'{BW}/{p}.jpg'), g))
    return out

# ---------- ২) বাক্সসহ বৈচিত্র্য (বাক্সও একই রূপান্তরে সরে) ----------
def shrink(im, boxes):
    h, w = im.shape[:2]; s = MAXS / max(h, w)
    if s >= 1: return im, boxes
    return cv2.resize(im, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA), [[v*s for v in b] for b in boxes]

def move(boxes, M, W, H):                     # M: 3x3; চার কোণ সরিয়ে আবার সোজা বাক্স
    out = []
    for x1, y1, x2, y2 in boxes:
        pts = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
        q = cv2.perspectiveTransform(pts, M).reshape(-1, 2)
        a, b = np.clip(q.min(0), 0, [W, H]); c, d = np.clip(q.max(0), 0, [W, H])
        if c - a > 2 and d - b > 2: out.append([a, b, c, d])
    return out

def paper(im): return np.median(im.reshape(-1, 3), axis=0)

def ink_tint(im, rng):
    col = [(170, 60, 20), (40, 40, 180), (90, 40, 30)][rng.randint(3)]
    d = np.clip((1 - cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[..., None] / 255.0 - 0.15) / 0.85, 0, 1)
    return (im * (1 - d) + np.array(col) * d).astype(np.uint8)

def show_through(im, other, rng):
    o = cv2.GaussianBlur(cv2.flip(cv2.resize(other, (im.shape[1], im.shape[0])), 1), (0, 0), 2.0).astype(np.float32)
    return np.minimum(im.astype(np.float32), 255 - rng.uniform(0.06, 0.2) * (255 - o)).astype(np.uint8)

def skew(im, boxes, deg):
    h, w = im.shape[:2]; M = cv2.getRotationMatrix2D((w/2, h/2), deg, 1)
    c, s = abs(M[0, 0]), abs(M[0, 1]); W, H = int(h*s + w*c), int(h*c + w*s)
    M[0, 2] += W/2 - w/2; M[1, 2] += H/2 - h/2
    img = cv2.warpAffine(im, M, (W, H), borderValue=tuple(map(float, paper(im))))
    return img, move(boxes, np.vstack([M, [0, 0, 1]]), W, H)

def on_background(im, boxes, rng):
    h, w = im.shape[:2]; sc = rng.uniform(0.7, 0.92); W, H = int(w / sc), int(h / sc)
    bg = np.clip(np.full((H, W, 3), rng.randint(20, 170, 3), np.float32) + rng.normal(0, 8, (H, W, 3)), 0, 255).astype(np.uint8)
    x0, y0 = rng.randint(0, W - w + 1), rng.randint(0, H - h + 1); j = lambda: rng.uniform(-0.05, 0.05)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[x0+j()*w, y0+j()*h], [x0+w+j()*w, y0+j()*h], [x0+w+j()*w, y0+h+j()*h], [x0+j()*w, y0+h+j()*h]])
    M = cv2.getPerspectiveTransform(src, dst)
    pg = cv2.warpPerspective(im, M, (W, H))
    m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))[..., None] / 255.0
    return (pg * m + bg * (1 - m)).astype(np.uint8), move(boxes, M, W, H)

def lighting(im, rng):
    im = im.astype(np.float32) * rng.uniform(0.7, 1.15) + rng.uniform(-30, 25)
    if rng.rand() < 0.5:
        h, w = im.shape[:2]; a = rng.uniform(0, 2*np.pi)
        g = np.cos(a) * np.arange(w)[None, :] / w + np.sin(a) * np.arange(h)[:, None] / h
        im *= (1 - rng.uniform(0.2, 0.5) * (g - g.min()) / (np.ptp(g) + 1e-6))[..., None]
    return np.clip(im, 0, 255).astype(np.uint8)

def degrade(im, rng):
    if rng.rand() < 0.4: im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.5, 1.3))
    return cv2.imdecode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(35, 95))])[1], 1)

def phone_like(im, boxes, other, rng, clean=False):
    if clean:                                  # প্রায়-পরিষ্কার: শুধু সামান্য হেলানো আর JPEG
        im, boxes = skew(im, boxes, rng.uniform(-2, 2))
        return degrade(im, rng), boxes
    if rng.rand() < 0.35: im = ink_tint(im, rng)
    if rng.rand() < 0.35: im = show_through(im, other, rng)
    im, boxes = skew(im, boxes, rng.uniform(-8, 8))     # বড় হেলানো পরে OBB মডেলে
    if rng.rand() < 0.6: im, boxes = on_background(im, boxes, rng)
    return degrade(lighting(im, rng), rng), boxes

def save(im, boxes, sp, name):
    H, W = im.shape[:2]
    cv2.imwrite(f'{OUT}/{sp}/images/{name}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(f'{OUT}/{sp}/labels/{name}.txt', 'w') as f:
        for x1, y1, x2, y2 in boxes:
            f.write(f'0 {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}\n')

# ---------- ৩) বানানো ----------
shutil.rmtree(OUT, ignore_errors=True)
for sp in N_AUG:
    for d in ['images', 'labels']: os.makedirs(f'{OUT}/{sp}/{d}', exist_ok=True)

t0, stats = time.time(), {}
for sp in N_AUG:
    bh, bad = bh_pages(sp)
    pages = bh + bw_pages(sp)
    print(f'{sp}: BN-HTRd {len(bh)} পাতা (মেলেনি {bad}), BanglaWriting {len(pages)-len(bh)} পাতা')
    nimg = nbox = 0
    for k, (name, page, gold) in enumerate(pages):
        rng = np.random.RandomState(10_000 + k if sp == 'val' else k)
        page, gold = shrink(page, gold)
        if sp == 'val':                        # val: আসল পাতা, কোনো বৈচিত্র্য ছাড়া
            save(page, gold, sp, name); nimg += 1; nbox += len(gold); continue
        for a in range(N_AUG[sp]):
            other = pages[rng.randint(len(pages))][1]
            im, bx = phone_like(page, gold, other, rng, clean=(a == 0))
            save(im, bx, sp, f'{name}_{a}'); nimg += 1; nbox += len(bx)
        if (k + 1) % 200 == 0: print(f'  {k+1}/{len(pages)} | {(time.time()-t0)/60:.1f} মিনিট')
    stats[sp] = (nimg, nbox)
print('ছবি আর বাক্স:', stats, f'| {(time.time()-t0)/60:.1f} মিনিট')

open(f'{OUT}/data.yaml', 'w').write(f'path: {OUT}\ntrain: train/images\nval: val/images\nnames:\n  0: word\n')

# ---------- ৪) বাক্স ঠিক জায়গায় বসেছে কিনা দেখা ----------
import glob, matplotlib.pyplot as plt, matplotlib.patches as mp
fig, axs = plt.subplots(1, 4, figsize=(20, 7))
smp = [f for f in sorted(glob.glob(f'{OUT}/train/images/*.jpg')) if f.endswith(('_1.jpg', '_2.jpg'))]
for ax, f in zip(axs, smp[::max(1, len(smp)//4)][:4]):
    im = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB); H, W = im.shape[:2]; ax.imshow(im)
    for line in open(f.replace('/images/', '/labels/').replace('.jpg', '.txt')):
        _, cx, cy, w, h = map(float, line.split())
        ax.add_patch(mp.Rectangle(((cx-w/2)*W, (cy-h/2)*H), w*W, h*H, fill=False, ec='r', lw=0.8))
    ax.set_title(os.path.basename(f)); ax.axis('off')
plt.tight_layout(); plt.show()

shutil.make_archive('/content/page_words_v1', 'zip', OUT)
shutil.copy('/content/page_words_v1.zip', f'{DATA}/page_words_v1.zip')
print('Drive-এ রাখা হলো:', round(os.path.getsize(f'{DATA}/page_words_v1.zip')/1e6), 'MB')
