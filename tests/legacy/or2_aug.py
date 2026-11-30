# OR-২: দিক-নির্ণয়ের training ছবি বানানো (CPU, ~২০ মিনিট)
import os, glob, shutil, time, numpy as np, cv2, pandas as pd

BH   = '/content/bnhtrd_data/BN-HTRd_Split'
BW   = '/content/bw/raw/raw'
DATA = '/content/drive/MyDrive/FYDP/03_Data'
OUT  = '/content/orient_ds'
SIZE = 512
ROT  = {'r000': None, 'r090': cv2.ROTATE_90_CLOCKWISE,
        'r180': cv2.ROTATE_180, 'r270': cv2.ROTATE_90_COUNTERCLOCKWISE}   # r090 = পাতা ঘড়ির কাঁটার দিকে ৯০° ঘোরানো
N_AUG = {'train': 2, 'val': 1, 'test': 1}                                    # প্রতি পাতা × প্রতি দিক কয়টা ছবি

# ---------- পাতার তালিকা (আগের লেখক-বিচ্ছিন্ন ভাগ মেনে) ----------
pages = [(os.path.join(BH, r['image']), r['split'], 'bh') for r in rows if r['kind'] == 'page']
S = pd.read_csv(f'{DATA}/bw_split.csv', dtype=str)
pages += [(f'{BW}/{p}.jpg', s, 'bw') for p, s in zip(S.page_id, S.split)]
assert all(os.path.exists(p) for p, _, _ in pages), 'কিছু পাতা পাওয়া যায়নি'
print('পাতা:', pd.Series([s for _, s, _ in pages]).value_counts().to_dict())

# ---------- ছবির বৈচিত্র্য (সব কিছু সোজা পাতায়, ঘোরানোর আগে) ----------
def load_small(p, m=1100):
    im = cv2.imread(p); h, w = im.shape[:2]; s = m / max(h, w)
    return cv2.resize(im, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA) if s < 1 else im

def paper(im):
    return np.median(im.reshape(-1, 3), axis=0)

def ink_tint(im, rng):                       # কালো কালিকে নীল/লাল করা
    col = [(170, 60, 20), (40, 40, 180), (90, 40, 30)][rng.randint(3)]   # BGR: নীল, লাল, গাঢ় নীল
    d = 1 - cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[..., None] / 255.0
    d = np.clip((d - 0.15) / 0.85, 0, 1)
    return (im * (1 - d) + np.array(col) * d).astype(np.uint8)

def show_through(im, other, rng):            # উল্টো পিঠের লেখার ছাপ
    o = cv2.flip(cv2.resize(other, (im.shape[1], im.shape[0])), 1)
    o = cv2.GaussianBlur(o, (0, 0), 2.0).astype(np.float32)
    a = rng.uniform(0.06, 0.2)
    return np.minimum(im.astype(np.float32), 255 - a * (255 - o)).astype(np.uint8)

def skew(im, deg):                           # ছোট হেলানো, ক্যানভাস বড় করে
    h, w = im.shape[:2]; M = cv2.getRotationMatrix2D((w/2, h/2), deg, 1)
    c, s = abs(M[0, 0]), abs(M[0, 1]); W, H = int(h*s + w*c), int(h*c + w*s)
    M[0, 2] += W/2 - w/2; M[1, 2] += H/2 - h/2
    return cv2.warpAffine(im, M, (W, H), borderValue=tuple(map(float, paper(im))))

def on_background(im, rng):                  # টেবিলের ওপর, কোণ থেকে তোলা
    h, w = im.shape[:2]; sc = rng.uniform(0.65, 0.92)
    W, H = int(w / sc), int(h / sc)
    bg = np.full((H, W, 3), rng.randint(20, 170, 3), np.float32)
    bg += rng.normal(0, 8, bg.shape); bg = np.clip(bg, 0, 255).astype(np.uint8)
    x0, y0 = rng.randint(0, W - w + 1), rng.randint(0, H - h + 1)
    j = lambda: rng.uniform(-0.06, 0.06)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[x0 + j()*w, y0 + j()*h], [x0 + w + j()*w, y0 + j()*h],
                      [x0 + w + j()*w, y0 + h + j()*h], [x0 + j()*w, y0 + h + j()*h]])
    M = cv2.getPerspectiveTransform(src, dst)
    pg = cv2.warpPerspective(im, M, (W, H))
    m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))[..., None] / 255.0
    return (pg * m + bg * (1 - m)).astype(np.uint8)

def lighting(im, rng):                       # আলো, কনট্রাস্ট, ছায়া
    im = im.astype(np.float32) * rng.uniform(0.7, 1.15) + rng.uniform(-30, 25)
    if rng.rand() < 0.5:
        h, w = im.shape[:2]; a = rng.uniform(0, 2*np.pi)
        g = (np.cos(a) * np.arange(w)[None, :] / w + np.sin(a) * np.arange(h)[:, None] / h)
        g = (g - g.min()) / (np.ptp(g) + 1e-6)
        im *= (1 - rng.uniform(0.2, 0.5) * g)[..., None]
    return np.clip(im, 0, 255).astype(np.uint8)

def degrade(im, rng):                        # ঝাপসা আর JPEG
    if rng.rand() < 0.4:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.5, 1.5))
    q = int(rng.uniform(30, 95))
    return cv2.imdecode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)

def to_square(im, size=SIZE):                # পুরো ছবি বর্গে, কিছু কাটা পড়বে না
    h, w = im.shape[:2]; s = size / max(h, w)
    im = cv2.resize(im, (max(1, int(w*s)), max(1, int(h*s))), interpolation=cv2.INTER_AREA)
    col = tuple(map(float, np.median(np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]]), axis=0)))
    t = (size - im.shape[0]) // 2; l = (size - im.shape[1]) // 2
    return cv2.copyMakeBorder(im, t, size - im.shape[0] - t, l, size - im.shape[1] - l,
                              cv2.BORDER_CONSTANT, value=col)

def phone_like(im, other, rng):
    if rng.rand() < 0.25:                    # এক-চতুর্থাংশ পরিষ্কার স্ক্যানের মতো থাকুক
        return degrade(im, rng)
    if rng.rand() < 0.35: im = ink_tint(im, rng)
    if rng.rand() < 0.35: im = show_through(im, other, rng)
    im = skew(im, rng.uniform(-15, 15))
    if rng.rand() < 0.6: im = on_background(im, rng)
    return degrade(lighting(im, rng), rng)

# ---------- বানানো ----------
shutil.rmtree(OUT, ignore_errors=True)
for sp in N_AUG:
    for c in ROT:
        os.makedirs(f'{OUT}/{sp}/{c}', exist_ok=True)

t0, n = time.time(), 0
others = [p for p, s, _ in pages if s == 'train']
for k, (p, sp, src) in enumerate(pages):
    rng = np.random.RandomState(k)           # প্রতি পাতার জন্য নির্দিষ্ট seed: আবার চালালে হুবহু একই
    im = load_small(p)
    stem = f'{src}_{os.path.splitext(os.path.basename(p))[0]}'
    for a in range(N_AUG[sp]):
        other = load_small(others[rng.randint(len(others))], 600)
        base = phone_like(im, other, rng)
        for c, r in ROT.items():
            x = base if r is None else cv2.rotate(base, r)
            cv2.imwrite(f'{OUT}/{sp}/{c}/{stem}_{a}.jpg', to_square(x), [cv2.IMWRITE_JPEG_QUALITY, 92])
            n += 1
    if (k + 1) % 100 == 0 or k + 1 == len(pages):
        print(f'{k+1}/{len(pages)} পাতা | {n}টা ছবি | {(time.time()-t0)/60:.1f} মিনিট')

for sp in N_AUG:
    print(sp, {c: len(os.listdir(f'{OUT}/{sp}/{c}')) for c in ROT})

# ---------- নমুনা দেখা আর Drive-এ ব্যাকআপ ----------
import matplotlib.pyplot as plt
fig, axs = plt.subplots(2, 4, figsize=(16, 8))
smp = sorted(glob.glob(f'{OUT}/train/r000/*.jpg'))[::97][:4] + sorted(glob.glob(f'{OUT}/train/r090/*.jpg'))[::131][:4]
for ax, f in zip(axs.ravel(), smp):
    ax.imshow(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)); ax.set_title(f.split('/')[-2] + ' ' + os.path.basename(f)[:18], fontsize=8); ax.axis('off')
plt.tight_layout(); plt.show()

shutil.make_archive('/content/orient_ds_v1', 'zip', OUT)
shutil.copy('/content/orient_ds_v1.zip', f'{DATA}/orient_ds_v1.zip')
print('Drive-এ রাখা হলো:', f'{DATA}/orient_ds_v1.zip', round(os.path.getsize(f'{DATA}/orient_ds_v1.zip')/1e6), 'MB')
