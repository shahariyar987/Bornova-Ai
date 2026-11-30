# PW2-৬: কাটা শব্দ কেন "শব্দ" হয়ে থাকছে? (PW2-৩-এর পরে একই session-এ; ~৩ মিনিট + ছবি)
# ক) নিয়ম: মডেল কোনো জায়গায় "কাটা শব্দ" বললে (আত্মবিশ্বাস ≥ τ), সেখানকার "শব্দ" বাক্স বাদ।
#    val-এ কয়েকটা τ মেপে: শব্দের IoU F1 কত থাকে, আর কতগুলো পুরো কাটা শব্দে তবুও "শব্দ" বাক্স পড়ে।
#    (কাঁচা detector, দুই মাপ ছাড়া; তুলনাটাই এখানে মূল)
# খ) rub_hr_1: উপরের কাটা শব্দে মডেল দুই ক্লাসে কত আত্মবিশ্বাস দিচ্ছে
import numpy as np, cv2, matplotlib.pyplot as plt, matplotlib.patches as mpatches
from ultralytics import YOLO

m_new = YOLO(CHOSEN_W)
TAUS = [None, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]

def struck_override(P, sc, cl, conf_word, tau, iou_thr=0.3):
    """শব্দ (cls 0, conf ≥ conf_word) রাখো, যদি না কোনো 'কাটা শব্দ' (cls 1, conf ≥ tau) তার ওপর বসে থাকে।"""
    W = P[(cl == 0) & (sc >= conf_word)]
    if tau is None or not len(W): return W
    S = P[(cl == 1) & (sc >= tau)]
    if not len(S): return W
    M = iou_matrix(W, S)
    inside = centred_on(W, S)
    return W[~((M >= iou_thr).any(1) | inside)]

cnt = {t: np.zeros(3) for t in TAUS}; hit = {t: np.zeros(2, int) for t in TAUS}
cnt_agn = np.zeros(3); hit_agn = np.zeros(2, int)
for ds, name, G, S, PU in VAL:
    page = load(name)
    r = m_new.predict(page, imgsz=1280, conf=0.05, max_det=1000, verbose=False, agnostic_nms=False)[0]
    P, sc, cl = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
    for t in TAUS:
        W = struck_override(P, sc, cl, CONF_NEW, t)
        ok = ~centred_on(W, S)
        cnt[t] += fast_counts(iou_matrix(W, G), ok)
        hit[t] += struck_hits(W.tolist(), S)
    ra = m_new.predict(page, imgsz=1280, conf=CONF_NEW, max_det=1000, verbose=False, agnostic_nms=True)[0]
    Wa = ra.boxes.xyxy.cpu().numpy()[ra.boxes.cls.cpu().numpy() == 0]
    cnt_agn += fast_counts(iou_matrix(Wa, G), ~centred_on(Wa, S)); hit_agn += struck_hits(Wa.tolist(), S)

print(f'{"নিয়ম":34s} | {"শব্দ P":>7s} {"R":>6s} {"F1":>6s} | কাটা শব্দে "শব্দ" বাক্স')
p, r_, f = prf_counts(cnt_agn)
print(f'{"এখনকার (দুই ক্লাস একসাথে NMS)":34s} | {p:7.4f} {r_:6.4f} {f:6.4f} | {hit_agn[0]}/{hit_agn[1]}')
for t in TAUS:
    p, r_, f = prf_counts(cnt[t])
    lab = "কাটা-শব্দ নিয়ম নেই" if t is None else f"কাটা শব্দ ≥ {t:.2f} হলে শব্দ বাদ"
    print(f'{lab:34s} | {p:7.4f} {r_:6.4f} {f:6.4f} | {hit[t][0]}/{hit[t][1]}')

# ---------- খ) rub_hr_1 ----------
from google.colab import files
print("\nrub_hr_1 ছবিটা বেছে দাও:")
up = files.upload()
from bornova.preprocess.orient import OrientationClassifier
clf = OrientationClassifier(f"{RUNS}/orient/v8s_cls_512/weights/best.pt")
for name, data in up.items():
    img, k, _ = clf.upright(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR))
    r = m_new.predict(img, imgsz=1280, conf=0.05, max_det=1000, verbose=False, agnostic_nms=False)[0]
    P, sc, cl = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
    fig, ax = plt.subplots(figsize=(14, 10)); ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    for b, s_, c in zip(P, sc, cl):
        col = "red" if c == 1 else "lime"
        ax.add_patch(mpatches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=col, lw=1.5))
        ax.text(b[0], b[1] - 4, f'{"struck" if c == 1 else "word"} {s_:.2f}', color=col, fontsize=8,
                bbox=dict(facecolor="black", alpha=0.5, pad=1))
    ax.set_title(f"{name}: all boxes with conf >= 0.05 (green word, red struck)"); ax.axis("off"); plt.show()
    order = np.argsort(P[:, 1] + P[:, 0] / 10)
    for i in order[:6]:
        print(f'  {"struck" if cl[i] == 1 else "word  "} conf {sc[i]:.2f}  box {np.round(P[i]).astype(int).tolist()}')
