# PW2-৪: BN-HTRd-এ "পাশে কালি বাইরে" ১.৯% → ৩.৭% কেন? (PW2-৩-এর পরে একই session-এ; ~২ মিনিট)
# প্রতিটা মেলা শব্দে: gold বাক্সের কালির কত ভাগ পুরনো / নতুন বাক্সের বাঁয়ে বা ডানে বাইরে থাকল।
# তারপর যেখানে নতুনটা কাটছে কিন্তু পুরনোটা কাটছে না, তার সবচেয়ে বড় ১২টা ছবিতে:
#   সবুজ = gold, নীল = পুরনো, লাল = নতুন
import numpy as np, cv2, matplotlib.pyplot as plt, matplotlib.patches as mpatches
from bornova.preprocess.page_eval import match_pairs

def ink_out(gray, p, g):
    """gold বাক্সের কালির কত ভাগ p-এর বাঁয়ে, ডানে, উপরে, নিচে বাইরে।"""
    g = [int(round(v)) for v in g]
    x0, y0 = max(g[0], 0), max(g[1], 0)
    crop = gray[y0:g[3], x0:g[2]]
    if crop.size < 20 or np.ptp(crop) < 30: return None
    t, _ = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = crop <= t; tot = ink.sum()
    if not tot: return None
    xl, xr = int(round(p[0])) - x0, int(round(p[2])) - x0
    yt, yb = int(round(p[1])) - y0, int(round(p[3])) - y0
    return dict(left=ink[:, :max(xl, 0)].sum() / tot, right=ink[:, max(xr, 0):].sum() / tot,
                top=ink[:max(yt, 0)].sum() / tot, bottom=ink[max(yb, 0):].sum() / tot)

recs = []
for ds, name, G, S, PU in VAL:
    page = load(name); gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    preds = {d: detect_words(m, page, conf=cf, word_class=wc)[0].tolist() for d, (m, wc, cf) in DETS.items()}
    inv = {d: {b: a for a, b in match_pairs(drop_struck(P, S), G).items()} for d, P in preds.items()}
    Pk = {d: drop_struck(P, S) for d, P in preds.items()}
    for gi, g in enumerate(G):
        r = {"ds": ds, "page": name, "gi": gi, "g": g}
        for d in DETS:
            if gi in inv[d]:
                p = Pk[d][inv[d][gi]]; o = ink_out(gray, p, g)
                if o: r[d] = (p, o)
        recs.append(r)

def side(o): return o["left"] + o["right"]
for ds in ["BN-HTRd", "BanglaWriting"]:
    both = [r for r in recs if r["ds"] == ds and "round 1" in r and "round 2" in r]
    s1 = np.array([side(r["round 1"][1]) for r in both]); s2 = np.array([side(r["round 2"][1]) for r in both])
    l2 = np.array([r["round 2"][1]["left"] for r in both]); r2 = np.array([r["round 2"][1]["right"] for r in both])
    only_new = ((s2 > 0.01) & (s1 <= 0.01)).sum(); only_old = ((s1 > 0.01) & (s2 <= 0.01)).sum()
    print(f"\n{ds}: দুটোতেই মেলা শব্দ {len(both):,}")
    print(f"  পাশে >১% কালি বাইরে: পুরনো {np.mean(s1 > .01):.1%}, নতুন {np.mean(s2 > .01):.1%} | "
          f"শুধু নতুন কাটে {only_new}, শুধু পুরনো কাটে {only_old}")
    if (s2 > .01).any():
        print(f"  নতুন যেখানে কাটে: বাঁ দিকে {np.mean(l2[s2 > .01] > .005):.0%}, ডান দিকে {np.mean(r2[s2 > .01] > .005):.0%} | "
              f"বাইরে থাকা কালির মধ্যমা {np.median(s2[s2 > .01]):.1%}, ৯০তম শতাংশ {np.percentile(s2[s2 > .01], 90):.1%}")
    w1 = np.array([r["round 1"][0][2] - r["round 1"][0][0] for r in both]); w2 = np.array([r["round 2"][0][2] - r["round 2"][0][0] for r in both])
    wg = np.array([r["g"][2] - r["g"][0] for r in both])
    print(f"  বাক্সের প্রস্থ / gold প্রস্থ (মধ্যমা): পুরনো {np.median(w1 / wg):.3f}, নতুন {np.median(w2 / wg):.3f}")

worst = sorted([r for r in recs if r["ds"] == "BN-HTRd" and "round 2" in r and side(r["round 2"][1]) > 0.01 and
                ("round 1" not in r or side(r["round 1"][1]) <= 0.01)], key=lambda r: -side(r["round 2"][1]))[:12]
fig, axs = plt.subplots(3, 4, figsize=(20, 10))
for ax, r in zip(axs.flat, worst):
    page = load(r["page"]); g = r["g"]; h = g[3] - g[1]
    x0, y0 = int(max(g[0] - 1.2 * h, 0)), int(max(g[1] - 0.6 * h, 0))
    x1, y1 = int(min(g[2] + 1.2 * h, page.shape[1])), int(min(g[3] + 0.6 * h, page.shape[0]))
    ax.imshow(cv2.cvtColor(page[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
    for d, col, lw in [("gold", "lime", 2.5), ("round 1", "dodgerblue", 1.5), ("round 2", "red", 1.5)]:
        b = g if d == "gold" else (r[d][0] if d in r else None)
        if b is not None:
            ax.add_patch(mpatches.Rectangle((b[0] - x0, b[1] - y0), b[2] - b[0], b[3] - b[1], fill=False, ec=col, lw=lw))
    o = r["round 2"][1]
    ax.set_title(f'{r["page"][3:]}  left {o["left"]:.0%}  right {o["right"]:.0%}', fontsize=9); ax.axis("off")
plt.suptitle("BN-HTRd: new box cuts ink, old does not - green gold, blue round 1, red round 2"); plt.tight_layout(); plt.show()
