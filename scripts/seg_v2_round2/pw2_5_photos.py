# PW2-৫: নিজেদের ফোনের ছবিতে পুরনো (round 1) বনাম নতুন (round 2), পুরো pipeline (PW2-৩-এর পরে একই session-এ)
# দিক-নির্ণয় → পুরো পাতায় শব্দ → লাইন → সোজা ক্রপ → সাদা পাতা। ছবি কোথাও রাখা হয় না, শুধু দেখানো হয়।
import numpy as np, cv2, matplotlib.pyplot as plt, matplotlib.patches as mpatches
from google.colab import files
from bornova.preprocess.seg_v2_pipeline import PhonePagePipeline

ORIENT_W = f"{RUNS}/orient/v8s_cls_512/weights/best.pt"
PIPES = {"round 1": PhonePagePipeline(ORIENT_W, OLD_W, conf=CONF_OLD),
         "round 2": PhonePagePipeline(ORIENT_W, CHOSEN_W, conf=CONF_NEW, word_class=0)}
cols = plt.cm.tab10(np.linspace(0, 1, 10))

print("ছবিগুলো বেছে দাও (rub_hr_1 … rub_hr_5, sh_hr_2; একসাথে কয়েকটা বাছা যায়):")
up = files.upload()
for name, data in up.items():
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    outs = {d: p(img) for d, p in PIPES.items()}
    fig, axs = plt.subplots(2, 2, figsize=(16, 14), gridspec_kw={"height_ratios": [3, 1]})
    for j, (d, o) in enumerate(outs.items()):
        axs[0, j].imshow(cv2.cvtColor(o["page"], cv2.COLOR_BGR2RGB))
        for li, ln in enumerate(o["lines"]):
            for q in ln["idx"]:
                x1, y1, x2, y2 = o["boxes"][q]
                axs[0, j].add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=cols[li % 10], lw=2))
        axs[0, j].set_title(f'{d}: {len(o["boxes"])} boxes, {len(o["lines"])} lines, orient {o["orientation"]}'
                            f'{", two scales" if o["zoomed"] else ""}', fontsize=11)
        if o["clean"] is not None: axs[1, j].imshow(o["clean"], cmap="gray")
        for a in axs[:, j]: a.axis("off")
    plt.suptitle(name, fontsize=13); plt.tight_layout(); plt.show()
    print(f"{name}: " + " | ".join(f'{d}: বাক্স {len(o["boxes"])}, লাইন {len(o["lines"])}' for d, o in outs.items()))
