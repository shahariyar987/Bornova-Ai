# PW2-২: page detector-এর দ্বিতীয় দফার training (T4 GPU, ~১.৫–২.৫ ঘণ্টা)
# শুরু হয় আগের detector (v8s_page1280) থেকে; ক্লাস ২টা: 0 = শব্দ, 1 = কাটা শব্দ।
# Session কেটে গেলে এই সেলটাই আবার চালাও: Drive-এ রাখা last.pt থেকে যেখানে থেমেছিল সেখান থেকে চলবে।
# প্রতি epoch-এর weights রাখা হয় (epochN.pt), আর প্রতি epoch-এ শব্দ ও কাটা শব্দের ফল আলাদা দেখায়:
# শেষে val-এ শব্দের F1 দিয়ে নিজেরা সেরা epoch বাছব, ultralytics-এর দুই-ক্লাস গড় দিয়ে নয়।
import os, sys, glob, subprocess, zipfile, time, yaml
from google.colab import drive, userdata
drive.mount("/content/drive")

FYDP = "/content/drive/MyDrive/FYDP"
DATA, RUNS = f"{FYDP}/03_Data", f"{FYDP}/04_Runs"
CODE = "/content/Bornova-Ai"
OLD_RUN = f"{RUNS}/yolo_page_words/v8s_page1280"            # প্রথম দফা (শুধু শব্দ)
NAME = "v8s_page1280_hard"
NEW_RUN = f"{RUNS}/yolo_page_words/{NAME}"

# ---------- ০) কোড আর ultralytics ----------
if not os.path.exists(CODE):
    A = f"https://{userdata.get('GITHUB_TOKEN')}@github.com/shahariyar987/Bornova-Ai.git"
    subprocess.run(["git", "clone", "-q", A, CODE], check=True)
    subprocess.run(["git", "-C", CODE, "remote", "set-url", "origin", "https://github.com/shahariyar987/Bornova-Ai.git"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.219"], check=True)
sys.path.insert(0, f"{CODE}/src")
import torch
assert torch.cuda.is_available(), "GPU নেই: Runtime → Change runtime type → T4 GPU"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)

# ---------- ১) ডেটা (Drive থেকে খোলা, ~২–৩ মিনিট) ----------
DS = "/content/pw2_ds"
if not os.path.exists(f"{DS}/data.yaml"):
    t0 = time.time()
    zipfile.ZipFile(f"{DATA}/page_words_v2_hard.zip").extractall(DS)
    print(f"খোলা হলো: {(time.time()-t0)/60:.1f} মিনিট")
open(f"{DS}/data.yaml", "w").write(f"path: {DS}\ntrain: train/images\nval: val/images\nnames:\n  0: word\n  1: struck\n")
n_tr, n_va = len(os.listdir(f"{DS}/train/images")), len(os.listdir(f"{DS}/val/images"))
print(f"train {n_tr} ছবি, val {n_va} ছবি")

# ---------- ২) training ----------
from ultralytics import YOLO
from bornova.train_progress import progress_callback

LAST, DONE = f"{NEW_RUN}/weights/last.pt", f"{NEW_RUN}/DONE"

# আগের চেষ্টা (প্রতি epoch-এর weights ছাড়া, ১–২ epoch) থাকলে মুছে নতুন করে শুরু
_args = f"{NEW_RUN}/args.yaml"
if os.path.exists(_args) and yaml.safe_load(open(_args)).get("save_period", -1) != 1 and not os.path.exists(DONE):
    import pandas as pd, shutil
    _n = len(pd.read_csv(f"{NEW_RUN}/results.csv")) if os.path.exists(f"{NEW_RUN}/results.csv") else 0
    assert _n <= 3, f"আগের run-এ {_n} epoch হয়ে গেছে, মুছছি না — আমাকে জানাও"
    shutil.rmtree(NEW_RUN); print(f"আগের অসম্পূর্ণ run ({_n} epoch) মুছে নতুন করে শুরু")

def per_class(trainer):
    """প্রতি epoch-এ val-এ শব্দ আর কাটা শব্দের ফল আলাদা।"""
    try:
        b = trainer.validator.metrics.box
        parts = []
        for j, c in enumerate(b.ap_class_index):
            p, rc, ap50, ap = b.class_result(j)
            parts.append(f"{trainer.validator.names[int(c)]}: P {p:.3f} R {rc:.3f} mAP50 {ap50:.3f}")
        print("   " + " | ".join(parts), flush=True)
    except Exception as e:
        print("   (ক্লাস-ভিত্তিক ফল পাওয়া যায়নি:", e, ")")
if os.path.exists(DONE):
    print("training আগেই শেষ হয়েছে:", f"{NEW_RUN}/weights/best.pt")
elif os.path.exists(LAST):
    print("আগের training যেখানে থেমেছিল সেখান থেকে চলছে …")
    m = YOLO(LAST); m.add_callback("on_fit_epoch_end", progress_callback()); m.add_callback("on_fit_epoch_end", per_class)
    m.train(resume=True)
    open(DONE, "w").write("ok")
else:
    old = yaml.safe_load(open(f"{OLD_RUN}/args.yaml"))
    keep = ["imgsz", "batch", "optimizer", "momentum", "weight_decay", "cos_lr", "close_mosaic", "mosaic", "mixup",
            "degrees", "translate", "scale", "fliplr", "flipud", "hsv_h", "hsv_s", "hsv_v", "erasing", "seed",
            "deterministic", "max_det", "workers", "amp"]
    hp = {k: old[k] for k in keep if k in old}
    hp.update(epochs=40, patience=10, save_period=1)                        # বাকি সব সেটিং প্রথম দফার মতোই, যাতে তুলনা ন্যায্য হয়
    print("সেটিং:", {k: hp[k] for k in ["imgsz", "batch", "epochs", "patience", "seed"] if k in hp})
    m = YOLO(f"{OLD_RUN}/weights/best.pt")                   # আগের শেখা থেকে শুরু
    m.add_callback("on_fit_epoch_end", progress_callback()); m.add_callback("on_fit_epoch_end", per_class)
    m.train(data=f"{DS}/data.yaml", project=f"{RUNS}/yolo_page_words", name=NAME, exist_ok=True, **hp)
    open(DONE, "w").write("ok")

# ---------- ৩) ফল (val, দুই ক্লাস আলাদা) ----------
best = YOLO(f"{NEW_RUN}/weights/best.pt")
r = best.val(data=f"{DS}/data.yaml", imgsz=1280, batch=8, verbose=False, plots=False)
for j, c in enumerate(r.box.ap_class_index):
    p, rc, ap50, ap = r.box.class_result(j)
    print(f"{r.names[int(c)]:7s} P {p:.3f} R {rc:.3f} mAP50 {ap50:.3f} mAP50-95 {ap:.3f}")
print("weights:", f"{NEW_RUN}/weights/best.pt")
