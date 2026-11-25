"""Train a Stage 1 model.

    python -m bornova.htr.train --config configs/smoke.yaml
    python -m bornova.htr.train --config configs/crnn_baseline.yaml --resume

Writes to cfg["output_dir"]:
    charset.json   the charset this model uses (needed to decode)
    config.yaml    a copy of the config, for the record
    last.pt        saved every epoch (use --resume after a Kaggle/Colab timeout)
    best.pt        lowest validation CER so far
    log.jsonl      one line per epoch
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from ..charset import Charset
from ..metrics import cer, wer
from .augment import train_augment
from .dataset import LineDataset, collate, read_rows
from .model import HTRModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def greedy_decode(log_probs: torch.Tensor, charset: Charset) -> list[str]:
    best = log_probs.argmax(dim=-1).transpose(0, 1).cpu().tolist()  # (B, T)
    return [charset.ctc_greedy_decode(path) for path in best]


@torch.no_grad()
def evaluate(model, loader, charset, device):
    model.eval()
    refs, hyps = [], []
    for imgs, _, _, texts in loader:
        hyps += greedy_decode(model(imgs.to(device)).float(), charset)
        refs += texts
    return cer(refs, hyps), wer(refs, hyps), list(zip(refs[:3], hyps[:3]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="continue from output_dir/last.pt")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    d, t = cfg["data"], cfg["train"]
    set_seed(cfg.get("seed", 42))
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    # The charset is only the alphabet, so it is built from every split's labels.
    charset_path = out / "charset.json"
    if args.resume and charset_path.exists():
        charset = Charset.load(charset_path)
    else:
        charset = Charset.from_texts(r["text"] for r in read_rows(d["csv"]))
        charset.save(charset_path)
    print(f"charset: {len(charset) - 1} characters + blank")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    common = dict(root=d.get("root"), height=d.get("height", 64), max_width=d.get("max_width", 1024))
    train_ds = LineDataset(d["csv"], "train", charset, augment=train_augment if t.get("augment") else None, **common)
    val_ds = LineDataset(d["csv"], "val", charset, **common)
    workers = t.get("num_workers", 2)
    train_loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True, collate_fn=collate,
                              num_workers=workers, pin_memory=device == "cuda", drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=t["batch_size"], shuffle=False, collate_fn=collate, num_workers=workers)
    print(f"device={device}  train={len(train_ds)}  val={len(val_ds)}")

    model = HTRModel(len(charset), **cfg["model"]).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 0.01))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t["lr"], total_steps=t["epochs"] * len(train_loader),
                                                pct_start=0.1)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    use_amp = device == "cuda" and t.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best_cer = 0, float("inf")
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_cer = ck["epoch"] + 1, ck["best_cer"]
        print(f"resumed from epoch {ck['epoch']} (best val CER {best_cer:.4f})")

    run = None
    if cfg.get("wandb"):
        import wandb

        run = wandb.init(project=cfg.get("wandb_project", "bornova"), name=cfg.get("run_name"), config=cfg,
                         resume="allow", id=cfg.get("run_name"))

    for epoch in range(start_epoch, t["epochs"]):
        model.train()
        seen, loss_sum, t0 = 0, 0.0, time.time()
        for imgs, targets, target_lens, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=use_amp):
                log_probs = model(imgs)
            log_probs = log_probs.float()  # CTC loss in full precision
            steps, batch, _ = log_probs.shape
            input_lens = torch.full((batch,), steps, dtype=torch.long, device=device)
            loss = ctc(log_probs, targets.to(device), input_lens, target_lens.to(device))

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:  # the optimizer really stepped
                sched.step()
            loss_sum += loss.item() * batch
            seen += batch

        val_cer, val_wer, examples = evaluate(model, val_loader, charset, device)
        best_cer = min(best_cer, val_cer)
        log = {"epoch": epoch, "train_loss": loss_sum / seen, "val_cer": val_cer, "val_wer": val_wer,
               "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0, 1)}
        print(json.dumps(log))
        for ref, hyp in examples:
            print(f"   ref: {ref}\n   hyp: {hyp}")
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(log) + "\n")
        if run:
            run.log(log)

        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "scaler": scaler.state_dict(), "epoch": epoch, "best_cer": best_cer, "model_cfg": cfg["model"]}
        torch.save(ck, out / "last.pt")
        if val_cer <= best_cer:
            torch.save(ck, out / "best.pt")

    print(f"done. best val CER = {best_cer:.4f}  ->  {out / 'best.pt'}")
    if run:
        run.finish()


if __name__ == "__main__":
    main()
