"""Read handwritten line images with a trained model.

    python -m bornova.htr.predict --run runs/smoke path/to/line1.png path/to/line2.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from ..charset import Charset
from .dataset import load_line_image
from .model import HTRModel
from .train import greedy_decode


def load_model(run_dir: str | Path, device: str = "cpu"):
    run_dir = Path(run_dir)
    charset = Charset.load(run_dir / "charset.json")
    ck = torch.load(run_dir / "best.pt", map_location=device)
    model_cfg = {**ck["model_cfg"], "pretrained": False}  # weights come from the checkpoint
    model = HTRModel(len(charset), **model_cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, charset


@torch.no_grad()
def read_lines(model, charset, paths, height: int = 64, max_width: int = 1024, device: str = "cpu") -> list[str]:
    texts = []
    for p in paths:
        img = torch.from_numpy(load_line_image(p, height, max_width))[None, None].to(device)
        texts += greedy_decode(model(img), charset)
    return texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="output_dir of a training run")
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, charset = load_model(args.run, device)
    data_cfg = yaml.safe_load((Path(args.run) / "config.yaml").read_text(encoding="utf-8"))["data"]
    texts = read_lines(model, charset, args.images, data_cfg.get("height", 64), data_cfg.get("max_width", 1024), device)
    for path, text in zip(args.images, texts):
        print(f"{path}\t{text}")


if __name__ == "__main__":
    main()
