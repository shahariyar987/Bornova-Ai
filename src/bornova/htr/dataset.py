"""Line-image dataset for Stage 1.

Expected CSV (UTF-8) with one row per line image:

    image_path,text,writer_id,source,split
    images/W01_P1_L03.png,আমি ভাত খাই।,W01,own,train

`image_path` is relative to `root` (by default, the folder that holds the CSV).
`split` is one of train / val / test and must be writer-disjoint
(see scripts/split_writers.py and scripts/leakage_check.py).
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..charset import Charset
from ..text import normalize


def read_rows(csv_path: str | Path, split: Optional[str] = None) -> list[dict]:
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    return rows


def load_line_image(path: str | Path, height: int = 64, max_width: int = 1024) -> np.ndarray:
    """Read a line image as float32 (height, width) with ink = 1, paper = 0."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    h, w = img.shape
    new_w = int(max(16, min(max_width, round(w * height / h))))
    img = cv2.resize(img, (new_w, height), interpolation=cv2.INTER_AREA)
    return 1.0 - img.astype(np.float32) / 255.0


class LineDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        split: str,
        charset: Charset,
        root: str | Path | None = None,
        height: int = 64,
        max_width: int = 1024,
        augment: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ):
        self.rows = read_rows(csv_path, split)
        if not self.rows:
            raise ValueError(f"no rows with split={split!r} in {csv_path}")
        self.root = Path(root) if root else Path(csv_path).parent
        self.charset = charset
        self.height = height
        self.max_width = max_width
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        row = self.rows[i]
        img = load_line_image(self.root / row["image_path"], self.height, self.max_width)
        if self.augment is not None:
            img = self.augment(img)
        text = normalize(row["text"])
        target = torch.tensor(self.charset.encode(text), dtype=torch.long)
        return torch.from_numpy(np.ascontiguousarray(img))[None], target, text


def collate(batch):
    """Pad images on the right to the widest one in the batch."""
    imgs, targets, texts = zip(*batch)
    height = imgs[0].shape[1]
    width = max(im.shape[2] for im in imgs)
    out = torch.zeros(len(imgs), 1, height, width)
    for k, im in enumerate(imgs):
        out[k, :, :, : im.shape[2]] = im
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    return out, torch.cat(targets), target_lengths, list(texts)
