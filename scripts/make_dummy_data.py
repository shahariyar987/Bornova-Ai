"""Create a tiny FAKE dataset so you can test the training code end to end.

The images are random scribbles, so the model will not learn to read them.
The point is only to check that loading, training, saving and resuming work
before you spend GPU time on real data.

    python scripts/make_dummy_data.py            # writes data/dummy/
"""
from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bornova.splits import assign_splits  # noqa: E402

SENTENCES = [
    "এই বিষয়ে আপনার মত কী?",
    "সে বল নিয়ে খেলছে।",
    "কাল আমরা বাড়ি যাব।",
    "তার গায়ে অনেক বল।",
    "আমার মতো কেউ নেই।",
    "পাখি ডাক দিল।",
]


def scribble(text: str, rng: random.Random) -> np.ndarray:
    width = 24 * len(text) + rng.randint(0, 40)
    img = np.full((80, width), 255, np.uint8)
    x = 10
    for _ in text:
        pts = np.array([[x + rng.randint(0, 18), 20 + rng.randint(0, 40)] for _ in range(4)], np.int32)
        cv2.polylines(img, [pts], False, 0, thickness=rng.randint(1, 3))
        x += 24
    return img


def main(out_dir: str = "data/dummy", writers: int = 10, lines_per_writer: int = 8) -> None:
    rng = random.Random(0)
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    writer_ids = [f"W{i:02d}" for i in range(1, writers + 1)]
    split = assign_splits(writer_ids, val=0.2, test=0.2, seed=0)
    rows = []
    for w in writer_ids:
        for k in range(lines_per_writer):
            text = rng.choice(SENTENCES)
            name = f"images/{w}_L{k:02d}.png"
            cv2.imwrite(str(out / name), scribble(text, rng))
            rows.append({"image_path": name, "text": text, "writer_id": w, "source": "dummy", "split": split[w]})
    with open(out / "lines.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} lines to {out / 'lines.csv'}")


if __name__ == "__main__":
    main()
