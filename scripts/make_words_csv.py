"""Build words.csv (word image path + word text) from Mendeley BN-HTRd v4, for HTR training.

Usage (Colab):
    python scripts/make_words_csv.py --v4-zip "$FYDP/03_Data/BN-HTRd_v4.zip" \
        --split-csv "$FYDP/03_Data/bnhtrd_writer_split.csv" --out "$FYDP/03_Data/words.csv"
    (or --v4-dir /content/bnhtrd_v4 if BN-HTR_Dataset is already extracted there)

Rules (see docs/results.md, data notes):
  * text comes from Recognition_Ground_Truth_Texts/<n>/<n>.xlsx (Id = writer_page_line_word), all sheets;
  * an Id that has two different texts is dropped; empty texts are dropped;
  * a line is kept only if #word boxes == #word images == #texts (otherwise texts may be shifted);
  * writer 84 is excluded (84.xlsx is a copy of 8.xlsx);
  * writers with >= suspect_min bad lines are kept but flagged `suspect_writer`;
  * `ascii_digit` / `latin` flag texts with ASCII digits / Latin letters;
  * split comes from the writer-disjoint split CSV used for segmentation.
image_path is relative to the folder that contains BN-HTR_Dataset/. Images are not copied.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import zipfile
from collections import Counter

TOP = "BN-HTRd A Benchmark Dataset for Document Level Offline Bangla Handwritten Text Recognition (HTR)/"
IMG = (".jpg", ".jpeg", ".png")
ID = re.compile(r"^\d+_\d+_\d+_\d+$")
FIELDS = ["image_path", "word_text", "writer_id", "page_id", "line_idx", "word_idx", "source", "split", "flags"]


def stem(p: str) -> str:
    return os.path.splitext(os.path.basename(p))[0]


def line_of(word_id: str) -> str:
    return word_id.rsplit("_", 1)[0]


def extract_v4(v4_zip: str, dest: str) -> str:
    """Extract only BN-HTR_Dataset.zip from the Mendeley 'Download All' zip (skipped if already there)."""
    if not os.path.exists(os.path.join(dest, "BN-HTR_Dataset")):
        with zipfile.ZipFile(v4_zip).open(TOP + "BN-HTR_Dataset.zip") as f:
            zipfile.ZipFile(f).extractall(dest)
    return dest


def read_texts(gt_dir: str) -> list[tuple[str, str]]:
    """(id, text) from every sheet of every <n>/<n>.xlsx. calamine is used because some workbooks have broken styles."""
    import pandas as pd
    pairs = []
    for x in sorted(glob.glob(os.path.join(gt_dir, "*", "*.xlsx"))):
        for df in pd.read_excel(x, sheet_name=None, header=None, dtype=str, engine="calamine").values():
            df = df.dropna(how="all")
            if df.shape[1] < 2:
                continue
            for a, b in df.iloc[:, :2].itertuples(index=False):
                a = str(a).strip()
                if ID.match(a):
                    pairs.append((a, "" if pd.isna(b) else str(b).strip()))
    return pairs


def clean_texts(pairs: list[tuple[str, str]]) -> tuple[dict[str, str], set[str]]:
    """Keep the first text per Id; drop Ids that got two different texts, and empty texts."""
    first, conflict = {}, set()
    for i, t in pairs:
        if i in first and first[i] != t:
            conflict.add(i)
        first.setdefault(i, t)
    return {i: t for i, t in first.items() if i not in conflict and t}, conflict


def scan_v4(root: str) -> tuple[dict[str, str], dict[str, int]]:
    """Word-image paths (id -> path relative to root) and number of word boxes per line."""
    s = os.path.join(root, "BN-HTR_Dataset", "Segmentation_Images", "Words")
    words = {stem(p): os.path.relpath(p, root) for p in glob.glob(os.path.join(s, "*", "*", "*", "*"))
             if p.lower().endswith(IMG)}
    boxes = {}
    for t in glob.glob(os.path.join(s, "*", "*", "*.txt")):
        with open(t, encoding="utf-8", errors="replace") as f:
            boxes[stem(t)] = sum(1 for line in f if line.strip())
    return words, boxes


def load_split(split_csv: str) -> dict[str, str]:
    with open(split_csv, encoding="utf-8") as f:
        return {r["writer_id"]: r["split"] for r in csv.DictReader(f)}


def build_rows(text: dict[str, str], words: dict[str, str], boxes: dict[str, int], split_of: dict[str, str],
               suspect_min: int = 5, exclude_writers: tuple[str, ...] = ("84",)) -> tuple[list[dict], dict]:
    n_img, n_txt = Counter(map(line_of, words)), Counter(map(line_of, text))
    lines = set(boxes) | set(n_img)
    good = {ln for ln in lines if boxes.get(ln, 0) == n_img.get(ln, 0) == n_txt.get(ln, 0) > 0}
    bad = Counter(ln.split("_")[0] for ln in lines - good)
    suspect = {w for w, n in bad.items() if n >= suspect_min and w not in exclude_writers}
    rows = []
    for wid, rel in words.items():
        w, p, ln, k = wid.split("_")
        if w in exclude_writers or line_of(wid) not in good or wid not in text:
            continue
        t = text[wid]
        flags = [name for name, on in [("suspect_writer", w in suspect),
                                       ("ascii_digit", bool(re.search(r"[0-9]", t))),
                                       ("latin", bool(re.search(r"[A-Za-z]", t)))] if on]
        rows.append({"image_path": rel, "word_text": t, "writer_id": f"BNHTRD_{w}", "page_id": f"{w}_{p}",
                     "line_idx": int(ln), "word_idx": int(k), "source": "BN-HTRd_v4",
                     "split": split_of.get(f"BNHTRD_{w}", "?"), "flags": ";".join(flags)})
    rows.sort(key=lambda r: (r["writer_id"], r["page_id"], r["line_idx"], r["word_idx"]))
    info = {"words_total": len(words), "words_kept": len(rows), "lines": len(lines), "good_lines": len(good),
            "suspect_writers": sorted(suspect, key=int)}
    return rows, info


def write_csv(rows: list[dict], out) -> None:
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--v4-zip", help="Mendeley 'Download All' zip (BN-HTRd_v4.zip)")
    src.add_argument("--v4-dir", help="folder that already contains BN-HTR_Dataset/")
    ap.add_argument("--workdir", default="/content/bnhtrd_v4", help="where to extract when --v4-zip is used")
    ap.add_argument("--split-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suspect-min", type=int, default=5)
    a = ap.parse_args(argv)

    root = a.v4_dir or extract_v4(a.v4_zip, a.workdir)
    text, conflict = clean_texts(read_texts(os.path.join(root, "BN-HTR_Dataset", "Recognition_Ground_Truth_Texts")))
    words, boxes = scan_v4(root)
    rows, info = build_rows(text, words, boxes, load_split(a.split_csv), a.suspect_min)
    write_csv(rows, a.out)
    print(f"words {info['words_kept']} of {info['words_total']} | good lines {info['good_lines']} of {info['lines']} "
          f"| conflicting ids dropped {len(conflict)} | suspect writers {info['suspect_writers']}")
    print("split:", dict(Counter(r["split"] for r in rows)))
    print("flags:", dict(Counter(f for r in rows for f in r["flags"].split(";") if f)))
    print("written:", a.out)


if __name__ == "__main__":
    main()
