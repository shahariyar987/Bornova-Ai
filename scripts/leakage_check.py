"""Fail loudly if test data leaked into training data. Run before every freeze.

    python scripts/leakage_check.py --lines data/processed/lines.csv
    python scripts/leakage_check.py --lines data/processed/lines.csv \
        --sentences lexicon/sentences.csv

Checks:
  1. no writer appears in more than one split of the lines CSV
  2. no sentence from the held-out test pool (sentences.csv rows with
     split=test) appears in training/validation line labels or in the
     Stage 2 training/validation sentences
Exit code 1 if anything leaks, so CI can block the merge.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bornova.splits import sentence_leaks, writer_overlap  # noqa: E402


def read(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", required=True, help="lines CSV (image_path,text,writer_id,source,split)")
    ap.add_argument("--sentences", help="Stage 2 sentences CSV with columns text,split")
    args = ap.parse_args()

    ok = True
    lines = read(args.lines)
    overlap = writer_overlap(lines)
    if overlap:
        ok = False
        print(f"FAIL: {len(overlap)} writers in more than one split, e.g. {list(overlap.items())[:5]}")
    else:
        print("ok: splits are writer-disjoint")

    if args.sentences:
        sents = read(args.sentences)
        test_pool = [s["text"] for s in sents if s["split"] == "test"]
        training_text = [r["text"] for r in lines if r["split"] != "test"]
        training_text += [s["text"] for s in sents if s["split"] != "test"]
        leaks = sentence_leaks(test_pool, training_text)
        if leaks:
            ok = False
            print(f"FAIL: {len(leaks)} test-pool sentences found in training data, e.g. {sorted(leaks)[:3]}")
        else:
            print(f"ok: none of the {len(test_pool)} test-pool sentences appear in training data")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
