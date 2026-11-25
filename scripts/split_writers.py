"""Add or overwrite a writer-disjoint `split` column in a lines CSV.

    python scripts/split_writers.py data/processed/lines.csv --val 0.1 --test 0.1 --seed 42

Rows whose split is already "test" from your own collection can be protected
with --keep-test, so the 5 test writers stay fixed.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bornova.splits import assign_splits, writer_overlap  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-test", action="store_true", help="leave rows already marked test unchanged")
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    fixed = {r["writer_id"] for r in rows if args.keep_test and r.get("split") == "test"}
    free = [r["writer_id"] for r in rows if r["writer_id"] not in fixed]
    mapping = assign_splits(free, args.val, 0.0 if fixed else args.test, args.seed)
    for r in rows:
        r["split"] = "test" if r["writer_id"] in fixed else mapping[r["writer_id"]]

    bad = writer_overlap(rows)
    if bad:
        sys.exit(f"writer overlap after splitting: {bad}")
    with open(args.csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = Counter(r["split"] for r in rows)
    writers = Counter(split for _, split in {(r["writer_id"], r["split"]) for r in rows})
    for s in ("train", "val", "test"):
        print(f"{s:5s}  writers={writers[s]:4d}  lines={lines[s]}")


if __name__ == "__main__":
    main()
