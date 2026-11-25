# BornovaAI

Bangla handwritten text → text → context-aware IPA for ambiguous words.
Final Year Design Project, United International University.

## Quick start (laptop)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
pip install -e .
pytest                             # all tests should pass
python scripts/make_dummy_data.py  # fake data for a smoke test
python -m bornova.htr.train --config configs/smoke.yaml
```

## Layout

| Path | What | Owner |
| --- | --- | --- |
| `src/bornova/text.py` | the one normalization function | everyone uses it |
| `src/bornova/metrics.py` | CER, WER, accuracy, macro-F1 | Saba |
| `src/bornova/charset.py` | text ↔ CTC ids | Shahariyar |
| `src/bornova/htr/` | Stage 1: dataset, augmentation, model, training, prediction | Shahariyar (augment: Joya) |
| `src/bornova/splits.py`, `scripts/split_writers.py`, `scripts/leakage_check.py` | writer-disjoint splits, leakage checks | Saba |
| `src/bornova/lexicon.py`, `lexicon/` | lexicon loader and data | Rubayet |
| `src/bornova/stage2/` | Stage 2: detector (classifier and IPA mapper to come) | Rubayet |
| `configs/` | one YAML per experiment | whoever runs it |

## Team rules

- Never push to `main` directly: branch → pull request → one teammate reviews.
- Every reported number comes from a logged run (W&B) and a config in `configs/`.
- Data never goes in git. See `data/README.md`.
- Only the evaluation lead runs the test split, once per frozen model.
