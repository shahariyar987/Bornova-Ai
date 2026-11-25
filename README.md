# Bornova-Ai
A Bangla HTR model that extracts Bangla handwritten text from image and generates IPA of homonym, homophone and homograph words from the text’s context.

## Project layout

- `bornova/configs/` contains experiment configurations.
- `bornova/data/` is local-only; keep raw, interim, and processed datasets out of git.
- `bornova/lexicon/` contains versioned lexicon and IPA reference material.
- `bornova/src/bornova/` contains the reusable Python package.
- `bornova/api/` and `bornova/app/` are service and demo entry-point locations.
- `bornova/scripts/` contains dataset and evaluation utilities.
- `bornova/tests/` contains automated tests.
- `bornova/notebooks/` is for exploration; reported results should come from reproducible scripts.

`bornova.text.normalize()` is the shared NFC and whitespace-cleanup function. Text metrics use that normalization before comparison.

Run the core tests from the repository root with:

```sh
PYTHONPATH=bornova/src python -m unittest discover -s bornova/tests
```
