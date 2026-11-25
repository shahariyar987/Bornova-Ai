# data/ (not in git)

Images and datasets live in the shared Google Drive and as private Kaggle
datasets, never in git. Keep this layout on every machine:

```
data/
  raw/
    bn-htrd/          # BN-HTRd as downloaded from Mendeley
    banglawriting/    # BanglaWriting as downloaded from Mendeley
    own/              # our scans, named W07_P1.png
  processed/
    images/           # cropped line images
    lines.csv         # image_path,text,writer_id,source,split
  dummy/              # fake data from scripts/make_dummy_data.py
```

`lines.csv` columns:

| column | meaning |
| --- | --- |
| image_path | path relative to `data/processed/` |
| text | what is actually written on the line (not what was asked) |
| writer_id | e.g. `BNHTRD_017`, `BW_102`, `OWN_W07`; prefix by source so IDs never clash |
| source | `bn-htrd`, `banglawriting`, `synthetic`, `own` |
| split | `train`, `val`, `test`; writer-disjoint (see scripts/leakage_check.py) |
