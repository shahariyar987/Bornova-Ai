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

## words.csv (word images + text for HTR)

Built from Mendeley BN-HTRd v4 by `scripts/make_words_csv.py` (not stored in git; kept on Drive at `FYDP/03_Data/words.csv`):

    python scripts/make_words_csv.py --v4-zip "$FYDP/03_Data/BN-HTRd_v4.zip" \
        --split-csv "$FYDP/03_Data/bnhtrd_writer_split.csv" --out "$FYDP/03_Data/words.csv"

Columns: `image_path, word_text, writer_id, page_id, line_idx, word_idx, source, split, flags`.
`image_path` is relative to the folder that contains `BN-HTR_Dataset/` (extract `BN-HTR_Dataset.zip` from the v4 zip).

Current build (27 Nov 2026): 106,154 of 108,181 word images (train 87,927 / val 10,237 / test 7,990), same
writer-disjoint split as segmentation. Dropped: 53 Ids with two different texts, lines whose number of boxes,
images and texts differ (296 of 14,384 lines), writer 84 (`84.xlsx` is a copy of `8.xlsx`).
Flags: `suspect_writer` (writers 8, 22, 43, 78, 104 have >= 5 mismatched lines; 5,818 words),
`ascii_digit` (1,712), `latin` (709). Texts are not Unicode-normalised.
