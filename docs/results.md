# BornovaAI results log

Every number here must be reproducible from a config/notebook and a saved model.

## Line segmentation (Stage 1 front end)

Data: BN-HTRd page images (Hugging Face `shaoncsecu/BN-HTRd_Splitted`, CC BY 4.0),
re-split **writer-disjoint** (120 / 15 / 15 writers; pages 646 / 74 / 66).
Split file: Drive `FYDP/03_Data/bnhtrd_writer_split.csv`.
The original HF split is NOT writer-disjoint (71 of 75 test writers also in train).
13 pages had 255 line boxes labelled class 1 instead of 0; remapped to one class.

Metric: one-to-one box matching, precision / recall / F1 at IoU 0.5 and 0.7.

| Method | Split | P @0.5 | R @0.5 | F1 @0.5 | F1 @0.7 |
| --- | --- | --- | --- | --- | --- |
| Projection profile (no cleaning) | val | 0.813 | 0.889 | 0.849 | – |
| Projection profile + cleaning | val | 0.898 | 0.882 | 0.890 | 0.577 |
| YOLOv8s, 60 epochs, imgsz 1024 | val | 0.996 | 1.000 | 0.998 | 0.946 |

YOLOv8s training: pretrained `yolov8s.pt`, batch 8, mosaic 0, fliplr 0, degrees 2,
33 min on a Colab T4. Weights: Drive `FYDP/04_Runs/yolo_lines/v8s_e60/weights/best.pt`.
Test split: not evaluated yet (run once, at the end).

<!-- WORDSEG:START -->
## Word segmentation (inside line crops, then full pages)

Data: BN-HTRd line crops with word boxes, our writer-disjoint split (train 11,864 / val 1,351 / test 1,168 lines).
All word-box classes were merged into one class `word`. All settings below were chosen on **val**; the test split has **not** been used yet.

### Line crops, val (1,351 lines)

| Method | P@0.5 | R@0.5 | F1@0.5 | F1@0.7 | Centre-match F1 |
| --- | --- | --- | --- | --- | --- |
| Gap baseline v1 (gap 0.15 x band height) | 0.762 | 0.643 | 0.698 | 0.534 | - |
| Gap baseline v2 (band 0.35, gap 0.3 x median component height) | 0.746 | 0.697 | 0.721 | 0.547 | 0.828 |
| YOLOv8s, imgsz 1024, conf 0.35 | 0.908 | 0.924 | 0.916 | 0.774 | - |
| **YOLOv8s + aspect padding (min_ar 18)** | **0.924** | **0.932** | **0.928** | **0.788** | **0.973** |

Centre-match F1 counts a word as found when each box centre lies inside the other box, so it ignores how much margin the annotator drew. The gap between IoU-F1 and centre-match F1 is mostly label style: for writer BNHTRD_47, IoU-F1 is 0.763 but centre-match F1 is 0.993.

### Post-processing ablation (val, F1@0.5 / F1@0.7)

| Change | Setting | F1@0.5 | F1@0.7 | Kept? |
| --- | --- | --- | --- | --- |
| Aspect padding | min_ar 0 | 0.916 | 0.774 |  |
| Aspect padding | min_ar 6 | 0.920 | 0.778 |  |
| Aspect padding | min_ar 10 | 0.920 | 0.778 |  |
| Aspect padding | min_ar 14 | 0.926 | 0.786 |  |
| Aspect padding | min_ar 18 | 0.928 | 0.788 | yes |
| Aspect padding | min_ar 24 | 0.917 | 0.758 |  |
| Row filter (keep centre row) | tol 0.35 | 0.786 | 0.674 | no |
| Row filter (keep centre row) | tol 0.5 | 0.822 | 0.703 | no |
| Row filter (keep centre row) | tol 0.75 | 0.861 | 0.735 | no |
| Snap box to ink | pad 0 | 0.846 | 0.675 | no |
| Snap box to ink | pad 3 | 0.915 | 0.762 | no |
| Snap box to ink | pad 6 | 0.923 | 0.721 | no |
| Snap box to ink | pad 10 | 0.867 | 0.647 | no |

Row filter and snap-to-ink were tested on top of min_ar 14 (min_ar 18 was tried afterwards); both lowered F1 at every setting, so they were dropped.

### Error types on val (% of gold words)

| Error | Gap baseline v2 | YOLOv8s final |
| --- | --- | --- |
| Merged (2+ words in one box) | 7.1% | 1.5% |
| Split (one word in 2+ boxes) | 3.3% | 1.4% |
| Loose box (IoU 0.5-0.7) | 16.8% | 14.1% |
| Missed | 11.3% | 1.2% |
| Extra box | 4.4% | 1.5% |
| Extra small box | 1.9% | 0.0% |

### Full pages, val (72 of 74 pages; 2 skipped because line-crop count did not match)

| Pipeline | P@0.5 | R@0.5 | F1@0.5 | F1@0.7 | Centre-match F1 |
| --- | --- | --- | --- | --- | --- |
| Gold lines -> word YOLO | 0.923 | 0.930 | 0.926 | 0.777 | 0.972 |
| Line YOLO -> word YOLO | 0.916 | 0.928 | 0.922 | 0.762 | 0.970 |
| **Line YOLO -> word YOLO + de-duplication (final)** | 0.925 | 0.928 | 0.926 | 0.765 | 0.975 |

De-duplication removed 100 words that were detected in two neighbouring line crops.

### Robustness, full pages (val, F1@0.5; centre-match F1 in brackets)

| Corruption | Without deskew | With page deskew |
| --- | --- | --- |
| clean | 0.926 (0.975) | 0.924 (0.976) |
| rot5 | 0.896 (0.962) | 0.921 (0.973) |
| rot10 | 0.828 (0.913) | 0.922 (0.975) |
| noise | 0.912 (0.960) | 0.908 (0.965) |
| blur | 0.920 (0.970) | 0.919 (0.971) |
| jpeg | 0.926 (0.975) | 0.924 (0.976) |
| shadow | 0.927 (0.975) | 0.920 (0.974) |
| contrast | 0.918 (0.970) | 0.911 (0.972) |
| warp | 0.923 (0.974) | 0.918 (0.975) |

In this table 'with page deskew' straightens every page. Because it costs up to 0.007 on straight pages, the final pipeline straightens a page only when |angle| >= 1°.

Line detector alone on rotated pages (F1@0.5): ±5° 0.956 -> 0.970 with deskew, ±10° 0.933 -> 0.994 with deskew.

Corruptions: noise sigma 25, Gaussian blur sigma 1.5, JPEG quality 15, linear shadow to 45%, contrast x0.4, warp = smooth elastic field with amplitude 0.15 x text height (gold boxes moved with the same field). Rotations transform the original gold boxes once with the combined matrix.

### Final settings

- Training: `yolov8s.pt`, 8 random train lines stacked into one image (1,483 images, keeps DataLoader shuffle), imgsz 1280, batch 8, AdamW lr 0.002, mosaic 0, fliplr 0, degrees 3, shear 2, perspective 0.0005, hsv_v 0.4, scale 0.3, translate 0.05; best epoch 17 of 32 (early stop, patience 15), 1.0 h on a T4.
- Inference: imgsz 1024, conf 0.35, pad lines to width >= 18 x height; page deskew only if |angle| >= 1°; cross-line de-duplication (overlap >= 0.6 of the smaller box, keep the nearer line).
- Weights: Drive `FYDP/04_Runs/yolo_words/v8s_pack8_e60/weights/best.pt`. All numbers: `wordseg_val_summary.json`.

Known label issues: punctuation is boxed only where the source text has it; a word written with a visible gap but stored as one word (e.g. করোনাভাইরাস) has one gold box; box margins differ between annotators.
<!-- WORDSEG:END -->

<!-- TEST:START -->
## Test split (run once, 27 Nov 2026)

Run once with `notebooks/stage1_segmentation.ipynb` §10 after every setting was frozen on val. Test writers (15) never appear in train or val.

| Part | Test F1@0.5 | Test F1@0.7 | Test centre-match F1 | Val F1@0.5 |
| --- | --- | --- | --- | --- |
| Line detector, YOLOv8s (66 pages, 1,168 lines) | 0.992 | 0.884 | - | 0.998 |
| Words in line crops, gap baseline v2 | 0.744 | 0.600 | 0.830 | 0.721 |
| Words in line crops, YOLOv8s + padding | 0.933 | 0.813 | 0.968 | 0.928 |
| Full pipeline on pages (64 of 66 pages) | 0.937 | 0.791 | 0.975 | 0.924 |

Line detector on test: 1 missed line and 18 extra boxes out of 1,168 lines. Its F1@0.7 falls from 0.946 (val) to 0.884 (test): the lines are found, but box edges are less tight for the new writers.
Full-pipeline val numbers here use the final pipeline (deskew only if |angle| >= 1°); the small drop at IoU 0.7 on val (0.765 → 0.745) comes from rotating gold boxes with the page, while centre-match F1 is unchanged (0.976).
<!-- TEST:END -->

<!-- V2:START -->
## Version 2, day 1 (2026-11-28): BanglaWriting baseline and YOLO26 check

### BanglaWriting as a second external set
- 260 writers, one page each, 21,234 word boxes with text (Mendeley `r43wkvdk4w` v1, CC BY-NC 3.0); 52 scans and 208 phone photos per the paper; we use `raw`.
- Punctuation gets its own box, as in BN-HTRd (12.3% of BN-HTRd boxes are punctuation only), so no label conversion was needed.
- `*` marks struck-out words (450 alone, 261 with text). Main numbers exclude them; predictions centred on them are ignored.
- Writer-disjoint split train 160 / val 40 / test 60, seed 2026, frozen in `FYDP/03_Data/bw_split.csv`.

### Baseline: version-1 pipeline, unchanged (YOLOv8s lines + YOLOv8s words), `*` excluded

| split | pages | IoU0.5 P | R | F1 | centre P | R | F1 |
|---|---|---|---|---|---|---|---|
| train | 160 | 0.857 | 0.827 | 0.842 | 0.969 | 0.935 | 0.952 |
| **val** | 40 | 0.867 | 0.850 | **0.858** | 0.965 | 0.946 | **0.955** |
| test | 60 | 0.846 | 0.819 | 0.833 | 0.972 | 0.941 | 0.957 |
| all | 260 | 0.856 | 0.829 | 0.842 | 0.969 | 0.938 | 0.953 |

0.68 s per page on a T4. Recall is below precision on every split: missed words are the main error.
Test is recorded only; version-2 decisions use val.

### YOLOv8s vs YOLO26s word detector (BN-HTRd val, 1,351 line crops)
Same packed training images (rebuilt with the same seed: 1,483 images, 88,736 boxes), same settings, AdamW lr 0.002 for both,
evaluated with the notebook's §7–§8 cells in one session.

| | gap baseline | **YOLOv8s** | YOLO26s |
|---|---|---|---|
| mAP50 / mAP50-95 | – | 0.924 / 0.562 | 0.933 / 0.565 |
| best epoch / stopped / hours | – | 17 / 32 / 1.02 | 4 / 19 / 0.68 |
| chosen imgsz / conf / min_ar | – | 1024 / 0.35 / 18 | 1024 / 0.45 / 18 |
| word F1 @ IoU 0.5 | 0.721 | **0.928** | 0.919 |
| word F1 @ IoU 0.7 | 0.547 | **0.788** | 0.780 |
| centre-match F1 | 0.828 | **0.973** | 0.961 |
| extra / missed words (%) | 4.4 / 11.3 | **1.5 / 1.2** | 3.2 / 1.7 |

YOLO26s learns faster and is slightly higher on mAP, but at the operating confidence it gives twice as many extra boxes,
so it is slightly lower on our metrics. One seed each, so we only claim that YOLO26s gives no improvement here.
**YOLOv8s stays as the line-crop word detector.** Both will be compared again for page-level and OBB detection.
YOLOv8s numbers reproduced the version-1 report exactly.

Files: `04_Runs/banglawriting/bw_baseline_v8s.csv`, `04_Runs/banglawriting/v2_day1_summary.json`,
`04_Runs/yolo_words/y26s_pack8_e60/`, `03_Data/yolo_words_packed.zip`.
<!-- V2:END -->
