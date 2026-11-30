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

<!-- SEGV2-1:START -->
## Segmentation v2 (Stage 1), part 1: model choice and BanglaWriting baseline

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
<!-- SEGV2-1:END -->

<!-- SEGV2-2:START -->
## Segmentation v2 (Stage 1), part 2: orientation, page-level words, line layout

"Segmentation v2" is the second version of Stage 1 (line and word segmentation) only, not of BornovaAI as a whole.
Segmentation v1 = line detector → word detector inside line crops (sections above).

All numbers are on **val** (BN-HTRd val 72 pages + BanglaWriting val 40 pages, writer-disjoint). Test sets are untouched.
Code: `bornova.preprocess.{orient, phone_aug, page_words, layout, page_eval, seg_v2_pipeline}`; notebook §11.

### Pipeline
photo → orientation (0/90/180/270°, YOLOv8s-cls) → words on the whole page (YOLOv8s, imgsz 1280; second pass on a
2× canvas for very large writing; duplicate fragments removed) → lines by mutual nearest left/right neighbours,
a second grouping pass in a de-skewed coordinate frame, robust straight/quadratic fit per line → angle per word →
straightened crops in reading order → optional clean white page with matras aligned.
The page itself is never rotated by a small angle, so lines tilted in opposite directions or curved on one page are handled.

### Orientation classifier
| split | accuracy |
|---|---|
| val | 1.000 (456/456) |
| test (looked at once) | 0.998 (503/504; one r270 read as r090) |

Training data: every page × 4 quarter turns, phone-like augmentation (`phone_aug.ORIENT`). Best epoch 5, 39 min on T4.

### Page-level word detector vs segmentation v1 (val, IoU ≥ 0.5 one-to-one; struck-out words not scored)
| dataset | pipeline | IoU F1 | centre F1 |
|---|---|---|---|
| BN-HTRd | seg v1 (lines → words) | 0.926 | 0.975 |
| BN-HTRd | seg v2 (page) | 0.938 | 0.981 |
| BanglaWriting | seg v1 | 0.858 | 0.955 |
| BanglaWriting | seg v2 | 0.960 | 0.977 |

conf 0.35 (chosen on val). Speed on T4: seg v1 0.68 s/page, seg v2 0.03 s/page. Detector: val mAP50 0.953, best epoch 32 of 47, 1.95 h.
Caveat: seg v2 was trained on BanglaWriting train pages (other writers); seg v1 never saw BanglaWriting.

### Clean-up rules (val)
| setting | BN-HTRd IoU F1 | BanglaWriting IoU F1 |
|---|---|---|
| none | 0.938 | 0.960 (R 0.966) |
| + empty-box removal | – | 0.941 (deletes punctuation) |
| + border-box removal | – | 0.959 |
| **two scales + fragment removal (default)** | **0.938** | **0.962** (centre 0.980) |

Fragment removal needs the fragment to be ≥ 0.15 of the larger box's area, so a dari or comma next to a word is kept.
Segmentation favours recall; junk can be dropped later by HTR confidence or the lexicon.

### Lines and reading order (BN-HTRd val, F1 of neighbouring word pairs)
| condition | gold boxes | detector boxes | line order right |
|---|---|---|---|
| straight | 0.974 | 0.897 | 72/72 |
| ±5° | 0.974 | 0.899 | 72/72 |
| ±10° | 0.968 | 0.893 | 71/72 |
| wave warp (mild) | 0.974 | 0.898 | 72/72 |

The gap between the two columns is detection error, not grouping. On synthetic pages with mixed slopes and curved lines:
pair F1 0.996, line order 100/100, mean per-word angle error 0.71° (4.43° without straightening).

### Own phone photos (4, not a score)
All orientations right. Bangla words recovered in all four; remaining errors: a small fragment, a margin stroke,
small junk at the top edge. English letters are out of scope (the "i" in "Hi" was missed).

### Limits and next steps
* Junk boxes (ruled lines, red margins, underlines, page edges) → retrain the page detector with negative examples and zoom-in crops.
* Tilt beyond ~15° per line → oriented boxes (OBB).
* Ink of neighbouring lines inside a crop → masking.
* Fine-tune and learning curve on our own pages (group A), final single test run on BN-HTRd test, BanglaWriting test and group B.

### Tests
`tests/test_seg_v2_*.py`: layout on synthetic pages (mixed/opposite slopes, curves, 5–12° pages), fragment removal keeps
punctuation, two-scale union with a fake detector, orientation helpers, pipeline end to end with fake models, and a
pixel-exact check that `phone_aug` reproduces the 29 Nov dataset scripts (`tests/legacy/`).
<!-- SEGV2-2:END -->

<!-- SEGV2-3:START -->
## Segmentation v2 (Stage 1), part 3: page detector round 2

Round 1 of the page-level word detector had three failures on our own phone photos: pieces cut out of a word,
struck-out words detected as words, and margins / page edges detected as words. Round 2 changes only the training data.
All numbers are on **val**; test sets are untouched.

### Training data (`hard_aug.py`, `scripts/seg_v2_round2/`)
* Two classes: 0 word, 1 struck. BanglaWriting label `*` alone = struck (450); a word with a small correction such as
  `রপ্তানি*` stays a word (261). The first build counted both as struck; caught by eye and rebuilt with the same seeds.
* Per page: one near-clean version, two phone-like versions with synthetic strike-throughs, ruled lines, red margins
  and underlines (unlabeled), and one zoom-in crop (words 2-3x bigger; words cut by the window are painted out).
  Plus 160 pages with no words. 801 train pages → 3,364 images, 313,671 words, 6,455 struck.
* Fine-tuned from round 1 (same settings, seed 42), 35 epochs, early stop, 2.0 h on T4. Every epoch saved.

### Epoch choice
ultralytics picks the best epoch by the mean of both classes, so 74 struck boxes weigh as much as 13,017 words.
We chose by word IoU F1 on val instead: **epoch 31, conf 0.35, raw F1 0.9477** (round 1: 0.9431). From epoch 12 on all
epochs lie within 0.944–0.948, so the choice matters little; the chosen value is optimistic (picked on val).

### Round 1 vs round 2 (val, full pipeline: two scales + fragment removal; BanglaWriting `*` alone not scored)
| data | detector | IoU P | IoU R | IoU F1 | centre F1 | punctuation own box | struck words still boxed |
|---|---|---|---|---|---|---|---|
| BN-HTRd | round 1 | 0.941 | 0.936 | 0.938 | 0.982 | – | – |
| BN-HTRd | round 2 | 0.943 | 0.943 | **0.943** | 0.985 | – | – |
| BanglaWriting | round 1 | 0.960 | 0.964 | 0.962 | 0.980 | 311/336 | 57/74 (77%) |
| BanglaWriting | round 2 | 0.967 | 0.961 | **0.964** | 0.982 | 309/336 | **21/74 (28%)** |

**Hard val** (val pages with drawn margins, ruled lines, underlines and strike-throughs, phone-like; seeds differ from training,
but the marks come from the same generator, so this favours round 2):
| data | round 1 F1 | round 2 F1 | synthetic struck still boxed (r1 → r2) |
|---|---|---|---|
| BN-HTRd | 0.930 | **0.947** | 130/265 → 4/265 |
| BanglaWriting | 0.941 | **0.965** | 118/142 → 14/142 |

Boxes touching no word, 112 hard pages: 42 → 34.

### Marks cut off a word box
Share of matched words with > 1% of the word's ink outside the box (top / bottom / side), BN-HTRd:
round 1 0.4% / 0.9% / 1.9%, round 2 0.5% / 0.8% / 3.7%. The side increase was checked by eye: in most of the 214 cases
the **gold** box spans two words (e.g. "কর্মটির হিসেব") and round 2 splits them correctly; box width relative to gold is
unchanged (median 1.023 vs 1.025). So BN-HTRd gold contains merged-word boxes that penalise correct splitting.
One real error: round 2 sometimes splits a number into digits ("২৩"). BanglaWriting: side 2.4% → 2.0%.

### Own phone photos (not a score)
Fragments gone (`rub_hr_3`, `rub_hr_4`), margin stroke and page-edge junk gone (`rub_hr_4`, `rub_hr_5`), less top-edge
junk (`sh_hr_2`), nothing lost (`rub_hr_1`: 8/8 boxes). Still wrong: a word crossed out with one long diagonal stroke
(`rub_hr_1`) is not recognised as struck, and a long tail stroke ("বন্ধু") gets a low "struck" score.
A rule "drop a word box under a struck box with conf ≥ τ" saved only 4 of 74 struck words on val (best τ 0.20) and
would risk such words, so it is not used.

### Layout fix found on the photos
`rub_hr_5`: one steep line ("কি অবস্থা ?", the only line with 3 boxes) set the page skew for the whole page and split
the straight line above it. The de-skewed second grouping pass is now kept only when it gives fewer lines. Synthetic
skew tests (5/10/12°) unchanged; the reading-order numbers of part 2 should be re-measured with §11.7.

### Open
Punctuation merged into a word box ("আছে।") or doubled ("অবস্থা?" plus "?"); numbers split into digits; realistic
strike-throughs (long diagonal, scribbles) and long-tail negatives for round 3, best with real crossed-out words in our own pages.
<!-- SEGV2-3:END -->
