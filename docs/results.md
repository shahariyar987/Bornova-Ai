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
