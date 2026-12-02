# KrishiRakshak - final results

Generated 2026-11-25 23:21 by scripts/run_all_phases.py. Every number below was produced by the scripts on this machine.

## Segmentation dataset

| split | images | crop instances | weed instances |
|---|---|---|---|
| train | 12247 | 0 | 18047 |
| val | 1342 | 0 | 2004 |
| test | 2390 | 0 | 3512 |

Weed-only model (CottonWeedDet12): crops are never detected, so they are never sprayed, but there is no explicit 'crop -> NO_SPRAY' output.

CottonWeedDet12 pseudo-masks (sam): 23563 instances OK, 3 failed, 3 images dropped.

## Detection + instance segmentation (test split)

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| box | 0.937 | 0.916 | 0.968 | 0.889 |
| mask | 0.934 | 0.909 | 0.956 | 0.744 |

Per-class mask mAP50-95: weed 0.744

Speed (ms/image): {'preprocess': 0.371876945933444, 'inference': 10.239361129091296, 'loss': 0.003754686190119348, 'postprocess': 3.6940551881199104}

## Semantic metrics (pixel level)

| source | mIoU | foreground mIoU | mean Dice | note |
|---|---|---|---|---|
| cwd12 | 0.909 | 0.833 | 0.951 | GT are SAM/ExG PSEUDO-LABELS -> agreement with pseudo-labels, not true accuracy |
| ALL | 0.909 | 0.833 | 0.951 | GT are SAM/ExG PSEUDO-LABELS -> agreement with pseudo-labels, not true accuracy |

## Classifier - original validation set

n = 1031, accuracy = 0.9670, macro-F1 = 0.9573, weighted-F1 = 0.9668

| threshold | coverage | accuracy on kept |
|---|---|---|
| 0.5 | 0.989 | 0.9725 |
| 0.6 | 0.969 | 0.9830 |
| 0.7 | 0.952 | 0.9898 |
| 0.8 | 0.927 | 0.9916 |
| 0.9 | 0.896 | 0.9946 |

## Classifier - FIELD crops (CottonWeedDet12 test, domain shift)

n = 3463, accuracy = 0.7109, macro-F1 = 0.5247, weighted-F1 = 0.7233

| threshold | coverage | accuracy on kept |
|---|---|---|
| 0.5 | 0.859 | 0.7846 |
| 0.6 | 0.790 | 0.8195 |
| 0.7 | 0.726 | 0.8488 |
| 0.8 | 0.645 | 0.8854 |
| 0.9 | 0.553 | 0.9243 |

## Not measured by this script (do these at the robot, README Phase 7/9/10)
- Calibration RMSE and ruler check (`calibrate_camera.py homography` / `verify`)
- Size/position error vs tape measure, spray-decision precision/recall on a known plot
- Live camera FPS (`evaluate.py runtime --camera 0`)

## Step log

| step | seconds | exit |
|---|---|---|
| P6a_eval_seg | 119.7 | 0 |
| P6b_eval_semantic | 154.8 | 0 |
| P6c_eval_classifier | 139.3 | 0 |
| P6d_eval_classifier_field | 91.0 | 0 |