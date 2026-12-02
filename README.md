# Precise Herbicide Spraying AgriBot

Weed **detection and instance segmentation** on a **live camera** feed, built for precise herbicide spraying: find each weed, name its species, locate it, and decide whether and how long to spray it.

> **Spraying is simulated.** The system prints and logs `SPRAY_ON` / `NO_SPRAY` commands. No spray hardware is driven.

The project is named **KrishiRakshak** in the source code. This repository currently holds the project overview only; the source code and model weights are not uploaded here yet.

## Pipeline

```
Live camera (1280x720)
  -> YOLO11s-seg            weed instance masks and boxes
  -> ByteTrack              one ID per plant across frames
  -> MobileNetV3-Small      weed species (15 classes)
  -> Ground-plane homography   position and size in cm (needs calibration)
  -> Spray decision         once per plant, with safety interlocks
  -> Simulated command      SPRAY_ON / NO_SPRAY
```

## Datasets

| Dataset | Used for | Contents |
|---|---|---|
| **CottonWeedID15** | Species classification | 5,187 images, 15 weed species, split 80/20 into train and validation |
| **CottonWeedDet12** (Kaggle copy) | Detection and segmentation | 15,979 images after preparation, 12 species merged into one `weed` class |

**CottonWeedID15 classes:** Carpetweeds, Crabgrass, Eclipta, Goosegrass, Morningglory, Nutsedge, PalmerAmaranth, Prickly Sida, Purslane, Ragweed, Sicklepod, SpottedSpurge, SpurredAnoda, Swinecress, Waterhemp.

**CottonWeedDet12 segmentation split:**

| Split | Images | Weed instances |
|---|---|---|
| Train | 12,247 | 18,047 |
| Validation | 1,342 | 2,004 |
| Test | 2,390 | 3,512 |

CottonWeedDet12 provides bounding boxes only. The instance masks used for training were generated from those boxes with **SAM 2.1**, so they are pseudo-labels, not hand-drawn masks.

Downloads: [Kaggle copy](https://www.kaggle.com/datasets/jawadulkarim117/cotton-weed-12-class), [original Zenodo release](https://zenodo.org/records/7535814).

## Results

### Detection and instance segmentation (YOLO11s-seg, test split)

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box | 0.937 | 0.916 | 0.968 | 0.889 |
| Mask | 0.934 | 0.909 | 0.956 | 0.744 |

Pixel level: mIoU 0.909, foreground mIoU 0.833, mean Dice 0.951.

Mask and pixel-level scores measure agreement with the SAM pseudo-masks, not accuracy against human annotation.

Model time on the test split was about 10.2 ms inference plus 3.7 ms post-processing per image. This is not end-to-end live camera FPS, which has not been benchmarked.

### Species classification (MobileNetV3-Small)

| Evaluation set | Images | Accuracy | Macro-F1 |
|---|---|---|---|
| CottonWeedID15 validation | 1,031 | 96.7% | 0.957 |
| Field crops cut from CottonWeedDet12 test | 3,463 | 71.1% | 0.525 |

- The 96.7% figure is optimistic: the validation set was also used to pick the best epoch, there is no separate test set, and a check found 9 groups of near-duplicate photos to review across the split.
- The field-crop figure shows the domain shift to be expected on new images. Raising the confidence threshold to 0.9 gives 92.4% accuracy on the 55.3% of crops that pass it.

## Live camera

The live pipeline reads a USB camera, draws masks and track IDs, and prints one decision per plant:

- **Colours:** red = confirmed weed, magenta = simulated spray in progress, yellow = uncertain or still confirming, grey = not targeted
- **Keys:** `p` pause, `s` simulated spraying on/off, `c` screenshot, `r` record, `q` / `Esc` quit
- **Logs:** every decision goes to `events.jsonl`, per-frame latency to `timing.csv`

```powershell
python scripts\run_camera.py --delay 2
```

A recorded video can be used in place of the camera:

```powershell
python scripts\run_video.py --video myclip.mp4
```

Two configurations are used: `configs/pipeline.yaml` (stricter: detection confidence 0.35, species confidence 0.70) and `configs/demo.yaml` (more permissive for live demonstrations: 0.15 and 0.30).

## Spray logic

A plant is sprayed only if it is a weed, its species is confident enough, it has been tracked for several frames and it lies inside the spray zone. Further interlocks:

- one spray event per tracked plant
- cooldown and a maximum number of events per minute
- target size limits and duplicate-position suppression (when calibrated)
- hardware output disabled in code

Flow rate and valve latency are placeholder values. Product rates are left unconfigured and must come from a product label.

## Setup

These steps apply to the project source folder. Python 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

Install PyTorch with CUDA first (see [pytorch.org](https://pytorch.org/get-started/locally/)):

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

```powershell
pip install -r requirements.txt
```

```powershell
python -m pytest tests -q
```

Main dependencies: Ultralytics (YOLO11, SAM 2.1, ByteTrack), PyTorch, OpenCV, NumPy, scikit-learn.

## Project structure (source folder)

```
configs/                 runtime, demo and calibration settings
scripts/                 data preparation, training, evaluation, calibration, live run
src/krishirakshak/
  camera/                threaded capture and reconnect
  segmentation/          YOLO-seg and tracking
  classification/        MobileNetV3 species classifier
  localization/          pixel to ground-plane coordinates
  tracking/              per-plant memory
  spray_control/         decision and spray calculation
  visualization/         overlay and HUD
tests/                   unit tests (26)
```

## Limitations and next steps

- The segmenter knows only `weed`. It has no explicit crop class.
- Physical calibration error, size and position accuracy, spray-decision precision and recall, and live FPS still need to be measured on the robot.
- Hand-annotated field frames would give true mask accuracy and reduce the domain gap.
- Real nozzle and valve control is not implemented.

## Licences

- CottonWeedDet12 is released under CC BY-NC 4.0 (non-commercial). Cite Dang et al. (2023).
- Cite CottonWeedID15 when using it, and follow the terms of its source.
- Ultralytics is licensed under AGPL-3.0.

## Author

[NavyaAbrol23](https://github.com/NavyaAbrol23)
