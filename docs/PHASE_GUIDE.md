# KrishiRakshak – weed segmentation, localisation and simulated precision spraying

> This is the step-by-step guide written before the full training run, so its status table is out of date. Current results are in [FINAL_REPORT.md](FINAL_REPORT.md).

```
Camera (1280x720) ─► YOLO11-seg (crop / weed instance masks + ByteTrack IDs)
                  ─► MobileNetV3-Small (existing 15-species weed classifier, unchanged)
                  ─► ground-plane homography (cm in robot frame, canopy size/area)
                  ─► spray decision + calculation (once per plant, safety interlocks)
                  ─► SIMULATED command: SPRAY_ON / NO_SPRAY   (no hardware is ever driven)
```

Read `docs/PHASE1-3_inspection_and_datasets.md` first. It covers what the existing model can and cannot do, why each dataset was chosen, and the measurement limits of a single camera.

## Status (be precise in your report)

| Component | State |
|---|---|
| All source code and configs (standalone Python + OpenCV, no ROS2) | Written. 26 unit tests pass (`pytest`). |
| Data chain (convert → SAM pseudo-masks → merge → validate → train → evaluate) | **Plumbing-tested on a tiny stand-in dataset on CPU.** The real datasets have not been run yet. |
| Classifier wrapper | Tested with random weights for shape and preprocessing parity. **Your real `.pth` is missing from the ZIP.** |
| Trained segmenter | **None yet.** You train it (Phase 5). No metrics exist until then. |
| Camera, GPU, FPS, calibration accuracy | **Not yet run on real hardware.** Needs your machine. |

## Folder layout
```
KrishiRakshak/
├── configs/pipeline.yaml            all runtime settings (camera, models, calibration, nozzle, spray)
├── configs/calib_points.example.yaml
├── models/classifier/               class_names.json (+ your mobilenet_v3_small_weeds.pth)
├── models/segmenter/                best.pt after training
├── datasets/                        put processed datasets here
├── legacy/agribot_ml_poc/           your original scripts + results, untouched
├── src/krishirakshak/
│   ├── camera/source.py             threaded capture, reconnect, video files
│   ├── segmentation/segmenter.py    YOLO-seg + tracking -> PlantInstance (mask, box, centroid, area)
│   ├── classification/classifier.py the existing MobileNetV3 + exact original preprocessing
│   ├── localization/ground.py       homography / nadir projection, size, parallax correction
│   ├── tracking/track_manager.py    per-plant memory, duplicate-spray prevention
│   ├── spray_control/spray.py       decision logic, spray calculation, simulated commands
│   ├── visualization/overlay.py     OpenCV overlay + HUD
│   ├── pipeline.py                  glue + standalone OpenCV app
│   └── yolo_io.py                   label/mask helpers
├── scripts/                         inspect, prepare, pseudo-mask, build, validate, train, evaluate, calibrate, run
├── tests/test_core.py
├── docs/                            Phase 1-3 report
├── requirements.txt
└── TROUBLESHOOTING.md
```

## 0. Setup (Windows or Ubuntu)
Use Python 3.11. Run all commands from the `KrishiRakshak` folder.

```bash
# Windows (PowerShell)
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
# Ubuntu
python3 -m venv .venv && source .venv/bin/activate

# 1) PyTorch WITH CUDA first (pick your CUDA at https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
#   expected: ... True NVIDIA GeForce RTX 4060 (Laptop GPU)
# 2) everything else
pip install -r requirements.txt
# 3) self-test (no GPU / data needed) - expected: "26 passed"
python -m pytest tests -q
```

---

## ⚡ Fastest path: ALL remaining phases with ONE command
On the laptop that has the RTX 4060 and the trained classifier:
1. No copying needed: pass the path of your existing `mobilenet_v3_small_weeds.pth` with `--classifier-weights` (it is copied into `models\classifier\` for you).
2. Download the Kaggle copy of CottonWeedDet12: https://www.kaggle.com/datasets/jawadulkarim117/cotton-weed-12-class (about 3 GB). Click **Download**, then right-click the `.zip` → **Extract All…** to e.g. `D:\data\cotton-weed-12-class`. You should then have `D:\data\cotton-weed-12-class\cotton_weed\test\images\...` (see "The Kaggle dataset" below).
3. Run (one line):
```bat
python scripts\run_all_phases.py --cwd12 "D:\data\cotton-weed-12-class" --classifier-weights "C:\path\to\AGRIBOT\agribot_ml_poc\models\mobilenet_v3_small_weeds.pth" --classifier-val-dir "C:\path\to\AGRIBOT\agribot_ml_poc\DATASET\val" --test-video "D:\data\clip.mp4"
```
This runs:
- the classifier check;
- CottonWeedDet12 conversion and SAM 2.1 masks;
- validation;
- YOLO11s-seg training;
- all evaluations;
- the runtime benchmark and demo video (if you give `--test-video`).

It writes **`runs/FINAL_REPORT.md`** with every metric. If it stops, fix the error and run the same command again: finished steps are skipped.
- Try it first in a few minutes: add `--limit 50 --epochs 3`. Check that the prepare step prints `detected format: yolo` and `12 class names from ...data.yaml`. Then delete `datasets/processed`, `datasets/krishi_seg`, `models/segmenter/best.pt` and `runs/` and do the full run.
- Default = **CottonWeedDet12 only** → a 1-class **weed** segmenter. Crops are simply not detected, so they are never sprayed. You will not see an explicit green "crop" box; add `--phenobench DIR` (or `--own-data DIR`) later if you want one.
- Still done by hand at the robot: calibration (Phase 7) and the live camera demo (Phase 9).

The sections below explain each phase separately.

## Phase 1 – verify the existing classifier  ✅ code ready · 🔴 USER ACTION
Copy `mobilenet_v3_small_weeds.pth` into `models/classifier/`, then:
```bash
python scripts/inspect_classifier.py --val-dir "C:/path/to/AGRIBOT/agribot_ml_poc/DATASET/val" --leak-check "C:/path/to/AGRIBOT/agribot_ml_poc/DATASET"
```
**Expected:**
- `loaded OK (strict)`
- the 15 classes
- `Recomputed accuracy ... 0.967x`
- a threshold table
- the number of near-duplicate groups across train/val

If accuracy differs a lot, the weights do not match the reported run. Send the output.

## Phases 2–3 – datasets  🔴 USER ACTION
See `docs/PHASE1-3_inspection_and_datasets.md` §6. You need to download:
- PhenoBench (7.6 GB): https://www.phenobench.org/data/PhenoBench-v110.zip
- CottonWeedDet12, Kaggle copy (about 3 GB, **used by default**): https://www.kaggle.com/datasets/jawadulkarim117/cotton-weed-12-class
  (The original Zenodo release, https://zenodo.org/records/7535814, 28.6 GB `.7z`, also still works with the same commands.)

### The Kaggle dataset (cotton-weed-12-class)
This is CottonWeedDet12 as re-published on Kaggle: the original photos downscaled by 4, plus 90° and 180° rotated copies (about 17,000 images), with YOLO `.txt` box labels and its own train/valid/test split. Expected layout after extracting (folder names above `images`/`labels` do not matter; the script searches everything below `--src`):
```
D:\data\cotton-weed-12-class\
  cotton_weed\
    train\images\*.jpg   train\labels\*.txt
    valid\images\*.jpg   valid\labels\*.txt      ("valid" is renamed "val")
    test\images\*.jpg    test\labels\*.txt
    data.yaml (or classes.txt)                    12 species names in class-id order
```
What the prepare step does with it:
- **All 12 species become one class, `weed`,** for the segmenter (as before). The species name of every box is kept in `boxes.json` and is only used to score the classifier on field crops (11 of the 12 species are in the classifier; Cutleaf Groundcherry is skipped).
- **Leakage check.** Files are named like `180_20210628_iPhoneSE_YL_4.jpg`, where the prefix is the rotation. If rotated copies of the same photo sit in different splits, the test set would contain training photos and all test metrics would look too good. In that case the script makes a **new 70/15/15 split by original photo** and prints `-> rotated copies of the same photo are spread over train/val/test; making a NEW split`. Otherwise it keeps Kaggle's split. Override with `--split-mode keep` or `--split-mode regroup` (also on `run_all_phases.py`). State in the report which split was used (`datasets/processed/cwd12/report.json → split_action`).
- **No `data.yaml` / `classes.txt` in the download?** It prints a warning. Segmentation still trains normally, but the field-crop classifier test is skipped. Open one label file and the Kaggle page to find the class order, then add e.g. `--class-names "Carpetweed,Eclipta,..."` (comma list in class-id order) and re-run with `--force P4a_prepare_cwd12`.
- Boxes stored as polygons are converted to their bounding box. Images without labels are skipped and counted in `report.json`.
- Because there are about 3× more images than the Zenodo release, SAM pseudo-masking and training take roughly 3× longer (SAM about 1–2 h on the 4060).

## Phase 4 – prepare and validate data
```bash
# CottonWeedDet12 (Kaggle YOLO copy or Zenodo VIA original - detected automatically)
#   -> resized images + single-class "weed" YOLO boxes + train/val/test split + boxes.json (species per box)
python scripts/prepare_cottonweeddet12.py --src "D:/data/cotton-weed-12-class" --out datasets/processed/cwd12
#   expected: "detected format: yolo", "12 class names from ...", "leakage check: ...",
#             "images per split: {...}" (about 17,000 images in total), "done -> ..."
#   quick trial first: add --limit 50

# Boxes -> instance PSEUDO-masks with SAM 2.1 (auto-downloads sam2.1_b.pt, GPU ~20-40 min)
python scripts/generate_pseudo_masks.py --data datasets/processed/cwd12
#   then OPEN datasets/processed/cwd12/qa/*.jpg and check the red masks hug the leaves
#   no GPU / SAM problems?  --method exg  (colour-only, weaker on overlapping plants)

# PhenoBench: human instance masks -> YOLO-seg (crop=0, weed=1)
python scripts/prepare_phenobench.py --src "D:/data/PhenoBench" --out datasets/processed/phenobench

# Merge into one 2-class dataset (crop, weed) and validate
python scripts/build_seg_dataset.py --source cwd12=datasets/processed/cwd12 --source phenobench=datasets/processed/phenobench --out datasets/krishi_seg
python scripts/validate_dataset.py --data datasets/krishi_seg/data.yaml
#   expected last line: "RESULT: OK"; look at datasets/krishi_seg/validation_samples/
```
If you annotated your own frames (strongly recommended), export them from CVAT or Roboflow as YOLO-seg with class names `crop` and `weed`. Put them in a folder with `images/{train,val,test}`, `labels/...` and a `data_seg.yaml`, then add `--source own=path/to/it`.

## Phase 5 – train the segmenter (RTX 4060)
```bash
python scripts/train_segmenter.py --data datasets/krishi_seg/data.yaml
#   default yolo11s-seg, imgsz 1024, AutoBatch, AMP, early stop (patience 25), max 120 epochs
#   out of memory?  --imgsz 768 --batch 4      faster/lighter: --model yolo11n-seg.pt
#   resume:        --resume runs/segment/krishi_seg/weights/last.pt
```
**Expected:**
- per-epoch box and mask mAP lines;
- at the end, `best weights copied to models/segmenter/best.pt`;
- curves and a confusion matrix in `runs/segment/krishi_seg/`.

Training time depends on the data; expect several hours, and send the final metrics table.

## Phase 6 – evaluate (this produces the numbers for your report)
```bash
python scripts/evaluate.py seg --data datasets/krishi_seg/data.yaml --split test          # box+mask P, R, mAP50, mAP50-95
python scripts/evaluate.py semantic --data datasets/krishi_seg/data.yaml --split test     # IoU, mIoU, Dice per source
python scripts/evaluate.py classifier --dir "C:/.../agribot_ml_poc/DATASET/val"           # acc, P/R/F1, confusion
python scripts/evaluate.py classifier-crops --boxes datasets/processed/cwd12/boxes.json --split test   # FIELD crops
```
How to read the results:
- `classifier-crops` gives the honest classifier number on field data, because those images were never seen in training. Use its threshold table to choose `classifier.confidence_threshold`.
- `semantic` results for CottonWeedDet12 are labelled *pseudo-label agreement*. Only the PhenoBench (and your own) rows are true mask accuracy.

## Phase 7 – calibrate the camera (physical localisation)
Mount the camera **at its final height and angle** first. Measure the camera height and the nozzle position, then follow the docstring in `scripts/calibrate_camera.py`:
```bash
python scripts/calibrate_camera.py capture --out runs/calib_frame.png
copy configs\calib_points.example.yaml configs\calib_points.yaml      # then edit with YOUR measured cm values
python scripts/calibrate_camera.py homography --image runs/calib_frame.png --points configs/calib_points.yaml
python scripts/calibrate_camera.py verify --image runs/calib_frame.png    # click both ends of a ruler
```
**Expected:**
- the homography step prints the RMSE in cm (use ≥5 points; aim for < 1 cm);
- `verify` prints distances that match your ruler to within about 1 cm.

Then set `localization.mode: homography`, plus `nozzle.*`, `robot.speed_mps` and `localization.camera_height_cm` in `configs/pipeline.yaml`.

## Phase 8 – spray logic (already implemented, configure it)
`configs/pipeline.yaml → spray / nozzle`. These quantities are kept separate:
- **Target area** comes from calibration.
- **Spray volume** = flow × duration.
- **Duration**: moving robot = (target length + 2 × margin) / speed; stationary = carrier volume × area / flow.
- **Flow rate** is something you measure: collect water from the nozzle for 30 s.
- **Product rate and concentration** come **only from a product label**. They stay `null` / "NOT CONFIGURED" until you fill them in, and no dose is invented.

Safety interlocks:
- spray requires *weed* role + confident species + min track hits + inside the spray zone + inside nozzle reach;
- size limits, cooldown, max events per minute;
- duplicate radius (never the same spot twice);
- one event per track;
- `HARDWARE_OUTPUT_ENABLED = False` is hard-coded.

## Phase 9 – run it
```bash
python scripts/run_camera.py                     # live camera (index in config)   --camera 1 for another
python scripts/run_camera.py --record            # also writes runs/session_*/processed.mp4
python scripts/run_video.py --video myclip.mp4   # test on a recorded video (--fast = every frame)
python scripts/run_video.py --video myclip.mp4 --speed 0.3   # simulate robot moving at 0.3 m/s
```
**Keys:** `p` pause/resume · `s` simulated spraying on/off · `c` screenshot · `r` record on/off · `q`/`Esc` quit.

**Colours:**
- red = confirmed weed
- magenta = simulated spray in progress
- green = crop
- yellow = uncertain or still confirming
- grey = not targeted

The HUD shows FPS, segmenter, classifier and end-to-end latency, plants, valid targets and sprays. Every decision is printed once, in this format:
```
WEED DETECTED
Track ID: 7
Segmenter class: weed (0.88)
Species: PalmerAmaranth
Confidence: 0.931
Bounding Box: [512, 300, 640, 410]
Centroid: [575.2, 352.8] px
Mask Area: 8120 px
Estimated Physical Size: 9.8 cm (along travel) x 8.1 cm (across), canopy area 52.4 cm2  [ESTIMATE: ...]
Target Position: X=41.3 cm, Y=-2.0 cm (robot frame)
Simulated Spray Volume: ... mL (applied rate ... L/ha)
Spray Duration: ... s
Spray Delay: 2.00 s  (fixed delay from config (stationary))
COMMAND: SPRAY_ON in 2.00 s for 0.20 s  [SIMULATED]
------------------------------------------------------------
[12:01:05.163] COMMAND: VALVE_OPEN  track 7 (PalmerAmaranth) after 2.00 s delay, for 0.20 s  [SIMULATED]
[12:01:05.371] COMMAND: VALVE_CLOSE  track 7 (PalmerAmaranth)  [SIMULATED]
```
(The values above only illustrate the format; they are not results.)

Logs are written to `runs/session_*/`: `events.jsonl` (one line per decision) and `timing.csv` (per-frame latency).

Missing classifier weights but want to see segmentation? Add `--allow-missing-classifier`. Every weed then becomes NO_SPRAY.

### Spray delay and the live "show grass to the camera" demo
For each weed the timeline is:
```
weed confirmed (after min_track_hits frames) -> wait SPRAY DELAY -> VALVE_OPEN -> wait SPRAY DURATION -> VALVE_CLOSE
```
| Situation | Spray delay | Spray duration |
|---|---|---|
| Stationary demo (`robot.speed_mps: 0`) or not calibrated | `spray.fixed_delay_s` (default 2.0 s, or `--delay X`) | `uncalibrated_pulse_s` (0.2 s), or label carrier volume x area / flow if calibrated |
| Robot moving + calibrated (`delay_mode: auto`) | distance to nozzle / speed - duration/2 - valve latency | (weed length + 2 x margin) / speed |

Example (moving): a weed 70 cm in front of the nozzle, robot at 0.5 m/s, pulse 0.2 s, latency 0.05 s → delay = 1.40 - 0.10 - 0.05 = **1.25 s**. A bigger weed gets a *longer* pulse, not a stronger mix.

**Live demo:**
```bat
python scripts\run_camera.py --delay 2
```
What happens:
- Hold one clump of grass (or a potted weed) about 30–50 cm under or in front of the camera, against soil or plain ground.
- After about 3 frames it prints the `WEED DETECTED ... COMMAND: SPRAY_ON in 2.00 s for 0.20 s` block.
- 2 s later the overlay turns magenta and the terminal prints `[time] COMMAND: VALVE_OPEN ...`, then `VALVE_CLOSE`.
- Each clump fires once only. Move it out of view and back in to re-trigger (it becomes a new track; keep `duplicate_radius_cm` small when stationary).

Caveats and tips:
- Grass is only recognised as the classes the model knows: Crabgrass, Goosegrass or Nutsedge.
- Lawn grass that looks unlike these will print `UNCERTAIN ... NO_SPRAY`. For the demo you may lower `classifier.confidence_threshold` (e.g. 0.5), but say so in the report.
- A dense lawn may be segmented as one big blob. Show separate clumps.
- Press `s` to cancel spraying: pending sprays print `SPRAY_CANCELLED`.

## Phase 10 – testing and evaluation procedure (what to put in the report)
1. **Unit tests:** `pytest tests -q` → 26 passed.
2. **Classifier:**
   - in-distribution (`evaluate.py classifier`);
   - field crops (`classifier-crops`).
   Report both, along with the confusion matrices.
3. **Segmenter:** report box and mask mAP50 / mAP50-95 / P / R on the test split, and IoU / mIoU / Dice per source. State clearly which numbers come from pseudo-labels.
4. **Localisation:**
   - Place 5 objects of known size (e.g. 5 cm paper squares) at different image positions.
   - Run the camera and compare the printed size and position with a tape measure.
   - Report the mean absolute error in cm, and repeat at 2 camera heights.
5. **Spray logic:**
   - Record a video passing over 10 known weeds and 5 crop plants with `--speed` set.
   - Count SPRAY_ON per weed (should be exactly 1), NO_SPRAY for crops, and missed weeds.
   - Report precision and recall of spray decisions. Check `events.jsonl` for duplicates.
6. **Runtime:**
   - `python scripts/evaluate.py runtime --video myclip.mp4 --frames 300`, then again with `--camera 0`.
   - Report throughput FPS, p50/p95 latency of each stage, and peak GPU memory.
7. **Robustness:** unplug and replug the camera during a run (it should recover), and test in shade vs sun.

Never report a number that a script did not produce.

## Licences
- CottonWeedDet12: CC BY-NC 4.0. The Kaggle copy is marked MIT, but it is derived from the CC BY-NC original, so treat it as non-commercial and cite both the Kaggle page and Dang et al. (2023).
- PhenoBench: CC BY-SA 4.0 on the website; the zip README says BY-NC-SA, so treat it as non-commercial.
- CropAndWeed: non-commercial.
- Ultralytics: AGPL-3.0.
- Academic use is fine. Cite every dataset in your report.
