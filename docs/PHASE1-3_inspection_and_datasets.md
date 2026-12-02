# KrishiRakshak – Phases 1–3: Model inspection and dataset plan

Prepared 25 Nov 2026. Everything marked **VERIFIED** was checked by reading files or running code. **UNVERIFIED** items need you to run something on your machine.

---

## 1. Requirements, restated

The goal is to add spatial perception to an existing weed **species classifier**. The full chain is:
720p camera → separate each plant (an instance mask per plant) → name the weed species with the existing MobileNetV3 → convert pixels to cm on the ground → decide whether and how long to spray → print a **simulated** command, once per plant.

The pipeline must also:
- run as a standalone Python + OpenCV program (ROS2 integration postponed by decision; `Pipeline.process()` is frame-in/results-out so a node can be added later);
- stay honest about what the system can and cannot measure;
- never touch spray hardware in this phase.

---

## 2. What the uploaded ZIP contains (VERIFIED)

| File | What it is |
|---|---|
| `split_dataset.py` | 80/20 random split, per class, `random.seed(0)`, of `CottonWeedID15` into `DATASET/train` and `DATASET/val`. There is **no test split**. |
| `train_mobilenet.py` | The actual training script. It uses torchvision `mobilenet_v3_small(weights="IMAGENET1K_V1")` with `classifier[3]` replaced by `Linear(1024, 15)`. Settings: Adam lr 1e-3, StepLR(4, 0.5), 8 epochs, batch 32. It keeps the epoch with the best val accuracy and saves `models/mobilenet_v3_small_weeds.pth` (plain `state_dict`). |
| `train_mobilenet_v2.py` | **Empty file (0 bytes).** |
| `evaluate.py` | Reloads the model, recomputes val accuracy, and writes the confusion matrix and `eval_results.json`. |
| `generate_predictions.py` | Annotates 10 val images (8 correct, 2 wrong). |
| `class_names.json` | The 15 classes (alphabetical `ImageFolder` order, see below). |
| `training_history.json` | 8 epochs of loss and accuracy. |
| `results/` | `confusion_matrix.png`, `training_curves.png`, `eval_results.json` (1,031 val predictions with confidences), and 14 annotated images. |

**The 15 classes, from the artefact itself:** Carpetweeds, Crabgrass, Eclipta, Goosegrass, Morningglory, Nutsedge, PalmerAmaranth, Prickly Sida, Purslane, Ragweed, Sicklepod, SpottedSpurge, SpurredAnoda, Swinecress, Waterhemp. All 15 are **weeds**. There is no crop class.

**Exact inference preprocessing** (the val transform, reused unchanged in `src/krishirakshak/classification/classifier.py`):
`PIL RGB → Resize(256) → CenterCrop(224) → ToTensor → Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])`

### 2.1 Missing file: the trained weights ⚠️
`models/mobilenet_v3_small_weeds.pth` is referenced by `evaluate.py` but **is not in the ZIP**. Without it, nothing can be classified. It should still be on the PC that trained it, under `C:\path\to\AGRIBOT\agribot_ml_poc\models\`. See **USER ACTION 1** below.
If it is truly lost, `legacy/agribot_ml_poc/train_mobilenet.py` retrains it in a few minutes on the RTX 4060. That is the only case where retraining is justified.

### 2.2 What the 96.7% actually means (computed from `eval_results.json`)
- 0.9670 = 997/1031 correct on the **validation set**. That same set was used to pick the best epoch (epoch 6 of 8; the final epoch scored 0.9554). With no separate test set, 96.7% is a slightly **optimistic** estimate.
- Macro-F1 = **0.957**. The weakest classes are the ones with few val images: SpurredAnoda (F1 0.917, n=12), Crabgrass (0.927, n=22) and Prickly Sida (0.939, n=25).
- Confidence is informative. Correct predictions average 0.973 confidence and wrong ones 0.647. At a 0.70 threshold, **95.2%** of val images are kept and **99.0%** of those are correct. That is why `configs/pipeline.yaml` uses 0.70 as its starting threshold, but this holds **only in-distribution** (see 2.3).
- Several file names end in "(2)" or "(3)", so near-duplicate photos may sit on both sides of the split. `scripts/inspect_classifier.py --leak-check` checks this on your machine (UNVERIFIED).

### 2.3 What the classifier can and cannot do
| Can | Cannot |
|---|---|
| Name one of 15 cotton-field weed species in a photo framed around **one** plant | Find plants in a full frame, or separate several plants (it outputs one label per image) |
| Give a softmax confidence that is useful for rejection | Recognise a **crop**: a cotton plant will be forced into one of the 15 weed names |
| Run very fast (2.5 M parameters) | Say "unknown species": that is only possible through a confidence threshold, which is not a guarantee |

**Domain gap:** CottonWeedID15 photos are handheld, top-down shots with one weed filling the frame (see `legacy/.../results/annotated_predictions`). Crops cut from a 720p robot camera will be smaller, blurrier and differently lit. The 96.7% figure **will not transfer automatically**. `scripts/evaluate.py classifier-crops` measures this honestly on real field boxes from CottonWeedDet12.

---

## 3. Dataset research (Phase 2)

### What we need
1. **Per-plant instance masks.** Without them we cannot separate touching plants or measure area.
2. **Crop-versus-weed labels.** This is the safety-critical part, because the classifier cannot do it.
3. **Field imagery** close to our camera view.

Species labels are optional, since the existing classifier already provides them.

### Comparison (annotations verified against the dataset pages/papers)

| Dataset | Images | Classes | Boxes | Masks | Crop vs weed | Format | Licence | Verdict |
|---|---|---|---|---|---|---|---|---|
| **CottonWeedDet12** | 5,648 | 12 cotton weeds | ✅ 9,370 | ❌ | ❌ weeds only | VIA JSON (+YOLO txt) | CC BY-NC 4.0 | **PRIMARY** – same cotton weeds, real field scenes |
| **PhenoBench** | 1,407 train + 772 val (+ hidden test) | crop (sugar beet), weed | derivable | ✅ **human instance masks** | ✅ | 16-bit PNG | CC BY-SA 4.0 | **PRIMARY** – real masks and crop/weed |
| CropAndWeed | 8,034 | 74 species | ✅ | semantic only | ✅ | CSV + PNG | custom non-commercial | Optional third source |
| DeepWeeds | 17,509 | 8 Australian weeds | ❌ | ❌ | ❌ | labels.csv | CC BY 4.0 | ✗ classification only (duplicates our task) |
| Plant Seedlings (Aarhus) | ~960 plants | 12 species | ❌ | auto-segmented only | partly | folders | — | ✗ single-plant crops, lab-like |
| CWFID | 60 | carrot, weed | — | ✅ | ✅ | PNG | — | ✗ too small (good only as a sanity test) |
| WeedMap | 18,746 tiles | crop, weed | ❌ | semantic | ✅ | PNG | — | ✗ UAV multispectral, ~1 cm GSD: no individual plants |

Notes and evidence:
- **CottonWeedDet12.** "5648 RGB images of 12-class weeds that are common in cotton fields in the southern U.S. states, with a total of 9370 bounding boxes". The classes are "Waterhemp, MorningGlory, Purslane, SpottedSpurge, Carpetweed, Ragweed, Eclipta, PricklySida, PalmerAmaranth, Sicklepod, Goosegrass, CutleafGroundcherry", so **11 of 12 match our classifier**. Licence: "Creative Commons Attribution Non Commercial 4.0 International (CC BY-NC 4.0)".
  - Known quirk: "The YOLO txt files total 9,388 boxes, while the VIA JSON totals 9,370." Our converter uses the JSON.
  - Size warning: the only file is "CottonWeedDet12.7z, 28.6 GB".
  - It has **boxes only, no masks**, so we create masks from the boxes with SAM 2.1 (section 4).
- **PhenoBench.** The pixels are labelled "background (0), crop (1), weed (2), and two partial-crop classes (3 and 4)", and "plant_instances: Pixel-wise instance masks for crops and weeds, where IDs above 0 mark distinct instances." Images are "1024 × 1024 pixels", with "1,407 training and 772 validation" images. Licence per the site: "Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)", although "the README.MD bundled inside the downloaded PhenoBench-v110.zip (v1.1.0) instead states CC BY-NC-SA 4.0". Treat it as non-commercial to be safe.
  - Caveat: the crop is sugar beet, not cotton, and the images are UAV top-down. The data teaches "crop-like rosette vs weed" and gives *real* mask supervision, but it does **not** teach the model what cotton looks like.
- **CropAndWeed.** It provides "labeled bounding boxes, semantic masks and stem positions are provided for about 112k instances in more than 8k high-resolution images", but the official page does not mention instance masks. It is "released to academic and non-academic entities for non-commercial purposes." It is a good optional third source; instances can be derived as box ∩ semantic mask.
- **DeepWeeds.** It has "17,509 images capturing eight different weed species native to Australia" with image-level labels only. That is a pure classification dataset, which duplicates what we already have.
- **Plant Seedlings.** Its masks come with the warning "segmentation was made automatically, and should not be considered ground truth."
- **CWFID.** It "comprises 60 top-down field images of carrots", which is far too small to train on.
- **WeedMap.** It is a "Multispectral UAV dataset over sugar beet fields" with "~1 cm GSD", so individual seedlings cover only a few pixels.

### Recommendation (Phase 3)
Train **one YOLO11-seg model with 2 classes {crop, weed}** on:
1. **CottonWeedDet12**, with boxes turned into SAM 2.1 **pseudo-masks** (class weed). This covers the right weeds in the right fields.
2. **PhenoBench**, with human instance masks (classes crop and weed). This gives real mask supervision and teaches the crop/weed concept.

The segmenter decides **crop vs weed**. The MobileNetV3 then names the **species** of each weed. Sprayed only if both agree (weed role + confident species).

**Gap you must close for a cotton demo:** neither public dataset labels *cotton* plants as crop. To show "crop → NO_SPRAY" on real cotton (or whatever crop you use in the demo), annotate **150–300 frames from your own camera** with polygons for crop and weed. Free tools: CVAT, or Roboflow's free tier with SAM-assisted clicking. Export to YOLO-seg and add it as a third `--source` to `build_seg_dataset.py`. This is also the best fix for the domain gap.

---

## 4. Why YOLO11-seg (architecture choice)

| Option | Speed on RTX 4060 (720p) | Notes |
|---|---|---|
| **YOLO11s-seg** (chosen) | real-time class | One-stage instance seg, AMP, trains in hours on 8 GB, built-in ByteTrack tracking, exports to ONNX/TensorRT later |
| YOLO11n-seg | fastest | Fallback if FPS is low; lower mask quality |
| Mask R-CNN (R50-FPN) | several times slower | Better masks on overlapping plants, but heavy for 8 GB and too slow for the live demo |
| SAM 2 at runtime | too slow per frame | Used **offline** only, to make pseudo-masks |
| Semantic seg (U-Net/DeepLab) | fast | Gives one green blob, not individual plants. This violates the "do not treat vegetation as one plant" requirement |

Ultralytics is AGPL-3.0. That is fine for a university project; commercial use would need their licence.

**Pseudo-mask honesty:** mask mAP or IoU measured on CottonWeedDet12 compares the model with SAM, not with humans. Only PhenoBench numbers (and your own annotated frames) are true mask accuracy. `scripts/evaluate.py semantic` reports each source separately and labels them this way.

---

## 5. Physical measurement – what one camera can and cannot do
- **Pixel area ≠ physical area.** The cm-per-pixel scale depends on camera height, tilt and position in the image.
- **Flat ground plane + calibration → exact ground mapping.** A homography from ≥4 measured ground points maps every ground pixel to cm in the robot frame (`scripts/calibrate_camera.py`). This is the method we use.
- **Plant height is not recoverable** from one image. Leaves above the soil appear larger than they are, roughly by H/(H−h). For a camera 50 cm up and a 10 cm-tall plant, that is about 25% too large in length. An optional correction uses an *assumed* plant height.
- Occluded leaves are invisible, and irregular shapes are measured as their visible top-down **canopy footprint**. Reported sizes are therefore labelled "ESTIMATE: visible canopy footprint".
- Without calibration, the system says **UNCALIBRATED** and reports pixels only. It never prints fake centimetres.

---

## 6. USER ACTIONS (in order)

**USER ACTION 1 – find the classifier weights (blocking).**
Copy `agribot_ml_poc\models\mobilenet_v3_small_weeds.pth` to `KrishiRakshak\models\classifier\`. Then run:
```
python scripts/inspect_classifier.py --val-dir "C:\path\to\AGRIBOT\agribot_ml_poc\DATASET\val" --leak-check "C:\path\to\AGRIBOT\agribot_ml_poc\DATASET"
```
Expected: `loaded OK (strict)`, the 15 classes, and **Recomputed accuracy ≈ 0.9670**. Send me the output.

**USER ACTION 2 – download PhenoBench (7.6 GB).**
https://www.phenobench.org/data/PhenoBench-v110.zip (MD5 `5168bba762053725890478432cdbdb1d`). Extract to e.g. `D:\data\PhenoBench`.

**USER ACTION 3 – download CottonWeedDet12 (Kaggle copy, about 3 GB).**
https://www.kaggle.com/datasets/jawadulkarim117/cotton-weed-12-class → Download → extract to e.g. `D:\data\cotton-weed-12-class`. This copy is downscaled by 4, adds 90°/180° rotated copies (about 17,000 images) and ships YOLO `.txt` labels with its own split; the prepare script reads it directly and checks the split for rotation leakage (README, "The Kaggle dataset"). The original Zenodo release (https://zenodo.org/records/7535814, 28.6 GB `.7z`, VIA JSON) is still supported by the same script.

**USER ACTION 4 (optional but strongly recommended) – record your own data.**
Take 2–3 short 720p videos with *your* camera at the planned height, over real or potted crop + weed plants. These are used for runtime tests and for the 150–300 annotated frames described above.
