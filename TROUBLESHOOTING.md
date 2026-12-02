# Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `torch.cuda.is_available()` is False | A CPU-only torch was installed. Run `pip uninstall torch torchvision`, then reinstall with the CUDA `--index-url` from README §0. Update the NVIDIA driver (`nvidia-smi` must work). |
| `Classifier weights not found` | The `.pth` was not in the ZIP. Copy it to `models/classifier/mobilenet_v3_small_weeds.pth` (USER ACTION 1). |
| `Weights have N outputs but class_names.json has 15` | The wrong `.pth` / `class_names.json` pair. Use the pair from the same training run. |
| `Error(s) in loading state_dict` | Not a MobileNetV3-Small checkpoint from `train_mobilenet.py`. Check you copied the right file. |
| Recomputed accuracy ≠ 0.967 | Different weights, a different val folder, or a changed class folder order. Folder names must match `class_names.json` exactly. |
| `Segmenter weights not found` | Train first (Phase 5), or pass `--segmenter path/to/best.pt`. |
| `... is a 'detect' model; a segmentation model is required` | You trained detection (`yolo11s.pt`). Use a `-seg` model. |
| Camera window black / `Could not open camera index 0` | Try `--camera 1` or `2`. On Windows, close Teams/Zoom/the Camera app. Try `camera.backend: msmf` instead of `dshow`. On Linux, use `v4l2-ctl --list-devices` and add yourself to the `video` group. |
| `requested 1280x720, camera gave 640x480` | The camera does not support 720p with the current codec. Keep `fourcc: MJPG`; check `v4l2-ctl --list-formats-ext`. **Recalibrate at the resolution you actually get.** |
| Low FPS | Check the HUD: is `seg` large? Use `segmenter.half: true`, a lower `imgsz` (768/640), or `yolo11n-seg`. Is `cls` large? Many plants are being classified; it only runs on undecided weeds. `--no-display` saves a few ms. Later, export to TensorRT: `yolo export model=models/segmenter/best.pt format=engine half=True`. |
| End-to-end latency grows over time | It should not, because capture keeps only the newest frame. If you see this with `--fast` on a video, that is expected (every frame is processed). |
| `lap` / tracker import error | `pip install lap==0.5.14`. |
| Ultralytics tries to "AutoUpdate" packages | Install `requirements.txt` fully first. Offline machines: set `YOLO_OFFLINE=1`. |
| `No labelled images found` / `No images or no VIA JSON found` | `--cwd12` points to the wrong folder, or the Kaggle zip is not fully extracted. Point it at the folder that contains `cotton_weed\` (or any folder above `...\images\` and `...\labels\`). Run `dir /s /b D:\data\cotton-weed-12-class\*.yaml` and send the output. |
| `detected format: via` with the Kaggle download | No `labels` folder was found next to `images`. Check the extracted layout; force it with `--cwd12-format yolo` to see the exact error. |
| `no data.yaml / classes.txt found -> species unknown` | Segmentation is fine. For the field-crop classifier test pass `--class-names "A,B,..."` in class-id order and re-run with `--force P4a_prepare_cwd12` (README, "The Kaggle dataset"). |
| `class names not matched to the classifier's species` | A name spelling the converter does not know. Those boxes are still trained as weed; only the field-crop classifier score ignores them. Send the printed list. |
| Changed dataset after an earlier run | Delete `datasets\processed`, `datasets\krishi_seg`, `models\segmenter\best.pt` and `runs\`, then run again; finished steps are otherwise skipped. |
| SAM out of memory in `generate_pseudo_masks.py` | Use `--sam-model sam2.1_s.pt` or `sam2.1_t.pt`, or reduce `--max-side` in the prepare step. Last resort: `--method exg`. |
| Many images dropped by pseudo-masking | Look at `pseudo_mask_report.json` fill-ratio percentiles. Relax `--min-fill` (e.g. 0.02) or use `--refine none` for dark or reddish weeds. |
| `validate_dataset.py` reports leakage | The same image is in two splits. Rebuild from the prepare step; do not copy files between splits by hand. |
| Training: `CUDA out of memory` | `--batch 4 --imgsz 768`. Close other GPU apps. A laptop 4060 has 8 GB. |
| Training on Windows hangs at the dataloader | `--workers 2` (or 0). Run from a normal terminal, not inside Jupyter. |
| Everything is UNCERTAIN | Field crops look different from the training photos. Check `evaluate.py classifier-crops` and its threshold table; adjust `crop_margin` (1.0–1.4). The long-term fix is fine-tuning on field crops. |
| Crops get sprayed | The segmenter labelled them weed. You need crop examples of *your* crop in the segmentation training data (Phase 3 gap). Meanwhile, restrict `spray.target_species`. |
| Size is UNCALIBRATED | `configs/calibration.yaml` is missing, or `localization.mode` is not `homography`. |
| Sizes look 20–30% too big | Parallax from plant height. Set `localization.assumed_plant_height_cm` and `camera_height_cm`, `camera_ground_x/y_cm`. |
| HUD warning "Frame ... differs from calibration" | The resolution changed after calibration. Recalibrate. |
| Same weed sprayed twice | The track was lost and the robot moved. Set `robot.speed_mps` correctly (it drives the world-coordinate duplicate check) and/or increase `spray.duplicate_radius_cm`. |

When asking for help, send: the full command, the full terminal output, `pip freeze`, and the `nvidia-smi` output.
