"""Evaluation for every stage. Each sub-command writes JSON (+ plots) under runs/eval/.

  Detection + instance segmentation (mAP50, mAP50-95, P, R for boxes AND masks):
    python scripts/evaluate.py seg --data datasets/krishi_seg/data.yaml --split test

  Semantic metrics from the instance model (per-class IoU, mIoU, Dice), per data source:
    python scripts/evaluate.py semantic --data datasets/krishi_seg/data.yaml --split test

  Classifier on an ImageFolder (accuracy, P/R/F1, confusion matrix):
    python scripts/evaluate.py classifier --dir "C:/.../DATASET/val"

  Classifier on FIELD crops cut from CottonWeedDet12 boxes (domain-shift test - the honest number):
    python scripts/evaluate.py classifier-crops --boxes datasets/processed/cwd12/boxes.json --split test

  Runtime (FPS, model latency, end-to-end latency, GPU memory):
    python scripts/evaluate.py runtime --video clip.mp4 --frames 300
    python scripts/evaluate.py runtime --camera 0 --frames 300
"""
import argparse
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from krishirakshak.config import load_config, resolve_path
from krishirakshak.yolo_io import IMG_EXTS, list_images, rasterize, read_label_file


def out_dir(name):
    d = resolve_path("runs/eval") / f"{name}_{datetime.now():%Y%m%d_%H%M%S}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cls_report(y, yhat, conf, names, d: Path, title: str):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = list(range(len(names)))
    rep = classification_report(y, yhat, labels=labels, target_names=names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, yhat, labels=labels)
    thr = {}
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        m = conf >= t
        thr[str(t)] = {"coverage": float(m.mean()), "accuracy_on_kept": float((y[m] == yhat[m]).mean()) if m.any() else None}
    res = {"title": title, "n": int(len(y)), "accuracy": float(accuracy_score(y, yhat)),
           "macro_f1": rep["macro avg"]["f1-score"], "weighted_f1": rep["weighted avg"]["f1-score"],
           "per_class": {n: rep[n] for n in names}, "confusion_matrix": cm.tolist(), "threshold_table": thr}
    json.dump(res, open(d / "metrics.json", "w"), indent=1)
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels, names, rotation=90)
    ax.set_yticks(labels, names)
    for i in labels:
        for j in labels:
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(d / "confusion_matrix.png", dpi=150)
    print(f"{title}: n={len(y)} accuracy={res['accuracy']:.4f} macroF1={res['macro_f1']:.4f}")
    for n in names:
        r = rep[n]
        print(f"  {n:16s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1-score']:.3f} support={int(r['support'])}")
    print("  confidence threshold table:", json.dumps(thr))
    print(f"-> {d}")


def load_classifier(cfg, weights=None):
    from krishirakshak.classification.classifier import WeedClassifier
    c = cfg["classifier"]
    return WeedClassifier(weights or resolve_path(c["weights"]), resolve_path(c["class_names"]),
                          confidence_threshold=c["confidence_threshold"], crop_margin=c.get("crop_margin", 1.15),
                          mask_background=c.get("mask_background", False))


# ------------------------------------------------------------------ commands
def cmd_classifier(a, cfg):
    from PIL import Image
    clf = load_classifier(cfg, a.weights)
    root = Path(a.dir)
    y, yhat, conf = [], [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if d.name not in clf.class_names:
            print(f"  skipping folder {d.name} (not a classifier class)")
            continue
        files = list_images(d)
        for i in range(0, len(files), 64):
            for p in clf.predict_pil([Image.open(f).convert("RGB") for f in files[i:i + 64]]):
                y.append(clf.class_names.index(d.name))
                yhat.append(clf.class_names.index(p.raw_species))
                conf.append(p.confidence)
    cls_report(np.array(y), np.array(yhat), np.array(conf), clf.class_names, out_dir("classifier"),
               f"Classifier on {root.name}")


def cmd_classifier_crops(a, cfg):
    clf = load_classifier(cfg, a.weights)
    recs = json.load(open(a.boxes))
    root = Path(a.boxes).parent
    y, yhat, conf, skipped = [], [], [], 0
    for r in recs:
        if a.split != "all" and r["split"] != a.split:
            continue
        img = cv2.imread(str(root / r["image"]))
        boxes = [b for b in r["boxes"] if b.get("species_id15")]
        skipped += len(r["boxes"]) - len(boxes)
        if not boxes:
            continue
        for b, p in zip(boxes, clf.predict_instances(img, [b["xyxy"] for b in boxes])):
            y.append(clf.class_names.index(b["species_id15"]))
            yhat.append(clf.class_names.index(p.raw_species))
            conf.append(p.confidence)
    print(f"evaluated {len(y)} field crops; skipped {skipped} boxes whose species is not in CottonWeedID15")
    cls_report(np.array(y), np.array(yhat), np.array(conf), clf.class_names, out_dir("classifier_field_crops"),
               f"Classifier on CottonWeedDet12 field crops ({a.split}) - domain-shift test")


def cmd_seg(a, cfg):
    from ultralytics import YOLO
    w = a.weights or resolve_path(cfg["segmenter"]["weights"])
    m = YOLO(str(w))
    r = m.val(data=a.data, split=a.split, imgsz=a.imgsz or cfg["segmenter"]["imgsz"], batch=a.batch,
              conf=0.001, iou=0.6, plots=True, project=str(resolve_path("runs/eval")), name=f"seg_{a.split}")
    names = m.names
    res = {"weights": str(w), "data": a.data, "split": a.split,
           "box": {"precision": float(r.box.mp), "recall": float(r.box.mr), "mAP50": float(r.box.map50),
                   "mAP50_95": float(r.box.map)},
           "mask": {"precision": float(r.seg.mp), "recall": float(r.seg.mr), "mAP50": float(r.seg.map50),
                    "mAP50_95": float(r.seg.map)},
           "per_class_mask_mAP50_95": {names[int(c)]: float(v) for c, v in zip(r.ap_class_index, r.seg.maps[r.ap_class_index])},
           "speed_ms_per_image": r.speed}
    d = Path(r.save_dir)
    json.dump(res, open(d / "summary.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    print(f"-> {d}")


def cmd_semantic(a, cfg):
    """Rasterise GT polygons and predicted instance masks into class maps; pixel IoU / Dice.
    Grouped by data source (file prefix 'source__') so pseudo-label sources are reported separately."""
    import yaml
    from ultralytics import YOLO
    meta = yaml.safe_load(open(a.data))
    root = Path(meta.get("path", Path(a.data).parent))
    names = meta["names"] if isinstance(meta["names"], dict) else dict(enumerate(meta["names"]))
    K = len(names) + 1                                     # + background
    w = a.weights or resolve_path(cfg["segmenter"]["weights"])
    m = YOLO(str(w))
    idir = root / meta[a.split]
    ldir = root / str(meta[a.split]).replace("images", "labels", 1)
    conf_by_src = defaultdict(lambda: np.zeros((K, K), np.int64))
    imgs = [p for p in sorted(idir.iterdir()) if p.suffix.lower() in IMG_EXTS]
    if a.limit:
        imgs = imgs[: a.limit]
    for i, p in enumerate(imgs):
        img = cv2.imread(str(p))
        h, w_ = img.shape[:2]
        gt = np.zeros((h, w_), np.int64)
        for c, mk in rasterize(read_label_file(ldir / (p.stem + ".txt")), w_, h):
            gt[mk] = c + 1
        pred = np.zeros((h, w_), np.int64)
        r = m.predict(img, imgsz=a.imgsz or cfg["segmenter"]["imgsz"], conf=cfg["segmenter"]["conf"],
                      retina_masks=True, verbose=False)[0]
        if r.masks is not None:
            order = np.argsort(r.boxes.conf.cpu().numpy())          # paint low conf first, high conf wins
            md = r.masks.data.cpu().numpy() > 0.5
            cl = r.boxes.cls.cpu().numpy().astype(int)
            for j in order:
                pred[md[j]] = cl[j] + 1
        src = p.stem.split("__")[0] if "__" in p.stem else "all"
        conf_by_src[src] += np.bincount(gt.ravel() * K + pred.ravel(), minlength=K * K).reshape(K, K)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(imgs)}")
    labels = ["background"] + [names[k] for k in sorted(names)]
    out = {}
    for src, cm in list(conf_by_src.items()) + [("ALL", sum(conf_by_src.values()))]:
        tp = np.diag(cm).astype(float)
        fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
        iou = tp / np.maximum(tp + fp + fn, 1)
        dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        present = cm.sum(1) > 0
        out[src] = {"IoU": dict(zip(labels, iou.round(4).tolist())), "Dice": dict(zip(labels, dice.round(4).tolist())),
                    "mIoU": float(iou[present].mean()), "mIoU_foreground": float(iou[1:][present[1:]].mean())
                    if present[1:].any() else None, "mean_Dice": float(dice[present].mean()),
                    "pixels": int(cm.sum()),
                    "note": ("GT are SAM/ExG PSEUDO-LABELS -> agreement with pseudo-labels, not true accuracy"
                             if src.lower().startswith("cwd") or (src == "ALL" and list(conf_by_src) and
                                                                  all(k.lower().startswith("cwd") for k in conf_by_src))
                             else
                             "MIXED sources - see per-source rows" if src == "ALL" and len(conf_by_src) > 1 else
                             "as annotated by the source dataset")}
    d = out_dir("semantic")
    json.dump(out, open(d / "semantic_metrics.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    print(f"-> {d}")


def cmd_runtime(a, cfg):
    import torch
    from krishirakshak.camera.source import FrameSource
    from krishirakshak.pipeline import Pipeline
    cfg["camera"]["video_realtime"] = False if a.video else True
    pipe = Pipeline(cfg, a.weights, allow_missing_classifier=a.allow_missing_classifier)
    src = FrameSource.from_config(cfg["camera"], a.video if a.video else a.camera).start()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rows, n, t_start = [], 0, None
    try:
        while n < a.frames + a.warmup:
            fr = src.read(timeout=5)
            if fr is None:
                if src.finished:
                    break
                continue
            res = pipe.process(fr.image, fr.timestamp, draw=a.draw)
            n += 1
            if n == a.warmup:
                t_start = time.perf_counter()
            if n > a.warmup:
                tm = res["timing"]
                rows.append((tm["seg_ms"], tm["cls_ms"], tm["post_ms"], tm["e2e_ms"], res["n_plants"]))
    finally:
        src.stop()
    if not rows:
        raise SystemExit("No frames measured (video too short? increase --frames or lower --warmup)")
    wall = time.perf_counter() - t_start
    r = np.array(rows)
    stat = lambda v: {"mean": float(v.mean()), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}
    res = {"frames": len(rows), "throughput_fps": len(rows) / wall,
           "segmenter_ms": stat(r[:, 0]), "classifier_ms_per_frame": stat(r[:, 1]), "post_ms": stat(r[:, 2]),
           "end_to_end_ms_capture_to_result": stat(r[:, 3]), "plants_per_frame_mean": float(r[:, 4].mean()),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
           "gpu_peak_mem_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
           "gpu_peak_mem_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else None,
           "source": a.video or f"camera {a.camera}", "draw_overlay": a.draw,
           "note": "measured on this machine; FPS for a live camera is capped by the camera FPS"}
    d = out_dir("runtime")
    json.dump(res, open(d / "runtime.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    print(f"-> {d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/pipeline.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("classifier"); p.add_argument("--dir", required=True); p.add_argument("--weights")
    p = sub.add_parser("classifier-crops"); p.add_argument("--boxes", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test", "all"]); p.add_argument("--weights")
    for name in ("seg", "semantic"):
        p = sub.add_parser(name); p.add_argument("--data", required=True); p.add_argument("--split", default="test")
        p.add_argument("--weights"); p.add_argument("--imgsz", type=int); p.add_argument("--batch", type=int, default=8)
        p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("runtime"); p.add_argument("--video"); p.add_argument("--camera", type=int, default=0)
    p.add_argument("--frames", type=int, default=300); p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--weights"); p.add_argument("--draw", action="store_true")
    p.add_argument("--allow-missing-classifier", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    {"classifier": cmd_classifier, "classifier-crops": cmd_classifier_crops, "seg": cmd_seg,
     "semantic": cmd_semantic, "runtime": cmd_runtime}[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
