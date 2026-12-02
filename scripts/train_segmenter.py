"""Train the plant instance-segmentation model (Ultralytics YOLO11-seg) on the RTX 4060.

    python scripts/train_segmenter.py --data datasets/krishi_seg/data.yaml
    python scripts/train_segmenter.py --data ... --model yolo11n-seg.pt --imgsz 640 --epochs 50   # faster
    python scripts/train_segmenter.py --data ... --resume runs/segment/krishi_seg/weights/last.pt

Defaults chosen for an 8 GB RTX 4060: yolo11s-seg, imgsz 1024 (plants are small in
1280x720 frames), batch auto (~60% VRAM), AMP on, early stopping patience 25,
checkpoint every epoch (last.pt / best.pt). best.pt is copied to models/segmenter/best.pt.
"""
import argparse
import json
import shutil
from pathlib import Path

import _bootstrap  # noqa: F401
import torch

from krishirakshak.config import PROJECT_ROOT


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11s-seg.pt", help="COCO-pretrained start point (auto-download)")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=float, default=-1, help="-1 = AutoBatch; or e.g. 8; or 0.6 = 60%% VRAM")
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4, help="Windows: try 2-4 if dataloader hangs")
    ap.add_argument("--name", default="krishi_seg")
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", default=None, help="path to last.pt to resume")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="False", help="ram / disk / False")
    a = ap.parse_args()
    from ultralytics import YOLO

    device = a.device or ("0" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("WARNING: CUDA not available - training on CPU will be extremely slow. "
              "Check `python -c \"import torch;print(torch.cuda.is_available())\"`.")
    else:
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name} {p.total_memory / 2**30:.1f} GiB")
    if a.resume:
        model = YOLO(a.resume)
        res = model.train(resume=True)
    else:
        data = Path(a.data)
        if not data.is_file():
            raise SystemExit(f"data.yaml not found: {data} (run build_seg_dataset.py + validate_dataset.py first)")
        model = YOLO(a.model)
        cache = False if a.cache in ("False", "false", "0", "") else a.cache
        batch = int(a.batch) if a.batch >= 1 or a.batch == -1 else a.batch
        res = model.train(
            data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=batch, patience=a.patience, device=device,
            workers=a.workers, project=str(PROJECT_ROOT / "runs" / "segment"), name=a.name, exist_ok=False,
            seed=a.seed, deterministic=True, amp=True, cos_lr=True, close_mosaic=10, save=True, save_period=-1,
            overlap_mask=True, cache=cache, plots=True,
            # agricultural top-down imagery: vertical flips and colour jitter are valid augmentations
            flipud=0.5, fliplr=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, degrees=10.0, scale=0.5,
        )
    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if best.is_file():
        dst = PROJECT_ROOT / "models" / "segmenter" / "best.pt"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, dst)
        print(f"best weights copied to {dst}")
    metrics = getattr(res, "results_dict", None)
    if metrics:
        json.dump(metrics, open(save_dir / "final_val_metrics.json", "w"), indent=1)
        print(json.dumps(metrics, indent=1))
    print(f"training artefacts (curves, confusion matrix, val predictions): {save_dir}")
    print("NEXT: python scripts/evaluate.py seg --data <data.yaml> --split test")


if __name__ == "__main__":
    main()
