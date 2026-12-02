"""PHASE 1 check of the existing MobileNetV3-Small classifier. Run on YOUR machine.

    python scripts/inspect_classifier.py                                   # load + sanity checks
    python scripts/inspect_classifier.py --val-dir "C:/.../DATASET/val"    # re-compute accuracy (expect ~0.967)
    python scripts/inspect_classifier.py --images some_folder              # predict on loose images
    python scripts/inspect_classifier.py --leak-check "C:/.../DATASET"     # near-duplicates across train/val

What it proves: the .pth matches the architecture and class list, the GPU works,
and (with --val-dir) that these are the SAME weights that produced 96.7%.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import torch
from PIL import Image

from krishirakshak.classification.classifier import VAL_TRANSFORM, WeedClassifier
from krishirakshak.config import load_config, resolve_path
from krishirakshak.yolo_io import list_images


def dhash(path, size=8):
    im = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--val-dir", default=None, help="ImageFolder dir (one sub-folder per class)")
    ap.add_argument("--images", default=None)
    ap.add_argument("--leak-check", default=None, help="DATASET dir containing train/ and val/")
    a = ap.parse_args()
    cfg = load_config(a.config)
    ccfg = cfg["classifier"]

    print("=" * 70)
    print(f"python {sys.version.split()[0]} | torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GiB")
    w = Path(a.weights) if a.weights else resolve_path(ccfg["weights"])
    print(f"weights: {w}  exists={w.is_file()}")
    clf = WeedClassifier(w, resolve_path(ccfg["class_names"]), confidence_threshold=ccfg["confidence_threshold"])
    n_params = sum(p.numel() for p in clf.model.parameters())
    print(f"loaded OK (strict) - {n_params / 1e6:.2f} M params, head: {clf.model.classifier[3]}")
    print(f"classes ({len(clf.class_names)}): {clf.class_names}")
    print("preprocessing:", VAL_TRANSFORM)
    with torch.inference_mode():
        x = torch.zeros(1, 3, 224, 224, device=clf.device)
        print("dummy forward output shape:", tuple(clf.model(x).shape), "(only checks shapes)")

    if a.val_dir:
        vd = Path(a.val_dir)
        classes = sorted(d.name for d in vd.iterdir() if d.is_dir())
        if classes != clf.class_names:
            print(f"!! folder classes {classes} != class_names.json - mapping mismatch")
        y, yhat, conf = [], [], []
        for ci, c in enumerate(classes):
            files = list_images(vd / c)
            for i in range(0, len(files), 64):
                ims = [Image.open(f).convert("RGB") for f in files[i:i + 64]]
                for p in clf.predict_pil(ims):
                    y.append(ci)
                    yhat.append(clf.class_names.index(p.raw_species))
                    conf.append(p.confidence)
        y, yhat, conf = map(np.array, (y, yhat, conf))
        acc = (y == yhat).mean()
        print(f"\nRecomputed accuracy on {vd}: {acc:.4f} over {len(y)} images (reported in project: 0.9670)")
        for t in (0.5, 0.6, 0.7, 0.8, 0.9):
            m = conf >= t
            print(f"  threshold {t:.1f}: keeps {m.mean() * 100:5.1f}% of images, accuracy on kept {(y[m] == yhat[m]).mean():.4f}")

    if a.images:
        files = list_images(Path(a.images))
        for f in files:
            p = clf.predict_pil([Image.open(f).convert("RGB")])[0]
            print(f"{f.name:50s} -> {p.species:15s} (top1 {p.raw_species}, {p.confidence:.3f})")

    if a.leak_check:
        root = Path(a.leak_check)
        hashes = defaultdict(list)
        for split in ("train", "val", "test"):
            if (root / split).is_dir():
                for f in list_images(root / split):
                    hashes[dhash(f)].append((split, f))
        cross = [v for v in hashes.values() if len({s for s, _ in v}) > 1]
        print(f"\nNear-identical images shared across splits (dHash match): {len(cross)} groups")
        for g in cross[:20]:
            print("   ", [f"{s}:{f.parent.name}/{f.name}" for s, f in g])
        if cross:
            print("   -> some validation images have (near-)copies in train; 96.7% is then optimistic.")
        out = resolve_path("runs/leak_check.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump([[(s, str(f)) for s, f in g] for g in cross], open(out, "w"), indent=1)
        print(f"   full list: {out}")


if __name__ == "__main__":
    main()
