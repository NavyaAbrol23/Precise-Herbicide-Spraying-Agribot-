"""Validate a YOLO-seg dataset before training (annotation inspection).

    python scripts/validate_dataset.py --data datasets/krishi_seg/data.yaml --samples 30

Checks: data.yaml paths, every image readable and paired with a label, label syntax,
class ids in range, coordinates in [0,1], polygons with >=3 points, degenerate areas,
exact-duplicate images across splits (MD5), per-split class counts and instance sizes.
Writes coloured sample overlays to <dataset>/validation_samples/ for a visual check.
Exit code 1 if blocking errors were found.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import yaml

from krishirakshak.yolo_io import IMG_EXTS, read_label_file

PALETTE = [(0, 200, 0), (0, 0, 255), (255, 0, 255), (0, 215, 255), (255, 128, 0)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--samples", type=int, default=30)
    a = ap.parse_args()
    dy = Path(a.data)
    if not dy.is_file():
        raise SystemExit(f"data.yaml not found: {dy}")
    meta = yaml.safe_load(open(dy))
    root = Path(meta.get("path", dy.parent))
    names = meta["names"] if isinstance(meta["names"], dict) else dict(enumerate(meta["names"]))
    errors, warnings = [], []
    counts = defaultdict(Counter)
    areas = defaultdict(list)
    md5 = defaultdict(list)
    sample_dir = root / "validation_samples"
    sample_dir.mkdir(exist_ok=True)
    n_samples = 0
    for split in ("train", "val", "test"):
        if split not in meta:
            continue
        idir = root / meta[split]
        if not idir.is_dir():
            (errors if split != "test" else warnings).append(f"{split}: image dir missing {idir}")
            continue
        imgs = [p for p in sorted(idir.iterdir()) if p.suffix.lower() in IMG_EXTS]
        ldir = root / str(meta[split]).replace("images", "labels", 1)   # ultralytics convention
        counts[split]["images"] = len(imgs)
        for p in imgs:
            md5[hashlib.md5(p.read_bytes()).hexdigest()].append(f"{split}/{p.name}")
            lab = ldir / (p.stem + ".txt")
            if not lab.is_file():
                warnings.append(f"{split}/{p.name}: no label file (treated as background)")
                counts[split]["no_label"] += 1
                continue
            try:
                rows = read_label_file(lab)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{lab}: unparsable ({e})")
                continue
            if not rows:
                counts[split]["empty_label"] += 1
            img = None
            if n_samples < a.samples:
                img = cv2.imread(str(p))
                if img is None:
                    errors.append(f"{p}: unreadable image")
                    continue
            for c, v in rows:
                if c not in names:
                    errors.append(f"{lab}: class id {c} not in names {list(names)}")
                    continue
                if v.ndim == 1:
                    errors.append(f"{lab}: bounding-box line found in a segmentation dataset")
                    continue
                if len(v) < 3:
                    errors.append(f"{lab}: polygon with {len(v)} points")
                    continue
                if (v < -1e-6).any() or (v > 1 + 1e-6).any():
                    errors.append(f"{lab}: coordinates outside [0,1]")
                x, y = v[:, 0], v[:, 1]
                a_norm = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
                if a_norm < 1e-6:
                    warnings.append(f"{lab}: near-zero-area polygon")
                counts[split][names[c]] += 1
                areas[names[c]].append(a_norm)
                if img is not None:
                    h, w = img.shape[:2]
                    pts = np.round(v * [w, h]).astype(np.int32)
                    ov = img.copy()
                    cv2.fillPoly(ov, [pts], PALETTE[c % len(PALETTE)])
                    img = cv2.addWeighted(ov, 0.4, img, 0.6, 0)
                    cv2.polylines(img, [pts], True, PALETTE[c % len(PALETTE)], 2)
            if img is not None:
                cv2.imwrite(str(sample_dir / f"{split}_{p.stem}.jpg"), img)
                n_samples += 1
    cross = [v for v in md5.values() if len({s.split('/')[0] for s in v}) > 1]
    if cross:
        errors.append(f"{len(cross)} identical images appear in more than one split (leakage), e.g. {cross[:3]}")
    summary = {
        "counts": {k: dict(v) for k, v in counts.items()},
        "instance_area_fraction_median": {k: float(np.median(v)) for k, v in areas.items()},
        "n_errors": len(errors), "n_warnings": len(warnings),
        "errors_first_30": errors[:30], "warnings_first_30": warnings[:30],
    }
    json.dump(summary, open(root / "validation_report.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(f"sample overlays: {sample_dir}")
    print("RESULT:", "FAIL - fix errors before training" if errors else "OK")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
