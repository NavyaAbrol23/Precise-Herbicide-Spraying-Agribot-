"""Convert PhenoBench (human-annotated plant instance masks, crop vs weed) to YOLO-seg.

    python scripts/prepare_phenobench.py --src "D:/data/PhenoBench" --out datasets/processed/phenobench

PhenoBench layout (v1.1.0):  {train,val,test}/images/*.png, {train,val}/semantics/*.png,
{train,val}/plant_instances/*.png  (16-bit). semantics: 0 soil, 1 crop, 2 weed,
3 partial-crop, 4 partial-weed. The official test split has no public labels, so:
    official train -> our train (+ --val-frac held out as our val), official val -> our test.
Classes written: 0 = crop (sugar beet), 1 = weed.
"""
import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import yaml

from krishirakshak.yolo_io import mask_to_polygons, merge_polygons, polygon_line

SEM_TO_CLS = {1: 0, 3: 0, 2: 1, 4: 1}


def convert_split(src_split: Path, out: Path, names: list[str], our_split: str, min_area: int, stats):
    for n in names:
        img_p = src_split / "images" / n
        inst = cv2.imread(str(src_split / "plant_instances" / n), cv2.IMREAD_UNCHANGED)
        sem = cv2.imread(str(src_split / "semantics" / n), cv2.IMREAD_UNCHANGED)
        if inst is None or sem is None:
            stats["missing_labels"] += 1
            continue
        H, W = inst.shape[:2]
        lines = []
        for iid in np.unique(inst):
            if iid == 0:
                continue
            m = inst == iid
            if m.sum() < min_area:
                stats["tiny_skipped"] += 1
                continue
            vals = sem[m]
            vals = vals[vals > 0]
            if len(vals) == 0:
                continue
            s = int(np.bincount(vals).argmax())
            if s not in SEM_TO_CLS:
                continue
            polys = mask_to_polygons(m, min_area=4, keep="all")
            if not polys:
                continue
            c = SEM_TO_CLS[s]
            lines.append(polygon_line(c, merge_polygons(polys), W, H))
            stats[f"{our_split}_{'crop' if c == 0 else 'weed'}"] += 1
        (out / "images" / our_split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / our_split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_p, out / "images" / our_split / n)
        (out / "labels" / our_split / (Path(n).stem + ".txt")).write_text("\n".join(lines))
        stats[f"{our_split}_images"] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="datasets/processed/phenobench")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--min-area", type=int, default=30, help="drop instances smaller than this (px)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    for need in ("train/images", "train/plant_instances", "train/semantics", "val/images"):
        if not (src / need).is_dir():
            raise SystemExit(f"Expected {src / need} - point --src at the extracted PhenoBench folder")
    tr = sorted(p.name for p in (src / "train" / "images").glob("*.png"))
    va = sorted(p.name for p in (src / "val" / "images").glob("*.png"))
    if a.limit:
        tr, va = tr[: a.limit], va[: max(1, a.limit // 4)]
    random.Random(a.seed).shuffle(tr)
    n_val = int(len(tr) * a.val_frac)
    stats = Counter()
    convert_split(src / "train", out, tr[n_val:], "train", a.min_area, stats)
    convert_split(src / "train", out, tr[:n_val], "val", a.min_area, stats)
    convert_split(src / "val", out, va, "test", a.min_area, stats)
    yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val", "test": "images/test",
                    "names": {0: "crop", 1: "weed"}}, open(out / "data_seg.yaml", "w"))
    json.dump(dict(stats), open(out / "report.json", "w"), indent=1)
    print(json.dumps(dict(stats), indent=1))
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
