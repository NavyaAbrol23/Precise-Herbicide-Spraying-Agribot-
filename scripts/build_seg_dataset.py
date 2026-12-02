"""Merge prepared YOLO-seg sources into ONE training set with unified classes.

    python scripts/build_seg_dataset.py \
        --source cwd12=datasets/processed/cwd12 \
        --source phenobench=datasets/processed/phenobench \
        --out datasets/krishi_seg

Default unified classes: 0 = crop, 1 = weed.  --weed-only -> single class 0 = weed
(CottonWeedDet12-only setup).  --class-agnostic -> single class 0 = plant.
Splits of every source are kept (train->train, val->val, test->test) so no test image
leaks into training. File names are prefixed with the source name to avoid clashes.
Images are hard-linked when possible (no extra disk), else copied.
"""
import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from krishirakshak.yolo_io import IMG_EXTS


def link_or_copy(src: Path, dst: Path):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", required=True, help="name=path (folder with data_seg.yaml)")
    ap.add_argument("--out", default="datasets/krishi_seg")
    ap.add_argument("--class-agnostic", action="store_true")
    ap.add_argument("--weed-only", action="store_true",
                    help="single class 0 = weed (CottonWeedDet12-only setup; crop instances, if any, are dropped)")
    a = ap.parse_args()
    unified = ["plant"] if a.class_agnostic else (["weed"] if a.weed_only else ["crop", "weed"])
    out = Path(a.out)
    stats = Counter()
    for spec in a.source:
        name, path = spec.split("=", 1)
        root = Path(path)
        dy = root / "data_seg.yaml"
        if not dy.is_file():
            raise SystemExit(f"{dy} missing - run the prepare / pseudo-mask script for '{name}' first")
        meta = yaml.safe_load(open(dy))
        src_names = meta["names"] if isinstance(meta["names"], dict) else dict(enumerate(meta["names"]))
        remap = {int(k): (0 if a.class_agnostic else (unified.index(v) if v in unified else None))
                 for k, v in src_names.items()}
        for split in ("train", "val", "test"):
            idir = root / "images" / split
            if not idir.is_dir():
                continue
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            for img in sorted(idir.iterdir()):
                if img.suffix.lower() not in IMG_EXTS:
                    continue
                lab = root / "labels" / split / (img.stem + ".txt")
                if not lab.is_file():          # excluded (e.g. failed pseudo mask)
                    stats[f"{name}_{split}_skipped_nolabel"] += 1
                    continue
                new_stem = f"{name}__{img.stem}"
                rows = []
                for ln in lab.read_text().strip().splitlines():
                    p = ln.split()
                    if len(p) < 7:             # boxes or broken lines are not segmentation labels
                        stats[f"{name}_bad_lines"] += 1
                        continue
                    c = remap[int(float(p[0]))]
                    if c is None:
                        stats[f"{name}_dropped_class"] += 1
                        continue
                    rows.append(" ".join([str(c)] + p[1:]))
                    stats[f"{split}_{unified[c]}"] += 1
                link_or_copy(img, out / "images" / split / (new_stem + img.suffix.lower()))
                (out / "labels" / split / (new_stem + ".txt")).write_text("\n".join(rows))
                stats[f"{split}_images"] += 1
                stats[f"{name}_{split}_images"] += 1
    yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val", "test": "images/test",
                    "names": dict(enumerate(unified)), "sources": a.source}, open(out / "data.yaml", "w"),
                   sort_keys=False)
    json.dump(dict(stats), open(out / "build_report.json", "w"), indent=1)
    print(json.dumps(dict(sorted(stats.items())), indent=1))
    print(f"dataset -> {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
