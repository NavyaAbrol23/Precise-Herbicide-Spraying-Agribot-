"""Turn bounding boxes into per-plant instance masks (PSEUDO-LABELS) for YOLO-seg training.

CottonWeedDet12 has boxes only. We prompt Segment Anything 2 (SAM 2.1) with each
ground-truth box, then (optionally) intersect with an Excess-Green vegetation mask so
soil/stones SAM may include are removed. Result: one polygon per weed, written in
YOLO-seg format.

    python scripts/generate_pseudo_masks.py --data datasets/processed/cwd12                 # SAM 2.1-B (GPU)
    python scripts/generate_pseudo_masks.py --data datasets/processed/cwd12 --method exg    # no SAM, colour only

IMPORTANT (state this in the report): these masks are machine-generated, not human
annotations. Mask metrics computed against them measure agreement with SAM, not true
accuracy. True mask accuracy comes from PhenoBench (human instance masks) and from
spot-checking the QA overlays this script writes (qa/ folder).

Images where any instance fails quality checks are excluded from the seg set (an
un-masked weed would otherwise be taught as background); they are listed in
pseudo_mask_report.json.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from krishirakshak.yolo_io import mask_to_polygons, merge_polygons, polygon_line


def exg_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Excess Green (2g - r - b on chromatic coords) + Otsu threshold -> bool vegetation mask."""
    f = img_bgr.astype(np.float32) + 1e-6
    s = f.sum(axis=2)
    b, g, r = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    exg = 2 * g - r - b
    u8 = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m > 0


def box_mask(shape, xyxy):
    m = np.zeros(shape[:2], bool)
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    m[max(y1, 0):y2, max(x1, 0):x2] = True
    return m


def largest_cc(m: np.ndarray, keep_frac: float = 0.05) -> np.ndarray:
    """Keep the largest component plus any component >= keep_frac of it (leaves can look detached)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    if n <= 2:
        return m
    areas = st[1:, cv2.CC_STAT_AREA]
    big = areas.max()
    keep = [i + 1 for i, a in enumerate(areas) if a >= keep_frac * big]
    return np.isin(lab, keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="output folder of prepare_cottonweeddet12.py (has boxes.json)")
    ap.add_argument("--method", choices=["sam", "exg"], default="sam")
    ap.add_argument("--sam-model", default="sam2.1_b.pt", help="ultralytics SAM weights (auto-downloaded)")
    ap.add_argument("--refine", choices=["exg", "none"], default="exg", help="intersect SAM mask with vegetation")
    ap.add_argument("--min-fill", type=float, default=0.03, help="min mask area / box area")
    ap.add_argument("--max-fill", type=float, default=0.98)
    ap.add_argument("--keep-failed-images", action="store_true", help="keep images even if a mask failed")
    ap.add_argument("--qa", type=int, default=40, help="number of QA overlay images to save")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    root = Path(a.data)
    recs = json.load(open(root / "boxes.json"))
    sam = None
    if a.method == "sam":
        from ultralytics import SAM
        sam = SAM(a.sam_model)
    (root / "qa").mkdir(exist_ok=True)
    report = {"method": a.method, "refine": a.refine, "images_ok": 0, "images_dropped": [], "instances_ok": 0,
              "instances_failed": 0, "fill_ratios": []}
    for k, r in enumerate(recs):
        img = cv2.imread(str(root / r["image"]))
        H, W = img.shape[:2]
        boxes = [b["xyxy"] for b in r["boxes"]]
        veg = exg_mask(img) if (a.method == "exg" or a.refine == "exg") else None
        if sam is not None:
            res = sam(img, bboxes=boxes, verbose=False, device=a.device)[0]
            sam_masks = res.masks.data.cpu().numpy() > 0.5 if res.masks is not None else []
            if len(sam_masks) and sam_masks.shape[1:] != (H, W):
                sam_masks = [cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                             for m in sam_masks]
        lines, failed = [], []
        for i, bx in enumerate(boxes):
            bm = box_mask(img.shape, bx)
            if sam is not None:
                m = (sam_masks[i] if i < len(sam_masks) else np.zeros((H, W), bool)) & bm
                if veg is not None:
                    refined = m & cv2.dilate(veg.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                    m = refined if refined.sum() >= 0.3 * max(m.sum(), 1) else m  # don't let ExG wipe out SAM
            else:
                m = veg & bm
            m = largest_cc(m)
            fill = m.sum() / max(bm.sum(), 1)
            report["fill_ratios"].append(round(float(fill), 4))
            polys = mask_to_polygons(m, min_area=15, keep="all")
            if not (a.min_fill <= fill <= a.max_fill) or not polys:
                failed.append({"box": bx, "fill": float(fill)})
                continue
            lines.append(polygon_line(0, merge_polygons(polys), W, H))
        report["instances_ok"] += len(lines)
        report["instances_failed"] += len(failed)
        lab_dir = root / "labels" / r["split"]
        lab_dir.mkdir(parents=True, exist_ok=True)
        lab_path = lab_dir / (Path(r["image"]).stem + ".txt")
        if failed and not a.keep_failed_images:
            report["images_dropped"].append({"image": r["image"], "failed": failed})
            if lab_path.exists():
                lab_path.unlink()
            r["seg_excluded"] = True
        else:
            lab_path.write_text("\n".join(lines))
            r["seg_excluded"] = False
            report["images_ok"] += 1
        if k < a.qa:
            vis = img.copy()
            ov = vis.copy()
            for ln in lines:
                pts = (np.array(ln.split()[1:], float).reshape(-1, 2) * [W, H]).astype(np.int32)
                cv2.fillPoly(ov, [pts], (0, 0, 255))
            vis = cv2.addWeighted(ov, 0.45, vis, 0.55, 0)
            for bx in boxes:
                cv2.rectangle(vis, tuple(int(v) for v in bx[:2]), tuple(int(v) for v in bx[2:]), (0, 255, 255), 2)
            cv2.putText(vis, f"PSEUDO-LABEL ({a.method}) failed={len(failed)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.imwrite(str(root / "qa" / Path(r["image"]).name), vis)
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(recs)}  ok={report['images_ok']} dropped={len(report['images_dropped'])}")
    fr = np.array(report.pop("fill_ratios"))
    report["fill_ratio_percentiles"] = {p: float(np.percentile(fr, p)) for p in (5, 25, 50, 75, 95)} if len(fr) else {}
    json.dump(recs, open(root / "boxes.json", "w"), indent=1)
    json.dump(report, open(root / "pseudo_mask_report.json", "w"), indent=1)
    import yaml
    yaml.safe_dump({"path": str(root.resolve()), "train": "images/train", "val": "images/val", "test": "images/test",
                    "names": {0: "weed"}, "pseudo_masks": True}, open(root / "data_seg.yaml", "w"))
    print(json.dumps({k: v for k, v in report.items() if k != "images_dropped"}, indent=1))
    print(f"dropped images: {len(report['images_dropped'])}. Inspect {root / 'qa'} before training!")


if __name__ == "__main__":
    main()
