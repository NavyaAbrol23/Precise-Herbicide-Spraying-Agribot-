"""Helpers for YOLO-format detection / segmentation labels."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def mask_to_polygons(mask: np.ndarray, min_area: float = 20.0, epsilon_frac: float = 0.002,
                     keep: str = "largest") -> list[np.ndarray]:
    """Binary mask -> list of (N,2) float polygons in pixels. keep='largest' or 'all'."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = [c for c in cnts if cv2.contourArea(c) >= min_area]
    if not cnts:
        return []
    if keep == "largest":
        cnts = [max(cnts, key=cv2.contourArea)]
    out = []
    for c in cnts:
        eps = epsilon_frac * cv2.arcLength(c, True)
        a = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
        if len(a) >= 3:
            out.append(a)
    return out


def merge_polygons(polys: list[np.ndarray]) -> np.ndarray:
    """Join several polygons of ONE instance into a single YOLO polygon by connecting the
    closest points with zero-width bridges (same idea as ultralytics merge_multi_segment)."""
    if len(polys) == 1:
        return polys[0]
    merged = polys[0]
    for p in polys[1:]:
        d = np.linalg.norm(merged[:, None, :] - p[None, :, :], axis=2)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        p_rot = np.roll(p, -j, axis=0)
        merged = np.concatenate([merged[: i + 1], p_rot, p_rot[:1], merged[i:]], axis=0)
    return merged


def polygon_line(cls_id: int, poly_px: np.ndarray, w: int, h: int) -> str:
    xy = np.clip(poly_px / np.array([w, h], dtype=np.float64), 0.0, 1.0)
    return f"{cls_id} " + " ".join(f"{v:.6f}" for v in xy.reshape(-1))


def box_line(cls_id: int, xyxy, w: int, h: int) -> str:
    x1, y1, x2, y2 = xyxy
    cx, cy, bw, bh = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def read_label_file(path: Path) -> list[tuple[int, np.ndarray]]:
    """Returns [(cls, coords)] where coords is (4,) for boxes or (N,2) normalised polygon."""
    rows = []
    if not path.is_file():
        return rows
    for ln in path.read_text().strip().splitlines():
        parts = ln.split()
        if not parts:
            continue
        c = int(float(parts[0]))
        vals = np.array([float(v) for v in parts[1:]])
        rows.append((c, vals if len(vals) == 4 else vals.reshape(-1, 2)))
    return rows


def rasterize(rows, w: int, h: int) -> list[tuple[int, np.ndarray]]:
    """YOLO-seg rows -> [(cls, bool mask)]."""
    out = []
    for c, v in rows:
        m = np.zeros((h, w), np.uint8)
        if v.ndim == 2:
            cv2.fillPoly(m, [np.round(v * [w, h]).astype(np.int32)], 1)
        out.append((c, m.astype(bool)))
    return out


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMG_EXTS)


def resize_max_side(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w)) if max_side else 1.0
    if s < 1.0:
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return img, s
