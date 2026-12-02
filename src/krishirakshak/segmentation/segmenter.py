"""Plant instance segmentation (Ultralytics YOLO-seg) with built-in multi-object tracking.

Each detection carries its own mask, so touching plants become separate instances
(as far as the model separates them) instead of one big "vegetation" blob.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch


@dataclass
class PlantInstance:
    track_id: int | None
    seg_class: str              # segmenter class name (e.g. weed / crop / plant)
    role: str                   # weed | crop | plant | unknown
    det_conf: float
    box: np.ndarray             # xyxy, float, frame pixels
    mask: np.ndarray            # HxW bool, frame resolution
    area_px: int
    centroid_px: tuple[float, float]
    contour: np.ndarray         # (N,2) int, largest external contour
    extra: dict = field(default_factory=dict)


class PlantSegmenter:
    def __init__(self, weights, imgsz=1024, conf=0.35, iou=0.5, max_det=50, half=True,
                 tracker="bytetrack.yaml", class_roles=None, min_mask_area_px=150, device=None):
        from ultralytics import YOLO  # imported lazily so unit tests don't need it
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(
                f"Segmenter weights not found: {weights}\n"
                "  Train one with scripts/train_segmenter.py (see README Phase 5), or pass\n"
                "  --segmenter path/to/best.pt.")
        self.model = YOLO(str(weights))
        if getattr(self.model, "task", "segment") != "segment":
            raise ValueError(f"{weights} is a '{self.model.task}' model; a *segmentation* model (-seg) is required.")
        self.names: dict[int, str] = self.model.names
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.half = bool(half) and self.device.startswith("cuda")
        self.imgsz, self.conf, self.iou, self.max_det = imgsz, conf, iou, max_det
        self.tracker = tracker
        self.class_roles = class_roles or {}
        self.min_area = int(min_mask_area_px)
        unknown = [n for n in self.names.values() if n not in self.class_roles]
        if unknown:
            print(f"[segmenter] WARNING: classes {unknown} have no role in config -> treated as 'unknown' (never sprayed)")

    @classmethod
    def from_config(cls, scfg: dict, resolve, weights_override=None):
        return cls(weights_override or resolve(scfg["weights"]), scfg.get("imgsz", 1024), scfg.get("conf", 0.35),
                   scfg.get("iou", 0.5), scfg.get("max_det", 50), scfg.get("half", True),
                   scfg.get("tracker", "bytetrack.yaml"), scfg.get("class_roles"), scfg.get("min_mask_area_px", 150))

    def reset_tracker(self):
        pred = getattr(self.model, "predictor", None)
        if pred is not None and getattr(pred, "trackers", None):
            for t in pred.trackers:
                t.reset()

    def __call__(self, frame_bgr: np.ndarray, track: bool = True) -> list[PlantInstance]:
        kw = dict(imgsz=self.imgsz, conf=self.conf, iou=self.iou, max_det=self.max_det, half=self.half,
                  device=self.device, retina_masks=True, verbose=False)
        if track:
            res = self.model.track(frame_bgr, persist=True, tracker=self.tracker, **kw)[0]
        else:
            res = self.model.predict(frame_bgr, **kw)[0]
        out: list[PlantInstance] = []
        if res.masks is None or res.boxes is None or len(res.boxes) == 0:
            return out
        H, W = frame_bgr.shape[:2]
        masks = res.masks.data.cpu().numpy()
        if masks.shape[1:] != (H, W):  # safety: should not happen with retina_masks=True
            masks = np.stack([cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) for m in masks])
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else [None] * len(boxes)
        for m, b, c, k, tid in zip(masks, boxes, confs, clss, ids):
            mb = m > 0.5
            area = int(mb.sum())
            if area < self.min_area:
                continue
            mu = cv2.moments(mb.astype(np.uint8), binaryImage=True)
            cxy = (mu["m10"] / mu["m00"], mu["m01"] / mu["m00"]) if mu["m00"] else ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            cnts, _ = cv2.findContours(mb.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2) if cnts else np.zeros((0, 2), int)
            name = self.names.get(int(k), str(k))
            out.append(PlantInstance(None if tid is None else int(tid), name, self.class_roles.get(name, "unknown"),
                                     float(c), b.astype(float), mb, area, (float(cxy[0]), float(cxy[1])), cnt))
        return out
