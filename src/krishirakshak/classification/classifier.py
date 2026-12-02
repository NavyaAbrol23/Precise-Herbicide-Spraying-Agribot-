"""Wrapper around the EXISTING MobileNetV3-Small weed-species classifier.

Architecture and preprocessing are copied from legacy/agribot_ml_poc/train_mobilenet.py
and evaluate.py, unchanged:
    model = torchvision.models.mobilenet_v3_small(); classifier[3] = Linear(1024, 15)
    val transform = Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize(ImageNet)
    images are RGB (PIL), class order = class_names.json (ImageFolder alphabetical order).

What is new is only how a per-plant crop is cut from the full camera frame
(see crop_plant()). Training photos framed roughly one plant each, so we cut a
square region around the instance's bounding box with a small margin.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# EXACT copy of the training "val" transform.
VAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

UNCERTAIN = "UNCERTAIN"


@dataclass
class Prediction:
    species: str            # class name, or UNCERTAIN
    raw_species: str        # top-1 class name even if below threshold
    confidence: float       # top-1 softmax probability
    probs: np.ndarray       # full probability vector (len = n classes)


def build_model(num_classes: int) -> torch.nn.Module:
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = torch.nn.Linear(in_features, num_classes)
    return model


def load_state_dict_flexible(path: Path, device) -> dict:
    """Accepts a plain state_dict (what train_mobilenet.py saves), a checkpoint dict
    with 'state_dict'/'model_state_dict', a DataParallel 'module.' prefix, or a pickled model."""
    obj = torch.load(str(path), map_location=device, weights_only=False)
    if isinstance(obj, torch.nn.Module):
        obj = obj.state_dict()
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    if not isinstance(obj, dict):
        raise ValueError(f"Unrecognised checkpoint format in {path}: {type(obj)}")
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in obj.items()}


class WeedClassifier:
    def __init__(self, weights: str | Path, class_names: str | Path, device: str | None = None,
                 confidence_threshold: float = 0.7, min_top2_margin: float = 0.0,
                 crop_margin: float = 1.15, mask_background: bool = False):
        weights, class_names = Path(weights), Path(class_names)
        if not class_names.is_file():
            raise FileNotFoundError(f"class_names.json not found: {class_names}")
        if not weights.is_file():
            raise FileNotFoundError(
                f"Classifier weights not found: {weights}\n"
                "  The uploaded ZIP did not contain the trained .pth file. Copy\n"
                "  models/mobilenet_v3_small_weeds.pth from the original training folder\n"
                "  (agribot_ml_poc/models/) to this path. See README 'USER ACTION 1'.")
        with open(class_names, encoding="utf-8") as f:
            self.class_names: list[str] = json.load(f)
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        sd = load_state_dict_flexible(weights, self.device)
        n_out = sd["classifier.3.weight"].shape[0] if "classifier.3.weight" in sd else None
        if n_out is not None and n_out != len(self.class_names):
            raise ValueError(f"Weights have {n_out} outputs but class_names.json has "
                             f"{len(self.class_names)} names - wrong file pairing.")
        self.model = build_model(len(self.class_names))
        self.model.load_state_dict(sd, strict=True)  # strict: any architecture mismatch is an error
        self.model.to(self.device).eval()
        self.threshold = float(confidence_threshold)
        self.min_margin = float(min_top2_margin)
        self.crop_margin = float(crop_margin)
        self.mask_background = bool(mask_background)

    @classmethod
    def from_config(cls, ccfg: dict, resolve):
        return cls(resolve(ccfg["weights"]), resolve(ccfg["class_names"]),
                   confidence_threshold=ccfg.get("confidence_threshold", 0.7),
                   min_top2_margin=ccfg.get("min_top2_margin", 0.0),
                   crop_margin=ccfg.get("crop_margin", 1.15),
                   mask_background=ccfg.get("mask_background", False))

    # ------------------------------------------------------------------ crops
    def crop_plant(self, frame_bgr: np.ndarray, box_xyxy, mask: np.ndarray | None = None) -> Image.Image:
        """Square crop centred on the box, side = max(w,h)*margin, border-replicated if it
        leaves the frame. Returns a PIL RGB image (what the training pipeline consumed)."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box_xyxy]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(x2 - x1, y2 - y1, 8.0) * self.crop_margin
        X1, Y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
        X2, Y2 = X1 + int(round(side)), Y1 + int(round(side))
        img = frame_bgr
        if self.mask_background and mask is not None:
            img = frame_bgr.copy()
            img[~mask.astype(bool)] = (127, 127, 127)
        pad_l, pad_t = max(0, -X1), max(0, -Y1)
        pad_r, pad_b = max(0, X2 - w), max(0, Y2 - h)
        crop = img[max(0, Y1):min(h, Y2), max(0, X1):min(w, X2)]
        if pad_l or pad_t or pad_r or pad_b:
            crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    # ---------------------------------------------------------------- predict
    @torch.inference_mode()
    def predict_pil(self, images: list[Image.Image]) -> list[Prediction]:
        if not images:
            return []
        batch = torch.stack([VAL_TRANSFORM(im) for im in images]).to(self.device)
        probs = torch.softmax(self.model(batch), dim=1).float().cpu().numpy()
        return [self.decide(p) for p in probs]

    def decide(self, probs: np.ndarray) -> Prediction:
        order = np.argsort(probs)[::-1]
        top1, top2 = float(probs[order[0]]), float(probs[order[1]]) if len(order) > 1 else 0.0
        name = self.class_names[int(order[0])]
        ok = top1 >= self.threshold and (top1 - top2) >= self.min_margin
        return Prediction(name if ok else UNCERTAIN, name, top1, probs)

    def predict_instances(self, frame_bgr, boxes, masks=None) -> list[Prediction]:
        crops = [self.crop_plant(frame_bgr, b, None if masks is None else masks[i]) for i, b in enumerate(boxes)]
        return self.predict_pil(crops)
