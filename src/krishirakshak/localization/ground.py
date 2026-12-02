"""Pixel -> ground-plane (robot frame) localisation and plant-size estimation.

Robot frame (cm): X forward (direction of travel), Y left, Z up, origin = the
reference point you measured calibration markers from.

Why calibration is needed: a pixel count is not an area. The cm-per-pixel scale
changes with camera height, tilt and position in the image (perspective). For a
FLAT ground plane, a 3x3 homography H maps image pixels to ground coordinates
exactly (up to lens distortion), which is what we use. It is recovered from >=4
points whose ground positions you measured (or a checkerboard on the ground).

What a single camera cannot recover: the height of the plant. Leaves above the
ground plane are projected to the wrong ground point (parallax), which inflates
size by H/(H-h) for a camera at height H looking down at a plant of height h.
We offer an optional first-order correction using an *assumed* plant height.
Occluded leaves are invisible, and the mask is the visible top-down canopy, not
leaf area. All sizes are therefore "estimated visible canopy footprint".
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class GroundMeasurement:
    calibrated: bool
    mode: str
    centroid_cm: tuple[float, float] | None = None    # robot frame X, Y
    length_x_cm: float | None = None                   # extent along travel direction
    width_y_cm: float | None = None                    # extent across travel direction
    area_cm2: float | None = None                      # projected canopy area on the ground
    min_rect_cm: tuple[float, float] | None = None     # (long side, short side) of min-area rectangle
    footprint_cm: np.ndarray | None = None             # (N,2) ground polygon
    note: str = ""


def polygon_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


class GroundProjector:
    """mode: 'homography' (preferred), 'nadir' (straight-down camera + height + FOV) or 'none'."""

    def __init__(self, mode="none", H: np.ndarray | None = None, image_size=(1280, 720),
                 K: np.ndarray | None = None, dist: np.ndarray | None = None, nadir: dict | None = None,
                 plant_height_cm=0.0, camera_height_cm=50.0, camera_ground_xy=(0.0, 0.0)):
        self.mode = mode
        self.H = None if H is None else np.asarray(H, dtype=np.float64)
        self.image_size = tuple(int(v) for v in image_size)
        self.K, self.dist = K, dist
        self.nadir = nadir or {}
        self.plant_h = float(plant_height_cm or 0.0)
        self.cam_h = float(camera_height_cm)
        self.cam_xy = np.array(camera_ground_xy, dtype=np.float64)
        if mode == "homography" and self.H is None:
            raise ValueError("homography mode needs a homography matrix")
        if mode == "nadir":
            self.cam_h = float(self.nadir.get("camera_height_cm", self.cam_h))
            self.cam_xy = np.array([self.nadir.get("camera_x_cm", 0.0), self.nadir.get("camera_y_cm", 0.0)])

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_config(cls, lcfg: dict, resolve, frame_size=(1280, 720)) -> "GroundProjector":
        mode = lcfg.get("mode", "none")
        common = dict(plant_height_cm=lcfg.get("assumed_plant_height_cm", 0.0),
                      camera_height_cm=lcfg.get("camera_height_cm", 50.0),
                      camera_ground_xy=(lcfg.get("camera_ground_x_cm", 0.0), lcfg.get("camera_ground_y_cm", 0.0)))
        if mode == "homography":
            path = resolve(lcfg.get("calibration_file", "configs/calibration.yaml"))
            if path is None or not Path(path).is_file():
                print(f"[localization] WARNING: calibration file {path} not found -> running UNCALIBRATED "
                      f"(pixel units only). Run scripts/calibrate_camera.py.")
                return cls("none", image_size=frame_size)
            with open(path, encoding="utf-8") as f:
                cal = yaml.safe_load(f)
            K = np.array(cal["camera_matrix"]) if cal.get("camera_matrix") else None
            dist = np.array(cal["dist_coeffs"]) if cal.get("dist_coeffs") else None
            size = tuple(cal.get("image_size", frame_size))
            return cls("homography", np.array(cal["homography"]), size, K, dist, **common)
        if mode == "nadir":
            return cls("nadir", image_size=frame_size, nadir=lcfg.get("nadir", {}), **common)
        return cls("none", image_size=frame_size)

    @property
    def calibrated(self) -> bool:
        return self.mode in ("homography", "nadir")

    def check_frame_size(self, w: int, h: int) -> str | None:
        if self.mode == "homography" and (w, h) != self.image_size:
            return (f"Frame {w}x{h} differs from calibration {self.image_size[0]}x{self.image_size[1]} - "
                    f"homography invalid, recalibrate at this resolution")
        return None

    # ----------------------------------------------------------- core mapping
    def pixels_to_ground(self, pts_px: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 2)
        if self.mode == "homography":
            if self.K is not None and self.dist is not None:
                pts = cv2.undistortPoints(pts.reshape(-1, 1, 2), self.K, self.dist, P=self.K).reshape(-1, 2)
            g = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), self.H).reshape(-1, 2)
        elif self.mode == "nadir":
            W, Himg = self.image_size
            gsd = 2.0 * self.cam_h * math.tan(math.radians(self.nadir.get("horizontal_fov_deg", 70.0)) / 2.0) / W
            du, dv = pts[:, 0] - W / 2.0, pts[:, 1] - Himg / 2.0
            if self.nadir.get("image_up_is_robot_forward", True):
                # image up (-v) = +X forward, image right (+u) = -Y (Y is left)
                g = np.stack([self.cam_xy[0] - dv * gsd, self.cam_xy[1] - du * gsd], axis=1)
            else:
                g = np.stack([self.cam_xy[0] + du * gsd, self.cam_xy[1] - dv * gsd], axis=1)
        else:
            raise RuntimeError("Projector is uncalibrated (mode 'none')")
        return self._parallax(g)

    def _parallax(self, g: np.ndarray) -> np.ndarray:
        """Shrink points towards the camera's ground point by (H-h)/H (first-order, ~nadir view)."""
        if self.plant_h <= 0 or self.cam_h <= self.plant_h:
            return g
        return self.cam_xy + (g - self.cam_xy) * ((self.cam_h - self.plant_h) / self.cam_h)

    def measure(self, contour_px: np.ndarray, centroid_px) -> GroundMeasurement:
        if not self.calibrated:
            return GroundMeasurement(False, "none", note="UNCALIBRATED - pixel units only")
        c = self.pixels_to_ground(np.array([centroid_px]))[0]
        if contour_px is None or len(contour_px) < 3:
            return GroundMeasurement(True, self.mode, (float(c[0]), float(c[1])), note="no contour")
        poly = self.pixels_to_ground(contour_px)
        (_, _), (rw, rh), _ = cv2.minAreaRect(poly.astype(np.float32))
        note = "ESTIMATE: visible canopy footprint on ground plane"
        if self.plant_h > 0:
            note += f"; parallax-corrected for assumed plant height {self.plant_h:g} cm"
        return GroundMeasurement(
            True, self.mode, (float(c[0]), float(c[1])),
            float(np.ptp(poly[:, 0])), float(np.ptp(poly[:, 1])), polygon_area(poly),
            (float(max(rw, rh)), float(min(rw, rh))), poly, note)

    def ground_to_pixels(self, pts_cm: np.ndarray) -> np.ndarray | None:
        """Inverse mapping (for drawing the spray zone). Ignores distortion/parallax."""
        pts = np.asarray(pts_cm, dtype=np.float64).reshape(-1, 2)
        if self.mode == "homography":
            return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), np.linalg.inv(self.H)).reshape(-1, 2)
        if self.mode == "nadir":
            W, Himg = self.image_size
            gsd = 2.0 * self.cam_h * math.tan(math.radians(self.nadir.get("horizontal_fov_deg", 70.0)) / 2.0) / W
            if self.nadir.get("image_up_is_robot_forward", True):
                dv = (self.cam_xy[0] - pts[:, 0]) / gsd
                du = (self.cam_xy[1] - pts[:, 1]) / gsd
            else:
                du = (pts[:, 0] - self.cam_xy[0]) / gsd
                dv = (self.cam_xy[1] - pts[:, 1]) / gsd
            return np.stack([du + W / 2.0, dv + Himg / 2.0], axis=1)
        return None
