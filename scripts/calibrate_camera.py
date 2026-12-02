"""Camera calibration for physical localisation (ground-plane homography).

Procedure (fix the camera on the robot FIRST - any change of height/tilt = recalibrate):
 1. Put 4-8 markers flat on the ground in view (e.g. corners of an A3 sheet, bottle caps,
    tape crosses). Spread them over the whole image. Measure each marker's position in the
    ROBOT frame in cm (X forward, Y left, from the same origin used for nozzle.x_cm/y_cm).
    Write them to a YAML file, e.g. configs/calib_points.yaml:
        points:
          - [30.0, 20.0]     # marker 1: X cm, Y cm
          - [30.0, -20.0]
          - [60.0, -20.0]
          - [60.0, 20.0]
 2. Grab a frame at the SAME resolution you run at:
        python scripts/calibrate_camera.py capture --out runs/calib_frame.png
 3. Click the markers in the same order:
        python scripts/calibrate_camera.py homography --image runs/calib_frame.png --points configs/calib_points.yaml
    (no GUI? pass --pixels "u1,v1;u2,v2;..." read from any image viewer)
 4. Check with a ruler on the ground - click its two ends, distance is printed:
        python scripts/calibrate_camera.py verify --image runs/calib_frame.png

Optional lens-distortion calibration (wide-angle cams), 15-25 checkerboard photos:
        python scripts/calibrate_camera.py intrinsics --images runs/chessboard/ --board 9x6 --square-mm 25
   then pass --intrinsics configs/intrinsics.yaml to `homography`.
"""
import argparse
import glob
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import yaml

from krishirakshak.config import load_config, resolve_path


def click_points(img, n, title):
    pts = []
    disp = img.copy()

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append((x, y))
            cv2.drawMarker(disp, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(disp, str(len(pts)), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, cb)
    while len(pts) < n:
        cv2.imshow(title, disp)
        k = cv2.waitKey(20) & 0xFF
        if k == 27:
            raise SystemExit("aborted")
        if k == ord("u") and pts:   # undo
            pts.pop()
            disp[:] = img
            for i, p in enumerate(pts):
                cv2.drawMarker(disp, p, (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
    cv2.imshow(title, disp)
    cv2.waitKey(400)
    cv2.destroyWindow(title)
    return np.array(pts, dtype=np.float64)


def cmd_capture(a, cfg):
    from krishirakshak.camera.source import FrameSource
    src = FrameSource.from_config(cfg["camera"], a.camera).start()
    fr = None
    for _ in range(30):                  # let auto-exposure settle
        fr = src.read(timeout=3) or fr
    src.stop()
    if fr is None:
        raise SystemExit("no frame from camera")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, fr.image)
    print(f"saved {a.out} ({fr.image.shape[1]}x{fr.image.shape[0]})")


def cmd_intrinsics(a, cfg):
    cols, rows = map(int, a.board.lower().split("x"))
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * a.square_mm
    obj, img_pts, size = [], [], None
    files = sorted(glob.glob(str(Path(a.images) / "*")))
    for f in files:
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        size = g.shape[::-1]
        ok, c = cv2.findChessboardCorners(g, (cols, rows))
        if ok:
            c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            obj.append(objp)
            img_pts.append(c)
    print(f"chessboard found in {len(obj)}/{len(files)} images")
    if len(obj) < 8:
        raise SystemExit("need >= 8 good views")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img_pts, size, None, None)
    out = {"image_size": list(size), "camera_matrix": K.tolist(), "dist_coeffs": dist.ravel().tolist(),
           "rms_reprojection_px": float(rms)}
    yaml.safe_dump(out, open(a.out, "w"))
    print(f"RMS reprojection error {rms:.3f} px (good: < 0.5) -> {a.out}")


def cmd_homography(a, cfg):
    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"cannot read {a.image}")
    h, w = img.shape[:2]
    world = np.array(yaml.safe_load(open(a.points))["points"], dtype=np.float64)
    if len(world) < 4:
        raise SystemExit("need >= 4 ground points")
    if a.pixels:
        px = np.array([[float(v) for v in p.split(",")] for p in a.pixels.split(";")])
    else:
        print(f"Click the {len(world)} markers IN ORDER (u = undo, Esc = abort)")
        px = click_points(img, len(world), "click markers in order")
    if len(px) != len(world):
        raise SystemExit(f"{len(px)} pixels for {len(world)} world points")
    K = dist = None
    if a.intrinsics:
        intr = yaml.safe_load(open(a.intrinsics))
        K, dist = np.array(intr["camera_matrix"]), np.array(intr["dist_coeffs"])
        px_u = cv2.undistortPoints(px.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
    else:
        px_u = px
    H, _ = cv2.findHomography(px_u, world, 0)
    proj = cv2.perspectiveTransform(px_u.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(proj - world, axis=1)
    print("point  world(cm)        projected(cm)      error(cm)")
    for i, (wpt, ppt, e) in enumerate(zip(world, proj, err)):
        print(f"{i + 1:4d}  {wpt[0]:7.1f},{wpt[1]:7.1f}  {ppt[0]:7.1f},{ppt[1]:7.1f}   {e:6.2f}")
    rmse = float(np.sqrt((err ** 2).mean()))
    if len(world) == 4:
        print("NOTE: with exactly 4 points the fit is exact (error 0) - add more points to measure accuracy.")
    print(f"RMSE {rmse:.2f} cm")
    out = {"homography": H.tolist(), "image_size": [w, h], "camera_matrix": None if K is None else K.tolist(),
           "dist_coeffs": None if dist is None else dist.ravel().tolist(), "pixels": px.tolist(),
           "world_points_cm": world.tolist(), "rmse_cm": rmse, "created": datetime.now().isoformat(timespec="seconds"),
           "frame": "robot frame: X forward, Y left, cm"}
    dst = resolve_path(a.out)
    yaml.safe_dump(out, open(dst, "w"), sort_keys=False)
    print(f"saved {dst}. Set localization.mode: homography in configs/pipeline.yaml")


def cmd_verify(a, cfg):
    from krishirakshak.localization.ground import GroundProjector
    img = cv2.imread(a.image)
    loc = GroundProjector.from_config(dict(cfg["localization"], mode="homography"), resolve_path,
                                      (img.shape[1], img.shape[0]))
    if not loc.calibrated:
        raise SystemExit("no calibration loaded")
    print("Click two points (e.g. the ends of a ruler lying on the ground). Esc to stop.")
    while True:
        try:
            px = click_points(img, 2, "verify: click 2 points")
        except SystemExit:
            break
        g = loc.pixels_to_ground(px)
        d = float(np.linalg.norm(g[0] - g[1]))
        print(f"P1 {g[0].round(1)} cm, P2 {g[1].round(1)} cm -> distance {d:.1f} cm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/pipeline.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("capture"); p.add_argument("--out", default="runs/calib_frame.png"); p.add_argument("--camera")
    p = sub.add_parser("intrinsics"); p.add_argument("--images", required=True); p.add_argument("--board", default="9x6")
    p.add_argument("--square-mm", type=float, default=25.0); p.add_argument("--out", default="configs/intrinsics.yaml")
    p = sub.add_parser("homography"); p.add_argument("--image", required=True); p.add_argument("--points", required=True)
    p.add_argument("--pixels"); p.add_argument("--intrinsics"); p.add_argument("--out", default="configs/calibration.yaml")
    p = sub.add_parser("verify"); p.add_argument("--image", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    {"capture": cmd_capture, "intrinsics": cmd_intrinsics, "homography": cmd_homography, "verify": cmd_verify}[a.cmd](a, cfg)


if __name__ == "__main__":
    main()
