"""Live USB-camera inference with simulated spraying.

    python scripts/run_camera.py                       # camera index from configs/pipeline.yaml
    python scripts/run_camera.py --camera 1 --record   # other camera, record processed video
    python scripts/run_camera.py --no-display          # headless (prints events only)

Keys: p = pause/resume, s = toggle simulated spraying, c = screenshot, r = record, q/Esc = quit
"""
import argparse

import _bootstrap  # noqa: F401
from krishirakshak.config import load_config
from krishirakshak.pipeline import run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--camera", type=int, default=None, help="camera index (overrides config)")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--segmenter", default=None, help="path to a YOLO-seg .pt (overrides config)")
    ap.add_argument("--speed", type=float, default=None, help="robot speed m/s (overrides config)")
    ap.add_argument("--delay", type=float, default=None,
                    help="fixed spray delay in seconds (sets delay_mode: fixed), e.g. --delay 2")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--allow-missing-classifier", action="store_true",
                    help="run without the MobileNetV3 weights (all weeds -> NO_SPRAY)")
    a = ap.parse_args()
    ov = {"camera": {}}
    if a.width:
        ov["camera"]["width"] = a.width
    if a.height:
        ov["camera"]["height"] = a.height
    if a.speed is not None:
        ov["robot"] = {"speed_mps": a.speed}
    if a.delay is not None:
        ov.setdefault("spray", {}).update({"delay_mode": "fixed", "fixed_delay_s": a.delay})
    cfg = load_config(a.config, ov)
    run(cfg, source=a.camera, segmenter_weights=a.segmenter, allow_missing_classifier=a.allow_missing_classifier,
        show=not a.no_display, record=a.record)


if __name__ == "__main__":
    main()
