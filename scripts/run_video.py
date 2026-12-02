"""Run the full pipeline on a video file (for testing without the camera).

    python scripts/run_video.py --video datasets/test_videos/field.mp4
    python scripts/run_video.py --video clip.mp4 --fast --record --no-display   # every frame, max speed
    python scripts/run_video.py --video clip.mp4 --loop                          # demo loop
"""
import argparse

import _bootstrap  # noqa: F401
from krishirakshak.config import load_config
from krishirakshak.pipeline import run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--segmenter", default=None)
    ap.add_argument("--speed", type=float, default=None, help="robot speed m/s for the simulation")
    ap.add_argument("--fast", action="store_true", help="process every frame as fast as possible (no real-time drop)")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--delay", type=float, default=None,
                    help="fixed spray delay in seconds (sets delay_mode: fixed), e.g. --delay 2")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--allow-missing-classifier", action="store_true")
    a = ap.parse_args()
    ov = {"camera": {"video_realtime": not a.fast, "loop_video": a.loop}}
    if a.speed is not None:
        ov["robot"] = {"speed_mps": a.speed}
    if a.delay is not None:
        ov.setdefault("spray", {}).update({"delay_mode": "fixed", "fixed_delay_s": a.delay})
    cfg = load_config(a.config, ov)
    run(cfg, source=a.video, segmenter_weights=a.segmenter, allow_missing_classifier=a.allow_missing_classifier,
        max_frames=a.max_frames, show=not a.no_display, record=a.record)


if __name__ == "__main__":
    main()
