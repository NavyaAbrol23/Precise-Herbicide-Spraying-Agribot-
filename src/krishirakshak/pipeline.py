"""End-to-end pipeline:
camera frame -> instance segmentation (+tracking) -> species classification ->
ground localisation & size -> spray decision & calculation -> SIMULATED command.

`Pipeline.process()` is frame-in / results-out, so it can later be wrapped by other
front-ends (e.g. a ROS2 node) without changes. This phase uses the standalone OpenCV app (run()).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime

import cv2
import numpy as np

from .classification.classifier import UNCERTAIN, WeedClassifier
from .config import resolve_path
from .localization.ground import GroundProjector
from .segmentation.segmenter import PlantSegmenter
from .spray_control.spray import SprayController, format_event
from .tracking.track_manager import TrackManager
from .visualization.overlay import draw_frame, state_of


class Pipeline:
    def __init__(self, cfg: dict, segmenter_weights=None, allow_missing_classifier=False):
        self.cfg = cfg
        self.seg = PlantSegmenter.from_config(cfg["segmenter"], resolve_path, segmenter_weights)
        try:
            self.cls = WeedClassifier.from_config(cfg["classifier"], resolve_path)
        except FileNotFoundError as e:
            if not allow_missing_classifier:
                raise
            print(f"[pipeline] WARNING: {e}\n[pipeline] Continuing WITHOUT species classifier: every weed is "
                  f"UNCLASSIFIED -> NO_SPRAY.")
            self.cls = None
        w, h = cfg["camera"].get("width", 1280), cfg["camera"].get("height", 720)
        self.loc = GroundProjector.from_config(cfg["localization"], resolve_path, (w, h))
        self.tracks = TrackManager(cfg["classifier"].get("track_smoothing", 0.6),
                                   duplicate_radius_cm=cfg["spray"].get("duplicate_radius_cm", 5.0))
        self.spray = SprayController(cfg["spray"], cfg["nozzle"], cfg["robot"])
        self.t0 = None
        self.n_sprays = 0
        self._fps_t, self._fps = None, 0.0
        self.warning = ""
        self.scheduled: list[dict] = []   # pending simulated valve open/close events

    # ------------------------------------------------------------- per frame
    def process(self, frame: np.ndarray, t_capture: float | None = None, draw: bool = True) -> dict:
        now = time.monotonic()
        t_capture = t_capture or now
        if self.t0 is None:
            self.t0 = t_capture
        H, W = frame.shape[:2]
        self.warning = self.loc.check_frame_size(W, H) or ""

        t1 = time.perf_counter()
        insts = self.seg(frame, track=True)
        t2 = time.perf_counter()

        states = [self.tracks.get(i.track_id, now) for i in insts]
        # classify only plants that may be weeds and are still undecided
        todo = [k for k, (i, st) in enumerate(zip(insts, states))
                if i.role in ("weed", "plant") and st.decision is None and self.cls is not None]
        preds = self.cls.predict_instances(frame, [insts[k].box for k in todo],
                                           [insts[k].mask for k in todo]) if todo else []
        probs_by_k = {k: p.probs for k, p in zip(todo, preds)}
        t3 = time.perf_counter()

        robot_x_cm = float(self.spray.speed) * 100.0 * (t_capture - self.t0)  # constant-speed odometry
        items, events, dets = [], [], []
        n_targets = 0
        for k, (inst, st) in enumerate(zip(insts, states)):
            self.tracks.observe(st, now, inst.role, probs_by_k.get(k))
            if self.cls is not None and st.probs is not None:
                fused = self.cls.decide(st.probs)
                species, conf = fused.species, fused.confidence
            else:
                species = None if inst.role == "crop" else ("UNCLASSIFIED" if self.cls is None else UNCERTAIN)
                conf = 0.0
            if self.cls is None and inst.role in ("weed", "plant"):
                species = UNCERTAIN
            meas = self.loc.measure(inst.contour, inst.centroid_px)
            world = None
            if meas.calibrated and meas.centroid_cm is not None:
                world = (robot_x_cm + meas.centroid_cm[0], meas.centroid_cm[1])

            decision, reason, plan = self.spray.evaluate(st, species, conf, meas, inst.centroid_px, (W, H),
                                                         world, self.tracks, now)
            newly = decision is not None and st.decision is None
            if newly:
                st.decision, st.reason = decision, reason
                if decision == "SPRAY_ON":
                    self.tracks.mark_sprayed(st, world)
                    delay = plan.delay_s if plan else 0.0
                    dur = plan.duration_s if plan else 0.0
                    st.spray_at, st.spray_until = now + delay, now + delay + dur
                    self._schedule(st.track_id, species, delay, dur, now)
                    self.n_sprays += 1
                text = format_event(decision, species or "-", conf, inst, meas, plan, reason, st.track_id)
                ev = {"time": datetime.now().isoformat(timespec="milliseconds"), "command": decision,
                      "simulated": True, "track_id": st.track_id, "species": species, "confidence": conf,
                      "segmenter_class": inst.seg_class, "bbox_xyxy": [float(v) for v in inst.box],
                      "centroid_px": list(inst.centroid_px), "mask_area_px": inst.area_px,
                      "calibrated": meas.calibrated, "position_cm": meas.centroid_cm,
                      "size_cm": None if meas.area_cm2 is None else
                      {"length_x": meas.length_x_cm, "width_y": meas.width_y_cm, "area_cm2": meas.area_cm2},
                      "plan": None if plan is None else asdict(plan), "reason": reason, "text": text}
                st.event = ev
                events.append(ev)
            if species not in (None, UNCERTAIN, "UNCLASSIFIED") and inst.role == "weed" and st.decision != "NO_SPRAY":
                n_targets += 1
            size = None
            if meas.calibrated and meas.area_cm2 is not None:
                size = f"{meas.length_x_cm:.1f}x{meas.width_y_cm:.1f}cm {meas.area_cm2:.0f}cm2"
            status = st.decision or reason
            if st.decision == "SPRAY_ON":
                if now < st.spray_at:
                    status = f"SPRAY in {st.spray_at - now:.1f} s"
                elif now < max(st.spray_until, st.spray_at + 0.5):
                    status = "SPRAYING"
                else:
                    status = "SPRAYED"
            items.append({"tid": st.track_id, "mask": inst.mask, "box": inst.box, "centroid": inst.centroid_px,
                          "label": species if species not in (None,) else inst.seg_class,
                          "conf": conf if species not in (None,) else inst.det_conf, "size": size,
                          "status": status[:48], "state": state_of(inst.role, species, st.decision,
                                                                   st.spray_at <= now < max(st.spray_until, st.spray_at + 0.5))})
            dets.append({"track_id": st.track_id, "segmenter_class": inst.seg_class, "role": inst.role,
                         "det_conf": inst.det_conf, "species": species, "species_conf": conf,
                         "bbox_xyxy": [float(v) for v in inst.box], "centroid_px": list(inst.centroid_px),
                         "mask_area_px": inst.area_px, "position_cm": meas.centroid_cm,
                         "area_cm2": meas.area_cm2, "decision": st.decision, "status": reason})
        self.tracks.prune(now)
        events += self._fire_due(time.monotonic())
        t4 = time.perf_counter()

        if self._fps_t is not None:
            dt = now - self._fps_t
            # Windows' monotonic clock ticks every ~15.6 ms, so two fast frames can report dt == 0
            if dt > 0:
                self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt) if self._fps else 1.0 / dt
        if self._fps_t is None or now > self._fps_t:
            self._fps_t = now
        timing = {"seg_ms": (t2 - t1) * 1e3, "cls_ms": (t3 - t2) * 1e3, "post_ms": (t4 - t3) * 1e3,
                  "e2e_ms": (time.monotonic() - t_capture) * 1e3, "fps": self._fps}
        out = {"detections": dets, "events": events, "timing": timing, "n_plants": len(insts),
               "n_targets": n_targets}
        if draw:
            hud = dict(timing, n_plants=len(insts), n_targets=n_targets, n_sprays=self.n_sprays,
                       spray_enabled=self.spray.enabled, calibrated=self.loc.calibrated, loc_mode=self.loc.mode,
                       warning=self.warning)
            out["hud"] = hud
            out["items"] = items
            out["annotated"] = draw_frame(frame, items, hud, self.zone_polygon_px((W, H)))
        return out

    # ----------------------------------------------------- spray scheduler
    def _schedule(self, track_id, species, delay_s, duration_s, now):
        self.scheduled.append({"track_id": track_id, "species": species, "open_at": now + delay_s,
                               "close_at": now + delay_s + duration_s, "delay_s": delay_s,
                               "duration_s": duration_s, "opened": False})

    def _fire_due(self, now) -> list[dict]:
        """Emit VALVE_OPEN / VALVE_CLOSE when their time comes (checked every frame, so timing is
        accurate to about one frame period). Cancelled if simulated spraying is switched off."""
        out, keep = [], []
        for job in self.scheduled:
            def ev(cmd, extra=""):
                t = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                txt = (f"[{t}] COMMAND: {cmd}  track {job['track_id']} ({job['species']}){extra}  [SIMULATED]")
                return {"time": datetime.now().isoformat(timespec="milliseconds"), "command": cmd,
                        "simulated": True, "track_id": job["track_id"], "species": job["species"],
                        "delay_s": job["delay_s"], "duration_s": job["duration_s"], "text": txt}
            if not self.spray.enabled and not job["opened"]:
                out.append(ev("SPRAY_CANCELLED", " - spraying disabled before the valve opened"))
                continue
            if not job["opened"] and now >= job["open_at"]:
                job["opened"] = True
                out.append(ev("VALVE_OPEN", f" after {job['delay_s']:.2f} s delay, for {job['duration_s']:.2f} s"))
            if job["opened"] and now >= job["close_at"]:
                out.append(ev("VALVE_CLOSE"))
                continue
            keep.append(job)
        self.scheduled = keep
        return out

    def zone_polygon_px(self, frame_wh):
        s = self.cfg["spray"]
        if self.loc.calibrated:
            (x0, x1), (y0, y1) = s.get("zone_x_cm", [-50, 50]), s.get("zone_y_cm", [-50, 50])
            # sample the rectangle edges so perspective is drawn correctly
            t = np.linspace(0, 1, 20)
            edges = np.concatenate([np.stack([x0 + (x1 - x0) * t, np.full_like(t, y0)], 1),
                                    np.stack([np.full_like(t, x1), y0 + (y1 - y0) * t], 1),
                                    np.stack([x1 - (x1 - x0) * t, np.full_like(t, y1)], 1),
                                    np.stack([np.full_like(t, x0), y1 - (y1 - y0) * t], 1)])
            px = self.loc.ground_to_pixels(edges)
            if px is None:
                return None
            W, H = frame_wh
            return np.clip(px, [-W, -H], [2 * W, 2 * H])
        W, H = frame_wh
        fx, fy = s.get("zone_image_x_frac", [0, 1]), s.get("zone_image_y_frac", [0, 1])
        if fx == [0, 1] and fy == [0, 1]:
            return None
        return np.array([[fx[0] * W, fy[0] * H], [fx[1] * W, fy[0] * H], [fx[1] * W, fy[1] * H],
                         [fx[0] * W, fy[1] * H]])


# ====================================================================== app
def run(cfg: dict, source=None, segmenter_weights=None, allow_missing_classifier=False, max_frames=0,
        show=None, record=False):
    """Standalone OpenCV application."""
    from .camera.source import FrameSource

    out_cfg = cfg.get("output", {})
    show = out_cfg.get("show_window", True) if show is None else show
    log_dir = resolve_path(out_cfg.get("log_dir", "runs"))
    session = log_dir / datetime.now().strftime("session_%Y%m%d_%H%M%S")
    session.mkdir(parents=True, exist_ok=True)
    print(f"[app] logging to {session}")
    pipe = Pipeline(cfg, segmenter_weights, allow_missing_classifier)
    src = FrameSource.from_config(cfg["camera"], source).start()
    events_f = open(session / "events.jsonl", "a", encoding="utf-8")
    timing_f = open(session / "timing.csv", "w", encoding="utf-8")
    timing_f.write("frame,seg_ms,cls_ms,post_ms,e2e_ms,n_plants\n")
    writer, paused, last_annot, n = None, False, None, 0
    win = out_cfg.get("window_name", "KrishiRakshak")
    scale = float(out_cfg.get("display_scale", 1.0))
    try:
        while True:
            if not paused:
                fr = src.read(timeout=1.0)
                if fr is None:
                    if src.finished:
                        print(f"[app] {src.status}")
                        break
                    if show and last_annot is not None:
                        cv2.imshow(win, last_annot)
                        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                            break
                    continue
                res = pipe.process(fr.image, fr.timestamp, draw=show or record or writer is not None)
                n += 1
                tm = res["timing"]
                timing_f.write(f"{fr.index},{tm['seg_ms']:.2f},{tm['cls_ms']:.2f},{tm['post_ms']:.2f},"
                               f"{tm['e2e_ms']:.2f},{res['n_plants']}\n")
                for ev in res["events"]:
                    if out_cfg.get("print_events", True):
                        if ev["command"] in ("VALVE_OPEN", "VALVE_CLOSE", "SPRAY_CANCELLED"):
                            print(ev["text"])
                        else:
                            print("\n" + ev["text"] + "\n" + "-" * 60)
                    events_f.write(json.dumps({k: v for k, v in ev.items() if k != "text"}, default=float) + "\n")
                events_f.flush()
                last_annot = res.get("annotated")
                if record and writer is None and last_annot is not None:
                    h, w = last_annot.shape[:2]
                    writer = cv2.VideoWriter(str(session / "processed.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             float(cfg["camera"].get("fps", 30)), (w, h))
                    print(f"[app] recording -> {session / 'processed.mp4'}")
                if writer is not None and last_annot is not None:
                    writer.write(last_annot)
                if max_frames and n >= max_frames:
                    break
            if show and last_annot is not None:
                disp = last_annot if scale == 1.0 else cv2.resize(last_annot, None, fx=scale, fy=scale)
                if paused:
                    disp = disp.copy()
                    cv2.putText(disp, "PAUSED", (disp.shape[1] // 2 - 80, disp.shape[0] // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                cv2.imshow(win, disp)
                key = cv2.waitKey(1 if not paused else 30) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("p"):
                    paused = not paused
                    print(f"[app] {'paused' if paused else 'resumed'}")
                elif key == ord("s"):
                    pipe.spray.enabled = not pipe.spray.enabled
                    print(f"[app] simulated spraying {'ENABLED' if pipe.spray.enabled else 'DISABLED'}")
                elif key == ord("c"):
                    p = session / f"screenshot_{datetime.now():%H%M%S_%f}.png"
                    cv2.imwrite(str(p), last_annot)
                    print(f"[app] saved {p}")
                elif key == ord("r"):
                    record = not record
                    if not record and writer is not None:
                        writer.release()
                        writer = None
                        print("[app] recording stopped")
    except KeyboardInterrupt:
        print("\n[app] interrupted")
    finally:
        src.stop()
        events_f.close()
        timing_f.close()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        print(f"[app] processed {n} frames, {pipe.n_sprays} simulated spray events. Logs: {session}")
    return session