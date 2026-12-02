"""Spray targeting, spray calculation and SIMULATED spray commands.

The five quantities are kept separate on purpose:
  1. target area            - from localisation (ground footprint of the weed), cm^2
  2. spray liquid volume    - litres of mix leaving the nozzle  = flow_rate * duration
  3. product rate / concentration - from the PRODUCT LABEL (config), never invented here
  4. nozzle flow rate       - a property of the nozzle + pressure (measure it), L/min
  5. spray duration         - how long the valve is open

A bigger weed does NOT automatically get "more chemical": with a fixed nozzle on a
moving robot the valve is simply open while the wetted band passes over the target
(duration = band length / speed), so the *rate per sprayed area* stays the same
as the label rate. That is how commercial spot sprayers work.

There is NO hardware output in this module. Every command is a printed/logged dict.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

HARDWARE_OUTPUT_ENABLED = False   # hard-coded. This software phase never drives a pump/solenoid.


@dataclass
class SprayPlan:
    simulated: bool
    calibrated: bool
    target_area_cm2: float | None
    sprayed_area_cm2: float | None
    duration_s: float
    liquid_volume_ml: float
    flow_rate_l_per_min: float
    applied_rate_l_per_ha: float | None
    label_carrier_l_per_ha: float | None
    product_amount: str
    concentration: str
    time_to_nozzle_s: float | None
    notes: list
    delay_s: float = 0.0          # wait between the decision and opening the (simulated) valve
    delay_basis: str = ""


def compute_spray_plan(meas, nozzle: dict, spray: dict, speed_mps: float) -> SprayPlan:
    flow = float(nozzle.get("flow_rate_l_per_min", 0.0))
    notes = ["SIMULATED - no hardware actuated"]
    carrier = spray.get("carrier_volume_l_per_ha")
    prod_rate = spray.get("product_rate_per_ha")
    unit = spray.get("product_rate_unit", "")
    lo, hi = float(spray.get("min_pulse_s", 0.05)), float(spray.get("max_pulse_s", 2.0))

    if meas is None or not meas.calibrated or meas.area_cm2 is None:
        dur = float(spray.get("uncalibrated_pulse_s", 0.2))
        vol_ml = flow / 60.0 * dur * 1000.0
        notes.append("UNCALIBRATED: fixed pulse, no physical area -> no application rate can be computed")
        return SprayPlan(True, False, None, None, dur, vol_ml, flow, None, carrier, "N/A (uncalibrated)",
                         "N/A", None, notes)

    margin = float(spray.get("spray_margin_cm", 2.0))
    band_w = float(nozzle.get("spray_pattern_width_cm", 15.0))
    band_len = meas.length_x_cm + 2 * margin
    sprayed_area = band_len * band_w  # cm^2 wetted by one fixed nozzle band
    if meas.width_y_cm > band_w:
        notes.append(f"target wider ({meas.width_y_cm:.1f} cm) than nozzle band ({band_w:.1f} cm): partial coverage")

    time_to_nozzle = None
    if speed_mps > 0:
        dur = band_len / (speed_mps * 100.0)
        dx = meas.centroid_cm[0] - float(nozzle.get("x_cm", 0.0))
        time_to_nozzle = dx / (speed_mps * 100.0)
        notes.append("moving: duration = (target length + 2*margin) / speed")
    else:
        if carrier:
            # stationary: dispense the label carrier volume for the sprayed area
            vol_l = float(carrier) * sprayed_area / 1e8   # cm^2 -> ha
            dur = vol_l / (flow / 60.0) if flow > 0 else 0.0
            notes.append("stationary: duration = carrier_volume * sprayed_area / flow")
        else:
            dur = float(spray.get("uncalibrated_pulse_s", 0.2))
            notes.append("stationary and no carrier_volume_l_per_ha configured: fixed simulated pulse")
    clamped = min(max(dur, lo), hi)
    if abs(clamped - dur) > 1e-9:
        notes.append(f"duration clamped {dur:.3f}s -> {clamped:.3f}s (safety limits)")
    dur = clamped
    vol_ml = flow / 60.0 * dur * 1000.0
    applied = (vol_ml / 1000.0) / (sprayed_area / 1e8) if sprayed_area > 0 else None
    if carrier and applied:
        dev = (applied - float(carrier)) / float(carrier) * 100
        if abs(dev) > 15:
            notes.append(f"applied rate deviates {dev:+.0f}% from label carrier volume - adjust speed/nozzle")
    if carrier and prod_rate:
        prod_amt = float(prod_rate) * sprayed_area / 1e8
        product = f"{prod_amt:.4g} {unit} (label rate {prod_rate} {unit}/ha x sprayed area)"
        conc = f"{float(prod_rate) / float(carrier):.4g} {unit} product per L of mix"
    else:
        product, conc = "NOT CONFIGURED (needs product label rate)", "NOT CONFIGURED"
    return SprayPlan(True, True, meas.area_cm2, sprayed_area, dur, vol_ml, flow, applied, carrier, product, conc,
                     time_to_nozzle, notes)


def spray_delay(plan: "SprayPlan", spray: dict, nozzle: dict, speed_mps: float) -> tuple[float, str]:
    """How long to wait before opening the valve.

    moving robot + calibrated : the target is still in front of the nozzle. The pulse
                                (length = target + 2*margin) is centred on the target, so
                                delay = time_to_nozzle - duration/2 - valve_latency
    stationary / uncalibrated : fixed `spray.fixed_delay_s` (demo setting; 0 = immediately)
    `spray.delay_mode: fixed` forces the fixed delay even when moving.
    """
    mode = spray.get("delay_mode", "auto")
    lat = float(nozzle.get("valve_latency_s", 0.0))
    if mode == "auto" and speed_mps > 0 and plan.calibrated and plan.time_to_nozzle_s is not None:
        d = plan.time_to_nozzle_s - plan.duration_s / 2 - lat
        if d < 0:
            return 0.0, f"target already at/behind nozzle ({plan.time_to_nozzle_s:.2f} s) - spray immediately"
        return d, (f"travel time to nozzle {plan.time_to_nozzle_s:.2f} s at {speed_mps:.2f} m/s, "
                   f"minus half the spray pulse and valve latency {lat:.2f} s")
    d = max(0.0, float(spray.get("fixed_delay_s", 2.0)))
    why = "stationary" if speed_mps <= 0 else ("uncalibrated" if not plan.calibrated else "delay_mode: fixed")
    return d, f"fixed delay from config ({why})"


class SprayController:
    """Decides SPRAY_ON / NO_SPRAY once per tracked plant, with safety interlocks."""

    def __init__(self, spray_cfg: dict, nozzle_cfg: dict, robot_cfg: dict):
        self.s, self.n, self.r = spray_cfg, nozzle_cfg, robot_cfg
        self.enabled = bool(spray_cfg.get("enabled_at_start", True))
        self.last_event_t = -1e9
        self.event_times: list[float] = []
        ts = spray_cfg.get("target_species", "all")
        self.targets = None if ts in (None, "all") else set(ts)
        assert HARDWARE_OUTPUT_ENABLED is False, "Hardware output must stay disabled in this phase"

    @property
    def speed(self) -> float:
        return float(self.r.get("speed_mps", 0.0))

    def in_zone(self, meas, centroid_px, frame_wh) -> bool:
        if meas is not None and meas.calibrated and meas.centroid_cm is not None:
            x, y = meas.centroid_cm
            zx, zy = self.s.get("zone_x_cm", [-1e9, 1e9]), self.s.get("zone_y_cm", [-1e9, 1e9])
            return zx[0] <= x <= zx[1] and zy[0] <= y <= zy[1]
        w, h = frame_wh
        fx, fy = self.s.get("zone_image_x_frac", [0, 1]), self.s.get("zone_image_y_frac", [0, 1])
        return fx[0] <= centroid_px[0] / w <= fx[1] and fy[0] <= centroid_px[1] / h <= fy[1]

    def evaluate(self, track, species: str, conf: float, meas, centroid_px, frame_wh,
                 world_xy, tracks, now: float):
        """Returns (decision, reason, plan|None). decision None = keep waiting (no command yet)."""
        if track.decision is not None:
            return track.decision, track.reason, None
        if track.hits < int(self.s.get("min_track_hits", 3)):
            return None, f"confirming ({track.hits}/{self.s.get('min_track_hits', 3)})", None
        role = track.role
        if role == "crop":
            return "NO_SPRAY", "CROP / non-target plant", None
        if role not in ("weed", "plant"):
            return "NO_SPRAY", f"segmenter class role '{role}' is not a spray target", None
        if species == "UNCERTAIN" or species is None:
            patience = int(self.s.get("uncertain_patience_hits", 10))
            if track.hits < patience:
                return None, f"uncertain ({conf:.2f}) - gathering more views {track.hits}/{patience}", None
            return "NO_SPRAY", f"UNCERTAIN species (fused conf {conf:.2f} below threshold)", None
        if role == "plant":
            return "NO_SPRAY", ("class-agnostic segmenter cannot tell crop from weed; "
                                "train with crop/weed labels to enable spraying"), None
        if self.targets is not None and species not in self.targets:
            return "NO_SPRAY", f"{species} not in target_species list", None
        if meas is not None and meas.calibrated and meas.area_cm2 is not None:
            a = meas.area_cm2
            if a < float(self.s.get("min_target_area_cm2", 0)):
                return "NO_SPRAY", f"target too small ({a:.1f} cm2)", None
            if a > float(self.s.get("max_target_area_cm2", 1e9)):
                return "NO_SPRAY", f"target too large ({a:.0f} cm2) - likely merged canopy / mis-segmentation", None
            reach = float(self.n.get("spray_pattern_width_cm", 15.0)) / 2 + meas.width_y_cm / 2
            if abs(meas.centroid_cm[1] - float(self.n.get("y_cm", 0.0))) > reach:
                return "NO_SPRAY", "outside nozzle lateral reach", None
        if tracks.near_sprayed(world_xy):
            return "NO_SPRAY", "already sprayed at this location (duplicate)", None
        # Remaining checks are temporary: return None so we retry on later frames.
        if not self.in_zone(meas, centroid_px, frame_wh):
            return None, "waiting: outside spray zone", None
        if not self.enabled:
            return None, "spraying disabled (press 's')", None
        if now - self.last_event_t < float(self.s.get("cooldown_s", 0.5)):
            return None, "cooldown", None
        self.event_times = [t for t in self.event_times if now - t < 60]
        if len(self.event_times) >= int(self.s.get("max_events_per_minute", 60)):
            return None, "rate limit reached (safety)", None
        plan = compute_spray_plan(meas, self.n, self.s, self.speed)
        plan.delay_s, plan.delay_basis = spray_delay(plan, self.s, self.n, self.speed)
        self.last_event_t = now
        self.event_times.append(now)
        return "SPRAY_ON", "confirmed weed in spray zone", plan


def format_event(cmd: str, species: str, conf: float, inst, meas, plan, reason: str, track_id) -> str:
    x1, y1, x2, y2 = [int(round(v)) for v in inst.box]
    lines = ["WEED DETECTED" if cmd == "SPRAY_ON" else "PLANT DETECTED",
             f"Track ID: {track_id}",
             f"Segmenter class: {inst.seg_class} ({inst.det_conf:.2f})",
             f"Species: {species}",
             f"Confidence: {conf:.3f}",
             f"Bounding Box: [{x1}, {y1}, {x2}, {y2}]",
             f"Centroid: [{inst.centroid_px[0]:.1f}, {inst.centroid_px[1]:.1f}] px",
             f"Mask Area: {inst.area_px} px"]
    if meas is not None and meas.calibrated and meas.area_cm2 is not None:
        lines += [f"Estimated Physical Size: {meas.length_x_cm:.1f} cm (along travel) x {meas.width_y_cm:.1f} cm "
                  f"(across), canopy area {meas.area_cm2:.1f} cm2  [{meas.note}]",
                  f"Target Position: X={meas.centroid_cm[0]:.1f} cm, Y={meas.centroid_cm[1]:.1f} cm (robot frame)"]
    else:
        lines += ["Estimated Physical Size: UNCALIBRATED", "Target Position: UNCALIBRATED (pixel only)"]
    if plan is not None:
        rate = f"{plan.applied_rate_l_per_ha:.0f} L/ha" if plan.applied_rate_l_per_ha else "N/A"
        lines += [f"Simulated Spray Volume: {plan.liquid_volume_ml:.2f} mL (applied rate {rate})",
                  f"Spray Duration: {plan.duration_s:.3f} s",
                  f"Product: {plan.product_amount}",
                  f"Time to nozzle: {plan.time_to_nozzle_s:.2f} s" if plan.time_to_nozzle_s is not None
                  else "Time to nozzle: N/A (stationary)",
                  f"Spray Delay: {plan.delay_s:.2f} s  ({plan.delay_basis})",
                  "Notes: " + "; ".join(plan.notes)]
    lines.append(f"Reason: {reason}")
    if cmd == "SPRAY_ON" and plan is not None:
        lines.append(f"COMMAND: SPRAY_ON in {plan.delay_s:.2f} s for {plan.duration_s:.2f} s  [SIMULATED]")
    else:
        lines.append(f"COMMAND: {cmd}  [SIMULATED]")
    return "\n".join(lines)


def now_s() -> float:
    return time.monotonic()
