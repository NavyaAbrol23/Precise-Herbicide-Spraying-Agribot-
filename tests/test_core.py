"""Unit tests (no GPU, no datasets, no trained weights needed).

    python -m pytest tests -q
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from krishirakshak.classification.classifier import VAL_TRANSFORM, WeedClassifier, build_model  # noqa: E402
from krishirakshak.config import load_config  # noqa: E402
from krishirakshak.localization.ground import GroundProjector, polygon_area  # noqa: E402
from krishirakshak.segmentation.segmenter import PlantInstance  # noqa: E402
from krishirakshak.spray_control.spray import (HARDWARE_OUTPUT_ENABLED, SprayController,  # noqa: E402
                                               compute_spray_plan, spray_delay)
from krishirakshak.tracking.track_manager import TrackManager  # noqa: E402
from krishirakshak.yolo_io import mask_to_polygons, merge_polygons, polygon_line, rasterize, read_label_file  # noqa: E402

CFG = load_config(ROOT / "configs" / "pipeline.yaml")


# --------------------------------------------------------------- localisation
def make_h():
    # synthetic: 10 px per cm, image up = +X forward, image right = -Y; pixel (640,360) = (50, 0) cm
    px = np.array([[540, 260], [740, 260], [740, 460], [540, 460]], float)
    world = np.array([[60, 10], [60, -10], [40, -10], [40, 10]], float)
    H, _ = cv2.findHomography(px, world)
    return H


def test_homography_maps_known_points():
    loc = GroundProjector("homography", make_h(), (1280, 720))
    g = loc.pixels_to_ground(np.array([[640, 360], [540, 260]]))
    assert np.allclose(g, [[50, 0], [60, 10]], atol=1e-6)


def test_measure_square_size_and_area():
    loc = GroundProjector("homography", make_h(), (1280, 720))
    sq = np.array([[600, 320], [680, 320], [680, 400], [600, 400]])  # 80 px = 8 cm square
    m = loc.measure(sq, (640, 360))
    assert m.calibrated
    assert m.length_x_cm == pytest.approx(8, abs=1e-6) and m.width_y_cm == pytest.approx(8, abs=1e-6)
    assert m.area_cm2 == pytest.approx(64, abs=1e-6)
    assert m.centroid_cm == pytest.approx((50, 0), abs=1e-6)


def test_parallax_correction_shrinks_by_h_over_H():
    loc = GroundProjector("homography", make_h(), (1280, 720), plant_height_cm=10, camera_height_cm=50,
                          camera_ground_xy=(50, 0))
    m = loc.measure(np.array([[600, 320], [680, 320], [680, 400], [600, 400]]), (640, 360))
    assert m.length_x_cm == pytest.approx(8 * 40 / 50, rel=1e-6)


def test_nadir_gsd_and_inverse():
    loc = GroundProjector("nadir", image_size=(1280, 720),
                          nadir={"camera_height_cm": 50, "horizontal_fov_deg": 90, "camera_x_cm": 0, "camera_y_cm": 0})
    gsd = 2 * 50 * math.tan(math.radians(45)) / 1280
    g = loc.pixels_to_ground(np.array([[640 + 100, 360 - 50]]))[0]
    assert g == pytest.approx((50 * gsd, -100 * gsd))      # up -> +X, right -> -Y
    back = loc.ground_to_pixels(np.array([g]))[0]
    assert back == pytest.approx((740, 310))


def test_uncalibrated_reports_pixels_only():
    m = GroundProjector("none").measure(np.zeros((4, 2)), (1, 1))
    assert not m.calibrated and m.area_cm2 is None


def test_polygon_area():
    assert polygon_area(np.array([[0, 0], [2, 0], [2, 3], [0, 3]], float)) == 6


# ----------------------------------------------------------------------- spray
class Meas:
    def __init__(self, x=50, y=0, L=6.0, W=4.0, A=20.0):
        self.calibrated, self.centroid_cm, self.length_x_cm, self.width_y_cm, self.area_cm2 = True, (x, y), L, W, A


def test_moving_spray_duration_and_rate():
    nozzle = dict(CFG["nozzle"], flow_rate_l_per_min=0.6, spray_pattern_width_cm=20, x_cm=-20)
    spray = dict(CFG["spray"], spray_margin_cm=2.0, carrier_volume_l_per_ha=None)
    p = compute_spray_plan(Meas(), nozzle, spray, speed_mps=0.5)
    assert p.duration_s == pytest.approx(10 / 50)                       # (6+4) cm / 50 cm/s
    assert p.liquid_volume_ml == pytest.approx(0.6 / 60 * 0.2 * 1000)   # 2 mL
    assert p.time_to_nozzle_s == pytest.approx(70 / 50)
    assert p.applied_rate_l_per_ha == pytest.approx(0.002 / (10 * 20 / 1e8))
    assert "NOT CONFIGURED" in p.product_amount                          # never invents a dose
    assert p.simulated


def test_stationary_uses_label_carrier_volume():
    nozzle = dict(CFG["nozzle"], flow_rate_l_per_min=0.6, spray_pattern_width_cm=20)
    spray = dict(CFG["spray"], carrier_volume_l_per_ha=200.0, product_rate_per_ha=1000.0, product_rate_unit="mL",
                 max_pulse_s=10, min_pulse_s=0.0)
    p = compute_spray_plan(Meas(), nozzle, spray, speed_mps=0.0)
    area_ha = 10 * 20 / 1e8
    assert p.liquid_volume_ml == pytest.approx(200 * area_ha * 1000, rel=1e-6)
    assert p.applied_rate_l_per_ha == pytest.approx(200, rel=1e-6)
    assert "5 mL product per L" in p.concentration
    clamped = compute_spray_plan(Meas(), nozzle, dict(spray, min_pulse_s=0.05), 0.0)  # 0.04 s -> 0.05 s
    assert clamped.duration_s == 0.05 and any("clamped" in n for n in clamped.notes)


def test_uncalibrated_fixed_pulse():
    p = compute_spray_plan(None, CFG["nozzle"], CFG["spray"], 0.0)
    assert not p.calibrated and p.applied_rate_l_per_ha is None
    assert p.duration_s == CFG["spray"]["uncalibrated_pulse_s"]


def test_hardware_output_is_disabled():
    assert HARDWARE_OUTPUT_ENABLED is False


def _decide(ctrl, tm, tid, role, species, conf, meas, now, hits=5):
    st = tm.get(tid, now)
    for _ in range(hits):
        tm.observe(st, now, role, None)
    return st, ctrl.evaluate(st, species, conf, meas, (640, 360), (1280, 720), (meas.centroid_cm if meas else None),
                             tm, now)


def test_decisions_crop_uncertain_weed_duplicate_cooldown():
    ctrl = SprayController(dict(CFG["spray"], cooldown_s=1.0, uncertain_patience_hits=3), CFG["nozzle"], CFG["robot"])
    tm = TrackManager()
    _, (d, r, _) = _decide(ctrl, tm, 1, "crop", None, 0, Meas(), 0.0)
    assert d == "NO_SPRAY" and "CROP" in r
    _, (d, r, _) = _decide(ctrl, tm, 2, "weed", "UNCERTAIN", 0.4, Meas(), 0.0)
    assert d == "NO_SPRAY" and "UNCERTAIN" in r
    st, (d, r, plan) = _decide(ctrl, tm, 3, "weed", "PalmerAmaranth", 0.95, Meas(), 0.0)
    assert d == "SPRAY_ON" and plan is not None
    tm.mark_sprayed(st, (50, 0))
    # new track id at the same place -> duplicate
    _, (d, r, _) = _decide(ctrl, tm, 4, "weed", "PalmerAmaranth", 0.95, Meas(51, 1), 5.0)
    assert d == "NO_SPRAY" and "duplicate" in r
    # different place but inside cooldown -> wait (None)
    _, (d, r, _) = _decide(ctrl, tm, 5, "weed", "Waterhemp", 0.95, Meas(50, 8), 0.5)
    assert d is None and r == "cooldown"


def test_size_and_species_filters_and_class_agnostic():
    ctrl = SprayController(dict(CFG["spray"], target_species=["Waterhemp"], max_target_area_cm2=100),
                           CFG["nozzle"], CFG["robot"])
    tm = TrackManager()
    _, (d, r, _) = _decide(ctrl, tm, 1, "weed", "Purslane", 0.9, Meas(), 0)
    assert d == "NO_SPRAY" and "not in target" in r
    _, (d, r, _) = _decide(ctrl, tm, 2, "weed", "Waterhemp", 0.9, Meas(A=500), 0)
    assert d == "NO_SPRAY" and "too large" in r
    _, (d, r, _) = _decide(ctrl, tm, 3, "plant", "Waterhemp", 0.9, Meas(), 0)
    assert d == "NO_SPRAY" and "class-agnostic" in r


def test_waits_until_min_hits_and_zone():
    ctrl = SprayController(dict(CFG["spray"], zone_x_cm=[0, 30]), CFG["nozzle"], CFG["robot"])
    tm = TrackManager()
    _, (d, r, _) = _decide(ctrl, tm, 1, "weed", "Waterhemp", 0.9, Meas(), 0, hits=1)
    assert d is None and "confirming" in r
    _, (d, r, _) = _decide(ctrl, tm, 2, "weed", "Waterhemp", 0.9, Meas(x=50), 0)
    assert d is None and "zone" in r


# ------------------------------------------------------------------ classifier
def test_classifier_loads_legacy_format_and_matches_transform(tmp_path):
    names = json.load(open(ROOT / "models" / "classifier" / "class_names.json"))
    assert len(names) == 15 and names == sorted(names)                   # ImageFolder order
    torch.manual_seed(0)
    m = build_model(15)
    w = tmp_path / "w.pth"
    torch.save({"module." + k: v for k, v in m.state_dict().items()}, w)  # DataParallel-style prefix
    clf = WeedClassifier(w, ROOT / "models" / "classifier" / "class_names.json", device="cpu",
                         confidence_threshold=0.99)
    frame = (np.random.default_rng(0).random((720, 1280, 3)) * 255).astype(np.uint8)
    pred = clf.predict_instances(frame, [[100, 100, 300, 200]])[0]
    crop = clf.crop_plant(frame, [100, 100, 300, 200])
    assert crop.size == (230, 230)                                      # square, 1.15 x max side
    with torch.inference_mode():
        ref = torch.softmax(m.eval()(VAL_TRANSFORM(crop)[None]), 1)[0].numpy()
    assert np.allclose(pred.probs, ref, atol=1e-5)
    assert pred.species == "UNCERTAIN"                                  # random weights -> low confidence


def test_classifier_rejects_wrong_class_count(tmp_path):
    w = tmp_path / "w.pth"
    torch.save(build_model(12).state_dict(), w)
    with pytest.raises(ValueError):
        WeedClassifier(w, ROOT / "models" / "classifier" / "class_names.json", device="cpu")


def test_missing_weights_message():
    with pytest.raises(FileNotFoundError, match="did not contain"):
        WeedClassifier(ROOT / "nope.pth", ROOT / "models" / "classifier" / "class_names.json")


def test_crop_at_border_is_padded():
    clf = WeedClassifier.__new__(WeedClassifier)
    clf.crop_margin, clf.mask_background = 1.0, False
    frame = np.zeros((100, 100, 3), np.uint8)
    assert clf.crop_plant(frame, [-20, -20, 20, 20]).size == (40, 40)


# --------------------------------------------------------------------- yolo io
def test_mask_polygon_roundtrip(tmp_path):
    m = np.zeros((100, 200), np.uint8)
    cv2.circle(m, (60, 50), 20, 1, -1)
    cv2.circle(m, (150, 50), 10, 1, -1)
    polys = mask_to_polygons(m, keep="all")
    assert len(polys) == 2
    line = polygon_line(1, merge_polygons(polys), 200, 100)
    (tmp_path / "a.txt").write_text(line)
    rows = read_label_file(tmp_path / "a.txt")
    c, mk = rasterize(rows, 200, 100)[0]
    inter = (mk & m.astype(bool)).sum() / m.sum()
    assert c == 1 and inter > 0.9


def test_via_parser_quirks():
    from prepare_cottonweeddet12 import TO_ID15, iter_via_entries, norm, region_label
    obj = {"_via_img_metadata": {"a.jpg1": {"filename": "a.jpg", "regions": {"shape_attributes": {}}}}}
    assert list(iter_via_entries(obj))[0][0] == "a.jpg"
    assert region_label({"CottonWeed": {"PalmerAmaranth": True}}) == "PalmerAmaranth"
    assert region_label({"CottonWeed": "MorningGlory"}) == "MorningGlory"
    assert TO_ID15[norm("PricklySida")] == "Prickly Sida"
    assert TO_ID15[norm("CutleafGroundcherry")] is None


# ---------------------------------------------- pipeline with a fake segmenter
class FakeSeg:
    """Returns one weed and one crop at fixed positions, with stable track ids."""
    names = {0: "crop", 1: "weed"}

    def __call__(self, frame, track=True):
        out = []
        for tid, role, (cx, cy) in ((1, "weed", (640, 360)), (2, "crop", (300, 360))):
            m = np.zeros(frame.shape[:2], bool)
            m[cy - 40:cy + 40, cx - 30:cx + 30] = True
            cnt = np.array([[cx - 30, cy - 40], [cx + 29, cy - 40], [cx + 29, cy + 39], [cx - 30, cy + 39]])
            out.append(PlantInstance(tid, role, role, 0.9, np.array([cx - 30, cy - 40, cx + 30, cy + 40], float), m,
                                     int(m.sum()), (cx, cy), cnt))
        return out


class FakeCls:
    class_names = ["PalmerAmaranth", "Waterhemp"]

    def predict_instances(self, frame, boxes, masks=None):
        from krishirakshak.classification.classifier import Prediction
        return [Prediction("PalmerAmaranth", "PalmerAmaranth", 0.95, np.array([0.95, 0.05])) for _ in boxes]

    def decide(self, p):
        from krishirakshak.classification.classifier import Prediction
        return Prediction("PalmerAmaranth" if p[0] > 0.7 else "UNCERTAIN", "PalmerAmaranth", float(p[0]), p)


def test_pipeline_one_spray_per_weed(tmp_path):
    from krishirakshak.pipeline import Pipeline
    cfg = load_config(ROOT / "configs" / "pipeline.yaml",
                      {"localization": {"mode": "nadir"}, "spray": {"cooldown_s": 0.0}})
    p = Pipeline.__new__(Pipeline)
    from krishirakshak.localization.ground import GroundProjector as GP
    p.cfg, p.seg, p.cls = cfg, FakeSeg(), FakeCls()
    p.loc = GP.from_config(cfg["localization"], lambda x: x, (1280, 720))
    p.tracks, p.spray = TrackManager(), SprayController(cfg["spray"], cfg["nozzle"], cfg["robot"])
    p.t0, p.n_sprays, p._fps_t, p._fps, p.warning, p.scheduled = None, 0, None, 0.0, "", []
    frame = np.zeros((720, 1280, 3), np.uint8)
    events = []
    import time as _t
    t_end = _t.monotonic() + 3.0
    while _t.monotonic() < t_end:                                    # fixed_delay_s default 2.0
        r = p.process(frame, draw=True)
        events += r["events"]
    decisions = sorted((e["track_id"], e["command"]) for e in events if e["command"] in ("SPRAY_ON", "NO_SPRAY"))
    assert decisions == [(1, "SPRAY_ON"), (2, "NO_SPRAY")]            # exactly once each, never repeated
    valve = [e for e in events if e["command"].startswith("VALVE")]
    assert [e["command"] for e in valve] == ["VALVE_OPEN", "VALVE_CLOSE"]
    dec = [e for e in events if e["command"] == "SPRAY_ON"][0]
    lag = (np.datetime64(valve[0]["time"]) - np.datetime64(dec["time"])) / np.timedelta64(1, "ms")
    assert 1900 <= lag <= 2600                                        # opened ~2 s after the decision
    ev = [e for e in events if e["command"] == "SPRAY_ON"][0]
    assert ev["simulated"] and ev["calibrated"] and "COMMAND: SPRAY_ON" in ev["text"]
    assert r["annotated"].shape == frame.shape


def test_spray_delay_modes():
    nozzle = dict(CFG["nozzle"], x_cm=-20, valve_latency_s=0.05)
    moving = compute_spray_plan(Meas(x=50), nozzle, dict(CFG["spray"], spray_margin_cm=2.0), speed_mps=0.5)
    d, why = spray_delay(moving, dict(CFG["spray"], delay_mode="auto"), nozzle, 0.5)
    assert d == pytest.approx(70 / 50 - moving.duration_s / 2 - 0.05)    # travel 70 cm at 50 cm/s
    assert "travel time" in why
    d, why = spray_delay(moving, dict(CFG["spray"], delay_mode="fixed", fixed_delay_s=1.5), nozzle, 0.5)
    assert d == 1.5
    still = compute_spray_plan(None, nozzle, CFG["spray"], 0.0)
    d, why = spray_delay(still, dict(CFG["spray"], fixed_delay_s=2.0), nozzle, 0.0)
    assert d == 2.0 and "stationary" in why
    behind = compute_spray_plan(Meas(x=-30), nozzle, CFG["spray"], 0.5)
    assert spray_delay(behind, CFG["spray"], nozzle, 0.5)[0] == 0.0
