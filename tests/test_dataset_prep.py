"""Tests for the CottonWeedDet12 readers (Kaggle YOLO layout and Zenodo VIA layout).
No GPU, PyTorch or real data needed.

    python -m pytest tests -q
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_cottonweeddet12 import TO_ID15, norm, photo_group  # noqa: E402

NAMES = ["Carpetweeds", "Crabgrass", "Eclipta", "Goosegrass", "Morningglory", "Nutsedge", "PalmerAmaranth",
         "PricklySida", "Purslane", "Ragweed", "Sicklepod", "SpottedSpurge"]


def _img(path: Path, idx: int, angle: int, w=200, h=150):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = np.full((h, w, 3), (40, 80, 120), np.uint8)
    cv2.circle(im, (100, 75), 30, (30, 180, 40), -1)
    cv2.rectangle(im, (5, 5), (10 + 4 * idx, 20), (255, 255, 255), -1)  # unique per photo
    if angle == 180:
        im = cv2.rotate(im, cv2.ROTATE_180)
    elif angle == 90:  # keep 200x150 so the box-size check below stays simple
        im = cv2.flip(im, 1)
    cv2.imwrite(str(path), im)


def make_kaggle_like(root: Path, leak: bool, with_yaml=True):
    """cotton_weed/{train,valid,test}/{images,labels}; files named <angle>_<photo>.jpg."""
    base = root / "cotton_weed"
    photos = [f"20210628_iPhoneSE_YL_{i}" for i in range(12)]
    for i, ph in enumerate(photos):
        for ang in ("0", "90", "180"):
            if leak:
                sp = ["train", "valid", "test"][(i + int(ang) // 90) % 3]  # copies spread across splits
            else:
                sp = ["train", "train", "valid", "test"][i % 4]
            stem = f"{ang}_{ph}"
            _img(base / sp / "images" / f"{stem}.jpg", i, int(ang))
            lab = base / sp / "labels" / f"{stem}.txt"
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text(f"{i % 12} 0.5 0.5 0.3 0.4\n")
    if with_yaml:
        (base / "data.yaml").write_text("names: " + json.dumps(NAMES) + "\nnc: 12\n")
    return base


def run_prep(src, out, *extra):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_cottonweeddet12.py"), "--src", str(src),
                        "--out", str(out), *extra], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout, json.load(open(out / "report.json")), json.load(open(out / "boxes.json"))


def test_name_normalisation_and_groups():
    assert TO_ID15[norm("weed: amaranthus palmeri")] == "PalmerAmaranth"
    assert TO_ID15[norm("Eleusine indica")] == "Goosegrass"
    assert TO_ID15[norm("PricklySida")] == "Prickly Sida"
    assert TO_ID15[norm("CutleafGroundcherry")] is None
    assert photo_group("180_20210628_iPhoneSE_YL_4") == photo_group("20210628_iPhoneSE_YL_4")
    assert photo_group("IMG_12_jpg.rf.0123456789abcdef") == "img_12_jpg"
    # a photo NUMBER of 180 at the end must not be stripped
    assert photo_group("20210628_iPhoneSE_YL_180") != photo_group("20210628_iPhoneSE_YL_18")


def test_kaggle_yolo_keeps_clean_split(tmp_path):
    src = make_kaggle_like(tmp_path / "kg", leak=False)
    out = tmp_path / "out"
    log, rep, recs = run_prep(src, out)
    assert "detected format: yolo" in log
    assert rep["split_action"] == "kept" and rep["leak_check"]["groups_in_more_than_one_split"] == 0
    assert set(rep["images_per_split"]) == {"train", "val", "test"}  # "valid" renamed
    assert len(recs) == 36
    b = recs[0]["boxes"][0]
    assert b["species_id15"] in (None, *TO_ID15.values()) and b["species_cwd12"] in NAMES
    # 0.3 x 0.4 of a 200 x 150 image
    x1, y1, x2, y2 = b["xyxy"]
    assert abs((x2 - x1) - 60) < 1 and abs((y2 - y1) - 60) < 1
    lab = (out / "labels_det" / recs[0]["split"] / (Path(recs[0]["image"]).stem + ".txt")).read_text()
    assert lab.startswith("0 ")  # single class 'weed'


def test_kaggle_yolo_regroups_on_leak(tmp_path):
    src = make_kaggle_like(tmp_path / "kg", leak=True)
    _, rep, recs = run_prep(src, tmp_path / "out")
    assert rep["leak_check"]["groups_in_more_than_one_split"] > 0
    assert rep["split_action"] == "regrouped"
    split_of = {}
    for r in recs:  # every copy of a photo now sits in exactly one split
        g = photo_group(Path(r["image"]).stem)
        assert split_of.setdefault(g, r["split"]) == r["split"]


def test_limit_trial_still_has_every_split(tmp_path):
    src = make_kaggle_like(tmp_path / "kg", leak=True)
    _, rep, _ = run_prep(src, tmp_path / "out", "--limit", "20")
    assert set(rep["images_per_split"]) == {"train", "val", "test"}


def test_kaggle_yolo_without_names_and_override(tmp_path):
    src = make_kaggle_like(tmp_path / "kg", leak=False, with_yaml=False)
    log, rep, recs = run_prep(src, tmp_path / "o1")
    assert rep["class_names"] is None and all(b["species_id15"] is None for r in recs for b in r["boxes"])
    _, rep2, recs2 = run_prep(src, tmp_path / "o2", "--class-names", ",".join(NAMES))
    assert rep2["class_names"] == NAMES
    assert any(b["species_id15"] == "Carpetweeds" for r in recs2 for b in r["boxes"])
