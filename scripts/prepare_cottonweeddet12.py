"""Convert CottonWeedDet12 (either download) into a clean, split, resized dataset.

    # Kaggle version (YOLO txt labels, already split) - https://www.kaggle.com/datasets/jawadulkarim117/cotton-weed-12-class
    python scripts/prepare_cottonweeddet12.py --src "D:/data/cotton-weed-12-class" --out datasets/processed/cwd12

    # original Zenodo version (VIA JSON) - https://zenodo.org/records/7535814
    python scripts/prepare_cottonweeddet12.py --src "D:/data/CottonWeedDet12" --out datasets/processed/cwd12

--format auto (default) picks the reader by itself:
  * yolo : any folder named "images" with a sibling "labels" folder of .txt files
           (cotton_weed/{train,valid,test}/{images,labels} or images/{train,val}/ + labels/...).
           Class names come from data.yaml / *.yaml ("names"), classes.txt or obj.names,
           or --class-names. Polygon rows are turned into their bounding box.
  * via  : VIA v2 JSON (the Zenodo archive). Known quirks handled:
           'regions' may be a dict or a list; region_attributes.CottonWeed may be a string or
           a {"Name": true} dict; the YOLO txt shipped with Zenodo has 18 extra boxes -> JSON is used.

Splits (--split-mode):
  * auto (default): yolo -> keep the dataset's own train/valid/test split UNLESS rotated or augmented
           copies of the same photo sit in different splits (that leaks test images into training and
           inflates every test metric); then everything is re-split by original photo.
           via -> new split.
  * keep   : always keep the dataset's split (yolo only).
  * regroup: always make a new 70/15/15 split, keeping all copies of one photo in the same split.
The new split is stratified by majority species, seed fixed. "valid" is renamed "val".

Output (--out):
  images/{train,val,test}/*.jpg      resized so the long side <= --max-side
  labels_det/{train,val,test}/*.txt  YOLO boxes, single class 0 = weed
  boxes.json                         per image: boxes (pixels of the resized image) + species + split
  data_det.yaml                      detection-only dataset (fallback if masks are not generated)
  report.json                        counts per species / split, leakage check, skipped files
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import yaml

from krishirakshak.yolo_io import IMG_EXTS, box_line, list_images, resize_max_side

# CottonWeedDet12 label -> CottonWeedID15 class name (our classifier). None = not in ID15.
TO_ID15 = {"waterhemp": "Waterhemp", "morningglory": "Morningglory", "purslane": "Purslane",
           "spottedspurge": "SpottedSpurge", "carpetweed": "Carpetweeds", "carpetweeds": "Carpetweeds",
           "ragweed": "Ragweed", "eclipta": "Eclipta", "pricklysida": "Prickly Sida",
           "palmeramaranth": "PalmerAmaranth", "sicklepod": "Sicklepod", "goosegrass": "Goosegrass",
           "cutleafgroundcherry": None,
           # in the classifier but not in CottonWeedDet12; mapped in case a re-upload adds them
           "crabgrass": "Crabgrass", "nutsedge": "Nutsedge", "yellownutsedge": "Nutsedge",
           # spelling variants seen in re-uploads
           "morningglories": "Morningglory", "palmer": "PalmerAmaranth", "sida": "Prickly Sida",
           "groundcherry": None,
           # scientific names (some Roboflow/Kaggle copies use these, optionally prefixed "weed:")
           "amaranthustuberculatus": "Waterhemp", "ipomoeaindica": "Morningglory", "ipomoea": "Morningglory",
           "portulacaoleracea": "Purslane", "euphorbiamaculata": "SpottedSpurge",
           "mollugoverticillata": "Carpetweeds", "ambrosiaartemisiifolia": "Ragweed",
           "ecliptaprostrata": "Eclipta", "ecliptaalba": "Eclipta", "sidarhombifolia": "Prickly Sida",
           "sidaspinosa": "Prickly Sida", "amaranthuspalmeri": "PalmerAmaranth",
           "sennaobtusifolia": "Sicklepod", "eleusineindica": "Goosegrass", "physalisangulata": None}

SPLIT_ALIASES = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val",
                 "test": "test", "testing": "test"}


def norm(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"^\s*weeds?\s*[:_\-]\s*", "", s)  # "weed: amaranthus palmeri" -> "amaranthus palmeri"
    return "".join(ch for ch in s if ch.isalnum())


# ------------------------------------------------------------------ VIA (Zenodo)
def region_label(attrs) -> str | None:
    if isinstance(attrs, str):
        return attrs
    if not isinstance(attrs, dict):
        return None
    v = attrs.get("CottonWeed")
    if v is None:  # other attribute name: take the first non-empty value
        v = next((vv for vv in attrs.values() if vv), None)
    if isinstance(v, dict):
        keys = [k for k, on in v.items() if on]
        return keys[0] if keys else None
    if isinstance(v, str):
        return v
    return None


def iter_via_entries(obj):
    """Yield (filename, regions) for VIA project files, VIA export dicts or per-image JSON."""
    if isinstance(obj, dict) and "_via_img_metadata" in obj:
        obj = obj["_via_img_metadata"]
    if isinstance(obj, dict) and "filename" in obj and "regions" in obj:
        yield obj["filename"], obj["regions"]
        return
    if isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, dict) and "filename" in v:
                yield v["filename"], v.get("regions", [])
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, dict) and "filename" in v:
                yield v["filename"], v.get("regions", [])


def load_via(src: Path):
    """-> items [{key, path, boxes:[{xyxy (orig px), species_cwd12, species_id15}], split: None}], info"""
    imgs = {p.name: p for p in list_images(src)}
    jsons = [p for p in src.rglob("*.json")]
    print(f"[via] indexed {len(imgs)} images, {len(jsons)} json files under {src}")
    if not imgs or not jsons:
        raise SystemExit("No images or no VIA JSON found - check --src points to the extracted dataset.")
    ann: dict[str, list] = {}
    bad_labels = Counter()
    for jp in jsons:
        try:
            obj = json.load(open(jp, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"  skip unreadable json {jp}: {e}")
            continue
        for fname, regions in iter_via_entries(obj):
            if isinstance(regions, dict):
                regions = [regions] if "shape_attributes" in regions else list(regions.values())
            boxes = []
            for r in regions or []:
                sa = r.get("shape_attributes", {})
                if sa.get("name", "rect") != "rect":
                    continue
                lab = region_label(r.get("region_attributes", {}))
                if lab is None or norm(lab) not in TO_ID15:
                    bad_labels[str(lab)] += 1
                    continue
                x, y, w, h = (float(sa[k]) for k in ("x", "y", "width", "height"))
                if w <= 1 or h <= 1:
                    continue
                boxes.append({"xyxy": [x, y, x + w, y + h], "species_cwd12": lab,
                              "species_id15": TO_ID15[norm(lab)]})
            if boxes:
                ann.setdefault(Path(fname).name, []).extend(boxes)
    if bad_labels:
        print(f"  unrecognised / empty labels skipped: {dict(bad_labels)}")
    missing = sorted(n for n in ann if n not in imgs)
    print(f"annotated images: {len(ann)} (found on disk {len(ann) - len(missing)}, missing {len(missing)})")
    items = [{"key": n, "path": imgs[n], "boxes": ann[n], "split": None} for n in sorted(ann) if n in imgs]
    return items, {"format": "via", "missing_on_disk": missing[:50], "unrecognised_labels": dict(bad_labels)}


# ------------------------------------------------------------------ YOLO (Kaggle / Roboflow style)
def _names_from_yaml(p: Path):
    try:
        d = yaml.safe_load(open(p, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    n = d.get("names") if isinstance(d, dict) else None
    if isinstance(n, dict):
        return [str(n[k]) for k in sorted(n, key=lambda k: int(k))]
    if isinstance(n, list):
        return [str(x) for x in n]
    return None


def find_class_names(src: Path, override: str | None = None):
    """-> (names list or None, where they came from)"""
    if override:
        p = Path(override)
        if p.is_file():
            if p.suffix.lower() in (".yaml", ".yml"):
                return _names_from_yaml(p), str(p)
            return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()], str(p)
        return [s.strip() for s in override.split(",") if s.strip()], "--class-names"
    for p in sorted(src.rglob("*.y*ml"), key=lambda q: (len(q.parts), q.name != "data.yaml")):
        n = _names_from_yaml(p)
        if n:
            return n, str(p)
    for nm in ("classes.txt", "obj.names", "_darknet.labels", "classes.names", "labels.txt"):
        for p in sorted(src.rglob(nm), key=lambda q: len(q.parts)):
            lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                return lines, str(p)
    return None, None


def label_path_for(img: Path) -> Path | None:
    """images/<...>/x.jpg -> labels/<...>/x.txt (last 'images' path segment swapped)."""
    parts = list(img.parts)
    idx = [i for i, s in enumerate(parts) if s.lower() == "images"]
    if not idx:
        return None
    for lab in ("labels", "Labels"):
        parts[idx[-1]] = lab
        cand = Path(*parts).with_suffix(".txt")
        if cand.is_file():
            return cand
    parts[idx[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def split_from_path(img: Path, src: Path) -> str | None:
    for s in reversed(img.relative_to(src).parts[:-1]):
        if s.lower() in SPLIT_ALIASES:
            return SPLIT_ALIASES[s.lower()]
    return None


def looks_like_yolo(src: Path) -> bool:
    for d in src.rglob("images"):
        if d.is_dir():
            for img in d.rglob("*"):
                if img.suffix.lower() in IMG_EXTS:
                    lp = label_path_for(img)
                    return lp is not None and lp.parent.is_dir()
    return False


def load_yolo(src: Path, class_names_override: str | None = None):
    names, names_src = find_class_names(src, class_names_override)
    if names:
        print(f"[yolo] {len(names)} class names from {names_src}: {names}")
        unmapped = [n for n in names if norm(n) not in TO_ID15]
        if unmapped:
            print(f"  WARNING: class names not matched to the classifier's species: {unmapped} "
                  "(still used as 'weed' for segmentation; skipped in the field-crop classifier test)")
    else:
        print("[yolo] WARNING: no data.yaml / classes.txt found -> species unknown. Segmentation is fine "
              "(everything is 'weed'), but `evaluate.py classifier-crops` will have nothing to score. "
              "Pass --class-names \"A,B,...\" in the dataset's class-id order to fix that.")
    imgs = [p for p in list_images(src) if "images" in (s.lower() for s in p.parts)]
    items, no_label, empty, bad_cls, used_keys = [], 0, 0, Counter(), set()
    for p in imgs:
        lp = label_path_for(p)
        if lp is None or not lp.is_file():
            no_label += 1
            continue
        boxes = []
        for ln in lp.read_text(encoding="utf-8", errors="ignore").splitlines():
            v = ln.split()
            if len(v) < 5:
                continue
            try:
                c, vals = int(float(v[0])), [float(t) for t in v[1:]]
            except ValueError:
                continue
            if len(vals) == 4:
                cx, cy, w, h = vals
                xyxy = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            elif len(vals) >= 6 and len(vals) % 2 == 0:  # polygon row -> its bounding box
                xs, ys = vals[0::2], vals[1::2]
                xyxy = [min(xs), min(ys), max(xs), max(ys)]
            else:
                continue
            if names and not (0 <= c < len(names)):
                bad_cls[c] += 1
                continue
            lab = names[c] if names else f"class_{c}"
            boxes.append({"xyxy_norm": xyxy, "species_cwd12": lab,
                          "species_id15": TO_ID15.get(norm(lab)) if names else None})
        if not boxes:
            empty += 1
            continue
        key = p.stem
        if key in used_keys:  # same file name in two splits
            key = f"{p.stem}__{split_from_path(p, src) or 'x'}"
            i = 1
            while key in used_keys:
                key, i = f"{p.stem}__{i}", i + 1
        used_keys.add(key)
        items.append({"key": key, "path": p, "boxes": boxes, "split": split_from_path(p, src)})
    print(f"[yolo] {len(imgs)} images, {len(items)} with boxes, {empty} with no boxes (skipped), "
          f"{no_label} without a label file (skipped)")
    if bad_cls:
        print(f"  boxes with class id outside names list skipped: {dict(bad_cls)}")
    if not items:
        raise SystemExit("No labelled images found. Expected .../images/*.jpg with matching .../labels/*.txt.")
    return items, {"format": "yolo", "class_names": names, "class_names_source": names_src,
                   "images_without_label": no_label, "images_without_boxes": empty}


# ------------------------------------------------------------------ splitting
_AUG_PATTERNS = [
    re.compile(r"\.rf\.[0-9a-f]{8,}$", re.I),                                     # Roboflow export hash
    re.compile(r"^(?:rot(?:ate|ated)?[_\-]?)?(?:0|90|180|270)[_\-]", re.I),       # 180_IMG.jpg, rot90_IMG
    re.compile(r"[_\-]rot(?:ate|ated)?[_\-]?(?:90|180|270)$", re.I),             # IMG_rot90
    re.compile(r"[_\-](?:90|180|270)deg$", re.I),                                 # IMG_90deg
    re.compile(r"[_\-](?:aug|flip|hflip|vflip)\d*$", re.I),                       # IMG_aug2, IMG_flip
]


def photo_group(stem: str) -> str:
    """Name of the original photo an augmented copy came from (best effort)."""
    s = stem.split("__")[0]
    changed = True
    while changed:
        changed = False
        for pat in _AUG_PATTERNS:
            t = pat.sub("", s)
            if t != s and t:
                s, changed = t, True
    return s.lower()


def leak_check(items) -> dict:
    splits_of = defaultdict(set)
    for it in items:
        if it["split"]:
            splits_of[photo_group(it["key"])].add(it["split"])
    leaking = sorted(g for g, s in splits_of.items() if len(s) > 1)
    return {"photo_groups": len(splits_of), "groups_in_more_than_one_split": len(leaking),
            "examples": leaking[:10]}


def regroup_split(items, ratios, seed):
    """Stratified (majority species) split where all copies of one photo stay together."""
    groups = defaultdict(list)
    for it in items:
        groups[photo_group(it["key"])].append(it)
    by_cls = defaultdict(list)
    for g, its in groups.items():
        sp = Counter(b["species_cwd12"] for it in its for b in it["boxes"]).most_common(1)[0][0]
        by_cls[sp].append(g)
    # species with fewer than 3 photos (e.g. a --limit trial) are pooled so val/test still get images
    rare = sorted(g for c, gl in by_cls.items() if len(gl) < 3 for g in gl)
    strata = {c: gl for c, gl in by_cls.items() if len(gl) >= 3}
    if rare:
        strata["__pooled_rare_species__"] = rare
    rnd = random.Random(seed)
    for c, gl in sorted(strata.items()):
        gl.sort()
        rnd.shuffle(gl)
        n = len(gl)
        n_va = max(1, round(n * ratios[1])) if n >= 3 else 0
        n_te = max(1, round(n * ratios[2])) if n >= 3 else 0
        n_tr = n - n_va - n_te
        for i, g in enumerate(gl):
            sp = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
            for it in groups[g]:
                it["split"] = sp


def choose_split(items, fmt, mode, ratios, seed) -> dict:
    lc = leak_check(items) if fmt == "yolo" else None
    have = all(it["split"] for it in items)
    if mode == "keep" and not have:
        print("  --split-mode keep: some images are not inside a train/val/test folder -> those get a new split")
    if mode == "regroup" or fmt == "via" or not have:
        action = "regrouped"
    elif mode == "keep":
        action = "kept"
    else:  # auto
        action = "regrouped" if lc and lc["groups_in_more_than_one_split"] > 0 else "kept"
    if lc:
        print(f"  leakage check: {lc['photo_groups']} original photos, "
              f"{lc['groups_in_more_than_one_split']} have copies in more than one split "
              f"(e.g. {lc['examples'][:3]})")
    if action == "regrouped":
        if fmt == "yolo" and have and mode == "auto":
            print("  -> rotated copies of the same photo are spread over train/val/test; making a NEW split by "
                  "original photo so the test numbers are honest (use --split-mode keep to override).")
        regroup_split(items, ratios, seed)
    else:
        print("  -> keeping the dataset's own split")
    for it in items:  # anything still without a split (keep mode, stray folders)
        if not it["split"]:
            it["split"] = "train"
    if not any(it["split"] == "test" for it in items):
        print("  WARNING: no test split -> evaluation steps will fail; re-run with --split-mode regroup")
    return {"split_action": action, "leak_check": lc}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="extracted dataset folder (Kaggle or Zenodo)")
    ap.add_argument("--out", default="datasets/processed/cwd12")
    ap.add_argument("--format", choices=["auto", "yolo", "via"], default="auto")
    ap.add_argument("--class-names", default=None,
                    help="yolo only: comma list in class-id order, or a data.yaml / classes.txt path "
                         "(only needed if the download has neither)")
    ap.add_argument("--split-mode", choices=["auto", "keep", "regroup"], default="auto")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--split", type=float, nargs=3, default=[0.70, 0.15, 0.15])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="only first N images (quick test)")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if not src.is_dir():
        raise SystemExit(f"--src not found: {src}")

    fmt = a.format
    if fmt == "auto":
        fmt = "yolo" if looks_like_yolo(src) else "via"
        print(f"detected format: {fmt}")
    items, info = load_yolo(src, a.class_names) if fmt == "yolo" else load_via(src)
    items.sort(key=lambda it: it["key"])
    if a.limit:  # random subset so a quick test still covers several species and splits
        rnd = random.Random(a.seed)
        rnd.shuffle(items)
        items = sorted(items[: a.limit], key=lambda it: it["key"])
    info.update(choose_split(items, fmt, a.split_mode, a.split, a.seed))

    seen_md5, records, stats, dups = {}, [], defaultdict(Counter), []
    for k, it in enumerate(items):
        p = it["path"]
        md5 = hashlib.md5(p.read_bytes()).hexdigest()
        if md5 in seen_md5:
            dups.append((it["key"], seen_md5[md5]))
            continue
        seen_md5[md5] = it["key"]
        img = cv2.imread(str(p))
        if img is None:
            print(f"  unreadable image {p}")
            continue
        H0, W0 = img.shape[:2]
        img, s = resize_max_side(img, a.max_side)
        H, W = img.shape[:2]
        sp = it["split"]
        (out / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out / "labels_det" / sp).mkdir(parents=True, exist_ok=True)
        rel = f"images/{sp}/{it['key']}.jpg"
        cv2.imwrite(str(out / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        bxs = []
        for b in it["boxes"]:
            b = dict(b)
            if "xyxy_norm" in b:
                xn = b.pop("xyxy_norm")
                b["xyxy"] = [xn[0] * W0, xn[1] * H0, xn[2] * W0, xn[3] * H0]
            x1, y1, x2, y2 = (min(max(v * s, 0), lim) for v, lim in zip(b["xyxy"], (W, H, W, H)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            bxs.append(dict(b, xyxy=[x1, y1, x2, y2]))
            stats[sp][b["species_cwd12"]] += 1
        (out / "labels_det" / sp / f"{it['key']}.txt").write_text("\n".join(box_line(0, b["xyxy"], W, H) for b in bxs))
        records.append({"image": rel, "width": W, "height": H, "orig_size": [W0, H0], "scale": s, "split": sp,
                        "source_file": str(p), "boxes": bxs})
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(items)}")

    out.mkdir(parents=True, exist_ok=True)
    json.dump(records, open(out / "boxes.json", "w"), indent=1)
    yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val", "test": "images/test",
                    "names": {0: "weed"}}, open(out / "data_det.yaml", "w"))
    rep = {**info, "images_written": len(records), "images_per_split": dict(Counter(r["split"] for r in records)),
           "duplicates_skipped": dups, "boxes_per_split_species": {k: dict(v) for k, v in stats.items()},
           "note": "For detection-only training rename labels_det -> labels. For segmentation run "
                   "generate_pseudo_masks.py which writes labels/ (polygons)."}
    json.dump(rep, open(out / "report.json", "w"), indent=1, default=str)
    print("images per split:", rep["images_per_split"])
    print("boxes per split:", json.dumps({k: sum(v.values()) for k, v in stats.items()}))
    print(f"done -> {out}  ({len(records)} images, {len(dups)} exact duplicates skipped)")


if __name__ == "__main__":
    main()
