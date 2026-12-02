"""ONE COMMAND for every remaining phase, on YOUR machine (GPU + downloaded datasets).

    python scripts/run_all_phases.py ^
        --cwd12 "D:/data/cotton-weed-12-class" ^
        --classifier-weights "C:/path/to/AGRIBOT/agribot_ml_poc/models/mobilenet_v3_small_weeds.pth" ^
        --classifier-val-dir "C:/path/to/AGRIBOT/agribot_ml_poc/DATASET/val" ^
        --test-video "D:/data/my_field_clip.mp4"

(On Ubuntu use "\" instead of "^" for line breaks.)

Runs, in order, stopping at the first failure:
  P1  classifier check (needs models/classifier/mobilenet_v3_small_weeds.pth)
  P4  prepare CottonWeedDet12 (Kaggle YOLO copy or Zenodo VIA original, auto-detected) -> SAM 2.1 pseudo-masks -> (optional PhenoBench) -> merge -> validate
      Default = CottonWeedDet12 only -> 1-class "weed" segmenter. Add --phenobench DIR for a crop/weed model.
  P5  train YOLO11-seg (copies best.pt to models/segmenter/)
  P6  evaluate: seg mAP, semantic IoU/Dice, classifier (in-distribution + field crops)
  P10 runtime benchmark on --test-video (if given)
then writes runs/FINAL_REPORT.md with every number the scripts produced.

Steps whose outputs already exist are skipped, so after a crash just re-run the same
command. --force STEP re-runs one step (names printed below). Calibration (P7) and the
live camera demo (P9) need you physically at the robot - see README.
"""
import argparse
import glob
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(name, cmd, done_marker: Path | None, force: set, log):
    if done_marker is not None and done_marker.exists() and name not in force:
        print(f"[skip] {name}  (found {done_marker.relative_to(ROOT) if done_marker.is_relative_to(ROOT) else done_marker})")
        return
    print(f"\n===== {name} =====\n$ {' '.join(map(str, cmd))}")
    t = time.time()
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT)
    log.append({"step": name, "seconds": round(time.time() - t, 1), "returncode": r.returncode})
    if r.returncode != 0:
        print(f"\n!!! {name} FAILED (exit {r.returncode}). Fix the error above (see TROUBLESHOOTING.md) and re-run "
              f"the same command - finished steps will be skipped.")
        sys.exit(r.returncode)


def latest(pattern):
    hits = sorted(glob.glob(str(ROOT / pattern)), key=lambda p: Path(p).stat().st_mtime)
    return Path(hits[-1]) if hits else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cwd12", required=True,
                    help="extracted CottonWeedDet12 folder: the Kaggle 'cotton-weed-12-class' download "
                         "(YOLO labels) or the Zenodo original (VIA JSON) - detected automatically")
    ap.add_argument("--cwd12-format", choices=["auto", "yolo", "via"], default="auto")
    ap.add_argument("--class-names", default=None,
                    help="only if the Kaggle download has no data.yaml/classes.txt: names in class-id order")
    ap.add_argument("--split-mode", choices=["auto", "keep", "regroup"], default="auto",
                    help="auto: keep the dataset's split unless rotated copies of a photo leak across splits")
    ap.add_argument("--phenobench", default=None, help="optional: extracted PhenoBench folder (adds a crop class)")
    ap.add_argument("--classifier-weights", default=None,
                    help="path to your trained mobilenet_v3_small_weeds.pth (copied into models/classifier/)")
    ap.add_argument("--classifier-val-dir", default=None, help="original DATASET/val folder (ImageFolder)")
    ap.add_argument("--own-data", default=None, help="optional: your own YOLO-seg export (folder with data_seg.yaml)")
    ap.add_argument("--test-video", default=None, help="optional: a 720p clip for the runtime benchmark")
    ap.add_argument("--model", default="yolo11s-seg.pt")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", default="-1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--mask-method", choices=["sam", "exg"], default="sam")
    ap.add_argument("--sam-model", default="sam2.1_b.pt")
    ap.add_argument("--limit", type=int, default=0, help="quick dry run on N images per dataset")
    ap.add_argument("--work", default="datasets", help="where processed data goes")
    ap.add_argument("--force", nargs="*", default=[], help="step names to re-run")
    a = ap.parse_args()
    force = set(a.force)
    work = (ROOT / a.work).resolve()
    cwd, pb, seg = work / "processed" / "cwd12", work / "processed" / "phenobench", work / "krishi_seg"
    log = []
    lim = ["--limit", str(a.limit)] if a.limit else []
    dev = ["--device", a.device] if a.device else []
    S = ROOT / "scripts"

    weights = ROOT / "models" / "classifier" / "mobilenet_v3_small_weeds.pth"
    if a.classifier_weights:
        src_w = Path(a.classifier_weights)
        if not src_w.is_file():
            sys.exit(f"--classifier-weights not found: {src_w}")
        if src_w.resolve() != weights.resolve():
            import shutil
            weights.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_w, weights)
            print(f"copied classifier weights {src_w} -> {weights}")
    if not weights.is_file():
        sys.exit(f"Classifier weights missing: {weights}\nCopy mobilenet_v3_small_weeds.pth there first (USER ACTION 1).")
    for p in (a.cwd12, a.phenobench):
        if p and not Path(p).is_dir():
            sys.exit(f"Dataset folder not found: {p}")

    # ---------------- P1
    p1_marker = ROOT / "runs" / "P1_classifier_check.done"
    if a.classifier_val_dir:
        run("P1_classifier_check", [PY, S / "inspect_classifier.py", "--val-dir", a.classifier_val_dir,
                                    "--leak-check", str(Path(a.classifier_val_dir).parent)], p1_marker, force, log)
    else:
        run("P1_classifier_check", [PY, S / "inspect_classifier.py"], p1_marker, force, log)
    p1_marker.parent.mkdir(exist_ok=True)
    p1_marker.touch()

    # ---------------- P4
    prep_extra = ["--format", a.cwd12_format, "--split-mode", a.split_mode]
    if a.class_names:
        prep_extra += ["--class-names", a.class_names]
    run("P4a_prepare_cwd12", [PY, S / "prepare_cottonweeddet12.py", "--src", a.cwd12, "--out", cwd, *prep_extra,
                              *lim], cwd / "boxes.json", force, log)
    run("P4b_pseudo_masks", [PY, S / "generate_pseudo_masks.py", "--data", cwd, "--method", a.mask_method,
                             "--sam-model", a.sam_model, *dev], cwd / "data_seg.yaml", force, log)
    sources = ["--source", f"cwd12={cwd}"]
    if a.phenobench:
        run("P4c_prepare_phenobench", [PY, S / "prepare_phenobench.py", "--src", a.phenobench, "--out", pb, *lim],
            pb / "data_seg.yaml", force, log)
        sources += ["--source", f"phenobench={pb}"]
    if a.own_data:
        sources += ["--source", f"own={a.own_data}"]
    mode = [] if (a.phenobench or a.own_data) else ["--weed-only"]
    run("P4d_build_dataset", [PY, S / "build_seg_dataset.py", *sources, *mode, "--out", seg], seg / "data.yaml",
        force, log)
    run("P4e_validate_dataset", [PY, S / "validate_dataset.py", "--data", seg / "data.yaml"],
        None if "P4e_validate_dataset" in force else (seg / "validation_report.json"), force, log)

    # ---------------- P5
    best = ROOT / "models" / "segmenter" / "best.pt"
    run("P5_train_segmenter", [PY, S / "train_segmenter.py", "--data", seg / "data.yaml", "--model", a.model,
                               "--epochs", str(a.epochs), "--imgsz", str(a.imgsz), "--batch", a.batch,
                               "--workers", str(a.workers), *dev], best, force, log)

    # ---------------- P6
    run("P6a_eval_seg", [PY, S / "evaluate.py", "seg", "--data", seg / "data.yaml", "--split", "test",
                         "--imgsz", str(a.imgsz)], latest("runs/eval/seg_test*/summary.json"), force, log)
    run("P6b_eval_semantic", [PY, S / "evaluate.py", "semantic", "--data", seg / "data.yaml", "--split", "test",
                              "--imgsz", str(a.imgsz)], latest("runs/eval/semantic_*/semantic_metrics.json"), force, log)
    if a.classifier_val_dir:
        run("P6c_eval_classifier", [PY, S / "evaluate.py", "classifier", "--dir", a.classifier_val_dir],
            latest("runs/eval/classifier_2*/metrics.json"), force, log)
    recs = _load(cwd / "boxes.json") or []
    if any(b.get("species_id15") for r in recs if r["split"] == "test" for b in r["boxes"]):
        run("P6d_eval_classifier_field", [PY, S / "evaluate.py", "classifier-crops", "--boxes", cwd / "boxes.json",
                                          "--split", "test"],
            latest("runs/eval/classifier_field_crops_*/metrics.json"), force, log)
    else:
        print("[skip] P6d_eval_classifier_field  (no species names in the dataset labels -> nothing to score; "
              "re-run P4a with --class-names, see README)")

    # ---------------- P10 runtime
    if a.test_video:
        run("P10_runtime", [PY, S / "evaluate.py", "runtime", "--video", a.test_video, "--frames", "300"],
            latest("runs/eval/runtime_*/runtime.json"), force, log)
        run("P9_demo_video", [PY, S / "run_video.py", "--video", a.test_video, "--record", "--no-display"],
            None if "P9_demo_video" in force else latest("runs/session_*/processed.mp4"), force, log)

    write_report(seg, cwd, log)


def _load(p):
    try:
        return json.load(open(p)) if p else None
    except Exception:  # noqa: BLE001
        return None


def write_report(seg, cwd, log):
    L = [f"# KrishiRakshak - final results\n\nGenerated {datetime.now():%Y-%m-%d %H:%M} by scripts/run_all_phases.py. "
         "Every number below was produced by the scripts on this machine.\n"]
    b = _load(seg / "build_report.json")
    if b:
        L.append("## Segmentation dataset\n")
        L.append("| split | images | crop instances | weed instances |\n|---|---|---|---|")
        for s in ("train", "val", "test"):
            L.append(f"| {s} | {b.get(f'{s}_images', 0)} | {b.get(f'{s}_crop', 0)} | {b.get(f'{s}_weed', 0)} |")
        if not any(b.get(f"{s}_crop") for s in ("train", "val", "test")):
            L.append("\nWeed-only model (CottonWeedDet12): crops are never detected, so they are never sprayed, "
                     "but there is no explicit 'crop -> NO_SPRAY' output.")
        pm = _load(cwd / "pseudo_mask_report.json")
        if pm:
            L.append(f"\nCottonWeedDet12 pseudo-masks ({pm['method']}): {pm['instances_ok']} instances OK, "
                     f"{pm['instances_failed']} failed, {len(pm['images_dropped'])} images dropped.\n")
    s = _load(latest("runs/eval/seg_test*/summary.json"))
    if s:
        L.append("## Detection + instance segmentation (test split)\n\n| | Precision | Recall | mAP50 | mAP50-95 |\n|---|---|---|---|---|")
        for k in ("box", "mask"):
            m = s[k]
            L.append(f"| {k} | {m['precision']:.3f} | {m['recall']:.3f} | {m['mAP50']:.3f} | {m['mAP50_95']:.3f} |")
        L.append("\nPer-class mask mAP50-95: " + ", ".join(f"{k} {v:.3f}" for k, v in s["per_class_mask_mAP50_95"].items()))
        L.append(f"\nSpeed (ms/image): {s['speed_ms_per_image']}\n")
    sm = _load(latest("runs/eval/semantic_*/semantic_metrics.json"))
    if sm:
        L.append("## Semantic metrics (pixel level)\n\n| source | mIoU | foreground mIoU | mean Dice | note |\n|---|---|---|---|---|")
        for src, m in sm.items():
            fg = f"{m['mIoU_foreground']:.3f}" if m["mIoU_foreground"] is not None else "-"
            L.append(f"| {src} | {m['mIoU']:.3f} | {fg} | {m['mean_Dice']:.3f} | {m['note']} |")
        L.append("")
    for pat, title in (("runs/eval/classifier_2*/metrics.json", "Classifier - original validation set"),
                       ("runs/eval/classifier_field_crops_*/metrics.json", "Classifier - FIELD crops (CottonWeedDet12 test, domain shift)")):
        c = _load(latest(pat))
        if c:
            L.append(f"## {title}\n\nn = {c['n']}, accuracy = {c['accuracy']:.4f}, macro-F1 = {c['macro_f1']:.4f}, "
                     f"weighted-F1 = {c['weighted_f1']:.4f}\n")
            L.append("| threshold | coverage | accuracy on kept |\n|---|---|---|")
            for t, v in c["threshold_table"].items():
                acc = f"{v['accuracy_on_kept']:.4f}" if v["accuracy_on_kept"] is not None else "-"
                L.append(f"| {t} | {v['coverage']:.3f} | {acc} |")
            L.append("")
    r = _load(latest("runs/eval/runtime_*/runtime.json"))
    if r:
        L.append(f"## Runtime ({r['gpu']})\n\nthroughput {r['throughput_fps']:.1f} FPS | segmenter p50 "
                 f"{r['segmenter_ms']['p50']:.1f} ms | classifier p50 {r['classifier_ms_per_frame']['p50']:.1f} ms | "
                 f"end-to-end p50 {r['end_to_end_ms_capture_to_result']['p50']:.1f} ms (p95 "
                 f"{r['end_to_end_ms_capture_to_result']['p95']:.1f}) | peak GPU memory "
                 f"{r['gpu_peak_mem_allocated_MiB'] or 0:.0f} MiB\n")
    L.append("## Not measured by this script (do these at the robot, README Phase 7/9/10)\n"
             "- Calibration RMSE and ruler check (`calibrate_camera.py homography` / `verify`)\n"
             "- Size/position error vs tape measure, spray-decision precision/recall on a known plot\n"
             "- Live camera FPS (`evaluate.py runtime --camera 0`)\n")
    L.append("## Step log\n\n| step | seconds | exit |\n|---|---|---|")
    L += [f"| {x['step']} | {x['seconds']} | {x['returncode']} |" for x in log]
    out = ROOT / "runs" / "FINAL_REPORT.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"\n#### ALL PHASES DONE -> {out}")


if __name__ == "__main__":
    main()
