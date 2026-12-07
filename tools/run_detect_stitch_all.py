"""
Run detect-then-stitch for every clinical sample with each trained detector,
then write the CSV reports.

Sample discovery under --data-root (default datasets/), skipping the Roboflow
training set: any folder that directly holds >= 2 images is a sample.
    Kategori : the first folder below data-root (negatif, scanty, tb1+, tb2+, tb3+)
    Overlap  : overlap.txt in the sample folder, else an "overlapNN" folder in its
               path, else every value of --overlaps
e.g. datasets/tb3+/25000901A3-203/          (overlap from overlap.txt or --overlaps)
     datasets/tb3+/overlap30/25000901A3-203/

Outputs, per model (--output-root, default output_stitching/):
    output_stitching/<model>/<Kategori>/overlapXX/<sample>/...   (per sample)
    output_stitching/<model>/laporan_gabungan_<model>.csv         (same 9 columns as
                                                                   output/gabungan_hasil_deteksi.csv)
    output_stitching/<model>/detail_gabungan_<model>.csv          (all metrics per sample)
and for all models:
    output_stitching/ringkasan_akurasi_model.csv   detection P/R/F1/mAP (test split) + grading
                                                   accuracy vs Kategori + stitching accuracy

    uv run python tools/run_detect_stitch_all.py
    uv run python tools/run_detect_stitch_all.py --models yolo26 --overlaps 0.2 0.3 0.5
    uv run python tools/run_detect_stitch_all.py --merge-only
    uv run python tools/run_detect_stitch_all.py --data-root datasets/mosaic_test   (ground-truth slides)
"""
import argparse
import csv
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.tbc_detection import common as C  # noqa: E402

HEADER_6 = ["Total Field of view", "total boxes", "total FoVs(+)", "total FoVs(-)",
            "Av AFB/FoVs(+)", "Classification Result"]
HEADER = HEADER_6 + ["Kategori", "File_Source", "Relative_Path"]


def discover(data_root: Path, overlaps: list[float]):
    skip = {C.DEFAULT_DATASET_DIR.resolve()}
    jobs = []
    for d in sorted(p for p in data_root.rglob("*") if p.is_dir()):
        if any(s == d.resolve() or s in d.resolve().parents for s in skip):
            continue
        if d.name in ("images", "labels") or len(C.list_images(d)) < 2:
            continue
        rel = d.relative_to(data_root)
        kategori = rel.parts[0].lower() if len(rel.parts) > 1 else "unknown"
        ov = None
        if (d / "overlap.txt").exists():
            try:
                ov = [float((d / "overlap.txt").read_text().strip())]
            except ValueError:
                pass
        if ov is None:
            m = [re.fullmatch(r"overlap(\d+)", p, re.I) for p in rel.parts]
            m = [x for x in m if x]
            ov = [int(m[-1].group(1)) / 100] if m else overlaps
        for o in ov:
            jobs.append((d, kategori, o))
    return jobs


def _ov_key(s: str) -> int:
    d = "".join(ch for ch in s if ch.isdigit())
    return int(d) if d else 10 ** 9


def model_out_dir(model: str, output_root: Path | None = None) -> Path:
    """output/hasil_deteksi_<model> by default, <output_root>/<model> with --output-root."""
    return output_root / model if output_root else C.OUTPUT_DIR / f"hasil_deteksi_{model}"


def merge(model: str, output_root: Path | None = None) -> tuple[Path, list[dict]]:
    src = model_out_dir(model, output_root)
    rows, details = [], []
    for rep in src.rglob("*_classification_report.csv"):
        parts = rep.relative_to(src).parts
        if len(parts) != 4:
            continue
        kategori, ov, sample, fname = parts
        data = [r for r in csv.reader(open(rep, encoding="utf-8")) if r]
        if len(data) < 2:
            continue
        rows.append((data[1][:6] + [kategori, fname, "\\".join([ov, sample, fname])],
                     (kategori, _ov_key(ov), sample)))
        det = rep.with_name(rep.name.replace("_classification_report.csv", "_detail.csv"))
        if det.exists():
            details.extend(csv.DictReader(open(det, encoding="utf-8")))
    rows.sort(key=lambda r: r[1])
    out = src / f"laporan_gabungan_{model}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(HEADER); w.writerows(r[0] for r in rows)
    if details:
        details.sort(key=lambda d: (d["kategori"], int(d["overlap"]), d["sample"]))
        with open(src / f"detail_gabungan_{model}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(details[0])); w.writeheader(); w.writerows(details)
    print(f"[{model}] {len(rows)} samples -> {out}")
    return out, details


def latest_detection_metrics() -> dict:
    if not C.METRICS_CSV.exists():
        return {}
    last = {}
    for r in csv.DictReader(open(C.METRICS_CSV, encoding="utf-8")):
        last[r["model"]] = r
    return last


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _summary_row(model: str, overlap: str, det: list[dict], d: dict) -> dict:
    pct = lambda k: round(float(d[k]) * 100, 2) if d.get(k) not in (None, "") else ""
    mean_pct = lambda k: (round(100 * sum(v) / len(v), 2)
                          if (v := [x for x in (_f(r.get(k)) for r in det) if x is not None]) else "")
    graded = [x for x in det if x.get("grade_match") in ("True", "False")]
    chk = sum(int(x["stitch_pairs_checked"] or 0) for x in det)
    ok = sum(int(x["stitch_pairs_aligned"] or 0) for x in det)
    errs = [float(x["stitch_mean_error_px"]) for x in det if x.get("stitch_mean_error_px")]
    tc = sum(int(x["twin_candidates"] or 0) for x in det)
    tm = sum(int(x["twin_matched"] or 0) for x in det)
    gt = [x for x in det if x.get("gt_true_afb") not in (None, "")]
    tp = sum(int(x["gt_det_tp"]) for x in gt)
    n_pred = sum(int(x["total_afb"]) for x in gt)
    n_true = sum(int(x["gt_true_afb"]) for x in gt)
    P = tp / n_pred if n_pred else ""
    R = tp / n_true if n_true else ""
    F = 2 * P * R / (P + R) if P != "" and R != "" and P + R else ("" if P == "" or R == "" else 0.0)
    r2 = lambda v: round(100 * v, 2) if v != "" else ""
    return {
        "model": model, "overlap": overlap,
        "det_precision_%": pct("precision"), "det_recall_%": pct("recall"),
        "det_f1_%": pct("f1"), "det_mAP50_%": pct("mAP50"), "det_mAP50-95_%": pct("mAP50-95"),
        "conf": d.get("conf", ""), "samples": len(det),
        "grade_accuracy_%": round(100 * sum(x["grade_match"] == "True" for x in graded) / len(graded), 2)
        if graded else "",
        "stitch_accuracy_%": round(100 * ok / chk, 2) if chk else "",
        "stitch_mean_error_px": round(sum(errs) / len(errs), 2) if errs else "",
        "overlap_twin_rate_%": round(100 * tm / tc, 2) if tc else "",
        "gt_registration_%": mean_pct("gt_registration_acc"),
        "gt_mean_reg_error_px": round(sum(v) / len(v), 2)
        if (v := [x for x in (_f(r.get("gt_mean_reg_error_px")) for r in gt) if x is not None]) else "",
        "gt_count_accuracy_%": mean_pct("gt_count_accuracy"),
        "gt_true_afb": n_true if gt else "", "gt_counted_afb": n_pred if gt else "",
        "gt_mosaic_precision_%": r2(P), "gt_mosaic_recall_%": r2(R), "gt_mosaic_f1_%": r2(F),
    }


def summarise(models: list[str], details_by_model: dict, out: Path | None = None) -> Path:
    """One row per model and overlap setting, plus an 'all' row per model.

    det_*      : detector on the Roboflow test split (output/metrics/detection_metrics.csv)
    grade_*    : IUATLD grade vs the kategori folder
    stitch_*   : image-correlation check of adjacent tile pairs
    gt_*       : only for samples with groundtruth.json (tools/build_mosaic_testset.py)
    """
    det_metrics = latest_detection_metrics()
    out = out or C.OUTPUT_DIR / "ringkasan_akurasi_model.csv"
    rows = []
    for m in models:
        det = details_by_model.get(m, [])
        for ov in sorted({x["overlap"] for x in det}, key=int):
            rows.append(_summary_row(m, ov, [x for x in det if x["overlap"] == ov], det_metrics.get(m, {})))
        rows.append(_summary_row(m, "all", det, det_metrics.get(m, {})))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"summary -> {out}")
    for r in rows:
        print("  ", r)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(C.MODEL_NAMES), choices=C.MODEL_NAMES)
    p.add_argument("--data-root", type=Path, default=C.DATASETS_DIR)
    p.add_argument("--overlaps", type=float, nargs="+", default=[0.2, 0.3, 0.5],
                   help="used when a sample has no overlap.txt / overlapNN folder")
    p.add_argument("--mode", choices=["grid", "feature"], default="grid")
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--output-root", type=Path, default=ROOT / "output_stitching",
                   help="each model goes to <output-root>/<model>/ (default output_stitching/<model>/)")
    p.add_argument("--weights", type=Path, default=None,
                   help="use these weights instead of models/best_<model>.pt (needs one --models)")
    p.add_argument("--conf", type=float, default=None, help="override the tuned confidence")
    p.add_argument("--summary", type=Path, default=None,
                   help="summary CSV path (default <output-root>/ringkasan_akurasi_model.csv)")
    a = p.parse_args()
    if a.weights and len(a.models) != 1:
        p.error("--weights needs exactly one --models")

    failures = []
    if not a.merge_only:
        jobs = discover(a.data_root, a.overlaps)
        if not jobs:
            print(f"No sample folders with images found under {a.data_root} "
                  f"(expected e.g. datasets/tb3+/<sample>/*.jpg)", file=sys.stderr)
            return 1
        print(f"{len(jobs)} sample/overlap jobs x {len(a.models)} models")
        for m in a.models:
            weights = a.weights or C.best_weights_path(m)
            if not weights.exists():
                print(f"[{m}] no {weights}, skipped"); continue
            for i, (folder, kategori, ov) in enumerate(jobs, 1):
                print(f"[{m}] {i}/{len(jobs)} {kategori}/{folder.name} overlap={ov}", flush=True)
                rc = subprocess.run([sys.executable, str(ROOT / "src" / "detect_and_stitch.py"),
                                     "-i", str(folder), "--model", m, "--kategori", kategori,
                                     "--overlap", str(ov), "--mode", a.mode, "--weights", str(weights),
                                     "--output", str(model_out_dir(m, a.output_root))]
                                    + (["--conf", str(a.conf)] if a.conf is not None else []),
                                    cwd=ROOT).returncode
                if rc:
                    failures.append((m, str(folder), ov))

    details = {}
    for m in a.models:
        if model_out_dir(m, a.output_root).exists():
            _, details[m] = merge(m, a.output_root)
    summary = a.summary or (a.output_root / "ringkasan_akurasi_model.csv" if a.output_root else None)
    summarise(a.models, details, summary)
    if failures:
        print("FAILED:", *failures, sep="\n  ")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
