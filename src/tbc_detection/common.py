"""
Shared helpers for the three AFB detectors (RT-DETR, YOLO26, YOLOv7) and the
detect-then-stitch pipeline:

* project paths and the default Roboflow dataset,
* the IUATLD / WHO sputum-smear grading rule,
* YOLO label I/O,
* CSV writers for detection metrics.

Each detector module (detector_rtdetr.py, detector_yolo26.py,
detector_yolov7.py) exposes the same three functions so detect_and_stitch.py
can use any of them:

    train(...)                     -> Path to best.pt
    evaluate(weights, split, ...)  -> dict of metrics (precision, recall, ...)
    detect_folder(weights, source, labels_dir, conf, imgsz) -> labels_dir
"""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent.parent
DATASETS_DIR = ROOT / "datasets"
MODELS_DIR = ROOT / "models"
RUNS_DIR = ROOT / "runs"
OUTPUT_DIR = ROOT / "output"
METRICS_CSV = OUTPUT_DIR / "metrics" / "detection_metrics.csv"

DEFAULT_DATASET_DIR = DATASETS_DIR / "ta_mosaic-microscopic-images-v3-yolov8"
DEFAULT_DATA_YAML = DEFAULT_DATASET_DIR / "data.yaml"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

MODEL_NAMES = ("rtdetr", "yolo26", "yolov7")


# --------------------------------------------------------------------------- #
# Model registry: models/best_<name>.pt plus models/best_<name>.json holding
# the confidence threshold tuned on the validation split.
# --------------------------------------------------------------------------- #
def best_weights_path(model: str) -> Path:
    return MODELS_DIR / f"best_{model}.pt"


def model_card_path(model: str) -> Path:
    return MODELS_DIR / f"best_{model}.json"


def save_model_card(model: str, card: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_card_path(model).write_text(json.dumps(card, indent=2), encoding="utf-8")


def load_model_card(model: str) -> dict:
    p = model_card_path(model)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def tuned_conf(model: str, default: float = 0.25) -> float:
    return float(load_model_card(model).get("best_conf", default))


# --------------------------------------------------------------------------- #
# Grading (IUATLD / WHO, as used by Indonesian TB labs)
#   0 AFB / 100 FoV        -> Negatif
#   1-9 AFB / 100 FoV      -> Scanty (n AFB/100 FoV)
#   10-99 AFB / 100 FoV    -> TB 1+
#   1-10 AFB / FoV         -> TB 2+
#   >10 AFB / FoV          -> TB 3+
# Densities are computed over `fields`, which should be the number of
# NON-overlapping fields the AFB were counted in (see effective FoV in
# detect_and_stitch.py); counting a stitched mosaic over the raw tile count
# would under-estimate density whenever tiles overlap.
# --------------------------------------------------------------------------- #
def grade_iuatld(total_afb: int, fields: float) -> str:
    if total_afb <= 0 or fields <= 0:
        return "Negatif"
    per_100 = total_afb * 100.0 / fields
    per_field = total_afb / fields
    if per_100 < 9.5:
        return f"Scanty ({max(1, round(per_100))} AFB/100 FoV)"
    if per_100 < 99.5:
        return "TB 1+"
    if per_field <= 10.0:
        return "TB 2+"
    return "TB 3+"


def grade_label(result: str) -> str:
    """'Scanty (6 AFB/100 FoV)' -> 'Scanty' so grades can be compared."""
    return result.split(" (")[0].strip()


KATEGORI_TO_GRADE = {
    "negatif": "Negatif",
    "negative": "Negatif",
    "scanty": "Scanty",
    "tb1+": "TB 1+",
    "tb2+": "TB 2+",
    "tb3+": "TB 3+",
}


def kategori_grade(kategori: str) -> str | None:
    return KATEGORI_TO_GRADE.get(kategori.strip().lower().replace(" ", ""))


# --------------------------------------------------------------------------- #
# Files and labels
# --------------------------------------------------------------------------- #
def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTS)


def write_yolo_labels(path: Path, rows: Iterable[Iterable[float]]) -> None:
    """rows: (cls, cx, cy, w, h, conf) normalised to the image size."""
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for cls, cx, cy, w, h, conf in rows:
            f.write(f"{int(cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} {conf:.4f}\n")


def clear_labels(labels_dir: Path) -> None:
    labels_dir.mkdir(parents=True, exist_ok=True)
    for old in labels_dir.glob("*.txt"):
        old.unlink()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


METRIC_FIELDS = [
    "timestamp", "model", "weights", "split", "imgsz", "conf",
    "precision", "recall", "f1", "mAP50", "mAP50-95",
    "images", "instances",
]


def append_metrics_row(row: dict, csv_path: Path = METRICS_CSV) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), **row}
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=METRIC_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})


def _read_labels(path: Path, with_conf: bool):
    import numpy as np
    if not path.exists():
        return np.zeros((0, 6 if with_conf else 5), dtype=np.float32)
    rows = [l.split() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if with_conf:
        rows = [r[:6] if len(r) >= 6 else r[:5] + ["1.0"] for r in rows]
    else:
        rows = [r[:5] for r in rows]
    return np.array(rows, dtype=np.float32).reshape(-1, 6 if with_conf else 5)


def _iou_matrix(a, b):
    """a: (N,4) b: (M,4) in cx,cy,w,h (normalised) -> (N,M) IoU."""
    import numpy as np
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a1 = a[:, :2] - a[:, 2:] / 2; a2 = a[:, :2] + a[:, 2:] / 2
    b1 = b[:, :2] - b[:, 2:] / 2; b2 = b[:, :2] + b[:, 2:] / 2
    lt = np.maximum(a1[:, None], b1[None]); rb = np.minimum(a2[:, None], b2[None])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area_a = a[:, 2] * a[:, 3]; area_b = b[:, 2] * b[:, 3]
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-9)


def match_counts(pred_dir: Path, gt_dir: Path, images: list[Path], iou_thr: float = 0.5):
    """Per detection: (conf, is_tp) over the whole split, plus total GT count.
    Greedy matching by descending confidence, one GT per prediction."""
    import numpy as np
    confs, tps, n_gt = [], [], 0
    for img in images:
        gt = _read_labels(gt_dir / f"{img.stem}.txt", with_conf=False)
        pr = _read_labels(pred_dir / f"{img.stem}.txt", with_conf=True)
        n_gt += len(gt)
        if len(pr) == 0:
            continue
        order = np.argsort(-pr[:, 5])
        pr = pr[order]
        ious = _iou_matrix(pr[:, 1:5], gt[:, 1:5])
        used = np.zeros(len(gt), dtype=bool)
        for i in range(len(pr)):
            hit = False
            if len(gt):
                cand = np.where(~used & (ious[i] >= iou_thr))[0]
                if len(cand):
                    used[cand[np.argmax(ious[i, cand])]] = True
                    hit = True
            confs.append(float(pr[i, 5])); tps.append(hit)
    return np.array(confs), np.array(tps, dtype=bool), n_gt


def prf_at(confs, tps, n_gt: int, conf: float) -> dict:
    keep = confs >= conf
    tp = int(tps[keep].sum()); fp = int(keep.sum() - tp); fn = n_gt - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n_gt if n_gt else 0.0
    return {"conf": round(conf, 3), "precision": p, "recall": r, "f1": f1(p, r),
            "tp": tp, "fp": fp, "fn": fn}


def best_conf_by_f1(confs, tps, n_gt: int, lo: float = 0.05, hi: float = 0.9) -> dict:
    import numpy as np
    best = None
    for c in np.arange(lo, hi + 1e-9, 0.01):
        m = prf_at(confs, tps, n_gt, float(c))
        if best is None or m["f1"] > best["f1"]:
            best = m
    return best


def split_dirs(split: str, dataset_dir: Path = DEFAULT_DATASET_DIR) -> tuple[Path, Path]:
    folder = {"val": "valid"}.get(split, split)
    return dataset_dir / folder / "images", dataset_dir / folder / "labels"


def tune_and_score(model: str, detect_fn, weights: Path, imgsz: int,
                   dataset_dir: Path = DEFAULT_DATASET_DIR, work_dir: Path | None = None) -> dict:
    """Detector-agnostic accuracy protocol used for all three models:
    1. detect on the valid split at a low conf, pick the conf with best F1;
    2. detect on the test split and report P/R/F1 at that conf (IoU 0.5).
    The tuned conf is stored in models/best_<model>.json for detect_and_stitch."""
    work_dir = Path(work_dir or RUNS_DIR / "eval" / model)
    v_img, v_lbl = split_dirs("val", dataset_dir)
    t_img, t_lbl = split_dirs("test", dataset_dir)

    detect_fn(weights, v_img, work_dir / "valid", conf=0.05, imgsz=imgsz)
    c, t, n = match_counts(work_dir / "valid", v_lbl, list_images(v_img))
    best = best_conf_by_f1(c, t, n)
    print(f"[{model}] valid: best F1 {best['f1']:.4f} at conf={best['conf']}")

    detect_fn(weights, t_img, work_dir / "test", conf=0.05, imgsz=imgsz)
    c, t, n = match_counts(work_dir / "test", t_lbl, list_images(t_img))
    test = prf_at(c, t, n, best["conf"])
    test.update(split="test", images=len(list_images(t_img)), instances=n)

    card = load_model_card(model)
    card.update(best_conf=best["conf"], valid_f1=round(best["f1"], 4),
                test_precision=round(test["precision"], 4), test_recall=round(test["recall"], 4),
                test_f1=round(test["f1"], 4), imgsz=imgsz)
    save_model_card(model, card)
    return test


def print_metrics(model: str, m: dict) -> None:
    print("=" * 55)
    print(f" {model} | split={m.get('split')} | conf={m.get('conf')}")
    print("=" * 55)
    for k in ("precision", "recall", "f1", "mAP50", "mAP50-95"):
        v = m.get(k)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            print(f"  {k:10s}: {v * 100:6.2f} %")
    print("-" * 55)
