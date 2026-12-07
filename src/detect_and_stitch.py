"""
Detect-then-stitch for AFB counting on a folder of microscope FoV tiles.

    1. detect   : run one of the three detectors (rtdetr | yolo26 | yolov7) on every raw tile
    2. stitch   : StitchingPipeline (grid + phase correlation + global least squares)
    3. project  : map each tile's boxes into mosaic coordinates
    4. dedupe   : every mosaic point is "owned" by the tile whose centre is nearest;
                  a box is counted only by its owner tile, so an AFB seen by two
                  overlapping tiles is counted once even if the registration is a
                  few pixels off (IoU-based fusion alone double-counts then)
    5. grade    : IUATLD/WHO grade over the EFFECTIVE number of fields
                  (mosaic area / tile area), not the raw tile count, because
                  overlapping tiles see the same smear area more than once
    6. measure  : stitching accuracy = share of overlapping tile pairs whose
                  stitched offset agrees (<= 3 px) with the best local image
                  correlation, plus the "twin" rate: an AFB detected in one tile's
                  overlap zone is also detected at the same mosaic spot by the
                  neighbour tile
    6b. truth   : if the folder holds groundtruth.json (tools/build_mosaic_testset.py),
                  also registration error vs the true tile positions, counting
                  accuracy vs the true AFB count and mosaic-level detection P/R/F1
    7. report   : <sample>_classification_report.csv (same 6 columns as before),
                  <sample>_detail.csv (all metrics), annotated mosaics, txt report

Output layout (what tools/run_detect_stitch_all.py merges):
    <output>/<Kategori>/overlapXX/<sample>/

Usage:
    uv run python src/detect_and_stitch.py -i "datasets/tb3+/25000901A3-203" --model yolo26
    uv run python src/detect_and_stitch.py -i <folder> --model yolov7 --overlap 0.2 --kategori tb1+
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.pipeline import StitchingPipeline
from src.tbc_detection import common as C
from src.utils import save_image, setup_logging

logger = logging.getLogger("DetectStitch")

REPORT_HEADER = [
    "Total Field of view", "total boxes", "total FoVs(+)", "total FoVs(-)",
    "Av AFB/FoVs(+)", "Classification Result",
]
DETAIL_FIELDS = [
    "model", "kategori", "overlap", "overlap_used_x", "overlap_used_y", "sample", "conf", "tiles", "effective_fov",
    "raw_boxes", "total_afb", "afb_per_100_fov", "positive_fov", "classification",
    "expected_grade", "grade_match",
    "stitch_pairs_checked", "stitch_pairs_aligned", "stitch_accuracy", "stitch_mean_error_px",
    "twin_candidates", "twin_matched", "twin_rate",
    "gt_true_afb", "gt_count_accuracy", "gt_registration_acc", "gt_mean_reg_error_px",
    "gt_det_tp", "gt_det_precision", "gt_det_recall", "gt_det_f1", "seconds",
]


def get_detector(model: str):
    if model == "rtdetr":
        from src.tbc_detection import detector_rtdetr as D
    elif model == "yolo26":
        from src.tbc_detection import detector_yolo26 as D
    elif model == "yolov7":
        from src.tbc_detection import detector_yolov7 as D
    else:
        raise ValueError(model)
    return D


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Detect AFB on raw tiles, stitch, project, count and grade.")
    p.add_argument("--input", "-i", required=True, help="Folder of raw FoV tiles")
    p.add_argument("--model", choices=C.MODEL_NAMES, default="yolo26")
    p.add_argument("--output", "-o", default=None, help="Default: output/hasil_deteksi_<model>")
    p.add_argument("--weights", default=None, help="Default: models/best_<model>.pt")
    p.add_argument("--conf", type=float, default=None, help="Default: conf tuned on the valid split")
    p.add_argument("--imgsz", type=int, default=None, help="Default: training imgsz of the model")
    p.add_argument("--kategori", default=None, help="Ground-truth category (negatif, scanty, tb1+, ...). "
                                                    "Default: taken from the input path")
    p.add_argument("--rows", type=int, default=None)
    p.add_argument("--cols", type=int, default=None)
    p.add_argument("--overlap", type=float, default=0.3, help="Overlap ratio (overlap.txt in the folder wins)")
    p.add_argument("--mode", choices=["grid", "feature"], default="grid")
    p.add_argument("--no-gpu", action="store_true", help="Disable LoFTR in feature mode")
    p.add_argument("--max-dim", type=int, default=None, help="Downscale tiles for stitching")
    p.add_argument("--fixed-overlap", action="store_true",
                   help="trust --overlap as is instead of measuring the real overlap from the tiles")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0]); yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2]); yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        iou = inter / (area(boxes[i]) + area(boxes[rest]) - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.array(keep, dtype=int)


def _tile_footprints(transforms, tile_w, tile_h, cmin, rmin):
    """Axis-aligned footprint (x0, y0, x1, y1) and centre of each tile in mosaic coords."""
    corners = np.float32([[0, 0], [tile_w, 0], [tile_w, tile_h], [0, tile_h]]).reshape(-1, 1, 2)
    rects, centres = [], []
    for H in transforms:
        if H is None:
            rects.append(None); centres.append((np.inf, np.inf)); continue
        w = cv2.perspectiveTransform(corners, H).reshape(-1, 2) - [cmin, rmin]
        rects.append((*w.min(0), *w.max(0)))
        c = cv2.perspectiveTransform(np.float32([[[tile_w / 2, tile_h / 2]]]), H)[0, 0] - [cmin, rmin]
        centres.append(tuple(c))
    return rects, np.array(centres, dtype=np.float64)


def project_boxes(files, transforms, labels_dir, tile_w, tile_h, cmin, rmin, mosaic_w, mosaic_h):
    """All detections of all tiles in mosaic pixel coords."""
    boxes, scores, cls, src = [], [], [], []
    for idx, f in enumerate(files):
        H = transforms[idx]
        lf = labels_dir / f"{f.stem}.txt"
        if H is None or not lf.exists():
            continue
        for line in lf.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            cx, cy, bw, bh = (float(p[1]) * tile_w, float(p[2]) * tile_h,
                              float(p[3]) * tile_w, float(p[4]) * tile_h)
            pts = np.float32([[[cx - bw / 2, cy - bh / 2], [cx + bw / 2, cy - bh / 2],
                               [cx + bw / 2, cy + bh / 2], [cx - bw / 2, cy + bh / 2]]])
            w = cv2.perspectiveTransform(pts, H)[0] - [cmin, rmin]
            x1, y1 = w.min(0); x2, y2 = w.max(0)
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            if not (0 <= mx < mosaic_w and 0 <= my < mosaic_h):
                continue
            boxes.append([max(0, x1), max(0, y1), min(mosaic_w, x2), min(mosaic_h, y2)])
            scores.append(float(p[5]) if len(p) >= 6 else 1.0)
            cls.append(int(p[0])); src.append(idx)
    return (np.array(boxes, dtype=np.float32).reshape(-1, 4), np.array(scores, dtype=np.float32),
            np.array(cls, dtype=int), np.array(src, dtype=int))


def dedupe_by_owner(boxes, scores, src, centres):
    """Keep a box only if its source tile is the tile whose centre is nearest
    to the box centre (Voronoi ownership); then a light NMS for the rare
    duplicates that straddle an ownership border after mis-registration."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=int)
    bc = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
    d = ((bc[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
    owner = d.argmin(1)
    kept = np.where(owner == src)[0]
    if len(kept) > 1:
        kept = kept[_nms(boxes[kept], scores[kept], iou_thr=0.3)]
    return np.sort(kept)


def twin_rate(boxes, src, rects):
    """For each box well inside another tile's footprint, is there a box from
    that tile at the same mosaic spot? Measures registration + detector
    consistency on the overlap zones (1.0 = every overlap AFB lines up)."""
    if len(boxes) == 0:
        return 0, 0
    centres = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
    size = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    by_tile = {t: np.where(src == t)[0] for t in np.unique(src)}
    cand = matched = 0
    for i in range(len(boxes)):
        x, y = centres[i]; m = size[i]
        for t, r in enumerate(rects):
            if t == src[i] or r is None:
                continue
            if not (r[0] + m <= x <= r[2] - m and r[1] + m <= y <= r[3] - m):
                continue
            cand += 1
            others = by_tile.get(t)
            if others is not None and len(others):
                dist = np.hypot(*(centres[others] - centres[i]).T)
                if dist.min() <= max(m, 6.0):
                    matched += 1
    return cand, matched


def stitch_accuracy(files, transforms, rows, cols, tile_w, tile_h, tol_px=3.0, max_side=800, radius=10):
    """For every grid-adjacent pair, search the best normalised cross-correlation
    shift within +-radius (downscaled px) around the stitched offset. The pair
    is "aligned" if that best shift is within tol_px (full-res) of zero.
    Pairs with a weak correlation peak (< 0.3, e.g. empty background) can't be
    verified and are left out of the ratio."""
    s = max(1.0, max(tile_w, tile_h) / max_side)
    gray = {}

    def load(i):
        if i not in gray:
            g = cv2.imread(str(files[i]), cv2.IMREAD_GRAYSCALE)
            if g is None:
                gray[i] = None
            else:
                gray[i] = cv2.resize(g, (int(round(tile_w / s)), int(round(tile_h / s))),
                                     interpolation=cv2.INTER_AREA).astype(np.float32)
        return gray[i]

    checked = aligned = 0
    errors = []
    n = min(len(files), rows * cols)
    for i in range(n):
        r, c = divmod(i, cols)
        for j in ([i + 1] if c + 1 < cols else []) + ([i + cols] if r + 1 < rows else []):
            if j >= n or transforms[i] is None or transforms[j] is None:
                continue
            ax, ay = transforms[i][0, 2] / s, transforms[i][1, 2] / s
            bx, by = transforms[j][0, 2] / s, transforms[j][1, 2] / s
            w, h = tile_w / s, tile_h / s
            x0, x1 = max(ax, bx), min(ax + w, bx + w)
            y0, y1 = max(ay, by), min(ay + h, by + h)
            if x1 - x0 < 2 * radius + 16 or y1 - y0 < 2 * radius + 16:
                continue
            A, B = load(i), load(j)
            if A is None or B is None:
                continue
            ia = (int(round(y0 - ay)), int(round(y1 - ay)), int(round(x0 - ax)), int(round(x1 - ax)))
            ib = (int(round(y0 - by)), int(round(y1 - by)), int(round(x0 - bx)), int(round(x1 - bx)))
            ca = A[ia[0]:ia[1], ia[2]:ia[3]]; cb = B[ib[0]:ib[1], ib[2]:ib[3]]
            hh, ww = min(ca.shape[0], cb.shape[0]), min(ca.shape[1], cb.shape[1])
            ca, cb = ca[:hh, :ww], cb[:hh, :ww]
            tpl = ca[radius:hh - radius, radius:ww - radius]
            if tpl.size == 0 or tpl.std() < 2.0:
                continue
            res = cv2.matchTemplate(cb, tpl, cv2.TM_CCOEFF_NORMED)
            _, peak, _, loc = cv2.minMaxLoc(res)
            if peak < 0.3:
                continue
            err = math.hypot(loc[0] - radius, loc[1] - radius) * s
            checked += 1
            errors.append(err)
            aligned += err <= tol_px
    return checked, aligned, (float(np.mean(errors)) if errors else float("nan"))


def evaluate_groundtruth(gt: dict, files, transforms, cmin, rmin, kept_boxes,
                         tol_px: float = 3.0, iou_thr: float = 0.3) -> dict:
    """Compare against groundtruth.json written by tools/build_mosaic_testset.py.

    Registration: the stitched tile positions are only defined up to a global
    shift, so the median (estimated - true) offset is removed first; a tile is
    registered if its remaining error is <= tol_px.
    Detection: ground-truth boxes are moved into mosaic pixels with that shift and
    greedily matched to the counted (de-duplicated) boxes at IoU >= iou_thr.
    """
    pos = np.array(gt["positions"], np.float64)
    est, tru = [], []
    for f, H in zip(files, transforms):
        try:
            i = int(f.stem.split("_")[-1]) - 1000
        except ValueError:
            continue
        if H is None or not 0 <= i < len(pos):
            continue
        est.append([H[0, 2], H[1, 2]]); tru.append(pos[i])
    if not est:
        return {}
    d = np.array(est) - np.array(tru)
    shift = np.median(d, 0)
    err = np.hypot(*(d - shift).T)
    g = np.array(gt["gt_boxes"], np.float64).reshape(-1, 4) + np.r_[shift - [cmin, rmin], shift - [cmin, rmin]]
    k = np.asarray(kept_boxes, np.float64).reshape(-1, 4)
    to_cxcywh = lambda b: np.c_[(b[:, :2] + b[:, 2:]) / 2, b[:, 2:] - b[:, :2]]
    tp = 0
    if len(g) and len(k):
        iou = C._iou_matrix(to_cxcywh(k), to_cxcywh(g))
        while iou.size and iou.max() >= iou_thr:
            a, b = np.unravel_index(iou.argmax(), iou.shape)
            tp += 1; iou[a, :] = 0; iou[:, b] = 0
    n_true, n_pred = len(g), len(k)
    prec = tp / n_pred if n_pred else (1.0 if n_true == 0 else 0.0)
    rec = tp / n_true if n_true else 1.0
    return {
        "gt_true_afb": n_true,
        "gt_count_accuracy": round(max(0.0, 1 - abs(n_pred - n_true) / n_true), 4) if n_true
        else (1.0 if n_pred == 0 else 0.0),
        "gt_registration_acc": round(float((err <= tol_px).mean()), 4),
        "gt_mean_reg_error_px": round(float(err.mean()), 2),
        "gt_det_tp": tp, "gt_det_precision": round(prec, 4), "gt_det_recall": round(rec, 4),
        "gt_det_f1": round(C.f1(prec, rec), 4),
    }


def draw_boxes(img, boxes, color=(0, 0, 255)):
    for x1, y1, x2, y2 in boxes.astype(int):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, "AFB", (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def infer_kategori(input_path: Path) -> str:
    for part in reversed(input_path.resolve().parts[:-1]):
        if C.kategori_grade(part):
            return part.lower().replace(" ", "")
    return "unknown"


# --------------------------------------------------------------------------- #
def run(args) -> dict:
    t0 = time.time()
    input_path = Path(args.input)
    if not input_path.is_dir():
        logger.error(f"Input folder does not exist: {input_path.resolve()}")
        sys.exit(1)

    D = get_detector(args.model)
    weights = Path(args.weights) if args.weights else C.best_weights_path(args.model)
    if not weights.exists():
        logger.error(f"Weights not found: {weights}. Train first: "
                     f"uv run python -m src.tbc_detection.detector_{args.model} all")
        sys.exit(1)
    card = C.load_model_card(args.model)
    conf = args.conf if args.conf is not None else float(card.get("best_conf", 0.25))
    imgsz = args.imgsz or int(card.get("imgsz", D.DEFAULTS["imgsz"]))

    overlap = args.overlap
    of = input_path / "overlap.txt"
    if of.exists():
        try:
            v = float(of.read_text().strip())
            if 0.0 <= v <= 1.0:
                overlap = v
        except ValueError:
            pass

    kategori = (args.kategori or infer_kategori(input_path)).lower()
    out_root = Path(args.output) if args.output else C.OUTPUT_DIR / f"hasil_deteksi_{args.model}"
    output_dir = (out_root / kategori / f"overlap{int(round(overlap * 100))}" / input_path.name).absolute()
    os.makedirs(output_dir, exist_ok=True)
    name = input_path.name
    logger.info(f"=== {args.model} | {kategori} | overlap {overlap:.0%} | {name} -> {output_dir}")

    # 1. detect on raw tiles
    labels_dir = output_dir / "detected_tiles" / "labels"
    logger.info(f"Step 1: detecting with {weights.name} (conf={conf}, imgsz={imgsz})")
    D.detect_folder(weights, input_path, labels_dir, conf=conf, imgsz=imgsz)

    # 2. stitch
    logger.info("Step 2: stitching")
    pipeline = StitchingPipeline(use_deep_learning=not args.no_gpu, blend_mode="multiband",
                                 overlap_ratio=overlap, mode=args.mode,
                                 estimate_overlap=not args.fixed_overlap)
    mosaic, meta = pipeline.stitch_folder(input_path, n_rows=args.rows, n_cols=args.cols,
                                          max_dim=args.max_dim, return_metadata=True)
    files, transforms = meta["files"], meta["transforms"]
    tile_h, tile_w = meta["tile_shape"]
    cmin, rmin = meta.get("crop_offset", (0, 0))
    raw_mosaic = meta.get("raw_mosaic")
    mosaic_h, mosaic_w = mosaic.shape[:2]
    rows = args.rows or None
    cols = args.cols or None
    if not rows or not cols or rows * cols != len(files):
        from src.utils import compute_grid_dimensions
        rows, cols = compute_grid_dimensions(len(files))

    # 3-4. project + dedupe
    logger.info("Step 3: projecting and de-duplicating boxes")
    boxes, scores, cls, src = project_boxes(files, transforms, labels_dir, tile_w, tile_h,
                                            cmin, rmin, mosaic_w, mosaic_h)
    rects, centres = _tile_footprints(transforms, tile_w, tile_h, cmin, rmin)
    keep = dedupe_by_owner(boxes, scores, src, centres)
    twin_cand, twin_ok = twin_rate(boxes, src, rects)
    owned = np.bincount(src[keep], minlength=len(files)) if len(keep) else np.zeros(len(files), int)
    raw_count = np.bincount(src, minlength=len(files)) if len(src) else np.zeros(len(files), int)
    logger.info(f"{len(boxes)} projected boxes -> {len(keep)} unique AFB")

    # 5. grade
    total_fov = len(files)
    total_afb = int(len(keep))
    fov_pos = int((owned > 0).sum())
    fov_neg = total_fov - fov_pos
    avg_pos = total_afb / fov_pos if fov_pos else 0.0
    covered = int((raw_mosaic.max(axis=2) > 0).sum()) if raw_mosaic is not None else mosaic_w * mosaic_h
    effective_fov = max(1.0, covered / float(tile_w * tile_h))
    result = C.grade_iuatld(total_afb, effective_fov)
    expected = C.kategori_grade(kategori)

    # 6. stitching accuracy
    logger.info("Step 4: measuring stitching accuracy")
    n_chk, n_ok, mean_err = stitch_accuracy(files, transforms, rows, cols, tile_w, tile_h)

    # 7. outputs
    kb = boxes[keep] if len(keep) else np.zeros((0, 4), np.float32)
    gt_file = input_path / "groundtruth.json"
    truth = (evaluate_groundtruth(json.loads(gt_file.read_text()), files, transforms, cmin, rmin, kb)
             if gt_file.exists() else {})
    with open(output_dir / f"{name}_mosaic_detect.txt", "w", encoding="utf-8") as f:
        for (x1, y1, x2, y2), k in zip(kb, keep):
            f.write(f"{cls[k]} {(x1 + x2) / 2 / mosaic_w:.6f} {(y1 + y2) / 2 / mosaic_h:.6f} "
                    f"{(x2 - x1) / mosaic_w:.6f} {(y2 - y1) / mosaic_h:.6f} {scores[k]:.4f}\n")
    if raw_mosaic is not None:
        save_image(raw_mosaic, output_dir / f"{name}_mosaic_raw.jpg")
        ann = raw_mosaic.copy(); draw_boxes(ann, kb)
        save_image(ann, output_dir / f"{name}_mosaic_raw_detect.jpg")
    draw_boxes(mosaic, kb)
    save_image(mosaic, output_dir / f"{name}_mosaic_detect.jpg")

    with open(output_dir / f"{name}_classification_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(REPORT_HEADER)
        w.writerow([total_fov, total_afb, fov_pos, fov_neg, int(round(avg_pos)), result])

    detail = {
        "model": args.model, "kategori": kategori, "overlap": int(round(overlap * 100)),
        "overlap_used_x": round(meta.get("overlap_used", (overlap, overlap))[0], 4),
        "overlap_used_y": round(meta.get("overlap_used", (overlap, overlap))[1], 4), "sample": name,
        "conf": conf, "tiles": total_fov, "effective_fov": round(effective_fov, 1),
        "raw_boxes": int(len(boxes)), "total_afb": total_afb,
        "afb_per_100_fov": round(total_afb * 100 / effective_fov, 2), "positive_fov": fov_pos,
        "classification": result, "expected_grade": expected or "",
        "grade_match": (C.grade_label(result) == expected) if expected else "",
        "stitch_pairs_checked": n_chk, "stitch_pairs_aligned": n_ok,
        "stitch_accuracy": round(n_ok / n_chk, 4) if n_chk else "",
        "stitch_mean_error_px": round(mean_err, 2) if not math.isnan(mean_err) else "",
        "twin_candidates": twin_cand, "twin_matched": twin_ok,
        "twin_rate": round(twin_ok / twin_cand, 4) if twin_cand else "",
        **{k: truth.get(k, "") for k in DETAIL_FIELDS if k.startswith("gt_")},
        "seconds": round(time.time() - t0, 1),
    }
    with open(output_dir / f"{name}_detail.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DETAIL_FIELDS)
        w.writeheader(); w.writerow(detail)

    with open(output_dir / f"{name}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write("=============================================\n")
        f.write(f"          RESULT MOSAIC [{args.model}]\n")
        f.write("=============================================\n")
        f.write(f"Total Field of View          : {total_fov} images\n")
        f.write(f"Effective Field of View      : {effective_fov:.1f} (overlap removed)\n")
        f.write(f"Total Boxes                  : {total_afb} AFB ({len(boxes)} before de-duplication)\n")
        f.write(f"Total FoVs(+)                : {fov_pos} FoVs\n")
        f.write(f"Total FoVs(-)                : {fov_neg} FoVs\n")
        f.write(f"Av AFB/FoVs(+)               : {avg_pos:.2f} AFB/FoVs(+)\n")
        f.write(f"AFB / 100 FoV                : {detail['afb_per_100_fov']}\n")
        f.write(f"Classification Result        : {result}\n")
        if expected:
            f.write(f"Expected (folder)            : {expected} -> {'MATCH' if detail['grade_match'] else 'MISMATCH'}\n")
        ou = meta.get("overlap_used", (overlap, overlap))
        f.write(f"Overlap setting / measured   : {overlap:.0%} / x={ou[0]:.1%} y={ou[1]:.1%}\n")
        f.write(f"Stitching accuracy           : {n_ok}/{n_chk} pairs aligned (<=3 px)\n")
        f.write(f"Overlap twin rate            : {twin_ok}/{twin_cand}\n")
        if truth:
            f.write(f"Ground truth AFB             : {truth['gt_true_afb']} "
                    f"(counting accuracy {truth['gt_count_accuracy']:.1%})\n")
            f.write(f"Registration vs truth        : {truth['gt_registration_acc']:.1%} tiles <= 3 px "
                    f"(mean {truth['gt_mean_reg_error_px']} px)\n")
            f.write(f"Detection vs truth (mosaic)  : P={truth['gt_det_precision']:.3f} "
                    f"R={truth['gt_det_recall']:.3f} F1={truth['gt_det_f1']:.3f}\n")
        f.write("---------------------------------------------\n\nThe total number of AFB/FoV :\n")
        for i, fp in enumerate(files):
            f.write(f"{i + 1} {fp.name:15} : raw={raw_count[i]}, owned={owned[i]} AFB\n"
                    if raw_count[i] or owned[i] else f"{i + 1} {fp.name:15} :\n")

    logger.info(f"Result: {total_afb} AFB, {result} (expected {expected}), "
                f"stitch {n_ok}/{n_chk}, {detail['seconds']} s")
    return detail


def main(argv=None):
    setup_logging(level=logging.INFO)
    return run(parse_args(argv))


if __name__ == "__main__":
    main()
