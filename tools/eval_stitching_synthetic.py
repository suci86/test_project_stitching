"""
Ground-truth benchmark for the stitching + projection + de-duplication steps
of src/detect_and_stitch.py, independent of any detector.

A synthetic smear (cells for texture + red rod "AFB" at known positions) is cut
into a rows x cols grid of tiles with the requested overlap plus random stage
jitter, and each tile gets perfect YOLO labels for the AFB fully inside it.
Then the real pipeline runs on the tiles and we measure:

  * registration accuracy : % of tiles whose stitched position is within 3 px
                            of the true position (after removing the global shift)
  * counting accuracy     : 1 - |counted - true| / true, with the owner-tile
                            de-duplication of detect_and_stitch.py
  * stitch_accuracy()     : the image-only metric used on real data, to check
                            it agrees with the ground truth

    uv run python tools/eval_stitching_synthetic.py
    uv run python tools/eval_stitching_synthetic.py --overlaps 0.2 0.3 0.5 --seeds 3

Writes output/metrics/stitching_synthetic.csv.
"""
import argparse
import csv
import logging
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detect_and_stitch import (_tile_footprints, dedupe_by_owner, project_boxes,  # noqa: E402
                                   stitch_accuracy, twin_rate)
from src.pipeline import StitchingPipeline  # noqa: E402

OUT_CSV = ROOT / "output" / "metrics" / "stitching_synthetic.csv"


def make_smear(h, w, n_afb, rng):
    img = np.full((h, w, 3), (215, 200, 225), np.float32)
    img += cv2.GaussianBlur(rng.normal(0, 25, (h, w, 1)).astype(np.float32), (0, 0), 6)[..., None]
    for _ in range(int(h * w / 900)):  # blue-stained cells / debris -> texture
        c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        r = int(rng.integers(3, 14))
        col = tuple(float(v) for v in rng.uniform([120, 60, 60], [200, 140, 150]))
        cv2.circle(img, c, r, col, -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    afb = []
    for _ in range(n_afb):  # thin red rods ~ 14 x 3 px
        cx, cy = rng.uniform(20, w - 20), rng.uniform(20, h - 20)
        ang = rng.uniform(0, np.pi); L = rng.uniform(10, 18)
        dx, dy = np.cos(ang) * L / 2, np.sin(ang) * L / 2
        cv2.line(img, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), (60, 30, 200), 3, cv2.LINE_AA)
        afb.append((cx - abs(dx) - 2, cy - abs(dy) - 2, cx + abs(dx) + 2, cy + abs(dy) + 2))
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), np.array(afb)


def build_case(folder, rows, cols, tw, th, overlap, jitter, n_afb, rng):
    sx, sy = tw * (1 - overlap), th * (1 - overlap)
    pos = np.array([[c * sx, r * sy] for r in range(rows) for c in range(cols)], np.float64)
    pos += rng.uniform(-jitter, jitter, pos.shape)
    pos -= pos.min(0)
    pos = np.round(pos).astype(int)
    H, W = pos[:, 1].max() + th, pos[:, 0].max() + tw
    img, afb = make_smear(H, W, n_afb, rng)
    folder.mkdir(parents=True, exist_ok=True)
    lbl = folder.parent / f"{folder.name}_labels"
    lbl.mkdir(exist_ok=True)
    for i, (x, y) in enumerate(pos):
        name = f"IMG_{1000 + i}"
        cv2.imwrite(str(folder / f"{name}.jpg"), img[y:y + th, x:x + tw], [cv2.IMWRITE_JPEG_QUALITY, 95])
        inside = (afb[:, 0] >= x) & (afb[:, 2] <= x + tw) & (afb[:, 1] >= y) & (afb[:, 3] <= y + th)
        with open(lbl / f"{name}.txt", "w") as f:
            for x1, y1, x2, y2 in afb[inside]:
                f.write(f"0 {((x1 + x2) / 2 - x) / tw:.6f} {((y1 + y2) / 2 - y) / th:.6f} "
                        f"{(x2 - x1) / tw:.6f} {(y2 - y1) / th:.6f} 0.9\n")
    # AFB that some tile sees completely = what a perfect detector could count
    seen = np.zeros(len(afb), bool)
    for x, y in pos:
        seen |= (afb[:, 0] >= x) & (afb[:, 2] <= x + tw) & (afb[:, 1] >= y) & (afb[:, 3] <= y + th)
    return pos, lbl, int(seen.sum())


def run_case(tmp, rows, cols, tw, th, overlap, jitter, n_afb, seed):
    rng = np.random.default_rng(seed)
    folder = tmp / f"ov{int(overlap * 100)}_s{seed}"
    pos, lbl, n_true = build_case(folder, rows, cols, tw, th, overlap, jitter, n_afb, rng)
    pipe = StitchingPipeline(use_deep_learning=False, overlap_ratio=overlap, mode="grid")
    mosaic, meta = pipe.stitch_folder(folder, n_rows=rows, n_cols=cols, return_metadata=True)
    T = meta["transforms"]; files = meta["files"]
    est = np.array([[h[0, 2], h[1, 2]] for h in T])
    err = np.hypot(*((est - est[0]) - (pos - pos[0])).T)
    reg_acc = float((err <= 3.0).mean())

    cmin, rmin = meta["crop_offset"]; mh, mw = mosaic.shape[:2]
    boxes, scores, cls, src = project_boxes(files, T, lbl, tw, th, cmin, rmin, mw, mh)
    rects, centres = _tile_footprints(T, tw, th, cmin, rmin)
    keep = dedupe_by_owner(boxes, scores, src, centres)
    tc, tm = twin_rate(boxes, src, rects)
    count_acc = 1 - abs(len(keep) - n_true) / max(1, n_true)
    chk, ok, mean_err = stitch_accuracy(files, T, rows, cols, tw, th)
    return {
        "overlap": int(overlap * 100), "seed": seed, "tiles": rows * cols,
        "registration_acc": round(reg_acc, 4), "mean_reg_error_px": round(float(err.mean()), 2),
        "true_afb": n_true, "raw_boxes": len(boxes), "counted_afb": int(len(keep)),
        "counting_acc": round(count_acc, 4),
        "stitch_accuracy_metric": round(ok / chk, 4) if chk else "",
        "twin_rate": round(tm / tc, 4) if tc else "",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--overlaps", type=float, nargs="+", default=[0.2, 0.3, 0.5])
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--cols", type=int, default=8)
    p.add_argument("--tile", type=int, nargs=2, default=[640, 480], metavar=("W", "H"))
    p.add_argument("--jitter", type=float, default=12, help="max stage jitter in px")
    p.add_argument("--afb", type=int, default=150)
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING)

    tmp = ROOT / "runs" / "synthetic_stitch"
    shutil.rmtree(tmp, ignore_errors=True)
    rows = []
    for ov in a.overlaps:
        for s in range(a.seeds):
            r = run_case(tmp, a.rows, a.cols, *a.tile, ov, a.jitter, a.afb, s)
            print(r, flush=True)
            rows.append(r)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for k in ("registration_acc", "counting_acc"):
        print(f"mean {k}: {np.mean([r[k] for r in rows]) * 100:.1f} %")
    print(f"-> {OUT_CSV}")


if __name__ == "__main__":
    main()
