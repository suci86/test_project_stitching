"""
Build mosaic test slides with ground truth from the held-out Roboflow TEST split.

The Roboflow images are independent fields of view (letterboxed to 640x640 with
white edges), not overlapping mosaic tiles, so they cannot be stitched as they
are. This script turns them into slides that can:

  1. sort the test FoVs by source name (IMG_xxxx) and take them 9 at a time
  2. strip the white letterbox (-> 640x480) and place the 9 FoVs 3x3 on a canvas
  3. resize the canvas slightly so a 4x4 grid of 640x480 tiles with the true
     overlap (default 30%) covers it exactly, add random stage jitter
  4. cut the 16 tiles (row-major IMG_1000.jpg ... IMG_1015.jpg)

Each sample folder gets groundtruth.json: true tile positions, all ground-truth
AFB boxes in canvas pixels, true AFB count, effective FoV and the IUATLD grade
of the ground truth. The grade is also the kategori folder, so

    datasets/mosaic_test/<kategori>/<slide>/IMG_10xx.jpg + groundtruth.json

Tiles keep the native FoV scale (640x480), the scale the detectors were trained on.
None of these images were used for training or for confidence tuning (valid split).

    uv run python tools/build_mosaic_testset.py
    uv run python tools/build_mosaic_testset.py --overlap 0.3 --jitter 8 --seed 0
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.tbc_detection import common as C  # noqa: E402

OUT_DIR = C.DATASETS_DIR / "mosaic_test"
FOV_W, FOV_H = 640, 480
GRADE_TO_FOLDER = {"Negatif": "negatif", "Scanty": "scanty", "TB 1+": "tb1+", "TB 2+": "tb2+", "TB 3+": "tb3+"}


def source_key(p: Path):
    m = re.match(r"(.*?)_(?:jpg|jpeg|png)\.rf\.", p.name, re.I)
    stem = m.group(1) if m else p.stem
    n = re.findall(r"\d+", stem)
    return (int(n[-1]) if n else 0, stem)


def load_fov(img_path: Path):
    """-> (640x480 image, (N,4) boxes x1y1x2y2 in its pixels)."""
    img = cv2.imread(str(img_path))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rows = np.where((g < 245).mean(1) > 0.05)[0]
    cols = np.where((g < 245).mean(0) > 0.05)[0]
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    H, W = img.shape[:2]
    lbl = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    boxes = []
    if lbl.exists():
        for line in lbl.read_text().splitlines():
            v = line.split()
            if len(v) >= 5:
                cx, cy, w, h = (float(t) for t in v[1:5])
                boxes.append([(cx - w / 2) * W - x0, (cy - h / 2) * H - y0,
                              (cx + w / 2) * W - x0, (cy + h / 2) * H - y0])
    boxes = np.array(boxes, np.float64).reshape(-1, 4)
    crop = img[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if ch > cw:  # portrait source -> rotate 90 deg clockwise: (x, y) -> (ch - y, x)
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        boxes = np.stack([ch - boxes[:, 3], boxes[:, 0], ch - boxes[:, 1], boxes[:, 2]], 1) if len(boxes) else boxes
        ch, cw = cw, ch
    sx, sy = FOV_W / cw, FOV_H / ch
    crop = cv2.resize(crop, (FOV_W, FOV_H), interpolation=cv2.INTER_AREA)
    if len(boxes):
        boxes = boxes * [sx, sy, sx, sy]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, FOV_W)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, FOV_H)
    return crop, boxes


def build_slide(fovs, fov_grid, tile_grid, overlap, jitter, rng):
    fr, fc = fov_grid
    canvas = np.zeros((fr * FOV_H, fc * FOV_W, 3), np.uint8)
    gt = []
    for i, (img, boxes) in enumerate(fovs):
        r, c = divmod(i, fc)
        canvas[r * FOV_H:(r + 1) * FOV_H, c * FOV_W:(c + 1) * FOV_W] = img
        if len(boxes):
            gt.append(boxes + [c * FOV_W, r * FOV_H, c * FOV_W, r * FOV_H])
    gt = np.concatenate(gt) if gt else np.zeros((0, 4))

    tr, tc = tile_grid
    sx, sy = round(FOV_W * (1 - overlap)), round(FOV_H * (1 - overlap))
    W, H = FOV_W + (tc - 1) * sx, FOV_H + (tr - 1) * sy
    kx, ky = W / canvas.shape[1], H / canvas.shape[0]
    canvas = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_LINEAR)
    gt = gt * [kx, ky, kx, ky]

    pos = np.array([[c * sx, r * sy] for r in range(tr) for c in range(tc)], np.float64)
    pos += rng.uniform(-jitter, jitter, pos.shape)
    pos[:, 0] = pos[:, 0].clip(0, W - FOV_W)
    pos[:, 1] = pos[:, 1].clip(0, H - FOV_H)
    pos = np.round(pos).astype(int)
    tiles = [canvas[y:y + FOV_H, x:x + FOV_W] for x, y in pos]
    return tiles, pos, gt, (W, H)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--fovs-per-slide", type=int, nargs=2, default=[3, 3], metavar=("ROWS", "COLS"))
    p.add_argument("--tiles", type=int, nargs=2, default=[4, 4], metavar=("ROWS", "COLS"))
    p.add_argument("--overlap", type=float, default=0.3, help="true overlap of the cut tiles")
    p.add_argument("--jitter", type=float, default=8, help="max random stage error in px")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    img_dir, _ = C.split_dirs(a.split)
    images = sorted(C.list_images(img_dir), key=source_key)
    per = a.fovs_per_slide[0] * a.fovs_per_slide[1]
    n_slides = len(images) // per
    if n_slides == 0:
        sys.exit(f"need at least {per} images in {img_dir}")
    shutil.rmtree(a.out, ignore_errors=True)
    rng = np.random.default_rng(a.seed)
    print(f"{len(images)} {a.split} FoVs -> {n_slides} slides of {per} FoVs "
          f"({len(images) - n_slides * per} left over), tiles {a.tiles[0]}x{a.tiles[1]} @ {a.overlap:.0%}")

    for s in range(n_slides):
        group = images[s * per:(s + 1) * per]
        fovs = [load_fov(g) for g in group]
        tiles, pos, gt, (W, H) = build_slide(fovs, a.fovs_per_slide, a.tiles, a.overlap, a.jitter, rng)
        eff = W * H / float(FOV_W * FOV_H)
        grade = C.grade_iuatld(len(gt), eff)
        kategori = GRADE_TO_FOLDER[C.grade_label(grade)]
        first, last = source_key(group[0])[1], source_key(group[-1])[1]
        name = f"slide{s + 1:02d}_{first}-{last}".replace("_JPG", "")
        folder = a.out / kategori / name
        folder.mkdir(parents=True, exist_ok=True)
        for i, t in enumerate(tiles):
            cv2.imwrite(str(folder / f"IMG_{1000 + i}.jpg"), t, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (folder / "groundtruth.json").write_text(json.dumps({
            "split": a.split, "sources": [g.name for g in group],
            "rows": a.tiles[0], "cols": a.tiles[1], "tile_w": FOV_W, "tile_h": FOV_H,
            "true_overlap": a.overlap, "jitter_px": a.jitter, "canvas_wh": [W, H],
            "positions": pos.tolist(), "gt_boxes": np.round(gt, 2).tolist(),
            "true_afb": int(len(gt)), "effective_fov": round(eff, 3),
            "expected_grade": grade, "kategori": kategori,
        }, indent=1))
        print(f"  {kategori:8} {name:32} AFB={len(gt):4}  {grade}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
