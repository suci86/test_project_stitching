"""
Pipeline module: Main stitching orchestrator.
Coordinates preprocessing, feature matching, registration, blending, and postprocessing.

Supports two modes:
  1. Feature-based: LoFTR/SIFT matching → homography → blend (best for well-textured images)
  2. Grid-based: Position estimation from tile overlap → optional refinement → blend
     (best for microscopy with low/repetitive texture)
"""

import gc
import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm

from .blending import create_weight_map, multiband_blend, linear_blend
from .feature_matching import HybridMatcher
from .postprocessing import postprocess, auto_crop_black
from .preprocessing import load_tile_set
from .registration import (
    compute_canvas_size,
    compute_global_transforms,
    estimate_homography,
    estimate_affine,
    estimate_translation,
)
from .utils import get_neighbor_pairs, get_feature_candidate_pairs, save_image, setup_logging

logger = logging.getLogger(__name__)


def _compute_grid_positions(
    n_rows: int,
    n_cols: int,
    tile_h: int,
    tile_w: int,
    overlap_ratio: float = 0.3,
    overlap_y: Optional[float] = None,
) -> list[np.ndarray]:
    """
    Compute grid-based transforms by estimating tile positions from
    expected overlap. This is the fallback for microscopy images where
    feature matching may fail.

    Args:
        n_rows, n_cols: Grid dimensions
        tile_h, tile_w: Tile dimensions in pixels
        overlap_ratio: Expected overlap between adjacent tiles (0.0 - 1.0)

    Returns:
        List of 3x3 translation matrices (one per tile)
    """
    if overlap_y is None:
        overlap_y = overlap_ratio
    step_x = int(round(tile_w * (1 - overlap_ratio)))
    step_y = int(round(tile_h * (1 - overlap_y)))

    transforms = []
    for r in range(n_rows):
        for c in range(n_cols):
            H = np.eye(3, dtype=np.float64)
            H[0, 2] = c * step_x  # X offset
            H[1, 2] = r * step_y  # Y offset
            transforms.append(H)

    logger.info(
        f"Grid positions: step_x={step_x}, step_y={step_y}, "
        f"overlap x={overlap_ratio:.1%} y={overlap_y:.1%}"
    )
    return transforms


def _estimate_overlap(
    images: list[np.ndarray],
    n_rows: int,
    n_cols: int,
    min_overlap: float = 0.08,
    max_overlap: float = 0.75,
    downscale: int = 2,
    min_peak: float = 0.6,
    max_pairs: int = 24,
) -> tuple[Optional[float], Optional[float], dict]:
    """
    Measure the real horizontal / vertical overlap of the grid from the images.

    The configured overlap is only what the operator set on the microscope; the
    real stage step differs (backlash, calibration). Phase correlation inside
    the *assumed* overlap strip cannot recover from a wrong assumption (it only
    sees the strip and rejects residuals > 15 %), so the whole set collapses
    when the setting is off by 10-20 %.

    For each neighbour pair, a thin strip at the leading edge of tile b (which
    lies inside tile a for any overlap >= min_overlap) is searched in tile a with
    normalised cross-correlation over the whole min..max overlap range. The
    median over confident pairs is the estimate; None if too few pairs agree
    (e.g. empty fields), in which case the caller keeps the configured value.
    """
    def gray(img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        if downscale > 1:
            g = cv2.resize(g, (g.shape[1] // downscale, g.shape[0] // downscale),
                           interpolation=cv2.INTER_AREA)
        return g.astype(np.float32)

    def measure(pairs, axis):
        vals, peaks = [], []
        for a, b in pairs[:max_pairs]:
            ga, gb = gray(images[a]), gray(images[b])
            if axis == 1:  # transpose so both directions are "horizontal"
                ga, gb = ga.T.copy(), gb.T.copy()
            h, w = ga.shape
            tw = max(8, int(w * min_overlap))
            m = int(h * 0.15)
            tpl = gb[m:h - m, :tw]
            if tpl.std() < 2:
                continue
            x0 = int(w * (1 - max_overlap))
            res = cv2.matchTemplate(ga[:, x0:], tpl, cv2.TM_CCOEFF_NORMED)
            _, peak, _, loc = cv2.minMaxLoc(res)
            if peak < min_peak:
                continue
            dx = x0 + loc[0]
            vals.append(1.0 - dx / w); peaks.append(peak)
        return vals, peaks

    h_pairs = [(r * n_cols + c, r * n_cols + c + 1) for r in range(n_rows) for c in range(n_cols - 1)]
    v_pairs = [(r * n_cols + c, (r + 1) * n_cols + c) for r in range(n_rows - 1) for c in range(n_cols)]
    # spread the sample over the whole grid
    rng = np.random.default_rng(0)
    h_pairs = [h_pairs[i] for i in rng.permutation(len(h_pairs))]
    v_pairs = [v_pairs[i] for i in rng.permutation(len(v_pairs))]

    out = []
    info = {}
    for name, pairs, axis in (("x", h_pairs, 0), ("y", v_pairs, 1)):
        vals, peaks = measure(pairs, axis)
        est = None
        if len(vals) >= max(2, int(0.3 * min(len(pairs), max_pairs))):
            med = float(np.median(vals))
            agree = [v for v in vals if abs(v - med) < 0.02]
            if len(agree) >= 0.5 * len(vals):
                est = float(np.mean(agree))
        info[name] = {"pairs": len(pairs[:max_pairs]), "confident": len(vals), "estimate": est}
        out.append(est)
    return out[0], out[1], info


def _refine_grid_with_global_optimization(
    images: list[np.ndarray],
    grid_transforms: list[np.ndarray],
    n_rows: int,
    n_cols: int,
    max_residual_ratio: float = 0.15,
    prior_reg_weight: float = 0.05,
    phasecorr_downscale: int = 2,
) -> list[np.ndarray]:
    """
    Refine grid-based positions using Global Least Squares.
    Solves for all tile positions simultaneously based on pairwise shifts.
    This prevents "jumping" and ensures the global structure is maintained.

    Two guardrails keep low-texture/repetitive fields (where phase
    correlation locks onto spurious peaks) from collapsing into a diagonal
    "staircase", WITHOUT perturbing well-textured tile sets that already
    align cleanly:

      max_residual_ratio: reject any pairwise shift whose residual vs. the
        grid prior exceeds this fraction of the tile size. Valid microscopy
        stage jitter is small (<10%), so clean datasets pass every shift;
        only physically-implausible peaks are dropped.

      prior_reg_weight: soft Tikhonov pull of each tile toward its expected
        grid position. Weak relative to a real phase-correlation weight
        (response ~0.1-1.0), so well-constrained tiles are essentially
        unchanged; under-constrained tiles fall back to the grid instead of
        drifting.
    """
    n_tiles = len(images)
    pairs = get_neighbor_pairs(n_rows, n_cols)
    
    # Store relative shifts and confidence
    # (i, j): tile j relative to tile i
    x_constraints = [] # (idx_a, idx_b, dx, weight)
    y_constraints = [] # (idx_a, idx_b, dy, weight)

    logger.info("Collecting pairwise shifts using phase correlation...")
    for idx_a, idx_b in pairs:
        r_a, c_a = divmod(idx_a, n_cols)
        r_b, c_b = divmod(idx_b, n_cols)

        img_a = images[idx_a]
        img_b = images[idx_b]
        h, w = img_a.shape[:2]

        # Expected relative shift from initial grid
        initial_dx = grid_transforms[idx_b][0, 2] - grid_transforms[idx_a][0, 2]
        initial_dy = grid_transforms[idx_b][1, 2] - grid_transforms[idx_a][1, 2]

        # Crop the BGR overlap strip FIRST, then convert only that strip to
        # gray. Converting the whole tile to float32 gray (the old path) cost
        # ~28 MB per image and ran up to 4× per tile across neighbor pairs;
        # for a 300-tile set that dominated both RAM and time. The overlap
        # strip is a fraction of the tile.
        if c_b == c_a + 1:
            # Horizontal neighbor
            overlap_w = w - int(initial_dx)
            if overlap_w <= 10 or overlap_w >= w: continue
            crop_a = img_a[:, w - overlap_w:]
            crop_b = img_b[:, :overlap_w]
            base_dx, base_dy = w - overlap_w, 0
        elif r_b == r_a + 1:
            # Vertical neighbor
            overlap_h = h - int(initial_dy)
            if overlap_h <= 10 or overlap_h >= h: continue
            crop_a = img_a[h - overlap_h:, :]
            crop_b = img_b[:overlap_h, :]
            base_dx, base_dy = 0, h - overlap_h
        else: continue

        # Ensure same size
        min_h, min_w = min(crop_a.shape[0], crop_b.shape[0]), min(crop_a.shape[1], crop_b.shape[1])
        crop_a, crop_b = crop_a[:min_h, :min_w], crop_b[:min_h, :min_w]

        if crop_a.size == 0: continue

        gray_a = cv2.cvtColor(crop_a, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(crop_b, cv2.COLOR_BGR2GRAY)

        # Downsample the strip before FFT. Phase correlation only needs to
        # localise a whole-tile shift to ~1 px; sub-sampling cuts the FFT cost
        # and memory by downscale² and the recovered shift is rescaled back.
        scale = 1
        s = max(1, int(phasecorr_downscale))
        if s > 1 and min_h // s >= 16 and min_w // s >= 16:
            gray_a = cv2.resize(gray_a, (min_w // s, min_h // s), interpolation=cv2.INTER_AREA)
            gray_b = cv2.resize(gray_b, (min_w // s, min_h // s), interpolation=cv2.INTER_AREA)
            scale = s

        gh, gw = gray_a.shape
        fa = gray_a.astype(np.float32)
        fb = gray_b.astype(np.float32)

        # Apply Hann window to reduce edge effects (improves peak detection)
        window = np.outer(np.hanning(gh), np.hanning(gw)).astype(np.float32)
        shift, response = cv2.phaseCorrelate(fa * window, fb * window)

        if response > 0.05: # Confidence threshold
            dx, dy = shift[0] * scale, shift[1] * scale
            # Reject geometrically implausible peaks. `dx`/`dy` are the
            # residuals on top of the expected grid shift; a valid match has
            # a small residual. A large one means phase correlation locked
            # onto a spurious peak in a low-texture overlap — feeding it to
            # the global solver is what produces the diagonal staircase.
            if abs(dx) > w * max_residual_ratio or abs(dy) > h * max_residual_ratio:
                logger.warning(
                    f"Pair ({idx_a}, {idx_b}): rejected implausible shift "
                    f"residual (dx={dx:.1f}, dy={dy:.1f}, response={response:.2f})"
                )
                continue
            # cv2.phaseCorrelate(a, b) returns the shift of b's CONTENT relative
            # to a's. If tile b truly sits `e` px further than the grid prior,
            # its overlap strip shows the scene shifted by -e, so the residual
            # must be SUBTRACTED. (Adding it pushed every tile the wrong way by
            # 2e; verified on synthetic tiles with known jitter, see
            # tools/eval_stitching_synthetic.py.)
            x_constraints.append((idx_a, idx_b, base_dx - dx, response))
            y_constraints.append((idx_a, idx_b, base_dy - dy, response))

    if not x_constraints:
        logger.warning("No high-confidence shifts found. Using initial grid.")
        return grid_transforms

    # Grid-prior absolute positions (the expected, un-refined layout).
    prior_x = np.array([grid_transforms[i][0, 2] for i in range(n_tiles)], dtype=np.float64)
    prior_y = np.array([grid_transforms[i][1, 2] for i in range(n_tiles)], dtype=np.float64)

    # Solve Global Least Squares for X and Y positions
    # For each constraint (i, j, d, w): w * (pos[j] - pos[i]) = w * d
    def solve_positions(n, constraints, prior, reg_weight):
        # A matrix: (n_constraints + n) x n_tiles.
        # The first block holds the pairwise measurement equations; the
        # trailing n rows are soft regularization rows tying each tile to its
        # grid prior. The prior block also fixes the global gauge (no separate
        # anchor row needed) and makes the system full-rank even when a tile
        # has lost all of its pairwise constraints.
        A = np.zeros((len(constraints) + n, n))
        b = np.zeros(len(constraints) + n)

        for k, (i, j, d, w) in enumerate(constraints):
            A[k, i] = -w
            A[k, j] = w
            b[k] = w * d

        # Soft pull to grid prior: reg_weight * pos[i] = reg_weight * prior[i].
        for i in range(n):
            row = len(constraints) + i
            A[row, i] = reg_weight
            b[row] = reg_weight * prior[i]

        # Solve Ax = b -> x = (A^T A)^-1 A^T b
        pos, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        return pos

    logger.info(
        f"Solving global alignment with {len(x_constraints)} constraints "
        f"(prior_reg_weight={prior_reg_weight})..."
    )
    best_x = solve_positions(n_tiles, x_constraints, prior_x, prior_reg_weight)
    best_y = solve_positions(n_tiles, y_constraints, prior_y, prior_reg_weight)

    # Reconstruct transforms
    refined = [np.eye(3, dtype=np.float64) for _ in range(n_tiles)]
    for i in range(n_tiles):
        refined[i][0, 2] = best_x[i]
        refined[i][1, 2] = best_y[i]

    return refined


class StitchingPipeline:
    """
    Tier 2 Hybrid Stitching Pipeline for microscopy tile mosaics.

    Pipeline:
        1. Load & preprocess tiles (CLAHE, exposure normalization)
        2. Detect grid layout automatically
        3. Position tiles (grid-based or feature-based)
        4. Refine positions with phase correlation
        5. Warp tiles and blend (multi-band Laplacian pyramid)
        6. Post-process (crop, enhance)
    """

    def __init__(
        self,
        use_deep_learning: bool = True,
        blend_mode: str = "multiband",
        overlap_ratio: float = 0.3,
        mode: str = "grid",
        device: Optional[str] = None,
        transform_type: str = "auto",
        estimate_overlap: bool = True,
    ):
        """
        Args:
            use_deep_learning: Use LoFTR if available, else SIFT
            blend_mode: 'multiband' or 'linear'
            overlap_ratio: Expected overlap ratio between adjacent tiles
            mode: 'grid' (position-based) or 'feature' (SIFT/LoFTR-based)
            device: GPU device for deep learning
            transform_type: 'auto', 'homography', 'affine', or 'translation'
            estimate_overlap: measure the real overlap from the tiles and use the
                configured overlap only as a fallback (see _estimate_overlap)
        """
        self.estimate_overlap = estimate_overlap
        self.blend_mode = blend_mode
        self.overlap_ratio = overlap_ratio
        self.mode = mode
        self.transform_type = transform_type
        self._device = device

        self.matcher = None
        if mode == "feature":
            self.matcher = HybridMatcher(prefer_loftr=use_deep_learning, device=device)
            logger.info(
                f"Pipeline initialized: mode=feature, matcher={self.matcher.method_name}, "
                f"blend={blend_mode}, overlap={overlap_ratio:.0%}"
            )
        else:
            logger.info(
                f"Pipeline initialized: mode=grid (phase-correlation refinement), "
                f"blend={blend_mode}, overlap={overlap_ratio:.0%}"
            )

    def stitch_folder(
        self,
        folder: Path,
        apply_enhancement: bool = True,
        apply_denoise: bool = False,
        max_dim: Optional[int] = None,
        n_rows: Optional[int] = None,
        n_cols: Optional[int] = None,
        export_tiles_dir: Optional[Path] = None,
        return_metadata: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict]:
        """
        Stitch all tile images from a folder into a single mosaic.

        Returns:
            Stitched mosaic image (BGR, uint8)
            If return_metadata=True, returns (mosaic, metadata_dict)
        """
        folder = Path(folder)
        if export_tiles_dir:
            export_tiles_dir = Path(export_tiles_dir)
            export_tiles_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Warped tiles will be exported to: {export_tiles_dir}")

        t_start = time.time()
        logger.info(f"=== Starting stitching: {folder.name} ===")

        # Check for folder-specific overlap configuration
        current_overlap = self.overlap_ratio
        overlap_file = folder / "overlap.txt"
        if overlap_file.exists():
            try:
                with open(overlap_file, "r") as f:
                    val = float(f.read().strip())
                    if 0.0 <= val <= 1.0:
                        current_overlap = val
                        logger.info(f"Found folder-specific overlap: {current_overlap:.0%}")
                    else:
                        logger.warning(f"Invalid overlap value in {overlap_file}: {val}. Using default.")
            except Exception as e:
                logger.warning(f"Failed to read {overlap_file}: {e}. Using default overlap.")

        # -- Step 1: Load & preprocess --
        logger.info("Step 1/5: Loading and preprocessing tiles...")
        images, files, (auto_rows, auto_cols) = load_tile_set(
            folder,
            apply_enhancement=apply_enhancement,
            apply_denoise=apply_denoise,
            max_dim=max_dim,
        )

        rows = n_rows or auto_rows
        cols = n_cols or auto_cols
        n_tiles = len(images)

        if rows * cols != n_tiles:
            logger.warning(
                f"Grid {rows}x{cols}={rows * cols} != {n_tiles} tiles. Adjusting..."
            )
            rows, cols = auto_rows, auto_cols

        logger.info(f"Grid: {rows}x{cols} = {n_tiles} tiles")
        tile_h, tile_w = images[0].shape[:2]
        
        # -- Step 2: Compute tile positions --
        logger.info("Step 2/5: Computing grid positions...")
        overlap_setting = current_overlap
        ov_x = ov_y = current_overlap
        if self.estimate_overlap and n_tiles > 1:
            est_x, est_y, ov_info = _estimate_overlap(images, rows, cols)
            ov_x = est_x if est_x is not None else current_overlap
            ov_y = est_y if est_y is not None else current_overlap
            logger.info(
                f"Overlap setting {current_overlap:.0%} -> measured x={ov_x:.1%} y={ov_y:.1%} "
                f"({ov_info})"
            )
            current_overlap = (ov_x + ov_y) / 2
        expected_grid_H = _compute_grid_positions(
            rows, cols, tile_h, tile_w, ov_x, ov_y
        )
        
        if self.mode == "grid":
            # -- Step 3: Refine with global optimization --
            logger.info("Step 3/5: Refining with global optimization...")
            global_H = _refine_grid_with_global_optimization(
                images, expected_grid_H, rows, cols
            )

        else:
            # Feature-based mode
            logger.info("Step 2/5: Matching features between adjacent tiles...")
            pairs = get_feature_candidate_pairs(n_tiles, cols, h_radius=3, v_radius=3)
            pairwise_H = {}

            # Auto-select robust transform for large grids
            current_transform = self.transform_type
            if current_transform == "auto":
                # For large sequences, Affine and Homography accumulate scale/skew drift exponentially.
                # Translation is perfectly robust against drift for grid-aligned microscopy.
                current_transform = "translation" if n_tiles > 20 else "homography"
                logger.info(f"Auto-selected transform type: {current_transform} (for {n_tiles} tiles to prevent drift)")

            for idx_a, idx_b in tqdm(pairs, desc="Matching pairs"):
                pts_a, pts_b = self.matcher.match(images[idx_a], images[idx_b])

                if len(pts_a) < 4:
                    logger.warning(
                        f"Pair ({idx_a}, {idx_b}): insufficient matches ({len(pts_a)})"
                    )
                    continue

                if current_transform == "affine":
                    H = estimate_affine(pts_a, pts_b)
                    if H is None:  # fallback
                        H = estimate_translation(pts_a, pts_b)
                elif current_transform == "translation":
                    H = estimate_translation(pts_a, pts_b)
                else:
                    H = estimate_homography(pts_a, pts_b)
                    
                if H is not None:
                    # Enforce Grid Spatial Constraint
                    dx = H[0, 2]
                    dy = H[1, 2]
                    expected_dx = -(expected_grid_H[idx_b][0, 2] - expected_grid_H[idx_a][0, 2])
                    expected_dy = -(expected_grid_H[idx_b][1, 2] - expected_grid_H[idx_a][1, 2])
                    
                    max_dev_x = tile_w * 0.20
                    max_dev_y = tile_h * 0.20
                    
                    if abs(dx - expected_dx) > max_dev_x or abs(dy - expected_dy) > max_dev_y:
                        logger.warning(f"Pair ({idx_a}, {idx_b}): Rejected geographically implausible match. "
                                       f"Actual (dx={dx:.1f}, dy={dy:.1f}), Expected (dx={expected_dx:.1f}, dy={expected_dy:.1f}). "
                                       f"Diff = ({(dx - expected_dx):.1f}, {(dy - expected_dy):.1f})")
                        continue
                        
                    pairwise_H[(idx_a, idx_b)] = H

            logger.info(f"Successful pairwise matches: {len(pairwise_H)}/{len(pairs)}")

            if len(pairwise_H) < 2:
                logger.warning(
                    "Too few feature matches. Falling back to grid-based positioning."
                )
                global_H = _refine_grid_with_global_optimization(
                    images, expected_grid_H, rows, cols
                )
            else:
                logger.info("Step 3/5: Computing global alignment...")
                center_idx = (rows // 2) * cols + (cols // 2)
                global_H = compute_global_transforms(
                    pairwise_H, n_tiles, rows, cols, anchor=center_idx, expected_grid_H=expected_grid_H
                )

        # -- Step 4: Warp and blend --
        logger.info("Step 4/5: Warping and blending tiles...")
        offset, (canvas_w, canvas_h) = compute_canvas_size(global_H, (tile_h, tile_w))

        # Safety check: canvas should not be unreasonably large
        max_canvas = tile_w * cols * 2
        if canvas_w > max_canvas or canvas_h > max_canvas:
            logger.warning(
                f"Canvas too large ({canvas_w}x{canvas_h}), "
                f"falling back to grid positioning"
            )
            global_H = _compute_grid_positions(
                rows, cols, tile_h, tile_w, ov_x, ov_y
            )
            offset, (canvas_w, canvas_h) = compute_canvas_size(
                global_H, (tile_h, tile_w)
            )

        # Apply offset to all transforms
        adjusted_H = [offset @ H for H in global_H]

        # Create canvas
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

        # Create weight map for each tile (for blending)
        border_w = max(30, int(min(tile_h, tile_w) * current_overlap * 0.5))
        weight_template = create_weight_map((tile_h, tile_w), border_width=border_w)

        for i in tqdm(range(n_tiles), desc="Blending tiles"):
            H = adjusted_H[i]

            # Calculate bounding box of the tile on the global canvas
            corners = np.float64([[0, 0], [tile_w, 0], [tile_w, tile_h], [0, tile_h]])
            transformed = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H).reshape(-1, 2)
            
            x_min, y_min = np.floor(transformed.min(axis=0)).astype(int)
            x_max, y_max = np.ceil(transformed.max(axis=0)).astype(int)


            # Clip against canvas size
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            x_max = min(canvas_w, x_max)
            y_max = min(canvas_h, y_max)
            
            bb_w = x_max - x_min
            bb_h = y_max - y_min
            
            if bb_w <= 0 or bb_h <= 0:
                logger.warning(f"Tile {i} bounding box is invalid ({bb_w}x{bb_h}), skipping blend.")
                continue

            # Translate H to ROI's local coordinates
            T_roi = np.array([
                [1, 0, -x_min],
                [0, 1, -y_min],
                [0, 0, 1]
            ], dtype=np.float64)
            H_roi = T_roi @ H

            # Warp tile to ROI space.
            # INTER_CUBIC gives sub-pixel-accurate sampling — important for
            # small AFB (~10-20 px) where INTER_LINEAR introduces ~0.5 px
            # bias that compounds across the grid.
            warped = cv2.warpPerspective(
                images[i], H_roi, (bb_w, bb_h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )

            # Source tile is consumed — release it now so the resident set
            # shrinks as the canvas grows, instead of holding all N full-res
            # tiles in RAM through the whole blend loop (critical at 300 tiles).
            images[i] = None

            # Weight map stays bilinear: it's a smooth ramp, cubic adds no
            # fidelity but adds cost.
            warped_weight = cv2.warpPerspective(
                weight_template, H_roi, (bb_w, bb_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

            # Optional: Export warped tiles before blending
            if export_tiles_dir:
                tile_name = files[i].stem
                tile_out_path = export_tiles_dir / f"tile_{i:03d}_{tile_name}.jpg"
                save_image(warped, tile_out_path, quality=95)

            # Extract canvas ROI
            canvas_roi = canvas[y_min:y_max, x_min:x_max]

            # Blend
            if self.blend_mode == "multiband":
                blended_roi = multiband_blend(canvas_roi, warped, warped_weight, levels=5)
            else:
                blended_roi = linear_blend(
                    canvas_roi.astype(np.float32),
                    warped.astype(np.float32),
                    warped_weight,
                ).astype(np.uint8)

            # Inject blended ROI back to canvas
            canvas[y_min:y_max, x_min:x_max] = blended_roi

        # All tiles are now baked into the canvas. Drop the (now all-None)
        # tile list and the weight template before the enhancement chain
        # allocates its own large float buffers on top of the canvas.
        del images, weight_template
        gc.collect()

        # -- Step 5: Post-process --
        # Two outputs:
        #   raw_mosaic — only black-border-cropped, no CLAHE/saturation/sharpen.
        #     Pixel content matches the (preprocessed) source tiles, so detection
        #     consumers can crop here and get visual content consistent with what
        #     YOLO saw at inference time.
        #   result    — full enhancement chain on top of raw_mosaic, for human
        #     viewing only.
        logger.info("Step 5/5: Post-processing...")
        raw_mosaic, cmin, rmin = auto_crop_black(canvas)
        # Apply only the visual-enhancement steps; crop is already done.
        result = postprocess(
            raw_mosaic,
            crop=False,
            enhance=True,
            sharpen_output=True,
            enhance_color=True,
        )

        # Removed explicit resize so the mosaic retains its physical layout size
        # result = cv2.resize(result, (tile_w, tile_h), interpolation=cv2.INTER_AREA)

        elapsed = time.time() - t_start
        logger.info(
            f"=== Stitching complete: {result.shape[1]}x{result.shape[0]} "
            f"({elapsed:.1f}s) ==="
        )

        if return_metadata:
            metadata = {
                "files": files,
                "transforms": adjusted_H,
                "tile_shape": (tile_h, tile_w),
                "canvas_size": (canvas_w, canvas_h),
                "crop_offset": (cmin, rmin),
                "overlap_setting": overlap_setting,
                "overlap_used": (ov_x, ov_y),
                # Raw (un-enhanced) mosaic for downstream detection consumers
                # that need pixel-content consistent with source tiles.
                "raw_mosaic": raw_mosaic,
            }
            return result, metadata

        return result

    def stitch_all_folders(
        self,
        base_dir: Path,
        output_dir: Path,
        export_tiles: bool = False,
        **kwargs,
    ) -> list[Path]:
        """Stitch all subfolders in a directory."""
        base_dir = Path(base_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        subfolders = sorted([
            d for d in base_dir.iterdir()
            if d.is_dir() and not d.name.startswith('.')
        ])

        if not subfolders:
            raise FileNotFoundError(f"No subfolders found in {base_dir}")

        logger.info(f"Found {len(subfolders)} folders to process")
        output_paths = []

        for folder in subfolders:
            try:
                # Setup tile export directory if requested
                folder_export_dir = None
                if export_tiles:
                    folder_export_dir = output_dir / f"tiles_{folder.name}"

                result = self.stitch_folder(
                    folder, 
                    export_tiles_dir=folder_export_dir,
                    **kwargs
                )
                out_path = output_dir / f"{folder.name}_mosaic.jpg"
                save_image(result, out_path, quality=95)
                output_paths.append(out_path)
            except Exception as e:
                logger.error(f"Failed to stitch {folder.name}: {e}")

        logger.info(f"Completed: {len(output_paths)}/{len(subfolders)} mosaics")
        return output_paths
