"""
Run detect-then-stitch for each detector as soon as its training AND evaluation
are finished, without waiting for the other models.

A model is ready when models/best_<model>.pt exists and models/best_<model>.json
holds the confidence tuned on the valid split (written by the eval step of
tools/train_all_detectors.py). Each ready model is run once on the mosaic test
slides with the three overlap settings, into its own folder:

    output_stitching/<model>/<kategori>/overlapXX/<slide>/...
    output_stitching/<model>/laporan_gabungan_<model>.csv
    output_stitching/<model>/detail_gabungan_<model>.csv
    output_stitching/<model>/ringkasan_akurasi_<model>.csv
    output_stitching/ringkasan_akurasi_model.csv          (all finished models together)

Inference runs on the CPU by default so it does not compete for GPU memory with
the model that is training next.

    uv run python tools/stitch_when_trained.py            # wait, poll every 5 min
    uv run python tools/stitch_when_trained.py --once     # only what is ready now
    uv run python tools/stitch_when_trained.py --redo yolo26
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.tbc_detection import common as C  # noqa: E402

OUT_ROOT = ROOT / "output_stitching"
TRAIN_LOG = C.RUNS_DIR / "train_all.log"


def ready(model: str) -> bool:
    return C.best_weights_path(model).exists() and "best_conf" in C.load_model_card(model)


def done_marker(model: str) -> Path:
    return OUT_ROOT / model / ".done"


def training_finished() -> bool:
    """train_all_detectors.py prints 'Done.' when it has gone through every model."""
    try:
        return any(l.startswith("Done.") for l in TRAIN_LOG.read_text(encoding="utf-8", errors="ignore").splitlines())
    except FileNotFoundError:
        return False


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def stitch(model: str, a) -> bool:
    log(f"[{model}] ready -> stitching into {OUT_ROOT / model}")
    env = dict(os.environ, TBC_DEVICE=a.device)
    rc = subprocess.run([sys.executable, str(ROOT / "tools" / "run_detect_stitch_all.py"),
                         "--models", model, "--data-root", str(a.data_root),
                         "--overlaps", *map(str, a.overlaps), "--output-root", str(OUT_ROOT),
                         "--summary", str(OUT_ROOT / model / f"ringkasan_akurasi_{model}.csv")],
                        cwd=ROOT, env=env).returncode
    if rc == 0:
        done_marker(model).write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log(f"[{model}] finished with exit code {rc}")
    return rc == 0


def combined_summary(models) -> None:
    finished = [m for m in models if done_marker(m).exists()]
    if finished:
        subprocess.run([sys.executable, str(ROOT / "tools" / "run_detect_stitch_all.py"), "--merge-only",
                        "--models", *finished, "--output-root", str(OUT_ROOT)], cwd=ROOT)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(C.MODEL_NAMES), choices=C.MODEL_NAMES)
    p.add_argument("--data-root", type=Path, default=C.DATASETS_DIR / "mosaic_test")
    p.add_argument("--overlaps", type=float, nargs="+", default=[0.2, 0.3, 0.5])
    p.add_argument("--device", default="cpu", help="inference device for the detectors (cpu or 0)")
    p.add_argument("--poll", type=int, default=300, help="seconds between checks")
    p.add_argument("--once", action="store_true", help="do what is ready now and exit")
    p.add_argument("--redo", nargs="*", default=[], choices=C.MODEL_NAMES, help="run these again")
    a = p.parse_args()

    OUT_ROOT.mkdir(exist_ok=True)
    for m in a.redo:
        done_marker(m).unlink(missing_ok=True)
    tries = {m: 0 for m in a.models}
    log(f"watching {a.models}; output -> {OUT_ROOT}")
    while True:
        for m in a.models:
            if not done_marker(m).exists() and ready(m) and tries[m] < 2:
                tries[m] += 1
                stitch(m, a)
                combined_summary(a.models)
        pending = [m for m in a.models if not done_marker(m).exists()]
        if not pending:
            log("all models stitched")
            return 0
        if a.once or (training_finished() and not any(ready(m) and tries[m] < 2 for m in pending)):
            log(f"stopping; not stitched: {pending}")
            return 1
        time.sleep(a.poll)


if __name__ == "__main__":
    raise SystemExit(main())
