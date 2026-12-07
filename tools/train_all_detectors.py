"""
Train, publish and evaluate the three AFB detectors one after another on the
single GPU, resuming from last.pt if a run crashes (the RTX 2070 + AMP combo
occasionally throws a transient "CUDA illegal memory access").

    uv run python tools/train_all_detectors.py                     # yolo26, yolov7, rtdetr
    uv run python tools/train_all_detectors.py --models rtdetr     # just one
    uv run python tools/train_all_detectors.py --eval-only         # re-evaluate models/best_*.pt

Re-running continues where it stopped: finished models (models/best_<m>.pt + .json)
are skipped and an interrupted run resumes from runs/train/<name>/weights/last.pt.

Results: models/best_<model>.pt (+ .json with the tuned conf) and
output/metrics/detection_metrics.csv.
"""
import argparse
import importlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MAX_RETRIES = 5

from src.tbc_detection import common as C  # noqa: E402


def run(model: str, *args: str) -> int:
    cmd = [sys.executable, "-m", f"src.tbc_detection.detector_{model}", *args]
    print(f"\n[{time.strftime('%H:%M:%S')}] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["yolo26", "yolov7", "rtdetr"],
                   choices=["yolo26", "yolov7", "rtdetr"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--retrain", action="store_true",
                   help="start from scratch even if a run or a trained model already exists")
    a = p.parse_args()

    failed = []
    for m in a.models:
        if not a.eval_only:
            if not a.retrain and C.model_card_path(m).exists() and C.best_weights_path(m).exists():
                print(f"[{m}] already trained and evaluated (models/best_{m}.*), skipped", flush=True)
                continue
            extra = ["--epochs", str(a.epochs)] if a.epochs else []
            # an interrupted run (session closed, reboot) continues from its last.pt
            name = importlib.import_module(f"src.tbc_detection.detector_{m}").DEFAULTS["name"]
            last = C.RUNS_DIR / "train" / name / "weights" / "last.pt"
            first = ["--resume"] if last.exists() and not a.retrain else []
            if first:
                print(f"[{m}] resuming interrupted run from {last}", flush=True)
            rc = run(m, "train", *first, *extra)
            tries = 0
            while rc != 0 and tries < MAX_RETRIES:
                tries += 1
                print(f"[{m}] training exited with {rc}; resuming (attempt {tries}/{MAX_RETRIES})", flush=True)
                time.sleep(10)
                rc = run(m, "train", "--resume", *extra)
            if rc != 0:
                failed.append(m)
                continue
        if run(m, "eval") != 0:
            failed.append(m)

    print("\nDone." + (f" FAILED: {failed}" if failed else " All models trained and evaluated."))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
