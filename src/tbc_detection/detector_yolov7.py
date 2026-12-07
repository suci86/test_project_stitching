"""
AFB detector 3/3: YOLOv7-W6 (official WongKinYiu repo in src/yolov7).

Reproduces 3SCA_SK4_Y7_ep110.ipynb:
    1. dataset   : datasets/ta_mosaic-microscopic-images-v3-yolov8 (labels are YOLO txt, same as YOLOv7)
    2. train     : python train_aux.py --cfg cfg/training/yolov7-w6.yaml --weights yolov7-w6_training.pt
                   --hyp data/hyp.scratch.custom.yaml --epochs 110 --batch 4   (notebook: "Yolov7w6-371-110epoch")
    3. evaluate  : test.py for mAP, plus the shared conf-tuned P/R/F1 protocol
    4. detect    : detect.py --save-txt --save-conf, labels for detect_and_stitch.py

The notebook trained at --img 1256 on full-resolution FoVs. This Roboflow
export is already resized to 640x640, so the default here is 640 (upscaling
adds compute but no detail); pass --imgsz to change it.

YOLOv7 predates torch>=2.6 and numpy>=1.24; ensure_repo() clones the repo if
needed and applies two small, idempotent compatibility patches.

Usage:
    uv run python -m src.tbc_detection.detector_yolov7 all
    uv run python -m src.tbc_detection.detector_yolov7 eval
    uv run python -m src.tbc_detection.detector_yolov7 detect --source <folder> --out <labels>
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import yaml

from . import common as C

MODEL_NAME = "yolov7"
REPO_DIR = C.ROOT / "src" / "yolov7"
REPO_URL = "https://github.com/WongKinYiu/yolov7.git"
RELEASE = "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/"
DEFAULTS = {
    "pretrained": "yolov7-w6_training.pt",
    "cfg": "cfg/training/yolov7-w6.yaml",
    "hyp": "data/hyp.scratch.custom.yaml",
    "epochs": 110,
    "imgsz": 640,
    "batch": 4,
    "name": "yolov7w6_afb",
}


# --------------------------------------------------------------------------- #
# Repo + environment
# --------------------------------------------------------------------------- #
_PATCHES = [
    # torch>=1.13: OTA loss builds this index tensor on the CPU and then indexes it with a
    # CUDA mask ("indices should be either on cpu or on the same device")
    ("utils/loss.py", "from_which_layer.append(torch.ones(size=(len(b),)) * i)",
     "from_which_layer.append((torch.ones(size=(len(b),)) * i).to(b.device))"),
    # numpy>=1.24 removed np.int
    ("utils/datasets.py", ".astype(np.int)", ".astype(int)"),
    # Ultralytics writes its own (numpy) labels.cache in the same folder; keep YOLOv7's separate
    ("utils/datasets.py", "Path(self.label_files[0]).parent).with_suffix('.cache')",
     "Path(self.label_files[0]).parent).with_suffix('.yolov7cache')"),
]


def ensure_repo() -> Path:
    if not (REPO_DIR / "train_aux.py").exists():
        if REPO_DIR.exists() and not any(REPO_DIR.iterdir()):
            REPO_DIR.rmdir()
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)], check=True)
    for rel, old, new in _PATCHES:
        f = REPO_DIR / rel
        s = f.read_text(encoding="utf-8")
        if old in s:
            f.write_text(s.replace(old, new), encoding="utf-8")
    return REPO_DIR


def ensure_weights(name: str) -> Path:
    p = REPO_DIR / name
    if not p.exists():
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(RELEASE + name, p)
    return p


def _env() -> dict:
    env = dict(os.environ)
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"  # YOLOv7 checkpoints pickle whole models
    env["WANDB_MODE"] = "disabled"                  # wandb is installed; don't let YOLOv7 prompt
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _run(args: list[str], capture: bool = False) -> str:
    cmd = [sys.executable, *args]
    print("Executing:", " ".join(cmd))
    if capture:
        # tqdm bars are not cp1252: decode as UTF-8 or Windows raises UnicodeDecodeError
        r = subprocess.run(cmd, cwd=REPO_DIR, env=_env(), text=True, encoding="utf-8", errors="replace",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(r.stdout[-4000:])
        if r.returncode:
            raise subprocess.CalledProcessError(r.returncode, cmd, r.stdout)
        return r.stdout
    subprocess.run(cmd, cwd=REPO_DIR, env=_env(), check=True)
    return ""


def data_yaml(dataset_dir: Path = C.DEFAULT_DATASET_DIR) -> Path:
    """YOLOv7 ignores the `path:` key, so give it absolute split paths."""
    src = yaml.safe_load((dataset_dir / "data.yaml").read_text(encoding="utf-8"))
    out = {
        "train": (dataset_dir / "train" / "images").as_posix(),
        "val": (dataset_dir / "valid" / "images").as_posix(),
        "test": (dataset_dir / "test" / "images").as_posix(),
        "nc": src["nc"], "names": src["names"],
    }
    p = C.RUNS_DIR / "yolov7_data.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# Steps
# --------------------------------------------------------------------------- #
def train(epochs=DEFAULTS["epochs"], imgsz=DEFAULTS["imgsz"], batch=DEFAULTS["batch"],
          name=DEFAULTS["name"], pretrained=DEFAULTS["pretrained"], resume=False) -> Path:
    ensure_repo()
    project = C.RUNS_DIR / "train"
    run_dir = project / name
    last = run_dir / "weights" / "last.pt"
    if resume and last.exists():
        _run(["train_aux.py", "--resume", str(last)])
    else:
        ensure_weights(pretrained)
        _run(["train_aux.py", "--name", name, "--project", str(project), "--exist-ok",
              "--batch", str(batch), "--cfg", DEFAULTS["cfg"], "--epochs", str(epochs),
              "--img", str(imgsz), str(imgsz), "--data", str(data_yaml()),
              "--weights", pretrained, "--hyp", DEFAULTS["hyp"],
              "--device", "0", "--workers", "4"])
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(best)
    return best


def detect_folder(weights: Path, source: Path, labels_dir: Path, conf: float = 0.25,
                  imgsz: int = DEFAULTS["imgsz"], iou: float = 0.45) -> Path:
    ensure_repo()
    labels_dir = Path(labels_dir)
    C.clear_labels(labels_dir)
    tmp = labels_dir.parent / f"_{labels_dir.name}_yolov7"
    shutil.rmtree(tmp, ignore_errors=True)
    _run(["detect.py", "--weights", str(Path(weights).resolve()), "--source", str(Path(source).resolve()),
          "--conf-thres", str(conf), "--iou-thres", str(iou), "--img-size", str(imgsz),
          "--device", os.environ.get("TBC_DEVICE", "0"), "--save-txt", "--save-conf", "--nosave", "--no-trace",
          "--project", str(tmp.resolve()), "--name", "run", "--exist-ok"], capture=True)
    for f in (tmp / "run" / "labels").glob("*.txt"):
        shutil.move(str(f), labels_dir / f.name)
    shutil.rmtree(tmp, ignore_errors=True)
    return labels_dir


def framework_val(weights: Path, imgsz: int, split: str = "test") -> dict:
    out = _run(["test.py", "--data", str(data_yaml()), "--weights", str(Path(weights).resolve()),
                "--img-size", str(imgsz), "--batch-size", "8", "--conf-thres", "0.001",
                "--iou-thres", "0.65", "--task", split, "--device", "0", "--no-trace",
                "--project", str(C.RUNS_DIR / "val"), "--name", f"yolov7_{split}", "--exist-ok"],
               capture=True)
    # "                 all         85        253       0.81       0.77       0.80       0.38"
    num = r"([\d.]+(?:e[+-]?\d+)?)"  # values may print as 3.05e-07
    m = re.findall(rf"^\s*all\s+\d+\s+\d+\s+{num}\s+{num}\s+{num}\s+{num}", out, re.M | re.I)
    if not m:
        return {}
    _, _, map50, map5095 = map(float, m[-1])
    return {"mAP50": map50, "mAP50-95": map5095}


def evaluate(weights: Path, imgsz: int = DEFAULTS["imgsz"]) -> dict:
    m = C.tune_and_score(MODEL_NAME, detect_folder, Path(weights), imgsz)
    m.update(framework_val(weights, imgsz))
    m.update(model=MODEL_NAME, weights=str(weights), imgsz=imgsz)
    C.append_metrics_row(m)
    C.print_metrics(MODEL_NAME, m)
    return m


def publish(best: Path, info: dict) -> Path:
    dst = C.best_weights_path(MODEL_NAME)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst)
    card = C.load_model_card(MODEL_NAME)
    card.update(source_run=str(best), **info)
    C.save_model_card(MODEL_NAME, card)
    print(f"[{MODEL_NAME}] best weights -> {dst}")
    return dst


def main() -> None:
    p = argparse.ArgumentParser(description="YOLOv7-W6 AFB detector")
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("train", "all"):
        s = sub.add_parser(n)
        s.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
        s.add_argument("--imgsz", type=int, default=DEFAULTS["imgsz"])
        s.add_argument("--batch", type=int, default=DEFAULTS["batch"])
        s.add_argument("--name", default=DEFAULTS["name"])
        s.add_argument("--resume", action="store_true")
    s = sub.add_parser("eval")
    s.add_argument("--weights", type=Path, default=C.best_weights_path(MODEL_NAME))
    s.add_argument("--imgsz", type=int, default=DEFAULTS["imgsz"])
    s = sub.add_parser("detect")
    s.add_argument("--weights", type=Path, default=C.best_weights_path(MODEL_NAME))
    s.add_argument("--source", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--conf", type=float, default=None)
    s.add_argument("--imgsz", type=int, default=DEFAULTS["imgsz"])
    a = p.parse_args()

    if a.cmd in ("train", "all"):
        best = train(a.epochs, a.imgsz, a.batch, a.name, resume=a.resume)
        dst = publish(best, {"pretrained": DEFAULTS["pretrained"], "epochs": a.epochs, "imgsz": a.imgsz})
        if a.cmd == "all":
            evaluate(dst, a.imgsz)
    elif a.cmd == "eval":
        evaluate(a.weights, a.imgsz)
    else:
        conf = a.conf if a.conf is not None else C.tuned_conf(MODEL_NAME)
        print(f"labels -> {detect_folder(a.weights, a.source, a.out, conf, a.imgsz)} (conf={conf})")


if __name__ == "__main__":
    main()
