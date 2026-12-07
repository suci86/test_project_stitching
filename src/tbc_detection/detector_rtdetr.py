"""
AFB detector 1/3: RT-DETR (Ultralytics, rtdetr-l, COCO-pretrained).

Follows the steps of 3SCA_SK4_Y7_ep110.ipynb with RT-DETR in place of YOLOv7:
    1. dataset   : datasets/ta_mosaic-microscopic-images-v3-yolov8 (tools/download_roboflow_dataset.py)
    2. train     : 110 epochs, the notebook's epoch budget
    3. evaluate  : conf tuned on valid (best F1), P/R/F1 + mAP on test
    4. detect    : per-FoV labels for detect_and_stitch.py

Usage:
    uv run python -m src.tbc_detection.detector_rtdetr all
    uv run python -m src.tbc_detection.detector_rtdetr eval
    uv run python -m src.tbc_detection.detector_rtdetr detect --source <folder> --out <labels>
"""
from pathlib import Path

from . import ultralytics_backend as U

KIND = "rtdetr"
MODEL_NAME = "rtdetr"
DEFAULTS = {
    "pretrained": "rtdetr-l.pt",
    "epochs": 110,
    "imgsz": 640,      # dataset images are 640x640 (Roboflow resize)
    "batch": 4,        # rtdetr-l fits an 8 GB GPU at batch 4
    "name": "rtdetr_l_afb",
}
# Transformer detectors need a small LR and no long warm-up on 1.8k images;
# flips are safe for smear microscopy (no canonical orientation).
TRAIN_EXTRA = {
    "optimizer": "AdamW", "lr0": 1e-4, "lrf": 0.1, "weight_decay": 1e-4,
    "warmup_epochs": 2, "patience": 30, "amp": True,
    "flipud": 0.5, "fliplr": 0.5, "degrees": 0.0,
    "hsv_h": 0.01, "hsv_s": 0.5, "hsv_v": 0.3,
    "mosaic": 1.0, "close_mosaic": 10, "scale": 0.5,
}


def train(epochs=DEFAULTS["epochs"], imgsz=DEFAULTS["imgsz"], batch=DEFAULTS["batch"]) -> Path:
    from .common import DEFAULT_DATA_YAML
    return U.train(KIND, DEFAULTS["name"], DEFAULTS["pretrained"], DEFAULT_DATA_YAML,
                   epochs, imgsz, batch, TRAIN_EXTRA)


def evaluate(weights: Path, imgsz: int = DEFAULTS["imgsz"]) -> dict:
    return U.evaluate(KIND, MODEL_NAME, Path(weights), imgsz)


def detect_folder(weights: Path, source: Path, labels_dir: Path, conf: float = 0.25,
                  imgsz: int = DEFAULTS["imgsz"]) -> Path:
    return U.detect_folder(KIND, Path(weights), Path(source), Path(labels_dir), conf=conf, imgsz=imgsz)


if __name__ == "__main__":
    U.cli(KIND, MODEL_NAME, DEFAULTS, TRAIN_EXTRA)
