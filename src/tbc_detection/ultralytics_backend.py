"""
Training / evaluation / inference shared by the two Ultralytics detectors
(RT-DETR and YOLO26). detector_rtdetr.py and detector_yolo26.py only choose the
model class, the pretrained checkpoint and their hyper-parameters.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from . import common as C


def _model(kind: str, weights: str | Path):
    if kind == "rtdetr":
        from ultralytics import RTDETR
        return RTDETR(str(weights))
    from ultralytics import YOLO
    return YOLO(str(weights))


def train(kind: str, name: str, pretrained: str, data: Path, epochs: int, imgsz: int,
          batch: int, extra: dict | None = None, resume: bool = False) -> Path:
    project = C.RUNS_DIR / "train"
    run_dir = project / name
    if resume and (run_dir / "weights" / "last.pt").exists():
        model = _model(kind, run_dir / "weights" / "last.pt")
        model.train(resume=True)
    else:
        model = _model(kind, pretrained)
        model.train(
            data=str(data), epochs=epochs, imgsz=imgsz, batch=batch,
            project=str(project), name=name, exist_ok=True,
            device=0, workers=4, seed=0, deterministic=False,
            plots=True, **(extra or {}),
        )
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Training finished but {best} is missing")
    return best


def framework_val(kind: str, weights: Path, data: Path, split: str, imgsz: int, batch: int = 8) -> dict:
    """Ultralytics' own validator: mAP50 and mAP50-95 (conf=0.001 as usual)."""
    m = _model(kind, weights).val(data=str(data), split=split, imgsz=imgsz, batch=batch,
                                  conf=0.001, iou=0.6, plots=False, verbose=False,
                                  project=str(C.RUNS_DIR / "val"), name=f"{kind}_{split}", exist_ok=True)
    return {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}


def detect_folder(kind: str, weights: Path, source: Path, labels_dir: Path,
                  conf: float = 0.25, imgsz: int = 640, iou: float = 0.5) -> Path:
    """Write one YOLO label file per image: cls cx cy w h conf (normalised).
    Images without detections get no file, like YOLOv7's detect.py."""
    labels_dir = Path(labels_dir)
    C.clear_labels(labels_dir)
    model = _model(kind, weights)
    images = C.list_images(source)
    for i in range(0, len(images), 16):
        batch = [str(p) for p in images[i:i + 16]]
        for res in model.predict(batch, conf=conf, iou=iou, imgsz=imgsz,
                                 device=os.environ.get("TBC_DEVICE", "0"),
                                 verbose=False, max_det=300):
            b = res.boxes
            if b is None or len(b) == 0:
                continue
            xywhn = b.xywhn.cpu().numpy(); cls = b.cls.cpu().numpy(); cf = b.conf.cpu().numpy()
            C.write_yolo_labels(labels_dir / f"{Path(res.path).stem}.txt",
                                [(cls[j], *xywhn[j], cf[j]) for j in range(len(cf))])
    return labels_dir


def evaluate(kind: str, model_name: str, weights: Path, imgsz: int, data: Path = C.DEFAULT_DATA_YAML) -> dict:
    det = lambda w, s, o, conf, imgsz: detect_folder(kind, w, s, o, conf=conf, imgsz=imgsz)
    m = C.tune_and_score(model_name, det, weights, imgsz)
    m.update(framework_val(kind, weights, data, "test", imgsz))
    m.update(model=model_name, weights=str(weights), imgsz=imgsz)
    C.append_metrics_row(m)
    C.print_metrics(model_name, m)
    return m


def publish(model_name: str, best: Path, info: dict) -> Path:
    """Copy best.pt to models/best_<model>.pt and record where it came from."""
    dst = C.best_weights_path(model_name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst)
    card = C.load_model_card(model_name)
    card.update(source_run=str(best), **info)
    C.save_model_card(model_name, card)
    print(f"[{model_name}] best weights -> {dst}")
    return dst


def cli(kind: str, model_name: str, defaults: dict, train_extra: dict) -> None:
    """Notebook-style steps as sub-commands:
        train   : 1) dataset  2) train          -> runs/train/<name>/weights/best.pt
        eval    : 3) evaluate on valid+test      -> output/metrics/detection_metrics.csv
        detect  : 4) detect a folder of FoVs     -> YOLO labels with confidences
        all     : train + publish to models/ + eval
    """
    p = argparse.ArgumentParser(description=f"{model_name} AFB detector")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("train", "all"):
        s = sub.add_parser(name)
        s.add_argument("--data", type=Path, default=C.DEFAULT_DATA_YAML)
        s.add_argument("--epochs", type=int, default=defaults["epochs"])
        s.add_argument("--imgsz", type=int, default=defaults["imgsz"])
        s.add_argument("--batch", type=int, default=defaults["batch"])
        s.add_argument("--pretrained", default=defaults["pretrained"])
        s.add_argument("--name", default=defaults["name"])
        s.add_argument("--resume", action="store_true")
    s = sub.add_parser("eval")
    s.add_argument("--weights", type=Path, default=C.best_weights_path(model_name))
    s.add_argument("--imgsz", type=int, default=defaults["imgsz"])
    s = sub.add_parser("detect")
    s.add_argument("--weights", type=Path, default=C.best_weights_path(model_name))
    s.add_argument("--source", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True, help="labels output folder")
    s.add_argument("--conf", type=float, default=None, help="default: tuned conf from models/best_<model>.json")
    s.add_argument("--imgsz", type=int, default=defaults["imgsz"])
    a = p.parse_args()

    if a.cmd in ("train", "all"):
        best = train(kind, a.name, a.pretrained, a.data, a.epochs, a.imgsz, a.batch, train_extra, a.resume)
        dst = publish(model_name, best, {"pretrained": a.pretrained, "epochs": a.epochs, "imgsz": a.imgsz})
        if a.cmd == "all":
            evaluate(kind, model_name, dst, a.imgsz, a.data)
    elif a.cmd == "eval":
        evaluate(kind, model_name, a.weights, a.imgsz)
    elif a.cmd == "detect":
        conf = a.conf if a.conf is not None else C.tuned_conf(model_name)
        out = detect_folder(kind, a.weights, a.source, a.out, conf=conf, imgsz=a.imgsz)
        print(f"labels -> {out} (conf={conf})")
