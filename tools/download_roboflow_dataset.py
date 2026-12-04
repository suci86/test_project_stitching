"""
Download the Roboflow dataset `ta_mosaic-microscopic-images` (YOLOv8 format)
into the project's datasets/ folder.

The API key is read from the ROBOFLOW_API_KEY environment variable, or from a
`.env` file in the project root (which is git-ignored). Never hardcode the key
here: this repository is pushed to GitHub.

Usage:
    uv run python tools/download_roboflow_dataset.py
    uv run python tools/download_roboflow_dataset.py --version 3 --format yolov8
    uv run python tools/download_roboflow_dataset.py --overwrite

Result:
    datasets/ta_mosaic-microscopic-images-v3-yolov8/
        data.yaml               (paths rewritten to be relative to this folder)
        train/  valid/  test/   (images/ + labels/)

Running it again on an existing download skips the download and only re-fixes
data.yaml.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "datasets"
ENV_FILE = ROOT / ".env"

WORKSPACE = "naufal-ilmi-efg7v"
PROJECT = "ta_mosaic-microscopic-images"


def load_api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key and ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("ROBOFLOW_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if not key:
        sys.exit(
            "ROBOFLOW_API_KEY tidak ditemukan. Set environment variable atau "
            f"tambahkan baris ROBOFLOW_API_KEY=... ke {ENV_FILE}"
        )
    return key


def fix_data_yaml(dataset_dir: Path) -> None:
    """Rewrite Roboflow's `../train/images` style paths so they resolve from the
    dataset folder itself (Ultralytics/YOLOv7 otherwise look one level too high)."""
    import yaml

    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.exists():
        return
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    data["path"] = dataset_dir.as_posix()
    for key, split in (("train", "train"), ("val", "valid"), ("test", "test")):
        if (dataset_dir / split / "images").exists():
            data[key] = f"{split}/images"
        else:
            data.pop(key, None)
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"data.yaml diperbarui: path={data['path']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--version", type=int, default=3, help="Dataset version (default: 3)")
    parser.add_argument("--format", default="yolov8", help="Export format (default: yolov8)")
    parser.add_argument("--overwrite", action="store_true", help="Re-download even if the folder exists")
    args = parser.parse_args()

    try:
        from roboflow import Roboflow
    except ImportError:
        sys.exit("Package roboflow belum terpasang. Jalankan: uv add roboflow  (atau pip install roboflow)")

    target = DATASETS_DIR / f"{PROJECT}-v{args.version}-{args.format}"
    if target.exists() and any(target.iterdir()) and not args.overwrite:
        print(f"Dataset sudah ada di {target} (pakai --overwrite untuk download ulang).")
        fix_data_yaml(target)
        return

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    rf = Roboflow(api_key=load_api_key())
    project = rf.workspace(WORKSPACE).project(PROJECT)
    version = project.version(args.version)
    dataset = version.download(args.format, location=str(target), overwrite=args.overwrite)

    fix_data_yaml(Path(dataset.location))
    print(f"\nDataset tersimpan di: {dataset.location}")
    for split in ("train", "valid", "test"):
        img_dir = Path(dataset.location) / split / "images"
        if img_dir.exists():
            print(f"  {split:5s}: {sum(1 for _ in img_dir.iterdir())} gambar")


if __name__ == "__main__":
    main()
