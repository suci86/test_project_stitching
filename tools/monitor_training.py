"""
Training monitor for the three AFB detectors (YOLO26, YOLOv7, RT-DETR).

Per model: status, epoch progress in %, progress inside the current epoch,
latest and best validation metrics, early-stopping counter, estimated time
left, and whether the detect-then-stitch report is done. Also an overall %
across the whole queue (yolo26 -> yolov7 -> rtdetr) with an ETA.

Sources (read only, safe to run while training):
    runs/train/<name>/results.csv   Ultralytics (YOLO26, RT-DETR)
    runs/train/<name>/results.txt   YOLOv7
    runs/train_all.log              which model is training + live progress bar
    models/best_<model>.json        trained + evaluated
    output_stitching/<model>/.done  stitching report written

    uv run python tools/monitor_training.py              # one snapshot
    uv run python tools/monitor_training.py --watch 60   # refresh every 60 s
    uv run python tools/monitor_training.py --csv        # also write runs/training_status.csv
    uv run python tools/monitor_training.py --plot       # also save runs/training_progress.png
"""
import argparse
import csv
import importlib
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.tbc_detection import common as C  # noqa: E402

ORDER = ["yolo26", "yolov7", "rtdetr"]          # order of tools/train_all_detectors.py
LOG = C.RUNS_DIR / "train_all.log"
STATUS_CSV = C.RUNS_DIR / "training_status.csv"
# minutes per epoch measured in the smoke runs on the RTX 2070 at full clocks,
# used to estimate models that have not started yet
BASE_MIN_PER_EPOCH = {"yolo26": 3.0, "yolov7": 4.0, "rtdetr": 5.6}


def defaults(model: str) -> dict:
    return importlib.import_module(f"src.tbc_detection.detector_{model}").DEFAULTS


def _yaml_value(path: Path, key: str):
    if path.exists():
        m = re.search(rf"^{key}:\s*(\S+)", path.read_text(encoding="utf-8", errors="ignore"), re.M)
        if m:
            return m.group(1)
    return None


def read_history(model: str, run_dir: Path) -> list[dict]:
    """-> [{epoch (1-based), P, R, mAP50, mAP, sec}] for every finished epoch."""
    rows = []
    if model == "yolov7":
        f = run_dir / "results.txt"
        if f.exists():
            for line in f.read_text(errors="ignore").splitlines():
                v = line.split()
                if len(v) >= 12 and "/" in v[0]:
                    rows.append({"epoch": int(v[0].split("/")[0]) + 1, "P": float(v[8]), "R": float(v[9]),
                                 "mAP50": float(v[10]), "mAP": float(v[11]), "sec": None})
        # YOLOv7 has no time column: use the gaps between results.txt writes is not
        # possible after the fact, so durations come from the live progress bar
        return rows
    f = run_dir / "results.csv"
    if not f.exists():
        return rows
    data = list(csv.DictReader(open(f, encoding="utf-8")))
    prev = None
    for r in data:
        r = {k.strip(): v for k, v in r.items()}
        t = float(r["time"])
        sec = t - prev if prev is not None and t > prev else (t if prev is None or t <= prev else None)
        prev = t
        rows.append({"epoch": int(float(r["epoch"])), "P": float(r["metrics/precision(B)"]),
                     "R": float(r["metrics/recall(B)"]), "mAP50": float(r["metrics/mAP50(B)"]),
                     "mAP": float(r["metrics/mAP50-95(B)"]), "sec": sec})
    return rows


def live_progress() -> dict:
    """Which model is training right now and where its progress bar is."""
    if not LOG.exists():
        return {}
    size = LOG.stat().st_size
    with open(LOG, "rb") as f:
        f.seek(max(0, size - 400_000))
        tail = f.read().decode("utf-8", errors="ignore")
    out = {}
    start_re = r"detector_(\w+) (train|eval)"
    starts = re.findall(start_re, tail)
    if not starts and size > 400_000:  # progress bars push the start marker out of the tail
        starts = re.findall(start_re, LOG.read_bytes().decode("utf-8", errors="ignore"))
    if starts:
        out["model"], out["step"] = starts[-1]
    lines = [l for l in re.split(r"[\r\n]", tail) if l.strip()]
    for l in reversed(lines):
        l = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", l)
        m = re.match(r"\s*(\d+)/(\d+)\s+[\d.]+G\b.*?(\d+)%.*?(\d+)/(\d+)", l)
        if m:
            ep, tot, pct = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if out.get("model") == "yolov7":          # YOLOv7 prints 0-based epoch / epochs-1
                ep, tot = ep + 1, tot + 1
            out.update(epoch=ep, total=tot, batch_pct=pct, it=int(m.group(4)), its=int(m.group(5)))
            sp = re.search(r"([\d.]+)(s/it|it/s)", l)
            if sp:
                v = float(sp.group(1))
                out["sec_per_it"] = v if sp.group(2) == "s/it" else 1 / v
            break
    out["finished_queue"] = bool(re.search(r"^Done\.", tail, re.M))
    out["log_age_s"] = time.time() - LOG.stat().st_mtime
    return out


def fmt_dur(sec) -> str:
    if sec is None:
        return "-"
    sec = int(sec)
    h, m = divmod(sec // 60, 60)
    return f"{h}j {m:02d}m" if h else f"{m}m {sec % 60:02d}d"


def bar(frac: float, width: int = 24) -> str:
    n = int(round(max(0.0, min(1.0, frac)) * width))
    return "█" * n + "░" * (width - n)


def snapshot() -> tuple[list[dict], dict]:
    live = live_progress()
    rows = []
    slowdown = None
    for m in ORDER:
        d = defaults(m)
        run_dir = C.RUNS_DIR / "train" / d["name"]
        total = int(_yaml_value(run_dir / "args.yaml", "epochs") or _yaml_value(run_dir / "opt.yaml", "epochs")
                    or d["epochs"])
        patience = int(_yaml_value(run_dir / "args.yaml", "patience") or d.get("patience", 0) or 0)
        hist = read_history(m, run_dir)
        done_ep = hist[-1]["epoch"] if hist else 0
        card = C.load_model_card(m)
        evaluated = C.best_weights_path(m).exists() and "best_conf" in card
        is_live = live.get("model") == m
        if evaluated:
            status = "selesai"
        elif is_live and live.get("step") == "eval":
            status = "evaluasi"
        elif is_live and live.get("log_age_s", 1e9) < 900:
            status = "training"
        elif hist:
            status = "terhenti"
        else:
            status = "menunggu"

        cur_frac = 0.0
        if status == "training" and live.get("epoch") == done_ep + 1:
            cur_frac = live.get("batch_pct", 0) / 100
        epochs_f = min(total, done_ep + cur_frac)
        best = max(hist, key=lambda h: 0.1 * h["mAP50"] + 0.9 * h["mAP"]) if hist else None
        since_best = done_ep - best["epoch"] if best else 0

        secs = [h["sec"] for h in hist[-6:] if h.get("sec")]
        sec_per_epoch = statistics.median(secs) if secs else None
        if sec_per_epoch is None and is_live and live.get("sec_per_it") and live.get("its"):
            sec_per_epoch = live["sec_per_it"] * live["its"] * 1.1   # + validation
        if sec_per_epoch and m in BASE_MIN_PER_EPOCH and status == "training":
            slowdown = sec_per_epoch / (BASE_MIN_PER_EPOCH[m] * 60)

        rows.append({
            "model": m, "status": status, "epoch": done_ep, "total": total,
            "progress_%": 100.0 if evaluated else round(100 * epochs_f / total, 1),
            "epoch_progress_%": round(100 * cur_frac) if status == "training" else "",
            "P": hist[-1]["P"] if hist else None, "R": hist[-1]["R"] if hist else None,
            "mAP50": hist[-1]["mAP50"] if hist else None, "mAP50-95": hist[-1]["mAP"] if hist else None,
            "best_epoch": best["epoch"] if best else None,
            "best_mAP50": best["mAP50"] if best else None, "best_mAP50-95": best["mAP"] if best else None,
            "since_best": since_best, "patience": patience,
            "sec_per_epoch": sec_per_epoch, "remaining_epochs": 0 if evaluated else total - epochs_f,
            "test_f1": card.get("test_f1"), "best_conf": card.get("best_conf"),
            "stitched": (ROOT / "output_stitching" / m / ".done").exists(),
        })

    # time left: measured speed for the live model, smoke-run speed x current slowdown for the rest
    k = slowdown or 1.0
    for r in rows:
        if r["status"] == "selesai":
            r["eta_s"] = 0
            continue
        spe = r["sec_per_epoch"] if r["status"] == "training" and r["sec_per_epoch"] else \
            BASE_MIN_PER_EPOCH[r["model"]] * 60 * k
        r["eta_s"] = r["remaining_epochs"] * spe + 300  # + evaluation
    total_ep = sum(r["total"] for r in rows)
    overall = {
        "progress_%": round(sum(r["progress_%"] * r["total"] for r in rows) / total_ep, 1),
        "eta_s": sum(r["eta_s"] for r in rows), "slowdown": slowdown,
        "live": live,
    }
    return rows, overall


def render(rows, overall) -> str:
    f3 = lambda v: f"{v:.3f}" if isinstance(v, float) else "-"
    out = [f"=== Monitoring training AFB  |  {time.strftime('%Y-%m-%d %H:%M:%S')} ===", ""]
    for r in rows:
        head = f"{r['model'].upper():7} [{bar(r['progress_%'] / 100)}] {r['progress_%']:5.1f}%  " \
               f"epoch {r['epoch']}/{r['total']}  {r['status'].upper()}"
        out.append(head)
        if r["status"] == "training":
            out.append(f"        epoch berjalan: {r['epoch'] + 1} ({r['epoch_progress_%']}%)  | "
                       f"~{fmt_dur(r['sec_per_epoch'])}/epoch | sisa ~{fmt_dur(r['eta_s'])}")
        elif r["status"] in ("menunggu", "terhenti", "evaluasi"):
            out.append(f"        perkiraan durasi: ~{fmt_dur(r['eta_s'])}")
        if r["epoch"]:
            out.append(f"        terakhir : P={f3(r['P'])} R={f3(r['R'])} mAP50={f3(r['mAP50'])} "
                       f"mAP50-95={f3(r['mAP50-95'])}")
            es = f" | early-stop {r['since_best']}/{r['patience']}" if r["patience"] else ""
            out.append(f"        terbaik  : epoch {r['best_epoch']} mAP50={f3(r['best_mAP50'])} "
                       f"mAP50-95={f3(r['best_mAP50-95'])}{es}")
        if r["status"] == "selesai":
            out.append(f"        evaluasi test: F1={r['test_f1']} (conf {r['best_conf']}) | "
                       f"stitching: {'selesai' if r['stitched'] else 'menunggu/berjalan'}")
        out.append("")
    out.append(f"TOTAL   [{bar(overall['progress_%'] / 100)}] {overall['progress_%']:5.1f}%  "
               f"perkiraan sisa ~{fmt_dur(overall['eta_s'])}"
               + (f"  (GPU {overall['slowdown']:.1f}x lebih lambat dari normal)"
                  if overall["slowdown"] and overall["slowdown"] > 1.2 else ""))
    age = overall["live"].get("log_age_s")
    if age is not None and age > 900 and not overall["live"].get("finished_queue"):
        out.append(f"PERINGATAN: log tidak berubah {fmt_dur(age)} - training mungkin berhenti "
                   f"(jalankan runs\\resume_after_restart.cmd)")
    return "\n".join(out)


def plot(out: Path = C.RUNS_DIR / "training_progress.png") -> Path:
    """mAP50 / mAP50-95 / precision / recall per epoch for every model that has started."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"yolo26": "#1f77b4", "yolov7": "#d62728", "rtdetr": "#2ca02c"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for m in ORDER:
        hist = read_history(m, C.RUNS_DIR / "train" / defaults(m)["name"])
        if not hist:
            continue
        ep = [h["epoch"] for h in hist]
        for ax, key, title in zip(axes.flat, ["mAP50", "mAP", "P", "R"],
                                  ["mAP50", "mAP50-95", "Precision", "Recall"]):
            ax.plot(ep, [h[key] for h in hist], label=m, color=colors[m], lw=1.6)
            ax.set_title(title); ax.grid(alpha=0.3); ax.set_ylim(0, 1)
    for ax in axes[1]:
        ax.set_xlabel("epoch")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle(f"Validasi per epoch  ({time.strftime('%Y-%m-%d %H:%M')})")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def write_csv(rows):
    keys = ["model", "status", "epoch", "total", "progress_%", "epoch_progress_%", "P", "R", "mAP50",
            "mAP50-95", "best_epoch", "best_mAP50", "best_mAP50-95", "since_best", "patience",
            "sec_per_epoch", "eta_s", "test_f1", "best_conf", "stitched"]
    with open(STATUS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["time"] + keys)
        w.writeheader()
        for r in rows:
            w.writerow({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **{k: r.get(k) for k in keys}})


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--watch", type=int, default=0, help="refresh every N seconds (Ctrl+C to stop)")
    p.add_argument("--csv", action="store_true", help=f"also write {STATUS_CSV.relative_to(ROOT)}")
    p.add_argument("--plot", action="store_true", help="also save runs/training_progress.png")
    a = p.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    while True:
        rows, overall = snapshot()
        if a.watch:
            os.system("cls" if os.name == "nt" else "clear")
        print(render(rows, overall), flush=True)
        if a.csv:
            write_csv(rows)
        if a.plot:
            print(f"grafik -> {plot().relative_to(ROOT)}")
        if not a.watch:
            return 0
        time.sleep(a.watch)


if __name__ == "__main__":
    raise SystemExit(main())
