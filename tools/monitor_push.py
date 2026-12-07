"""
Visual progress of a running `git push`, read-only (works for a push started without --progress).

A push uploads in two phases:
  1. Git LFS : the pre-push hook (git-lfs) uploads the large files (models/*.pt)
  2. git data: pack-objects -> send-pack -> git-remote-https streams the pack to GitHub

Progress comes from the I/O counters of those processes (psutil):
  - LFS : bytes git-lfs has read from .git/lfs/objects vs the size of the LFS files to send
  - data: bytes send-pack has passed to the HTTPS helper vs the on-disk size of the objects to send
When no push is running it compares the local branch with the remote branch.

    uv run python tools/monitor_push.py              # one snapshot
    uv run python tools/monitor_push.py --watch 2    # refresh every 2 s until the push ends
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
MB = 1024 * 1024


def git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout.strip() if r.returncode == 0 else ""


def _cmd(p: psutil.Process) -> list[str]:
    try:
        return p.cmdline()
    except (psutil.Error, OSError):
        return []


def find_push() -> dict | None:
    """The running push: its target and the git-lfs / send-pack helper processes."""
    procs = {"push": None, "lfs": None, "send": None}
    for p in psutil.process_iter(["name"]):
        name = (p.info["name"] or "").lower()
        if not name.startswith("git"):
            continue
        args = _cmd(p)
        if "git-lfs" in name and "pre-push" in args:
            procs["lfs"] = p
        elif "send-pack" in args:
            procs["send"] = p
        elif "push" in args and procs["push"] is None:
            procs["push"] = (p, args)
    if procs["push"] is None:
        return None
    p, args = procs["push"]
    rest = [a for a in args[args.index("push") + 1:] if not a.startswith("-")]
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    remote = rest[0] if rest else (git("config", f"branch.{branch}.remote") or "origin")
    spec = (rest[1] if len(rest) > 1 else branch).lstrip("+")
    src, dst = spec.split(":", 1) if ":" in spec else (spec, spec)
    return {"pid": p.pid, "remote": remote, "src": src, "dst": dst, "lfs": procs["lfs"], "send": procs["send"]}


def remote_sha(remote: str, branch: str) -> str:
    out = git("ls-remote", remote, f"refs/heads/{branch}")
    return out.split()[0] if out else ""


def lfs_objects(ref: str) -> dict[str, int]:
    """oid -> size of the LFS files in the tree of ref."""
    objs = {}
    for line in git("lfs", "ls-files", "-l", ref).splitlines():
        oid = line.split()[0]
        f = ROOT / ".git" / "lfs" / "objects" / oid[:2] / oid[2:4] / oid
        objs[oid] = f.stat().st_size if f.exists() else 0
    return objs


def totals(info: dict) -> dict:
    """Bytes that this push has to send (on-disk object size and LFS file size)."""
    have = remote_sha(info["remote"], info["dst"])
    known = bool(have) and bool(git("cat-file", "-t", have))
    exclude = ["--not", have] if known else []
    pack = int(git("rev-list", "--objects", "--disk-usage", info["src"], *exclude) or 0)
    lfs = lfs_objects(info["src"])
    if known:
        for oid in lfs_objects(have):
            lfs.pop(oid, None)
    return {"pack": pack, "lfs": sum(lfs.values()), "lfs_files": len(lfs)}


def _io(p, read: bool) -> int:
    try:
        c = p.io_counters()
    except (psutil.Error, OSError, AttributeError):
        return 0
    # Linux: *_chars include pipes; Windows: *_bytes already do (Read/WriteTransferCount)
    if read:
        return getattr(c, "read_chars", c.read_bytes)
    return getattr(c, "write_chars", c.write_bytes)


def bar(frac: float, width: int = 28) -> str:
    n = int(round(max(0.0, min(1.0, frac)) * width))
    return "█" * n + "░" * (width - n)


def fmt_eta(sec: float | None) -> str:
    if sec is None or sec < 0:
        return "-"
    m, s = divmod(int(sec), 60)
    return f"{m}m {s:02d}d" if m else f"{s}d"


def line(label: str, done: int, total: int, extra: str = "") -> str:
    frac = done / total if total else 1.0
    return f"{label:<26}[{bar(frac)}] {100 * min(frac, 1):5.1f}%  {done / MB:7.1f}/{total / MB:.1f} MB  {extra}"


def render_idle() -> str:
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    remote = git("config", f"branch.{branch}.remote") or "origin"
    dst = (git("config", f"branch.{branch}.merge") or f"refs/heads/{branch}").replace("refs/heads/", "")
    url = git("remote", "get-url", remote)
    local, there = git("rev-parse", "HEAD"), remote_sha(remote, dst)
    out = [f"Tujuan : {remote} -> {url} ({dst})"]
    if there and there == local:
        out += [f"{'TOTAL':<26}[{bar(1.0)}] 100.0%  SELESAI",
                f"Tidak ada push berjalan. '{branch}' ({local[:7]}) sudah sama dengan {remote}/{dst} di GitHub."]
    else:
        ahead = git("rev-list", "--count", f"{there}..HEAD") if there and git("cat-file", "-t", there) else "?"
        out += [f"Tidak ada push berjalan. Lokal {local[:7]}, GitHub {there[:7] or '(kosong)'}"
                f" -> {ahead} commit belum ter-push."]
    return "\n".join(out)


def render(info: dict, tot: dict, prev: dict) -> tuple[str, dict]:
    if info["send"] is not None:
        lfs_done, lfs_state = tot["lfs"], "selesai"
        pack_done = min(_io(info["send"], read=False), tot["pack"])
        pack_state = "GitHub sedang memproses..." if pack_done >= tot["pack"] else "mengirim"
    elif info["lfs"] is not None:
        lfs_done, lfs_state = min(_io(info["lfs"], read=True), tot["lfs"]), "mengirim"
        pack_done, pack_state = 0, "menunggu"
    else:
        lfs_done, lfs_state, pack_done, pack_state = 0, "menyiapkan", 0, "menunggu"

    now, done, total = time.time(), lfs_done + pack_done, tot["lfs"] + tot["pack"]
    rate = (done - prev["done"]) / (now - prev["t"]) if prev.get("t") and now > prev["t"] else None
    eta = (total - done) / rate if rate and rate > 0 else None
    speed = f"{rate / MB:.1f} MB/s  sisa ~{fmt_eta(eta)}" if rate else ""
    url = git("remote", "get-url", info["remote"])
    out = [f"Tujuan : {info['remote']} -> {url} ({info['src']} -> {info['dst']})",
           line(f"1. Git LFS ({tot['lfs_files']} file .pt)", lfs_done, tot["lfs"], lfs_state),
           line("2. Data git (pack)", pack_done, tot["pack"], pack_state),
           line("TOTAL", done, total, speed)]
    return "\n".join(out), {"t": now, "done": done}


def main() -> int:
    ap = argparse.ArgumentParser(description="Visual progress of a running git push")
    ap.add_argument("--watch", type=float, default=0, help="refresh every N seconds until the push ends")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    tot, prev, pid = None, {}, None
    while True:
        info = find_push()
        head = f"=== Monitoring push GitHub  |  {time.strftime('%Y-%m-%d %H:%M:%S')} ==="
        if info is None:
            if a.watch:
                os.system("cls" if os.name == "nt" else "clear")
            print(f"{head}\n\n{render_idle()}")
            return 0
        if info["pid"] != pid:  # new push: compute what it has to send once
            pid, tot, prev = info["pid"], totals(info), {}
        text, prev = render(info, tot, prev)
        if a.watch:
            os.system("cls" if os.name == "nt" else "clear")
        print(f"{head}\n\n{text}")
        if not a.watch:
            return 0
        time.sleep(a.watch)


if __name__ == "__main__":
    raise SystemExit(main())
