"""h20 puller for the corr nodes' cross-hand files (Stokes V search, 2026-12-12).

Each corr node's second fringestopper (tools/ops/meridian_fringestop_rt.py --xpol) writes
/home/ubuntu/data/xpol/<UTC>_sbNN_xy.hdf5 (XY, YX; written as *_incomplete.hdf5 and renamed when complete, and
never announced on /cmd/cal, so nothing else moves them). This service, on h20, every xpull.poll_s:

  * rsyncs the COMPLETE files (`*_xy.hdf5`, never `*_incomplete*`) from every node in xpull.nodes over the 10.41
    corr network with --remove-source-files into <xpol_dir>/.landing/<node>/ (rsync writes temporaries and renames,
    so a file in .landing is whole), then renames each into <xpol_dir>/<YYYY-MM-DD>/ (date from the file name);
  * deletes files older than stokes_v.xpol_keep_hours (by the UTC in the name) - a rolling buffer; anything that
    must outlive it (V candidates, X-Y phase inputs) is hard-linked elsewhere first;
  * writes <xpol_dir>/xpull_state.json (per node: last ok, files, bytes, last error).

    python -m dsart.slowtrans.xpull [--once]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from dsart.slowtrans.common import load_config

NAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})_sb(\d{2})_xy\.hdf5$")
SSH = "ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15"


def log(msg: str) -> None:
    print(f"{dt.datetime.utcnow():%Y-%m-%dT%H:%M:%S} [xpull] {msg}", flush=True)


def name_time(name: str) -> dt.datetime | None:
    m = NAME_RE.match(name)
    if not m:
        return None
    return dt.datetime.strptime(f"{m.group(1)}T{m.group(2)}", "%Y-%m-%dT%H:%M:%S")


def rsync_cmd(node: str, remote_dir: str, landing: str) -> list[str]:
    return ["rsync", "-a", "--remove-source-files", "--timeout=120", "-e", SSH,
            "--include=*_xy.hdf5", "--exclude=*_incomplete*", "--exclude=*",
            f"ubuntu@{node}:{remote_dir.rstrip('/')}/", landing.rstrip("/") + "/"]


def pull_node(node: str, remote_dir: str, landing: str, timeout_s: float = 300.0) -> dict:
    os.makedirs(landing, exist_ok=True)
    t0 = time.time()
    try:
        p = subprocess.run(rsync_cmd(node, remote_dir, landing), capture_output=True, text=True, timeout=timeout_s)
        rc, err = p.returncode, (p.stderr or "").strip()
    except subprocess.TimeoutExpired:
        rc, err = -1, f"timeout after {timeout_s:.0f} s"
    # rc 23 with 'No such file or directory' = the node has no xpol dir yet (feature off there): not an error
    missing = rc == 23 and "No such file or directory" in err
    return dict(node=node, rc=rc, ok=(rc == 0 or missing), missing_dir=missing,
                err=None if rc == 0 or missing else err[-300:], seconds=round(time.time() - t0, 1))


def file_landed(landing_root: str, xpol_dir: str) -> tuple[int, int]:
    """Move complete files from .landing/<node>/ into <date>/; returns (n_files, n_bytes)."""
    n = b = 0
    if not os.path.isdir(landing_root):
        return 0, 0
    for node in os.listdir(landing_root):
        d = os.path.join(landing_root, node)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            t = name_time(f)
            if t is None:               # rsync temporaries (.name.XXXXXX) or strays: leave
                continue
            dst_dir = os.path.join(xpol_dir, t.strftime("%Y-%m-%d"))
            os.makedirs(dst_dir, exist_ok=True)
            src = os.path.join(d, f)
            b += os.path.getsize(src)
            os.replace(src, os.path.join(dst_dir, f))
            n += 1
    return n, b


def sweep(xpol_dir: str, keep_hours: float, now: dt.datetime | None = None) -> int:
    """Delete <date>/*_xy.hdf5 older than keep_hours (by the name's UTC); drop empty date dirs."""
    now = now or dt.datetime.utcnow()
    cut = now - dt.timedelta(hours=float(keep_hours))
    n = 0
    for dd in sorted(os.listdir(xpol_dir)) if os.path.isdir(xpol_dir) else []:
        p = os.path.join(xpol_dir, dd)
        if not (os.path.isdir(p) and re.match(r"^\d{4}-\d{2}-\d{2}$", dd)):
            continue
        for f in os.listdir(p):
            t = name_time(f)
            if t is not None and t < cut:
                os.unlink(os.path.join(p, f))
                n += 1
        if not os.listdir(p):
            os.rmdir(p)
    return n


def write_state(path: str, state: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def run(cfg: dict, once: bool = False) -> None:
    xc, vc = cfg["xpull"], cfg["stokes_v"]
    xpol_dir = vc["xpol_dir"]
    landing_root = os.path.join(xpol_dir, ".landing")
    os.makedirs(landing_root, exist_ok=True)
    state_path = os.path.join(xpol_dir, "xpull_state.json")
    state = {"nodes": {}}
    if os.path.exists(state_path):
        try:
            with open(state_path) as f:
                state = json.load(f)
        except ValueError:
            pass
    nodes = [str(n) for n in xc["nodes"]]
    log(f"start: {len(nodes)} nodes, {xc['remote_dir']} -> {xpol_dir}, keep {vc['xpol_keep_hours']} h")
    last_sweep = 0.0
    while True:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=8) as ex:
            res = list(ex.map(lambda n: pull_node(n, xc["remote_dir"], os.path.join(landing_root, n)), nodes))
        n, b = file_landed(landing_root, xpol_dir)
        now = dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")
        for r in res:
            s = state["nodes"].setdefault(r["node"], {})
            s.update(last_try=now, rc=r["rc"], missing_dir=r["missing_dir"], seconds=r["seconds"])
            if r["ok"]:
                s["last_ok"] = now
            else:
                s["last_error"] = f"{now} {r['err']}"
                log(f"{r['node']}: rsync rc={r['rc']}: {r['err']}")
        state.update(updated=now, last_files=n, last_bytes=b,
                     total_files=int(state.get("total_files", 0)) + n, total_bytes=int(state.get("total_bytes", 0)) + b)
        if n:
            log(f"pulled {n} files ({b / 1e9:.2f} GB)")
        if time.time() - last_sweep > 600:
            k = sweep(xpol_dir, float(vc["xpol_keep_hours"]))
            last_sweep = time.time()
            state["last_sweep"] = dict(utc=now, deleted=k)
            if k:
                log(f"sweep: deleted {k} files older than {vc['xpol_keep_hours']} h")
        write_state(state_path, state)
        if once:
            return
        time.sleep(max(1.0, float(xc.get("poll_s", 30)) - (time.time() - t0)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--once", action="store_true", help="one pull + sweep, then exit")
    a = ap.parse_args(argv)
    run(load_config(), once=a.once)
    return 0


if __name__ == "__main__":
    sys.exit(main())
