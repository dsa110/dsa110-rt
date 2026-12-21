"""h23 puller for the HI-zoom files (systemd --user unit dsart_hizoom_pull.service).

Every --interval-s (60 s):
  1. rsync the CLOSED files (`*.h5`; the writer's `.h5.part` never matches) from n10.pro.pvt:/home/ubuntu/data/hizoom/
     with --remove-source-files into H23_DATA_DIR/.landing/ (rsync writes a temporary and renames, so whatever is in
     .landing is complete), then move each into H23_DATA_DIR/<YYYY-MM-DD>/ by the UTC date in its name.
     Rate-capped at --bwlimit-kbps (default 50 MB/s; n10's 10.41 NIC also carries its corner-turn TX, and the
     product only averages ~3 MB/s). rc 23 "No such file or directory" = the writer never created the node dir: benign.
     If the node name does not resolve (MaaS DNS records vanish after reboots), retry on --fallback-host.
     An unreachable node is logged (rate-limited) and retried next cycle; it never stops the loop.
  2. Rolling window: delete date dirs whose whole day is older than KEEP_DAYS; then, while the file system has
     less than --min-free-tb free, delete files oldest-first (never the newest file).
  3. If new files arrived: write H23_DATA_DIR/latest_spectrum.json (atomic) from the LAST integration of the newest
     file (dsart.hizoom.spectrum).
  4. Write H23_DATA_DIR/pull_status.json (atomic): last attempt / success, rc, counts, free space, newest file.

Runs in the h23 casa38 env (numpy + h5py + astropy; dsart_h23 has no h5py). python 3.8 compatible.

usage: python -m dsart.hizoom.pull [--once] [--dest DIR] [--host n10.pro.pvt] [--interval-s 60]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from dsart.hizoom import constants as C

LOG = logging.getLogger("dsart.hizoom.pull")
SSH = "ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15"
NAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})_sb\d{2}_hizoom(?:_\d+)?\.h5$")
DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


#: default rsync rate cap: n10's 10.41 NIC also carries its corner-turn TX; the product averages ~3 MB/s
BWLIMIT_KBPS = 50000


def rsync_cmd(host: str, remote_dir: str, landing: Path, bwlimit_kbps: int = BWLIMIT_KBPS) -> List[str]:
    cmd = ["rsync", "-a", "--remove-source-files", "--timeout=120", "-e", SSH]
    if bwlimit_kbps and bwlimit_kbps > 0:
        cmd.append("--bwlimit=%d" % int(bwlimit_kbps))
    return cmd + ["--include=*.h5", "--exclude=*", "%s:%s/" % (host, remote_dir.rstrip("/")), str(landing) + "/"]


def run_rsync(host: str, remote_dir: str, landing: Path, timeout_s: float = 900.0, runner=subprocess.run,
              bwlimit_kbps: int = BWLIMIT_KBPS) -> tuple:
    """(rc, stderr tail). rc -1 = local timeout."""
    try:
        p = runner(rsync_cmd(host, remote_dir, landing, bwlimit_kbps), capture_output=True, text=True,
                   timeout=timeout_s)
        return p.returncode, (p.stderr or "").strip()[-400:]
    except subprocess.TimeoutExpired:
        return -1, "timeout after %.0f s" % timeout_s
    except OSError as exc:
        return -2, str(exc)


def file_date(name: str) -> Optional[str]:
    m = NAME_RE.match(name)
    return m.group(1) if m else None


def file_landed(landing: Path, dest: Path) -> List[Path]:
    """Move complete files from .landing into <dest>/<date>/; returns their new paths (name-sorted)."""
    moved = []
    for p in sorted(landing.iterdir()):
        if not p.is_file() or p.name.startswith("."):          # rsync temporaries are dot-files: leave them
            continue
        d = file_date(p.name)
        if d is None:
            d = dt.datetime.utcfromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d")
            LOG.warning("unexpected file name %s: filed under %s by mtime", p.name, d)
        (dest / d).mkdir(parents=True, exist_ok=True)
        target = dest / d / p.name
        os.replace(p, target)
        moved.append(target)
    return sorted(moved, key=lambda q: q.name)


def all_files(dest: Path) -> List[Path]:
    """Every pulled .h5 under the date dirs, oldest first (names start with the UTC time)."""
    out = []
    for d in dest.iterdir():
        if d.is_dir() and DATE_DIR_RE.match(d.name):
            out.extend(p for p in d.glob("*.h5") if p.is_file())
    return sorted(out, key=lambda q: q.name)


def sweep(dest: Path, keep_days: float, min_free_bytes: int, now: Optional[dt.datetime] = None,
          free_fn=None) -> dict:
    """Rolling window. A date dir D is deleted once all of it is older than keep_days (D + 1 d + keep_days <= now).
    Then delete files oldest-first while free < min_free_bytes, always keeping the newest file."""
    now = now or dt.datetime.utcnow()
    free_fn = free_fn or (lambda p: shutil.disk_usage(str(p)).free)
    res = {"dirs_deleted": [], "files_deleted_for_space": 0}
    for d in sorted(dest.iterdir()):
        if not (d.is_dir() and DATE_DIR_RE.match(d.name)):
            continue
        try:
            day = dt.datetime.strptime(d.name, "%Y-%m-%d")
        except ValueError:
            continue
        if day + dt.timedelta(days=1 + keep_days) <= now:
            shutil.rmtree(d, ignore_errors=True)
            res["dirs_deleted"].append(d.name)
            LOG.info("rolling window: deleted %s (older than %g days)", d.name, keep_days)
    files = all_files(dest)
    while len(files) > 1 and free_fn(dest) < min_free_bytes:
        p = files.pop(0)
        try:
            p.unlink()
            res["files_deleted_for_space"] += 1
            LOG.warning("free space below %.1f TB: deleted %s", min_free_bytes / 1e12, p.name)
        except OSError as exc:
            LOG.error("could not delete %s: %s", p, exc)
            break
    for d in dest.iterdir():                                   # drop emptied date dirs
        if d.is_dir() and DATE_DIR_RE.match(d.name):
            try:
                d.rmdir()
            except OSError:
                pass
    return res


def write_json_atomic(obj, path: Path) -> None:
    tmp = path.with_name(".%s.tmp%d" % (path.name, os.getpid()))
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


class Puller:
    def __init__(self, dest: str, host: str = C.HIZOOM_NODE, remote_dir: str = C.NODE_DATA_DIR,
                 fallback_host: Optional[str] = "10.41.0.211", keep_days: float = C.KEEP_DAYS,
                 min_free_bytes: int = C.MIN_FREE_BYTES_H23, spectrum: bool = True, rsync=run_rsync,
                 spectrum_fn=None) -> None:
        self.dest = Path(dest)
        self.landing = self.dest / ".landing"
        self.host = host
        self.remote_dir = remote_dir
        self.fallback_host = fallback_host
        self.keep_days = keep_days
        self.min_free_bytes = min_free_bytes
        self.spectrum = spectrum
        self.rsync = rsync
        self.spectrum_fn = spectrum_fn
        self.stop = False
        self.status = {"host": host, "remote_dir": remote_dir, "dest": str(dest), "n_pulled_total": 0,
                       "last_attempt_utc": None, "last_ok_utc": None, "last_rc": None, "last_err": "",
                       "consecutive_failures": 0, "newest_file": None, "spectrum_file": None,
                       "spectrum_utc": None, "spectrum_error": None, "free_bytes": None}
        self._last_fail_log = 0.0

    def cycle(self) -> dict:
        now = dt.datetime.utcnow()
        self.dest.mkdir(parents=True, exist_ok=True)
        self.landing.mkdir(exist_ok=True)
        st = self.status
        st["last_attempt_utc"] = now.strftime("%Y-%m-%dT%H:%M:%S")
        rc, err = self.rsync(self.host, self.remote_dir, self.landing)
        used = self.host
        if rc != 0 and self.fallback_host and ("resolve" in err or "Name or service" in err):
            rc, err = self.rsync(self.fallback_host, self.remote_dir, self.landing)
            used = self.fallback_host
        moved = file_landed(self.landing, self.dest)      # also files a previous cycle left half-moved
        st["last_rc"], st["last_err"], st["last_host"] = rc, err, used
        # rc 23 + "No such file or directory": the writer has not created the node dir yet (never ran): benign
        st["remote_dir_missing"] = rc == 23 and "No such file or directory" in err
        if rc == 0 or st["remote_dir_missing"]:
            st["last_ok_utc"] = st["last_attempt_utc"]
            if st["consecutive_failures"]:
                LOG.info("%s reachable again after %d failed cycles", used, st["consecutive_failures"])
            st["consecutive_failures"] = 0
        else:
            st["consecutive_failures"] += 1
            t = time.monotonic()
            if st["consecutive_failures"] == 1 or t - self._last_fail_log > 600:
                self._last_fail_log = t
                LOG.warning("rsync from %s failed rc=%s (%d in a row): %s", used, rc, st["consecutive_failures"],
                            " | ".join(err.splitlines()[:2]) if err else "")
        if moved:
            st["n_pulled_total"] += len(moved)
            LOG.info("pulled %d file(s): %s", len(moved), ", ".join(p.name for p in moved))
        try:
            sw = sweep(self.dest, self.keep_days, self.min_free_bytes)
            st["last_sweep"] = sw
        except Exception as exc:                                  # noqa: BLE001
            LOG.exception("sweep failed: %s", exc)
        files = all_files(self.dest)
        st["newest_file"] = str(files[-1]) if files else None
        st["n_files"] = len(files)
        st["bytes_total"] = int(sum(p.stat().st_size for p in files)) if files else 0
        try:
            st["free_bytes"] = int(shutil.disk_usage(str(self.dest)).free)
        except OSError:
            pass
        if self.spectrum and files and (moved or st["spectrum_file"] != str(files[-1])):
            self.make_spectrum(files[-1])
        write_json_atomic(st, self.dest / "pull_status.json")
        return st

    def make_spectrum(self, path: Path) -> None:
        st = self.status
        try:
            if self.spectrum_fn is None:
                from dsart.hizoom.spectrum import compute_spectrum  # noqa: WPS433 - heavy (astropy, h5py)
                self.spectrum_fn = compute_spectrum
            spec = self.spectrum_fn(path)
            spec["path"] = str(path)
            write_json_atomic(spec, self.dest / "latest_spectrum.json")
            st["spectrum_file"], st["spectrum_utc"], st["spectrum_error"] = str(path), spec.get("utc"), None
            LOG.info("latest_spectrum.json <- %s int %s (%s, %s inputs)", path.name, spec.get("integration"),
                     spec.get("utc"), spec.get("n_inputs"))
        except Exception as exc:                                  # noqa: BLE001
            st["spectrum_file"] = str(path)                       # do not retry the same bad file every cycle
            st["spectrum_error"] = "%s: %s" % (type(exc).__name__, exc)
            LOG.exception("spectrum from %s failed", path)

    def run(self, interval_s: float = 60.0, once: bool = False) -> int:
        LOG.info("hizoom puller: %s:%s -> %s every %.0f s (keep %g d, min free %.1f TB)", self.host,
                 self.remote_dir, self.dest, interval_s, self.keep_days, self.min_free_bytes / 1e12)
        while not self.stop:
            t0 = time.monotonic()
            try:
                self.cycle()
            except Exception:                                     # noqa: BLE001 - never die on one bad cycle
                LOG.exception("cycle failed")
            if once:
                break
            while not self.stop and time.monotonic() - t0 < interval_s:
                time.sleep(1.0)
        return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="pull HI-zoom files from n10 to h23 (rolling window)")
    ap.add_argument("--dest", default=C.H23_DATA_DIR)
    ap.add_argument("--host", default=C.HIZOOM_NODE)
    ap.add_argument("--fallback-host", default="10.41.0.211", help="used when --host does not resolve; '' = none")
    ap.add_argument("--remote-dir", default=C.NODE_DATA_DIR)
    ap.add_argument("--interval-s", type=float, default=60.0)
    ap.add_argument("--keep-days", type=float, default=C.KEEP_DAYS)
    ap.add_argument("--min-free-tb", type=float, default=C.MIN_FREE_BYTES_H23 / 1e12)
    ap.add_argument("--bwlimit-kbps", type=int, default=BWLIMIT_KBPS, help="rsync --bwlimit (KB/s); 0 = none")
    ap.add_argument("--no-spectrum", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--log-level", default="INFO")
    a = ap.parse_args(argv)
    logging.basicConfig(stream=sys.stdout, level=getattr(logging, a.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s hizoom_pull %(message)s")
    p = Puller(a.dest, host=a.host, remote_dir=a.remote_dir, fallback_host=a.fallback_host or None,
               keep_days=a.keep_days, min_free_bytes=int(a.min_free_tb * 1e12), spectrum=not a.no_spectrum,
               rsync=lambda h, r, ld: run_rsync(h, r, ld, bwlimit_kbps=a.bwlimit_kbps))

    def _stop(*_x):
        p.stop = True
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    return p.run(a.interval_s, once=a.once)


if __name__ == "__main__":
    sys.exit(main())
