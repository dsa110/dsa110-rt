"""h23 feeder / controller of the slow-transient search (systemd --user dsart_slowtrans_feeder.service).

Every ``feeder.poll_s``:

1. control   ``db.pipeline_state``: MANUAL Start/Stop from the web page. ``stopped`` -> nothing new is sent (queued
             chunks become ``stopped``); bundles already on h20 are still pulled back and ingested.
             ``running`` (since = Start) -> chunks with stamp >= since - ``backfill_minutes`` are decided, in order.
2. discover  ``common.list_chunks(corr_dir)`` (READ-ONLY; rsync '.x.XXXXXX' temporaries never match). A chunk is
             complete with 16 sub-bands, or with >= ``min_subbands`` after ``complete_wait_s`` (fewer ->
             ``incomplete``); its newest file must be older than ``min_file_age_s``.
3. checks    pointing Dec from Header/extra_keywords/phase_center_dec; Sun < ``search.sun_avoid_deg`` from the
             meridian at the chunk mid-time -> ``skipped_sun``; slews (etcd /mon/array/dec time within
             [start-10 min, end], |header Dec - etcd Dec| > 0.3 deg, a /cmd/cal/skip window overlapping the chunk,
             or a Dec change vs the previous chunk > ``pointing_settle_tol_deg``) -> ``skipped_slew``.
             etcd is read-only and optional (unreachable -> proceed, noted in the heartbeat).
4. cal       ``calsel.CalSelector.choose(dec)`` (newest GOOD bcal of the SEFD-monitoring set; fallback any
             calibrator, flagged). The bcal dir is rsynced to h20 cal/<name>/ before a job references it.
5. template  ``template.signature(files)``; a 16-sb chunk needs the exact template, a partial chunk a COMPATIBLE
             16-sb one (same ants / nbl_cross / ntimes, channels a subset; the writer flags absent sub-bands).
             Missing on h20 -> push from h23; missing on h23 -> build in a SUBPROCESS (one at a time, ~10 min)
             from a complete chunk. Chunks wait as ``queued``; older than ``max_wait_minutes`` -> ``skipped_lag``.
6. send      rsync files -> h20 incoming/<key>.partial/, ``mv -T`` to incoming/<key>/, job.json via temp+rename.
             Back-pressure: h20 jobs not yet DONE + ready chunks > ``max_queue`` -> the OLDEST ready ones are
             dropped (``skipped_lag``). Every ``injection.every_n_chunks``-th sent chunk carries an injection.
7. pull back h20 out/<date>/<key>/ with DONE -> h23 products/<date>/<key>/ -> ``db.ingest_bundle`` once
             (marker ``.ingested``); heartbeat ``db.set_control(con, 'feeder', {...})`` for the web page.

Stokes V (``stokes_v.enabled``, 2026-12-12; plan scratch/slowtrans/stokesv/STOKES_V_PLAN.md v2): after job.json of a
sent chunk, a second ssh writes incoming/<key>/job_v.json (= job.json + "stokes": "V", temp + rename) for the h20 V
workers, and the feeder records the V chunk in the DB table ``vchunk`` (status ``sent``). A failure there never fails
the I send (``vchunk.status = failed_send``). Chunks that are not sent (A-team, Sun, slew, lag ...) get no V job either.
The V worker's bundle out/<date>/<key>_V/ (DONE last, chunk.json "stokes": "V") is pulled to products/<date>/<key>_V/
and ingested like an I bundle into vchunk + V events / candidates, whether it arrives before or after the I bundle.
Disabled: nothing V is sent; V bundles of jobs sent earlier are still pulled and ingested.

Never crashes the loop (errors -> log + ``last_error``); the DB is the state, so restarts are idempotent.
Writes only: the slowtrans DB, h23 slowtrans dirs (templates, products, logs) and h20:/dataz/slowtrans.

    python -m dsart.slowtrans.feeder                       # the service loop
    python -m dsart.slowtrans.feeder --once --dry-run      # decisions for the last 30 min, nothing written/sent
    python -m dsart.slowtrans.feeder --send-one 2026-12-07T06:01:52 [--inject] [--wait-min 25]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import common, db
from .common import CHUNK_S, TINT_S, UTC, parse_utc, stamp_iso, stamp_key

LOG = logging.getLogger("slowtrans.feeder")
VERSION = "feeder 2026-12-12"

FINAL = {"sent", "done", "failed", "failed_send", "skipped_sun", "skipped_ateam", "skipped_slew", "skipped_lag", "incomplete"}
SENT_LIKE = ("sent", "done", "failed")
VPRUNE_EVERY_S = 3600.0          # V product retention sweep cadence (h23)
V_SUFFIX = "_V"                 # V bundle / job naming: out/<date>/<key>_V/, incoming/<key>/job_v.json
JD_MJD = 2400000.5
MJD_UNIX0 = 40587.0
SLEW_DEC_TOL_DEG = 0.3        # header Dec vs etcd /mon/array/dec
SLEW_PRE_S = 600.0            # a Dec change this long before the chunk start still counts as a slew
SEND_ATTEMPTS = 3
INGEST_PER_POLL = 12
TEMPLATE_RETRY_S = 1800.0
MAX_LOOKBACK_S = 6 * 3600.0
TEMPLATE_TIMEOUT_S = 2700.0     # a dsacalib template build takes ~10 min


def _utc(ts: float | None = None) -> str:
    return _dt.datetime.fromtimestamp(time.time() if ts is None else ts, UTC).strftime("%Y-%m-%dT%H:%M:%S")


def unix_to_mjd(ts: float) -> float:
    return ts / 86400.0 + MJD_UNIX0


def mjd_to_unix(mjd: float) -> float:
    return (mjd - MJD_UNIX0) * 86400.0


def stamp_unix(stamp: str) -> float:
    return parse_utc(stamp).timestamp()


# ----------------------------------------------------------------------------------------------- chunk helpers
def read_header(path: str) -> dict:
    """Pointing Dec (deg, snapped to 0.25 deg by the writer) and time range (MJD) of one sub-band file."""
    import h5py
    with h5py.File(path, "r") as h:
        H = h["Header"]
        dec = float(H["extra_keywords"]["phase_center_dec"][()])
        t = np.unique(H["time_array"][()])
        nt = int(H["Ntimes"][()])
        tint = float(np.median(H["integration_time"][()])) if "integration_time" in H else TINT_S
    t0 = float(t[0]) - JD_MJD - 0.5 * tint / 86400.0
    t1 = float(t[-1]) - JD_MJD + 0.5 * tint / 86400.0
    return dict(dec_deg=math.degrees(dec), mjd_start=t0, mjd_end=t1, mjd_mid=0.5 * (t0 + t1), ntimes=nt, tint_s=tint)


def template_compatible(tsd: dict, csd: dict) -> bool:
    """A (16-sb) template signature dict serves a chunk signature dict: same antennas, baselines and Ntimes, and the
    chunk's channels lie within the template's (absent sub-bands are flagged by the h20 writer)."""
    try:
        return (list(tsd["ants"]) == list(csd["ants"]) and int(tsd["nbl_cross"]) == int(csd["nbl_cross"])
                and int(tsd["ntimes"]) == int(csd["ntimes"]) and int(csd["nchan"]) <= int(tsd["nchan"])
                and int(csd["f_khz_min"]) >= int(tsd["f_khz_min"]) and int(csd["f_khz_max"]) <= int(tsd["f_khz_max"]))
    except (KeyError, TypeError, ValueError):
        return False


def chunk_complete(n_sb: int, newest_age_s: float, waited_s: float, fcfg: dict, force: bool = False):
    """-> ('wait'|'ok'|'incomplete', detail). Pure; see module doc step 2."""
    nsb = 16
    if newest_age_s < float(fcfg.get("min_file_age_s", 60)):
        return "wait", f"{n_sb}/{nsb} sub-bands, newest file {newest_age_s:.0f} s old"
    if n_sb >= nsb:
        return "ok", ""
    if waited_s < float(fcfg.get("complete_wait_s", 240)) and not force:
        return "wait", f"{n_sb}/{nsb} sub-bands, waiting {waited_s:.0f} s"
    if n_sb < int(fcfg.get("min_subbands", 12)):
        return "incomplete", f"only {n_sb}/{nsb} sub-bands after {waited_s:.0f} s"
    return "ok", f"{n_sb}/{nsb} sub-bands"


def active_campaign(icfg: dict, stamp) -> dict | None:
    """injection.campaign when the chunk `stamp` (UTC) lies in [start_utc, until_utc), else None. User request
    2026-12-09: a 48-h completeness campaign (an injection in every chunk, widths cycled, flux log-uniform)."""
    c = (icfg or {}).get("campaign") or {}
    if not c or not c.get("enabled", True) or not c.get("until_utc") or stamp is None:
        return None
    try:
        t = parse_utc(str(stamp))
        if c.get("start_utc") and t < parse_utc(str(c["start_utc"])):
            return None
        return c if t < parse_utc(str(c["until_utc"])) else None
    except ValueError:
        return None


def make_injection(key: str, ra0: float, dec0: float, ntimes: int, icfg: dict, rng=None,
                   fwhm_deg: float = 3.4) -> dict:
    """Random injection spec: position uniform in area within r_max_deg of the phase centre (J2000 deg),
    s_true_mjy and nint uniform in the configured ranges, t0 so that [t0, t0+nint) fits in the chunk.
    During an injection campaign (active_campaign(key)): nint drawn from campaign.nint (a list of widths), and the
    BEAM-ATTENUATED flux s_pb = s_true x pb(r) log-uniform in campaign.s_pb_mjy (so every radius samples the
    detection threshold equally); s_true = s_pb / pb(r) (common.pb_gauss at 1405 MHz, the detect convention).
    campaign.s_true_min_mjy (user decision 2026-12-09): keep s_true >= this, clear of search.min_true_mjy, so every
    injection measures the S/N-limited completeness: s_pb is drawn first (lower bound raised to s_true_min x
    pb(r_max) if needed) and r uniform in area over the radii where pb(r) <= s_pb / s_true_min."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from .common import pb_gauss
    rng = rng or np.random.default_rng()
    camp = active_campaign(icfg, key)
    if camp:
        rmax = float(camp.get("r_max_deg", icfg.get("r_max_deg", 2.5)))
        nint = min(int(rng.choice([int(x) for x in camp["nint"]])), ntimes)
        t0 = int(rng.integers(0, ntimes - nint + 1))
        lo, hi = (float(x) for x in camp["s_pb_mjy"])
        smin = float(camp.get("s_true_min_mjy") or 0.0)
        if smin > 0:
            lo = min(max(lo, smin * float(pb_gauss(rmax, 1.405e9, fwhm_deg)) * 1.001), hi)
        s_pb = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        rmin = 0.0
        if smin > 0 and s_pb < smin:         # pb(r) <= s_pb / smin  <=>  r >= fwhm sqrt(ln(smin/s_pb) / (4 ln 2))
            rmin = min(fwhm_deg * math.sqrt(math.log(smin / s_pb) / (4.0 * math.log(2.0))), rmax)
        r = math.sqrt(rmin ** 2 + (rmax ** 2 - rmin ** 2) * rng.uniform())
        pa = rng.uniform(0.0, 360.0)
        c = SkyCoord(ra0 * u.deg, dec0 * u.deg).directional_offset_by(pa * u.deg, r * u.deg)
        pb = float(pb_gauss(r, 1.405e9, fwhm_deg))
        return {"id": f"inj_{key}", "ra": round(float(c.ra.deg), 5), "dec": round(float(c.dec.deg), 5),
                "s_true_mjy": round(s_pb / pb, 2), "t0": t0, "nint": nint, "r_deg": round(r, 3),
                "s_pb_mjy": round(s_pb, 2), "pb": round(pb, 4), "campaign": str(camp.get("name", "campaign"))}
    r = float(icfg.get("r_max_deg", 2.5)) * math.sqrt(rng.uniform())
    pa = rng.uniform(0.0, 360.0)
    c = SkyCoord(ra0 * u.deg, dec0 * u.deg).directional_offset_by(pa * u.deg, r * u.deg)
    s_lo, s_hi = icfg.get("s_true_mjy", [20, 100])
    n_lo, n_hi = icfg.get("nint", [1, 12])
    nint = int(rng.integers(int(n_lo), min(int(n_hi), ntimes) + 1))
    t0 = int(rng.integers(0, ntimes - nint + 1))
    return {"id": f"inj_{key}", "ra": round(float(c.ra.deg), 5), "dec": round(float(c.dec.deg), 5),
            "s_true_mjy": round(float(rng.uniform(float(s_lo), float(s_hi))), 1), "t0": t0, "nint": nint,
            "r_deg": round(r, 3)}


def build_job(d: dict, cfg: dict, prev_stamp, injection, queued_utc: str | None = None) -> dict:
    """job.json for a ready decision dict (contract: docs/slowtrans/DESIGN.md §h20 inputs)."""
    return {
        "stamp": d["stamp"], "key": d["key"], "files": [os.path.basename(f) for f in d["files"]],
        "n_subbands": len(d["files"]), "bcal": d["bcal"], "bcal_dec_deg": d["bcal_dec"],
        "template_sig": d["template_sig"], "dec_pointing_deg": d["dec_pointing"], "sun_sep_deg": d["sun_sep_deg"],
        "prev_stamp": prev_stamp, "injection": injection, "config_hash": cfg.get("_hash"),
        "queued_utc": queued_utc or _utc(),
        # extras (not required by the worker)
        "mjd_start": d.get("mjd_start"), "mjd_end": d.get("mjd_end"), "bcal_fallback": bool(d.get("bcal_fallback")),
        "feeder_version": VERSION,
    }


JOB_KEYS = ("stamp", "key", "files", "n_subbands", "bcal", "bcal_dec_deg", "template_sig", "dec_pointing_deg",
            "sun_sep_deg", "prev_stamp", "injection", "config_hash", "queued_utc")


# ----------------------------------------------------------------------------------------------- h20
class H20:
    """ssh / rsync to the h20 worker host. No ssh ControlMaster: a persisting master would hold the captured pipes."""

    def __init__(self, cfg: dict):
        h = cfg["h20"]
        self.host = h["host"]
        self.p = {k: h[k] for k in ("root", "incoming", "out", "templates", "cal", "state")}
        self.opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
                     "-o", "ControlPath=none"]

    def ssh(self, script: str, input: str | None = None, timeout: float = 120, check: bool = True):
        p = subprocess.run(["ssh"] + self.opts + [self.host, script], input=input, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, universal_newlines=True, timeout=timeout)
        if check and p.returncode != 0:
            raise RuntimeError(f"ssh {self.host} rc={p.returncode}: {(p.stderr or '').strip()[-400:]}")
        return p

    def rsync(self, srcs, dest: str, timeout: float = 1800):
        cmd = ["rsync", "-a", "--timeout=180", "-e", "ssh " + " ".join(self.opts)] + list(srcs) + [dest]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                           timeout=timeout)
        if p.returncode != 0:
            raise RuntimeError(f"rsync rc={p.returncode}: {(p.stderr or '').strip()[-400:]}")

    def remote(self, path: str) -> str:
        return f"{self.host}:{path}"

    def ensure_dirs(self):
        if getattr(self, "_dirs_ok", False):
            return
        self.ssh("mkdir -p " + " ".join(self.p[k] for k in ("incoming", "out", "templates", "cal", "state")))
        self._dirs_ok = True

    def snapshot(self) -> dict:
        """One ssh: incoming dirs (+ job state), DONE bundles of the last 48 h, templates, cal tables, workers."""
        p = self.p
        script = f"""
cd {p['root']} 2>/dev/null || {{ echo '@NOROOT'; echo '@END'; exit 0; }}
echo '@INCOMING'
for d in {p['incoming']}/*/; do [ -d "$d" ] || continue; j=-; [ -e "$d/job.json" ] && j=job
  ls "$d" 2>/dev/null | grep -q '^job[.]claimed' && j=claimed; v=-; [ -e "$d/job_v.json" ] && v=vjob
  ls "$d" 2>/dev/null | grep -q '^job_v[.]claimed' && v=vclaimed; echo "$(basename "$d") $j $v"; done
echo '@DONE'
find {p['out']} -mindepth 3 -maxdepth 3 -name DONE -mmin -2880 2>/dev/null
echo '@TEMPLATES'
ls -1 {p['templates']}/*/signature.json 2>/dev/null
echo '@CAL'
ls -1 {p['cal']} 2>/dev/null
echo '@WORKERS'
cat {p['state']}/workers.json 2>/dev/null
echo
echo '@END'
"""
        out = self.ssh(script, timeout=60).stdout
        snap = dict(ok=True, root=True, incoming={}, vincoming={}, done={}, templates=set(), cal=set(), workers=None)
        sec = None
        wl = []
        for line in out.splitlines():
            if line.startswith("@"):
                sec = line.strip()
                if sec == "@NOROOT":
                    snap["root"] = False
                continue
            s = line.strip()
            if not s:
                continue
            if sec == "@INCOMING":
                parts = s.split()
                snap["incoming"][parts[0]] = parts[1] if len(parts) > 1 else ""
                snap["vincoming"][parts[0]] = parts[2] if len(parts) > 2 else "-"
            elif sec == "@DONE":
                parts = s.split("/")
                if len(parts) >= 3:
                    snap["done"][parts[-2]] = parts[-3]          # key -> date
            elif sec == "@TEMPLATES":
                snap["templates"].add(s.split("/")[-2])
            elif sec == "@CAL":
                snap["cal"].add(s)
            elif sec == "@WORKERS":
                wl.append(line)
        if wl:
            try:
                snap["workers"] = json.loads("\n".join(wl))
            except ValueError:
                snap["workers"] = {"raw": "\n".join(wl)[:500]}
        if "@END" not in out:
            raise RuntimeError("truncated h20 snapshot")
        return snap


def h20_queue(snap: dict, now: float, raw_hours: float) -> list[str]:
    """Keys of h20 jobs not yet done (incoming/<key> with job.json or claimed, no DONE bundle), ignoring dirs older
    than the raw retention (a crashed claim must not block the queue forever)."""
    q = []
    for name, j in snap.get("incoming", {}).items():
        if name.endswith(".partial") or j not in ("job", "claimed") or name in snap.get("done", {}):
            continue
        try:
            if now - stamp_unix(name) > raw_hours * 3600.0:
                continue
        except ValueError:
            continue
        q.append(name)
    return sorted(q)


def h20_vqueue(snap: dict, now: float, raw_hours: float) -> list[str]:
    """Keys of h20 V jobs not yet done (incoming/<key>/job_v.json or its claim, no <key>_V DONE bundle), ignoring dirs
    older than the raw retention."""
    q = []
    done = snap.get("done", {})
    for name, v in (snap.get("vincoming") or {}).items():
        if name.endswith(".partial") or v not in ("vjob", "vclaimed") or name + V_SUFFIX in done:
            continue
        try:
            if now - stamp_unix(name) > raw_hours * 3600.0:
                continue
        except ValueError:
            continue
        q.append(name)
    return sorted(q)


def build_vjob(job: dict) -> dict:
    """job_v.json for the h20 V workers: the I job.json content + "stokes": "V"."""
    return dict(job, stokes="V")


# ----------------------------------------------------------------------------------------------- feeder
class Feeder:
    def __init__(self, cfg: dict, con, dry_run: bool = False, since_minutes: float | None = None):
        from .calsel import CalSelector
        self.cfg = cfg
        self.con = con
        self.dry = dry_run
        self.since_minutes = since_minutes
        self.f = cfg.get("feeder") or {}
        self.h23 = cfg["h23"]
        self.h20 = H20(cfg)
        self.calsel = CalSelector(cfg)
        self.max_wait_s = 60.0 * float(self.f.get("max_wait_minutes", 30))
        self.first_seen: dict = {}       # stamp -> unix time first seen by this process
        self.info: dict = {}             # stamp -> cached header / sun / signature
        self.attempts: dict = {}         # stamp -> failed send attempts
        self.decisions: dict = {}        # stamp -> last decision (non-final ones are re-assessed every poll)
        self.logged: dict = {}           # stamp -> (status, detail) last logged
        self.pushed_cal: set = set()
        self.ingested: set = set()
        self.tmpl_proc = None            # (Popen, sig, started, logpath)
        self.tmpl_requests: dict = {}    # sig -> files (complete chunk)
        self.tmpl_failed: dict = {}      # sig -> unix time of the last failed build
        self.last_error = None           # (unix, msg)
        self.etcd_state: dict = {"ok": False}
        self.snap = None
        self.current: dict = {}
        try:
            r = con.execute(f"SELECT max(stamp) FROM chunk WHERE status IN ({','.join('?' * len(SENT_LIKE))})",
                            SENT_LIKE).fetchone()
            if r and r[0]:
                self.current["last_sent"] = r[0]
        except sqlite3.Error:
            pass
        self.prev_running = None
        self.last_vprune = 0.0

    # ------------------------------------------------------------------ errors
    def err(self, msg: str, exc: BaseException | None = None):
        if exc is not None:
            LOG.error("%s: %s", msg, exc)
            LOG.debug("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
            msg = f"{msg}: {type(exc).__name__}: {exc}"
        else:
            LOG.error("%s", msg)
        self.last_error = (time.time(), msg[:500])

    # ------------------------------------------------------------------ etcd (read-only)
    def etcd_endpoint(self):
        p = Path(self.cfg.get("_path", "")).parent / "etcd_endpoints.yaml"
        try:
            import yaml
            ep = yaml.safe_load(open(p))["endpoints"][0]
        except Exception:  # noqa: BLE001
            ep = "etcdv3service.pro.pvt:2379"
        host, _, port = str(ep).replace("http://", "").partition(":")
        return host, int(port or 2379)

    def read_etcd(self) -> dict:
        """/mon/array/dec + /cmd/cal/skip. A fresh client per poll, closed again (no gRPC threads across forks)."""
        cli = None
        try:
            import etcd3
            host, port = self.etcd_endpoint()
            cli = etcd3.client(host=host, port=port, timeout=5)
            v, _ = cli.get("/mon/array/dec")
            d = json.loads(v) if v else {}
            v2, _ = cli.get("/cmd/cal/skip")
            sk = (json.loads(v2) or {}).get("entries", []) if v2 else []
            st = dict(ok=True, dec_deg=d.get("dec_deg"), time_mjd=d.get("time"), skips=sk or [], utc=_utc())
        except Exception as e:  # noqa: BLE001
            st = dict(ok=False, error=f"{type(e).__name__}: {e}"[:200], skips=[], utc=_utc())
        finally:
            try:
                if cli is not None:
                    cli.close()
            except Exception:  # noqa: BLE001
                pass
        self.etcd_state = st
        return st

    # ------------------------------------------------------------------ DB helpers
    def record(self, stamp: str, status: str, detail: str = "", **kw):
        prev = self.logged.get(stamp)
        if prev != (status, detail):
            LOG.info("%s %-12s %s", stamp, status, detail)
            self.logged[stamp] = (status, detail)
        if self.dry:
            return
        db.upsert_chunk(self.con, stamp, status=status, detail=detail, **kw)

    def db_rows_since(self, lo_iso: str) -> dict:
        return {r["stamp"]: r for r in db.rows(self.con, "SELECT stamp, status, detail, dec_pointing FROM chunk "
                                                         "WHERE stamp >= ?", (lo_iso,))}

    # ------------------------------------------------------------------ templates
    def local_templates(self) -> dict:
        out = {}
        root = self.h23["templates"]
        try:
            with os.scandir(root) as it:
                for e in it:
                    sj = os.path.join(e.path, "signature.json")
                    if e.is_dir() and not e.name.endswith((".building", ".partial")) and os.path.exists(sj):
                        try:
                            out[e.name] = json.load(open(sj))
                        except ValueError:
                            pass
        except FileNotFoundError:
            pass
        return out

    def external_build_active(self, quiet_s: float = 1200.0) -> str | None:
        """A '<sig>.building' dir touched within quiet_s (someone else's template.build) -> its name."""
        root = self.h23["templates"]
        now = time.time()
        try:
            names = [n for n in os.listdir(root) if n.endswith(".building")]
        except FileNotFoundError:
            return None
        for n in names:
            newest = 0.0
            for dp, dn, fn in os.walk(os.path.join(root, n)):
                for x in dn + fn:
                    try:
                        newest = max(newest, os.lstat(os.path.join(dp, x)).st_mtime)
                    except OSError:
                        pass
                if dp.count(os.sep) - root.count(os.sep) > 3:
                    dn[:] = []
            try:
                newest = max(newest, os.stat(os.path.join(root, n)).st_mtime)
            except OSError:
                pass
            if now - newest < quiet_s:
                return n
        return None

    def push_template(self, sig: str):
        src = os.path.join(self.h23["templates"], sig)
        dst = os.path.join(self.h20.p["templates"], sig)
        LOG.info("pushing template %s to h20 (%s)", sig, dst)
        self.h20.ensure_dirs()
        t0 = time.time()
        self.h20.rsync([src + "/"], self.h20.remote(dst + ".partial/"), timeout=3600)
        self.h20.ssh(f"cd {self.h20.p['templates']} && if [ -e {sig}/signature.json ]; then echo EXISTS; "
                     f"else mv -T {sig}.partial {sig}; fi")
        LOG.info("template %s on h20 in %.0f s", sig, time.time() - t0)
        if self.snap is not None:
            self.snap["templates"].add(sig)

    def templates_tick(self):
        if self.dry:
            return
        if self.tmpl_proc is not None:
            proc, sig, t0, logp = self.tmpl_proc
            rc = proc.poll()
            if rc is None and time.time() - t0 > TEMPLATE_TIMEOUT_S:
                LOG.error("template build %s running for %.0f s: killing it", sig, time.time() - t0)
                proc.kill()
                rc = proc.wait(timeout=60)
            if rc is None:
                return
            self.tmpl_proc = None
            ok = os.path.exists(os.path.join(self.h23["templates"], sig, "signature.json"))
            if rc == 0 and ok:
                LOG.info("template %s built in %.0f s", sig, time.time() - t0)
            else:
                self.tmpl_failed[sig] = time.time()
                self.err(f"template build {sig} failed rc={rc} (log {logp})")
            self.tmpl_requests.pop(sig, None)
        have = self.local_templates()
        for sig in list(self.tmpl_requests):
            if sig in have:
                self.tmpl_requests.pop(sig)
        if not self.tmpl_requests:
            return
        ext = self.external_build_active()
        if ext:
            return
        sig, files = next(iter(self.tmpl_requests.items()))
        if time.time() - self.tmpl_failed.get(sig, 0.0) < TEMPLATE_RETRY_S:
            return
        if not all(os.path.exists(f) for f in files):
            self.tmpl_requests.pop(sig)
            return
        logd = os.path.join(self.h23["root"], "logs")
        os.makedirs(logd, exist_ok=True)
        logp = os.path.join(logd, f"template_{sig}.log")
        cmd = [self.h23.get("python_cal", sys.executable), "-u", "-m", "dsart.slowtrans.template"] + \
            sorted(files) + [os.path.join(self.h23["templates"], sig)]
        LOG.info("building template %s from %s (log %s)", sig, os.path.basename(sorted(files)[0]), logp)
        with open(logp, "a") as lf:
            proc = subprocess.Popen(cmd, cwd=logd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
        self.tmpl_proc = (proc, sig, time.time(), logp)

    def find_template(self, d: dict):
        """-> ('ok', sig) | ('wait', detail). Pushes / requests builds as needed (not in dry-run)."""
        sig, sd, full = d["sig"], d["sigdict"], len(d["files"]) >= 16
        local = self.local_templates()
        on_h20 = self.snap["templates"] if self.snap else set()
        if full:
            cands = [sig] if (sig in local or sig in on_h20) else []
        else:
            cands = sorted(s for s, tsd in local.items() if template_compatible(tsd, sd))
        for s in cands:
            if s in on_h20:
                return "ok", s
        for s in cands:
            if s in local:
                if self.dry:
                    return "ok", s + " (would push to h20)"
                if self.snap is None:
                    return "wait", f"template {s} not on h20 (h20 unreachable)"
                try:
                    self.push_template(s)
                    return "ok", s
                except Exception as e:  # noqa: BLE001
                    self.err(f"template push {s}", e)
                    return "wait", f"template {s} push failed"
        if not full:
            return "wait", f"no compatible 16-sb template for {len(d['files'])}-sb chunk (sig {sig})"
        if self.tmpl_proc is not None and self.tmpl_proc[1] == sig:
            return "wait", f"building template {sig} ({time.time() - self.tmpl_proc[2]:.0f} s)"
        if os.path.isdir(os.path.join(self.h23["templates"], sig + ".building")):
            return "wait", f"template {sig} being built"
        self.tmpl_requests.setdefault(sig, list(d["files"]))
        return "wait", f"template {sig} queued for build" + (" (dry-run: not started)" if self.dry else "")

    # ------------------------------------------------------------------ assessment
    def prev_chunk(self, stamp: str, chunks: dict):
        """(prev_stamp, prev_sbs) of the chunk immediately before (stamp - CHUNK_S +/- 120 s), or (None, None)."""
        t = stamp_unix(stamp)
        c = [(abs(t - stamp_unix(s) - CHUNK_S), s) for s in chunks if s != stamp]
        c = [x for x in c if x[0] <= 120.0]
        if not c:
            return None, None
        best = min(c)[1]
        return best, chunks.get(best)

    def chunk_dec(self, stamp: str, sbs: dict | None, dbrows: dict):
        if stamp in self.info and "hdr" in self.info[stamp]:
            return self.info[stamp]["hdr"]["dec_deg"]
        r = dbrows.get(stamp)
        if r and r.get("dec_pointing") is not None:
            return float(r["dec_pointing"])
        if sbs:
            try:
                hdr = read_header(sbs[sorted(sbs)[0]])
                self.info.setdefault(stamp, {})["hdr"] = hdr
                return hdr["dec_deg"]
            except Exception:  # noqa: BLE001
                return None
        return None

    def ateam_reason(self, hdr: dict) -> str | None:
        """A resolved A-team source in the first sidelobe cannot be peeled as a point: skip the chunk while it is within
        search.ateam_avoid_deg[name] of the (drifting) beam centre at any time in the chunk. 2026-12-07: Tau A, 5.75 deg
        from the +16.25 pointing, turned the 08:21 chunk into 39 artefact events (sigma52 +18 %)."""
        radii = (self.cfg.get("search") or {}).get("ateam_avoid_deg") or {}
        if not radii:
            return None
        srcs = {a["name"]: a for a in (self.cfg.get("imaging") or {}).get("ateam") or []}
        for name, rad in radii.items():
            a = srcs.get(name)
            if a is None:
                continue
            seps = []
            for mjd in (hdr["mjd_start"], hdr["mjd_mid"], hdr["mjd_end"]):
                ra_b, dec_b = common.meridian_radec(mjd, hdr["dec_deg"])
                seps.append(float(common.ang_sep_deg(ra_b, dec_b, a["ra"], a["dec"])))
            if min(seps) < float(rad):
                return f"{name} {min(seps):.1f} deg from the beam centre (< {float(rad):.1f}; A-team avoidance)"
        return None

    def slew_reason(self, stamp: str, hdr: dict, chunks: dict, dbrows: dict):
        t0u, t1u = mjd_to_unix(hdr["mjd_start"]), mjd_to_unix(hdr["mjd_end"])
        et = self.etcd_state
        if et.get("ok"):
            tc = et.get("time_mjd")
            if tc is not None:
                tcu = mjd_to_unix(float(tc))
                if t0u - SLEW_PRE_S <= tcu <= t1u:
                    return f"array Dec changed at {_utc(tcu)} (etcd /mon/array/dec, to {et.get('dec_deg', 0):.2f})"
                if tcu < t0u - SLEW_PRE_S and et.get("dec_deg") is not None and \
                        abs(hdr["dec_deg"] - float(et["dec_deg"])) > SLEW_DEC_TOL_DEG:
                    return f"header Dec {hdr['dec_deg']:.2f} vs etcd /mon/array/dec {float(et['dec_deg']):.2f}"
            for w in et.get("skips") or []:
                try:
                    a, b = float(w.get("from_unix")), float(w.get("until_unix"))
                except (TypeError, ValueError):
                    continue
                if a <= t1u and b >= t0u:
                    return f"/cmd/cal/skip window {_utc(a)}..{_utc(b)} ({w.get('reason', '')})"
        ps, psbs = self.prev_chunk(stamp, chunks)
        if ps is not None:
            pd = self.chunk_dec(ps, psbs, dbrows)
            tol = float(self.f.get("pointing_settle_tol_deg", 0.05))
            if pd is not None and abs(pd - hdr["dec_deg"]) > tol:
                return f"Dec {pd:.2f} -> {hdr['dec_deg']:.2f} since the previous chunk {ps} (not settled)"
        return None

    def assess(self, stamp: str, sbs: dict, now: float, chunks: dict, dbrows: dict, force: bool = False) -> dict | None:
        """Decision dict with status: 'wait' (no DB row yet), 'queued' (waiting, recorded), 'ready', or a final
        status. None when the files vanished."""
        files = [sbs[k] for k in sorted(sbs)]
        d = dict(stamp=stamp, key=stamp_key(stamp), files=files, sbs=sorted(sbs))
        try:
            mts = [os.stat(f).st_mtime for f in files]
        except FileNotFoundError:
            return None
        first = min(self.first_seen.setdefault(stamp, now), min(mts))
        st, det = chunk_complete(len(files), now - max(mts), now - first, self.f, force)
        if st != "ok":
            return dict(d, status=st, detail=det, n_subbands=len(files))
        age0 = now - stamp_unix(stamp) - CHUNK_S
        if age0 > self.max_wait_s + 120.0 and not force:          # cheap: no header / Sun work for stale chunks
            return dict(d, status="skipped_lag", detail=f"{age0 / 60:.0f} min old at first decision (feeder behind)",
                        n_subbands=len(files))
        info = self.info.setdefault(stamp, {})
        if "hdr" not in info:
            info["hdr"] = read_header(files[0])
        hdr = info["hdr"]
        if "sun" not in info:
            ra0, dec0 = common.meridian_radec(hdr["mjd_mid"], hdr["dec_deg"])
            info["radec0"] = (ra0, dec0)
            info["sun"] = common.sun_sep_deg(ra0, dec0, hdr["mjd_mid"])
        ra0, dec0 = info["radec0"]
        d.update(n_subbands=len(files), dec_pointing=round(hdr["dec_deg"], 4), ra0=round(ra0, 4), dec0=round(dec0, 4),
                 sun_sep_deg=round(info["sun"], 2), mjd_start=hdr["mjd_start"], mjd_end=hdr["mjd_end"],
                 mjd_mid=hdr["mjd_mid"], ntimes=hdr["ntimes"])
        sb_note = det
        self.current["pointing_dec"] = d["dec_pointing"]
        if info["sun"] < float((self.cfg.get("search") or {}).get("sun_avoid_deg", 15.0)):
            return dict(d, status="skipped_sun", detail=f"Sun {info['sun']:.1f} deg from the pointing centre")
        ateam = self.ateam_reason(hdr)
        if ateam:
            return dict(d, status="skipped_ateam", detail=ateam)
        slew = self.slew_reason(stamp, hdr, chunks, dbrows)
        if slew:
            return dict(d, status="skipped_slew", detail=slew)
        age = now - mjd_to_unix(hdr["mjd_end"])
        if age > self.max_wait_s and not force:
            prevd = self.decisions.get(stamp)
            why = prevd["detail"] if prevd and prevd.get("status") == "queued" else "feeder behind"
            return dict(d, status="skipped_lag", detail=f"{age / 60:.0f} min old, not sent ({why})")
        bc = self.calsel.choose(hdr["dec_deg"], now)
        if bc is None:
            return dict(d, status="queued", detail=f"no GOOD bcal for Dec {hdr['dec_deg']:.2f} in the last "
                                                     f"{self.calsel.p['lookback_days']} d")
        d.update(bcal=bc["name"], bcal_dec=(round(bc["cal_dec_deg"], 3) if bc.get("cal_dec_deg") is not None else None),
                 bcal_fallback=bool(bc.get("fallback")), bcal_age_h=round(bc.get("age_h", 0.0), 2),
                 bcal_path=bc["path"])
        self.current.update(bcal=d["bcal"], bcal_dec=d["bcal_dec"], bcal_age_h=d["bcal_age_h"],
                            bcal_fallback=d["bcal_fallback"])
        if "sig" not in info:
            from . import template
            info["sig"], info["sigdict"] = template.signature(files)
        d.update(sig=info["sig"], sigdict=info["sigdict"])
        tst, tval = self.find_template(d)
        notes = [x for x in (sb_note, "fallback: not SEFD set" if d["bcal_fallback"] else "") if x]
        if tst != "ok":
            return dict(d, status="queued", detail="; ".join([tval] + notes))
        d["template_sig"] = tval.split(" ")[0]
        if " " in tval:
            notes.append(tval.split(" ", 1)[1].strip("()"))
        return dict(d, status="ready", detail="; ".join(["ready"] + notes))

    def _db_kw(self, d: dict) -> dict:
        return {k: d[k] for k in ("n_subbands", "dec_pointing", "ra0", "dec0", "sun_sep_deg", "bcal", "bcal_dec")
                if d.get(k) is not None}

    # ------------------------------------------------------------------ send
    def prev_sent_stamp(self, stamp: str, chunks: dict, dbrows: dict):
        ps, _ = self.prev_chunk(stamp, chunks)
        if ps is None:
            return None
        if self.dry:
            pdl = self.decisions.get(ps)
            return ps if pdl and pdl.get("status") in ("ready", "sent", "would_send") else None
        r = db.get_chunk(self.con, ps)
        return ps if r and r["status"] in SENT_LIKE else None

    def v_enabled(self) -> bool:
        return bool((self.cfg.get("stokes_v") or {}).get("enabled"))

    def send_vjob(self, d: dict, job: dict) -> bool:
        """Write incoming/<key>/job_v.json on h20 (temp + rename), AFTER job.json. Never raises: a failure is logged and
        recorded as vchunk failed_send, and the I send stands. Returns True when the V job is on h20."""
        vjob = build_vjob(job)
        if self.dry:
            LOG.info("DRY-RUN would write job_v.json for %s", d["stamp"])
            d["vjob"] = vjob
            return True
        key = d["key"]
        script = (f"set -e; cd {self.h20.p['incoming']}/{key}; "
                  f"if [ -e job_v.json ] || ls job_v.claimed.* >/dev/null 2>&1; then echo V_EXISTS; "
                  f"else cat > .job_v.json.tmp; mv .job_v.json.tmp job_v.json; echo V_OK; fi")
        err = None
        for _ in (1, 2):                        # one immediate retry
            try:
                out = self.h20.ssh(script, input=json.dumps(vjob, indent=1), timeout=60).stdout
                note = "already on h20" if "V_EXISTS" in out else "job_v.json written"
                db.upsert_vchunk(self.con, d["stamp"], status="sent", detail=note, sent_utc=_utc())
                LOG.info("%s V job: %s", d["stamp"], note)
                return True
            except Exception as e:  # noqa: BLE001
                err = e
        self.err(f"send V job {d['stamp']}", err)
        try:
            db.upsert_vchunk(self.con, d["stamp"], status="failed_send", detail=f"{type(err).__name__}: {err}"[:400])
        except sqlite3.Error as e:
            LOG.error("vchunk %s: %s", d["stamp"], e)
        return False

    def injection_due(self, stamp=None) -> bool:
        icfg = self.cfg.get("injection") or {}
        if not icfg.get("enabled"):
            return False
        camp = active_campaign(icfg, stamp)
        if camp:
            icfg = dict(icfg, every_n_chunks=camp.get("every_n_chunks", 1))
        n = self.con.execute(f"SELECT count(*) FROM chunk WHERE status IN ({','.join('?' * len(SENT_LIKE))})",
                             SENT_LIKE).fetchone()[0]
        every = max(1, int(icfg.get("every_n_chunks", 12)))
        return (n + 1) % every == 0

    def send(self, d: dict, chunks: dict, dbrows: dict, inject: bool | None = None) -> bool:
        """rsync + job.json. Returns True when the job is on h20. Raises on failure."""
        prev = self.prev_sent_stamp(d["stamp"], chunks, dbrows)
        if inject is None:
            inject = self.injection_due(d["stamp"])
        inj = None
        if inject:
            inj = make_injection(d["key"], d["ra0"], d["dec0"], int(d.get("ntimes") or 24), self.cfg.get("injection") or {},
                                 fwhm_deg=float((self.cfg.get("imaging") or {}).get("pb_fwhm_deg_at_1405", 3.4)))
        job = build_job(d, self.cfg, prev, inj)
        if self.dry:
            LOG.info("DRY-RUN would send %s: %s", d["stamp"], json.dumps({k: job[k] for k in JOB_KEYS if k != "files"}))
            d["job"] = job
            if self.v_enabled():
                self.send_vjob(d, job)
            return True
        self.h20.ensure_dirs()
        if d["bcal"] not in self.pushed_cal and d["bcal"] not in (self.snap or {}).get("cal", set()):
            self.h20.rsync([d["bcal_path"]], self.h20.remote(self.h20.p["cal"] + "/"), timeout=600)
            LOG.info("pushed %s to h20", d["bcal"])
        self.pushed_cal.add(d["bcal"])
        inc = self.h20.p["incoming"]
        key = d["key"]
        t0 = time.time()
        self.h20.rsync(d["files"], self.h20.remote(f"{inc}/{key}.partial/"), timeout=1800)
        t_rs = time.time() - t0
        job["queued_utc"] = _utc()
        script = (f"set -e; cd {inc}; if [ -e {key} ]; then echo EXISTS; exit 0; fi; mv -T {key}.partial {key}; "
                  f"cat > {key}/.job.json.tmp; mv {key}/.job.json.tmp {key}/job.json; echo OK")
        out = self.h20.ssh(script, input=json.dumps(job, indent=1), timeout=120).stdout.strip()
        note = "already on h20" if "EXISTS" in out else f"rsync {t_rs:.0f} s"
        detail = "; ".join(x for x in (f"sent ({note})", "injection" if inj else "", "prev " + prev if prev else "no carry",
                                       "fallback: not SEFD set" if d.get("bcal_fallback") else "") if x)
        self.record(d["stamp"], "sent", detail, injection=inj, **self._db_kw(d))
        self.ingested.discard(key)
        self.current["last_sent"] = d["stamp"]
        if self.v_enabled():
            self.send_vjob(d, job)              # after job.json; never fails the I send
            self.ingested.discard(key + V_SUFFIX)
        return True

    # ------------------------------------------------------------------ the poll
    def window_lo(self, st: dict, now: float):
        if self.since_minutes is not None:
            return now - 60.0 * self.since_minutes
        since = st.get("since")
        try:
            t = parse_utc(since).timestamp() if since else now
        except ValueError:
            t = now
        # on Start: backfill_minutes before the Start; after a long feeder outage at most MAX_LOOKBACK_S of
        # (skipped_lag) bookkeeping rows
        return max(t - 60.0 * float(self.f.get("backfill_minutes", 15)), now - MAX_LOOKBACK_S)

    def poll(self) -> dict:
        now = time.time()
        if self.dry:
            st = {"state": "running", "since": _utc(now), "by": "dry-run"}
        else:
            st = db.pipeline_state(self.con)
        running = st.get("state") == "running"
        if running != self.prev_running:
            LOG.info("pipeline state %s (since %s by %s)", st.get("state"), st.get("since"), st.get("by"))
            self.prev_running = running
        self.read_etcd()
        try:
            self.snap = self.h20.snapshot()
        except Exception as e:  # noqa: BLE001
            self.snap = None
            self.err("h20 snapshot", e)
        try:
            self.templates_tick()
        except Exception as e:  # noqa: BLE001
            self.err("templates", e)
        if running:
            try:
                self.run_chunks(st, now)
            except Exception as e:  # noqa: BLE001
                self.err("chunk loop", e)
        else:
            self.mark_stopped()
        try:
            self.pull_back()
        except Exception as e:  # noqa: BLE001
            self.err("pull back", e)
        hb = self.heartbeat(st)
        self.prune(now)
        if now - self.last_vprune > VPRUNE_EVERY_S:
            self.last_vprune = now
            try:
                self.prune_v_products(now)
            except Exception as e:  # noqa: BLE001
                self.err("V product retention", e)
        return hb

    def prune(self, now: float, keep_s: float = 86400.0):
        old = [s for s in set(self.info) | set(self.first_seen) | set(self.decisions) | set(self.logged)
               if now - stamp_unix(s) > keep_s]
        for s in old:
            for dct in (self.info, self.first_seen, self.decisions, self.logged, self.attempts):
                dct.pop(s, None)

    def prune_v_products(self, now: float) -> dict:
        """Rolling window for Stokes V bundles on h23 (user decision 2026-12-21): delete products/<date>/<key>_V/
        older than ``retention.h23_v_product_days`` (by chunk stamp; 0 / absent = keep forever). Stokes I bundles
        are untouched, and so are user saves (``saved/`` holds copies). A bundle still listed in the h20 snapshot
        (DONE in the last 48 h) is never deleted: without its .ingested marker the feeder would pull and ingest it
        again. Without a snapshot nothing is deleted. DB rows are kept; the web card simply lists no files."""
        days = float((self.cfg.get("retention") or {}).get("h23_v_product_days") or 0)
        res = {"n_deleted": 0, "bytes": 0, "kept_on_h20": 0}
        if days <= 0 or self.dry or self.snap is None:
            return res
        root = os.path.realpath(self.h23["products"])
        recent = set((self.snap or {}).get("done") or {})
        cutoff = now - days * 86400.0
        for date in sorted(os.listdir(root)):
            ddir = os.path.join(root, date)
            if not (len(date) == 10 and date[4] == "-" and date[7] == "-" and os.path.isdir(ddir)):
                continue
            for key in sorted(os.listdir(ddir)):
                if not key.endswith(V_SUFFIX):
                    continue
                try:
                    t = stamp_unix(key[:-len(V_SUFFIX)])
                except ValueError:
                    continue
                if t > cutoff:
                    continue
                if key in recent:
                    res["kept_on_h20"] += 1
                    continue
                path = os.path.join(ddir, key)
                if os.path.islink(path) or not os.path.realpath(path).startswith(root + os.sep):
                    continue
                for dp, _dn, fns in os.walk(path):
                    for fn in fns:
                        try:
                            res["bytes"] += os.lstat(os.path.join(dp, fn)).st_size
                        except OSError:
                            pass
                shutil.rmtree(path, ignore_errors=True)
                res["n_deleted"] += 1
        if res["n_deleted"]:
            LOG.info("V retention (%.1f d): deleted %d V bundle dir(s), %.1f MB, from %s", days, res["n_deleted"],
                     res["bytes"] / 1e6, root)
        return res

    def run_chunks(self, st: dict, now: float):
        lo = self.window_lo(st, now)
        lo_dt = _dt.datetime.fromtimestamp(lo, UTC)
        chunks = common.list_chunks(self.h23["corr_dir"], since=lo_dt - _dt.timedelta(minutes=10))
        lo_iso = lo_dt.strftime("%Y-%m-%dT%H:%M:%S")
        ctx_iso = (lo_dt - _dt.timedelta(minutes=12)).strftime("%Y-%m-%dT%H:%M:%S")
        dbrows = {} if self.dry else self.db_rows_since(ctx_iso)
        # canonical stamps: a late sub-band with an earlier stamp must not create a second row
        import bisect
        canon = {}
        dbt = sorted((stamp_unix(r), r) for r in dbrows)
        dbu = [x[0] for x in dbt]
        for s, sbs in chunks.items():
            if s in dbrows or not dbt:
                canon[s] = sbs
                continue
            t = stamp_unix(s)
            i = bisect.bisect_left(dbu, t)
            near = [dbt[j] for j in (i - 1, i) if 0 <= j < len(dbt) and abs(dbt[j][0] - t) <= 60.0]
            canon[min(near, key=lambda x: abs(x[0] - t))[1] if near else s] = sbs
        chunks = canon
        ready, blocked_by = [], None
        for stamp in sorted(chunks):
            if stamp < lo_iso:
                continue
            r = dbrows.get(stamp)
            if r and r["status"] in FINAL:
                continue
            try:
                d = self.assess(stamp, chunks[stamp], now, chunks, dbrows)
            except Exception as e:  # noqa: BLE001
                self.err(f"assess {stamp}", e)
                blocked_by = blocked_by or stamp
                continue
            if d is None:
                continue
            self.decisions[stamp] = d
            s = d["status"]
            if s == "wait":
                LOG.debug("%s wait: %s", stamp, d["detail"])
                blocked_by = blocked_by or stamp
                continue
            if s == "queued":
                self.record(stamp, "queued", d["detail"], **self._db_kw(d))
                blocked_by = blocked_by or stamp
                continue
            if s == "ready":
                if blocked_by:
                    self.record(stamp, "queued", f"ready; held behind {blocked_by}", **self._db_kw(d))
                    continue
                ready.append(d)
                continue
            self.record(stamp, s, d["detail"], **self._db_kw(d))         # final
        self.dispatch(ready, chunks, dbrows, now)
        # queued rows whose files are gone (deleted, or the stamp re-keyed) cannot be sent any more
        for st_, r in dbrows.items():
            if r["status"] == "queued" and st_ not in chunks and now - stamp_unix(st_) > self.max_wait_s + CHUNK_S:
                self.record(st_, "skipped_lag", "correlator files no longer listed")

    def dispatch(self, ready: list, chunks: dict, dbrows: dict, now: float):
        if not ready:
            return
        if self.snap is None and not self.dry:
            for d in ready:
                self.record(d["stamp"], "queued", "ready; h20 unreachable", **self._db_kw(d))
            return
        mq = int(self.f.get("max_queue", 6))
        raw_h = float((self.cfg.get("retention") or {}).get("h20_raw_hours", 2))
        q = h20_queue(self.snap, now, raw_h) if self.snap else []
        nq = len(q)
        keep = max(1, mq - nq)
        if len(ready) > keep:
            for d in ready[:-keep]:
                self.record(d["stamp"], "skipped_lag", f"h20 queue {nq} + {len(ready)} ready > max_queue {mq}; "
                                                        "dropped oldest (real time preferred)", **self._db_kw(d))
            ready = ready[-keep:]
        for d in ready:
            if nq >= mq and not self.dry:
                self.record(d["stamp"], "queued", f"ready; h20 queue full ({nq})", **self._db_kw(d))
                continue
            try:
                self.send(d, chunks, dbrows)
                d["status"] = "would_send" if self.dry else "sent"
                nq += 1
                self.attempts.pop(d["stamp"], None)
            except Exception as e:  # noqa: BLE001
                n = self.attempts.get(d["stamp"], 0) + 1
                self.attempts[d["stamp"]] = n
                self.err(f"send {d['stamp']} (attempt {n})", e)
                if n >= SEND_ATTEMPTS:
                    self.record(d["stamp"], "failed_send", f"{n} attempts: {e}"[:400], **self._db_kw(d))
                else:
                    self.record(d["stamp"], "queued", f"send attempt {n} failed: {e}"[:400], **self._db_kw(d))
                break                     # keep order: do not send later chunks past a failed one this poll

    def mark_stopped(self):
        if self.dry:
            return
        for r in db.rows(self.con, "SELECT stamp FROM chunk WHERE status='queued'"):
            self.record(r["stamp"], "stopped", "pipeline stopped before send")
        self.decisions.clear()

    # ------------------------------------------------------------------ pull back + ingest
    def pull_back(self, keys=None) -> list:
        """Pull DONE bundles not yet ingested; ingest each once. Returns the ingest results."""
        if self.snap is None or self.dry:
            return []
        out = []
        sp = self.cfg.get("search") or {}
        todo = [(k, dt) for k, dt in sorted(self.snap["done"].items()) if k not in self.ingested and (keys is None or k in keys)]
        n = 0
        for key, date in todo:
            if n >= INGEST_PER_POLL:
                break
            local = os.path.join(self.h23["products"], date, key)
            marker = os.path.join(local, ".ingested")
            if os.path.exists(marker):
                self.ingested.add(key)
                continue
            # only bundles of chunks this feeder sent (h20 test runs by hand are not ingested); a V bundle <key>_V is
            # gated on the vchunk row the V job send created, never on the I chunk (either may arrive first)
            vkey = key.endswith(V_SUFFIX)
            try:
                stamp = stamp_iso(key[:-len(V_SUFFIX)] if vkey else key)
                r = db.get_vchunk(self.con, stamp) if vkey else db.get_chunk(self.con, stamp)
            except ValueError:
                r = None
            if not r or (not vkey and r["status"] not in SENT_LIKE):
                self.ingested.add(key)            # remembered for this process only; a later send re-enables it
                continue
            n += 1
            try:
                os.makedirs(local, exist_ok=True)
                self.h20.rsync([self.h20.remote(f"{self.h20.p['out']}/{date}/{key}/")], local + "/", timeout=900)
                if not os.path.exists(os.path.join(local, "DONE")):
                    raise RuntimeError("pulled bundle has no DONE")
                res = db.ingest_bundle(self.con, local, float(sp.get("same_pos_arcmin", 3.0)), float(sp.get("group_gap_s", 120.0)))
                with open(marker, "w") as f:
                    f.write(_utc() + "\n")
                self.ingested.add(key)
                LOG.info("ingested %s (Stokes %s): %d events -> candidates %s", key, res.get("stokes", "I"),
                         res.get("n_events", 0), res.get("candidates"))
                out.append(res)
            except Exception as e:  # noqa: BLE001
                self.err(f"pull/ingest {key}", e)
        return out

    # ------------------------------------------------------------------ heartbeat
    def heartbeat(self, st: dict) -> dict:
        now = time.time()
        today = _dt.datetime.now(UTC).strftime("%Y-%m-%d")
        try:
            n_today = self.con.execute(f"SELECT count(*) FROM chunk WHERE stamp >= ? AND status IN "
                                       f"({','.join('?' * len(SENT_LIKE))})", (today,) + SENT_LIKE).fetchone()[0]
        except sqlite3.Error:
            n_today = None
        if self.last_error and now - self.last_error[0] > 3600:
            self.last_error = None
        raw_h = float((self.cfg.get("retention") or {}).get("h20_raw_hours", 2))
        et = self.etcd_state
        if et.get("ok") and et.get("dec_deg") is not None:
            self.current["pointing_dec"] = round(float(et["dec_deg"]), 3)
        if self.current.get("pointing_dec") is not None:
            try:
                bc = self.calsel.choose(float(self.current["pointing_dec"]), now)
                if bc:
                    self.current.update(bcal=bc["name"], bcal_dec=(None if bc.get("cal_dec_deg") is None else round(bc["cal_dec_deg"], 3)), bcal_age_h=round(bc["age_h"], 2),
                                        bcal_fallback=bool(bc.get("fallback")))
                else:
                    self.current.update(bcal=None, bcal_dec=None, bcal_age_h=None, bcal_fallback=False)
            except Exception as e:  # noqa: BLE001
                self.err("calsel", e)
        tmpl = None
        if self.tmpl_proc is not None:
            tmpl = f"building {self.tmpl_proc[1]} ({now - self.tmpl_proc[2]:.0f} s)"
        hb = {
            "utc": _utc(now), "state": st.get("state"), "version": f"{VERSION} cfg {self.cfg.get('_hash')}",
            "h20_queue": (len(h20_queue(self.snap, now, raw_h)) if self.snap else None),
            "h20_ok": self.snap is not None,
            "workers": (self.snap or {}).get("workers"),
            "last_error": (None if not self.last_error else f"{_utc(self.last_error[0])} {self.last_error[1]}"),
            "bcal": self.current.get("bcal"), "bcal_dec": self.current.get("bcal_dec"),
            "bcal_age_h": self.current.get("bcal_age_h"),
            "bcal_note": ("fallback: not SEFD set" if self.current.get("bcal_fallback") else None),
            "pointing_dec": self.current.get("pointing_dec"),
            "n_sent_today": n_today, "last_sent": self.current.get("last_sent"),
            "etcd_ok": bool(et.get("ok")), "etcd_error": et.get("error"),
            "template_build": tmpl,
            "pending": sorted(s for s, d in self.decisions.items() if d.get("status") in ("queued", "ready", "wait")),
            "stokes_v": self.v_enabled(),
            "h20_vqueue": (len(h20_vqueue(self.snap, now, raw_h)) if self.snap else None),
        }
        if not self.dry:
            try:
                db.set_control(self.con, "feeder", hb)
            except sqlite3.Error as e:
                LOG.error("heartbeat: %s", e)
        if now - getattr(self, "_last_status_log", 0.0) > 600:
            self._last_status_log = now
            LOG.info("status: state=%s h20_ok=%s h20_queue=%s sent_today=%s bcal=%s (Dec %s, %.1f h) pointing=%s "
                     "etcd_ok=%s pending=%d last_error=%s", hb["state"], hb["h20_ok"], hb["h20_queue"],
                     hb["n_sent_today"], hb["bcal"], hb["bcal_dec"], hb["bcal_age_h"] or float("nan"),
                     hb["pointing_dec"], hb["etcd_ok"], len(hb["pending"]), hb["last_error"])
        return hb

    # ------------------------------------------------------------------ CLI helpers
    def send_one(self, stamp: str, inject: bool = False, wait_min: float = 25.0) -> int:
        """Manual end-to-end test of one chunk, regardless of the pipeline state."""
        now = time.time()
        t = parse_utc(stamp)
        chunks = common.list_chunks(self.h23["corr_dir"], since=t - _dt.timedelta(minutes=10))
        chunks = {s: v for s, v in chunks.items() if stamp_unix(s) <= t.timestamp() + 600}
        match = [s for s in chunks if abs(stamp_unix(s) - t.timestamp()) <= 60]
        if not match:
            LOG.error("no chunk at %s in %s", stamp, self.h23["corr_dir"])
            return 2
        s = match[0]
        self.read_etcd()
        self.snap = self.h20.snapshot()
        dbrows = self.db_rows_since((t - _dt.timedelta(minutes=12)).strftime("%Y-%m-%dT%H:%M:%S"))
        deadline = time.time() + 60 * wait_min
        while True:
            d = self.assess(s, chunks[s], time.time(), chunks, dbrows, force=True)
            LOG.info("decision %s: %s %s", s, d and d["status"], d and d["detail"])
            if d is None or d["status"] not in ("queued", "wait") or time.time() > deadline:
                break
            self.templates_tick()
            time.sleep(20)
            self.snap = self.h20.snapshot()
        if d is None or d["status"] != "ready":
            return 1
        t0 = time.time()
        self.send(d, chunks, dbrows, inject=inject)
        LOG.info("sent %s in %.0f s; waiting up to %.0f min for the bundle", s, time.time() - t0, wait_min)
        if self.dry:
            print(json.dumps(d.get("job"), indent=1))
            return 0
        while time.time() < deadline:
            time.sleep(20)
            try:
                self.snap = self.h20.snapshot()
            except Exception as e:  # noqa: BLE001
                self.err("h20 snapshot", e)
                continue
            if d["key"] in self.snap["done"]:
                res = self.pull_back(keys={d["key"]})
                LOG.info("bundle ingested: %s", res)
                print(json.dumps({k: v for k, v in (db.get_chunk(self.con, s) or {}).items() if k != "chunk_json"},
                                 indent=1, default=str))
                return 0
            q = h20_queue(self.snap, time.time(), 2)
            LOG.info("waiting: h20 incoming state %s, queue %s", self.snap["incoming"].get(d["key"]), q)
        LOG.error("bundle for %s not DONE within %.0f min", s, wait_min)
        return 3


def _dry_report(fd: Feeder):
    print(f"{'stamp':19s} {'n':>2s} {'dec':>6s} {'sun':>6s} {'status':12s} {'bcal':34s} {'tmpl':10s} detail")
    for s in sorted(fd.decisions):
        d = fd.decisions[s]
        print(f"{s:19s} {d.get('n_subbands', 0):2d} {d.get('dec_pointing', float('nan')):6.2f} "
              f"{d.get('sun_sep_deg', float('nan')):6.1f} {d.get('status', ''):12s} {str(d.get('bcal', '-')):34s} "
              f"{str(d.get('template_sig', '-')):10s} {d.get('detail', '')}")


def memory_db():
    con = sqlite3.connect(":memory:")
    con.executescript(db.SCHEMA)
    db.migrate(con)
    con.row_factory = sqlite3.Row
    return con


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="slow-transient feeder (h23 -> h20)")
    ap.add_argument("--once", action="store_true", help="one poll, then exit")
    ap.add_argument("--dry-run", action="store_true", help="no DB writes, no sends/pushes/builds (in-memory DB)")
    ap.add_argument("--since-minutes", type=float, default=None, help="dry-run window (default 30)")
    ap.add_argument("--send-one", metavar="STAMP", help="send this chunk now (ignores Start/Stop), wait for the bundle")
    ap.add_argument("--inject", action="store_true", help="with --send-one: attach an injection")
    ap.add_argument("--wait-min", type=float, default=25.0)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    for noisy in ("numexpr", "numexpr.utils", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = common.load_config()
    con = memory_db() if a.dry_run else db.connect(cfg["h23"]["db"])
    since = a.since_minutes if a.since_minutes is not None else (30.0 if a.dry_run else None)
    fd = Feeder(cfg, con, dry_run=a.dry_run, since_minutes=since)
    LOG.info("%s config %s (%s) dry_run=%s", VERSION, cfg["_path"], cfg["_hash"], a.dry_run)
    if a.send_one:
        return fd.send_one(stamp_iso(a.send_one), inject=a.inject, wait_min=a.wait_min)
    poll_s = float(fd.f.get("poll_s", 30))
    while True:
        t0 = time.time()
        try:
            hb = fd.poll()
        except Exception as e:  # noqa: BLE001   (never crash the loop)
            fd.err("poll", e)
            hb = None
        if a.once:
            if a.dry_run:
                _dry_report(fd)
                print("heartbeat:", json.dumps(hb, default=str))
            return 0
        time.sleep(max(1.0, poll_s - (time.time() - t0)))


if __name__ == "__main__":
    sys.exit(main())
