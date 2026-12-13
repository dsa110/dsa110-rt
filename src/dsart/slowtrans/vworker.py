"""h20 Stokes V slow-transient worker (plan scratch/slowtrans/stokesv/STOKES_V_PLAN.md v2 §D).

    python -m dsart.slowtrans.vworker                      # supervisor (systemd --user dsart_slowtrans_vworker)
    python -m dsart.slowtrans.vworker --chunk CLAIM_JSON [--slot N] [--degrade L]   # one chunk (spawned per job)
    python -m dsart.slowtrans.vworker --retention-once

Jobs: the feeder writes incoming/<key>/job_v.json (= job.json + "stokes": "V") next to the I job. The supervisor
claims it, oldest first, once the chunk's cross-hand files are on h20 (or stokes_v.xpol_wait_s after queueing), by
atomically renaming it to job_v.claimed.<host>.<supervisor pid> (the I worker's job.json / job.claimed.* are never
touched), IMMEDIATELY hard-links the 16 production files into work/<key>_V/raw/ (h20 deletes incoming/<key> 2 h after
the I bundle's DONE) and writes work/<key>_V/claim.json, which the child runs. A restart re-queues claims without a
V DONE (back to incoming/<key>/job_v.json, or work/<key>_V/job_v.json when incoming/<key> is already gone).

Per chunk (same overlapping-window / carry layout as the I worker, worker.run_chunk):
  match the 16 cross-hand files by sub-band + DATA time (vms.match_xpol; wait up to xpol_wait_s; < feeder.min_subbands
  -> status 'no_xpol') -> hard-link them into work/<key>_V/xpol/ -> X-Y phase table (xyphase.load_table; none: phi = 0,
  refant stokes_v.default_refant, xyphase_applied false) -> 4-pol core MS at 48 ch/sub-band (vms.write_ms4: bcal per
  pol re-referenced to the table's refant, phi) for the window (previous chunk's last carry_ints + edge_ints
  integrations + this chunk) -> [V injection: vms.inject_v_ms] -> AOFlagger (4 pols) -> wsclean -pol V -niter 0, one
  image per integration -> V cube (this chunk's planes saved RAW: cubes/<key>_V.npy/.json) -> detrend (window: one
  robust line on planes edge..N-edge; joint carry: detect.detrend_joint with the previous V cube) -> vproducts.run
  (two-sided detection at stokes_v.widths, vetoes, leakage label, V + I products) -> chunk.json -> DONE (last).

Outputs (never an I path): work/<key>_V/, cubes/<key>_V.{npy,json}, out/<YYYY-MM-DD>/<key>_V/ (chunk.json "stokes": "V",
events.json, rejected.json, PNGs, npz, DONE last). Retention (retention.* as the I worker) for these only.
Status: /dataz/slowtrans/state/vworkers.json.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import fcntl
import glob
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback

from .common import TINT_S, UTC, load_config, parse_utc, stamp_iso, stamp_key

HOST = socket.gethostname().split(".")[0]
CHUNK_TIMEOUT_S = 45 * 60
CARRY_WAIT_S = 600
RETENTION_EVERY_S = 600
POLL_S = 5
MAX_ATTEMPTS = 2
DEGRADE_AFTER_S = 20 * 60                 # oldest queued V job waited this long: no window (joint carry)
MAX_PLANE_MAD_MJY = 50.0
KEY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{6}$")
KEYV_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{6})_V$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CUBEV_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{6}_V\.(npy|json)$")
PROTECTED = {"stamp", "key", "status", "error", "worker", "config_hash", "started_utc", "finished_utc", "timings",
             "injection", "pointing", "template_sig", "bcal", "stokes"}
SV_DEFAULTS = dict(enabled=False, xpol_dir="/dataz/slowtrans/xpol", xpol_wait_s=600, xyphase_dir=None, n_workers=2,
                   threads_per_worker=12, default_refant=27, cross_mapping="expected", xpol_time_tol_s=2.0, write_block_ints=8,
                   i_cube_wait_s=300, max_lag_minutes=90, injection=dict(enabled=False))


def utcnow() -> str:
    return _dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S")


def _log(prefix: str, msg: str) -> None:
    print(f"{utcnow()} {prefix} {msg}", flush=True)


def svcfg(cfg: dict) -> dict:
    return dict(SV_DEFAULTS, **((cfg or {}).get("stokes_v") or {}))


# ----------------------------------------------------------------------------------------------- paths
def vwork_dir(cfg: dict, key: str) -> str:
    return os.path.join(cfg["h20"]["work"], key + "_V")


def vbundle_dir(cfg: dict, stamp: str, key: str) -> str:
    return os.path.join(cfg["h20"]["out"], parse_utc(stamp).strftime("%Y-%m-%d"), key + "_V")


def vdone_path(cfg: dict, key: str) -> str:
    return os.path.join(cfg["h20"]["out"], key[:10], key + "_V", "DONE")


def vcube_paths(cfg: dict, key: str) -> tuple:
    c = cfg["h20"]["cubes"]
    return os.path.join(c, key + "_V.npy"), os.path.join(c, key + "_V.json")


def xpol_dirs(cfg: dict, key: str) -> list:
    """Where a chunk's cross-hand files are looked for: its own hard links first, then the xpull rolling buffer."""
    return [(os.path.join(vwork_dir(cfg, key), "xpol"), False), (svcfg(cfg)["xpol_dir"], True)]


# ----------------------------------------------------------------------------------------------- state file
def update_state(cfg: dict, slot: str | None = None, **fields) -> None:
    sd = cfg["h20"]["state"]
    try:
        os.makedirs(sd, exist_ok=True)
        path = os.path.join(sd, "vworkers.json")
        with open(os.path.join(sd, ".vworkers.lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                st = json.load(open(path))
            except Exception:
                st = {}
            st.setdefault("workers", {})
            st["host"] = HOST; st["updated_utc"] = utcnow(); st["stokes"] = "V"
            if slot is None:
                st.update(fields)
            else:
                st["workers"].setdefault(str(slot), {}).update(fields)
            tmp = path + f".tmp{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(st, f, indent=1, default=str)
            os.replace(tmp, path)
    except Exception as e:     # status reporting must never break processing
        print(f"{utcnow()} vstate update failed: {e}", flush=True)


class Timer:
    def __init__(self, cfg, slot, key):
        self.cfg, self.slot, self.key, self.t = cfg, slot, key, {}

    @contextlib.contextmanager
    def __call__(self, name):
        update_state(self.cfg, self.slot, key=self.key, step=name, since=utcnow(), pid=os.getpid())
        t0 = time.time()
        try:
            yield
        finally:
            self.t[name] = round(self.t.get(name, 0.0) + time.time() - t0, 1)


# ----------------------------------------------------------------------------------------------- results
def _atomic_json(path: str, obj) -> None:
    from .msprep import _json_default
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def write_result(cfg: dict, chunk: dict) -> None:
    """chunk.json then DONE (last)."""
    od = vbundle_dir(cfg, chunk["stamp"], chunk["key"])
    os.makedirs(od, exist_ok=True)
    chunk["finished_utc"] = utcnow()
    if not os.path.exists(os.path.join(od, "events.json")):
        _atomic_json(os.path.join(od, "events.json"), [])
    _atomic_json(os.path.join(od, "chunk.json"), chunk)
    with open(os.path.join(od, "DONE"), "w") as f:
        f.write(chunk["finished_utc"] + "\n")


def base_chunk(cfg: dict, job: dict, worker: str, status: str = "failed", error: str = "", started=None, **extra) -> dict:
    c = dict(stamp=stamp_iso(job["stamp"]), key=job["key"], stokes="V", bundle=job["key"] + "_V", status=status,
             error=(error or None) and error[-4000:], config_hash=cfg.get("_hash"), job_config_hash=job.get("config_hash"),
             worker=worker, started_utc=started or utcnow(), n_subbands=len(job.get("files") or []), bcal=job.get("bcal"),
             bcal_dec_deg=job.get("bcal_dec_deg"), template_sig=job.get("template_sig"),
             sun_sep_deg=job.get("sun_sep_deg"), injection=None, i_injection=job.get("injection"),
             xyphase=None, xyphase_applied=False, timings={})
    c.update(extra)
    return c


# ----------------------------------------------------------------------------------------------- inputs
def link_into(src: str, dst_dir: str) -> str:
    """Hard link src into dst_dir (same file system); returns the link (or src when linking is impossible)."""
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, os.path.basename(src))
    if os.path.exists(dst):
        return dst
    try:
        os.link(src, dst)
        return dst
    except OSError:
        return src


def link_inputs(cfg: dict, job: dict) -> dict:
    """Hard-link the chunk's production files from incoming/<key>/ into work/<key>_V/raw/ (idempotent).
    Returns {name: path in raw/ or None when the file is in neither place}."""
    key = job["key"]
    raw = os.path.join(vwork_dir(cfg, key), "raw")
    os.makedirs(raw, exist_ok=True)
    out = {}
    for f in job.get("files") or []:
        dst = os.path.join(raw, f)
        src = os.path.join(cfg["h20"]["incoming"], key, f)
        if not os.path.exists(dst) and os.path.exists(src):
            with contextlib.suppress(OSError):
                os.link(src, dst)
        out[f] = dst if os.path.exists(dst) else (src if os.path.exists(src) else None)
    return out


def i_files_of(cfg: dict, key: str, job: dict) -> dict:
    """{sb: path} of a chunk's production files: work/<key>_V/raw links first, else incoming/<key>/."""
    from .vms import sb_of
    out = {}
    for f in job.get("files") or []:
        for d in (os.path.join(vwork_dir(cfg, key), "raw"), os.path.join(cfg["h20"]["incoming"], key)):
            p = os.path.join(d, f)
            if os.path.exists(p):
                sb = sb_of(p)
                if sb is not None:
                    out[sb] = p
                break
    return out


def find_job(cfg: dict, key: str) -> dict | None:
    """Any job file of chunk <key> (V claim copy, V job, I job or claims): the file list and template."""
    inc = os.path.join(cfg["h20"]["incoming"], key)
    cands = [os.path.join(vwork_dir(cfg, key), "claim.json"), os.path.join(vwork_dir(cfg, key), "job_v.json"),
             os.path.join(inc, "job_v.json")] + sorted(glob.glob(os.path.join(inc, "job_v.claimed.*"))) + \
        [os.path.join(inc, "job.json")] + sorted(glob.glob(os.path.join(inc, "job.claimed.*"))) + \
        sorted(glob.glob(os.path.join(inc, "job.abandoned.*")))
    for c in cands:
        try:
            return json.load(open(c))
        except (OSError, ValueError):
            continue
    return None


# ----------------------------------------------------------------------------------------------- V injections
def v_injection_for(cfg: dict, stamp: str, dec_deg: float | None) -> dict | None:
    """Deterministic V test injection for a chunk (stokes_v.injection): selected when hash(key) % every_n_chunks == 0,
    so the next chunk can re-create it for its window. Position uniform in area <= r_max_deg around the meridian at the
    chunk mid-time (casatools, as the writer); s_true log-uniform in s_true_mjy; nint from `nint`; sign +-1."""
    import numpy as np
    vi = svcfg(cfg).get("injection") or {}
    if not vi.get("enabled") or dec_deg is None:
        return None
    key = stamp_key(stamp)
    h = int(hashlib.sha1(("vinj:" + key).encode()).hexdigest()[:12], 16)
    every = int(vi.get("every_n_chunks", 12) or 0)
    if every <= 0 or h % every:
        return None
    rng = np.random.default_rng(h)
    nints = [int(x) for x in vi.get("nint", [1, 2, 4, 8])]
    nint = int(nints[int(rng.integers(0, len(nints)))])
    t0 = int(rng.integers(0, max(24 - nint, 0) + 1))
    lo, hi = (float(x) for x in vi.get("s_true_mjy", [20.0, 100.0]))
    s = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    r = float(vi.get("r_max_deg", 2.5)) * math.sqrt(float(rng.uniform()))
    pa = float(rng.uniform(0, 2 * math.pi))
    sign = 1 if float(rng.uniform()) < 0.5 else -1
    from .msprep import meridian_j2000
    t = parse_utc(stamp)
    mjd_mid = (t - _dt.datetime(1858, 11, 17, tzinfo=UTC)).total_seconds() / 86400.0 + 12 * TINT_S / 86400.0
    ra0, dec0 = (math.degrees(v) for v in meridian_j2000(math.radians(float(dec_deg)), mjd_mid))
    dec = dec0 + r * math.cos(pa)
    ra = (ra0 + r * math.sin(pa) / max(math.cos(math.radians(dec)), 1e-6)) % 360.0
    return dict(id=f"vinj_{key}", stokes="V", ra=round(ra, 5), dec=round(dec, 5), s_true_mjy=round(s, 1), t0=t0,
                nint=nint, sign=sign, r_deg=round(r, 3))


# ----------------------------------------------------------------------------------------------- previous chunk
def v_window_source(cfg: dict, job: dict, n_carry: int, min_xy: int) -> tuple:
    """The previous chunk's production + cross-hand files for an overlapping window: (dict(prev_key, prev_i, prev_xy,
    prev_injection, n_carry), "") or (None, reason)."""
    from .vms import match_xpol
    if not job.get("prev_stamp") or int(n_carry) <= 0:
        return None, "no previous chunk"
    pk = stamp_key(job["prev_stamp"])
    pj = find_job(cfg, pk)
    if pj is None:
        return None, f"no job file for the previous chunk {pk}"
    if pj.get("template_sig") != job.get("template_sig"):
        return None, f"previous chunk {pk} has another template ({pj.get('template_sig')})"
    pi = i_files_of(cfg, pk, pj)
    if not pi or len(pi) != len(pj.get("files") or []):
        return None, f"raw files of the previous chunk {pk} are not all on this host"
    sv = svcfg(cfg)
    m = match_xpol(list(pi.values()), xpol_dirs(cfg, pk), float(sv["xpol_time_tol_s"]))
    if len(m["matched"]) < int(min_xy):
        return None, f"previous chunk {pk}: only {len(m['matched'])} cross-hand files"
    pinj = v_injection_for(cfg, job["prev_stamp"], job.get("dec_pointing_deg"))
    return dict(prev_key=pk, prev_i=pi, prev_xy=m["matched"], prev_injection=pinj, n_carry=int(n_carry)), ""


def prev_window_v(cfg: dict, job: dict):
    """Was the previous chunk's V imaged as an overlapping window (so it deferred tests to this one)? None: unknown."""
    if not job.get("prev_stamp"):
        return False
    try:
        return bool(int(json.load(open(vcube_paths(cfg, stamp_key(job["prev_stamp"]))[1])).get("window_n_carry") or 0))
    except (OSError, ValueError):
        return None


def _prev_v_status(cfg: dict, pk: str) -> str:
    npy, js = vcube_paths(cfg, pk)
    if os.path.exists(npy) and os.path.exists(js):
        return "cube"
    if os.path.exists(vdone_path(cfg, pk)):
        return "done_no_cube"
    inc = os.path.join(cfg["h20"]["incoming"], pk)
    w = vwork_dir(cfg, pk)
    if (os.path.exists(os.path.join(inc, "job_v.json")) or glob.glob(os.path.join(inc, "job_v.claimed.*"))
            or os.path.exists(os.path.join(w, "claim.json")) or os.path.exists(os.path.join(w, "job_v.json"))):
        return "pending"
    return "absent"


def load_prev_v(cfg: dict, job: dict, this_header: dict, this_mjd, pointing_dec_deg, wait_s: float = CARRY_WAIT_S,
                poll_s: float = 10.0, log=print, on_wait=None) -> tuple:
    """carry.load_prev for the V cubes (all raw planes, for carry.detrend_for_search 'joint')."""
    import numpy as np
    from .carry import carry_indices, pixel_map, reproject
    prev_stamp = job.get("prev_stamp")
    info = dict(from_stamp=prev_stamp, n_ints=0, waited_s=0.0, reason=None)
    if not prev_stamp:
        info["reason"] = "no prev_stamp"
        return None, [], [], info
    pk = stamp_key(prev_stamp)
    t0 = time.time(); st = _prev_v_status(cfg, pk)
    while st == "pending" and time.time() - t0 < wait_s:
        if on_wait:
            on_wait()
        time.sleep(poll_s)
        st = _prev_v_status(cfg, pk)
    info["waited_s"] = round(time.time() - t0, 1)
    if st != "cube":
        info["reason"] = {"pending": f"previous V chunk still processing after {wait_s:.0f} s",
                          "done_no_cube": "previous V chunk finished without a cube", "absent": "no previous V chunk"}[st]
        return None, [], [], info
    npy, js = vcube_paths(cfg, pk)
    meta = json.load(open(js))
    prev = np.load(npy, mmap_mode="r")
    pmjd = np.asarray(meta["mjd"], float)
    gap_s = (float(this_mjd[0]) - float(pmjd[-1])) * 86400.0
    if abs(gap_s - TINT_S) > 0.5 * TINT_S:
        info["reason"] = f"time gap {gap_s:.1f} s between chunks"
        return None, [], [], info
    pdec = meta.get("pointing_dec_deg")
    if pdec is not None and pointing_dec_deg is not None and abs(float(pdec) - float(pointing_dec_deg)) > 0.05:
        info["reason"] = f"pointing Dec changed ({pdec:.3f} -> {pointing_dec_deg:.3f})"
        return None, [], [], info
    tidx = carry_indices(prev.shape[0], prev.shape[0])
    yp, xp = pixel_map(this_header, meta["header"])
    carried = reproject(np.asarray(prev[tidx[0]:tidx[-1] + 1], np.float32), yp, xp)
    info.update(n_ints=len(tidx), raw=True, from_key=pk + "_V", gap_s=round(gap_s, 2),
                valid_frac=round(float(np.isfinite(carried[-1]).mean()), 3))
    log(f"carry: {len(tidx)} raw V planes from {pk}_V (waited {info['waited_s']} s)")
    return carried, [float(pmjd[i]) for i in tidx], tidx, info


# ----------------------------------------------------------------------------------------------- imaging
def v_images(ms: str, imgdir: str, cfg: dict, threads: int, ntimes: int, name: str = "v") -> float:
    """Dirty Stokes V image per integration (the I residual-image command line with -pol V, no model subtraction)."""
    from . import imaging
    os.makedirs(imgdir, exist_ok=True)
    for f in glob.glob(os.path.join(imgdir, f"{name}-t*.fits")):
        os.remove(f)
    com = imaging._wsclean_common(cfg, threads, "DATA")
    com[com.index("-pol") + 1] = "V"
    cmd = [imaging.WSCLEAN, "-name", os.path.join(imgdir, name), *com, "-niter", "0", "-intervals-out", str(int(ntimes)),
           "-interval", "0", str(int(ntimes)), "-no-update-model-required", ms]
    return imaging.run_cmd(cmd, os.path.join(imgdir, f"{name}.log"), cwd=imgdir)


def prepare_vchunk(cfg: dict, job: dict, i_files: dict, xy_files: dict, window: dict | None, refant, phi,
                   mapping: str = "expected", log=print):
    import numpy as np
    from . import vms
    key = job["key"]; sv = svcfg(cfg)
    wdir = vwork_dir(cfg, key)
    tdir = os.path.join(cfg["h20"]["templates"], job["template_sig"])
    sig = json.load(open(os.path.join(tdir, "signature.json")))
    if sig.get("sig") not in (None, job["template_sig"]):
        raise ValueError(f"template dir {tdir} holds signature {sig.get('sig')}, job wants {job['template_sig']}")
    bcal = os.path.join(cfg["h20"]["cal"], job["bcal"])
    if not os.path.isdir(bcal):
        raise FileNotFoundError(f"bcal table {bcal} not on h20")
    antpos = np.load(os.path.join(tdir, "antpos_itrf.npy"))
    nc = int(window["n_carry"]) if window else 0
    tmpl = vms.template4(tdir, nc, log)
    out = os.path.join(wdir, "core4.ms")
    info = vms.write_ms4(i_files, xy_files, tmpl, out, bcal, antpos, float(cfg["imaging"]["minuv_m"]),
                         cfg["imaging"].get("flag_freq_mhz"), prev_i=window["prev_i"] if window else None,
                         prev_xy=window["prev_xy"] if window else None, n_carry=nc, refant=refant, phi=phi,
                         cross_mapping=mapping, block=int(sv.get("write_block_ints", 8)),
                         xy_tol_s=float(sv["xpol_time_tol_s"]), log=log)
    _atomic_json(os.path.join(wdir, "msinfo_v.json"),
                 dict(key=key, stamp=job["stamp"], i_files=i_files, xy_files=xy_files, bcal=bcal, template=tmpl,
                      refant=refant, window=dict(window, prev_injection=window.get("prev_injection")) if window else None,
                      info={k: v for k, v in info.items() if k != "mjd"}))
    return out, info


def _template_freq(cfg: dict, job: dict):
    from casacore.tables import table
    sp = table(os.path.join(cfg["h20"]["templates"], job["template_sig"], "core.ms", "SPECTRAL_WINDOW"), ack=False)
    try:
        return sp.getcol("CHAN_FREQ")[0]
    finally:
        sp.close()


def _i_job_pending(cfg: dict, key: str) -> bool:
    inc = os.path.join(cfg["h20"]["incoming"], key)
    if os.path.exists(os.path.join(cfg["h20"]["out"], key[:10], key, "DONE")):
        return False
    return os.path.exists(os.path.join(inc, "job.json")) or bool(glob.glob(os.path.join(inc, "job.claimed.*")))


# ----------------------------------------------------------------------------------------------- the chunk
def run_vchunk(cfg: dict, claim: str, slot: str = "1", degrade: int = 0) -> dict:
    import numpy as np
    from . import carry, detect, imaging, vms, vproducts, xyphase
    from . import products as P
    from .worker import _flag_frac, prev_injection_in_cube, safe_rm, safe_roots, window_tests
    job = json.load(open(claim))
    key = job["key"]; stamp = stamp_iso(job["stamp"]); worker = f"{HOST}/v{slot}"
    log = lambda m: _log(f"[{worker} {key}_V]", m)        # noqa: E731
    started = utcnow(); T0 = time.time()
    sv = svcfg(cfg); h = cfg["h20"]; threads = int(sv.get("threads_per_worker", 12))
    roots = safe_roots(cfg)
    wdir = vwork_dir(cfg, key); imgdir = os.path.join(wdir, "img")
    for sub in ("core4.ms", "img"):                       # a re-run: keep raw/, xpol/ and claim.json
        p = os.path.join(wdir, sub)
        if os.path.exists(p) and not safe_rm(p, roots, log):
            shutil.rmtree(p, ignore_errors=True)
    os.makedirs(imgdir, exist_ok=True)
    os.chdir(wdir)
    outdir = vbundle_dir(cfg, stamp, key); os.makedirs(outdir, exist_ok=True)
    for f in ("DONE", "chunk.json"):
        if os.path.exists(os.path.join(outdir, f)):
            os.remove(os.path.join(outdir, f))
    for p in vcube_paths(cfg, key):
        if os.path.exists(p):
            os.remove(p)
    T = Timer(cfg, slot, key + "_V")
    chunk = base_chunk(cfg, job, worker, "running", "", started, degrade_level=degrade)
    min_sb = int((cfg.get("feeder") or {}).get("min_subbands", 12))
    try:
        # ---- inputs: production files (hard links) + cross-hand files matched on the DATA time
        i_files = i_files_of(cfg, key, job)
        if len(i_files) < min_sb:
            raise FileNotFoundError(f"only {len(i_files)} of {len(job.get('files') or [])} production files on h20")
        try:
            q0 = parse_utc(job["queued_utc"]).timestamp()
        except (KeyError, ValueError):
            q0 = os.path.getmtime(claim)
        tol = float(sv["xpol_time_tol_s"]); itimes: dict = {}
        with T("xpol"):
            while True:
                m = vms.match_xpol(list(i_files.values()), xpol_dirs(cfg, key), tol, i_times=itimes)
                if not m["missing"] or time.time() - q0 >= float(sv["xpol_wait_s"]):
                    break
                update_state(cfg, slot, step="xpol-wait", key=key + "_V")
                time.sleep(15)
        xy_files = {sb: link_into(p, os.path.join(wdir, "xpol")) for sb, p in m["matched"].items()}
        chunk["xpol"] = dict(n_matched=len(xy_files), missing_sb=m["missing"], dt_s=m["dt_s"],
                             files={sb: os.path.basename(p) for sb, p in sorted(xy_files.items())},
                             waited_s=T.t.get("xpol"))
        chunk["n_xpol"] = len(xy_files)
        log(f"start: {len(i_files)} production + {len(xy_files)} cross-hand files (missing {m['missing']}), bcal "
            f"{job['bcal']}, template {job['template_sig']}, prev {job.get('prev_stamp')}, degrade {degrade}")
        if len(xy_files) < min_sb:
            chunk.update(status="no_xpol", error=f"{len(xy_files)} cross-hand files matched (< feeder.min_subbands "
                                                 f"{min_sb}) after {T.t.get('xpol')} s")
            raise _Finished()
        # ---- X-Y phase
        tab, tab_err = None, None
        try:
            tab = xyphase.load_table(sv.get("xyphase_dir"))
        except Exception as e:                                   # a broken table: run without, loudly
            tab_err = f"{type(e).__name__}: {e}"
        refant = int(tab["refant"]) if tab and tab.get("refant") is not None else int(sv["default_refant"])
        phi = None
        if tab:
            phi = xyphase.phi_on_grid(tab, _template_freq(cfg, job))
        # the cross-hand mapping the table was solved with wins (a phi measured under the other mapping is meaningless)
        mapping = str((tab or {}).get("cross_mapping") or sv.get("cross_mapping") or "expected")
        # ---- window
        wcfg = cfg["search"].get("window") or {}
        win = None; edge = 0
        if wcfg.get("mode") == "overlap":
            edge = int(wcfg.get("edge_ints", 4))
            if degrade >= int(wcfg.get("max_degrade", 1)):
                log(f"window: degrade {degrade} -> ordinary chunk (joint carry)")
            else:
                win, why = v_window_source(cfg, job, int(cfg["search"]["carry_ints"]) + edge, min_sb)
                if win is None:
                    log(f"window: {why} -> ordinary chunk (joint carry)")
        with T("write"):
            try:
                ms, info = prepare_vchunk(cfg, job, i_files, xy_files, win, refant, phi, mapping, log)
            except ValueError as e:
                if win is None:
                    raise
                log(f"{e} -> ordinary chunk (joint carry)")
                win = None
                ms, info = prepare_vchunk(cfg, job, i_files, xy_files, None, refant, phi, mapping, log)
        applied = bool(info.get("xyphase_applied"))
        chunk["xyphase"] = dict(applied=applied, refant=info.get("refant"), refant_requested=refant,
                                refant_name=None if info.get("refant") is None else int(info["refant"]) + 1,
                                table=(tab or {}).get("_path"), method=(tab or {}).get("method"),
                                created_utc=(tab or {}).get("created_utc"), note=info.get("refant_note"),
                                error=tab_err, cross_mapping=mapping,
                                n_chan_phi=None if phi is None else int(np.size(phi)))
        chunk["xyphase_applied"] = applied
        ncw = int(info.get("n_carry") or 0)
        if not win:
            edge = 0
        ra0, dec0 = info["ra0_deg"], info["dec0_deg"]
        mjd = info["mjd"]; nt = info["ntimes"]
        chunk.update(ntimes=nt - ncw, pointing=dict(dec_deg=round(info["pt_dec_deg"], 4), ra0_deg=round(ra0, 5),
                                                    dec0_deg=round(dec0, 5)),
                     mjd_start=mjd[ncw] - 0.5 * TINT_S / 86400.0, mjd_mid=info["mjd_mid"], dead_ants=info["dead_ants"],
                     missing_chan_frac=info["missing_chan_frac"], writer=info["timings"], data_column="DATA",
                     window=dict(prev_key=win["prev_key"], n_carry=ncw, edge_ints=edge,
                                 prev_xy_missing_sb=info.get("prev_xy_missing_sb")) if win else None)
        # ---- V injections (this chunk's; the previous chunk's where it falls inside the window)
        inj = v_injection_for(cfg, stamp, job.get("dec_pointing_deg", info["pt_dec_deg"]))
        if inj:
            with T("inject"):
                chunk["injection"] = dict(inj, **vms.inject_v_ms(ms, inj, cfg, "DATA", log, offset=ncw))
        if win and win.get("prev_injection"):
            with T("inject_prev"):
                pinj = win["prev_injection"]
                r = vms.inject_v_ms(ms, pinj, cfg, "DATA", log, offset=ncw - (nt - ncw))
                chunk["window"]["prev_injection"] = dict(id=pinj.get("id"), ints=[d["t"] for d in r["ints"]])
        if cfg["imaging"].get("aoflagger", True):
            with T("aoflagger"):
                aolog = os.path.join(wdir, "aoflagger.log")
                imaging.aoflagger(ms, threads, "DATA", aolog)
                with open(aolog, errors="replace") as f:      # AOFlagger 2.x reports a strategy exception, exits 0
                    if "exception occured" in f.read().lower():
                        raise RuntimeError(f"AOFlagger failed (exception in {aolog}); the MS is not flagged")
        ff = _flag_frac(ms, float(cfg["imaging"]["minuv_m"]))
        if ff < float(info.get("flag_frac_writer") or 0.0) - 0.005:
            # AOFlagger replaced the writer's flags (2.13 does; h20's 2.10 ORs them): flag the zeroed visibilities again
            with T("reflag"):
                rf = vms.restore_zero_flags(ms)
            chunk["flags_restored"] = dict(flag_frac_after_aoflagger=round(ff, 4), reflagged_frac=round(rf, 4))
            log(f"AOFlagger dropped the writer's flags ({ff:.3f} < {info['flag_frac_writer']:.3f}): re-flagged {rf:.3f}")
            ff = _flag_frac(ms, float(cfg["imaging"]["minuv_m"]))
        chunk["flag_frac"] = round(ff, 4)
        log(f"flagged fraction (|uv| >= {cfg['imaging']['minuv_m']} m) {chunk['flag_frac']:.3f}")
        with T("vimage"):
            v_images(ms, imgdir, cfg, threads, nt)
        widths = tuple(int(w) for w in vproducts.vcfg(cfg)["widths"])
        with T("cube"):
            cube, hdr = imaging.build_cube(imgdir, mjd, nt, name="v")
            for f in glob.glob(os.path.join(imgdir, "v-t*.fits")):
                os.remove(f)
            noise = imaging.cube_noise(cube, hdr, cfg, windows=widths)
            chunk["noise_proc"] = noise
            pm = noise.get("plane_mad_mjy")
            if pm is None or not np.isfinite(pm) or pm > MAX_PLANE_MAD_MJY:
                raise RuntimeError(f"V cube plane MAD {pm} mJy > {MAX_PLANE_MAD_MJY} (calibration failure?)")
            meta = dict(key=key, stamp=stamp, stokes="V", header=hdr, mjd=mjd[ncw:], pointing_dec_deg=info["pt_dec_deg"],
                        ra0_deg=ra0, dec0_deg=dec0, data_column="DATA", shape=list(cube[ncw:].shape),
                        window_n_carry=ncw, injection=inj, xyphase_applied=applied)
            npy, js = vcube_paths(cfg, key)
            imaging.save_cube(cube[ncw:], meta, npy, js)      # this chunk's planes RAW (the next chunk's carry)
        log(f"V cube: plane MAD {noise['plane_mad_mjy']:.2f} mJy, adjacent-diff {noise['adjdiff_mjy']:.2f} mJy, sym D "
            f"{noise['sym_mad_mjy']}" + (f"; window of {nt} = {ncw} carried + {nt - ncw}" if win else ""))
        if win:
            with T("detrend"):
                fitp = np.zeros(nt, bool); fitp[edge:nt - edge] = True
                cube = detect.detrend_cube(cube, **carry.detrend_kw(cfg), fit_planes=fitp)
            chunk["detrended"] = "window"
            big, bmjd, psrc, ncarry = cube, [float(x) for x in mjd], [("this", i) for i in range(nt)], ncw
            cinfo = dict(mode="window", from_stamp=job.get("prev_stamp"), prev_key=win["prev_key"] + "_V", n_ints=ncw,
                         edge_ints=edge)
        else:
            with T("carry"):
                carried, cmjd, ctidx, cinfo = load_prev_v(cfg, job, hdr, mjd, info["pt_dec_deg"], log=log,
                                                          on_wait=lambda: update_state(cfg, slot, step="carry-wait"))
            with T("detrend"):
                cube, carried, cmjd, ctidx, chunk["detrended"] = carry.detrend_for_search(
                    cube, carried, cmjd, ctidx, cinfo, int(cfg["search"]["carry_ints"]), carry.detrend_kw(cfg), log=log)
            big, bmjd, psrc, ncarry = carry.assemble(cube, mjd, carried, cmjd, ctidx)
            del carried
        pinj_cube = None
        try:
            if win and ncarry:
                off = ncw - (nt - ncw)
                pinj_cube = prev_injection_in_cube(win.get("prev_injection"), [p - off for p in range(ncarry)])
            elif ncarry and job.get("prev_stamp"):
                pm_ = json.load(open(vcube_paths(cfg, stamp_key(job["prev_stamp"]))[1]))
                pinj_cube = prev_injection_in_cube(pm_.get("injection"),
                                                   [t if w == "prev" else None for w, t in psrc[:ncarry]])
            if pinj_cube is not None:
                src_inj = (win or {}).get("prev_injection") if win else pm_.get("injection")
                pinj_cube["sign"] = (src_inj or {}).get("sign", 1)
        except Exception as e:
            log(f"prev injection: {type(e).__name__}: {e}")
        chunk["carry"] = dict(from_stamp=cinfo.get("from_stamp"), n_ints=ncarry) if ncarry else None
        chunk["carry_info"] = cinfo
        prevkey = stamp_key(job["prev_stamp"]) if job.get("prev_stamp") else None
        prev_ms = os.path.join(vwork_dir(cfg, prevkey), "core4.ms") if prevkey else None
        prev_ms = prev_ms if prev_ms and os.path.isdir(prev_ms) else None
        wedge = int(wcfg.get("edge_ints", 4)) if wcfg.get("mode") == "overlap" else 0
        pw = prev_window_v(cfg, job) if wedge else False
        prev_def = bool(win) if pw is None else pw
        if not win and ncarry != int(cfg["search"]["carry_ints"]):
            prev_def = False
        test_kw = window_tests(len(bmjd), ncarry, wedge, bool(win), prev_def)
        chunk["tests"] = dict(test_kw, prev_window=pw) if test_kw else None
        # flux scale = the I chunk's (same data, same calibration) when its cube is already saved, else the default
        icj = os.path.join(h["cubes"], key + ".json")
        fs, fs_src = float(cfg["imaging"]["fluxscale_default"]), "default"
        try:
            v = float(json.load(open(icj)).get("fluxscale"))
            if 0.05 < v < 5:
                fs, fs_src = v, "i_chunk"
        except (OSError, ValueError, TypeError):
            pass
        chunk["fluxscale"] = dict(value=fs, source=fs_src, used_default=fs_src == "default")
        ipsf = os.path.join(h["work"], key, "img", "deep-psf.fits")

        def i_cubes():
            """The I residual cubes for the I products; waits (bounded) while the I chunk is still being processed."""
            t1 = time.time(); waited = 0.0
            while not os.path.exists(icj) and _i_job_pending(cfg, key) and time.time() - t1 < float(sv["i_cube_wait_s"]):
                update_state(cfg, slot, step="i-cube-wait", key=key + "_V")
                time.sleep(10)
            waited = round(time.time() - t1, 1)
            ic = vproducts.ICubes(h["cubes"], key, prevkey)
            chunk["i_cube"] = dict(available=ic.available, waited_s=waited, cubes=ic.info())
            return ic

        def i_events():
            """The Stokes I events (kept + rejected) of this chunk and the previous one, support for the V moving
            test (user decision 2026-12-13); waits (bounded) while the I chunk is still being processed."""
            t1 = time.time()
            idone = os.path.join(h["out"], key[:10], key, "DONE")
            while not os.path.exists(idone) and _i_job_pending(cfg, key) \
                    and time.time() - t1 < float(sv.get("i_bundle_wait_s", 600)):
                update_state(cfg, slot, step="i-bundle-wait", key=key + "_V")
                time.sleep(10)
            this = P._bundle_events(os.path.join(h["out"], key[:10], key)) if os.path.exists(idone) else []
            prev = P._bundle_events(os.path.join(h["out"], prevkey[:10], prevkey)) if prevkey else []
            chunk["i_bundle"] = dict(available=os.path.exists(idone), waited_s=round(time.time() - t1, 1),
                                     n_events=len(this), n_events_prev=len(prev))
            return this + prev

        ctx = dict(cfg=cfg, job=job, stamp=stamp, key=key, outdir=outdir, cube=big, n_carry=ncarry, mjd=bmjd,
                   test_kw=test_kw, phase_mjd_mid=info["mjd_mid"], header=hdr, plane_src=psrc,
                   ms={"this": ms, "prev": None if win else prev_ms}, fluxscale=fs,
                   psf_fits=ipsf if os.path.exists(ipsf) else None, injection=chunk.get("injection") if inj else None,
                   prev_injection=pinj_cube, prev_outdir=vbundle_dir(cfg, job["prev_stamp"], prevkey) if prevkey else None,
                   i_cubes=i_cubes, i_events=i_events, log=log)
        with T("products_total"):
            res = vproducts.run(ctx) or {}
        for k, v in res.items():
            if k == "timings" and isinstance(v, dict):
                continue
            if k not in PROTECTED:
                chunk[k] = v
        if chunk.get("injection") and "injection_recovered" in res:
            chunk["injection"]["recovered"] = res.get("injection_recovered")
            chunk["injection"]["event_id"] = res.get("injection_event")
        chunk.setdefault("sigma_mjy", noise["sym_mad_mjy"])
        chunk.setdefault("i_cube", None)
        chunk.setdefault("i_bundle", None)
        chunk["status"] = "done"
        T.t.update({k: v for k, v in (res.get("timings") or {}).items()})
    except _Finished:
        log(f"{chunk['status']}: {chunk.get('error')}")
    except Exception as e:
        tb = traceback.format_exc()
        log(f"FAILED: {type(e).__name__}: {e}\n{tb}")
        chunk["status"] = "failed"
        chunk["error"] = f"{type(e).__name__}: {e}\n" + "".join(traceback.format_tb(e.__traceback__)[-4:])
    T.t["total"] = round(time.time() - T0, 1)
    chunk["timings"] = T.t
    write_result(cfg, chunk)
    log("TIMING " + " ".join(f"{k}={v}" for k, v in T.t.items()) + f" status={chunk['status']}")
    return chunk


class _Finished(Exception):
    """A chunk ends early with a non-failure status (no_xpol)."""


# ----------------------------------------------------------------------------------------------- supervisor
def _pid_is_vworker(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return b"dsart.slowtrans.vworker" in f.read()
    except OSError:
        return False


def queued_vjobs(cfg: dict) -> list:
    """(key, path, queued_epoch) of unclaimed V jobs, oldest chunk first: incoming/<key>/job_v.json and the re-queued
    work/<key>_V/job_v.json of chunks whose incoming dir is gone."""
    out = {}
    cands = [(os.path.basename(os.path.dirname(p)), p) for p in glob.glob(os.path.join(cfg["h20"]["incoming"], "*", "job_v.json"))]
    for p in glob.glob(os.path.join(cfg["h20"]["work"], "*_V", "job_v.json")):
        m = KEYV_RE.match(os.path.basename(os.path.dirname(p)))
        if m:
            cands.append((m.group(1), p))
    for key, p in cands:
        if not KEY_RE.match(key) or key in out:
            continue
        try:
            q = os.path.getmtime(p)
            j = json.load(open(p))
            if j.get("queued_utc"):
                q = parse_utc(j["queued_utc"]).timestamp()
        except Exception:
            continue
        out[key] = (key, p, q)
    return sorted(out.values())


def claim_v(cfg: dict, key: str, path: str, slot: str) -> str | None:
    """Atomic rename job_v.json -> job_v.claimed.<host>.<pid>, then hard-link the inputs and write
    work/<key>_V/claim.json (the child's job). Returns the claim.json path or None if someone else won."""
    dst = os.path.join(os.path.dirname(path), f"job_v.claimed.{HOST}.{os.getpid()}")
    try:
        os.rename(path, dst)
    except FileNotFoundError:
        return None
    job = json.load(open(dst))
    os.makedirs(vwork_dir(cfg, key), exist_ok=True)
    links = link_inputs(cfg, job)
    c = dict(job, claim=dst, host=HOST, pid=os.getpid(), slot=str(slot), claimed_utc=utcnow(),
             n_linked=sum(1 for v in links.values() if v))
    cj = os.path.join(vwork_dir(cfg, key), "claim.json")
    _atomic_json(cj, c)
    return cj


def _strip_claim(js: dict) -> dict:
    return {k: v for k, v in js.items() if k not in ("claim", "host", "pid", "slot", "claimed_utc", "n_linked")}


def recover_stale(cfg: dict, log) -> None:
    """V claims left by a dead supervisor on this host (no V DONE): re-queue (attempts + 1) or fail after MAX_ATTEMPTS."""
    for cj in glob.glob(os.path.join(cfg["h20"]["work"], "*_V", "claim.json")):
        m = KEYV_RE.match(os.path.basename(os.path.dirname(cj)))
        if not m:
            continue
        key = m.group(1)
        try:
            js = json.load(open(cj))
        except Exception:
            continue
        if js.get("host") != HOST:
            continue
        pid = int(js.get("pid") or 0)
        if pid == os.getpid() or _pid_is_vworker(pid) or os.path.exists(vdone_path(cfg, key)):
            continue
        job = _strip_claim(js)
        job["attempts"] = int(job.get("attempts", 0)) + 1
        inc_claim = js.get("claim") or ""
        if job["attempts"] > MAX_ATTEMPTS:
            write_result(cfg, base_chunk(cfg, job, f"{HOST}/v-", "failed",
                                         f"abandoned after {MAX_ATTEMPTS} interrupted attempts"))
            if os.path.exists(inc_claim):
                with contextlib.suppress(OSError):
                    os.rename(inc_claim, inc_claim.replace("job_v.claimed.", "job_v.abandoned."))
            os.rename(cj, cj.replace("claim.json", "claim.abandoned.json"))
            log(f"{key}_V: abandoned after {MAX_ATTEMPTS} attempts")
            continue
        inc = os.path.join(cfg["h20"]["incoming"], key)
        target = os.path.join(inc, "job_v.json") if os.path.isdir(inc) else os.path.join(vwork_dir(cfg, key), "job_v.json")
        tmp = os.path.join(os.path.dirname(target), ".job_v.json.requeue")
        with open(tmp, "w") as f:
            json.dump(job, f, indent=1)
        os.replace(tmp, target)
        if os.path.exists(inc_claim) and inc_claim != target:
            os.remove(inc_claim)
        os.remove(cj)
        log(f"{key}_V: re-queued interrupted claim (attempt {job['attempts']}) -> {target}")


def retention(cfg: dict, log, running=()) -> dict:
    """The I worker's retention rules (retention.*) applied to the V outputs only: work/<key>_V 2 h after the V DONE
    (24 h without one), cubes/<key>_V.* after h20_cube_hours, out/<date>/<key>_V after h20_bundle_days. Paths without
    the _V suffix are never matched; every delete goes through worker.safe_rm (/dataz/slowtrans/{work,cubes,out})."""
    from .worker import SAFE_SUBDIRS, safe_rm, safe_roots
    r = cfg["retention"]; h = cfg["h20"]; roots = safe_roots(cfg); now = time.time()
    if len(roots) != len(SAFE_SUBDIRS):
        log("V retention disabled: h20 dirs are not /dataz/slowtrans/...")
        return {}
    raw_s = float(r["h20_raw_hours"]) * 3600; cube_s = float(r["h20_cube_hours"]) * 3600
    bund_s = float(r["h20_bundle_days"]) * 86400; stale_s = 24 * 3600
    n = dict(work=0, cubes=0, bundles=0)
    live = set(running or ())

    def age(p):
        try:
            return now - os.path.getmtime(p)
        except OSError:
            return None
    for d in glob.glob(os.path.join(h["work"], "*_V")):
        m = KEYV_RE.match(os.path.basename(d))
        if not m or not os.path.isdir(d) or m.group(1) in live:
            continue
        key = m.group(1)
        try:
            js = json.load(open(os.path.join(d, "claim.json")))
            if js.get("host") == HOST and _pid_is_vworker(int(js.get("pid") or 0)) and not os.path.exists(vdone_path(cfg, key)):
                continue                              # claimed by a live supervisor, not finished
        except (OSError, ValueError):
            pass
        if os.path.exists(os.path.join(d, "job_v.json")):
            continue                                  # re-queued, waiting for a slot
        a_done = age(vdone_path(cfg, key))
        drop = a_done > raw_s if a_done is not None else (age(d) or 0) > stale_s
        if drop and safe_rm(d, roots, log):
            n["work"] += 1
    for f in glob.glob(os.path.join(h["cubes"], "*_V.*")):
        b = os.path.basename(f)
        if CUBEV_RE.match(b) and (age(f) or 0) > cube_s and safe_rm(f, roots, log):
            n["cubes"] += 1
    for dd in glob.glob(os.path.join(h["out"], "*")):
        if not DATE_RE.match(os.path.basename(dd)) or not os.path.isdir(dd):
            continue
        for b in glob.glob(os.path.join(dd, "*_V")):
            m = KEYV_RE.match(os.path.basename(b))
            if not m or m.group(1) in live:
                continue
            a = age(os.path.join(b, "DONE"))
            if (a if a is not None else (age(b) or 0) - stale_s) > bund_s and safe_rm(b, roots, log):
                n["bundles"] += 1
    if any(n.values()):
        log(f"V retention: removed {n}")
    return n


def supervisor(cfg: dict, n_workers: int) -> None:
    from .vms import xpol_ready
    log = lambda m: _log(f"[{HOST} vsupervisor]", m)     # noqa: E731
    sv = svcfg(cfg)
    for k in ("incoming", "work", "cubes", "out", "state"):
        os.makedirs(cfg["h20"][k], exist_ok=True)
    tmpdir = os.path.join(cfg["h20"]["root"], "tmp"); os.makedirs(tmpdir, exist_ok=True)
    threads = int(sv.get("threads_per_worker", 12))
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = str(threads)
    env.setdefault("MKL_INTERFACE_LAYER", "GNU,LP64")
    slots = {str(i): None for i in range(1, n_workers + 1)}
    stop = {"flag": False}

    def _term(signum, frame):
        stop["flag"] = True
    signal.signal(signal.SIGTERM, _term); signal.signal(signal.SIGINT, _term)
    update_state(cfg, None, supervisor_pid=os.getpid(), supervisor_started=utcnow(), config_hash=cfg["_hash"],
                 n_workers=n_workers, workers={}, supervisor_stopped=None, enabled=bool(sv.get("enabled")))
    for s in slots:
        update_state(cfg, s, pid=None, key=None, step="idle", since=utcnow())
    recover_stale(cfg, log)
    log(f"started: {n_workers} V workers x {threads} threads, config {cfg['_path']} ({cfg['_hash']}); "
        f"stokes_v.enabled {sv.get('enabled')} (jobs are written by the feeder only when enabled)")
    last_ret = 0.0
    files_cache: dict = {}
    while not stop["flag"]:
        now = time.time()
        for s, run in slots.items():
            if run is None:
                continue
            rc = run["proc"].poll()
            if rc is None and now - run["t0"] > CHUNK_TIMEOUT_S:
                log(f"{run['key']}_V: timeout after {CHUNK_TIMEOUT_S} s, killing pid {run['proc'].pid}")
                with contextlib.suppress(Exception):
                    os.killpg(run["proc"].pid, signal.SIGKILL)
                rc = run["proc"].wait()
            if rc is None:
                continue
            dur = round(time.time() - run["t0"], 1)
            status = "?"
            if not os.path.exists(vdone_path(cfg, run["key"])):
                job = _strip_claim(json.load(open(run["claim"])))
                write_result(cfg, base_chunk(cfg, job, f"{HOST}/v{s}", "failed", f"V worker process exited {rc} without a result"))
                status = "failed (crash)"
            else:
                with contextlib.suppress(Exception):
                    status = json.load(open(os.path.join(os.path.dirname(vdone_path(cfg, run["key"])), "chunk.json")))["status"]
            log(f"{run['key']}_V: finished on slot {s} in {dur} s, status {status}, rc {rc}")
            update_state(cfg, s, pid=None, key=None, step="idle", since=utcnow(), last_key=run["key"] + "_V",
                         last_duration_s=dur, last_status=status, last_finished_utc=utcnow())
            slots[s] = None
        free = [s for s, r in slots.items() if r is None]
        jobs = queued_vjobs(cfg) if free else []
        if jobs:
            oldest_wait = now - min(q for _, _, q in jobs)
            degrade = 1 if oldest_wait > DEGRADE_AFTER_S else 0
            update_state(cfg, None, queue=dict(n_queued=len(jobs), oldest_wait_s=round(oldest_wait), degrade=degrade))
            for s in free:
                while jobs:
                    key, path, q = jobs.pop(0)
                    age = now - q
                    if age > float(sv["max_lag_minutes"]) * 60:
                        c = claim_v(cfg, key, path, s)
                        if c:
                            job = _strip_claim(json.load(open(c)))
                            write_result(cfg, base_chunk(cfg, job, f"{HOST}/v{s}", "skipped_lag",
                                                         f"V worker behind: job queued {age / 60:.0f} min ago "
                                                         f"(> stokes_v.max_lag_minutes {sv['max_lag_minutes']})"))
                            log(f"{key}_V: skipped_lag ({age / 60:.0f} min)")
                        continue
                    if key not in files_cache:
                        with contextlib.suppress(Exception):
                            files_cache[key] = json.load(open(path)).get("files") or []
                    names = files_cache.get(key) or []
                    if names and age < float(sv["xpol_wait_s"]) and \
                            xpol_ready([os.path.join("/x", f) for f in names], xpol_dirs(cfg, key)) < len(names):
                        continue                      # cross-hand files not all on h20 yet: try the next job
                    c = claim_v(cfg, key, path, s)
                    if c is None:
                        continue
                    files_cache.pop(key, None)
                    cmd = [sys.executable, "-u", "-m", "dsart.slowtrans.vworker", "--chunk", c, "--slot", s,
                           "--degrade", str(degrade)]
                    proc = subprocess.Popen(cmd, env=env, cwd=tmpdir, start_new_session=True)
                    slots[s] = dict(proc=proc, key=key, claim=c, t0=time.time())
                    update_state(cfg, s, pid=proc.pid, key=key + "_V", step="starting", since=utcnow())
                    log(f"{key}_V: claimed -> slot {s} (pid {proc.pid}, degrade {degrade}, {len(jobs)} still queued)")
                    break
        elif free:
            update_state(cfg, None, queue=dict(n_queued=0, oldest_wait_s=0, degrade=0))
        if now - last_ret > RETENTION_EVERY_S:
            last_ret = now
            try:
                retention(cfg, log, running={r["key"] for r in slots.values() if r})
            except Exception as e:
                log(f"V retention error: {type(e).__name__}: {e}")
        time.sleep(POLL_S)
    log("stopping: terminating running V chunks (their claims are re-queued at the next start)")
    for s, run in slots.items():
        if run is not None:
            with contextlib.suppress(Exception):
                os.killpg(run["proc"].pid, signal.SIGTERM)
    t_end = time.time() + 20
    for s, run in slots.items():
        if run is not None:
            with contextlib.suppress(Exception):
                run["proc"].wait(timeout=max(1, t_end - time.time()))
    update_state(cfg, None, supervisor_pid=None, supervisor_stopped=utcnow())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=None, help="parallel V chunk workers (default stokes_v.n_workers)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--chunk", help="run one claim.json (child mode)")
    ap.add_argument("--slot", default="1")
    ap.add_argument("--degrade", type=int, default=0)
    ap.add_argument("--retention-once", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.chunk:
        try:
            run_vchunk(cfg, a.chunk, a.slot, a.degrade)
        except Exception:
            traceback.print_exc()
            try:
                job = _strip_claim(json.load(open(a.chunk)))
                if not os.path.exists(vdone_path(cfg, job["key"])):
                    write_result(cfg, base_chunk(cfg, job, f"{HOST}/v{a.slot}", "failed", traceback.format_exc()))
            except Exception:
                traceback.print_exc()
            return 1
        return 0
    if a.retention_once:
        retention(cfg, lambda m: _log("[vretention]", m))
        return 0
    supervisor(cfg, a.workers or int(svcfg(cfg).get("n_workers", 2)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
