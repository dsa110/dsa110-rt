"""h20 slow-transient worker (DESIGN.md §Worker).

    python -m dsart.slowtrans.worker --workers 2          # supervisor (systemd --user dsart_slowtrans_worker)
    python -m dsart.slowtrans.worker --chunk CLAIM [--slot N] [--degrade L]   # one chunk (spawned per job)

The supervisor claims jobs oldest first by atomically renaming incoming/<key>/job.json -> job.claimed.<host>.<pid>
and runs each chunk in a fresh child process (a crash, a segfault in casacore or a hung tool can never take the loop
down; memory is returned after every chunk). Per chunk: write MS (msprep) -> [inject] -> AOFlagger -> NVSS mask ->
deep CLEAN -> [selfcal -> deep CLEAN on CORRECTED_DATA] -> flux-scale bootstrap -> peel-lite -> residual images ->
cube -> carry -> products.run(ctx) -> chunk.json -> DONE (last). Any exception -> chunk.json status 'failed' + DONE.

Behind (oldest queued job waited > 20 min): skip selfcal; > 30 min: also ctx['skip_outriggers'] = True.
Retention (retention.*) runs every 10 min and only ever deletes inside /dataz/slowtrans/{incoming,work,cubes,out}.
Status for the feeder / web: /dataz/slowtrans/state/workers.json.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import fcntl
import glob
import json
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
SAFE_PARENT = "/dataz/slowtrans"            # retention never deletes outside SAFE_PARENT/{incoming,work,cubes,out}
SAFE_SUBDIRS = ("incoming", "work", "cubes", "out")
BEHIND_SKIP_SELFCAL_S = 20 * 60
BEHIND_SKIP_OUTRIGGERS_S = 30 * 60
CHUNK_TIMEOUT_S = 45 * 60
CARRY_WAIT_S = 600
RETENTION_EVERY_S = 600
POLL_S = 5
MAX_ATTEMPTS = 2
MAX_PLANE_MAD_MJY = 50.0        # typical 1.1-2 mJy; above this the cube is garbage (diverged CLEAN, bad cal)
KEY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{6}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CUBE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{6}\.(npy|json)$")
PROTECTED = {"stamp", "key", "status", "error", "worker", "config_hash", "started_utc", "finished_utc", "timings",
             "injection", "pointing", "template_sig", "bcal"}


def utcnow() -> str:
    return _dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S")


def _log(prefix: str, msg: str) -> None:
    print(f"{utcnow()} {prefix} {msg}", flush=True)


# ----------------------------------------------------------------------------------------------- state file
def update_state(cfg: dict, slot: str | None = None, **fields) -> None:
    """Read-modify-write state/workers.json under an flock (supervisor + children write it)."""
    sd = cfg["h20"]["state"]
    try:
        os.makedirs(sd, exist_ok=True)
        path = os.path.join(sd, "workers.json")
        with open(os.path.join(sd, ".workers.lock"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                st = json.load(open(path))
            except Exception:
                st = {}
            st.setdefault("workers", {})
            st["host"] = HOST; st["updated_utc"] = utcnow()
            if slot is None:
                st.update(fields)
            else:
                w = st["workers"].setdefault(str(slot), {})
                w.update(fields)
            tmp = path + f".tmp{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(st, f, indent=1, default=str)
            os.replace(tmp, path)
    except Exception as e:     # status reporting must never break processing
        print(f"{utcnow()} state update failed: {e}", flush=True)


# ----------------------------------------------------------------------------------------------- paths
def bundle_dir(cfg: dict, stamp: str, key: str) -> str:
    return os.path.join(cfg["h20"]["out"], parse_utc(stamp).strftime("%Y-%m-%d"), key)


def done_path(cfg: dict, key: str) -> str:
    return os.path.join(cfg["h20"]["out"], key[:10], key, "DONE")


def _atomic_json(path: str, obj) -> None:
    from .msprep import _json_default
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def write_result(cfg: dict, chunk: dict) -> None:
    """chunk.json then DONE (last)."""
    od = bundle_dir(cfg, chunk["stamp"], chunk["key"])
    os.makedirs(od, exist_ok=True)
    chunk["finished_utc"] = utcnow()
    _atomic_json(os.path.join(od, "chunk.json"), chunk)
    with open(os.path.join(od, "DONE"), "w") as f:
        f.write(chunk["finished_utc"] + "\n")


def failed_chunk(cfg: dict, job: dict, worker: str, error: str, started: str | None = None, **extra) -> dict:
    c = dict(stamp=stamp_iso(job["stamp"]), key=job["key"], status="failed", error=error[-4000:],
             config_hash=cfg.get("_hash"), job_config_hash=job.get("config_hash"), worker=worker,
             started_utc=started or utcnow(), n_subbands=len(job.get("files") or []), bcal=job.get("bcal"),
             bcal_dec_deg=job.get("bcal_dec_deg"), template_sig=job.get("template_sig"),
             sun_sep_deg=job.get("sun_sep_deg"), injection=job.get("injection"), timings={})
    c.update(extra)
    return c


# ----------------------------------------------------------------------------------------------- safe delete
def safe_roots(cfg: dict) -> list:
    roots = []
    for sub in SAFE_SUBDIRS:
        r = os.path.realpath(cfg["h20"][sub])
        if r == os.path.join(SAFE_PARENT, sub):
            roots.append(r)
    return roots


def safe_rm(path, roots: list, log=print) -> bool:
    """Delete path only if it is strictly inside one of roots (realpath), never a root itself, never empty."""
    if not path or not isinstance(path, str) or not roots:
        return False
    if os.path.islink(path):
        parent = os.path.realpath(os.path.dirname(path))
        if any(parent == r or parent.startswith(r + os.sep) for r in roots):
            os.unlink(path); return True
        return False
    rp = os.path.realpath(path)
    for r in roots:
        if len(r) > len(SAFE_PARENT) and rp != r and rp.startswith(r + os.sep):
            if os.path.isdir(rp):
                shutil.rmtree(rp, ignore_errors=True)
            elif os.path.exists(rp):
                os.remove(rp)
            return True
    log(f"retention: REFUSED to delete {path!r} (outside {roots})")
    return False


# ----------------------------------------------------------------------------------------------- the chunk
class Timer:
    def __init__(self, cfg, slot, key, log):
        self.cfg, self.slot, self.key, self.log, self.t = cfg, slot, key, log, {}

    @contextlib.contextmanager
    def __call__(self, name):
        update_state(self.cfg, self.slot, key=self.key, step=name, since=utcnow(), pid=os.getpid())
        t0 = time.time()
        try:
            yield
        finally:
            self.t[name] = round(self.t.get(name, 0.0) + time.time() - t0, 1)


def _products_run(ctx: dict) -> dict:
    try:
        from . import products
    except ModuleNotFoundError as e:
        if e.name not in ("dsart.slowtrans.products",):
            raise
        products = None
    if products is None or not hasattr(products, "run"):
        with open(os.path.join(ctx["outdir"], "events.json"), "w") as f:
            json.dump([], f)
        return dict(n_detections=0, n_events=0, n_vetoed=0, products_stub=True)
    return products.run(ctx) or {}


def prev_window(cfg: dict, job: dict):
    """Was the previous chunk imaged as an overlapping window (so it DEFERRED the tests touching its last edge_ints
    planes to this chunk)? True/False from its saved cube metadata, None while it has none (still processing)."""
    if not job.get("prev_stamp"):
        return False
    p = os.path.join(cfg["h20"]["cubes"], stamp_key(job["prev_stamp"]) + ".json")
    try:
        return bool(int(json.load(open(p)).get("window_n_carry") or 0))
    except (OSError, ValueError):
        return None


def window_tests(n_planes: int, n_carry: int, edge: int, window: bool, prev_deferred: bool) -> dict:
    """detect.test_list keywords for overlapping windows (search.window). A window of n_planes = n_carry (the previous
    chunk's last carry_ints + edge_ints integrations) + this chunk: skip tests touching its first `edge` planes, DEFER
    those touching its last `edge` planes that lie inside the next window's interior, and pick up the ones the previous
    window deferred (prev_deferred) - every test is evaluated once, never on a window's edge planes. A joint-carry
    chunk after a window (window False, prev_deferred) picks the deferred tests up from its carried planes."""
    if edge <= 0:
        return {}
    kw = {}
    if window:
        L = n_planes - n_carry                    # this chunk's own planes; the next window starts at plane L
        kw.update(first=edge, defer=(n_planes - edge, L + edge))
    if prev_deferred:
        kw["lead"] = max(0, n_carry - edge)
    return kw


def prev_injection_in_cube(pinj: dict | None, prev_idx: list) -> dict | None:
    """The previous chunk's injection (t0/nint in ITS integrations) in this chunk's cube: prev_idx[p] = the previous
    chunk's integration index of leading plane p (p < n_carry, the window's or the joint carry's planes). Returns
    the injection with t0 relative to THIS chunk's first plane (negative) and nint clipped to the planes present -
    the coordinates group.match_injection uses - or None when none of its integrations is in the cube."""
    if not pinj or pinj.get("ra") is None:
        return None
    t0, n = int(pinj.get("t0", 0)), int(pinj.get("nint", 1))
    ps = [p for p, t in enumerate(prev_idx) if t is not None and t0 <= int(t) < t0 + n]
    if not ps:
        return None
    nc = len(prev_idx)
    return dict(id=pinj.get("id"), ra=float(pinj["ra"]), dec=float(pinj["dec"]), t0=min(ps) - nc,
                nint=max(ps) - min(ps) + 1, prev_t0=t0, prev_nint=n)


def _flag_frac(ms: str, minuv: float) -> float:
    from casacore.tables import table
    import numpy as np
    t = table(ms, ack=False)
    try:
        uvw = t.getcol("UVW"); F = t.getcol("FLAG")
    finally:
        t.close()
    keep = np.hypot(uvw[:, 0], uvw[:, 1]) >= minuv
    return float(F[keep].mean()) if keep.any() else 1.0


def run_chunk(cfg: dict, claim: str, slot: str = "1", degrade: int = 0) -> dict:
    import numpy as np
    from . import carry, detect, imaging, inject, msprep, peel, selfcal
    job = json.load(open(claim))
    key = job["key"]; stamp = stamp_iso(job["stamp"]); worker = f"{HOST}/{slot}"
    pre = f"[{worker} {key}]"
    log = lambda m: _log(pre, m)        # noqa: E731
    started = utcnow(); T0 = time.time()
    h = cfg["h20"]; threads = int(h.get("threads_per_worker", 12))
    roots = safe_roots(cfg)
    wdir = os.path.join(h["work"], key); imgdir = os.path.join(wdir, "img")
    if os.path.exists(wdir):
        safe_rm(wdir, roots, log)
    os.makedirs(imgdir, exist_ok=True)
    os.chdir(wdir)                      # casa*.log files land here (deleted with the work dir)
    outdir = bundle_dir(cfg, stamp, key); os.makedirs(outdir, exist_ok=True)
    for f in ("DONE", "chunk.json"):
        if os.path.exists(os.path.join(outdir, f)):
            os.remove(os.path.join(outdir, f))
    for ext in (".npy", ".json"):      # a re-processed chunk: the next chunk's carry must wait for the NEW cube
        if os.path.exists(os.path.join(h["cubes"], key + ext)):
            safe_rm(os.path.join(h["cubes"], key + ext), roots, log)
    T = Timer(cfg, slot, key, log)
    chunk = failed_chunk(cfg, job, worker, "", started)
    chunk.update(status="running", error=None, degrade_level=degrade)
    log(f"start: {len(job['files'])} sub-bands, bcal {job['bcal']}, template {job['template_sig']}, "
        f"prev {job.get('prev_stamp')}, injection {bool(job.get('injection'))}, degrade {degrade}")
    try:
        # search.window.mode = overlap: image the chunk TOGETHER with the previous chunk's last carry_ints + edge_ints
        # integrations (one model / peel / flux scale for every test that straddles the boundary); otherwise, or when
        # that is impossible (no previous raw, Dec change, gap) or the worker is behind, the ordinary chunk + carry.
        wcfg = cfg["search"].get("window") or {}
        win = None; edge = 0
        if wcfg.get("mode") == "overlap":
            edge = int(wcfg.get("edge_ints", 4))
            if degrade >= int(wcfg.get("max_degrade", 1)):
                log(f"window: degrade {degrade} -> ordinary chunk (joint carry)")
            else:
                win, why = msprep.window_source(cfg, job, int(cfg["search"]["carry_ints"]) + edge)
                if win is None:
                    log(f"window: {why} -> ordinary chunk (joint carry)")
        with T("write"):
            try:
                ms, info = msprep.prepare_chunk(cfg, job, "core", log, window=win)
            except ValueError as e:
                if win is None:
                    raise
                log(f"{e} -> ordinary chunk (joint carry)")
                win = None
                ms, info = msprep.prepare_chunk(cfg, job, "core", log)
        ncw = int(info.get("n_carry") or 0)          # leading integrations of the previous chunk in this MS
        if not win:
            edge = 0
        ra0, dec0 = info["ra0_deg"], info["dec0_deg"]
        mjd = info["mjd"]; nt = info["ntimes"]
        chunk.update(ntimes=nt - ncw, pointing=dict(dec_deg=round(info["pt_dec_deg"], 4), ra0_deg=round(ra0, 5),
                                                    dec0_deg=round(dec0, 5)),
                     mjd_start=mjd[ncw] - 0.5 * TINT_S / 86400.0, mjd_mid=info["mjd_mid"],
                     dead_ants=info["dead_ants"], missing_chan_frac=info["missing_chan_frac"],
                     writer=info["timings"],
                     window=dict(prev_key=win["prev_key"], n_carry=ncw, edge_ints=edge) if win else None)
        inj = job.get("injection")
        if inj:
            with T("inject"):
                chunk["injection"] = dict(inj, **inject.inject_ms(ms, inj, cfg, "DATA", log, offset=ncw))
        if win and win.get("prev_injection"):
            with T("inject_prev"):           # the previous chunk's injection where it falls inside the window
                pinj = win["prev_injection"]
                r = inject.inject_ms(ms, pinj, cfg, "DATA", log, offset=ncw - (nt - ncw))
                chunk["window"]["prev_injection"] = dict(id=pinj.get("id"), ints=[d["t"] for d in r["ints"]])
        if cfg["imaging"].get("aoflagger", True):
            with T("aoflagger"):
                imaging.aoflagger(ms, threads, "DATA", os.path.join(wdir, "aoflagger.log"))
        chunk["flag_frac"] = round(_flag_frac(ms, float(cfg["imaging"]["minuv_m"])), 4)
        log(f"flagged fraction (|uv| >= {cfg['imaging']['minuv_m']} m) {chunk['flag_frac']:.3f}")
        sources = peel.source_list(ra0, dec0, cfg, half_span_deg=0.5 * ((mjd[-1] - mjd[0]) * 86400.0 + TINT_S)
                                   * imaging.SIDEREAL_DEG_PER_DAY / 86400.0)
        sc_src = peel.needs_selfcal(sources, cfg)
        mask = os.path.join(wdir, "nvss_mask.fits")
        with T("mask"):
            chunk["mask"] = imaging.nvss_mask(mask, ra0, dec0, cfg)
        drift = bool(cfg["imaging"].get("drift_model", True))
        deep_model = os.path.join(imgdir, "deep-model.fits")
        # validated on 3C454.3 (2026-12-07T013352: 28 -> 4 events): key absent -> 2.0 Jy, explicit null -> off
        cut_thr = cfg["imaging"].get("peel_cut_model_above_jy", 2.0)
        cut_src = [s for s in sources if s.get("peel") and cut_thr is not None and s["app_jy"] >= float(cut_thr)]

        def model_data(tag, cut_ok=True):
            """MODEL_DATA = deep model x g_t per integration (PB drift), unless drift_model is off. Peeled sources
            above imaging.peel_cut_model_above_jy are cut out of the model (the peel then fits them whole) -- but
            never for the model selfcal solves against (cut_ok=False), which must contain the bright source."""
            if drift:
                with T("drift"):
                    model = deep_model
                    if cut_src and cut_ok:
                        model = os.path.join(imgdir, "deep-model-cut.fits")
                        cut = imaging.cut_model(deep_model, model, cut_src, cfg)
                        chunk.setdefault("model_cut", {})[tag] = cut
                        log(f"model cut ({tag}): {', '.join(cut['sources'])}: {cut['removed_jy']:.3f} Jy of components "
                            f"left to the peel")
                    d = imaging.predict_drift(ms, imgdir, model, mjd, info["mjd_mid"], ra0, dec0, cfg, threads)
                chunk.setdefault("drift", {})[tag] = d
                log(f"drifting model ({tag}): {d['n_comp']} components, flux-weighted g first/last "
                    f"{d['g_fluxweighted_first_last'][0]:.3f}/{d['g_fluxweighted_first_last'][1]:.3f}, "
                    f"models {d['t_models_s']} s, predict {d['t_predict_s']} s")
        def deep(col, tag):
            """Deep CLEAN + divergence guard: one retry with safe gains, then fail the chunk loudly."""
            imaging.deep_clean(ms, imgdir, col, mask, cfg, threads, update_model=not drift)
            chk = imaging.model_check(deep_model)
            if not chk["ok"]:
                log(f"deep CLEAN ({tag}) DIVERGED {chk}; retrying with -gain 0.05 -mgain 0.5")
                imaging.deep_clean(ms, imgdir, col, mask, cfg, threads, update_model=not drift, safe=True)
                chk = dict(imaging.model_check(deep_model), retried=True)
                if not chk["ok"]:
                    chunk.setdefault("deep_check", {})[tag] = chk
                    raise RuntimeError(f"deep CLEAN ({tag}) diverged twice: {chk}")
                log(f"deep CLEAN ({tag}) retry ok: {chk}")
            chunk.setdefault("deep_check", {})[tag] = chk

        with T("deep"):
            deep("DATA", "deep")
        do_selfcal = bool(sc_src) and degrade < 1
        model_data("deep", cut_ok=not do_selfcal)
        column = "DATA"; chunk["selfcal"] = False
        if do_selfcal:
            log(f"selfcal: {', '.join(s['name'] + ' %.1f Jy' % s['app_jy'] for s in sc_src)} in the beam")
            with T("selfcal"):
                chunk["selfcal_info"] = selfcal.selfcal(ms, wdir, log)
                deep("CORRECTED_DATA", "selfcal")
            model_data("selfcal")
            column = "CORRECTED_DATA"; chunk["selfcal"] = True
        elif sc_src:
            chunk["selfcal_info"] = dict(skipped="behind")
            log("selfcal skipped (behind)")
        chunk["data_column"] = column
        with T("fluxscale"):
            fs = imaging.fluxscale(os.path.join(imgdir, "deep-image.fits"), cfg)
        chunk["fluxscale"] = fs
        log(f"fluxscale {fs['value']:.3f} from {fs['n_src']} sources{' (default)' if fs['used_default'] else ''}")
        with T("peel"):
            chunk["peel"] = peel.peel(ms, sources, column, log=log,
                                      ant_above_jy=cfg["imaging"].get("peel_antenna_above_jy", 2.0))
        # app_jy: image units (S x response x fluxscale, as the detect agent's vetoes expect); app_pb_jy: S x response
        # (the convention of the peel / selfcal thresholds)
        chunk["bright_sources"] = [dict(name=s["name"], ra=round(s["ra"], 5), dec=round(s["dec"], 5),
                                        app_jy=round(s["app_jy"] * fs["value"], 3), app_pb_jy=round(s["app_jy"], 3),
                                        r_deg=round(s["r_deg"], 3), peeled=s["peel"], kind=s["kind"],
                                        nvss_mjy=s["nvss_mjy"]) for s in sources]
        with T("residual"):
            imaging.residual_images(ms, imgdir, column, cfg, threads, nt)
        with T("cube"):
            cube, hdr = imaging.build_cube(imgdir, mjd, nt)
            meta = dict(key=key, stamp=stamp, header=hdr, mjd=mjd, pointing_dec_deg=info["pt_dec_deg"],
                        ra0_deg=ra0, dec0_deg=dec0, data_column=column, fluxscale=fs["value"],
                        shape=list(cube.shape), injection=job.get("injection"))   # for the next chunk's match
            noise = imaging.cube_noise(cube, hdr, cfg)
            for f in imaging.residual_files(imgdir):
                os.remove(f)
            for f in glob.glob(os.path.join(imgdir, "res-t*-dirty.fits")):
                os.remove(f)
            chunk["noise_proc"] = noise
            pm = noise.get("plane_mad_mjy")
            if pm is None or not np.isfinite(pm) or pm > MAX_PLANE_MAD_MJY:   # garbage cube: no carry, no products
                raise RuntimeError(f"residual cube plane MAD {pm} mJy > {MAX_PLANE_MAD_MJY} (model/calibration failure)")
            dtr = carry.detrend_mode(cfg)
            if win:
                # save this chunk's own 24 planes RAW (window-imaged), so a next chunk that cannot open a window can
                # still carry them with the joint fit
                imaging.save_cube(cube[ncw:], dict(meta, mjd=mjd[ncw:], shape=list(cube[ncw:].shape), window_n_carry=ncw),
                                  os.path.join(h["cubes"], key + ".npy"), os.path.join(h["cubes"], key + ".json"))
            else:
                if dtr == "linear":   # per-chunk line BEFORE saving: the next chunk carries detrended planes
                    cube = detect.detrend_cube(cube, **carry.detrend_kw(cfg))
                    meta["detrended"] = dtr
                # 'joint': the cube is saved RAW; the next chunk fits one line + boundary step across both chunks
                chunk["detrended"] = dtr
                imaging.save_cube(cube, meta, os.path.join(h["cubes"], key + ".npy"), os.path.join(h["cubes"], key + ".json"))
        log(f"cube: plane MAD {noise['plane_mad_mjy']:.2f} mJy, adjacent-diff {noise['adjdiff_mjy']:.2f} mJy, "
            f"sym D {noise['sym_mad_mjy']}" + (f"; window of {nt} = {ncw} carried + {nt - ncw}" if win else ""))
        if win:
            # one consistently processed window: a robust per-pixel line over all its planes; tests touching the first
            # `edge` planes (the window's own start, where per-window model errors are largest) are not evaluated
            with T("detrend"):      # the line is fitted without the edge planes, subtracted from all
                fitp = np.zeros(nt, bool); fitp[edge:nt - edge] = True
                cube = detect.detrend_cube(cube, **carry.detrend_kw(cfg), fit_planes=fitp)
            chunk["detrended"] = "window"
            big, bmjd, psrc, ncarry = cube, [float(x) for x in mjd], [("this", i) for i in range(nt)], ncw
            cinfo = dict(mode="window", from_stamp=job.get("prev_stamp"), prev_key=win["prev_key"], n_ints=ncw,
                         edge_ints=edge)
        else:
            with T("carry"):
                carried, cmjd, ctidx, cinfo = carry.load_prev(
                    cfg, job, hdr, mjd, info["pt_dec_deg"], wait_s=CARRY_WAIT_S, log=log,
                    on_wait=lambda: update_state(cfg, slot, step="carry-wait", key=key), all_planes=(dtr == "joint"))
            if dtr == "joint":
                with T("detrend"):
                    cube, carried, cmjd, ctidx, chunk["detrended"] = carry.detrend_for_search(
                        cube, carried, cmjd, ctidx, cinfo, int(cfg["search"]["carry_ints"]), carry.detrend_kw(cfg),
                        log=log)
            big, bmjd, psrc, ncarry = carry.assemble(cube, mjd, carried, cmjd, ctidx)
            del carried
        # the previous chunk's injection in this cube's leading planes: flagged as an injection (not an ordinary
        # event) and, for tests the previous window deferred, recovered here (chunk.json prev_injection)
        pinj_cube = None
        try:
            if win and ncarry:
                off = ncw - (nt - ncw)                     # as inject_prev: MS index = previous index + off
                pinj_cube = prev_injection_in_cube(win.get("prev_injection"), [p - off for p in range(ncarry)])
            elif ncarry and job.get("prev_stamp"):
                pm = json.load(open(os.path.join(h["cubes"], stamp_key(job["prev_stamp"]) + ".json")))
                pinj_cube = prev_injection_in_cube(pm.get("injection"),
                                                   [t if w == "prev" else None for w, t in psrc[:ncarry]])
        except Exception as e:                             # never fails a chunk
            log(f"prev injection: {type(e).__name__}: {e}")
        chunk["carry"] = dict(from_stamp=cinfo["from_stamp"], n_ints=ncarry) if ncarry else None
        chunk["carry_info"] = cinfo
        prevkey = stamp_key(job["prev_stamp"]) if job.get("prev_stamp") else None
        prev_ms = os.path.join(h["work"], prevkey, "core.ms") if prevkey else None
        prev_ms = prev_ms if prev_ms and os.path.isdir(prev_ms) else None

        def make_all_ms(which: str = "this") -> str:
            k = key if which == "this" else prevkey
            if not k:
                raise FileNotFoundError("no previous chunk")
            return msprep.make_all_ms(cfg, k, log)

        # test partition between overlapping windows; prev_window is read now (the previous chunk has usually
        # finished by the time this one is imaged); unknown -> it is assumed to have been a window like this one
        wedge = int(wcfg.get("edge_ints", 4)) if wcfg.get("mode") == "overlap" else 0
        pw = prev_window(cfg, job) if wedge else False
        prev_def = bool(win) if pw is None else pw
        if not win and ncarry != int(cfg["search"]["carry_ints"]):
            prev_def = False                     # joint carry with a partial previous footprint: nothing to pick up
        test_kw = window_tests(len(bmjd), ncarry, wedge, bool(win), prev_def)
        chunk["tests"] = dict(test_kw, prev_window=pw) if test_kw else None
        ctx = dict(cfg=cfg, job=job, stamp=stamp, key=key, outdir=outdir, cube=big, n_carry=ncarry, mjd=bmjd,
                   test_kw=test_kw, phase_mjd_mid=info["mjd_mid"],
                   header=hdr, plane_src=psrc, ms={"this": ms, "prev": None if win else prev_ms}, data_column=column,
                   fluxscale=fs["value"], bright_sources=chunk["bright_sources"],
                   psf_fits=os.path.join(imgdir, "deep-psf.fits"), make_all_ms=make_all_ms,
                   injection=chunk.get("injection") if inj else None, prev_injection=pinj_cube,
                   prev_outdir=bundle_dir(cfg, job["prev_stamp"], prevkey) if prevkey else None,
                   skip_outriggers=degrade >= 2, log=log)
        with T("products_total"):
            res = _products_run(ctx)
        for k, v in res.items():
            if k == "timings" and isinstance(v, dict):
                continue
            if k == "injection" and isinstance(v, dict) and chunk.get("injection"):
                chunk["injection"].update(v)
            elif k not in PROTECTED:
                chunk[k] = v
        if chunk.get("injection") and "injection_recovered" in res:     # DESIGN schema: injection.recovered/event_id
            chunk["injection"]["recovered"] = res.get("injection_recovered")
            chunk["injection"]["event_id"] = res.get("injection_event")
        chunk.setdefault("sigma_mjy", noise["sym_mad_mjy"])
        chunk["status"] = "done"
        T.t.update({k: v for k, v in (res.get("timings") or {}).items()})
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


# ----------------------------------------------------------------------------------------------- supervisor
def _pid_is_worker(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return b"dsart.slowtrans.worker" in f.read()
    except OSError:
        return False


def queued_jobs(cfg: dict) -> list:
    """(key, path, queued_epoch) of unclaimed jobs, oldest chunk first."""
    out = []
    for p in glob.glob(os.path.join(cfg["h20"]["incoming"], "*", "job.json")):
        key = os.path.basename(os.path.dirname(p))
        if not KEY_RE.match(key):
            continue
        try:
            q = os.path.getmtime(p)
            j = json.load(open(p))
            if j.get("queued_utc"):
                q = parse_utc(j["queued_utc"]).timestamp()
        except Exception:
            continue
        out.append((key, p, q))
    return sorted(out)


def claim(path: str) -> str | None:
    dst = os.path.join(os.path.dirname(path), f"job.claimed.{HOST}.{os.getpid()}")
    try:
        os.rename(path, dst)
        return dst
    except FileNotFoundError:
        return None


def recover_stale(cfg: dict, log) -> None:
    """Claims left by a dead supervisor on this host (no DONE): re-queue (attempts + 1) or fail after MAX_ATTEMPTS."""
    for c in glob.glob(os.path.join(cfg["h20"]["incoming"], "*", "job.claimed.*")):
        key = os.path.basename(os.path.dirname(c))
        parts = os.path.basename(c).split(".")
        if len(parts) < 4 or parts[2] != HOST:
            continue
        try:
            pid = int(parts[3])
        except ValueError:
            continue
        if pid == os.getpid() or _pid_is_worker(pid) or os.path.exists(done_path(cfg, key)):
            continue
        try:
            job = json.load(open(c))
        except Exception:
            continue
        job["attempts"] = int(job.get("attempts", 0)) + 1
        if job["attempts"] > MAX_ATTEMPTS:
            write_result(cfg, failed_chunk(cfg, job, f"{HOST}/-", f"abandoned after {MAX_ATTEMPTS} interrupted attempts"))
            os.rename(c, c.replace("job.claimed.", "job.abandoned."))
            log(f"{key}: abandoned after {MAX_ATTEMPTS} attempts")
        else:
            tmp = os.path.join(os.path.dirname(c), ".job.json.requeue")
            with open(tmp, "w") as f:
                json.dump(job, f, indent=1)
            os.replace(tmp, os.path.join(os.path.dirname(c), "job.json"))
            os.remove(c)
            log(f"{key}: re-queued interrupted claim (attempt {job['attempts']})")


def retention(cfg: dict, log, running=()) -> dict:
    """Delete h20 raw/work dirs 2 h after the chunk's DONE (24 h without one), cubes after 48 h, bundles after 7 d.

    A chunk is protected while it is running: `running` (keys the calling supervisor is processing) plus any key
    whose claim file names a live worker pid on this host AND that has no DONE yet. Bug fixed 2026-12-07: the claim
    file is named after the SUPERVISOR's pid (claim() runs in the supervisor), so without the DONE condition every
    chunk claimed by the running supervisor looked live forever and nothing was deleted between supervisor restarts
    (72 chunks, ~400 GB on h20 by 16:00)."""
    r = cfg["retention"]; h = cfg["h20"]; roots = safe_roots(cfg); now = time.time()
    if len(roots) != len(SAFE_SUBDIRS):
        log(f"retention disabled: h20 dirs are not {SAFE_PARENT}/{{{','.join(SAFE_SUBDIRS)}}}")
        return {}
    raw_s = float(r["h20_raw_hours"]) * 3600; cube_s = float(r["h20_cube_hours"]) * 3600
    bund_s = float(r["h20_bundle_days"]) * 86400; stale_s = 24 * 3600
    n = dict(raw=0, work=0, cubes=0, bundles=0)
    live = set(running or ())
    for c in glob.glob(os.path.join(h["incoming"], "*", "job.claimed.*")):
        key = os.path.basename(os.path.dirname(c))
        if os.path.exists(done_path(cfg, key)):
            continue                     # finished: the claim file is history, its pid is the long-lived supervisor
        parts = os.path.basename(c).split(".")
        try:
            if parts[2] == HOST and _pid_is_worker(int(parts[3])):
                live.add(key)
        except (IndexError, ValueError):
            pass

    def age(p):
        try:
            return now - os.path.getmtime(p)
        except OSError:
            return None
    for base, tag in ((h["incoming"], "raw"), (h["work"], "work")):
        for d in glob.glob(os.path.join(base, "*")):
            key = os.path.basename(d)
            if not KEY_RE.match(key) or key in live or not os.path.isdir(d):
                continue
            a_done = age(done_path(cfg, key))
            if a_done is not None:
                drop = a_done > raw_s
            else:
                drop = (age(d) or 0) > stale_s
            if drop and safe_rm(d, roots, log):
                n[tag] += 1
    for f in glob.glob(os.path.join(h["cubes"], "*")):
        b = os.path.basename(f)
        if (CUBE_RE.match(b) and (age(f) or 0) > cube_s) or (".tmp" in b and (age(f) or 0) > 3600):
            if safe_rm(f, roots, log):
                n["cubes"] += 1
    for dd in glob.glob(os.path.join(h["out"], "*")):
        if not DATE_RE.match(os.path.basename(dd)) or not os.path.isdir(dd):
            continue
        for b in glob.glob(os.path.join(dd, "*")):
            key = os.path.basename(b)
            if not KEY_RE.match(key):
                continue
            a = age(os.path.join(b, "DONE"))
            if (a if a is not None else (age(b) or 0) - stale_s) > bund_s and key not in live:
                if safe_rm(b, roots, log):
                    n["bundles"] += 1
        with contextlib.suppress(OSError):
            os.rmdir(dd)                 # only succeeds when empty
    if any(n.values()):
        log(f"retention: removed {n}")
    return n


def supervisor(cfg: dict, n_workers: int) -> None:
    log = lambda m: _log(f"[{HOST} supervisor]", m)     # noqa: E731
    for k in ("incoming", "work", "cubes", "out", "state"):
        os.makedirs(cfg["h20"][k], exist_ok=True)
    tmpdir = os.path.join(cfg["h20"]["root"], "tmp"); os.makedirs(tmpdir, exist_ok=True)
    threads = int(cfg["h20"].get("threads_per_worker", 12))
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
                 n_workers=n_workers, workers={}, supervisor_stopped=None)   # drop slots of earlier runs
    for s in slots:
        update_state(cfg, s, pid=None, key=None, step="idle", since=utcnow())
    recover_stale(cfg, log)
    log(f"started: {n_workers} workers x {threads} threads, config {cfg['_path']} ({cfg['_hash']})")
    last_ret = 0.0
    while not stop["flag"]:
        now = time.time()
        for s, run in slots.items():
            if run is None:
                continue
            rc = run["proc"].poll()
            if rc is None and now - run["t0"] > CHUNK_TIMEOUT_S:
                log(f"{run['key']}: timeout after {CHUNK_TIMEOUT_S} s, killing pid {run['proc'].pid}")
                with contextlib.suppress(Exception):
                    os.killpg(run["proc"].pid, signal.SIGKILL)
                rc = run["proc"].wait()
            if rc is None:
                continue
            dur = round(time.time() - run["t0"], 1)
            status = "?"
            if not os.path.exists(done_path(cfg, run["key"])):
                job = json.load(open(run["claim"]))
                write_result(cfg, failed_chunk(cfg, job, f"{HOST}/{s}", f"worker process exited {rc} without a result"))
                status = "failed (crash)"
            else:
                with contextlib.suppress(Exception):
                    status = json.load(open(os.path.join(os.path.dirname(done_path(cfg, run["key"])), "chunk.json")))["status"]
            log(f"{run['key']}: finished on slot {s} in {dur} s, status {status}, rc {rc}")
            update_state(cfg, s, pid=None, key=None, step="idle", since=utcnow(), last_key=run["key"],
                         last_duration_s=dur, last_status=status, last_finished_utc=utcnow())
            slots[s] = None
        free = [s for s, r in slots.items() if r is None]
        jobs = queued_jobs(cfg) if free else []
        if jobs:
            oldest_wait = now - min(q for _, _, q in jobs)
            degrade = 2 if oldest_wait > BEHIND_SKIP_OUTRIGGERS_S else 1 if oldest_wait > BEHIND_SKIP_SELFCAL_S else 0
            update_state(cfg, None, queue=dict(n_queued=len(jobs), oldest_wait_s=round(oldest_wait), degrade=degrade))
            for s in free:
                while jobs:
                    key, path, _ = jobs.pop(0)
                    c = claim(path)
                    if c is None:
                        continue
                    cmd = [sys.executable, "-u", "-m", "dsart.slowtrans.worker", "--chunk", c, "--slot", s,
                           "--degrade", str(degrade)]
                    proc = subprocess.Popen(cmd, env=env, cwd=tmpdir, start_new_session=True)
                    slots[s] = dict(proc=proc, key=key, claim=c, t0=time.time())
                    update_state(cfg, s, pid=proc.pid, key=key, step="starting", since=utcnow())
                    log(f"{key}: claimed -> slot {s} (pid {proc.pid}, degrade {degrade}, {len(jobs)} still queued)")
                    break
        elif free:
            update_state(cfg, None, queue=dict(n_queued=0, oldest_wait_s=0, degrade=0))
        if now - last_ret > RETENTION_EVERY_S:
            last_ret = now
            try:
                retention(cfg, log, running={r["key"] for r in slots.values() if r})
            except Exception as e:
                log(f"retention error: {type(e).__name__}: {e}")
        time.sleep(POLL_S)
    log("stopping: terminating running chunks (their claims are re-queued at the next start)")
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
    ap.add_argument("--workers", type=int, default=None, help="number of parallel chunk workers (default h20.n_workers)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--chunk", help="run one claimed job file (child mode)")
    ap.add_argument("--slot", default="1")
    ap.add_argument("--degrade", type=int, default=0)
    ap.add_argument("--retention-once", action="store_true", help="run the retention sweep once and exit")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.chunk:
        try:
            run_chunk(cfg, a.chunk, a.slot, a.degrade)
        except Exception:          # run_chunk writes its own failure; this only covers setup errors
            traceback.print_exc()
            try:
                job = json.load(open(a.chunk))
                if not os.path.exists(done_path(cfg, job["key"])):
                    write_result(cfg, failed_chunk(cfg, job, f"{HOST}/{a.slot}", traceback.format_exc()))
            except Exception:
                traceback.print_exc()
            return 1
        return 0
    if a.retention_once:
        retention(cfg, lambda m: _log("[retention]", m))
        return 0
    supervisor(cfg, a.workers or int(cfg["h20"].get("n_workers", 2)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
