"""Stokes V: the 4-pol (XX, XY, YX, YY) core MS of one chunk (h20; no dsacalib, no pyuvdata).

Inputs per chunk: the 16 production sub-band files (XX, YY = uvh5 pols -5, -6; the I worker's input) and the 16
cross-hand files `<UTC>_sbNN_xy.hdf5` (XY, YX = -7, -8; same baselines, channels and times; pulled to
/dataz/slowtrans/xpol/<YYYY-MM-DD>/ by dsart_slowtrans_xpull). A cross-hand file is matched to its production
file by sub-band and the DATA time (first integration within stokes_v.xpol_time_tol_s), never by its name: both
names are wall-clock stamps taken at file open and can differ by a second or so.

The writer follows msprep.write_ms step for step (same template row layout, rephasing from the meridian drift
centre to the J2000 meridian at the window mid-time, uv cut, permanent frequency masks, MS convention = conj(uvh5)
with -uvw), with four correlations and per-pol calibration:

  * parallel hands (file -5, -6): EXACTLY msprep.write_ms - rephase in the file (uvh5) convention, divide by
    conj(g_1) g_2 per pol, conjugate -> MS XX, YY.
  * cross hands (file "XY" -7, "YX" -8): the same rephase (the file products share the baseline orientation of the
    parallel hands), then file -> MS convention with xyphase.ms_cross_from_file (cross_mapping "expected": XY_ms =
    conj(file YX), YX_ms = conj(file XY), "conjugate and swap"; "swapped" if a table found the labels reversed), then
    xyphase.cross_gain_divisors (XY_ms / (g_x1 conj g_y2), YX_ms / (g_y1 conj g_x2)) and xyphase.apply_xy_phase
    (XY *= exp(-i phi), YX *= exp(+i phi)).
  The bcal gains are first RE-REFERENCED (xyphase.rereference) to the X-Y phase table's refant (gain row; without a
  table stokes_v.default_refant, phi = 0), so phi refers to one antenna whatever the bcal's own reference. Re-
  referencing leaves XX / YY unchanged (the phase cancels within one pol).

Flags: a visibility is flagged in ALL four correlations when any of them is flagged (file flags, bcal-flagged or dead
antenna in either pol, |uv| < minuv, frequency masks, a sub-band without a matched cross-hand file): I, Q, U and V
then see the same data, and V can never be formed from one hand alone.

Memory: the window (39 integrations x 3321 core baselines x 768 channels x 4 pols = 3.2 GB as complex64) is
processed in blocks of `block` integrations (default 8: ~0.7 GB) read straight from the HDF5 row ranges.

4-pol templates: `templates/<sig>/core4.ms` is built once from the I worker's `core.ms` (DATA/FLAG/WEIGHT/SIGMA
re-made with 4 correlations, POLARIZATION = XX XY YX YY; WEIGHT_SPECTRUM, IMAGING_WEIGHT and FLAG_CATEGORY dropped:
the template's WEIGHT_SPECTRUM is uniform, so wsclean's WEIGHT fallback weights identically), the window template
`core4_w<N>.ms` from it with msprep.extend_template.
"""
from __future__ import annotations

import datetime as _dt
import fcntl
import glob
import json
import math
import os
import re
import shutil
import time

import numpy as np

from . import msprep
from .common import parse_utc

CORR_TYPES = (9, 10, 11, 12)                       # casacore Stokes enum: XX, XY, YX, YY
CORR_PRODUCT = ((0, 0), (0, 1), (1, 0), (1, 1))
XY_NAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})_sb(\d{2})_xy\.hdf5$")
I_NAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})_sb(\d{2})\.hdf5$")
C = msprep.C


# ----------------------------------------------------------------------------------------------- file headers
def file_header(path: str) -> dict:
    """Header of one uvh5 file: nbl, nt, a1/a2 (first integration), per-integration JD, pt_dec, freq, pols, npol."""
    import h5py
    with h5py.File(path, "r") as h:
        H = h["Header"]
        nbl = int(H["Nbls"][()]); nt = int(H["Ntimes"][()])
        a1 = H["ant_1_array"][:nbl]; a2 = H["ant_2_array"][:nbl]
        t = H["time_array"][()].reshape(nt, nbl)[:, 0]
        pt_dec = float(H["extra_keywords/phase_center_dec"][()])
        fr = H["freq_array"][()].ravel()
        pols = [int(p) for p in np.ravel(H["polarization_array"][()])]
        npol = int(h["Data/visdata"].shape[-1])
    return dict(path=path, nbl=nbl, nt=nt, a1=a1, a2=a2, t=t, pt_dec=pt_dec, freq=fr, pols=pols, npol=npol)


def first_time(path: str) -> float:
    """JD of the first integration of a uvh5 file (one element read)."""
    import h5py
    with h5py.File(path, "r") as h:
        return float(h["Header/time_array"][0])


def sb_of(path: str) -> int | None:
    b = os.path.basename(path)
    m = I_NAME_RE.match(b) or XY_NAME_RE.match(b)
    return int(m.group(2)) if m else None


def name_utc(path: str) -> _dt.datetime | None:
    b = os.path.basename(path)
    m = I_NAME_RE.match(b) or XY_NAME_RE.match(b)
    return parse_utc(m.group(1)) if m else None


# ----------------------------------------------------------------------------------------------- cross-hand matching
def xpol_candidates(dirs, stamp: _dt.datetime, sb: int, name_tol_s: float = 60.0) -> list:
    """Cross-hand files of sub-band sb whose NAME is within name_tol_s of stamp. dirs: [(dir, dated)], dated = the
    xpull layout <dir>/<YYYY-MM-DD>/ (the day of the stamp and its neighbours around midnight), else flat."""
    out = []
    for d, dated in dirs:
        if not d:
            continue
        subs = sorted({(stamp + _dt.timedelta(seconds=s)).strftime("%Y-%m-%d") for s in (-name_tol_s, 0, name_tol_s)}) \
            if dated else [""]
        for sd in subs:
            for p in glob.glob(os.path.join(d, sd, f"*_sb{sb:02d}_xy.hdf5")):
                u = name_utc(p)
                if u is not None and abs((u - stamp).total_seconds()) <= name_tol_s:
                    out.append(p)
    return sorted(set(out))


def match_xpol(i_files, dirs, tol_s: float = 2.0, name_tol_s: float = 60.0, i_times: dict | None = None) -> dict:
    """Match every production file (path list) to its cross-hand file: same sub-band, first DATA time within tol_s.
    dirs as xpol_candidates. i_times: optional cache {path: first JD}. Returns dict(matched {sb: path},
    missing [sb], dt_s {sb: |dt|}); an unreadable candidate (still being written) is ignored."""
    matched, missing, dts = {}, [], {}
    for f in sorted(i_files):
        sb, st = sb_of(f), name_utc(f)
        if sb is None or st is None:
            continue
        try:
            t0 = (i_times or {}).get(f)
            if t0 is None:
                t0 = first_time(f)
                if i_times is not None:
                    i_times[f] = t0
        except (OSError, KeyError):
            missing.append(sb)
            continue
        best = None
        for c in xpol_candidates(dirs, st, sb, name_tol_s):
            try:
                dt = abs(first_time(c) - t0) * 86400.0
            except (OSError, KeyError):
                continue
            if dt <= tol_s and (best is None or dt < best[1]):
                best = (c, dt)
        if best:
            matched[sb], dts[sb] = best[0], round(best[1], 3)
        else:
            missing.append(sb)
    return dict(matched=matched, missing=sorted(missing), dt_s=dts)


def xpol_ready(i_files, dirs, name_tol_s: float = 60.0) -> int:
    """Cheap readiness count for the supervisor: sub-bands with at least one cross-hand file by NAME."""
    n = 0
    for f in i_files:
        sb, st = sb_of(f), name_utc(f)
        if sb is not None and st is not None and xpol_candidates(dirs, st, sb, name_tol_s):
            n += 1
    return n


# ----------------------------------------------------------------------------------------------- templates
def build_template4(src_ms: str, dst_ms: str, log=print, tile_rows: int = 1927, tile_ch: int = 17) -> str:
    """4-correlation template from a 2-pol (XX, YY) template MS. Built once under a lock; dst_ms + '.ok' marks it."""
    from casacore.tables import makearrcoldesc, maketabdesc, table
    ok = dst_ms + ".ok"
    if os.path.exists(ok):
        return dst_ms
    with open(dst_ms + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(ok):
            return dst_ms
        t0 = time.time()
        tmp = dst_ms + ".building"
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
        shutil.copytree(src_ms, tmp)
        t = table(tmp, readonly=False, ack=False)
        try:
            nrow = t.nrows()
            sp = table(tmp + "/SPECTRAL_WINDOW", ack=False)
            nch = int(sp.getcol("CHAN_FREQ").shape[-1]); sp.close()
            w0 = float(np.ravel(t.getcell("WEIGHT", 0))[0]) if "WEIGHT" in t.colnames() else 1.0
            s0 = float(np.ravel(t.getcell("SIGMA", 0))[0]) if "SIGMA" in t.colnames() else 1.0
            drop = [c for c in ("DATA", "FLAG", "FLAG_CATEGORY", "WEIGHT", "SIGMA", "WEIGHT_SPECTRUM", "SIGMA_SPECTRUM",
                                "IMAGING_WEIGHT", "MODEL_DATA", "CORRECTED_DATA") if c in t.colnames()]
            t.removecols(drop)

            def add(name, value, shape, vtype, tile, comment):
                d = makearrcoldesc(name, value, shape=list(shape), valuetype=vtype, options=4, comment=comment)
                dm = dict(TYPE="TiledColumnStMan", NAME=f"Tiled{name}4",
                          SPEC=dict(DEFAULTTILESHAPE=np.array(tile, np.int32)))
                t.addcols(maketabdesc(d), dm)
            add("DATA", 0j, (nch, 4), "complex", (4, tile_ch, tile_rows), "The data column")
            add("FLAG", False, (nch, 4), "boolean", (4, tile_ch, tile_rows), "The data flags")
            add("WEIGHT", 0.0, (4,), "float", (4, tile_rows), "Weight for each polarization spectrum")
            add("SIGMA", 0.0, (4,), "float", (4, tile_rows), "Estimated rms noise for channel with unity bandpass response")
            # FLAG_CATEGORY is a REQUIRED MS column (wsclean / AOFlagger refuse the MS without it): re-made variable-shape,
            # cells left undefined (no storage)
            fc = makearrcoldesc("FLAG_CATEGORY", False, ndim=3, valuetype="boolean",
                                comment="The flag category, NUM_CAT flags for each datum",
                                keywords={"CATEGORY": ["FLAG_CMD", "ORIGINAL", "USER"]})
            t.addcols(maketabdesc(fc), dict(TYPE="TiledShapeStMan", NAME="TiledFlagCategory4",
                                            SPEC=dict(DEFAULTTILESHAPE=np.array((4, tile_ch, 1, tile_rows), np.int32))))
            step = 8192
            for r0 in range(0, nrow, step):
                n = min(step, nrow - r0)
                t.putcol("DATA", np.zeros((n, nch, 4), np.complex64), r0, n)
                t.putcol("FLAG", np.ones((n, nch, 4), bool), r0, n)
                t.putcol("WEIGHT", np.full((n, 4), w0, np.float32), r0, n)
                t.putcol("SIGMA", np.full((n, 4), s0, np.float32), r0, n)
        finally:
            t.close()
        p = table(tmp + "/POLARIZATION", readonly=False, ack=False)
        try:
            for r in range(p.nrows()):
                p.putcell("NUM_CORR", r, 4)
                p.putcell("CORR_TYPE", r, np.array(CORR_TYPES, np.int32))
                p.putcell("CORR_PRODUCT", r, np.array(CORR_PRODUCT, np.int32))
        finally:
            p.close()
        check_pol4(tmp)
        if os.path.exists(dst_ms):
            shutil.rmtree(dst_ms)
        os.rename(tmp, dst_ms)
        with open(ok, "w") as f:
            json.dump(dict(src=src_ms, nrow=int(nrow), built_s=round(time.time() - t0, 1)), f)
        log(f"built 4-pol template {dst_ms} from {src_ms} in {time.time() - t0:.0f} s")
    return dst_ms


MS_REQUIRED = ("DATA", "FLAG", "FLAG_CATEGORY", "WEIGHT", "SIGMA", "UVW", "TIME", "ANTENNA1", "ANTENNA2")


def check_pol4(ms: str) -> list:
    """Raise unless the MS has the four linear correlations in the order XX, XY, YX, YY and the columns wsclean /
    AOFlagger require."""
    from casacore.tables import table
    p = table(ms + "/POLARIZATION", ack=False)
    try:
        ct = [int(c) for c in np.ravel(p.getcell("CORR_TYPE", 0))]
    finally:
        p.close()
    if tuple(ct) != CORR_TYPES:
        raise ValueError(f"{ms}: CORR_TYPE {ct}, expected {list(CORR_TYPES)} (XX XY YX YY)")
    t = table(ms, ack=False)
    try:
        miss = [c for c in MS_REQUIRED if c not in t.colnames()]
    finally:
        t.close()
    if miss:
        raise ValueError(f"{ms}: missing MS columns {miss}")
    return ct


def template4(tdir: str, n_carry: int = 0, log=print) -> str:
    """templates/<sig>/core4.ms (built from core.ms on first use) or, for a window, core4_w<N>.ms. A template that
    fails check_pol4 (e.g. built by an earlier version without FLAG_CATEGORY) is rebuilt once."""
    for attempt in (0, 1):
        base = build_template4(os.path.join(tdir, "core.ms"), os.path.join(tdir, "core4.ms"), log)
        out = base
        if n_carry:
            nt = msprep.template_layout(base)["ntimes"]
            out = msprep.extend_template(base, os.path.join(tdir, f"core4_w{nt + int(n_carry)}.ms"),
                                         nt + int(n_carry), log)
        try:
            check_pol4(out)
            return out
        except ValueError as e:
            if attempt:
                raise
            log(f"4-pol template unusable ({e}): rebuilding core4 templates in {tdir}")
            for ok in [os.path.join(tdir, "core4.ms.ok")] + glob.glob(os.path.join(tdir, "core4_w*.ms.ok")):
                os.remove(ok)
    return out


# ----------------------------------------------------------------------------------------------- writer
def chunk_layout(i_files: dict, xy_files: dict, tl: dict, xy_tol_s: float = 2.0) -> dict:
    """Header pass over one chunk's production files {sb: path} and cross-hand files {sb: path}, validated against
    each other and the template (as msprep.read_uvh5). A cross-hand file that does not fit (layout, channels, times
    beyond xy_tol_s, pols) is dropped for this chunk and recorded in 'xy_dropped'."""
    ref, ents, dropped = None, [], {}
    covered = np.zeros(tl["freq"].size, bool)
    bidx = None
    for sb, f in sorted(i_files.items()):
        h = file_header(f)
        if h["npol"] != 2 or sorted(h["pols"]) != [-6, -5]:
            raise ValueError(f"{os.path.basename(f)}: pols {h['pols']}, expected XX, YY")
        if ref is None:
            if h["nt"] != tl["ntimes_chunk"]:
                raise ValueError(f"Ntimes {h['nt']} in {os.path.basename(f)} != template {tl['ntimes_chunk']}")
            bidx = msprep.baseline_index(h["a1"], h["a2"], tl["a1"], tl["a2"])
            ref = h
        else:
            if h["nt"] != ref["nt"] or h["nbl"] != ref["nbl"] or not (np.array_equal(h["a1"], ref["a1"])
                                                                     and np.array_equal(h["a2"], ref["a2"])):
                raise ValueError(f"{os.path.basename(f)}: baseline layout differs from the first sub-band file")
            dt = np.abs(h["t"] - ref["t"]).max() * 86400.0
            if dt > 1.0:
                raise ValueError(f"{os.path.basename(f)}: integration times differ by {dt:.2f} s from the first file")
            if abs(h["pt_dec"] - ref["pt_dec"]) > 1e-6:
                raise ValueError(f"{os.path.basename(f)}: pointing Dec differs from the first sub-band file")
        cidx = msprep.channel_index(h["freq"], tl["freq"])
        if covered[cidx].any():
            raise ValueError(f"{os.path.basename(f)}: channels already filled by another file")
        covered[cidx] = True
        xy = None
        if sb in (xy_files or {}):
            try:
                hx = file_header(xy_files[sb])
                if hx["npol"] != 2 or sorted(hx["pols"]) != [-8, -7]:
                    raise ValueError(f"pols {hx['pols']}, expected XY, YX (-7, -8)")
                if hx["nt"] != h["nt"] or hx["nbl"] != h["nbl"] or not (np.array_equal(hx["a1"], h["a1"])
                                                                       and np.array_equal(hx["a2"], h["a2"])):
                    raise ValueError("baseline/time layout differs from the production file")
                if hx["freq"].size != h["freq"].size or np.abs(hx["freq"] - h["freq"]).max() > 1e3:
                    raise ValueError("channels differ from the production file")
                dtx = float(np.abs(hx["t"] - h["t"]).max() * 86400.0)
                if dtx > xy_tol_s:
                    raise ValueError(f"integration times differ by {dtx:.2f} s from the production file")
                if abs(hx["pt_dec"] - h["pt_dec"]) > 1e-6:
                    raise ValueError("pointing Dec differs from the production file")
                hx["ip"] = [hx["pols"].index(-7), hx["pols"].index(-8)]     # (file "XY", file "YX")
                hx["dt_s"] = round(dtx, 3)
                xy = hx
            except (ValueError, OSError, KeyError) as e:
                dropped[int(sb)] = f"{os.path.basename(xy_files[sb])}: {e}"
        ents.append(dict(sb=int(sb), i=h, xy=xy, cidx=cidx))
    if ref is None:
        raise ValueError("no production files")
    xy_cov = np.zeros(tl["freq"].size, bool)
    for e in ents:
        if e["xy"] is not None:
            xy_cov[e["cidx"]] = True
    return dict(ents=ents, t=ref["t"], pt_dec=ref["pt_dec"], nt=ref["nt"], nbl=ref["nbl"], bidx=bidx,
                covered=covered, xy_covered=xy_cov, xy_dropped=dropped)


def _read_rows(path: str, j0: int, j1: int, nbl_f: int):
    import h5py
    with h5py.File(path, "r") as h:
        v = h["Data/visdata"][j0 * nbl_f:j1 * nbl_f]
        fl = h["Data/flags"][j0 * nbl_f:j1 * nbl_f]
    nf, npol = v.shape[-2], v.shape[-1]
    return v.reshape(j1 - j0, nbl_f, nf, npol), fl.reshape(j1 - j0, nbl_f, nf, npol)


def _place(dst, src, cidx, pols_dst):
    """dst (B, nbl, nch, 4)[..., cidx, pols_dst[k]] = src[..., k] (src (B, nbl, nf, len(pols_dst)))."""
    o = np.argsort(cidx)
    c0, c1 = int(cidx[o[0]]), int(cidx[o[-1]]) + 1
    if c1 - c0 == cidx.size:
        s = src[:, :, o, :]
        for k, p in enumerate(pols_dst):
            dst[:, :, c0:c1, p] = s[..., k]
    else:
        for k, p in enumerate(pols_dst):
            dst[:, :, cidx, p] = src[..., k]


def write_ms4(this_i: dict, this_xy: dict, template_ms: str, out_ms: str, bcal, antpos: np.ndarray,
              minuv_m: float = 50.0, flag_freq_mhz=None, prev_i: dict | None = None, prev_xy: dict | None = None,
              n_carry: int = 0, refant: int | None = None, phi=None, cross_mapping: str = "expected", block: int = 8,
              xy_tol_s: float = 2.0, copy_template: bool = True, log=print) -> dict:
    """Write one chunk (or an overlapping window: prev_i/prev_xy + n_carry) into out_ms, a fresh copy of a 4-pol
    template. this_i / this_xy / prev_*: {sb: path}. bcal: CASA bcal table path, (G, GF) arrays, or None (no
    calibration). refant: re-reference the gains to this antenna (xyphase.rereference); phi: X-Y phase per channel of
    the template axis (rad) or None. cross_mapping: "expected" | "swapped" (xyphase.ms_cross_from_file). Returns an
    info dict (as msprep.write_ms + cross-hand coverage)."""
    from casacore.tables import table
    from . import xyphase
    T0 = time.time()
    if cross_mapping not in ("expected", "swapped"):
        raise ValueError(f"unknown cross-hand mapping {cross_mapping!r} (expected|swapped)")
    if copy_template:
        if os.path.exists(out_ms):
            shutil.rmtree(out_ms)
        shutil.copytree(template_ms, out_ms)
    T1 = time.time()
    check_pol4(out_ms)
    tl = msprep.template_layout(out_ms)
    NT, nbl, nch = tl["ntimes"], tl["nbl"], tl["freq"].size
    nc = int(n_carry) if prev_i else 0
    tl["ntimes_chunk"] = NT - nc
    Lt = chunk_layout(this_i, this_xy, tl, xy_tol_s)
    segs = []
    if prev_i:
        Lp = chunk_layout(prev_i, prev_xy or {}, dict(tl, ntimes_chunk=Lt["nt"]), xy_tol_s)
        if abs(Lp["pt_dec"] - Lt["pt_dec"]) > 1e-6:
            raise ValueError("window: the pointing Dec changed between the chunks")
        step = np.median(np.diff(Lt["t"])) if Lt["nt"] > 1 else 0.0
        gap = (Lt["t"][0] - Lp["t"][-1]) / step if step else 0.0
        if not 0.8 < gap < 1.2:
            raise ValueError(f"window: the previous chunk ends {gap:.2f} integrations before this one (not contiguous)")
        segs.append(("prev", Lp, Lp["nt"] - nc, Lp["nt"], 0))
    segs.append(("this", Lt, 0, Lt["nt"], nc))
    if nc + Lt["nt"] != NT:
        raise ValueError(f"template has {NT} integrations, chunk {Lt['nt']} + carry {nc}")
    jd = np.concatenate([L["t"][j0:j1] for _, L, j0, j1, _ in segs])
    mjd = jd - msprep.JD_MJD
    freq = tl["freq"]; lam = C / freq
    a1, a2 = tl["a1"], tl["a2"]
    nant = int(max(a1.max(), a2.max())) + 1
    if antpos.shape[0] < nant:
        raise ValueError(f"antpos_itrf has {antpos.shape[0]} antennas, need {nant}")
    blen = antpos[a2] - antpos[a1]
    mid = float(np.mean(mjd))
    pt_dec = Lt["pt_dec"]
    ra0, dec0 = msprep.meridian_j2000(pt_dec, mid)
    Mm = msprep.uvw_matrix(msprep.REFMJD, "HADEC", 0.0, pt_dec)
    w_m = blen @ Mm[2]
    uvw = np.empty((NT, nbl, 3))
    for it in range(NT):
        uvw[it] = blen @ msprep.uvw_matrix(mjd[it], "J2000", ra0, dec0).T
    k2pi = (-2j * np.pi / lam).astype(np.complex128)
    # gains
    dead, rr, rr_note = [], None, None
    if isinstance(bcal, (tuple, list)):
        G, GF = (np.asarray(bcal[0]), np.asarray(bcal[1], bool))
    elif bcal:
        G, GF, dead = msprep.load_bcal(bcal, freq, max(nant, (refant or 0) + 1))
    else:
        G, GF = np.ones((nant, nch, 2), np.complex64), np.zeros((nant, nch, 2), bool)
    if refant is not None:
        ra_ = int(refant)
        if ra_ < G.shape[0] and float((~GF[ra_]).mean()) > 0.5:
            G = xyphase.rereference(G, ra_)
            rr = ra_
        else:
            rr_note = f"refant {ra_} absent or flagged in the bcal: gains not re-referenced"
    dpar = (np.conj(G[a1]) * G[a2]).astype(np.complex64)             # (nbl, nch, 2): msprep's parallel-hand divisor
    gxy, gyx = (g.astype(np.complex64) for g in xyphase.cross_gain_divisors(G, a1, a2))   # (nbl, nch), MS convention
    gflag = (GF[a1] | GF[a2]).any(-1)                                # (nbl, nch)
    phi_ch = None
    if phi is not None and refant is not None and rr is None:
        rr_note = (rr_note or "") + "; X-Y phase NOT applied (it is tied to that refant)"
    elif phi is not None:
        phi_ch = np.ascontiguousarray(np.broadcast_to(np.asarray(phi, float), (nch,)), np.float32)
    fmask = msprep.freq_mask(freq, flag_freq_mhz)
    t_read = t_proc = t_write = 0.0
    n_flag = n_good = 0
    t = table(out_ms, readonly=False, ack=False)
    try:
        for which, L, j0, j1, off in segs:
            for b0 in range(j0, j1, int(block)):
                b1 = min(b0 + int(block), j1); B = b1 - b0; o0 = off + (b0 - j0)
                ta = time.time()
                vis = np.zeros((B, nbl, nch, 4), np.complex64)
                flg = np.ones((B, nbl, nch, 4), bool)
                for e in L["ents"]:
                    v, fl = _read_rows(e["i"]["path"], b0, b1, L["nbl"])
                    ip = [e["i"]["pols"].index(-5), e["i"]["pols"].index(-6)]
                    _place(vis, v[:, L["bidx"]][..., ip], e["cidx"], (0, 3))
                    _place(flg, fl[:, L["bidx"]][..., ip], e["cidx"], (0, 3))
                    del v, fl
                    if e["xy"] is not None:            # slots 1, 2 = the FILE's "XY" (-7), "YX" (-8) until converted
                        vx, fx = _read_rows(e["xy"]["path"], b0, b1, L["nbl"])
                        ipx = list(e["xy"]["ip"])
                        _place(vis, vx[:, L["bidx"]][..., ipx], e["cidx"], (1, 2))
                        _place(flg, fx[:, L["bidx"]][..., ipx], e["cidx"], (1, 2))
                        del vx, fx
                tb = time.time(); t_read += tb - ta
                for k in range(B):                     # rephase (file convention), as msprep: all four products
                    dw = uvw[o0 + k, :, 2] - w_m
                    vis[k] *= np.exp(dw[:, None] * k2pi[None, :]).astype(np.complex64)[:, :, None]
                # parallel hands: msprep.write_ms (divide by conj(g_1) g_2 per pol, then conjugate)
                par = vis[..., [0, 3]] / dpar[None]
                vis[..., 0], vis[..., 3] = np.conj(par[..., 0]), np.conj(par[..., 1])
                del par
                # cross hands: file -> MS convention, CASA-convention gains, X-Y phase (dsart.slowtrans.xyphase)
                xy, yx = xyphase.ms_cross_from_file(vis[..., 1], vis[..., 2], cross_mapping)
                xy = xy / gxy[None]
                yx = yx / gyx[None]
                if phi_ch is not None:
                    xy, yx = xyphase.apply_xy_phase(xy, yx, phi_ch)
                vis[..., 1], vis[..., 2] = xy, yx
                del xy, yx
                flg |= gflag[None, :, :, None]
                uvw_ms = -uvw[o0:o0 + B]
                cut = msprep.uvcut_mask(uvw_ms, minuv_m)
                flg |= cut[:, :, None, None]
                flg |= fmask[None, None, :, None]
                anyf = flg.any(-1)
                flg[:] = anyf[..., None]
                vis[flg] = 0
                n_flag += int(anyf[~cut].sum()); n_good += int((~cut).sum()) * nch
                tc = time.time(); t_proc += tc - tb
                r0, nr = o0 * nbl, B * nbl
                t.putcol("DATA", vis.reshape(nr, nch, 4), r0, nr)
                t.putcol("FLAG", flg.reshape(nr, nch, 4), r0, nr)
                t.putcol("FLAG_ROW", anyf.reshape(nr, -1).all(axis=1), r0, nr)
                t.putcol("UVW", uvw_ms.reshape(nr, 3), r0, nr)
                tt = np.repeat(mjd[o0:o0 + B] * 86400.0, nbl)
                t.putcol("TIME", tt, r0, nr)
                t.putcol("TIME_CENTROID", tt, r0, nr)
                t_write += time.time() - tc
                del vis, flg
    finally:
        t.close()
    T4 = time.time()
    ra0n = float(ra0 % (2 * np.pi))
    pdir = np.array([[[ra0n, dec0]]])
    f = table(out_ms + "/FIELD", readonly=False, ack=False)
    try:
        for c in ("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR"):
            f.putcol(c, np.repeat(pdir, f.nrows(), axis=0))
        f.putcol("TIME", np.full(f.nrows(), mid * 86400.0))
    finally:
        f.close()
    msprep._update_aux(out_ms, ra0n, dec0, mjd)
    T5 = time.time()
    xy_missing = sorted(e["sb"] for e in Lt["ents"] if e["xy"] is None)
    info = dict(
        ra0_rad=ra0n, dec0_rad=float(dec0), ra0_deg=float(np.degrees(ra0n)), dec0_deg=float(np.degrees(dec0)),
        pt_dec_deg=float(np.degrees(pt_dec)), mjd=[float(x) for x in mjd], mjd_mid=mid, ntimes=int(NT), nbl=int(nbl),
        nchan=int(nch), npol=4, n_files=len(this_i), n_xy_files=len(this_i) - len(xy_missing), xy_missing_sb=xy_missing,
        xy_dropped=Lt["xy_dropped"], xy_dt_s={e["sb"]: e["xy"]["dt_s"] for e in Lt["ents"] if e["xy"] is not None},
        n_carry=nc, prev_xy_missing_sb=(sorted(e["sb"] for e in segs[0][1]["ents"] if e["xy"] is None) if nc else None),
        missing_chan_frac=float(1.0 - (Lt["covered"] & Lt["xy_covered"]).mean()),
        dead_ants=[int(a) for a in dead], refant=rr, refant_note=rr_note, xyphase_applied=phi_ch is not None,
        cross_mapping=cross_mapping, freq_masked_chans=int(fmask.sum()),
        freq_mask_mhz=[list(map(float, r)) for r in (flag_freq_mhz or [])],
        flag_frac_writer=float(n_flag / n_good) if n_good else 1.0,
        timings=dict(copy=round(T1 - T0, 1), read=round(t_read, 1), calibrate=round(t_proc, 1), write=round(t_write, 1),
                     aux=round(T5 - T4, 1), total=round(T5 - T0, 1)))
    log(f"vms {os.path.basename(out_ms)}: {len(this_i)} sub-bands ({info['n_xy_files']} with cross-hands"
        f"{', missing ' + str(xy_missing) if xy_missing else ''}), carry {nc}; copy {info['timings']['copy']} s, read "
        f"{info['timings']['read']} s, cal {info['timings']['calibrate']} s, write {info['timings']['write']} s; centre "
        f"RA {info['ra0_deg']:.4f} Dec {info['dec0_deg']:.4f}; refant {rr}; X-Y phase {'applied' if phi_ch is not None else 'none'};"
        f" flagged (uv>min) {info['flag_frac_writer']:.3f}")
    return info


def restore_zero_flags(ms: str, block_rows: int = 26568) -> float:
    """FLAG |= (any correlation of DATA exactly 0) in every row: the writer zeroes every flagged visibility, so this
    restores its flags (bcal, dead antennas, uv cut, frequency masks, missing cross hands) after an AOFlagger that
    REPLACED them (AOFlagger 2.13 on h23 does; 2.10 on h20 keeps them). Returns the re-flagged fraction."""
    from casacore.tables import table
    t = table(ms, readonly=False, ack=False)
    nfix = ntot = 0
    try:
        n = t.nrows()
        for r0 in range(0, n, int(block_rows)):
            nr = min(int(block_rows), n - r0)
            D = t.getcol("DATA", r0, nr); F = t.getcol("FLAG", r0, nr)
            z = (D == 0).any(-1)
            new = z & ~F.all(-1)
            if new.any():
                F |= z[..., None]
                t.putcol("FLAG", F, r0, nr)
            nfix += int(new.sum()); ntot += int(z.size)
    finally:
        t.close()
    return nfix / ntot if ntot else 0.0


# ----------------------------------------------------------------------------------------------- V injection
def corr_index(ms: str) -> dict:
    from casacore.tables import table
    p = table(ms + "/POLARIZATION", ack=False)
    try:
        ct = [int(c) for c in np.ravel(p.getcell("CORR_TYPE", 0))]
    finally:
        p.close()
    names = {9: "XX", 10: "XY", 11: "YX", 12: "YY"}
    return {names[c]: i for i, c in enumerate(ct) if c in names}


def inject_v_ms(ms: str, inj: dict, cfg: dict, column: str = "DATA", log=print, offset: int = 0) -> dict:
    """Add a circularly polarised point source (Stokes V = sign x S, I = Q = U = 0) to the cross-hands of a 4-pol MS
    for integrations [t0, t0 + nint) (+ offset, as inject.inject_ms): XY += i sign S K, YX -= i sign S K, so that
    V = -i (XY - YX) / 2 = sign S K (xyphase.stokes_linear), K = exp(+2 pi i (u l + v m + w (n - 1)) / lambda) the MS
    phase convention of inject.inject_ms. S = inject.apparent_flux (s_true x PB(r_t, f) x fluxscale_default)."""
    from casacore.tables import table
    from .inject import apparent_flux
    ci = corr_index(ms)
    ixy, iyx = ci["XY"], ci["YX"]
    sgn = 1.0 if float(inj.get("sign", 1)) >= 0 else -1.0
    f = table(ms + "/FIELD", ack=False); ra0, de0 = f.getcol("PHASE_DIR")[0, 0]; f.close()
    sw = table(ms + "/SPECTRAL_WINDOW", ack=False); freq = sw.getcol("CHAN_FREQ")[0]; sw.close()
    lam = C / freq
    ra0d, de0d = math.degrees(ra0) % 360.0, math.degrees(de0)
    ra, de = math.radians(float(inj["ra"])), math.radians(float(inj["dec"]))
    l = math.cos(de) * math.sin(ra - ra0)
    m = math.sin(de) * math.cos(de0) - math.cos(de) * math.sin(de0) * math.cos(ra - ra0)
    n = math.sqrt(max(0.0, 1 - l * l - m * m))
    t = table(ms, readonly=False, ack=False)
    done = []
    try:
        tm = t.getcol("TIME"); ut = np.unique(tm)
        mjd = ut / 86400.0; mid = float(np.mean(mjd))
        t0 = int(inj["t0"]); t1 = t0 + int(inj["nint"])
        for k in range(max(0, t0), t1):
            it = k + int(offset)
            if it < 0 or it >= len(ut):
                continue
            rows = np.where(tm == ut[it])[0]; r0, nr = int(rows[0]), int(rows.size)
            uvw = t.getcol("UVW", r0, nr); D = t.getcol(column, r0, nr); F = t.getcol("FLAG", r0, nr)
            S = apparent_flux(inj, ra0d, de0d, mjd[it], mid, freq, cfg)
            ph = (uvw[:, 0] * l + uvw[:, 1] * m + uvw[:, 2] * (n - 1))[:, None] / lam[None, :]
            V = (S[None, :] * np.exp(2j * np.pi * ph)).astype(np.complex64)
            D[:, :, ixy] += np.where(F[:, :, ixy], 0, 1j * sgn * V)
            D[:, :, iyx] += np.where(F[:, :, iyx], 0, -1j * sgn * V)
            t.putcol(column, D, r0, nr)
            done.append(dict(t=k, s_app_mjy_1405=round(float(np.interp(1.405e9, freq, S)) * 1e3, 3)))
    finally:
        t.close()
    log(f"injected V {inj.get('id')} sign {int(sgn):+d} s_true {inj['s_true_mjy']} mJy at RA {inj['ra']:.4f} Dec "
        f"{inj['dec']:.4f} (l {math.degrees(l):.3f}, m {math.degrees(m):.3f} deg) ints {[d['t'] for d in done]}; "
        f"apparent at 1405 MHz {[d['s_app_mjy_1405'] for d in done]} mJy")
    return dict(l_deg=math.degrees(l), m_deg=math.degrees(m), ints=done)
