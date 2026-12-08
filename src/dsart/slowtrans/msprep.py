"""Per-chunk calibrated MS writer for the slow-transient search (h20; no dsacalib, no pyuvdata).

Productionises scratch/slowtrans/ms_writer.py + fastvis.py. For one 5.15-min chunk (12-16 sub-band uvh5 files):

  1. copy the template MS (`templates/<sig>/core.ms` or `all.ms`, cross-correlations only, NO uv cut) to
     `work/<key>/<core|all>.ms`;
  2. read the uvh5 visibilities straight from HDF5 (one read per file), place every sub-band's channels into the
     template's 768-channel axis BY FREQUENCY (absent sub-bands: DATA 0, FLAG true), in the template's baseline order;
  3. rephase from the meridian drift centre (fringestopped at REFMJD in HADEC(0, pt_dec)) to the J2000 direction of
     HADEC(0, pt_dec) at the chunk mid-time (casatools measures, identical to dsacalib.utils.Direction(...).J2000());
     antenna ITRF positions from `antpos_itrf.npy` (indexed by uvh5 antenna number, as fastvis._itrf_positions);
  4. apply the dsacalib bcal ALONE (full complex gain; kcal+bcal double-applies the delay), CASA convention
     V_corr = V_ms / (g_a1 conj(g_a2)), flag bcal-flagged and dead (|g| < 0.2 x median) antennas;
  5. write DATA in MS convention (conj(uvh5), -uvw), FLAG (+ |uv| < imaging.minuv_m per row and integration),
     UVW, TIME, FIELD directions.

    python -m dsart.slowtrans.msprep FILES... --template T.ms --out OUT.ms --bcal BCAL [--no-cal]
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sys
import time

import numpy as np

C = 299792458.0
REFMJD = 58849.0                  # fringestopping reference epoch of the slow-vis writer (as dsacalib uvh5_to_ms)
JD_MJD = 2400000.5

_ME = _QA = None


# ----------------------------------------------------------------------------------------------- measures
def _measures():
    global _ME, _QA
    if _ME is None:
        import casatools as cc
        _ME, _QA = cc.measures(), cc.quanta()
    return _ME, _QA


def uvw_matrix(mjd: float, epoch: str, lon: float, lat: float) -> np.ndarray:
    """3x3 M with uvw = M @ b_itrf for a direction (epoch, lon, lat in rad) at time mjd (UTC), OVRO_MMA."""
    me, qa = _measures()
    me.doframe(me.observatory("OVRO_MMA"))
    me.doframe(me.epoch("UTC", qa.quantity(float(mjd), "d")))
    me.doframe(me.direction(epoch, qa.quantity(float(lon), "rad"), qa.quantity(float(lat), "rad")))
    cols = []
    for e in np.eye(3):
        bl = me.baseline("itrf", qa.quantity(e[0], "m"), qa.quantity(e[1], "m"), qa.quantity(e[2], "m"))
        cols.append(me.touvw(bl)[1]["value"])
    return np.array(cols).T


def meridian_j2000(pt_dec_rad: float, mjd: float) -> tuple[float, float]:
    """J2000 (ra, dec) rad of HADEC(0, pt_dec) at mjd -- same calls as dsacalib.utils.Direction('HADEC',...).J2000()
    (a fresh measures tool, epoch then observatory frame). RA is returned as casatools gives it (-pi..pi)."""
    import casatools as cc
    me = cc.measures()
    epoch = me.epoch("UTC", f"{mjd}d")
    location = me.observatory("OVRO_MMA")
    source = me.direction("HADEC", "0.0rad", f"{pt_dec_rad}rad")
    me.doframe(epoch)
    me.doframe(location)
    out = me.measure(source, "J2000")
    return float(out["m0"]["value"]), float(out["m1"]["value"])


# ----------------------------------------------------------------------------------------------- pure helpers
def channel_index(freq_hz, tmpl_freq_hz, tol_hz: float = 1e3) -> np.ndarray:
    """Index of every frequency in the template channel axis (exact grid match within tol). Raises if any
    frequency is off the template grid."""
    f = np.asarray(freq_hz, float); tf = np.asarray(tmpl_freq_hz, float)
    o = np.argsort(tf)
    pos = np.searchsorted(tf[o], f)
    pos = np.clip(pos, 1, tf.size - 1)
    lo, hi = o[pos - 1], o[pos]
    idx = np.where(np.abs(tf[lo] - f) <= np.abs(tf[hi] - f), lo, hi)
    bad = np.abs(tf[idx] - f) > tol_hz
    if bad.any():
        raise ValueError(f"{bad.sum()} uvh5 channels not on the template frequency grid "
                         f"(e.g. {f[bad][0] / 1e6:.4f} MHz)")
    if np.unique(idx).size != idx.size:
        raise ValueError("duplicate channels across sub-band files")
    return idx


def baseline_index(a1, a2, ta1, ta2) -> np.ndarray:
    """For each template baseline (ta1, ta2), the index of the same (a1, a2) baseline in the uvh5 baseline list.
    Raises ValueError (clear message) if a template baseline is missing from the chunk."""
    key = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(a1, a2))}
    idx = np.array([key.get((int(x), int(y)), -1) for x, y in zip(ta1, ta2)])
    if (idx < 0).any():
        miss = [(int(x), int(y)) for x, y, i in zip(ta1, ta2, idx) if i < 0]
        raise ValueError(f"template/chunk baseline mismatch: {len(miss)} template baselines absent from the chunk "
                         f"(e.g. {miss[:3]}); the chunk needs a different template")
    return idx


def uvcut_mask(uvw: np.ndarray, minuv_m: float) -> np.ndarray:
    """Rows (any leading shape, last axis = uvw) whose projected |uv| is below minuv_m."""
    return np.hypot(uvw[..., 0], uvw[..., 1]) < float(minuv_m)


def freq_mask(freq_hz, ranges_mhz) -> np.ndarray:
    """Boolean per channel: True where the channel's extent [f - df/2, f + df/2] overlaps any [lo, hi] (MHz) of
    ranges_mhz (imaging.flag_freq_mhz; 2026-12-07: the GPS band, see configs/slowtrans.yaml)."""
    f = np.asarray(freq_hz, float) / 1e6
    m = np.zeros(f.size, bool)
    if not ranges_mhz or f.size == 0:
        return m
    df = float(np.median(np.abs(np.diff(np.sort(f))))) if f.size > 1 else 0.0
    for lo, hi in ranges_mhz:
        lo, hi = sorted((float(lo), float(hi)))
        m |= (f + 0.5 * df > lo) & (f - 0.5 * df < hi)
    return m


def dead_antennas(gain_abs: np.ndarray, gain_flag: np.ndarray, frac: float = 0.2) -> np.ndarray:
    """Boolean per antenna: median |g| (unflagged, over chan & pol) < frac x the median over antennas."""
    a = np.where(gain_flag, np.nan, gain_abs)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(a.reshape(a.shape[0], -1), axis=1)
            ref = np.nanmedian(med)
    return np.nan_to_num(med, nan=np.inf) < frac * ref


# ----------------------------------------------------------------------------------------------- template / bcal
def template_layout(ms: str) -> dict:
    """Baseline order, Ntimes and channel axis of a template MS; checks the row structure the writer relies on
    (rows time-major, same baseline order in every integration)."""
    from casacore.tables import table
    t = table(ms, ack=False)
    try:
        tm = t.getcol("TIME"); a1 = t.getcol("ANTENNA1"); a2 = t.getcol("ANTENNA2")
    finally:
        t.close()
    ut = np.unique(tm); nt = ut.size; nrow = tm.size
    if nrow % nt:
        raise ValueError(f"template {ms}: {nrow} rows not a multiple of {nt} integrations")
    nbl = nrow // nt
    if not (np.all(a1.reshape(nt, nbl) == a1[:nbl]) and np.all(a2.reshape(nt, nbl) == a2[:nbl])
            and np.all(tm.reshape(nt, nbl) == tm.reshape(nt, nbl)[:, :1])):
        raise ValueError(f"template {ms}: rows are not time-major with a fixed baseline order")
    if np.any(a1[:nbl] == a2[:nbl]):
        raise ValueError(f"template {ms}: contains autocorrelations")
    sp = table(ms + "/SPECTRAL_WINDOW", ack=False)
    freq = sp.getcol("CHAN_FREQ")[0]; sp.close()
    return dict(ntimes=nt, nbl=nbl, a1=a1[:nbl].copy(), a2=a2[:nbl].copy(), freq=freq, nrow=nrow)


def load_bcal(bcal: str, tmpl_freq: np.ndarray, nant: int, dead_frac: float = 0.2):
    """dsacalib bcal (CASA table) -> G (nant, nchan_tmpl, 2) complex64, GF bool, dead-antenna list.
    Channels are matched by frequency; template channels without a solution are flagged."""
    from casacore.tables import table
    b = table(bcal, ack=False)
    try:
        g = b.getcol("CPARAM"); gf = b.getcol("FLAG"); ant = b.getcol("ANTENNA1")
        spw = b.getkeyword("SPECTRAL_WINDOW")
    finally:
        b.close()
    s = table(spw, ack=False); bfreq = s.getcol("CHAN_FREQ")[0]; s.close()
    if np.unique(ant).size != ant.size:     # more than one solution per antenna: keep the first
        _, first = np.unique(ant, return_index=True)
        g, gf, ant = g[first], gf[first], ant[first]
    nant = max(nant, int(ant.max()) + 1)
    G = np.ones((nant, tmpl_freq.size, 2), np.complex64); GF = np.ones(G.shape, bool)
    # map bcal channels onto the template axis (only those on the grid)
    tf = np.asarray(tmpl_freq, float)
    j = np.rint((bfreq - tf[0]) / (tf[1] - tf[0])).astype(int) if tf.size > 1 else np.zeros(bfreq.size, int)
    ok = (j >= 0) & (j < tf.size)
    ok[ok] &= np.abs(tf[j[ok]] - bfreq[ok]) < 1e3
    G[np.ix_(ant, j[ok])] = g[:, ok]
    GF[np.ix_(ant, j[ok])] = gf[:, ok]
    dead = dead_antennas(np.abs(G), GF, dead_frac)
    dead &= ~GF.all(axis=(1, 2))           # report as 'dead' only antennas that had unflagged solutions
    GF[dead] = True
    G[GF] = 1.0
    return G, GF, [int(a) for a in np.where(dead)[0]]


# ----------------------------------------------------------------------------------------------- uvh5 read
def read_uvh5(files, tl: dict, log=print, last: int | None = None) -> dict:
    """Read the chunk's sub-band uvh5 files into the template layout.
    Returns vis (nt, nbl, nchan, 2) complex64 (uvh5 convention, NOT conj), flag (same, bool), mjd (nt,),
    a1/a2 (template order), pt_dec (rad), sb_chan (list of channel-index arrays per file).
    last: read only the last `last` integrations (the carry of an overlapping window); nt is then `last`."""
    import h5py
    nt, nbl, nch = tl["ntimes"], tl["nbl"], tl["freq"].size
    n0 = nt - int(last) if last else 0              # first integration read (time-major: rows n0*nbl ...)
    vis = np.zeros((nt - n0, nbl, nch, 2), np.complex64)
    flag = np.ones((nt - n0, nbl, nch, 2), bool)
    ref = None; covered = np.zeros(nch, bool); sb_chan = []
    for k, f in enumerate(sorted(files)):
        with h5py.File(f, "r") as h:
            H = h["Header"]
            nbl_f = int(H["Nbls"][()]); nt_f = int(H["Ntimes"][()])
            a1 = H["ant_1_array"][:nbl_f]; a2 = H["ant_2_array"][:nbl_f]
            tarr = H["time_array"][()].reshape(nt_f, nbl_f)[:, 0]
            pt_dec = float(H["extra_keywords/phase_center_dec"][()])
            fr = H["freq_array"][()].ravel()
            if ref is None:
                if nt_f != nt:
                    raise ValueError(f"Ntimes {nt_f} in {os.path.basename(f)} != template {nt}")
                bidx = baseline_index(a1, a2, tl["a1"], tl["a2"])
                ref = dict(a1=a1, a2=a2, t=tarr, pt_dec=pt_dec, nbl=nbl_f)
            else:
                if nt_f != nt or nbl_f != ref["nbl"] or not (np.array_equal(a1, ref["a1"]) and np.array_equal(a2, ref["a2"])):
                    raise ValueError(f"{os.path.basename(f)}: baseline layout differs from the first sub-band file")
                dt = np.abs(tarr - ref["t"]).max() * 86400.0
                if dt > 1.0:
                    raise ValueError(f"{os.path.basename(f)}: integration times differ by {dt:.2f} s from the first file")
                if abs(pt_dec - ref["pt_dec"]) > 1e-6:
                    raise ValueError(f"{os.path.basename(f)}: pointing Dec differs from the first sub-band file")
            cidx = channel_index(fr, tl["freq"])
            if covered[cidx].any():
                raise ValueError(f"{os.path.basename(f)}: channels already filled by another file")
            covered[cidx] = True; sb_chan.append(cidx)
            v = h["Data/visdata"][n0 * nbl_f:nt * nbl_f].reshape(nt - n0, nbl_f, fr.size, -1)
            fl = h["Data/flags"][n0 * nbl_f:nt * nbl_f].reshape(nt - n0, nbl_f, fr.size, -1)
        if v.shape[-1] != 2:
            raise ValueError(f"{os.path.basename(f)}: expected 2 polarisations, got {v.shape[-1]}")
        # place: vis[:, :, cidx, :] = v[:, bidx]  (cidx is a contiguous run for one sub-band in practice)
        o = np.argsort(cidx)
        c0, c1 = cidx[o[0]], cidx[o[-1]] + 1
        if c1 - c0 == cidx.size:
            vis[:, :, c0:c1, :] = v[:, bidx][:, :, o, :]
            flag[:, :, c0:c1, :] = fl[:, bidx][:, :, o, :]
        else:
            vis[:, :, cidx, :] = v[:, bidx]
            flag[:, :, cidx, :] = fl[:, bidx]
        del v, fl
    mjd = ref["t"][n0:] - JD_MJD
    return dict(vis=vis, flag=flag, mjd=mjd, a1=tl["a1"], a2=tl["a2"], pt_dec=ref["pt_dec"], covered=covered,
                sb_chan=sb_chan)


def read_window(prev_files, files, tl: dict, n_carry: int, log=print) -> dict:
    """An overlapping imaging window: the previous chunk's last n_carry integrations + this chunk's, in the layout
    of an extended template (tl["ntimes"] = chunk Ntimes + n_carry). Raises ValueError if the two chunks cannot be
    joined (pointing Dec, baseline layout or a time gap), so the caller falls back to an ordinary chunk."""
    tlc = dict(tl, ntimes=int(tl["ntimes"]) - int(n_carry))
    dp = read_uvh5(prev_files, tlc, log, last=int(n_carry))     # only the carried integrations
    dt = read_uvh5(files, tlc, log)
    if abs(dp["pt_dec"] - dt["pt_dec"]) > 1e-6:
        raise ValueError("window: the pointing Dec changed between the chunks")
    step = np.median(np.diff(dt["mjd"])) if len(dt["mjd"]) > 1 else 0.0
    gap = (dt["mjd"][0] - dp["mjd"][-1]) / step if step else 0.0
    if not 0.8 < gap < 1.2:
        raise ValueError(f"window: the previous chunk ends {gap:.2f} integrations before this one (not contiguous)")
    c = int(n_carry)
    return dict(vis=np.concatenate([dp["vis"][-c:], dt["vis"]], 0), flag=np.concatenate([dp["flag"][-c:], dt["flag"]], 0),
                mjd=np.concatenate([dp["mjd"][-c:], dt["mjd"]]), a1=dt["a1"], a2=dt["a2"], pt_dec=dt["pt_dec"],
                covered=dt["covered"] & dp["covered"], sb_chan=dt["sb_chan"])


def extend_template(src_ms: str, dst_ms: str, nt_out: int, log=print) -> str:
    """A template with nt_out integrations made from src_ms (fewer) by appending copies of its first integrations
    with later TIME stamps: write_ms overwrites DATA/FLAG/UVW/TIME per row, so only the row structure matters.
    Built once per (template, nt_out) under a lock; dst_ms + '.ok' marks it complete."""
    from casacore.tables import table
    ok = dst_ms + ".ok"
    if os.path.exists(ok):
        return dst_ms
    with open(dst_ms + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(ok):
            return dst_ms
        tl = template_layout(src_ms)
        nt, nbl = tl["ntimes"], tl["nbl"]
        n_add = int(nt_out) - nt
        if not 0 < n_add <= nt:
            raise ValueError(f"extend_template: cannot go from {nt} to {nt_out} integrations")
        tmp = dst_ms + ".building"
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
        shutil.copytree(src_ms, tmp)
        t = table(tmp, readonly=False, ack=False)
        try:
            nr0 = t.nrows(); k = n_add * nbl
            t.addrows(k)
            for c in t.colnames():
                try:
                    v = t.getcol(c, 0, k)
                except Exception:          # noqa: BLE001 - undefined / unreadable optional columns
                    continue
                t.putcol(c, v, nr0, k)
            ut = np.unique(t.getcol("TIME", 0, nr0)); dt = float(np.median(np.diff(ut)))
            tt = np.repeat(ut[-1] + dt * np.arange(1, n_add + 1), nbl)
            t.putcol("TIME", tt, nr0, k)
            if "TIME_CENTROID" in t.colnames():
                t.putcol("TIME_CENTROID", tt, nr0, k)
        finally:
            t.close()
        if template_layout(tmp)["ntimes"] != int(nt_out):
            raise ValueError(f"extend_template: {tmp} does not have {nt_out} integrations")
        if os.path.exists(dst_ms):
            shutil.rmtree(dst_ms)
        os.rename(tmp, dst_ms)
        with open(ok, "w") as f:
            json.dump(dict(src=src_ms, ntimes=int(nt_out)), f)
        log(f"extended template {os.path.basename(src_ms)} {nt} -> {nt_out} integrations: {dst_ms}")
    return dst_ms


def window_source(cfg: dict, job: dict, n_carry: int) -> tuple[dict | None, str]:
    """The previous chunk's raw files for an overlapping window: (dict(prev_key, prev_files, prev_injection,
    n_carry), "") or (None, reason). Uses the previous chunk's job file in incoming/<prev>/ (job.json or a claim),
    which exists from the moment it is queued, so the two chunks may be processed concurrently."""
    import glob as _glob
    from .common import stamp_key
    if not job.get("prev_stamp") or int(n_carry) <= 0:
        return None, "no previous chunk"
    pk = stamp_key(job["prev_stamp"])
    pdir = os.path.join(cfg["h20"]["incoming"], pk)
    cands = [os.path.join(pdir, "job.json")] + sorted(_glob.glob(os.path.join(pdir, "job.claimed.*"))) \
        + sorted(_glob.glob(os.path.join(pdir, "job.abandoned.*")))
    pj = None
    for c in cands:
        try:
            pj = json.load(open(c)); break
        except (OSError, ValueError):
            continue
    if pj is None:
        return None, f"no job file for the previous chunk {pk}"
    if pj.get("template_sig") != job.get("template_sig"):
        return None, f"previous chunk {pk} has another template ({pj.get('template_sig')})"
    files = [os.path.join(pdir, f) for f in pj.get("files", [])]
    if not files or not all(os.path.exists(f) for f in files):
        return None, f"raw files of the previous chunk {pk} are not all on this host"
    # sub-band sets may differ (a file missing in one chunk): read_uvh5 places channels per file, absent ones flagged
    return dict(prev_key=pk, prev_files=files, prev_injection=pj.get("injection"), n_carry=int(n_carry)), ""


# ----------------------------------------------------------------------------------------------- write
def write_ms(files, template_ms: str, out_ms: str, bcal: str | None, antpos: np.ndarray, minuv_m: float = 50.0,
             copy_template: bool = True, log=print, flag_freq_mhz=None, prev_files=None, n_carry: int = 0) -> dict:
    """Write one chunk into out_ms (a fresh copy of template_ms). bcal=None writes uncalibrated data (tests).
    flag_freq_mhz: [[lo, hi], ...] MHz ranges flagged in every row (permanent RFI masks).
    prev_files + n_carry: an overlapping window (template_ms has n_carry extra integrations): the previous chunk's
    last n_carry integrations first, then this chunk's; phase centre = meridian at the WINDOW mid-time.
    Returns an info dict (phase centre, times, flag statistics, timings)."""
    from casacore.tables import table
    T0 = time.time()
    if copy_template:
        if os.path.exists(out_ms):
            shutil.rmtree(out_ms)
        shutil.copytree(template_ms, out_ms)
    T1 = time.time()
    tl = template_layout(out_ms)
    d = read_window(prev_files, files, tl, n_carry, log) if prev_files else read_uvh5(files, tl, log)
    T2 = time.time()
    vis, flag, mjd = d["vis"], d["flag"], d["mjd"]
    nt, nbl, nch = vis.shape[:3]
    freq = tl["freq"]; lam = C / freq
    a1, a2 = d["a1"], d["a2"]
    nant = int(max(a1.max(), a2.max())) + 1
    if antpos.shape[0] < nant:
        raise ValueError(f"antpos_itrf has {antpos.shape[0]} antennas, need {nant}")
    blen = antpos[a2] - antpos[a1]                                   # (bl, 3) ITRF, uvh5 convention
    # phase centre: meridian at the chunk mid-time, J2000 (dsacalib: np.mean(time_array))
    mid = float(np.mean(mjd))
    ra0, dec0 = meridian_j2000(d["pt_dec"], mid)
    Mm = uvw_matrix(REFMJD, "HADEC", 0.0, d["pt_dec"])
    w_m = blen @ Mm[2]
    uvw = np.empty((nt, nbl, 3))
    k2pi = (-2j * np.pi / lam).astype(np.complex128)
    for it in range(nt):
        M = uvw_matrix(mjd[it], "J2000", ra0, dec0)
        uvw[it] = blen @ M.T
        dw = uvw[it, :, 2] - w_m
        vis[it] *= np.exp(dw[:, None] * k2pi[None, :]).astype(np.complex64)[:, :, None]
    T3 = time.time()
    # calibration (CASA convention on the MS-convention data: V_ms / (g_a1 conj g_a2); in uvh5 convention this is
    # V_uvh5 / (conj(g_a1) g_a2), applied before the conjugation below)
    dead = []
    if bcal:
        G, GF, dead = load_bcal(bcal, freq, nant)
        for it in range(nt):          # per integration to bound temporaries
            vis[it] /= (np.conj(G[a1]) * G[a2])
        flag |= (GF[a1] | GF[a2])[None]
    np.conjugate(vis, out=vis)
    uvw = -uvw                                                        # MS convention
    uvcut = uvcut_mask(uvw, minuv_m)                                  # (nt, bl)
    flag |= uvcut[:, :, None, None]
    fmask = freq_mask(freq, flag_freq_mhz)
    flag |= fmask[None, None, :, None]
    vis[flag] = 0                                                     # zeros under every flag (incl. absent sub-bands)
    T4 = time.time()
    nrow = nt * nbl
    t = table(out_ms, readonly=False, ack=False)
    try:
        t.putcol("DATA", vis.reshape(nrow, nch, 2))
        t.putcol("FLAG", flag.reshape(nrow, nch, 2))
        t.putcol("FLAG_ROW", flag.reshape(nrow, -1).all(axis=1))
        t.putcol("UVW", uvw.reshape(nrow, 3))
        tt = np.repeat(mjd * 86400.0, nbl)
        t.putcol("TIME", tt); t.putcol("TIME_CENTROID", tt)
    finally:
        t.close()
    ra0n = float(ra0 % (2 * np.pi))
    pdir = np.array([[[ra0n, dec0]]])
    f = table(out_ms + "/FIELD", readonly=False, ack=False)
    try:
        for c in ("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR"):
            f.putcol(c, np.repeat(pdir, f.nrows(), axis=0))
        f.putcol("TIME", np.full(f.nrows(), mid * 86400.0))
    finally:
        f.close()
    _update_aux(out_ms, ra0n, dec0, mjd)
    T5 = time.time()
    good = ~uvcut
    info = dict(
        ra0_rad=ra0n, dec0_rad=float(dec0), ra0_deg=float(np.degrees(ra0n)), dec0_deg=float(np.degrees(dec0)),
        pt_dec_deg=float(np.degrees(d["pt_dec"])), mjd=[float(x) for x in mjd], mjd_mid=mid,
        ntimes=int(nt), nbl=int(nbl), nchan=int(nch), n_files=len(files), n_carry=int(n_carry if prev_files else 0),
        missing_chan_frac=float(1.0 - d["covered"].mean()), dead_ants=dead,
        uvcut_row_frac=float(uvcut.mean()),
        freq_masked_chans=int(fmask.sum()), freq_mask_mhz=[list(map(float, r)) for r in (flag_freq_mhz or [])],
        flag_frac_writer=float(flag[good].mean()) if good.any() else 1.0,
        timings=dict(copy=round(T1 - T0, 1), read=round(T2 - T1, 1), rephase=round(T3 - T2, 1),
                     calibrate=round(T4 - T3, 1), write=round(T5 - T4, 1), total=round(T5 - T0, 1)))
    log(f"msprep {os.path.basename(out_ms)}: {len(files)} files, copy {info['timings']['copy']} s, read "
        f"{info['timings']['read']} s, rephase {info['timings']['rephase']} s, cal {info['timings']['calibrate']} s, "
        f"write {info['timings']['write']} s; centre RA {info['ra0_deg']:.4f} Dec {info['dec0_deg']:.4f}; dead {dead}; "
        f"uv-cut rows {uvcut.mean():.3f}; freq-masked channels {int(fmask.sum())}; "
        f"flagged (uv>min) {info['flag_frac_writer']:.3f}")
    return info


def _update_aux(ms: str, ra0: float, dec0: float, mjd) -> None:
    """Keep SOURCE / OBSERVATION consistent with the new chunk (wsclean ignores them; CASA tasks read them)."""
    from casacore.tables import table
    tr = np.array([[mjd[0] * 86400.0 - 6.5, mjd[-1] * 86400.0 + 6.5]])
    try:
        s = table(ms + "/SOURCE", readonly=False, ack=False)
        if s.nrows():
            s.putcol("DIRECTION", np.repeat(np.array([[ra0, dec0]]), s.nrows(), axis=0))
            s.putcol("TIME", np.full(s.nrows(), 0.5 * (tr[0, 0] + tr[0, 1])))
        s.close()
    except Exception:
        pass
    try:
        o = table(ms + "/OBSERVATION", readonly=False, ack=False)
        if o.nrows():
            o.putcol("TIME_RANGE", np.repeat(tr, o.nrows(), axis=0))
        o.close()
    except Exception:
        pass


# ----------------------------------------------------------------------------------------------- per-chunk helpers
def chunk_paths(cfg: dict, key: str) -> dict:
    h = cfg["h20"]
    return dict(incoming=os.path.join(h["incoming"], key), work=os.path.join(h["work"], key))


def msinfo_path(cfg: dict, key: str) -> str:
    return os.path.join(chunk_paths(cfg, key)["work"], "msinfo.json")


def _window_template(tdir: str, which: str, n_carry: int, log=print) -> str:
    src = os.path.join(tdir, f"{which}.ms")
    nt = template_layout(src)["ntimes"]
    return extend_template(src, os.path.join(tdir, f"{which}_w{nt + int(n_carry)}.ms"), nt + int(n_carry), log)


def prepare_chunk(cfg: dict, job: dict, which: str = "core", log=print, window: dict | None = None) -> tuple[str, dict]:
    """Write work/<key>/<which>.ms for a job. Records msinfo.json (inputs + phase centre) so the all-antenna MS
    can be made later with identical parameters. window (window_source): image the chunk together with the previous
    chunk's last n_carry integrations (an extended template). Returns (ms path, info)."""
    key = job["key"]; p = chunk_paths(cfg, key)
    os.makedirs(p["work"], exist_ok=True)
    tdir = os.path.join(cfg["h20"]["templates"], job["template_sig"])
    sig = json.load(open(os.path.join(tdir, "signature.json")))
    if sig.get("sig") not in (None, job["template_sig"]):
        raise ValueError(f"template dir {tdir} holds signature {sig.get('sig')}, job wants {job['template_sig']}")
    files = [os.path.join(p["incoming"], f) for f in job["files"]]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} job files absent, e.g. {missing[0]}")
    bcal = os.path.join(cfg["h20"]["cal"], job["bcal"])
    if not os.path.isdir(bcal):
        raise FileNotFoundError(f"bcal table {bcal} not on h20")
    antpos = np.load(os.path.join(tdir, "antpos_itrf.npy"))
    out = os.path.join(p["work"], f"{which}.ms")
    nc = int(window["n_carry"]) if window else 0
    tmpl = _window_template(tdir, which, nc, log) if window else os.path.join(tdir, f"{which}.ms")
    info = write_ms(files, tmpl, out, bcal, antpos, float(cfg["imaging"]["minuv_m"]), log=log,
                    flag_freq_mhz=cfg["imaging"].get("flag_freq_mhz"),
                    prev_files=window["prev_files"] if window else None, n_carry=nc)
    if int(sig.get("ntimes", info["ntimes"] - nc)) + nc != info["ntimes"]:
        raise ValueError(f"Ntimes {info['ntimes']} != template signature {sig.get('ntimes')} + carry {nc}")
    meta = dict(key=key, stamp=job["stamp"], files=files, bcal=bcal, template=tdir, injection=job.get("injection"),
                flag_freq_mhz=cfg["imaging"].get("flag_freq_mhz"),
                fluxscale_default=float(cfg["imaging"]["fluxscale_default"]),
                window=dict(window, prev_files=list(window["prev_files"])) if window else None)
    mi = msinfo_path(cfg, key)
    allinfo = json.load(open(mi)) if os.path.exists(mi) else {}
    allinfo.update(meta); allinfo[which] = info
    _atomic_json(mi, allinfo)
    return out, info


def make_all_ms(cfg: dict, key: str, log=print) -> str:
    """All-antenna MS for chunk <key>, written on demand from the raw (still in incoming/<key>) with the same
    bcal and injection as its core MS; cached as work/<key>/all.ms (+ all.ms.ok). Safe against concurrent callers."""
    p = chunk_paths(cfg, key)
    out = os.path.join(p["work"], "all.ms"); ok = out + ".ok"
    if os.path.exists(ok):
        return out
    mi = msinfo_path(cfg, key)
    if not os.path.exists(mi):
        raise FileNotFoundError(f"no msinfo for {key}: core MS never written on this host")
    meta = json.load(open(mi))
    if not all(os.path.exists(f) for f in meta["files"]):
        raise FileNotFoundError(f"raw files of {key} no longer on h20 (retention)")
    os.makedirs(p["work"], exist_ok=True)
    with open(os.path.join(p["work"], ".all.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if os.path.exists(ok):
            return out
        antpos = np.load(os.path.join(meta["template"], "antpos_itrf.npy"))
        win = meta.get("window")
        if win and not all(os.path.exists(f) for f in win["prev_files"]):
            raise FileNotFoundError(f"raw files of {win['prev_key']} (the window's carry) no longer on h20")
        nc = int(win["n_carry"]) if win else 0
        tmpl = _window_template(meta["template"], "all", nc, log) if win else os.path.join(meta["template"], "all.ms")
        info = write_ms(meta["files"], tmpl, out, meta["bcal"], antpos,
                        float(cfg["imaging"]["minuv_m"]), log=log,
                        flag_freq_mhz=meta.get("flag_freq_mhz", cfg["imaging"].get("flag_freq_mhz")),
                        prev_files=win["prev_files"] if win else None, n_carry=nc)
        from . import inject
        if meta.get("injection"):
            inject.inject_ms(out, meta["injection"], cfg, column="DATA", log=log, offset=nc)
        if win and win.get("prev_injection"):
            inject.inject_ms(out, win["prev_injection"], cfg, column="DATA", log=log, offset=nc - (info["ntimes"] - nc))
        with open(ok, "w") as f:
            json.dump(info, f)
    return out


def _atomic_json(path: str, obj) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--template", required=True, help="template MS (core.ms or all.ms)")
    ap.add_argument("--antpos", help="antpos_itrf.npy (default: next to the template)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bcal")
    ap.add_argument("--no-cal", action="store_true")
    ap.add_argument("--minuv", type=float, default=50.0)
    a = ap.parse_args(argv)
    antpos = np.load(a.antpos or os.path.join(os.path.dirname(a.template.rstrip("/")), "antpos_itrf.npy"))
    info = write_ms(a.files, a.template, a.out, None if a.no_cal else a.bcal, antpos, a.minuv)
    print(json.dumps({k: v for k, v in info.items() if k != "mjd"}, default=_json_default))


if __name__ == "__main__":
    sys.exit(main())
