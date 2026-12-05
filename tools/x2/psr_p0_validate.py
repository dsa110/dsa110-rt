#!/usr/bin/env python
"""P0 validation of pulsar transit folding on archived 2x data (runs on h23, CPU only).

Subcommands (read-only on /dataz; never modifies candidate dirs):

* ``astrometry`` -- compare :func:`dsart.x2.psr.astrometry.radec_to_c1_lm`
  predictions with the measured C2 (l_median, m_median) of B1933+16 single
  pulses (Level3 JSONs of candidates + candidates_rejected, and the hourly C2
  cluster CSVs); offsets in pixels vs hour angle, for each model variant.
* ``fold`` -- for each event with archived raw windows: form the 64-stream
  beam at the predicted position along the archived window (+-954 T_ext around
  the trigger: ~1 s dedispersed) (:mod:`dsart.x2.psr.beam_ref`), dedisperse at the
  catalogue DM with the
  channel reference frequencies, fold at the catalogue period (scanning a
  small relative period range for Doppler) and report profile S/N, a +-3 px
  position grid and the absolute pulse phase.

Usage (h23)::

    PY=/home/ubuntu/anaconda3/envs/dsart_h23/bin/python
    PYTHONPATH=src $PY tools/x2/psr_p0_validate.py astrometry --out /tmp/astro.json
    PYTHONPATH=src $PY tools/x2/psr_p0_validate.py fold --vm vm.npz --events 261127ofby ... --out /tmp/fold.json
    PYTHONPATH=src $PY tools/x2/psr_p0_validate.py summary /tmp/fold.json
    # value map export (search node, needs torch): ... export-vm --out vm.npz
    # a KB owner kernel (gridkern PLAN.md K5): the export carries the engine CSR's
    # per-value footprints, which beam_ref then uses (multi-cell phasors):
    #   ... export-vm --opoint 2x-baselines-ns4-cint4 --owner-kernel kb \
    #       --owner-kernel-support 1.75,1.75 --out vm_kb175.npz
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
if str(HERE / "src") not in sys.path:
    sys.path.insert(0, str(HERE / "src"))

from dsart.x2.psr import astrometry as A  # noqa: E402

#: B1933+16 = J1935+1616 (ATNF psrcat: RAJ 19:35:47.8259, DECJ +16:16:39.986).
B1933_RA_DEG = (19 + 35 / 60 + 47.8259 / 3600) * 15.0
B1933_DEC_DEG = 16 + 16 / 60 + 39.986 / 3600
B1933_DM = 158.521
B1933_P0 = 0.358738411

CAND_ROOTS = ("/dataz/dsa110/candidates", "/dataz/dsa110/candidates_rejected")
C2_CSV_GLOB = "/dataz/dsa110/operations/C2/cluster_output/c2_2*.csv"
DEFAULT_PDEC = 16.273406015527343


# ---------------------------------------------------------------------------
# astrometry
# ---------------------------------------------------------------------------


def _b1933_like(dm, ha_deg, m_rad, *, dm_lo=140.0, dm_hi=200.0, ha_max=2.5, m_max=0.004):
    return (dm_lo <= dm <= dm_hi) and abs(ha_deg) <= ha_max and abs(m_rad) <= m_max


def collect_detections(since: str = "261127", *, csv_glob: str = C2_CSV_GLOB):
    """B1933+16 C2 detections: list of dicts (ev, src, mjd, l, m, dm, snr, pdec, cls)."""
    rows = []
    for root in CAND_ROOTS:
        for d in sorted(glob.glob(os.path.join(root, "2" + "[0-9]" * 5 + "[a-z]*"))):
            ev = os.path.basename(d)
            if ev < since:
                continue
            p = os.path.join(d, "Level3", ev + ".json")
            try:
                with open(p) as f:
                    j = json.load(f)
            except (OSError, ValueError):
                continue
            c2 = j.get("c2") or {}
            if (j.get("injection") or {}).get("is_injection"):
                continue
            try:
                mjd = float(c2["t_peak_mjd"])
                l = float(c2["l_median"])
                m = float(c2["m_median"])
                dm = float(c2["dm_median"])
            except (KeyError, TypeError, ValueError):
                continue
            pdec = c2.get("pointing_dec_deg")
            rows.append(dict(ev=ev, src="L3:" + os.path.basename(root), mjd=mjd, l=l, m=m, dm=dm,
                             snr=float(c2.get("snr_max") or 0.0),
                             pdec=float(pdec) if pdec is not None else DEFAULT_PDEC,
                             cls=(j.get("trigger") or {}).get("class", ""),
                             raw=os.path.isdir(os.path.join(d, "raw"))))
    for path in sorted(glob.glob(csv_glob)):
        try:
            with open(path, newline="") as f:
                for r in csv.DictReader(f):
                    try:
                        rows.append(dict(ev=os.path.basename(path), src="csv",
                                         mjd=float(r["mjd_peak"]), l=float(r["l_median"]),
                                         m=float(r["m_median"]), dm=float(r["dm_median"]),
                                         snr=float(r["snr_max"]), pdec=DEFAULT_PDEC,
                                         cls=r.get("trigger_class", ""), raw=False))
                    except (KeyError, ValueError):
                        continue
        except OSError:
            continue
    if not rows:
        return []
    mjd = np.array([r["mjd"] for r in rows])
    ha = A.hour_angle_deg(np.full(mjd.shape, B1933_RA_DEG), np.full(mjd.shape, B1933_DEC_DEG), mjd)
    keep = []
    for r, h in zip(rows, ha):
        r["ha_deg"] = float(h)
        if _b1933_like(r["dm"], h, r["m"]):
            keep.append(r)
    # Level3 events also appear in the hourly CSVs: drop CSV duplicates (same peak MJD
    # within 0.5 s and same position).
    out, seen = [], []
    for r in sorted(keep, key=lambda r: (r["src"] == "csv", r["mjd"])):
        dup = any(abs(r["mjd"] - s["mjd"]) * 86400 < 0.5 and abs(r["l"] - s["l"]) < 1e-6
                  for s in seen)
        if dup:
            continue
        seen.append(r)
        out.append(r)
    return sorted(out, key=lambda r: r["mjd"])


def _stats(x):
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return dict(n=0)
    med = float(np.median(x))
    return dict(n=int(x.size), median=med, mean=float(np.mean(x)), std=float(np.std(x)),
                mad_sigma=float(1.4826 * np.median(np.abs(x - med))))


def run_astrometry(args) -> dict:
    dets = collect_detections(args.since)
    if args.min_snr:
        dets = [d for d in dets if d["snr"] >= args.min_snr]
    mjd = np.array([d["mjd"] for d in dets])
    pdec = np.array([d["pdec"] for d in dets])
    lmeas = np.array([d["l"] for d in dets])
    mmeas = np.array([d["m"] for d in dets])
    ha = np.array([d["ha_deg"] for d in dets])
    cell = A.CELL_RAD
    res = dict(n=len(dets), cell_rad=cell, source="B1933+16", ra_deg=B1933_RA_DEG,
               dec_deg=B1933_DEC_DEG, variants={})
    variants = {
        "sky_sin": dict(instrument=False, correct=False),
        "instrument": dict(instrument=True, correct=False),
        "instrument+corr": dict(instrument=True, correct=True),
    }
    # Outliers (sidelobe / RFI clusters that pass the DM + HA window): keep
    # detections within 4 px of the median offset of the first variant.
    clean = None
    for name, kw in variants.items():
        lp, mp = A.radec_to_c1_lm(B1933_RA_DEG, B1933_DEC_DEG, mjd, pdec, **kw)
        dl_all = (lmeas - lp) / cell
        dm_all = (mmeas - mp) / cell
        if clean is None:
            clean = ((np.abs(dl_all - np.median(dl_all)) < 4.0)
                     & (np.abs(dm_all - np.median(dm_all)) < 4.0))
            res["n_clean"] = int(clean.sum())
        dl, dm_ = dl_all[clean], dm_all[clean]
        hac = ha[clean]
        v = dict(dl_px=_stats(dl), dm_px=_stats(dm_))
        # vs hour angle: linear fit + 3 HA bins
        if len(dets) >= 3:
            v["dl_vs_ha_slope_px_per_deg"] = float(np.polyfit(hac, dl, 1)[0])
            v["dm_vs_ha_slope_px_per_deg"] = float(np.polyfit(hac, dm_, 1)[0])
            edges = np.array([-2.5, -0.75, 0.75, 2.5])
            bins = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                s = (hac >= lo) & (hac < hi)
                bins.append(dict(ha_lo=float(lo), ha_hi=float(hi), dl=_stats(dl[s]),
                                 dm=_stats(dm_[s])))
            v["ha_bins"] = bins
        res["variants"][name] = v
        if name == "instrument":
            for d, a, b, pl, pm in zip(dets, dl_all, dm_all, lp, mp):
                d["dl_px"] = float(a)
                d["dm_px"] = float(b)
                d["l_pred"] = float(pl)
                d["m_pred"] = float(pm)
    res["detections"] = dets
    return res


def _print_astrometry(res: dict) -> None:
    print(f"B1933+16 detections: n={res['n']} (clean {res.get('n_clean')})  cell={res['cell_rad']:.6e} rad")
    for name, v in res["variants"].items():
        a, b = v["dl_px"], v["dm_px"]
        if a.get("n", 0) == 0:
            continue
        print(f"  {name:16s} dl median {a['median']:+.2f} px (mean {a['mean']:+.2f}, std "
              f"{a['std']:.2f}, MAD-sigma {a['mad_sigma']:.2f})   dm median {b['median']:+.2f} px "
              f"(mean {b['mean']:+.2f}, std {b['std']:.2f})   slope dl/dHA "
              f"{v.get('dl_vs_ha_slope_px_per_deg', float('nan')):+.3f} px/deg, dm/dHA "
              f"{v.get('dm_vs_ha_slope_px_per_deg', float('nan')):+.3f}")
        for bn in v.get("ha_bins", []):
            if bn["dl"].get("n", 0):
                print(f"      HA [{bn['ha_lo']:+.2f},{bn['ha_hi']:+.2f}) deg n={bn['dl']['n']:3d}  "
                      f"dl {bn['dl']['median']:+.2f}  dm {bn['dm']['median']:+.2f}")


# ---------------------------------------------------------------------------
# fold
# ---------------------------------------------------------------------------

#: psrcat -e J1935+1616 (TDB units): PEPOCH, F0, F1, F2.
B1933_EPH = dict(PEPOCH=46434.0, F0=2.787546496219, F1=-4.6642103e-14, F2=1.449e-26)
PLAN_PATH = "/home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz"
SEARCH_SIDS = (1, 2, 9, 13)
NATIVE_S = 32.768e-6


def _event_dir(ev: str):
    for root in CAND_ROOTS:
        d = os.path.join(root, ev)
        if os.path.isdir(d):
            return d
    return None


def _read_one_slab(raw_dir: str, d: int):
    from dsart.x2.cutout.raw_archive import _read_slab, slab_filename
    return _read_slab(Path(raw_dir) / slab_filename(d))


def _anchor_mjd(evdir: str, sid: int, g: int):
    """``mjd_at_native_0`` of the event's half: from its cutout (mjd_t0 at t0_ext), else
    the Level3 C2 t_peak (at peak_event_specnum). Returns (anchor, source, other-anchor)."""
    out = []
    cz = os.path.join(evdir, "cutouts", f"cutout_s{sid}_g{g}.npz")
    if os.path.isfile(cz):
        with np.load(cz, allow_pickle=False) as z:
            if float(z["mjd_t0"]) > 0:
                npe = int(z["native_per_ext"])
                out.append((float(z["mjd_t0"]) - int(z["t0_ext"]) * npe * NATIVE_S / 86400.0,
                            "cutout"))
    ev = os.path.basename(evdir)
    try:
        with open(os.path.join(evdir, "Level3", ev + ".json")) as f:
            c2 = json.load(f)["c2"]
        out.append((float(c2["t_peak_mjd"]) - int(c2["peak_event_specnum"]) * 16 * NATIVE_S / 86400.0,
                    "level3"))
    except (OSError, KeyError, ValueError, TypeError):
        pass
    if not out:
        return None, "", None
    return out[0][0], out[0][1], (out[1][0] if len(out) > 1 else None)


def ephemeris_phase(mjd_topo_inf, *, ra_deg=B1933_RA_DEG, dec_deg=B1933_DEC_DEG, eph=B1933_EPH):
    """Pulse phase (turns, float64 fractional + integer part dropped) at topocentric
    infinite-frequency UTC MJDs: barycentric (astropy Roemer + TDB) + F0/F1/F2 series."""
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time
    import astropy.units as u
    A._iers_offline()
    site = EarthLocation(lat=A.OVRO_LAT_DEG * u.deg, lon=A.OVRO_LON_DEG * u.deg,
                         height=A.OVRO_HEIGHT_M * u.m)
    t = Time(np.asarray(mjd_topo_inf, np.float64), format="mjd", scale="utc", location=site)
    ltt = t.light_travel_time(SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg), kind="barycentric")
    tb = t.tdb + ltt
    ref = Time(eph["PEPOCH"], format="mjd", scale="tdb")
    dtd = (tb.jd1 - ref.jd1) + (tb.jd2 - ref.jd2)                 # days, two-part
    dt = np.asarray(dtd, np.longdouble) * np.longdouble(86400.0)
    ph = (np.longdouble(eph["F0"]) * dt + np.longdouble(eph["F1"]) * dt ** 2 / 2
          + np.longdouble(eph["F2"]) * dt ** 3 / 6)
    return np.asarray(ph - np.floor(ph), np.float64), np.asarray(ph, np.longdouble)


def fold_series(x, w, phase, nbin):
    """Weighted fold: mean of x per phase bin (bins with no weight -> nan)."""
    b = np.floor(np.mod(phase, 1.0) * nbin).astype(np.int64) % nbin
    s = np.bincount(b, weights=x * w, minlength=nbin)
    c = np.bincount(b, weights=w, minlength=nbin)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / c, c


def profile_snr(prof, counts=None, *, max_w=None):
    """Boxcar S/N of a folded profile: best over widths 1..max_w bins and all
    phases (circular), off-pulse = bins outside the best window +- its width,
    robust sigma (MAD) of the off-pulse bins. Returns (snr, peak_bin, width)."""
    p = np.asarray(prof, np.float64)
    nb = p.size
    good = np.isfinite(p)
    if good.sum() < nb // 2:
        return float("nan"), -1, 0
    p = np.where(good, p, np.nanmedian(p))
    max_w = max_w or max(1, nb // 8)
    best = (-np.inf, 0, 1)
    med = np.median(p)
    sig0 = 1.4826 * np.median(np.abs(p - med)) or np.std(p) or 1.0
    for w in range(1, max_w + 1):
        cs = np.convolve(np.concatenate([p, p[:w - 1]]), np.ones(w), "valid")[:nb]
        k = int(np.argmax(cs))
        snr = (cs[k] - w * med) / (sig0 * np.sqrt(w))
        if snr > best[0]:
            best = (snr, k, w)
    _, k, w = best
    on = (np.arange(nb) - k) % nb < w
    guard = ((np.arange(nb) - k + w) % nb) < 3 * w
    off = ~guard & ~on
    mo = np.median(p[off])
    so = 1.4826 * np.median(np.abs(p[off] - mo)) or np.std(p[off]) or 1.0
    snr = float((p[on].sum() - w * mo) / (so * np.sqrt(w)))
    return snr, int((k + w // 2) % nb), int(w)


def run_fold_event(ev: str, *, plan, vm, dm=B1933_DM, nbin=128, grid_px=3, grid_step=1.0,
                   fine_grid=True, period_scan=2e-4, n_period=41, check_ref=True) -> dict:
    from dsart.x2.plan import NATIVE_SAMPLE_US, subband_ref_freqs_GHz
    import dsart.x2.plan as Pm
    from dsart.x2.psr import beam_ref as B

    t_start = time.time()
    res = dict(event=ev)
    evdir = _event_dir(ev)
    if evdir is None:
        return dict(res, error="no event dir")
    d, f, shifts_plan, fdm = B.fine_shifts_for_dm(plan, dm)
    half = int(plan.owner_half[d])
    sid, g = SEARCH_SIDS[half // 2], half % 2
    raw_dir = os.path.join(evdir, "raw", f"raw_s{sid}_g{g}")
    res.update(coarse_d=d, fine_global=f, fine_dm=fdm, half=half, sid=sid, g=g)
    if not os.path.isfile(os.path.join(raw_dir, f"raw_d{d:03d}.npz")):
        return dict(res, error=f"no raw slab {raw_dir}/raw_d{d:03d}.npz")
    slab = _read_one_slab(raw_dir, d)
    if int(slab.extra.get("pattern_id", -1)) != int(vm.pattern_id):
        return dict(res, error=f"pattern {slab.extra.get('pattern_id')} != value map {vm.pattern_id}")
    tn = int(slab.t_native)
    ts = tn * NATIVE_SAMPLE_US * 1e-6
    lo, n = int(slab.row0), int(slab.n_rows)
    anchor, asrc, anchor2 = _anchor_mjd(evdir, sid, g)
    if anchor is None:
        return dict(res, error="no time anchor")
    res.update(anchor_mjd=anchor, anchor_src=asrc, row0=lo, n_rows=n, t_native=tn,
               anchor_diff_s=None if anchor2 is None else (anchor2 - anchor) * 86400.0,
               valid_frac=float(np.mean(slab.valid)))
    with open(os.path.join(evdir, "Level3", ev + ".json")) as fh:
        c2 = json.load(fh)["c2"]
    pdec = float(c2.get("pointing_dec_deg") or DEFAULT_PDEC)
    res.update(c2_l=c2["l_median"], c2_m=c2["m_median"], c2_t_peak_mjd=c2["t_peak_mjd"],
               c2_snr=c2["snr_max"], c2_dm=c2["dm_median"])
    # track: MJD of each stream row (arrival at the sub-band reference frequency)
    rows_abs = lo + np.arange(n)
    mjd_rows = anchor + rows_abs * tn * NATIVE_S / 86400.0
    sub = np.arange(0, n, 64)
    lt, mt = A.radec_to_c1_lm(B1933_RA_DEG, B1933_DEC_DEG, mjd_rows[sub], pdec)
    rr_s, cc_s = A.lm_to_rowcol(lt, mt, vm.cell_rad, vm.n_grid)
    rr = np.interp(np.arange(n), sub, rr_s)
    cc = np.interp(np.arange(n), sub, cc_s)
    res.update(pred_row_mid=float(rr[n // 2]), pred_col_mid=float(cc[n // 2]))
    # dedispersion at the catalogue DM with the channel reference frequencies
    ref = subband_ref_freqs_GHz(plan.chan_sum_factor, plan.n_sub).reshape(-1)
    delays = B.dm_delays_rows(dm, ref, t_sample_s=ts)
    sh = np.rint(delays).astype(np.int64)
    res["shift_vs_plan_fine_max_abs"] = int(np.abs(sh - shifts_plan).max())
    out_rows = np.arange(lo + int(sh.max()), lo + n + int(sh.min()))
    t_inf_off_s = 1e-3 * Pm._K * dm / float(Pm._NU_BOT) ** 2
    mjd_out = anchor + out_rows * tn * NATIVE_S / 86400.0 - t_inf_off_s / 86400.0
    # position grid: integer offsets +-grid_px (+ a fine +-1 px grid at 0.25 px)
    offs = [(dy, dx) for dy in np.arange(-grid_px, grid_px + 1e-9, grid_step)
            for dx in np.arange(-grid_px, grid_px + 1e-9, grid_step)]
    if fine_grid:
        offs += [(dy, dx) for dy in np.arange(-1.0, 1.0001, 0.25) for dx in np.arange(-1.0, 1.0001, 0.25)
                 if not (float(dy).is_integer() and float(dx).is_integer())]
    offs = np.asarray(offs, np.float64)
    i0 = int(np.flatnonzero((np.abs(offs[:, 0]) < 1e-9) & (np.abs(offs[:, 1]) < 1e-9))[0])
    t0 = time.time()
    beams, valid = B.stream_beams_grid(slab, vm, lo=lo, n=n, rows=rr, cols=cc, offsets=offs)
    res["beam_s"] = round(time.time() - t0, 1)
    res["stream_valid_frac"] = float(valid.mean())
    series, nval = B.dedisperse(beams, valid, sh, lo=lo, out_rows=out_rows)   # [P, T]
    full = nval == valid.shape[0]
    res.update(n_out=int(out_rows.size), n_out_full=int(full.sum()),
               t_out_s=float(full.sum() * ts))
    x0 = series[i0]
    w = full.astype(np.float64)
    # ephemeris fold (absolute phase) + period scan (topocentric, relative)
    ph_frac, ph_ld = ephemeris_phase(mjd_out)
    prof, cnt = fold_series(x0, w, ph_frac, nbin)
    snr, pk, wid = profile_snr(prof, cnt)
    # period scan: phase = ph_ephem * (1 + eps) around the window centre
    eps = np.linspace(-period_scan, period_scan, n_period)
    mid = np.asarray(ph_ld - ph_ld[ph_ld.size // 2], np.float64)
    scan = []
    for e in eps:
        p_, _ = fold_series(x0, w, ph_frac[ph_frac.size // 2] + mid * (1.0 + e), nbin)
        scan.append(profile_snr(p_)[0])
    scan = np.asarray(scan)
    # position grid S/N at the ephemeris fold
    grid_snr = np.array([profile_snr(fold_series(series[k], w, ph_frac, nbin)[0])[0]
                         for k in range(offs.shape[0])])
    kb = int(np.nanargmax(grid_snr))
    # sub-pixel peak: S/N-weighted centroid of the fine grid's top points
    fine = (np.abs(offs[:, 0]) <= 1.0 + 1e-9) & (np.abs(offs[:, 1]) <= 1.0 + 1e-9)
    gs = np.where(fine, grid_snr, np.nan)
    top = fine & (gs >= np.nanmax(gs) - 0.5 * (np.nanmax(gs) - np.nanmedian(gs)))
    cen = (np.average(offs[top], axis=0, weights=gs[top] - np.nanmin(gs[top]) + 1e-6)
           if top.sum() else offs[kb])
    # single-pulse view: brightest dedispersed sample (boxcar 4) and its phase
    xb = np.convolve(np.where(full, x0, 0.0), np.ones(4) / 2.0, "same")
    jb = int(np.argmax(xb))
    rms = 1.4826 * np.median(np.abs(x0[full] - np.median(x0[full])))
    res.update(
        snr_fold=snr, peak_bin=pk, width_bins=wid, peak_phase=(pk + 0.5) / nbin,
        profile=[None if not np.isfinite(v) else round(float(v), 4) for v in prof],
        period_scan_eps=eps.tolist(), period_scan_snr=scan.round(2).tolist(),
        period_best_eps=float(eps[int(np.nanargmax(scan))]),
        grid_offsets=offs.tolist(), grid_snr=grid_snr.round(2).tolist(),
        grid_best=offs[kb].tolist(), grid_best_snr=float(grid_snr[kb]),
        grid_centroid=[float(cen[0]), float(cen[1])],
        snr_at_pred=float(grid_snr[i0]),
        sp_peak_mjd=float(mjd_out[jb] + t_inf_off_s / 86400.0), sp_peak_phase=float(ph_frac[jb]),
        sp_peak_snr4=float(xb[jb] / rms) if rms > 0 else None,
        sp_peak_minus_c2_s=float((mjd_out[jb] + t_inf_off_s / 86400.0 - c2["t_peak_mjd"]) * 86400.0),
    )
    if check_ref:
        res["ref_check"] = check_against_reference(slab, vm, d=d, f=f, plan=plan, evdir=evdir,
                                                   sid=sid, g=g)
    res["wall_s"] = round(time.time() - t_start, 1)
    return res


def owner_csr_for(vm, kern):
    """The engine's owner CSR for a multi-cell owner kernel (None for nearest: the
    value cells are the footprints). Needs the gridkern K1-MAP builder (the
    ``owner_kernel`` keyword of ``valuemap.dm_inputs_from_value_map``)."""
    if kern.is_nearest:
        return None
    from dsart.x2.search.valuemap import dm_inputs_from_value_map
    try:
        inp = dm_inputs_from_value_map(vm, owner_kernel=kern)
    except TypeError as exc:
        raise SystemExit(f"this checkout's dm_inputs_from_value_map has no owner_kernel "
                         f"support (gridkern K1-MAP not merged): {exc}")
    if getattr(inp.csr, "ent_weight", None) is None:
        raise SystemExit(f"owner kernel {kern.label()}: the CSR carries no entry weights")
    return inp.csr


def check_against_reference(slab, vm, *, d, f, plan, evdir, sid, g, n_rows=48) -> dict:
    """beam_ref (sum of the 64 stream beams with fine f's stage-2 shifts) vs
    search2x_ref.reimage_from_raw at integer pixels, and vs the engine's cutout stamp."""
    from dsart.x2.psr import beam_ref as B
    from dsart.x2.ref import search2x_ref as R
    kern = str(getattr(vm, "owner_kernel", "nearest") or "nearest")
    flat = kern != "nearest"          # KB engine images are noise-flattened per pixel (K4)
    out = {"owner_kernel": kern}
    f_loc = int(np.flatnonzero(np.asarray(slab.fine_global) == f)[0])
    sh = np.asarray(slab.shifts)[f_loc].astype(np.int64)
    out["slab_shifts_eq_plan"] = bool(np.array_equal(sh, np.asarray(plan.stage2_bins[f])))
    cz = os.path.join(evdir, "cutouts", f"cutout_s{sid}_g{g}.npz")
    z = dict(np.load(cz, allow_pickle=False)) if os.path.isfile(cz) else None
    lo, n = int(slab.row0), int(slab.n_rows)
    if z is not None:
        t0e = int(z["stamp_t0_ext"]) + 8
        prow, pcol = int(z["l_pix_req"]), int(z["m_pix_req"])
    else:
        t0e = lo + int(sh.max()) + 100
        prow, pcol = 128, 128
    t0e = int(np.clip(t0e, lo + int(sh.max()), lo + n + int(sh.min()) - n_rows))
    ext = int(slab.t_native) // 16
    try:
        import dsart.image.imager  # noqa: F401  (torch)
    except ImportError:
        # h23 has no torch: the reference's edge mask is (-1)^(i+j) with the DC pixel
        # and an outer border zeroed; every pixel checked here is interior.
        def _mask(N, kernel_support=1):
            ii, jj = np.indices((N, N))
            m = np.where((ii + jj) % 2 == 0, 1.0, -1.0)
            m[N // 2, N // 2] = 0.0
            return m
        R.ref_edge_mask = _mask
        out["edge_mask"] = "numpy fallback (no torch)"
    img = R.reimage_from_raw(slab, f_loc, t0e * ext, n_rows * ext, ext_factor=ext, value_map=vm)
    img = img[::ext]
    rows = np.arange(t0e, t0e + n_rows)
    pix = [(prow, pcol), (129, 128), (prow + 5, pcol - 7), (100, 200)]   # (128,128) = DC: masked
    errs, mags = [], []
    for (r, c) in pix:
        bm, vd = B.stream_beams(slab, vm, lo=lo, n=n, rows=float(r), cols=float(c),
                                flatten=flat)
        s, _ = B.dedisperse(bm, vd, sh, lo=lo, out_rows=rows)
        errs.append(float(np.max(np.abs(s - img[:, r, c]))))
        mags.append(float(np.max(np.abs(img[:, r, c]))))
    out.update(ref_pixels=pix, ref_max_abs_err=errs, ref_max_abs=mags, ref_rows=[int(t0e), n_rows])
    # engine: cutout stamp (fp16, Layer-1 normalised by sigma_applied) at the stamp pixels
    if z is not None and z["stamp"].size:
        fg = np.asarray(z["fine_global_idx"])
        sf = np.asarray(z["stamp_fine"])
        k = np.flatnonzero(fg[sf] == f)
        if k.size:
            k = int(k[0])
            st = np.asarray(z["stamp"], np.float64)[:, k]                    # [Ts, P, P]
            P = st.shape[-1]
            hp = P // 2
            ts0 = int(z["stamp_t0_ext"]) // ext
            srows = ts0 + np.arange(st.shape[0])
            ok = (srows - int(sh.max()) >= lo) & (srows - int(sh.min()) < lo + n)
            sig = np.asarray(z["sigma_applied"], np.float64)[
                np.clip(srows * ext - int(z["t0_ext"]), 0, z["sigma_applied"].shape[0] - 1),
                int(np.flatnonzero(fg == f)[0])]
            res_e = []
            for (dy, dx) in [(0, 0), (3, -2), (-5, 4), (8, 8)]:
                bm, vd = B.stream_beams(slab, vm, lo=lo, n=n, rows=float(prow + dy),
                                        cols=float(pcol + dx), flatten=flat)
                s, _ = B.dedisperse(bm, vd, sh, lo=lo, out_rows=srows)
                e = st[:, hp + dy, hp + dx]
                mine = s / sig
                m = ok & np.isfinite(e)
                if m.sum() > 4:
                    cc_ = float(np.corrcoef(mine[m], e[m])[0, 1])
                    gain = float(np.dot(mine[m], e[m]) / np.dot(mine[m], mine[m]))
                    rmsd = float(np.sqrt(np.mean((mine[m] - e[m]) ** 2)))
                    res_e.append(dict(dy=dy, dx=dx, n=int(m.sum()), corr=cc_, gain=gain, rms_diff=rmsd,
                                      rms_engine=float(np.std(e[m]))))
            out["engine_stamp"] = res_e
            out["engine_row_valid"] = np.asarray(z["row_valid"]).mean(0).tolist()
    return out


def run_fold(args) -> dict:
    from dsart.x2.plan import TieredDmPlan
    from dsart.x2.psr.beam_ref import value_map_from_npz
    plan = TieredDmPlan.from_npz(args.plan)
    vm = value_map_from_npz(args.vm)
    out = dict(plan=args.plan, plan_id=hex(plan.plan_id), vm=args.vm, pattern_id=int(vm.pattern_id),
               dm=args.dm, nbin=args.nbin, events=[])
    for i, ev in enumerate(args.events):
        try:
            r = run_fold_event(ev, plan=plan, vm=vm, dm=args.dm, nbin=args.nbin,
                               grid_px=args.grid_px,
                               check_ref=(not args.no_ref) and i < args.ref_first)
        except Exception as exc:                                      # noqa: BLE001
            import traceback
            r = dict(event=ev, error=repr(exc), tb=traceback.format_exc()[-2000:])
        out["events"].append(r)
        _print_fold_row(r)
        sys.stdout.flush()
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(out, fh, indent=1, default=float)
    out["summary"] = summarize_fold(out["events"])
    _print_summary(out["summary"])
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1, default=float)
    return out


def _circ_mean(ph):
    z = np.exp(2j * np.pi * np.asarray(ph, np.float64))
    return float(np.angle(z.mean()) / (2 * np.pi)) % 1.0, float(np.abs(z.mean()))


def grid_peak_fit(offsets, snr, *, radius=0.5):
    """Sub-pixel S/N peak: least-squares paraboloid over the grid points within
    ``radius`` px (both axes) of the best point; returns (d_row, d_col) or None."""
    o = np.asarray(offsets, np.float64)
    z = np.asarray(snr, np.float64)
    k = int(np.nanargmax(z))
    sel = (np.abs(o[:, 0] - o[k, 0]) <= radius + 1e-9) & (np.abs(o[:, 1] - o[k, 1]) <= radius + 1e-9)
    sel &= np.isfinite(z)
    if sel.sum() < 6:
        return None
    y, x = o[sel, 0], o[sel, 1]
    A_ = np.vstack([np.ones_like(x), y, x, y * y, x * x, x * y]).T
    c, *_ = np.linalg.lstsq(A_, z[sel], rcond=None)
    H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
    if np.linalg.det(H) <= 0 or H[0, 0] >= 0:
        return None
    p = np.linalg.solve(H, -np.array([c[1], c[2]]))
    if np.any(np.abs(p - o[k]) > 2 * radius):
        return None
    return [float(p[0]), float(p[1])]


def summarize_fold(events) -> dict:
    """Cross-event numbers: S/N, the position-grid peak, and the absolute-phase
    consistency (folded-profile peak phase and brightest single-pulse phase from
    the ephemeris; wrapped deviations from the circular mean, plus a linear drift
    fit vs MJD that absorbs an F0 error of the 40-yr extrapolated ephemeris)."""
    ok = [e for e in events if "error" not in e]
    s = dict(n=len(ok), n_err=len(events) - len(ok),
             errors={e["event"]: e["error"] for e in events if "error" in e})
    if not ok:
        return s
    snr = np.array([e["snr_fold"] for e in ok])
    fits = [grid_peak_fit(e["grid_offsets"], e["grid_snr"]) for e in ok]
    for e, f_ in zip(ok, fits):
        e["grid_peak_fit"] = f_
    fa = np.array([f_ for f_ in fits if f_ is not None])
    int_best = [e["grid_best"] for e in ok]
    s.update(snr_median=float(np.median(snr)), snr_min=float(snr.min()), snr_max=float(snr.max()),
             snr_at_pred_over_best_median=float(np.median(
                 [e["snr_at_pred"] / e["grid_best_snr"] for e in ok])),
             n_peak_at_pred=int(sum(1 for b in int_best if b == [0.0, 0.0])),
             n_best_within_quarter_px=int(sum(1 for b in int_best
                                                if abs(b[0]) <= 0.25 and abs(b[1]) <= 0.25)),
             peak_fit_n=int(fa.shape[0]),
             peak_fit_median=np.median(fa, axis=0).tolist() if fa.size else None,
             peak_fit_mean=fa.mean(axis=0).tolist() if fa.size else None,
             peak_fit_std=fa.std(axis=0).tolist() if fa.size else None,
             centroid_median=np.median(np.array([e["grid_centroid"] for e in ok]), axis=0).tolist())
    for key in ("sp_peak_phase", "peak_phase"):
        ph = np.array([e[key] for e in ok])
        mu, R = _circ_mean(ph)
        dev = (ph - mu + 0.5) % 1.0 - 0.5
        mjd = np.array([e["c2_t_peak_mjd"] for e in ok])
        A_ = np.vstack([np.ones_like(mjd), mjd - mjd.mean()]).T
        coef, *_ = np.linalg.lstsq(A_, dev, rcond=None)
        resid = dev - A_ @ coef
        s[key] = dict(mean=mu, R=R, dev=dev.round(4).tolist(), std=float(np.std(dev)),
                      max_abs=float(np.max(np.abs(dev))),
                      drift_turns_per_day=float(coef[1]), resid_std=float(np.std(resid)),
                      resid_max_abs=float(np.max(np.abs(resid))))
    dt = np.array([e["sp_peak_minus_c2_s"] for e in ok])
    s["sp_minus_c2_s"] = dict(median=float(np.median(dt)), max_abs=float(np.max(np.abs(dt))))
    return s


def _print_summary(s: dict) -> None:
    for k, v in s.items():
        print(f"{k}: {json.dumps(v, default=float)}")


def _print_fold_row(r: dict) -> None:
    if "error" in r:
        print(f"{r['event']}: ERROR {r['error']}")
        return
    rc = r.get("ref_check", {})
    print(f"{r['event']} s{r['sid']}g{r['g']} d{r['coarse_d']} t={r['n_out_full'] * r['t_native'] * NATIVE_S:.2f}s "
          f"valid {r['stream_valid_frac']:.3f}  S/N fold {r['snr_fold']:.1f} @pred {r['snr_at_pred']:.1f}  "
          f"peak phase {r['peak_phase']:.3f} (w{r['width_bins']})  grid best {r['grid_best']} "
          f"({r['grid_best_snr']:.1f}) centroid ({r['grid_centroid'][0]:+.2f},{r['grid_centroid'][1]:+.2f})  "
          f"P-scan best eps {r['period_best_eps']:+.1e}  sp phase {r['sp_peak_phase']:.3f} "
          f"sp-c2 {r['sp_peak_minus_c2_s']:+.3f}s  anchor diff {r['anchor_diff_s']}  "
          f"ref err {['%.1e' % e for e in rc.get('ref_max_abs_err', [])]}  "
          f"engine {[(round(x['corr'], 3), round(x['gain'], 3)) for x in rc.get('engine_stamp', [])]}  "
          f"[{r['wall_s']}s]")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("astrometry")
    a.add_argument("--since", default="261127")
    a.add_argument("--min-snr", type=float, default=0.0)
    a.add_argument("--out", default="")
    e = sub.add_parser("export-vm", help="(search node: needs torch) export the production "
                       "value map for beam_ref.value_map_from_npz")
    e.add_argument("--opoint", default="2x-gridded-ns4-cint4")
    e.add_argument("--antpos", default="/home/ubuntu/proj/dsa110-shell/dsa110-xengine/utils/antennas.out")
    e.add_argument("--dec", type=float, default=DEFAULT_PDEC)
    e.add_argument("--owner-kernel", default="nearest", help="nearest | kb (gridkern K5)")
    e.add_argument("--owner-kernel-support", default=None, help="WU,WV (kb), e.g. 1.75,1.75")
    e.add_argument("--owner-kernel-beta", default=None, help="BU,BV | auto (kb)")
    e.add_argument("--out", required=True)
    fo = sub.add_parser("fold")
    fo.add_argument("--events", nargs="+", required=True)
    fo.add_argument("--vm", required=True, help="value map npz (export-vm on a search node)")
    fo.add_argument("--plan", default=PLAN_PATH)
    fo.add_argument("--dm", type=float, default=B1933_DM)
    fo.add_argument("--nbin", type=int, default=128)
    fo.add_argument("--grid-px", type=int, default=3)
    fo.add_argument("--no-ref", action="store_true")
    fo.add_argument("--ref-first", type=int, default=3,
                    help="reference/engine checks on the first N events only (slow)")
    fo.add_argument("--out", default="")
    su = sub.add_parser("summary", help="recompute the cross-event summary of a fold JSON")
    su.add_argument("json")
    args = ap.parse_args(argv)
    if args.cmd == "summary":
        with open(args.json) as fh:
            out = json.load(fh)
        for r in out["events"]:
            _print_fold_row(r)
        _print_summary(summarize_fold(out["events"]))
        return 0
    if args.cmd == "fold":
        run_fold(args)
        return 0
    if args.cmd == "export-vm":
        from dsart.x2.opoint import opoint_from_id
        from dsart.x2.prod_inputs import value_map_for
        from dsart.x2.psr.beam_ref import value_map_to_npz
        from dsart.x2.search.owner_kernel import parse_owner_kernel
        kern = parse_owner_kernel(args.owner_kernel, args.owner_kernel_support,
                                  args.owner_kernel_beta)
        vm = value_map_for(opoint_from_id(args.opoint), args.antpos, args.dec)
        csr = owner_csr_for(vm, kern)
        value_map_to_npz(vm, args.out, csr=csr, owner_kernel=kern.label())
        print(f"pattern_id {int(vm.pattern_id)} streams {len(vm.streams)} owner kernel "
              f"{kern.label()} -> {args.out}")
        return 0
    if args.cmd == "astrometry":
        t0 = time.time()
        res = run_astrometry(args)
        _print_astrometry(res)
        print(f"({time.time() - t0:.1f} s)")
        if args.out:
            with open(args.out, "w") as f:
                json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
