"""Within-chunk grouping of detections into events, event light-curve summaries and informational annotations
(DESIGN.md §Detection, grouping).

    (1) sidelobe merge: detections in the SAME test image (w, sym|step, t) within sidelobe_merge_arcmin of a brighter
        one are dropped (PSF sidelobes) -- the only rule that removes detections besides the detection threshold;
    (2) same position (< same_pos_arcmin) at any time/width/statistic -> one EVENT (members = every detection).
        Position and peak window come from the highest-S/N member. Flux and duration come from the peak-pixel
        light curve over the contiguous span >= 50 % of the in-window peak (fixes S/2 step-halving of long events).

No astrophysical vetoes (user decision 2026-12-07: variable known sources must come through as normal candidates).
Every event gets 'vetoes': [] for schema compatibility plus informational annotations, never filters (the separate
instrumental auto-reject tests, narrow-band and not-in-visibilities, run in products.run / spectra.event_checks and
DROP failing events before they are stored):
    nvss         nearest NVSS (> 40 mJy) source {name, sep_arcmin, flux_mjy}
    near_bright  {name, sep_arcmin, app_jy} of the brightest source > 3 Jy apparent (image units) within 15', or None
    planet       {name, sep_arcmin} of the Moon / a planet within search.planet_annotate_arcmin (5') of the event
                 (+ the Moon's disc), else None; set by annotate_planets in products.run BEFORE the auto-reject tests,
                 which never drop a planet event (user 2026-12-07: keep planets, label them)
    psf_sidelobe_of  {event_id, psf_frac} when the deep PSF predicts the event's peak as a sidelobe of a brighter
                 simultaneous event farther than sidelobe_merge_arcmin away (val <= 1.5 x brighter x |PSF|), or None
    elongation   second-moment axis ratio of the detection image around the peak / the PSF's
"""
from __future__ import annotations

import datetime as _dt
import functools
import json
import math
import os

import numpy as np

from .common import UTC, ang_sep_deg, cand_name, pb_gauss, planet_positions

MJD_UNIX0 = 40587.0


def mjd2dt(mjd: float) -> _dt.datetime:
    return _dt.datetime.fromtimestamp((float(mjd) - MJD_UNIX0) * 86400.0, UTC)


def mjd2iso(mjd: float) -> str:
    return mjd2dt(mjd).strftime("%Y-%m-%dT%H:%M:%S")


# ----------------------------------------------------------------------------------------------- PSF
class PSF:
    """Deep (chunk) PSF, peak-normalised, for sidelobe prediction and the elongation reference."""

    def __init__(self, img: np.ndarray):
        img = np.nan_to_num(np.asarray(img, float).squeeze())
        py, px = np.unravel_index(np.argmax(img), img.shape)
        self.img = img / img[py, px]
        self.py, self.px = int(py), int(px)
        self.axis_ratio = axis_ratio(self.img, self.py, self.px)

    @classmethod
    def from_fits(cls, path: str | None):
        if not path:
            return None
        try:
            from astropy.io import fits
            return cls(fits.getdata(path))
        except Exception:
            return None

    def at(self, dx: int, dy: int, slack: int = 1) -> float:
        """max |PSF| within +-slack px of offset (dx, dy) from the peak (0 outside the PSF image)."""
        y, x = self.py + int(dy), self.px + int(dx)
        ny, nx = self.img.shape
        y0, y1, x0, x1 = max(y - slack, 0), min(y + slack + 1, ny), max(x - slack, 0), min(x + slack + 1, nx)
        if y0 >= y1 or x0 >= x1:
            return 0.0
        return float(np.abs(self.img[y0:y1, x0:x1]).max())


def axis_ratio(img: np.ndarray, y: int, x: int, half: int = 7, frac: float = 0.5) -> float:
    """Second-moment axis ratio (>= 1) of the >= frac*peak region connected to (y, x) in a (2 half + 1)^2 box."""
    from scipy.ndimage import label
    ny, nx = img.shape
    y0, y1, x0, x1 = max(y - half, 0), min(y + half + 1, ny), max(x - half, 0), min(x + half + 1, nx)
    box = np.nan_to_num(np.asarray(img[y0:y1, x0:x1], float), nan=-np.inf)
    pk = img[y, x]
    if not np.isfinite(pk) or pk <= 0:
        return float("nan")
    lab, _ = label(box >= frac * pk)
    reg = lab == lab[y - y0, x - x0]
    if reg.sum() < 3:
        return 1.0
    yy, xx = np.nonzero(reg)
    wv = box[yy, xx]
    wv = wv / wv.sum()
    my, mx = (wv * yy).sum(), (wv * xx).sum()
    cyy = (wv * (yy - my) ** 2).sum() + 1.0 / 12
    cxx = (wv * (xx - mx) ** 2).sum() + 1.0 / 12
    cxy = (wv * (yy - my) * (xx - mx)).sum()
    ev = np.linalg.eigvalsh(np.array([[cxx, cxy], [cxy, cyy]]))
    return float(math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9)))


# ----------------------------------------------------------------------------------------------- grouping
def sidelobe_merge(dets: list[dict], pix_arcmin: float, merge_arcmin: float) -> list[dict]:
    """Keep, per test image (w, sym|step, t_test; both signs of a step test share the image, so a switch-on's
    negative sidelobes cannot become step_off events), the brightest detection within merge_arcmin: a detection
    within merge_arcmin of a brighter kept one is dropped (counted on it as d['sidelobes'])."""
    by_test: dict[tuple, list[dict]] = {}
    for d in dets:
        by_test.setdefault((d["w"], "sym" if d["stat"] == "sym" else "step", d["t_test"]), []).append(d)
    out = []
    rpx = merge_arcmin / pix_arcmin
    for lst in by_test.values():
        lst.sort(key=lambda d: -d["val"])
        kept: list[dict] = []
        for d in lst:
            drop = None
            for k in kept:
                if math.hypot(d["x"] - k["x"], d["y"] - k["y"]) < rpx:
                    drop = k
                    break
            if drop is None:
                d["sidelobes"] = 0
                kept.append(d)
            else:
                drop["sidelobes"] = drop.get("sidelobes", 0) + 1
        out.extend(kept)
    return out


def same_position_groups(dets: list[dict], same_pos_arcmin: float) -> list[list[dict]]:
    """Greedy by S/N: every detection joins the first group whose best member is within same_pos_arcmin."""
    groups: list[list[dict]] = []
    for d in sorted(dets, key=lambda d: -d["snr"]):
        for g in groups:
            b = g[0]
            if ang_sep_deg(d["ra"], d["dec"], b["ra"], b["dec"]) * 60.0 < same_pos_arcmin:
                g.append(d)
                break
        else:
            groups.append([d])
    return groups


# ----------------------------------------------------------------------------------------------- light curve span
def event_span(lc: np.ndarray, t: int, w: int, frac: float = 0.5, min_off: int = 6) -> tuple[int, int, float, float]:
    """Contiguous span >= frac x the in-window peak of a (baseline-subtracted) light curve.

    lc: apparent flux per plane (NaN allowed). [t, t+w) is the bright window. A baseline (median of finite planes
    outside the span +-1, if at least min_off of them) is subtracted; two passes. Returns (a0, b0, peak, baseline)."""
    T = lc.size
    base = 0.0
    a0, b0, pk = t, t + w, float("nan")
    for _ in range(2):
        v = lc - base
        win = v[t:t + w]
        if not np.isfinite(win).any():
            return t, t + w, float("nan"), base
        p = t + int(np.nanargmax(win))
        pk = float(v[p])
        a0, b0 = p, p + 1
        if pk > 0:
            while a0 > 0 and np.isfinite(v[a0 - 1]) and v[a0 - 1] >= frac * pk:
                a0 -= 1
            while b0 < T and np.isfinite(v[b0]) and v[b0] >= frac * pk:
                b0 += 1
        off = np.ones(T, bool)
        off[max(a0 - 1, 0):min(b0 + 1, T)] = False
        off &= np.isfinite(lc)
        newbase = float(np.median(lc[off])) if off.sum() >= min_off else 0.0
        if newbase == base:
            break
        base = newbase
    return a0, b0, pk, base


def test_image(cube: np.ndarray, w: int, stat: str, t: int, ys: slice, xs: slice) -> np.ndarray:
    """The detection statistic image (bright side positive) of one test over a cutout. t = bright-window start."""
    S = lambda s: cube[s:s + w, ys, xs].mean(0)
    if stat == "sym":
        return S(t) - 0.5 * (S(t - w) + S(t + w))
    if stat == "step":
        return S(t) - S(t - w)
    return S(t) - S(t + w)            # step_off: bright window [t, t+w), dark after


# ----------------------------------------------------------------------------------------------- events
def build_events(groups: list[list[dict]], cube: np.ndarray, geom, n_carry: int, fluxscale: float,
                 tint_s: float = 12.885) -> list[dict]:
    """Event dicts (DESIGN.md events.json fields except event_id/stamp/name/files/vetoes/injection) plus private
    keys prefixed '_' (pixel position, span planes, light curves) used by vetoes and products."""
    T = cube.shape[0]
    evs = []
    for g in groups:
        best = g[0]
        x, y, w, t = best["x"], best["y"], best["w"], best["t"]
        lc = cube[:, y, x].astype(float)
        a0, b0, pk, base = event_span(lc, t, w)
        lcb = lc - base
        pbt = np.asarray(pb_gauss(geom.r_beam(best["ra"], best["dec"], geom.mjd), 1.405e9, geom.fwhm), float)
        lc_true = lcb / fluxscale / np.maximum(pbt, 1e-6)
        span = slice(a0, b0)
        s_app = float(np.nanmean(lcb[span])) if np.isfinite(lcb[span]).any() else float("nan")
        s_true = float(np.nanmean(lc_true[span])) if np.isfinite(lc_true[span]).any() else float("nan")
        mjd_pk = geom.window_mjd(t, t + w)
        dt_s = tint_s / 86400.0
        mjd_start, mjd_end = geom.mjd[a0] - dt_s / 2, geom.mjd[b0 - 1] + dt_s / 2
        members = []
        for d in sorted(g, key=lambda d: (d["mjd"], d["w"])):
            members.append(dict(w=d["w"], stat=d["stat"], t=d["t"] - n_carry, utc=mjd2iso(d["mjd"]),
                                snr=round(d["snr"], 2), mjy=round(d["val"] * 1e3, 2)))
        r_pk = float(geom.r_beam(best["ra"], best["dec"], mjd_pk))
        evs.append(dict(
            utc_peak=mjd2iso(mjd_pk), utc_start=mjd2iso(mjd_start), utc_end=mjd2iso(mjd_end),
            ra=round(best["ra"], 5), dec=round(best["dec"], 5), r_deg=round(r_pk, 3),
            pb=round(float(pb_gauss(r_pk, 1.405e9, geom.fwhm)), 4), snr=round(max(d["snr"] for d in g), 2),
            s_app_mjy=round(s_app * 1e3, 2), s_true_mjy=round(s_true * 1e3, 2),
            duration_s=round((mjd_end - mjd_start) * 86400.0, 1), window_s=round(w * tint_s, 1), stat=best["stat"],
            windows_fired=sorted({round(d["w"] * tint_s, 1) for d in g}), n_det=len(g), members=members,
            peak_mjy=round(best["val"] * 1e3, 2), baseline_mjy=round(base * 1e3, 3),
            _x=x, _y=y, _w=w, _t=t, _stat=best["stat"], _a=best["a"], _b=best["b"], _a0=a0, _b0=b0,
            _mjd_pk=mjd_pk, _lc=lc, _lc_true=lc_true, _pb_t=pbt, _base=base, _members=g,
            _sidelobes=sum(d.get("sidelobes", 0) for d in g)))
    evs.sort(key=lambda e: -e["snr"])
    return evs


# ----------------------------------------------------------------------------------------------- annotations
NEAR_BRIGHT_APP_JY = 3.0          # apparent (image-unit) flux of a 'bright' source
NEAR_BRIGHT_ARCMIN = 15.0
PSF_SIDELOBE_FACTOR = 1.5
_NV_CACHE: dict = {}


def nvss(min_mjy: int = 40) -> dict:
    if min_mjy not in _NV_CACHE:
        from .common import nvss_catalog
        _NV_CACHE[min_mjy] = nvss_catalog(min_mjy)
    return _NV_CACHE[min_mjy]


def nvss_near(nv: dict, ra: float, dec: float, radius_deg: float = 1.0) -> dict:
    """Indices + separations (arcmin) of NVSS sources within radius_deg."""
    dd = np.abs(nv["dec_deg"] - dec) < radius_deg
    idx = np.nonzero(dd)[0]
    if idx.size == 0:
        return dict(idx=idx, sep=np.zeros(0))
    sep = ang_sep_deg(ra, dec, nv["ra_deg"][idx], nv["dec_deg"][idx]) * 60.0
    sel = sep < radius_deg * 60.0
    return dict(idx=idx[sel], sep=sep[sel])


def nearest_nvss(nv: dict, ra: float, dec: float, radius_deg: float = 1.0) -> dict | None:
    """{name, sep_arcmin, flux_mjy} of the nearest NVSS source within radius_deg, else None."""
    n = nvss_near(nv, ra, dec, radius_deg)
    if not n["idx"].size:
        return None
    j = int(np.argmin(n["sep"]))
    i = n["idx"][j]
    return dict(name=str(nv["name"][i]), sep_arcmin=round(float(n["sep"][j]), 2), flux_mjy=round(float(nv["flux_mjy"][i]), 1))


def bright_sources_app(geom, fluxscale: float, app_jy_min: float = NEAR_BRIGHT_APP_JY, bright_sources=None,
                       nv: dict | None = None, max_r_deg: float = 8.0) -> list[dict]:
    """Sources brighter than app_jy_min apparent (image units): NVSS (S x pb(r) x fluxscale at the chunk mid) and
    ctx bright_sources (app_jy as given). Returns [{name, ra, dec, app_jy}]."""
    out = {}
    if nv is not None:
        sel = (np.abs(nv["dec_deg"] - geom.dec0) < max_r_deg) & (nv["flux_mjy"] > app_jy_min * 1e3)   # app <= S
        idx = np.nonzero(sel)[0]
        if idx.size:
            r = ang_sep_deg(geom.ra0, geom.dec0, nv["ra_deg"][idx], nv["dec_deg"][idx])
            app = nv["flux_mjy"][idx] / 1e3 * pb_gauss(r, 1.405e9, geom.fwhm) * fluxscale
            for i, a in zip(idx[app > app_jy_min], app[app > app_jy_min]):
                out[str(nv["name"][i])] = dict(name=str(nv["name"][i]), ra=float(nv["ra_deg"][i]),
                                               dec=float(nv["dec_deg"][i]), app_jy=float(a))
    for b in bright_sources or []:
        try:
            a = float(b.get("app_jy") or 0.0)
            if a > app_jy_min and b.get("ra") is not None and b.get("dec") is not None:
                nm = str(b.get("name") or f"{float(b['ra']):.3f}{float(b['dec']):+.3f}")
                if nm not in out or out[nm]["app_jy"] < a:
                    out[nm] = dict(name=nm, ra=float(b["ra"]), dec=float(b["dec"]), app_jy=a)
        except (TypeError, ValueError, KeyError, AttributeError):
            continue
    return list(out.values())


def near_bright(ra: float, dec: float, bright: list[dict], radius_arcmin: float = NEAR_BRIGHT_ARCMIN) -> dict | None:
    """The brightest of `bright` within radius_arcmin of (ra, dec): {name, sep_arcmin, app_jy}, else None."""
    best = None
    for s in bright:
        sep = float(ang_sep_deg(ra, dec, s["ra"], s["dec"])) * 60.0
        if sep < radius_arcmin and (best is None or s["app_jy"] > best["app_jy"]):
            best = dict(name=s["name"], sep_arcmin=round(sep, 2), app_jy=round(s["app_jy"], 2))
    return best


BRIGHT_ARM_PERP_ARCMIN = 5.0
BRIGHT_ARM_MAX_DEG = 6.0
BRIGHT_ARM_APP_JY = 0.3            # arms are annotated for much fainter sources than near_bright: live 2026-12-07
                                   # 08:00-08:31 had 7-18 sigma step events on the arms of 0.4-0.8 Jy (image units)
                                   # sources at r 1.5-2.5 deg (62 of 112 events on an arm at 0.3 Jy, 13 at 3 Jy)


def bright_arm(ra: float, dec: float, bright: list[dict], perp_arcmin: float = BRIGHT_ARM_PERP_ARCMIN,
               max_along_deg: float = BRIGHT_ARM_MAX_DEG) -> dict | None:
    """The brightest of `bright` whose PSF arm passes through (ra, dec): {name, axis, along_deg, perp_arcmin, app_jy}.

    The T-shaped array's PSF near transit is a cross along RA (E-W arm, constant Dec) and Dec (N-S arm, constant
    RA). Imperfectly subtracted bright sources leave variable residuals along both arms: h20 2026-12-07T013352 had 28
    step events within 4' of the arms of 3C454.3 (r 2 deg), out to 4 deg from it. Informational only."""
    best = None
    cd = math.cos(math.radians(dec))
    for s in bright:
        dra = ((ra - s["ra"] + 180.0) % 360.0 - 180.0) * cd          # deg on the sky
        ddec = dec - s["dec"]
        for axis, perp, along in (("ns", abs(dra), ddec), ("ew", abs(ddec), dra)):
            if perp * 60.0 < perp_arcmin and abs(along) < max_along_deg and \
                    (best is None or s["app_jy"] > best["app_jy"]):
                best = dict(name=s["name"], axis=axis, along_deg=round(float(along), 3),
                            perp_arcmin=round(float(perp) * 60.0, 2), app_jy=round(s["app_jy"], 2))
    return best


TRACK_MIN_N = 4                    # events on one straight constant-velocity line
TRACK_TOL_ARCMIN = 6.0
TRACK_V_DEG_MIN = (0.05, 30.0)     # apparent speed range, deg / minute


def find_tracks(evs: list[dict], min_n: int = TRACK_MIN_N, tol_arcmin: float = TRACK_TOL_ARCMIN,
                v_range=TRACK_V_DEG_MIN, max_seed: int = 80, iterate: bool = False) -> dict:
    """Moving sources among a set of events (the web's 'moving' label; the h20 auto-reject via moving_events).
    evs: dicts with id, t_s (seconds),
    ra, dec, snr. Greedy, brightest pairs first: a pair (i, j) at different times defines a velocity; every unused
    event within tol_arcmin of the line at its own time joins; >= min_n members at >= 3 distinct times make a track
    (velocity refitted by least squares, members recomputed once; iterate=True: refit + recompute until the
    membership stops changing, at most 5 times). Returns {id: {track, n, v_deg_min, pa_deg}}.

    Live 2026-12-07T092802: 52 events, 34 on 5 tracks - a GPS satellite (narrowband ~1384-1387 MHz, 0.52 deg/min
    NE) and its grating-lobe ghosts ~1.2-1.5 deg apart in Dec, each ghost its own parallel track."""
    if len(evs) < min_n:
        return {}
    E = sorted(evs, key=lambda e: -float(e["snr"]))
    ra0, de0 = float(E[0]["ra"]), float(E[0]["dec"])
    cd = math.cos(math.radians(de0))
    P = np.array([[((float(e["ra"]) - ra0 + 180.0) % 360.0 - 180.0) * cd, float(e["dec"]) - de0] for e in E])
    T = np.array([float(e["t_s"]) for e in E])
    tol = tol_arcmin / 60.0
    used = np.zeros(len(E), bool)
    out, k = {}, 0
    ns = min(len(E), max_seed)
    pairs = sorted(((i, j) for i in range(ns) for j in range(i + 1, ns)),
                   key=lambda p: -(float(E[p[0]]["snr"]) + float(E[p[1]]["snr"])))
    for i, j in pairs:
        if used[i] or used[j] or abs(T[j] - T[i]) < 6.0:
            continue
        v = (P[j] - P[i]) / (T[j] - T[i])                             # deg / s
        if not (v_range[0] <= float(np.hypot(*v)) * 60.0 <= v_range[1]):
            continue
        mem = np.nonzero(~used & (np.hypot(*(P - P[i] - np.outer(T - T[i], v)).T) < tol))[0]
        if mem.size < min_n or np.unique(np.round(T[mem])).size < 3:
            continue
        tm = T[mem] - T[mem].mean()                                    # least-squares refit
        if np.ptp(tm) <= 0:
            continue
        v = (tm[:, None] * (P[mem] - P[mem].mean(0))).sum(0) / (tm * tm).sum()
        p0 = P[mem].mean(0) - v * T[mem].mean()
        mem = np.nonzero(~used & (np.hypot(*(P - p0 - np.outer(T, v)).T) < tol))[0]
        for _ in range(5 if iterate else 0):
            tm = T[mem] - T[mem].mean()
            if mem.size < 2 or np.ptp(tm) <= 0:
                break
            v = (tm[:, None] * (P[mem] - P[mem].mean(0))).sum(0) / (tm * tm).sum()
            p0 = P[mem].mean(0) - v * T[mem].mean()
            m2 = np.nonzero(~used & (np.hypot(*(P - p0 - np.outer(T, v)).T) < tol))[0]
            if np.array_equal(m2, mem):
                break
            mem = m2
        spd = float(np.hypot(*v)) * 60.0
        if mem.size < min_n or np.unique(np.round(T[mem])).size < 3 or not (v_range[0] <= spd <= v_range[1]):
            continue
        used[mem] = True
        pa = float(np.degrees(np.arctan2(v[0], v[1])) % 360.0)       # east of north
        for m in mem:
            out[E[m]["id"]] = dict(track=k, n=int(mem.size), v_deg_min=round(spd, 3), pa_deg=round(pa, 1))
        k += 1
    return out


def moving_events(evs: list[dict], prev: list[dict] | None = None, min_n: int = TRACK_MIN_N,
                  tol_arcmin: float = TRACK_TOL_ARCMIN, v_deg_min=TRACK_V_DEG_MIN, iterate: bool = True) -> dict:
    """{index into evs: track} for this chunk's events on a moving-source track (find_tracks). prev: support events
    (the previous chunk's, kept and rejected, so a pass crossing the chunk boundary is caught whole; for Stokes V
    also the same chunk's Stokes I events), never returned. Both lists: dicts with t_s (seconds), ra, dec, snr.
    User decision 2026-12-07: events on a track are dropped before the DB (satellite passes: 09:28, 12:02-12:14 and
    18:11-18:18 UTC that day).

    iterate (user decision 2026-12-13): the union of the single-refit tracks and the iterated-refit tracks
    (find_tracks(iterate=True)). The single refit decides membership from the line of the FIRST membership, so a
    member of a short, noisy track can stay outside it (cand 973, a V satellite event 4.3' from its final 7-event
    line, outside 6' of the first one). Iterating alone can also drop events (the line drifts; a grown track takes
    another track's members), hence the union: it only ever adds (December bundles: +4 events, 0 injections)."""
    pts = [dict(id=("p", k), t_s=float(e["t_s"]), ra=float(e["ra"]), dec=float(e["dec"]), snr=float(e["snr"]))
           for k, e in enumerate(prev or [])]
    pts += [dict(id=("t", k), t_s=float(e["t_s"]), ra=float(e["ra"]), dec=float(e["dec"]), snr=float(e["snr"]))
            for k, e in enumerate(evs)]
    vr = tuple(float(v) for v in v_deg_min)
    tr = find_tracks(pts, int(min_n), float(tol_arcmin), vr)
    if iterate:
        for i, t in find_tracks(pts, int(min_n), float(tol_arcmin), vr, iterate=True).items():
            if i not in tr:
                tr[i] = dict(t, track=1000 + int(t["track"]), refit="iterated")
    return {i[1]: t for i, t in tr.items() if i[0] == "t"}


def psf_sidelobe_of(evs: list[dict], psf: PSF | None, factor: float = PSF_SIDELOBE_FACTOR) -> None:
    """Annotate ev['psf_sidelobe_of'] (informational): the best member's value is <= factor x |PSF(offset)| x the
    value of a brighter event's detection in the same test image."""
    for e in evs:
        e["psf_sidelobe_of"] = None
    if psf is None:
        return
    by_test: dict[tuple, list] = {}
    for k, e in enumerate(evs):
        for d in e["_members"]:
            by_test.setdefault((d["w"], "sym" if d["stat"] == "sym" else "step", d["t_test"]), []).append((k, d))
    for k, e in enumerate(evs):
        b = e["_members"][0]
        best = None
        for j, d in by_test.get((b["w"], "sym" if b["stat"] == "sym" else "step", b["t_test"]), []):
            if j == k or d["val"] <= b["val"]:
                continue
            frac = psf.at(b["x"] - d["x"], b["y"] - d["y"])
            if b["val"] <= factor * d["val"] * frac and (best is None or frac * d["val"] > best[1]):
                best = (j, frac * d["val"], frac)
        if best is not None:
            e["psf_sidelobe_of"] = dict(event_id=evs[best[0]].get("event_id", best[0]), psf_frac=round(best[2], 3))


def annotate(evs: list[dict], cube: np.ndarray, geom, fluxscale: float, psf: PSF | None, bright_sources=None) -> None:
    """Informational annotations (never filters): vetoes=[] , nvss, near_bright, bright_arm, elongation,
    psf_sidelobe_of.
    Call after name_events so psf_sidelobe_of can cite event ids."""
    try:
        nv = nvss(40)
    except Exception:              # catalogue missing: annotations only, recorded as None
        nv = None
    bright = bright_sources_app(geom, fluxscale, NEAR_BRIGHT_APP_JY, bright_sources, nv)
    arm_src = bright_sources_app(geom, fluxscale, BRIGHT_ARM_APP_JY, bright_sources, nv)
    for e in evs:
        e["vetoes"] = []
        e["nvss"] = nearest_nvss(nv, e["ra"], e["dec"]) if nv is not None else None
        e["near_bright"] = near_bright(e["ra"], e["dec"], bright)
        e["bright_arm"] = bright_arm(e["ra"], e["dec"], arm_src)
        e["elongation"] = event_elongation(e, cube, psf)
    psf_sidelobe_of(evs, psf)


def event_elongation(e: dict, cube: np.ndarray, psf: PSF | None) -> float | None:
    """Second-moment axis ratio of the event's detection image (17x17 px around the peak) / the PSF's axis ratio;
    None when it cannot be measured. Real transients are unresolved: 537 injections of the 12-09/11 campaign <= 1.94,
    pulsar events <= 1.54; sidelobe spokes / stripes 2.9-4.6 (Stokes V auto-reject, user decision 2026-12-12)."""
    hy = slice(max(e["_y"] - 8, 0), e["_y"] + 9)
    hx = slice(max(e["_x"] - 8, 0), e["_x"] + 9)
    try:
        D = test_image(cube, e["_w"], e["_stat"], e["_t"], hy, hx)
        ar = axis_ratio(D, e["_y"] - hy.start, e["_x"] - hx.start)
    except Exception:
        ar = float("nan")
    ref = psf.axis_ratio if psf is not None else 1.0
    return round(ar / ref, 2) if np.isfinite(ar) else None


PLANET_ANNOTATE_ARCMIN = 5.0


def planet_near(ra: float, dec: float, mjd: float, radius_arcmin: float = PLANET_ANNOTATE_ARCMIN) -> dict | None:
    """{name, sep_arcmin} of the nearest Moon / planet within radius_arcmin (+ the Moon's disc radius) of (ra, dec)
    at mjd, else None. User decision 2026-12-07: planets are KEPT as candidates (never auto-rejected) and labelled.
    An ephemeris failure returns None (no label) rather than failing the chunk."""
    try:
        ps = planet_positions(mjd)
    except Exception:                                  # noqa: BLE001
        return None
    best = None
    for p in ps:
        sep = float(ang_sep_deg(ra, dec, p["ra"], p["dec"])) * 60.0
        if sep <= radius_arcmin + p["disc_arcmin"] and (best is None or sep < best["sep_arcmin"]):
            best = dict(name=p["name"], sep_arcmin=round(sep, 2))
    return best


def annotate_planets(evs: list[dict], radius_arcmin: float = PLANET_ANNOTATE_ARCMIN) -> None:
    """e['planet'] for every event (at its peak time): see planet_near."""
    for e in evs:
        mjd = e.get("_mjd_pk")
        e["planet"] = planet_near(e["ra"], e["dec"], float(mjd), radius_arcmin) if mjd is not None else None


PULSAR_ANNOTATE_ARCMIN = 3.0
PULSAR_TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "atnf_pulsars.json")


@functools.lru_cache(maxsize=1)
def _pulsars() -> tuple:
    """data/atnf_pulsars.json (ATNF v1.59: S1400 >= 1 mJy, or no S1400 and S400 >= 10 mJy) -> (rows, ra, dec)."""
    js = json.load(open(PULSAR_TABLE))
    rows = [dict(zip(js["columns"], r)) for r in js["rows"]]
    return rows, np.array([r["ra_deg"] for r in rows], float), np.array([r["dec_deg"] for r in rows], float)


def pulsar_near(ra: float, dec: float, radius_arcmin: float = PULSAR_ANNOTATE_ARCMIN) -> dict | None:
    """{name, jname, sep_arcmin, s1400_mjy, dm} of the nearest catalogue pulsar within radius_arcmin, else None.
    User request 2026-12-08: known pulsars are labelled and KEPT like planets (never auto-rejected): PSR B1133+16
    scintillating through the beam gave cands 442-444. Catalogue positions are J2000 at their epoch; proper motions
    (< 1" for these over decades) are ignored. A missing / unreadable table returns None (no label)."""
    try:
        rows, pra, pdec = _pulsars()
    except Exception:                                  # noqa: BLE001
        return None
    if not rows:
        return None
    sep = ang_sep_deg(float(ra), float(dec), pra, pdec) * 60.0
    k = int(np.argmin(sep))
    if sep[k] > radius_arcmin:
        return None
    r = rows[k]
    return dict(name=r["name"], jname=r["jname"], sep_arcmin=round(float(sep[k]), 2), s1400_mjy=r.get("s1400_mjy"),
                dm=r.get("dm"))


def annotate_pulsars(evs: list[dict], radius_arcmin: float = PULSAR_ANNOTATE_ARCMIN) -> None:
    """e['pulsar'] for every event: see pulsar_near."""
    for e in evs:
        e["pulsar"] = pulsar_near(e["ra"], e["dec"], radius_arcmin)


def exempt_reason(e: dict) -> str | None:
    """'planet' / 'pulsar' when the event is a labelled known source that the auto-reject must keep."""
    if e.get("planet"):
        return "planet"
    if e.get("pulsar"):
        return "pulsar"
    return None


def _injection_hit(e: dict, inj: dict, n_carry: int, radius_arcmin: float) -> bool:
    a = n_carry + int(inj.get("t0", 0))
    b = a + int(inj.get("nint", 1))
    near = ang_sep_deg(e["ra"], e["dec"], float(inj["ra"]), float(inj["dec"])) * 60.0 < radius_arcmin
    planes = [(d["t"], d["t"] + d["w"]) for d in e["_members"]] + [(e["_a0"], e["_b0"])]
    return near and any(p0 < b and a < p1 for p0, p1 in planes)


def match_injection(evs: list[dict], inj: dict | None, n_carry: int, radius_arcmin: float = 3.0,
                    extra: list | None = None):
    """Flag events matching the injection (within radius and overlapping its planes). Returns (recovered, event
    index of the best match or None). inj t0/nint are integration indices within THIS chunk. `extra`: further
    injections to FLAG only (the previous chunk's injection where it lies in this chunk's carried / overlapping-
    window planes, t0 relative to this chunk so usually negative): without it a test the previous window deferred
    turns that injection into an ordinary event (2026-12-08 19:44, 12-09 00:53)."""
    for e in evs:
        e["injection"] = False
    for x in extra or []:
        for e in evs:
            if x and _injection_hit(e, x, n_carry, radius_arcmin):
                e["injection"] = True
    if not inj:
        return None, None
    best = None
    for k, e in enumerate(evs):
        if _injection_hit(e, inj, n_carry, radius_arcmin):
            e["injection"] = True
            if best is None or e["snr"] > evs[best]["snr"]:
                best = k
    return best is not None, best


def match_prev_injection(evs: list[dict], pinj: dict | None, n_carry: int, radius_arcmin: float = 3.0):
    """(recovered, best event index) for the previous chunk's injection in this chunk's planes (see match_injection;
    flags are set by match_injection(extra=[pinj]))."""
    if not pinj:
        return None, None
    best = None
    for k, e in enumerate(evs):
        if _injection_hit(e, pinj, n_carry, radius_arcmin) and (best is None or e["snr"] > evs[best]["snr"]):
            best = k
    return best is not None, best


def name_events(evs: list[dict], key: str, stamp: str) -> None:
    for k, e in enumerate(evs):
        e["event_id"] = f"{key}_{k}"
        e["stamp"] = stamp
        e["name"] = cand_name(e["utc_peak"], e["ra"], e["dec"])
