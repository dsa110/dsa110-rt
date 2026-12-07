"""Image-plane carry across the chunk boundary.

The last search.carry_ints (11 = 3 x max(w) - 1) residual planes of the PREVIOUS chunk's cube are reprojected onto
this chunk's grid (bilinear via the two WCSs; NaN outside the previous footprint) and prepended, so every window
position is tested exactly once across the boundary (DESIGN.md: a test over combined indices [a, b) runs only if
b - 1 >= n_carry and a >= 0).

Detrend (search.detrend): 'joint' (default since 2026-12-07) saves every chunk's cube RAW; the next chunk loads ALL
of the previous raw planes and fits one robust per-pixel line + boundary step over both chunks (detect.detrend_joint,
detrend_for_search). 'linear' (the first version) detrends each chunk alone before saving it.
"""
from __future__ import annotations

import glob
import json
import os
import time

import numpy as np

from .common import TINT_S, parse_utc, stamp_key


# ----------------------------------------------------------------------------------------------- pure functions
def detrend_mode(cfg: dict):
    """search.detrend: 'joint' (one robust line + boundary step over the previous and this chunk,
    detect.detrend_joint), 'linear' (per-chunk robust line, detect.detrend_cube) or None/off."""
    m = str((cfg.get("search") or {}).get("detrend")).lower()
    return m if m in ("joint", "linear") else None


def detrend_kw(cfg: dict) -> dict:
    cs = cfg.get("search") or {}
    return dict(nclip=int(cs.get("detrend_nclip", 1)), k=float(cs.get("detrend_clip_sigma", 3.0)))


def _celestial_wcs(header: dict):
    from astropy.io import fits
    from astropy.wcs import WCS
    h = fits.Header()
    for k, v in header.items():
        try:
            h[k] = v
        except Exception:
            pass
    return WCS(h).celestial


def pixel_map(hdr_this: dict, hdr_prev: dict, shape=None):
    """For every pixel (y, x) of this chunk's grid, the fractional (yp, xp) pixel of the previous chunk's grid
    looking at the same sky position. Computed once per chunk (astropy WCS)."""
    w1, w0 = _celestial_wcs(hdr_this), _celestial_wcs(hdr_prev)
    ny, nx = shape or (int(hdr_this["NAXIS2"]), int(hdr_this["NAXIS1"]))
    yy, xx = np.mgrid[:ny, :nx]
    ra, de = w1.pixel_to_world_values(xx.ravel().astype(float), yy.ravel().astype(float))
    xp, yp = w0.world_to_pixel_values(ra, de)
    return np.asarray(yp, float).reshape(ny, nx), np.asarray(xp, float).reshape(ny, nx)


def reproject(planes: np.ndarray, yp: np.ndarray, xp: np.ndarray) -> np.ndarray:
    """Bilinear sample of planes (n, ny0, nx0) at (yp, xp) -> (n, ny, nx) float32; NaN where the sample point is
    outside the previous footprint or any of its 4 neighbours is NaN."""
    n, ny0, nx0 = planes.shape
    out = np.full((n,) + yp.shape, np.nan, np.float32)
    ok = np.isfinite(yp) & np.isfinite(xp) & (yp >= 0) & (yp <= ny0 - 1) & (xp >= 0) & (xp <= nx0 - 1)
    if not ok.any():
        return out
    y = yp[ok]; x = xp[ok]
    y0 = np.minimum(np.floor(y).astype(int), ny0 - 2); x0 = np.minimum(np.floor(x).astype(int), nx0 - 2)
    fy = (y - y0).astype(np.float32); fx = (x - x0).astype(np.float32)
    w00 = (1 - fy) * (1 - fx); w01 = (1 - fy) * fx; w10 = fy * (1 - fx); w11 = fy * fx
    for k in range(n):
        p = planes[k]
        out[k][ok] = (w00 * p[y0, x0] + w01 * p[y0, x0 + 1] + w10 * p[y0 + 1, x0] + w11 * p[y0 + 1, x0 + 1])
    return out


def assemble(this_cube: np.ndarray, this_mjd, carried: np.ndarray | None = None, carried_mjd=None,
             carried_tidx=None):
    """Combined cube (carry first) + per-plane mjd + plane_src [("prev"|"this", time index in that chunk)]."""
    nt = this_cube.shape[0]
    if carried is None or len(carried) == 0:
        return (this_cube.astype(np.float32, copy=False), [float(x) for x in this_mjd],
                [("this", i) for i in range(nt)], 0)
    nc = carried.shape[0]
    cube = np.empty((nc + nt,) + this_cube.shape[1:], np.float32)
    cube[:nc] = carried; cube[nc:] = this_cube
    mjd = [float(x) for x in carried_mjd] + [float(x) for x in this_mjd]
    src = [("prev", int(i)) for i in carried_tidx] + [("this", i) for i in range(nt)]
    return cube, mjd, src, nc


def carry_indices(n_prev: int, n_carry: int) -> list:
    """Time indices (in the previous chunk) of the planes carried forward: the last n_carry."""
    n_carry = max(0, min(int(n_carry), int(n_prev)))
    return list(range(n_prev - n_carry, n_prev))


def window_tested(a: int, b: int, n_carry: int) -> bool:
    """DESIGN rule: a test over combined-cube indices [a, b) is evaluated only if it touches new data."""
    return a >= 0 and (b - 1) >= n_carry


# ----------------------------------------------------------------------------------------------- previous chunk
def _prev_status(cfg: dict, prevkey: str, prev_stamp: str) -> str:
    h = cfg["h20"]
    cube = os.path.join(h["cubes"], prevkey + ".npy")
    if os.path.exists(cube) and os.path.exists(os.path.join(h["cubes"], prevkey + ".json")):
        return "cube"
    done = os.path.join(h["out"], parse_utc(prev_stamp).strftime("%Y-%m-%d"), prevkey, "DONE")
    if os.path.exists(done):
        return "done_no_cube"
    inc = os.path.join(h["incoming"], prevkey)
    if glob.glob(os.path.join(inc, "job.claimed.*")) or os.path.exists(os.path.join(inc, "job.json")):
        return "pending"
    return "absent"


def load_prev(cfg: dict, job: dict, this_header: dict, this_mjd, pointing_dec_deg: float | None = None,
              wait_s: float = 600.0, poll_s: float = 10.0, log=print, on_wait=None, all_planes: bool = False) -> tuple:
    """Reprojected carry planes of the previous chunk. Returns (carried (n, ny, nx) | None, mjd list, tidx list,
    info dict). info always records what happened ('reason' when there is no carry). info['raw']: the planes are
    the previous chunk's raw residual (it was saved un-detrended). all_planes: return EVERY previous plane when they
    are raw (for detrend_for_search), else the last carry_ints."""
    n_carry = int(cfg["search"]["carry_ints"])
    prev_stamp = job.get("prev_stamp")
    info = dict(from_stamp=prev_stamp, n_ints=0, waited_s=0.0, reason=None)
    if not prev_stamp or n_carry <= 0:
        info["reason"] = "no prev_stamp" if not prev_stamp else "carry disabled"
        return None, [], [], info
    prevkey = stamp_key(prev_stamp)
    t0 = time.time(); st = _prev_status(cfg, prevkey, prev_stamp)
    while st == "pending" and time.time() - t0 < wait_s:
        if on_wait:
            on_wait()
        time.sleep(poll_s)
        st = _prev_status(cfg, prevkey, prev_stamp)
    info["waited_s"] = round(time.time() - t0, 1)
    if st != "cube":
        info["reason"] = {"pending": f"previous chunk still processing after {wait_s:.0f} s",
                          "done_no_cube": "previous chunk finished without a cube (failed)",
                          "absent": "previous chunk not on h20"}[st]
        return None, [], [], info
    h = cfg["h20"]
    meta = json.load(open(os.path.join(h["cubes"], prevkey + ".json")))
    prev = np.load(os.path.join(h["cubes"], prevkey + ".npy"), mmap_mode="r")
    pmjd = np.asarray(meta["mjd"], float)
    gap_s = (float(this_mjd[0]) - float(pmjd[-1])) * 86400.0
    if abs(gap_s - TINT_S) > 0.5 * TINT_S:
        info["reason"] = f"time gap {gap_s:.1f} s between chunks (expected {TINT_S} s)"
        return None, [], [], info
    pdec = meta.get("pointing_dec_deg"); tdec = pointing_dec_deg
    if pdec is not None and tdec is not None and abs(float(pdec) - float(tdec)) > 0.05:
        info["reason"] = f"pointing Dec changed ({pdec:.3f} -> {tdec:.3f})"
        return None, [], [], info
    raw = not meta.get("detrended")
    if detrend_mode(cfg) == "linear" and raw:     # previous chunk saved raw: give it the per-chunk line here
        from .detect import detrend_cube
        prev = detrend_cube(np.asarray(prev, np.float32), **detrend_kw(cfg))
        raw = False
        info["detrended_here"] = True
        log(f"carry: detrended {prevkey}'s cube here (saved without search.detrend=linear)")
    tidx = carry_indices(prev.shape[0], prev.shape[0] if (all_planes and raw) else n_carry)
    yp, xp = pixel_map(this_header, meta["header"])
    carried = reproject(np.asarray(prev[tidx[0]:tidx[-1] + 1], np.float32), yp, xp)
    info.update(n_ints=len(tidx), raw=raw, from_key=prevkey, gap_s=round(gap_s, 2),
                valid_frac=round(float(np.isfinite(carried[-1]).mean()), 3))
    log(f"carry: {len(tidx)} {'raw' if raw else 'detrended'} planes from {prevkey} (waited {info['waited_s']} s), "
        f"{info['valid_frac']:.2f} of the grid inside the previous footprint")
    return carried, [float(pmjd[i]) for i in tidx], tidx, info


def detrend_for_search(this_raw: np.ndarray, carried, cmjd, ctidx, info: dict, n_carry: int, kw: dict, log=print):
    """search.detrend 'joint': residual planes for detection from this chunk's RAW cube and load_prev(all_planes=True).

    With raw previous planes, one fit over both chunks (detect.detrend_joint) and the last n_carry previous planes
    become the carry. Without a carry, or when the previous cube was saved detrended (written by search.detrend
    'linear'), this chunk gets the per-chunk line alone (detect.detrend_cube) - exactly the 'linear' result.
    Returns (this_res, carried_res | None, cmjd, ctidx, how) with how 'joint' or 'linear'; info gains 'detrend'
    and, on a fallback, 'detrend_fallback'."""
    from .detect import detrend_cube, detrend_joint
    if carried is None or not len(carried) or not info.get("raw"):
        why = "no carry" if carried is None or not len(carried) else "previous cube saved detrended"
        info.update(detrend="linear", detrend_fallback=why)
        log(f"detrend: per-chunk line ({why})")
        return detrend_cube(this_raw, **kw), carried, cmjd, ctidx, "linear"
    prev_res, this_res = detrend_joint(carried, this_raw, **kw)
    nc = min(int(n_carry), prev_res.shape[0])
    info.update(detrend="joint", n_fit_prev=int(prev_res.shape[0]), n_ints=nc)
    return this_res, prev_res[prev_res.shape[0] - nc:], list(cmjd)[-nc:], list(ctidx)[-nc:], "joint"
