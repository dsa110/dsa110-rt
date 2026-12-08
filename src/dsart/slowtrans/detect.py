"""Transient detection in a per-integration residual cube (DESIGN.md §Detection).

Statistics per window w (integrations), with S_w(t) = mean(cube[t:t+w]):

    sym   D = S_w(t) - (S_w(t-w) + S_w(t+w)) / 2        bright window [t, t+w), planes [t-w, t+2w)
    step  D = S_w(t) - S_w(t-w)                          planes [t-w, t+w); D > 0: switched ON, bright window
                                                         [t, t+w) (stat 'step'); D < 0: switched OFF, bright
                                                         window [t-w, t) (stat 'step_off', reported positive)

The cube is [carry (n_carry planes from the previous chunk) | this chunk]. A test spanning planes [a, b) is
evaluated only if a >= 0 and b - 1 >= n_carry (it touches new data), so every window position is tested exactly
once across chunk boundaries. NaN anywhere in a test's planes at a pixel -> D is NaN there -> no detection.

Noise: local sigma = 1.4826 MAD of D in 40-px blocks, bilinearly interpolated between block centres, floored at
the global MAD of D (pixels within the search radius). Detection: local maximum of D over a 9x9 box with
D > nsig * sigma, beam- and flux-scale-corrected flux >= min_true_mjy and r <= search_radius_deg, where r is
measured from the primary-beam centre AT THE BRIGHT WINDOW'S TIME (the dishes are fixed; the sky drifts through
the beam: RA_beam(t) = RA_phase_centre + sidereal rate * (t - t_mid)).

Detrend: each chunk has its own deep-CLEAN model, drift model, peel and flux scale, so the residual of every bright
source (and of its cross-shaped PSF arms) JUMPS at the chunk boundary; the step statistic across the boundary fired
on those jumps (live 2026-12-07 08:57-09:12: 35 of 36 events, boundary steps on 0.5-2 Jy NVSS sources and arms).
search.detrend: joint (detrend_joint) fits, per pixel, one robust line + a step at the boundary over the previous
chunk's raw planes and this chunk's, before detection. The step absorbs the jump; the shared slope is pinned by 48
planes, so a transient at either edge of this chunk is no longer at an edge of the fit. search.detrend: linear
(detrend_cube, the first fix) fits a line to each chunk alone; it also removes the jumps, but its free slope tilts
against a transient near a chunk edge. Offline on the raw cubes of 08:47-09:23 (7 passes, the real detector,
~700 injections at ideal S/N 10): joint 5 detections (the 09:02 injection + one 7.2 sigma boundary step) vs 5 for
linear and 846 with no detrend; 98 % of injections recovered vs 96 %, onsets in the first 3 integrations 91 % vs 79 %,
6-12-integration transients ending at the chunk end S/N 8.5-9.4 vs 7.3-8.5. Without the step term (a single line
across the boundary) the boundary flood returns (859 detections).
"""
from __future__ import annotations

import math
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .common import ang_sep_deg, pb_gauss

SIDEREAL_DEG_PER_DAY = 360.98564736629
MAD_K = 1.4826


# ----------------------------------------------------------------------------------------------- geometry
class Geometry:
    """Image WCS + drifting primary-beam centre for one chunk's residual-image grid."""

    def __init__(self, header: dict, mjd, n_carry: int, fwhm_at_1405: float = 3.4, phase_mjd_mid: float | None = None):
        from astropy.io import fits
        from astropy.wcs import WCS
        h = fits.Header()
        for k, v in header.items():
            if k in ("COMMENT", "HISTORY", "") or isinstance(v, (dict, list)):
                continue
            try:
                h[k] = v
            except (ValueError, TypeError):
                pass
        self.wcs = WCS(h).celestial
        self.ra0 = float(h["CRVAL1"]) % 360.0
        self.dec0 = float(h["CRVAL2"])
        self.pix_deg = abs(float(h["CDELT1"]))
        self.pix_arcmin = self.pix_deg * 60.0
        self.mjd = np.asarray(mjd, float)
        this = self.mjd[n_carry:] if len(self.mjd) > n_carry else self.mjd
        # the phase centre (CRVAL) is the meridian at the MS mid-time: this chunk's planes when the carried planes are
        # reprojected from the previous chunk; the whole window when the chunk is imaged with its carry (overlap)
        self.mjd_mid = float(phase_mjd_mid) if phase_mjd_mid is not None else 0.5 * (this[0] + this[-1])
        self.fwhm = fwhm_at_1405

    def beam_centre(self, mjd):
        """(ra, dec) deg of the primary-beam centre at time(s) mjd."""
        ra = (self.ra0 + SIDEREAL_DEG_PER_DAY * (np.asarray(mjd, float) - self.mjd_mid)) % 360.0
        return ra, np.full_like(np.asarray(ra, float), self.dec0)

    def r_beam(self, ra, dec, mjd):
        bra, bdec = self.beam_centre(mjd)
        return ang_sep_deg(ra, dec, bra, bdec)

    def pb(self, ra, dec, mjd, freq_hz=1.405e9):
        return pb_gauss(self.r_beam(ra, dec, mjd), freq_hz, self.fwhm)

    def pix2world(self, x, y):
        ra, dec = self.wcs.pixel_to_world_values(np.asarray(x, float), np.asarray(y, float))
        return np.asarray(ra) % 360.0, np.asarray(dec)

    def world2pix(self, ra, dec):
        x, y = self.wcs.world_to_pixel_values(np.asarray(ra, float), np.asarray(dec, float))
        return np.asarray(x), np.asarray(y)

    def window_mjd(self, a: int, b: int) -> float:
        """Mid-time of planes [a, b)."""
        return 0.5 * (self.mjd[a] + self.mjd[b - 1])


# ----------------------------------------------------------------------------------------------- tests
def test_list(T: int, n_carry: int, windows=(1, 2, 4), stats=("sym", "step"), first: int = 0,
              lead: int | None = None, defer: tuple | None = None) -> list[tuple]:
    """All (w, stat, t) tests to evaluate on a cube of T planes whose first n_carry planes are carried.

    t is the index of S_w(t) in the statistic's definition (see module doc). Returns tuples
    (w, stat, t, a, b) with [a, b) the planes the test uses; by default every test whose last plane b-1 is in this
    chunk (>= n_carry). Overlapping imaging windows (search.window) partition the tests between consecutive windows
    so that no test touches the first or last `edge` planes of the window it is evaluated in:
      first: drop tests touching planes < first (the window's leading edge planes);
      lead:  evaluate tests whose last plane is >= lead instead of >= n_carry (lead = n_carry - edge picks up the
             tests the previous window deferred);
      defer: (b_gt, a_ge) drop tests with b > b_gt AND a >= a_ge - they touch this window's trailing edge planes
             (b_gt = T - edge) but lie wholly inside the next window's interior (a_ge = chunk length + edge), where
             the next window (lead = n_carry - edge) evaluates them."""
    out = []
    first = max(0, int(first))
    last_min = int(n_carry if lead is None else lead)
    dfb, dfa = (int(defer[0]), int(defer[1])) if defer else (T + 1, T + 1)

    def keep(a, b):
        return a >= first and b <= T and b - 1 >= last_min and not (b > dfb and a >= dfa)
    for w in windows:
        for t in range(T):
            if "sym" in stats:
                a, b = t - w, t + 2 * w
                if keep(a, b):
                    out.append((w, "sym", t, a, b))
            if "step" in stats:
                a, b = t - w, t + w
                if keep(a, b):
                    out.append((w, "step", t, a, b))
    return out


def window_means(cube: np.ndarray, w: int) -> np.ndarray:
    """S_w(t) = mean(cube[t:t+w]) for t in [0, T-w]; NaN propagates."""
    T = cube.shape[0]
    out = np.empty((T - w + 1,) + cube.shape[1:], np.float32)
    for t in range(T - w + 1):
        if w == 1:
            out[t] = cube[t]
        else:
            np.add.reduce(cube[t:t + w], axis=0, out=out[t])
            out[t] *= 1.0 / w
    return out


# ----------------------------------------------------------------------------------------------- detrend
def detrend_cube(cube: np.ndarray, nclip: int = 1, k: float = 3.0, fit_planes=None) -> np.ndarray:
    """cube (T, ny, nx) minus a per-pixel least-squares line a + b t, refitted nclip times without the samples more
    than k x (1.4826 per-pixel MAD of the residual) from the previous fit. NaN samples are ignored (and stay NaN);
    pixels with < 2 finite samples get only their mean removed (or nothing). fit_planes (bool (T,) or None = all):
    only these planes enter the fit; the line is subtracted from every plane. Returns a new float32 cube."""
    T = cube.shape[0]
    if T < 3:
        return np.asarray(cube, np.float32).copy()
    t = (np.arange(T, dtype=np.float32) - 0.5 * (T - 1))[:, None, None]
    fin = np.isfinite(cube)
    c = np.where(fin, cube, 0.0).astype(np.float32)
    usable = fin if fit_planes is None else fin & np.asarray(fit_planes, bool)[:, None, None]
    w = usable.astype(np.float32)
    for it in range(nclip + 1):
        sw = w.sum(0); st = (w * t).sum(0); stt = (w * t * t).sum(0)
        sy = (w * c).sum(0); sty = (w * c * t).sum(0)
        den = sw * stt - st * st
        ok = den > 1e-6
        b = np.where(ok, (sw * sty - st * sy) / np.where(ok, den, 1.0), 0.0).astype(np.float32)
        a = np.where(sw > 0, (sy - b * st) / np.where(sw > 0, sw, 1.0), 0.0).astype(np.float32)
        if it < nclip:
            r = np.where(usable, c - (a[None] + b[None] * t), np.nan)
            s = MAD_K * np.nanmedian(np.abs(r), axis=0) if usable.any() else np.zeros(cube.shape[1:], np.float32)
            keep = usable & (np.abs(np.nan_to_num(r)) <= k * np.nan_to_num(s)[None])
            # never clip a pixel below 3 samples: keep its previous weights
            enough = keep.sum(0) >= 3
            w = np.where(enough[None], keep, w > 0).astype(np.float32)
            del r, keep
    out = np.where(fin, c - (a[None] + b[None] * t), np.nan).astype(np.float32)
    return out


def detrend_joint(prev: np.ndarray, this: np.ndarray, nclip: int = 1, k: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Cross-boundary detrend (search.detrend: joint). prev (n_prev, ny, nx): the previous chunk's RAW residual planes
    reprojected onto this chunk's grid (NaN outside its footprint); this (n_this, ny, nx): this chunk's raw planes.

    One robust least-squares fit per pixel over BOTH chunks of a + b t + J [t in this chunk]: the slope is shared, so
    the trend is pinned by 48 planes and an edge of this chunk is no longer an edge of the fit; the step J absorbs the
    jump at the boundary (each chunk has its own deep-CLEAN / drift / peel model, so bright-source residuals jump
    there - without J the 2026-12-07 boundary flood returns). Refitted nclip times without the samples more than
    k x 1.4826 median|r| from the previous fit, as detrend_cube. A pixel with < 2 finite previous samples (outside the
    previous footprint) has no J: its previous samples are ignored and it gets a line through this chunk alone,
    i.e. exactly detrend_cube. Returns (prev residual, this residual) float32, NaN where the input is NaN."""
    n_p, n_t = int(prev.shape[0]), int(this.shape[0])
    shp = this.shape[1:]
    X = np.concatenate([np.asarray(prev, np.float32), np.asarray(this, np.float32)], 0).reshape(n_p + n_t, -1)
    T, N = X.shape
    t = np.arange(-n_p, n_t, dtype=np.float64)
    B = np.stack([np.ones(T), (t - t.mean()) / max(n_t, 1), (t >= 0).astype(np.float64)], 1).astype(np.float32)
    fin = np.isfinite(X)
    y = np.where(fin, X, np.float32(0.0))
    prev_ok = fin[:n_p].sum(0) >= 2
    base = fin.astype(np.float32)
    base[:n_p, ~prev_ok] = 0.0
    w = base
    eye = np.eye(3)[None]
    for it in range(nclip + 1):
        wy = w * y
        A = np.empty((N, 3, 3))
        r = np.empty((N, 3))
        for i in range(3):
            r[:, i] = B[:, i] @ wy
            for j in range(i, 3):
                A[:, i, j] = A[:, j, i] = (B[:, i] * B[:, j]) @ w
        del wy
        # no J where the previous chunk does not constrain it; a tiny ridge keeps < 2-sample pixels solvable
        A[~prev_ok, 2, :] = 0.0
        A[~prev_ok, :, 2] = 0.0
        A[~prev_ok, 2, 2] = 1.0
        r[~prev_ok, 2] = 0.0
        A += (1e-9 * np.maximum(np.trace(A, axis1=1, axis2=2), 1e-30))[:, None, None] * eye
        coef = np.linalg.solve(A, r[..., None])[..., 0].astype(np.float32)
        del A, r
        res = y - B @ coef.T
        if it < nclip:
            absr = np.where(w > 0, np.abs(res), np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                s = MAD_K * np.nanmedian(absr, axis=0)
            del absr
            keep = (w > 0) & (np.abs(res) <= k * np.nan_to_num(s)[None])
            enough = keep.sum(0) >= 4           # never clip a pixel below 4 samples (3 parameters)
            w = np.where(enough[None], keep, w > 0).astype(np.float32)
            del keep
    out = np.where(fin, res, np.nan).astype(np.float32).reshape((T,) + tuple(shp))
    return out[:n_p], out[n_p:]


# ----------------------------------------------------------------------------------------------- noise
def mad_sigma(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    return float(MAD_K * np.median(np.abs(v - np.median(v))))


def _interp_index(n_out: int, n_blk: int, b: int):
    c = (np.arange(n_blk) + 0.5) * b - 0.5
    x = np.arange(n_out, dtype=float)
    if n_blk == 1:
        return np.zeros(n_out, int), np.zeros(n_out)
    i = np.clip(np.searchsorted(c, x) - 1, 0, n_blk - 2)
    f = np.clip((x - c[i]) / b, 0.0, 1.0)
    return i, f


def upsample_blocks(s: np.ndarray, b: int, shape) -> np.ndarray:
    """Bilinear interpolation of block values (defined at block centres) to a full (ny, nx) map; constant beyond
    the outermost block centres."""
    ny, nx = shape
    iy, fy = _interp_index(ny, s.shape[0], b)
    ix, fx = _interp_index(nx, s.shape[1], b)
    s1 = np.concatenate([s, s[-1:]], 0) if s.shape[0] == 1 else s
    s1 = np.concatenate([s1, s1[:, -1:]], 1) if s.shape[1] == 1 else s1
    tmp = s1[iy] * (1.0 - fy)[:, None] + s1[iy + 1] * fy[:, None]
    return (tmp[:, ix] * (1.0 - fx)[None, :] + tmp[:, ix + 1] * fx[None, :]).astype(np.float32)


def block_sigma(D: np.ndarray, b: int = 40) -> np.ndarray:
    """1.4826 MAD per b x b block (NaN-aware). Returns (ny//b, nx//b); all-NaN blocks -> NaN."""
    ny, nx = D.shape
    nby, nbx = max(ny // b, 1), max(nx // b, 1)
    bb_y, bb_x = min(b, ny), min(b, nx)
    blk = D[:nby * bb_y, :nbx * bb_x].reshape(nby, bb_y, nbx, bb_x).swapaxes(1, 2).reshape(nby, nbx, -1)
    if np.isnan(blk).any():
        allnan = np.isnan(blk).all(-1)
        if allnan.any():                     # avoid nanmedian's all-NaN warning (thread-unsafe to silence)
            blk = blk.copy()
            blk[allnan] = 0.0
        med = np.nanmedian(blk, -1, keepdims=True)
        s = MAD_K * np.nanmedian(np.abs(blk - med), -1)
        s[allnan] = np.nan
    else:
        med = np.median(blk, -1, keepdims=True)
        s = MAD_K * np.median(np.abs(blk - med), -1)
    return s


def local_sigma(D: np.ndarray, inner: np.ndarray | None = None, b: int = 40, stride: int = 3):
    """(sigma map (ny, nx), block sigma (nby, nbx), global floor)."""
    sub = D[::stride, ::stride]
    if inner is not None:
        sub = sub[inner[::stride, ::stride]]
    floor = mad_sigma(sub)
    s = block_sigma(D, b)
    s = np.where(np.isfinite(s), s, floor)
    s = np.maximum(s, floor)
    return upsample_blocks(s, b, D.shape), s, floor


# ----------------------------------------------------------------------------------------------- peaks
def local_peaks(D: np.ndarray, thr: np.ndarray, size: int = 9, max_cand: int = 20000):
    """Pixels where D > thr and D is the maximum of the size x size box around it (NaN ignored).
    Returns (ys, xs)."""
    cand = D > thr                      # NaN -> False
    ys, xs = np.nonzero(cand)
    if ys.size == 0:
        return ys, xs
    h = size // 2
    if ys.size > max_cand:              # pathological image: full filter
        from scipy.ndimage import maximum_filter
        Dm = np.where(np.isfinite(D), D, -np.inf)
        pk = cand & (Dm == maximum_filter(Dm, size=size, mode="constant", cval=-np.inf))
        return np.nonzero(pk)
    ny, nx = D.shape
    keep = np.zeros(ys.size, bool)
    for k, (y, x) in enumerate(zip(ys, xs)):
        box = D[max(y - h, 0):y + h + 1, max(x - h, 0):x + h + 1]
        keep[k] = D[y, x] >= np.nanmax(box)
    return ys[keep], xs[keep]


# ----------------------------------------------------------------------------------------------- driver
def detect(cube: np.ndarray, n_carry: int, geom: Geometry, fluxscale: float, cfg_search: dict,
           n_threads: int | None = None, inner_radius_deg: float | None = None,
           test_kw: dict | None = None) -> tuple[list[dict], dict]:
    """Run every test on the cube. Returns (detections, noise) with noise = {w: {"sym": [median sigma per test],
    "step": [...]}} in image-unit Jy.

    Each detection: dict(w, stat, t (bright-window start, cube index), a, b (test planes), x, y, val (Jy, image
    units, > 0), sigma, snr, ra, dec, r_deg, pb, s_true_mjy, mjd (bright-window mid))."""
    T, ny, nx = cube.shape
    windows = [int(w) for w in cfg_search.get("windows", (1, 2, 4))]
    stats = tuple(cfg_search.get("statistics", ("sym", "step")))
    nsig = float(cfg_search.get("nsig", 7.0))
    min_true = float(cfg_search.get("min_true_mjy", 30.0)) / 1e3
    rmax = float(cfg_search.get("search_radius_deg", inner_radius_deg or 3.1))
    blk = int(cfg_search.get("sigma_block_px", 40))
    n_threads = n_threads or min(12, os.cpu_count() or 4)

    yy, xx = np.mgrid[:ny, :nx]
    cx, cy = geom.world2pix(geom.ra0, geom.dec0)
    inner = np.hypot(xx - float(cx), yy - float(cy)) * geom.pix_deg < rmax
    # beam-centre drift over the cube is < 2 deg: pre-select pixels within rmax + drift of the phase centre
    drift = SIDEREAL_DEG_PER_DAY * float(np.ptp(geom.mjd)) + 0.1
    reach = np.hypot(xx - float(cx), yy - float(cy)) * geom.pix_deg < rmax + drift

    tests = test_list(T, n_carry, windows, stats, **(test_kw or {}))   # first/lead/defer: overlapping windows
    S = {w: window_means(cube, w) for w in windows}
    noise = {w: {"sym": [], "step": []} for w in windows}

    def run_one(tst):
        w, stat, t, a, b = tst
        Sw = S[w]
        if stat == "sym":
            D = Sw[t] - 0.5 * (Sw[t - w] + Sw[t + w])
        else:
            D = Sw[t] - Sw[t - w]
        sig, sblk, floor = local_sigma(D, inner, blk)
        out = []
        signs = (1,) if stat == "sym" else (1, -1)
        for sgn in signs:
            Ds = D if sgn > 0 else -D
            ys, xs = local_peaks(Ds, nsig * sig)
            if ys.size == 0:
                continue
            sel = reach[ys, xs]
            ys, xs = ys[sel], xs[sel]
            if ys.size == 0:
                continue
            tb = t if (stat == "sym" or sgn > 0) else t - w           # bright-window start
            mjd_b = geom.window_mjd(tb, tb + w)
            ra, dec = geom.pix2world(xs, ys)
            r = geom.r_beam(ra, dec, mjd_b)
            pb = pb_gauss(r, 1.405e9, geom.fwhm)
            val = Ds[ys, xs]
            strue = val / fluxscale / np.maximum(pb, 1e-6)
            ok = (r <= rmax) & (strue >= min_true)
            for k in np.nonzero(ok)[0]:
                y, x = int(ys[k]), int(xs[k])
                out.append(dict(w=w, stat=("sym" if stat == "sym" else ("step" if sgn > 0 else "step_off")),
                                t=int(tb), t_test=int(t), a=int(a), b=int(b), x=x, y=y, val=float(val[k]),
                                sigma=float(sig[y, x]), snr=float(val[k] / sig[y, x]), ra=float(ra[k]),
                                dec=float(dec[k]), r_deg=float(r[k]), pb=float(pb[k]),
                                s_true_mjy=float(strue[k] * 1e3), mjd=float(mjd_b)))
        cen = sblk[sblk.shape[0] // 4: 3 * sblk.shape[0] // 4, sblk.shape[1] // 4: 3 * sblk.shape[1] // 4]
        return tst, out, (float(np.median(cen[np.isfinite(cen)])) if np.isfinite(cen).any() else float("nan"))

    dets = []
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        for tst, out, smed in ex.map(run_one, tests):
            dets.extend(out)
            noise[tst[0]]["sym" if tst[1] == "sym" else "step"].append(smed)
    del S
    return dets, noise


def noise_summary(noise: dict, fluxscale: float) -> tuple[dict, dict]:
    """(sigma_mjy {"1","2","4"} image-unit mJy, sigma_true_centre_mjy) from the sym tests' median sigma."""
    sig, true = {}, {}
    for w, d in noise.items():
        v = d.get("sym") or d.get("step") or []
        if v:
            m = float(np.nanmedian(v)) * 1e3
            sig[str(w)] = round(m, 3)
            true[str(w)] = round(m / fluxscale, 3)
        else:
            sig[str(w)] = None
            true[str(w)] = None
    return sig, true
