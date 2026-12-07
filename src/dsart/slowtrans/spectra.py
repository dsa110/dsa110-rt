"""Spectral diagnostics from the residual visibilities (DESIGN.md §Bundle).

Per channel and integration, the residual visibilities R = <data_column> - MODEL_DATA of a core MS are
phase-rotated to a sky position and averaged:

    S(t, f) = sum_{bl, pol in XX,YY} w Re[R exp(PHASE_SIGN * 2 pi i (u l + v m + w (n - 1)) / lambda)] / sum w

with (u, v, w) the MS UVW column (metres), (l, m, n) the direction cosines of the position relative to the MS
phase centre (FIELD PHASE_DIR), w = the Briggs imaging weight of the residual images (robust 0 on the 1200 x 20"
grid, computed here from the uv density of the whole MS with the wsclean/CASA formula) times WEIGHT_SPECTRUM (or
WEIGHT) where not flagged. This is the dirty-image value at the position, per channel, with the same weighting as
the residual cube: apparent flux in image units. (Natural weighting is ~4x noisier here: the dense core
up-weights short baselines and their large-scale residual structure.)

Sign: scratch/slowtrans/inject_corr.py ADDS a source as S exp(+2 pi i (ul + vm + w(n-1)) / lambda) and wsclean
images it at that position (verified 2026-12-07 on a real chunk MS, see tests/test_slowtrans_detect.py and the
detect-agent report), so recovery needs the conjugate phasor: PHASE_SIGN = -1.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

C_M_S = 299792458.0
PHASE_SIGN = -1.0


def lmn(ra_deg, dec_deg, ra0_rad, dec0_rad):
    """Direction cosines of (ra, dec) relative to the phase centre (SIN)."""
    ra, de = np.radians(ra_deg), np.radians(dec_deg)
    l = np.cos(de) * np.sin(ra - ra0_rad)
    m = np.sin(de) * np.cos(dec0_rad) - np.cos(de) * np.sin(dec0_rad) * np.cos(ra - ra0_rad)
    n = np.sqrt(np.maximum(1.0 - l * l - m * m, 0.0))
    return l, m, n


class MSReader:
    """Row-block access to one MS by integration index (rows of one integration must be contiguous)."""

    def __init__(self, path: str, data_column: str = "DATA"):
        from casacore.tables import table
        self.path = path
        self.t = table(path, ack=False)
        cols = self.t.colnames()
        if data_column == "auto":            # after self-cal the residual is CORRECTED_DATA - MODEL_DATA
            data_column = "CORRECTED_DATA" if "CORRECTED_DATA" in cols else "DATA"
        self.data_column = data_column if data_column in cols else "DATA"
        self.has_model = "MODEL_DATA" in cols
        self.has_wspec = "WEIGHT_SPECTRUM" in cols
        tm = self.t.getcol("TIME")
        self.times, self.r0, self.nr = np.unique(tm, return_index=True, return_counts=True)
        self.contiguous = bool(np.all(np.diff(tm) >= 0))      # time-sorted -> each integration is one row block
        sw = table(path + "/SPECTRAL_WINDOW", ack=False)
        self.freq = sw.getcol("CHAN_FREQ")[0].astype(float)
        sw.close()
        fl = table(path + "/FIELD", ack=False)
        self.ra0, self.dec0 = (float(v) for v in fl.getcol("PHASE_DIR")[0, 0])
        fl.close()
        pol = table(path + "/POLARIZATION", ack=False)
        ct = list(pol.getcol("CORR_TYPE")[0])
        pol.close()
        # Stokes I from the parallel hands: XX,YY (9,12) or RR,LL (5,8); else all correlations
        par = [i for i, c in enumerate(ct) if c in (5, 8, 9, 12)]
        self.pols = par if par else list(range(len(ct)))

        self.briggs = None                                    # (grid, f2, cell_lambda, npix) after set_briggs

    @property
    def mjd(self):
        return self.times / 86400.0

    def _cells(self, uvw: np.ndarray, cell_lambda: float, npix: int):
        """Flat uv-grid index per (row, channel), Hermitian-folded to v >= 0 (as wsclean); -1 outside the grid."""
        u = uvw[:, 0, None] * self.freq[None, :] / C_M_S / cell_lambda
        v = uvw[:, 1, None] * self.freq[None, :] / C_M_S / cell_lambda
        neg = v < 0
        u = np.where(neg, -u, u)
        v = np.where(neg, -v, v)
        iu = np.floor(u + 0.5).astype(np.int64) + npix // 2
        iv = np.floor(v + 0.5).astype(np.int64) + npix // 2
        ok = (iu >= 0) & (iu < npix) & (iv >= 0) & (iv < npix)
        return np.where(ok, iv * npix + iu, -1)

    def set_briggs(self, robust: float = 0.0, npix: int = 1200, scale_arcsec: float = 20.0) -> None:
        """Briggs weighting of a npix x scale_arcsec image (uv cell = 1 / field of view), density from all rows."""
        cell = 1.0 / (npix * math.radians(scale_arcsec / 3600.0))
        grid = np.zeros(npix * npix)
        p = self.pols
        for it in range(len(self.times)):
            r0, nr = int(self.r0[it]), int(self.nr[it])
            F = self.t.getcol("FLAG", r0, nr)[..., p]
            Wr = self.t.getcol("WEIGHT", r0, nr)[:, p].astype(float)
            w = ((~F) * Wr[:, None, :]).sum(-1)
            idx = self._cells(self.t.getcol("UVW", r0, nr), cell, npix)
            ok = (idx >= 0) & (w > 0)
            grid += np.bincount(idx[ok], weights=w[ok], minlength=npix * npix)
        tot = grid.sum()
        if tot <= 0:
            self.briggs = None
            return
        avg = float((grid ** 2).sum() / tot)
        f2 = (5.0 * 10.0 ** (-robust)) ** 2 / avg
        self.briggs = (grid, f2, cell, npix)

    def read(self, it: int):
        """(R (nr, nch) complex64 = weighted sum over the parallel hands, W (nr, nch) float32, uvw (nr, 3))."""
        r0, nr = int(self.r0[it]), int(self.nr[it])
        if not self.contiguous:
            raise RuntimeError(f"{self.path}: rows of one integration are not contiguous")
        D = self.t.getcol(self.data_column, r0, nr)
        if self.has_model:
            D -= self.t.getcol("MODEL_DATA", r0, nr)
        F = self.t.getcol("FLAG", r0, nr)
        if self.has_wspec:
            W = self.t.getcol("WEIGHT_SPECTRUM", r0, nr).astype(np.float32)
        else:
            W = np.broadcast_to(self.t.getcol("WEIGHT", r0, nr)[:, None, :], F.shape).astype(np.float32)
        uvw = self.t.getcol("UVW", r0, nr)
        p = self.pols
        W = np.where(F[..., p], np.float32(0.0), W[..., p])
        if self.briggs is not None:
            grid, f2, cell, npix = self.briggs
            idx = self._cells(uvw, cell, npix)
            iw = np.where(idx >= 0, 1.0 / (1.0 + grid[np.maximum(idx, 0)] * f2), 0.0).astype(np.float32)
            W = W * iw[..., None]
        D = D[..., p]
        D[~np.isfinite(D)] = 0
        R = (D * W).sum(-1).astype(np.complex64)
        return R, W.sum(-1), uvw

    def close(self):
        try:
            self.t.close()
        except Exception:
            pass


def rotate_sum(R: np.ndarray, uvw: np.ndarray, freq: np.ndarray, l, m, n, sign: float = PHASE_SIGN) -> np.ndarray:
    """Per-channel sum_bl Re[R e^{sign i phi}] for each of K directions, R (nr, nch) weighted. Returns (K, nch)."""
    import numexpr as ne
    k = 2.0 * math.pi / C_M_S
    fr = freq[None, :].astype(float)
    Rr = np.ascontiguousarray(R.real)
    Ri = np.ascontiguousarray(R.imag)
    out = np.empty((len(l), freq.size))
    for j in range(len(l)):
        tau = (uvw[:, 0] * l[j] + uvw[:, 1] * m[j] + uvw[:, 2] * (n[j] - 1.0))[:, None]
        s = float(sign)
        # Re[(Rr + i Ri)(cos ph + i s sin ph)] = Rr cos ph - s Ri sin ph
        v = ne.evaluate("Rr * cos(k * tau * fr) - s * Ri * sin(k * tau * fr)")
        out[j] = v.sum(0)
    return out


def residual_spectra(ms_path: str, data_column: str, radec: list[tuple], time_idx: list[int],
                     n_threads: int = 12, sign: float = PHASE_SIGN, briggs: dict | None = None) -> dict:
    """Phase-rotated residual flux per (target, integration, channel) for integrations time_idx of one MS.

    briggs: {robust, npix, scale_arcsec} (the residual images' weighting) or None for natural weighting.
    Returns dict(freq (nch,), mjd (nt,), flux (K, nt, nch) Jy apparent, NaN where unweighted, wsum (nt, nch),
    timing_s)."""
    import numexpr as ne
    ne.set_num_threads(max(1, int(n_threads)))
    t0 = time.time()
    rd = MSReader(ms_path, data_column)
    try:
        if briggs:
            rd.set_briggs(float(briggs.get("robust", 0.0)), int(briggs.get("npix", 1200)),
                          float(briggs.get("scale_arcsec", 20.0)))
        ra = np.array([p[0] for p in radec], float)
        de = np.array([p[1] for p in radec], float)
        l, m, n = lmn(ra, de, rd.ra0, rd.dec0)
        K, nch = len(radec), rd.freq.size
        flux = np.full((K, len(time_idx), nch), np.nan)
        wsum = np.zeros((len(time_idx), nch))
        mjd = np.full(len(time_idx), np.nan)
        for j, it in enumerate(time_idx):
            if it < 0 or it >= len(rd.times):
                continue
            R, W, uvw = rd.read(int(it))
            ws = W.sum(0).astype(float)
            s = rotate_sum(R, uvw, rd.freq, l, m, n, sign)
            with np.errstate(invalid="ignore", divide="ignore"):
                flux[:, j] = np.where(ws > 0, s / ws, np.nan)
            wsum[j] = ws
            mjd[j] = rd.mjd[int(it)]
        return dict(freq=rd.freq.copy(), mjd=mjd, flux=flux, wsum=wsum, timing_s=time.time() - t0, data_column=rd.data_column,
                    phase_centre_deg=(math.degrees(rd.ra0) % 360.0, math.degrees(rd.dec0)))
    finally:
        rd.close()


def cube_spectra(plane_src, ms_paths: dict, data_column: str, radec: list[tuple], n_threads: int = 12,
                 briggs: dict | None = None) -> dict:
    """residual_spectra over the planes of the combined cube. plane_src[i] = (which, time index in that MS);
    ms_paths = {"this": path, "prev": path|None}; data_column: str (this chunk's; the previous chunk's MS then uses
    CORRECTED_DATA if present, else DATA) or {"this": col, "prev": col}. Returns flux (K, T, nch), wsum (T, nch), freq, mjd (T,),
    have (T,) bool, timing_s, per-MS info."""
    T = len(plane_src)
    flux = wsum = freq = None
    mjd = np.full(T, np.nan)
    have = np.zeros(T, bool)
    info, tt = {}, 0.0
    for which in ("prev", "this"):
        idx = [i for i, (w, _) in enumerate(plane_src) if w == which]
        path = (ms_paths or {}).get(which)
        if not idx or not path or not os.path.exists(path):
            if idx:
                info[which] = "missing"
            continue
        col = data_column.get(which, "auto") if isinstance(data_column, dict) else \
            (data_column if which == "this" else "auto")
        r = residual_spectra(path, col, radec, [int(plane_src[i][1]) for i in idx], n_threads, briggs=briggs)
        if flux is None:
            freq = r["freq"]
            flux = np.full((len(radec), T, freq.size), np.nan)
            wsum = np.zeros((T, freq.size))
        if r["freq"].size != freq.size or not np.allclose(r["freq"], freq):
            info[which] = "channel mismatch"
            continue
        flux[:, idx] = r["flux"]
        wsum[idx] = r["wsum"]
        mjd[idx] = r["mjd"]
        have[idx] = np.isfinite(r["mjd"])
        tt += r["timing_s"]
        info[which] = dict(path=path, n=len(idx), column=r.get("data_column"), phase_centre_deg=r["phase_centre_deg"],
                           s=round(r["timing_s"], 1))
    return dict(flux=flux, wsum=wsum, freq=freq, mjd=mjd, have=have, timing_s=tt, info=info)


# ----------------------------------------------------------------------------------------------- reductions
def wmean(v: np.ndarray, w: np.ndarray, axis):
    """Weighted mean ignoring NaN / zero weight; NaN where no weight."""
    w = np.where(np.isfinite(v), w, 0.0)
    s = np.nansum(np.where(w > 0, v, 0.0) * w, axis=axis)
    ws = w.sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ws > 0, s / ws, np.nan), ws


def bin_channels(v: np.ndarray, w: np.ndarray, nbin: int):
    """Weighted channel binning along the last axis by nbin channels -> (..., nch // nbin)."""
    nch = v.shape[-1] // nbin * nbin
    vb = v[..., :nch].reshape(v.shape[:-1] + (nch // nbin, nbin))
    wb = np.broadcast_to(w, v.shape)[..., :nch].reshape(vb.shape)
    return wmean(vb, wb, -1)


def summarise(flux_true: np.ndarray, wsum: np.ndarray, freq: np.ndarray, span: tuple, off_planes: list,
              n_sb: int = 16, bin_ch: int = 8) -> dict:
    """Sub-band light curves and on/off spectra for one event. flux_true (T, nch) true mJy, wsum (T, nch).

    Returns sb (n_sb, T), sb_freq, on/off spectra (binned), on_err (from the scatter of single off planes / sqrt
    n_on), band-averaged on/off flux, spectral index fit (S ~ f^alpha) of the binned on - off spectrum."""
    T, nch = flux_true.shape
    per = nch // n_sb
    sb, _ = bin_channels(flux_true, wsum, per)                         # (T, n_sb)
    sb_freq = freq[:per * n_sb].reshape(n_sb, per).mean(1)
    a0, b0 = span
    on_pl = [i for i in range(a0, b0) if np.isfinite(flux_true[i]).any()]
    off_pl = [i for i in off_planes if 0 <= i < T and np.isfinite(flux_true[i]).any()]
    bf = freq[:nch // bin_ch * bin_ch].reshape(-1, bin_ch).mean(1)

    def spec(pl):
        if not pl:
            return np.full(bf.size, np.nan), np.nan
        v, w = flux_true[pl], wsum[pl]
        s, ws = wmean(v, w, 0)                                         # (nch,)
        sbin, _ = bin_channels(s, ws, bin_ch)
        tot, _ = wmean(s, ws, 0)
        return sbin, float(tot)

    on, on_tot = spec(on_pl)
    off, off_tot = spec(off_pl)
    err = np.full(bf.size, np.nan)
    if len(off_pl) >= 3 and on_pl:
        single = np.array([bin_channels(flux_true[i], wsum[i], bin_ch)[0] for i in off_pl])
        with np.errstate(invalid="ignore"):
            sd = 1.4826 * np.nanmedian(np.abs(single - np.nanmedian(single, 0)), 0)
        err = sd / math.sqrt(len(on_pl))
    diff = on - (np.where(np.isfinite(off), off, 0.0) if np.isfinite(off).any() else 0.0)
    # uniform weights: per-bin errors from only ~8 off planes are themselves noisy and biased the fit (measured on
    # 4 flat injections: -1.8/-0.5/-1.5/-3.2 with error weights vs +1.7/-0.5/-0.4/-0.6 (+-1) uniform)
    alpha, alpha_err = spectral_index(bf, diff, None, return_err=True)
    # residual noise is smooth across the band (sidelobe ripples), so the fit covariance underestimates the error
    # (h20 2026-12-06T135514 injection: fit 0.59, empirical 0.9). Empirical error: robust scatter of the slope of
    # single off planes, scaled to n_on on planes minus n_off off planes; report the larger of the two.
    if len(off_pl) >= 4 and on_pl and np.isfinite(alpha) and np.isfinite(on_tot) and on_tot > 0:
        x = np.log(bf / 1.405e9)
        slopes = []
        for s in single:
            ok = np.isfinite(s) & np.isfinite(x)
            if ok.sum() >= 8:
                slopes.append(np.polyfit(x[ok], s[ok], 1)[0])
        if len(slopes) >= 4:
            sl = np.asarray(slopes)
            sd_b = 1.4826 * np.median(np.abs(sl - np.median(sl)))
            emp = float(sd_b * math.sqrt(1.0 / len(on_pl) + 1.0 / len(off_pl)) / on_tot)
            alpha_err = max(alpha_err, emp) if np.isfinite(alpha_err) else emp
    return dict(sb=sb.T, sb_freq=sb_freq, bin_freq=bf, on=on, off=off, on_err=err, on_mjy=on_tot,
                off_mjy=off_tot, alpha=alpha, alpha_err=alpha_err, on_planes=np.array(on_pl), off_planes=np.array(off_pl))


def briggs_from_cfg(imaging: dict) -> dict | None:
    """{robust, npix, scale_arcsec} from configs/slowtrans.yaml imaging (weight 'briggs R'); None if not Briggs."""
    wt = str((imaging or {}).get("weight", "briggs 0")).split()
    if not wt or wt[0].lower() != "briggs":
        return None
    return dict(robust=float(wt[1]) if len(wt) > 1 else 0.0, npix=int(imaging.get("size", 1200)),
                scale_arcsec=float(imaging.get("scale_asec", 20.0)))


def spectral_index(freq: np.ndarray, s: np.ndarray, err: np.ndarray | None = None, f0: float = 1.405e9,
                   clip: float = 4.0, return_err: bool = False):
    """alpha of S ~ f^alpha from a weighted linear fit S = a + b ln(f/f0) (alpha = b/a), all bins (no log of noisy
    data), iterative clip of > clip x robust-sigma outliers (RFI-hit bins). NaN if the fit is undefined.
    return_err: (alpha, 1-sigma error from the fit covariance scaled by the reduced chi^2)."""
    nan = (float("nan"), float("nan")) if return_err else float("nan")
    x = np.log(np.asarray(freq, float) / f0)
    y = np.asarray(s, float)
    e = np.asarray(err, float) if err is not None else np.full(y.shape, np.nan)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 8:
        return nan
    w = np.where(np.isfinite(e) & (e > 0), 1.0 / np.maximum(e, 1e-12) ** 2, 1.0)
    for _ in range(3):
        if ok.sum() < 8:
            return nan
        A = np.vstack([np.ones(ok.sum()), x[ok]]).T * np.sqrt(w[ok])[:, None]
        coef, *_ = np.linalg.lstsq(A, y[ok] * np.sqrt(w[ok]), rcond=None)
        r = (y - coef[0] - coef[1] * x) * np.sqrt(w)
        sd = 1.4826 * np.median(np.abs(r[ok])) or 1.0
        new = ok & (np.abs(r) < clip * sd)
        if new.sum() == ok.sum():
            break
        ok = new
    if not np.isfinite(coef[0]) or coef[0] <= 0:
        return nan
    alpha = float(coef[1] / coef[0])
    if not return_err:
        return alpha
    chi2 = float((r[ok] ** 2).sum() / max(ok.sum() - 2, 1))
    try:
        cov = np.linalg.inv(A.T @ A) * chi2
    except np.linalg.LinAlgError:
        return alpha, float("nan")
    a0, b0 = coef
    da = math.sqrt(max(cov[1, 1] / a0 ** 2 + b0 ** 2 * cov[0, 0] / a0 ** 4 - 2 * b0 * cov[0, 1] / a0 ** 3, 0.0))
    return alpha, da
