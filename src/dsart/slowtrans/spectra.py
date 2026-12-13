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

stokes="V" (the Stokes V search, vproducts): one visibility V = -i (XY - YX) / 2 per row and channel of a 4-pol MS
(dsart.slowtrans.xyphase conventions), weight = the mean of the two hands' weights (0 if either is flagged).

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

    def __init__(self, path: str, data_column: str = "DATA", stokes: str = "I"):
        from casacore.tables import table
        self.path = path
        self.stokes = str(stokes or "I").upper()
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
        if self.stokes == "V":           # Stokes V search (vproducts): V = -i (XY - YX) / 2 from the cross-hands
            if 10 not in ct or 11 not in ct:
                raise ValueError(f"{path}: no XY/YX correlations (CORR_TYPE {ct}) for Stokes V")
            self.pols = [ct.index(10), ct.index(11)]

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
        if self.stokes == "V":           # one V visibility per (row, channel), weight = mean of the two hands
            Wv = 0.5 * W.sum(-1)
            Wv = np.where((W > 0).all(-1), Wv, np.float32(0.0))
            Dv = -0.5j * (D[..., p[0]] - D[..., p[1]])
            Dv[~np.isfinite(Dv)] = 0
            return (Dv * Wv).astype(np.complex64), Wv, uvw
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
                     n_threads: int = 12, sign: float = PHASE_SIGN, briggs: dict | None = None, stokes: str = "I") -> dict:
    """Phase-rotated residual flux per (target, integration, channel) for integrations time_idx of one MS.

    briggs: {robust, npix, scale_arcsec} (the residual images' weighting) or None for natural weighting.
    Returns dict(freq (nch,), mjd (nt,), flux (K, nt, nch) Jy apparent, NaN where unweighted, wsum (nt, nch),
    timing_s)."""
    import numexpr as ne
    ne.set_num_threads(max(1, int(n_threads)))
    t0 = time.time()
    rd = MSReader(ms_path, data_column, stokes=stokes)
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
                 briggs: dict | None = None, stokes: str = "I") -> dict:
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
        r = residual_spectra(path, col, radec, [int(plane_src[i][1]) for i in idx], n_threads, briggs=briggs,
                             stokes=stokes)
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


# ----------------------------------------------------------------------------------------------- auto-reject tests
# User decision 2026-12-07: events that are clearly narrow-band, or absent from the visibilities, are DROPPED on h20
# (products.run): they never reach events.json or the DB; <bundle>/rejected.json keeps their test values. Thresholds
# are deliberately conservative (user: "a little conservative"); they were set on the 169 events of 2026-12-07 that
# had visibility spectra (docs/slowtrans/DESIGN.md §Auto-reject):
#   not_in_vis: visibility step / image step (same on/off planes, true mJy) was 0.97-0.98 for both injections and
#     0.83-0.97 for a GPS pass; the image-only artefacts (a smooth sidelobe wave that the per-chunk linear detrend
#     turns into a jump at the chunk boundary) had ratio <= 0.43 and visibility S/N <= 1.8. A real event at image
#     S/N 7 has visibility S/N ~10, so ratio < 0.4 AND S/N < 3 is a >= 6-sigma departure on each.
#   narrowband: best window of <= 3 adjacent sub-bands (<= 35 MHz) / whole band, as inverse-variance S/N: 0.65 for
#     both injections, 0.45-0.7 for a flat spectrum; 2.0-4.8 for 38 satellite / band-edge RFI events. >= 2.0 needs
#     the signal confined to ~3 of the 16 sub-bands; the window must also hold >= 10 sigma.
#   not_in_outriggers (user request 2026-12-08): see outrigger_check.
#   elongated (user decision 2026-12-12): detection-image axis ratio / PSF axis ratio (group.event_elongation) > max.
#     549 injections in the DB <= 1.94, pulsars <= 1.54, user-labelled real / known_variable / artefact <= 1.72;
#     16 of 28 user-labelled sidelobes 2.5-5.1 (an unresolved source cannot be elongated; a sidelobe spoke is).
REJECT_DEFAULTS = dict(enabled=True,
                       elongated=dict(enabled=True, max=2.5),
                       not_in_vis=dict(snr_max=3.0, flux_ratio_max=0.4),
                       narrowband=dict(ratio_min=1.8, snr_min=7.0, max_subbands=3),
                       moving=dict(enabled=True, min_n=4, tol_arcmin=6.0, v_deg_min=[0.05, 30.0], use_prev_chunk=True,
                                   iterate=True),
                       not_in_outriggers=dict(enabled=True, radius_px=10, eta=0.6, k=1.5, min_depth=4.0,
                                              steady_frac=0.15, noise_rmin_px=20, core_rmin_px=6, promote=1),
                       structured_field=dict(enabled=True, c2m_min=2.0, c2m_radius_px=40, stripe_min=0.3,
                                             core_line_min=0.4, core_line_offset_px=9, confirm_ratio=[0.6, 2.0],
                                             confirm_snr=5.0, confirm_depth=3.0))


def reject_cfg(cfg: dict | None) -> dict:
    """configs/slowtrans.yaml `reject` merged over REJECT_DEFAULTS."""
    r = (cfg or {}).get("reject") or {}
    out = dict(enabled=bool(r.get("enabled", REJECT_DEFAULTS["enabled"])))
    for k in ("not_in_vis", "narrowband", "moving", "not_in_outriggers", "structured_field", "elongated"):
        out[k] = dict(REJECT_DEFAULTS[k], **(r.get(k) or {}))
    return out


def _rstd_outside(im: np.ndarray, rmin: float) -> float:
    """Robust (1.4826 MAD) sigma of the finite pixels of a cutout farther than rmin px from its centre."""
    n0, n1 = im.shape
    yy, xx = np.mgrid[:n0, :n1]
    a = im[(np.hypot(yy - n0 // 2, xx - n1 // 2) > rmin) & np.isfinite(im)]
    if a.size < 50:
        return float("nan")
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def outrigger_check(core: dict, outr: dict | None, oc: dict) -> dict:
    """Is the event in the core+outrigger images? (user request 2026-12-08: auto-reject events that are significantly
    ABSENT from them.)

    core / outr: products' cutouts {before, during, after, diff} (Jy/beam apparent, centred on the event; core 20"
    pixels from the search cube, outr 3" pixels, tclean of the all-antenna MS: raw, bcal only, unpeeled). Both are
    the same units: injections give outrigger/core 0.78-1.28 (9/9). Measured on the 123 events of 12-07/08:
      fo  = max of outr.diff within radius_px of the centre (30": core position error; injections <= 18" off;
            the max is biased UP by noise, which only makes a rejection harder);
      fc  = core.diff peak in the central 3x3 (the value in the panel title);
      sigma_tot^2 = sigma_o^2 + (eta sigma_c)^2 + (steady_frac B)^2: sigma_o / sigma_c robust sigma of the
            outrigger / core diff away from the centre; B the steady (mean before/after) outrigger flux at the
            position -- the unpeeled all.ms leaves 5-11 % of a steady source in the diff, so a flare of a bright
            source is not rejected on that residual.
    Rejected iff depth = fc/sigma_tot >= min_depth (the outriggers could see it) AND fo + k sigma_tot < eta fc (the
    outrigger flux is k sigma below eta of the core flux). eta 0.6 is below every real point source measured (9
    injections >= 0.78; steady NVSS sources within 1.8 deg of the beam centre 0.61-1.44 of NVSS x PB x fluxscale).
    Planting point sources of eta_true x fc in the 113 non-injection outrigger diff images: real sources lost
    ~0 % (eta_true 1.0), 0.1 % (0.75), 1.3 % (0.6); 12/113 observed events rejected, 0/9 injections. Requiring
    an outrigger DETECTION instead (S/N >= 4) would reject 101/113 but also 49 % of real sources at eta_true 1:
    most events' outrigger images are only 2-5 sigma deep at the core flux (docs/slowtrans/DESIGN.md).

    Returns dict(tested=False) when the test cannot run (no images, NaN, non-positive core flux)."""
    out = dict(tested=False)
    if outr is None or core is None:
        return out
    od, cd = outr.get("diff"), core.get("diff")
    if od is None or cd is None or np.ndim(od) != 2 or np.ndim(cd) != 2:
        return out
    od, cd = np.asarray(od, float), np.asarray(cd, float)
    if not np.isfinite(od).any() or not np.isfinite(cd).any():
        return out
    R = float(oc["radius_px"])
    n0, n1 = od.shape
    yy, xx = np.mgrid[:n0, :n1]
    disc = np.hypot(yy - n0 // 2, xx - n1 // 2) <= R
    vals = od[disc & np.isfinite(od)]
    c0, c1 = cd.shape[0] // 2, cd.shape[1] // 2
    cc = cd[c0 - 1:c0 + 2, c1 - 1:c1 + 2]
    if vals.size == 0 or not np.isfinite(cc).any():
        return out
    fo, fc = float(vals.max()), float(np.nanmax(cc))
    so, sc = _rstd_outside(od, float(oc["noise_rmin_px"])), _rstd_outside(cd, float(oc["core_rmin_px"]))
    B = 0.0
    sides = [np.asarray(outr[k], float) for k in ("before", "after")
             if outr.get(k) is not None and np.ndim(outr[k]) == 2 and np.shape(outr[k]) == od.shape
             and np.isfinite(outr[k]).any()]
    if sides:
        st = sum(np.where(np.isfinite(s_), s_, 0.0) for s_ in sides) / np.maximum(
            sum(np.isfinite(s_).astype(float) for s_ in sides), 1.0)
        v = st[disc & np.any([np.isfinite(s_) for s_ in sides], axis=0)]
        B = max(0.0, float(v.max())) if v.size else 0.0
    if not (np.isfinite(so) and so > 0 and np.isfinite(sc) and fc > 0):
        return out
    eta, k = float(oc["eta"]), float(oc["k"])
    stot = math.sqrt(so ** 2 + (eta * sc) ** 2 + (float(oc["steady_frac"]) * B) ** 2)
    depth = fc / stot
    fail = bool(depth >= float(oc["min_depth"]) and fo + k * stot < eta * fc)
    return dict(tested=True, fail=fail, outr_mjy=_f(fo * 1e3, 2), core_mjy=_f(fc * 1e3, 2), ratio=_f(fo / fc),
                outr_snr=_f(fo / so, 2), depth=_f(depth, 2), sigma_outr_mjy=_f(so * 1e3, 2),
                sigma_core_mjy=_f(sc * 1e3, 2), steady_mjy=_f(B * 1e3, 1), sigma_tot_mjy=_f(stot * 1e3, 2),
                margin_sigma=_f((eta * fc - fo) / stot, 2), expect_snr=_f(fc / so, 2),
                verdict=outrigger_verdict(depth, float(oc["min_depth"])))


def structure_check(core: dict, outr: dict | None, o_res: dict | None, sf: dict) -> dict:
    """Is the event on bright steady structure that the outriggers do not confirm? (user decision 2026-12-08: a HARD
    auto-reject.) The user classified 40 candidates of 12-07/08 as 'bright EW sidelobe' (17 events), 'bright NS
    sidelobe' (14) and 'bright resolved / overlapping source' (10) in the core+outrigger images. Measured on the
    steady outrigger image S = mean(before, after) - its median (3" pixels, unpeeled) and the core diff, all as
    fractions of the event's core flux fc (outrigger_check core_mjy):
      c2m       = max |S| within c2m_radius_px (2') / fc        (a bright source or ring at / near the position)
      stripe    = max(std of S's row means, std of its column means) / fc   (EW / NS sidelobe bands)
      core_line = 90th percentile of |core diff row mean (central 3 rows)| beyond core_line_offset_px / fc
                  (an E-W line through the event in the core diff)
    structured = c2m >= c2m_min OR stripe >= stripe_min OR core_line >= core_line_min;
    confirmed  = the outriggers detect it: confirm_ratio[0] <= fo/fc <= confirm_ratio[1], outrigger S/N >=
                 confirm_snr and test depth >= confirm_depth (outrigger_check).
    Rejected iff structured AND NOT confirmed. On the 127 DB events of 12-07/08: 39/41 of the user's artefact events,
    0/15 real (11 injection, 4 PSR B1133+16) at their actual flux; a 7-sigma transient planted in each real-event
    field would be lost in 3/15 (~20 %, structured fields only). Needs the outrigger images (o_res tested) and at
    least one steady side image; otherwise dict(tested=False) and never rejects."""
    out = dict(tested=False)
    if not (isinstance(o_res, dict) and o_res.get("tested")) or outr is None or core is None:
        return out
    fc = o_res.get("core_mjy")
    cd = core.get("diff")
    sides = [np.asarray(outr[k], float) for k in ("before", "after")
             if outr.get(k) is not None and np.ndim(outr[k]) == 2 and np.isfinite(outr[k]).any()]
    if not fc or fc <= 0 or cd is None or np.ndim(cd) != 2 or not sides or len({x.shape for x in sides}) != 1:
        return out
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        S = np.nanmean(np.stack(sides), 0)
        Sm = S - np.nanmedian(S)
        n0, n1 = Sm.shape
        yy, xx = np.mgrid[:n0, :n1]
        r = np.hypot(yy - n0 // 2, xx - n1 // 2)
        c2m = float(np.nanmax(np.abs(Sm[r <= float(sf["c2m_radius_px"])]))) * 1e3 / fc
        ew = float(np.nanstd(np.nanmean(Sm, 1))) * 1e3
        ns = float(np.nanstd(np.nanmean(Sm, 0))) * 1e3
        cd = np.asarray(cd, float)
        m = cd.shape[0] // 2
        row = np.nanmean(cd[m - 1:m + 2], 0)
        x = np.arange(cd.shape[1]) - cd.shape[1] // 2
        far = np.abs(row[np.abs(x) >= int(sf["core_line_offset_px"])])
        core_line = float(np.nanpercentile(far, 90)) * 1e3 / fc if np.isfinite(far).any() else float("nan")
    stripe = max(ew, ns) / fc
    why = [k for k, v, t in (("c2m", c2m, "c2m_min"), ("stripe", stripe, "stripe_min"),
                             ("core_line", core_line, "core_line_min")) if np.isfinite(v) and v >= float(sf[t])]
    lo, hi = (float(v) for v in sf["confirm_ratio"])
    ratio, osnr, depth = o_res.get("ratio"), o_res.get("outr_snr"), o_res.get("depth")
    confirmed = bool(ratio is not None and lo <= ratio <= hi and (osnr or 0) >= float(sf["confirm_snr"])
                     and (depth or 0) >= float(sf["confirm_depth"]))
    return dict(tested=True, fail=bool(why) and not confirmed, structured=bool(why), why=why, confirmed=confirmed,
                c2m=_f(c2m, 2), stripe=_f(stripe, 2), stripe_axis="EW" if ew >= ns else "NS", core_line=_f(core_line, 2))


OUTR_MARGINAL_DEPTH = 2.5


def outrigger_verdict(depth, min_depth: float = 4.0) -> str | None:
    """Are the outrigger images deep enough to judge this event? (user request 2026-12-08: show it.) depth = core
    flux / sigma_tot of outrigger_check: 'useful' at >= min_depth (the not_in_outriggers test can reject),
    'marginal' at >= 2.5 (a real source of the core flux would be seen, but its absence proves nothing),
    'not useful' below."""
    try:
        d = float(depth)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(d):
        return None
    return "useful" if d >= min_depth else "marginal" if d >= OUTR_MARGINAL_DEPTH else "not useful"


def outrigger_noise_text(o: dict | None, min_depth: float = 4.0) -> str | None:
    """One line for the web / panels: 'core σ 1.20 mJy, core+outr. σ 0.80 mJy (×0.67); the event (12.3 mJy) would
    be 15.4σ in the outriggers, measured 10.2 mJy (0.83×, 12.8σ); test depth 4.6σ → useful'."""
    if not isinstance(o, dict) or not o.get("tested"):
        return None

    def g(k, fmt):
        v = o.get(k)
        return "–" if v is None else format(v, fmt)

    sc, so = o.get("sigma_core_mjy"), o.get("sigma_outr_mjy")
    v = o.get("verdict") or outrigger_verdict(o.get("depth"), min_depth) or "?"
    exp = o.get("expect_snr")
    if exp is None and so and o.get("core_mjy") is not None:
        exp = o["core_mjy"] / so
    x = f" (×{so / sc:.2f})" if sc and so else ""
    st = f", steady {o['steady_mjy']:.0f} mJy there" if (o.get("steady_mjy") or 0) >= 1 else ""
    return (f"core σ {g('sigma_core_mjy', '.2f')} mJy, core+outr. σ {g('sigma_outr_mjy', '.2f')} mJy{x}{st}; "
            f"the event ({g('core_mjy', '.1f')} mJy) would be {'–' if exp is None else format(exp, '.1f')}σ in the "
            f"outriggers, measured {g('outr_mjy', '.1f')} mJy ({g('ratio', '.2f')}×, {g('outr_snr', '.1f')}σ); "
            f"test depth {g('depth', '.1f')}σ → {v}")


FIELD_GAIN_DEFAULTS = dict(enabled=True, nvss_min_mjy=100, min_app_mjy=30.0, max_sources=40, exclude_arcmin=10.0,
                           event_src_arcmin=1.0, n_random=300, min_sources=3, min_snr=5.0, min_frac=0.05,
                           min_explain=0.5)


def field_gain_cfg(cfg: dict | None) -> dict:
    """configs/slowtrans.yaml `search.field_gain` merged over FIELD_GAIN_DEFAULTS."""
    return dict(FIELD_GAIN_DEFAULTS, **(((cfg or {}).get("search") or {}).get("field_gain") or {}))


def window_step(lc: np.ndarray, on: tuple, before: tuple, after: tuple):
    """mean(on) - mean of the before / after means along the last axis: the panels' diff statistic. None if there are
    no side planes."""
    import warnings
    lc = np.asarray(lc, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = np.nanmean(lc[..., on[0]:on[1]], -1)
        sides = [np.nanmean(lc[..., a:b], -1) for a, b in (before, after) if b > a]
    if not sides or on[1] <= on[0]:
        return None
    return d - sum(sides) / len(sides)


def field_gain_check(lc_src, app_src, lc_ev, app_ev: float, lc_rand, on: tuple, before: tuple, after: tuple,
                     fg: dict) -> dict:
    """Is the event explained by a FIELD-WIDE gain (amplitude) excursion? (user request 2026-12-08, a LABEL only: never
    hides or rejects.) Cand 358 (2026-12-07 23:34, on the 368 mJy NVSS J204844+145446): every unpeeled bright source
    in the field brightened by the same ~30 % in the same three integrations (+ the plane noise doubled), so the
    'event' was that source riding a gain glitch. A gain change g multiplies every source, so the residual step of
    a source of apparent flux a is (g-1) a whatever the sky model subtracted.

    lc_src (n, T): residual light curves at the field sources (unpeeled, > min_app_mjy apparent, > exclude_arcmin
    from the event; peeled sources are useless: the peel solves their gains), app_src (n,) their apparent fluxes
    (image units, Jy); lc_ev (T,) the event pixel; app_ev the apparent flux (Jy) of the NVSS source(s) at the event;
    lc_rand (m, T) random pixels (the step noise). Window planes on / before / after as the panels.
      frac = sum(step_i a_i) / sum(a_i^2) (weighted mean of step_i / a_i), its error sigma_step / sqrt(sum a_i^2)
      inflated by sqrt(reduced chi^2) when the sources scatter more than the noise (model errors);
      pred = frac x app_ev, the step the excursion alone makes at the event; explain = pred / observed step.
    glitch iff n >= min_sources, |frac| >= min_frac, |frac / err| >= min_snr, and explain >= min_explain."""
    out = dict(tested=False, glitch=False)
    lc_src, app_src = np.asarray(lc_src, float), np.asarray(app_src, float)
    if lc_src.ndim != 2 or lc_src.shape[0] < int(fg["min_sources"]):
        out["n_src"] = int(lc_src.shape[0]) if lc_src.ndim == 2 else 0
        return out
    st = window_step(lc_src, on, before, after)
    sr = window_step(np.asarray(lc_rand, float), on, before, after)
    se = window_step(np.asarray(lc_ev, float), on, before, after)
    if st is None or sr is None or se is None:
        return out
    ok = np.isfinite(st) & np.isfinite(app_src) & (app_src > 0)
    st, a = st[ok], app_src[ok]
    sr = sr[np.isfinite(sr)]
    if st.size < int(fg["min_sources"]) or sr.size < 20 or not np.isfinite(se):
        out["n_src"] = int(st.size)
        return out
    sig = float(1.4826 * np.median(np.abs(sr - np.median(sr))))
    if not (sig > 0):
        return out
    w2 = float(np.sum(a * a))
    frac = float(np.sum(st * a) / w2)
    chi2 = float(np.sum(((st - frac * a) / sig) ** 2) / max(st.size - 1, 1))
    err = sig / math.sqrt(w2) * max(1.0, math.sqrt(chi2))
    pred = frac * float(app_ev or 0.0)
    obs = float(se)
    explain = pred / obs if obs != 0 else float("nan")
    glitch = bool(abs(frac) >= float(fg["min_frac"]) and abs(frac) / err >= float(fg["min_snr"])
                  and np.isfinite(explain) and explain >= float(fg["min_explain"]))
    return dict(tested=True, glitch=glitch, n_src=int(st.size), frac=_f(frac), frac_err=_f(err), frac_snr=_f(frac / err, 2),
                frac_median=_f(float(np.median(st / a))), chi2=_f(chi2, 2), sigma_step_mjy=_f(sig * 1e3, 2),
                app_ev_mjy=_f(float(app_ev or 0.0) * 1e3, 1), obs_mjy=_f(obs * 1e3, 2), pred_mjy=_f(pred * 1e3, 2),
                explain=_f(explain, 2))


def fd_sigma(x: np.ndarray, excl=(), min_pairs: int = 6) -> float:
    """Robust per-sample noise of a light curve from its first differences (1.4826 MAD / sqrt 2), skipping pairs
    that touch an index in excl (the event planes) or a NaN. Insensitive to slow trends. NaN if < min_pairs."""
    x = np.asarray(x, float)
    ex = set(int(i) for i in excl)
    d = np.array([x[i + 1] - x[i] for i in range(len(x) - 1)
                  if i not in ex and (i + 1) not in ex and np.isfinite(x[i]) and np.isfinite(x[i + 1])])
    if d.size < min_pairs:
        return float("nan")
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / math.sqrt(2.0))


def _f(v, nd=3):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def event_checks(ftrue: np.ndarray, wsum: np.ndarray, lc_img: np.ndarray, span: tuple, before: tuple, after: tuple,
                 freq: np.ndarray, have: np.ndarray | None = None, n_sb: int = 16, rej: dict | None = None) -> dict:
    """Auto-reject tests of one event from the residual visibilities phase-rotated to its position.

    ftrue (T, nch) true mJy, wsum (T, nch) weights (0 = flagged), lc_img (T,) the image (detrended cube) light curve
    in true mJy, span/before/after the event and side-window plane ranges (products.side_windows), freq (nch,) Hz,
    have (T,) planes with visibilities. Both tests use the SAME on/off planes as the image step; the visibility light
    curve is not detrended (that is the point of the not_in_vis test).

    Returns dict(tested, vis_step_mjy, img_step_mjy, flux_ratio, vis_snr, nb_snr_full, nb_snr_win, nb_ratio,
    nb_band_mhz, reasons) with reasons a subset of ["narrowband", "not_in_vis"] (empty when a test cannot be run)."""
    rej = rej or reject_cfg(None)
    T, nch = ftrue.shape
    ok = np.isfinite(ftrue) & (np.asarray(wsum) > 0)
    w = np.where(ok, wsum, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        V = np.where(w.sum(1) > 0, (np.where(ok, ftrue, 0.0) * w).sum(1) / w.sum(1), np.nan)
    if have is not None:
        V = np.where(np.asarray(have, bool), V, np.nan)
    I = np.asarray(lc_img, float)
    a0, b0 = int(span[0]), int(span[1])
    on = [i for i in range(a0, b0) if 0 <= i < T and np.isfinite(V[i]) and np.isfinite(I[i])]
    off = [i for i in list(range(*before)) + list(range(*after))
           if 0 <= i < T and np.isfinite(V[i]) and np.isfinite(I[i])]
    out = dict(tested=False, reasons=[], n_on=len(on), n_off=len(off))
    if not on or len(off) < 2:
        return out
    excl = set(range(a0, b0)) | {a0 - 1, b0}
    kfac = math.sqrt(1.0 / len(on) + 1.0 / len(off))
    step_v = float(np.mean(V[on]) - np.mean(V[off]))
    step_i = float(np.mean(I[on]) - np.mean(I[off]))
    sig_v = fd_sigma(V, excl)
    vis_snr = step_v / (sig_v * kfac) if np.isfinite(sig_v) and sig_v > 0 else float("nan")
    ratio = step_v / step_i if step_i > 0 else float("nan")
    out.update(tested=True, vis_step_mjy=_f(step_v, 1), img_step_mjy=_f(step_i, 1), flux_ratio=_f(ratio),
               vis_snr=_f(vis_snr, 2))
    nv = rej["not_in_vis"]
    if np.isfinite(vis_snr) and np.isfinite(ratio) and vis_snr < float(nv["snr_max"]) \
            and ratio < float(nv["flux_ratio_max"]):
        out["reasons"].append("not_in_vis")

    # narrow-band: inverse-variance S/N of the best <= max_subbands adjacent sub-bands vs the whole band
    per = nch // n_sb
    sb, _ = bin_channels(ftrue, w, per)                                 # (T, n_sb); NaN where fully flagged
    if have is not None:
        sb = np.where(np.asarray(have, bool)[:, None], sb, np.nan)
    with np.errstate(invalid="ignore"):
        d = np.nanmean(sb[on], 0) - np.nanmean(sb[off], 0)
    sig = np.array([fd_sigma(sb[:, k], excl) for k in range(n_sb)]) * kfac
    good = np.isfinite(d) & np.isfinite(sig) & (sig > 0)
    if good.sum() >= max(8, n_sb // 2):
        wk = np.where(good, 1.0 / np.where(good, sig, 1.0) ** 2, 0.0)
        dz = np.where(good, d, 0.0)
        snr_full = float((dz * wk).sum() / math.sqrt(wk.sum()))
        best, k0, width = -np.inf, None, None
        for wd in range(1, int(rej["narrowband"]["max_subbands"]) + 1):
            for a in range(0, n_sb - wd + 1):
                ww = wk[a:a + wd]
                if ww.sum() > 0:
                    s = float((dz[a:a + wd] * ww).sum() / math.sqrt(ww.sum()))
                    if s > best:
                        best, k0, width = s, a, wd
        nb_ratio = best / snr_full if snr_full > 0 else (float("inf") if best > 0 else float("nan"))
        df = float(freq[1] - freq[0]) if freq.size > 1 else 0.0
        lo, hi = sorted((freq[k0 * per] - df / 2, freq[(k0 + width) * per - 1] + df / 2))
        out.update(nb_snr_full=_f(snr_full, 2), nb_snr_win=_f(best, 2),
                   nb_ratio=(99.0 if nb_ratio == float("inf") else _f(nb_ratio)),
                   nb_band_mhz=[round(lo / 1e6, 1), round(hi / 1e6, 1)], nb_subbands=[int(k0), int(width)])
        nb = rej["narrowband"]
        if best >= float(nb["snr_min"]) and nb_ratio >= float(nb["ratio_min"]):
            out["reasons"].append("narrowband")
    return out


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
