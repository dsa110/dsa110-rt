"""Phase -> bandpass -> flag -> band-average the reference baselines.

Replaces the CASA bandpass/applycal/split step. Output per baseline,
integration, band and polarisation: the coherent mean of the unflagged,
bandpass-calibrated channels (``vb``) and its noise (``sigma``), in units
of the source's mean visibility over the bandpass window (so ~1 while
both dishes sat at the observing elevation before the slew).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import geometry
from .data import RefBaselineData

C_M_S = 299792458.0
N_BANDS = 4


def phase_to_source(d: RefBaselineData, ra_deg: float, dec_deg: float) -> np.ndarray:
    """Rotate ``d.vis`` in place from the meridian phase centre to the
    source; returns the source HA (deg) per integration. Convention
    (fixed on the 2026-12-02 0521+166 transit: coherence 0.83 vs 0.08 for
    the other sign): ``V *= exp(-2 pi i nu b.(s_src - s_pc) / c)`` with
    ``b = pos[ant2] - pos[ant1]``."""
    ha, dec_app = geometry.source_hadec(ra_deg, dec_deg, d.times_mjd,
                                        lat_deg=d.lat_deg, lon_deg=d.lon_deg)
    pos = {a: geometry.ecef_to_hadec_frame(np.asarray(p)[None], d.lon_deg)[0]
           for a, p in d.antenna_positions.items()}
    b = np.stack([pos[a2] - pos[a1] for a1, a2 in zip(d.ant1, d.ant2)])     # (nbl, 3)
    s = geometry.hadec_unit(ha, dec_app) - geometry.hadec_unit(0.0, d.phase_center_dec_deg)
    dw = b @ s.T                                                             # (nbl, nt) m
    for i in range(len(d.ant1)):                                             # bounded memory
        ph = np.exp(-2j * np.pi * dw[i][:, None] * d.freqs_hz[None, :] / C_M_S)
        d.vis[i] *= ph[:, :, None].astype(np.complex64)
    return ha


def _cmedian(x: np.ndarray, axis: int) -> np.ndarray:
    """Complex median (componentwise), NaN-aware."""
    return np.nanmedian(x.real, axis=axis) + 1j * np.nanmedian(x.imag, axis=axis)


def _mad_sigma(x: np.ndarray) -> float:
    """Robust per-component std of a 1-D complex or real sample."""
    x = np.asarray(x)
    if np.iscomplexobj(x):
        x = np.concatenate([x.real, x.imag])
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


@dataclass
class Reduced:
    times_mjd: np.ndarray
    int_time_s: float
    ha_deg: np.ndarray
    freqs_hz: np.ndarray
    pols: np.ndarray
    ant: np.ndarray            # the non-reference antenna of each baseline
    ref: np.ndarray            # its reference antenna
    band_edges: List[Tuple[int, int]]   # channel ranges; last entry = full band
    vb: np.ndarray             # (nbl, nt, nband+1, npol) complex
    sigma: np.ndarray          # (nbl, nt, nband+1, npol) per-component noise of vb
    nused: np.ndarray          # (nbl, nt, nband+1, npol) channels averaged
    chan_flag_frac: np.ndarray  # (nchan,) fraction of baselines/pols flagged
    flag_frac: float
    bp_window_mjd: Tuple[float, float]
    notes: Dict[str, object] = field(default_factory=dict)

    def band_names(self) -> List[str]:
        names = []
        for c0, c1 in self.band_edges[:-1]:
            names.append(f"{self.freqs_hz[c0] / 1e6:.0f}-{self.freqs_hz[c1 - 1] / 1e6:.0f} MHz")
        return names + ["full band"]


def reduce(d: RefBaselineData, refs: Sequence[int], ra_deg: float, dec_deg: float,
           bp_window_mjd: Tuple[float, float], *, n_bands: int = N_BANDS,
           chan_noise_factor: float = 3.0, bp_outlier_mad: float = 6.0,
           tf_outlier_sigma: float = 5.0, common_chan_frac: float = 0.3,
           int_flag_frac: float = 0.5, phase: bool = True) -> Reduced:
    """Phase, bandpass-calibrate, flag and band-average ``d`` (modified in place).
    ``phase=False`` for data already phased to the source (a dsacalib MS)."""
    refs = [int(r) for r in refs]
    if phase:
        ha = phase_to_source(d, ra_deg, dec_deg)
    else:
        ha, _ = geometry.source_hadec(ra_deg, dec_deg, d.times_mjd,
                                      lat_deg=d.lat_deg, lon_deg=d.lon_deg)
    vis, flags = d.vis, d.flags
    nbl, nt, nch, npol = vis.shape
    bp = (d.times_mjd >= bp_window_mjd[0]) & (d.times_mjd <= bp_window_mjd[1])
    if bp.sum() < 5:
        raise ValueError(f"only {int(bp.sum())} integrations in the bandpass window")

    v = vis.astype(np.complex64).copy()
    v[flags] = np.nan
    # --- bandpass: complex median over the pre-slew window ----------------
    B = _cmedian(v[:, bp], axis=1)                                   # (nbl, nch, npol)
    absB = np.abs(B)
    bad_bp = ~np.isfinite(absB) | (absB <= 0)
    # RFI-inflated bandpass channels: |B| outliers against a running median
    from scipy.ndimage import median_filter
    logB = np.log(np.where(bad_bp, np.nan, absB))
    fill = np.where(np.isfinite(logB), logB, np.nanmedian(logB, axis=1, keepdims=True))
    smooth = median_filter(fill, size=(1, 15, 1), mode="nearest")
    resid = logB - smooth
    rs = (1.4826 * np.nanmedian(np.abs(resid - np.nanmedian(resid, axis=1, keepdims=True)),
                                axis=1))[:, None, :]
    bad_bp |= np.abs(resid) > bp_outlier_mad * np.maximum(rs, 1e-3)
    B = np.where(bad_bp, np.nan, B)
    v = v / B[:, None, :, :]

    # --- noisy channels (scatter in the window, where the source is steady)
    r = v[:, bp] - 1.0
    sig_ch = 1.4826 * np.nanmedian(np.abs(np.concatenate([r.real, r.imag], axis=1)), axis=1)
    med = np.nanmedian(sig_ch, axis=1, keepdims=True)
    bad_ch = (sig_ch > chan_noise_factor * med) | ~np.isfinite(sig_ch) | bad_bp
    # channels bad on a large part of the array are bad everywhere
    common = bad_ch.mean(axis=(0, 2)) > common_chan_frac
    bad_ch |= common[None, :, None]
    v[np.broadcast_to(bad_ch[:, None], v.shape)] = np.nan

    # --- time/frequency outliers against the per-integration median ------
    m = _cmedian(v, axis=2)[:, :, None, :]                          # (nbl, nt, 1, npol)
    rr = v - m
    sig_bl = np.empty((nbl, npol))
    for i in range(nbl):
        for p in range(npol):
            x = rr[i, :, :, p]
            sig_bl[i, p] = _mad_sigma(x.ravel())
    out = (np.abs(rr.real) > tf_outlier_sigma * sig_bl[:, None, None, :]) | \
          (np.abs(rr.imag) > tf_outlier_sigma * sig_bl[:, None, None, :])
    v[out] = np.nan
    # mostly-flagged integrations
    frac_bad = np.isnan(v).mean(axis=2)                               # (nbl, nt, npol)
    v[np.broadcast_to((frac_bad > int_flag_frac)[:, :, None, :], v.shape)] = np.nan

    # --- band averages ----------------------------------------------------
    edges = [(k * nch // n_bands, (k + 1) * nch // n_bands) for k in range(n_bands)] + [(0, nch)]
    vb = np.full((nbl, nt, len(edges), npol), np.nan, np.complex64)
    sg = np.full((nbl, nt, len(edges), npol), np.nan, np.float32)
    nu = np.zeros((nbl, nt, len(edges), npol), np.int16)
    for k, (c0, c1) in enumerate(edges):
        x = v[:, :, c0:c1]
        n = np.isfinite(x).sum(axis=2)
        mean = np.nanmean(x, axis=2)
        # noise of the mean from the channel scatter about it
        dev = x - mean[:, :, None]
        s = 1.4826 * np.nanmedian(np.abs(np.concatenate([dev.real, dev.imag], axis=2)), axis=2)
        ok = n >= max(8, (c1 - c0) // 8)
        vb[:, :, k] = np.where(ok, mean, np.nan)
        sg[:, :, k] = np.where(ok, s / np.sqrt(np.maximum(n, 1)), np.nan)
        nu[:, :, k] = n

    a1, a2 = d.ant1, d.ant2
    is_ref1 = np.isin(a1, refs)
    ant = np.where(is_ref1, a2, a1)
    ref = np.where(is_ref1, a1, a2)
    chan_flag = np.isnan(v).mean(axis=(0, 1, 3))
    return Reduced(times_mjd=d.times_mjd.copy(), int_time_s=d.int_time_s, ha_deg=ha,
                   freqs_hz=d.freqs_hz.copy(), pols=d.pols.copy(), ant=ant, ref=ref,
                   band_edges=edges, vb=vb, sigma=sg, nused=nu,
                   chan_flag_frac=chan_flag, flag_frac=float(np.isnan(v).mean()),
                   bp_window_mjd=(float(bp_window_mjd[0]), float(bp_window_mjd[1])),
                   notes={"common_bad_channels": int(common.sum()),
                          "bad_bp_frac": float(bad_bp.mean())})
