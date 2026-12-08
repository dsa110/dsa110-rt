"""Synthetic transient injection into a per-chunk MS (scratch/slowtrans/inject_corr.py, productionised).

job.injection = {"id", "ra", "dec" (deg J2000), "s_true_mjy", "t0", "nint"}: a point source is ADDED to <column>
(DATA, right after the writer and before flagging / CLEAN) for integrations [t0, t0 + nint). Raw files are never
touched.

Apparent flux per integration t and channel f (convention agreed with the detect agent, 2026-12-07): the dishes are
fixed and the sky drifts, so the beam centre at integration t is RA_beam(t) = RA0 + 360.9856 deg/day x
(mjd_t - mjd_mid), Dec = Dec0 (RA0/Dec0 = the J2000 phase centre at the chunk mid-time), and

    S_app(t, f) = s_true_mjy / 1e3 x common.pb_gauss(r_t, f) x imaging.fluxscale_default

with r_t the separation of the injected position from that drifting centre at the integration mid-time.
Visibility phase convention (MS, as the prototype and peel-lite): V += S exp(+2 pi i (u l + v m + w (n - 1)) / lambda).
"""
from __future__ import annotations

import math

import numpy as np

from .common import ang_sep_deg, pb_gauss

C = 299792458.0
SIDEREAL_DEG_PER_DAY = 360.9856


def beam_centre_ra(ra0_deg: float, mjd, mjd_mid: float):
    return (ra0_deg + SIDEREAL_DEG_PER_DAY * (np.asarray(mjd, float) - mjd_mid)) % 360.0


def apparent_flux(inj: dict, ra0_deg: float, dec0_deg: float, mjd_t: float, mjd_mid: float, freq_hz,
                  cfg: dict) -> np.ndarray:
    """S_app (Jy, image units) per channel for one integration."""
    im = cfg["imaging"]
    rab = beam_centre_ra(ra0_deg, mjd_t, mjd_mid)
    r = float(ang_sep_deg(inj["ra"], inj["dec"], rab, dec0_deg))
    return (float(inj["s_true_mjy"]) / 1e3 * pb_gauss(r, freq_hz, float(im["pb_fwhm_deg_at_1405"]))
            * float(im["fluxscale_default"]))


def inject_ms(ms: str, inj: dict, cfg: dict, column: str = "DATA", log=print, offset: int = 0) -> dict:
    """Add the injection to `column` of every integration it covers. offset = MS integration index of the chunk's
    integration 0 (an overlapping window: + n_carry for this chunk's injection, n_carry - 24 for the previous chunk's,
    whose earlier integrations then fall before the window and are skipped). Recorded ints keep chunk indices."""
    from casacore.tables import table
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
            S = apparent_flux(inj, ra0d, de0d, mjd[it], mid, freq, cfg)                 # (ch,)
            ph = (uvw[:, 0] * l + uvw[:, 1] * m + uvw[:, 2] * (n - 1))[:, None] / lam[None, :]
            V = (S[None, :] * np.exp(2j * np.pi * ph)).astype(np.complex64)
            D += np.where(F, 0, V[:, :, None])           # keep zeros under flags
            t.putcol(column, D, r0, nr)
            done.append(dict(t=k, s_app_mjy_1405=round(float(np.interp(1.405e9, freq, S)) * 1e3, 3)))
    finally:
        t.close()
    log(f"injected {inj.get('id')} s_true {inj['s_true_mjy']} mJy at RA {inj['ra']:.4f} Dec {inj['dec']:.4f} "
        f"(l {math.degrees(l):.3f}, m {math.degrees(m):.3f} deg) ints {[d['t'] for d in done]}; apparent at 1405 MHz "
        f"{[d['s_app_mjy_1405'] for d in done]} mJy")
    return dict(l_deg=math.degrees(l), m_deg=math.degrees(m), ints=done)
