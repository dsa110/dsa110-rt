"""Expected folded S/N of a transit (radiometer equation; CONTRACT.md).

    S/N_exp = (S1400 / SEFD_array) * sqrt(n_pol * B * sum_t g(t)^2 v(t) dt) * sqrt((P - W) / W)

* ``g(t)``: primary-beam POWER gain along the track (:func:`beam_gain`, Gaussian,
  FWHM = 1.2 lambda / D at 1405 MHz, D = 4.65 m);
* ``v(t)``: valid fraction of the band at t (1 when scheduling; from the data after
  the fold, so efficiency measures the delivered sensitivity of the valid data);
* ``W``: catalogue W50 (or 5 % of P if missing); ``B`` = 187.5 MHz; ``n_pol`` = 2;
* ``SEFD_array`` (Jy): an ESTIMATE, default 110 Jy (per-antenna SEFD ~10 kJy over
  ~90 antennas, coherent beam). The measured efficiency = snr / snr_exp folds every
  unmodelled loss in (beam-forming at a 45" pixel, RFI, quantisation, 8-bit search
  pipeline, SEFD error); its night-to-night stability is the useful number.
"""
from __future__ import annotations

import math

import numpy as np

C_M_S = 299792458.0
FREQ_HZ = 1405e6
DISH_D_M = 4.65
SEFD_ARRAY_JY = 110.0
BANDWIDTH_HZ = 187.5e6
N_POL = 2


def fwhm_rad(freq_hz: float = FREQ_HZ, dish_d_m: float = DISH_D_M) -> float:
    return 1.2 * (C_M_S / float(freq_hz)) / float(dish_d_m)


def beam_gain(theta_rad, *, freq_hz: float = FREQ_HZ, dish_d_m: float = DISH_D_M):
    """Gaussian primary-beam power gain at angular offset ``theta_rad``."""
    f = fwhm_rad(freq_hz, dish_d_m)
    th = np.asarray(theta_rad, dtype=np.float64)
    return np.exp(-4.0 * math.log(2.0) * (th / f) ** 2)


def gain_from_lm(l_rad, m_rad, **kw):
    """Gain at direction-cosine offset (l, m) from the pointing centre (sign-agnostic)."""
    r = np.sqrt(np.asarray(l_rad, dtype=np.float64) ** 2 + np.asarray(m_rad, dtype=np.float64) ** 2)
    return beam_gain(np.arcsin(np.clip(r, 0.0, 1.0)), **kw)


def duty_factor(p0_s: float, w50_ms: float) -> float:
    """``sqrt((P - W) / W)``; W = w50 (ms) or 5 % of P when missing / unphysical."""
    p = float(p0_s)
    w = float(w50_ms) * 1e-3 if (w50_ms is not None and math.isfinite(float(w50_ms))
                                and float(w50_ms) > 0) else 0.05 * p
    w = min(w, 0.5 * p)
    return math.sqrt((p - w) / w)


def expected_snr(*, s1400_mjy: float, p0_s: float, w50_ms: float, gain, dt_s,
                 valid=None, sefd_jy: float = SEFD_ARRAY_JY,
                 bandwidth_hz: float = BANDWIDTH_HZ, n_pol: int = N_POL) -> float:
    """Radiometer S/N. ``gain`` per track step of length ``dt_s`` (scalar or array);
    ``valid`` optional valid fraction per step (default 1)."""
    g = np.asarray(gain, dtype=np.float64)
    dt = np.broadcast_to(np.asarray(dt_s, dtype=np.float64), g.shape)
    v = np.ones_like(g) if valid is None else np.broadcast_to(np.asarray(valid, np.float64), g.shape)
    integ = float(np.sum(g * g * v * dt))
    if integ <= 0 or not math.isfinite(float(s1400_mjy)):
        return 0.0
    s_jy = float(s1400_mjy) * 1e-3
    return (s_jy / float(sefd_jy)) * math.sqrt(n_pol * bandwidth_hz * integ) * duty_factor(p0_s, w50_ms)


def track_gain_dt(track):
    """``(gain, dt_s)`` per track point of a ``[[mjd, l, m], ...]`` track (trapezoid weights)."""
    tr = np.asarray(track, dtype=np.float64).reshape(-1, 3)
    g = gain_from_lm(tr[:, 1], tr[:, 2])
    if len(tr) < 2:
        return g, np.zeros_like(g)
    t = tr[:, 0] * 86400.0
    dt = np.zeros_like(t)
    d = np.diff(t)
    dt[:-1] += 0.5 * d
    dt[1:] += 0.5 * d
    return g, dt
