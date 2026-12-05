"""Expected folded S/N of a transit (radiometer equation; CONTRACT.md).

    S/N_exp = (S1400 / SEFD_array) * sqrt(n_pol * B * sum_t (g(t) s(t))^2 v(t) dt) * sqrt((P - W) / W)

* ``g(t)``: primary-beam POWER gain along the track (:func:`beam_gain`, Gaussian,
  FWHM = 1.2 lambda / D at 1405 MHz, D = 4.65 m), from the TRUE sky offset;
* ``s(t)``: the image response of the search's gridding at the pulsar's IMAGE position
  -- the tap forms its beam from the same gridded cells, so the folded S/N carries
  it. Since gridkern PLAN.md K8 (2026-12-05) the EXACT response map of the active
  (corner-turn format, owner kernel) (:func:`response_taper`, maps precomputed from
  the real core uv by ``tools/x2/gen_gridkern_response.py`` into
  ``configs/x2/gridkern_response/``): production gridded nearest keeps 0.715 / 0.764
  / 0.538 at the box edge l / edge m / corner where the old sinc x sinc model
  (:func:`gridding_taper`, kept as the fallback) said 0.656 / 0.656 / 0.431;
* ``v(t)``: valid fraction of the band at t (1 when scheduling; from the data after
  the fold, so efficiency measures the delivered sensitivity of the valid data);
* ``W``: catalogue W50 (or 5 % of P if missing); ``B`` = 187.5 MHz; ``n_pol`` = 2;
* ``SEFD_array`` (Jy): an ESTIMATE, default 110 Jy (per-antenna SEFD ~10 kJy over
  ~90 antennas, coherent beam). The measured efficiency = snr / snr_exp folds every
  unmodelled loss in (beam-forming at a 45" pixel, RFI, quantisation, 8-bit search
  pipeline, SEFD error); its night-to-night stability is the useful number.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_LOG = logging.getLogger("dsart.x2.psr.expected")

C_M_S = 299792458.0
FREQ_HZ = 1405e6
DISH_D_M = 4.65
SEFD_ARRAY_JY = 110.0
BANDWIDTH_HZ = 187.5e6
N_POL = 2


N_GRID = 256
CELL_RAD = 2.181661564992912e-4


def gridding_taper(l_rad, m_rad, *, n_grid: int = N_GRID, cell_rad: float = CELL_RAD):
    """Image response of the 2x value map's nearest-cell (pillbox, kernel_support 1)
    gridding at IMAGE (C1) position (l, m): ``sinc(l / FoV) * sinc(m / FoV)`` with
    FoV = n_grid * cell and ``np.sinc(x) = sin(pi x) / (pi x)``. 0.90 a quarter of the
    way out, 0.64 at the field edge, per axis."""
    fov = float(n_grid) * float(cell_rad)
    return (np.sinc(np.asarray(l_rad, dtype=np.float64) / fov)
            * np.sinc(np.asarray(m_rad, dtype=np.float64) / fov))


# ------------------------------------------------------------------ exact response maps (K8)
#: precomputed maps (tools/x2/gen_gridkern_response.py): <fmt>__<owner kernel label>.npz
RESPONSE_DIR = Path(__file__).resolve().parents[4] / "configs" / "x2" / "gridkern_response"
#: today's production (and the fallback): the gridded value map, nearest cell
PRODUCTION_RESPONSE = ("gridded", "nearest")
_KB_RE = re.compile(r"^kb(?P<wu>[0-9.]+)x(?P<wv>[0-9.]+)(?:b(?P<bu>[0-9.]+),(?P<bv>[0-9.]+))?$")


def opoint_format(opoint: Optional[str]) -> Optional[str]:
    """Corner-turn format of an op-point id (``2x-baselines-ns4-cint4`` -> "baselines",
    ``2x-gridded-...`` -> "gridded"), None when unknown."""
    if not opoint:
        return None
    s = str(opoint).lower()
    for f in ("baselines", "gridded"):
        if f in s:
            return f
    return None


def _parse_kb(label: str):
    m = _KB_RE.match(str(label or ""))
    if not m:
        return None
    f = {k: (float(v) if v is not None else None) for k, v in m.groupdict().items()}
    return f


@dataclass
class ResponseMap:
    """Exact point-source response ``rho`` of the 2x image on a pixel-offset grid
    (first index l / image col, second m / image row; 45" pixels)."""

    fmt: str
    owner_kernel: str
    rho: np.ndarray                    # [n_l, n_m] float64
    p_px: np.ndarray                   # [n] float64 offsets (both axes)
    meta: dict = field(default_factory=dict)
    exact: bool = True                 # False: a fallback for the requested kernel
    requested: Tuple[Optional[str], Optional[str]] = (None, None)

    @property
    def key(self) -> str:
        return f"{self.fmt}:{self.owner_kernel}"

    def at(self, l_rad, m_rad, *, cell_rad: float = CELL_RAD) -> np.ndarray:
        """``rho`` at image offsets (l, m) (bilinear; clipped to the map's range)."""
        p = self.p_px
        lp = np.clip(np.asarray(l_rad, np.float64) / float(cell_rad), p[0], p[-1])
        mp = np.clip(np.asarray(m_rad, np.float64) / float(cell_rad), p[0], p[-1])
        step = float(p[1] - p[0])
        il = np.minimum(np.floor((lp - p[0]) / step).astype(np.int64), p.size - 2)
        im = np.minimum(np.floor((mp - p[0]) / step).astype(np.int64), p.size - 2)
        fl = (lp - p[il]) / step
        fm = (mp - p[im]) / step
        r = self.rho
        return ((1 - fl) * ((1 - fm) * r[il, im] + fm * r[il, im + 1])
                + fl * ((1 - fm) * r[il + 1, im] + fm * r[il + 1, im + 1]))


_MAPS: Dict[str, Dict[Tuple[str, str], ResponseMap]] = {}
_MAPS_LOCK = threading.Lock()


def load_response_maps(directory=None) -> Dict[Tuple[str, str], ResponseMap]:
    """``{(fmt, owner kernel label): ResponseMap}`` from ``directory`` (default
    :data:`RESPONSE_DIR`), cached; empty when the directory is missing."""
    d = Path(directory) if directory is not None else RESPONSE_DIR
    key = str(d)
    with _MAPS_LOCK:
        if key in _MAPS:
            return _MAPS[key]
        out: Dict[Tuple[str, str], ResponseMap] = {}
        for fn in sorted(d.glob("*__*.npz")) if d.is_dir() else []:
            try:
                with np.load(fn, allow_pickle=False) as z:
                    meta = json.loads(str(z["meta"]))
                    rm = ResponseMap(fmt=str(meta["fmt"]), owner_kernel=str(meta["owner_kernel"]),
                                     rho=np.asarray(z["rho"], np.float64),
                                     p_px=np.asarray(z["p_px"], np.float64), meta=meta)
                out[(rm.fmt, rm.owner_kernel)] = rm
            except Exception as exc:                       # noqa: BLE001
                _LOG.warning("response map %s unreadable: %r", fn, exc)
        _MAPS[key] = out
        return out


def response_map(owner_kernel: Optional[str] = None, opoint: Optional[str] = None, *,
                 fmt: Optional[str] = None, directory=None) -> Optional[ResponseMap]:
    """The response map of the active (format, owner kernel), or the closest available:

    1. the exact ``(fmt, label)``;
    2. a KB map of the same support ``W_u x W_v`` (other betas) in that format;
    3. production gridded nearest (:data:`PRODUCTION_RESPONSE`), ``exact = False``.

    ``fmt`` defaults to the op-point's format, else "baselines" for a KB label (KB
    runs on the baselines format only) and "gridded" otherwise. None when no map
    is installed at all (callers fall back to :func:`gridding_taper`)."""
    maps = load_response_maps(directory)
    if not maps:
        return None
    lab = str(owner_kernel or "nearest").strip() or "nearest"
    kb = _parse_kb(lab)
    f = fmt or opoint_format(opoint) or ("baselines" if kb is not None else "gridded")
    req = (f, lab)
    rm = maps.get(req)
    exact = rm is not None
    if rm is None and kb is not None:
        cands = []
        for (ff, ll), m in maps.items():
            k2 = _parse_kb(ll)
            if ff == f and k2 is not None and k2["wu"] == kb["wu"] and k2["wv"] == kb["wv"]:
                cands.append(m)
        if cands:
            rm = cands[0]
    if rm is None:
        rm = maps.get(PRODUCTION_RESPONSE) or next(iter(maps.values()))
    if not exact:
        _LOG.info("response map for %s: using %s", f"{f}:{lab}", rm.key)
    return ResponseMap(fmt=rm.fmt, owner_kernel=rm.owner_kernel, rho=rm.rho, p_px=rm.p_px,
                       meta=rm.meta, exact=exact, requested=req)


def response_taper(l_rad, m_rad, *, owner_kernel: Optional[str] = None,
                   opoint: Optional[str] = None, fmt: Optional[str] = None,
                   cell_rad: float = CELL_RAD, n_grid: int = N_GRID,
                   directory=None) -> Tuple[np.ndarray, str]:
    """``(s(l, m), key)``: the exact image response of the active gridding at IMAGE
    position (l, m) (:func:`response_map`), and the map used (``"fmt:label"``, with
    ``"~"`` prefixed for a fallback; ``"sinc"`` when no map is installed:
    :func:`gridding_taper`)."""
    rm = response_map(owner_kernel, opoint, fmt=fmt, directory=directory)
    if rm is None:
        return gridding_taper(l_rad, m_rad, n_grid=n_grid, cell_rad=cell_rad), "sinc"
    return rm.at(l_rad, m_rad, cell_rad=cell_rad), ("" if rm.exact else "~") + rm.key


def taper_factor(gain, taper, dt_s) -> float:
    """S/N factor the taper costs along a track: ``sqrt(sum (g s)^2 dt / sum g^2 dt)``."""
    g = np.asarray(gain, dtype=np.float64)
    s = np.broadcast_to(np.asarray(taper, dtype=np.float64), g.shape)
    dt = np.broadcast_to(np.asarray(dt_s, dtype=np.float64), g.shape)
    den = float(np.sum(g * g * dt))
    return math.sqrt(float(np.sum((g * s) ** 2 * dt)) / den) if den > 0 else float("nan")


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
