"""A wings job's box fold and ring-wing fold on the same axes (dashboard figures).

A wings job (dsart_psrfold, a bright box transit that also records the ring wings) folds its
main window exactly as a box job (``fold.npz``) and the ring wings apart (``wings/fold.npz``),
from the same ``beam.fil`` and ephemeris. :func:`combine_folds` joins the two products into one
fold-shaped ``(arrays, meta)`` that :func:`dsart.x2.psr.plot.figure_fold` draws as one page:

* ``phase_time``: the box rows and the wing rows outside the main window, in time order, with
  ``sub_source`` box / ring and ``seg_t`` / ``seg_src`` marking the box / ring switches;
* ``profile`` (box) and ``profile_ring``; ``dm_snr`` / ``p_snr`` (box) and ``dm_snr_ring`` /
  ``p_snr_ring`` (+ their trial grids): drawn as two series on the same axes;
* ``phase_freq``: box and ring combined, each weighted by ``sqrt`` of its folded samples (what
  one fold of all the samples would give; a channel zapped in one fold keeps the other's);
* meta: the main fold's (its S/N, expected S/N and efficiency stay the box-only headline,
  labelled "box S/N"), ``kind = "wings"``, ``sources`` box / ring from each fold, the span
  and sub-integration count of the joined rows.

Phase. :func:`dsart.x2.psr.fold.fold_file` counts pulse phase from its first KEPT sample, so
the main fold (kept from the main window's start) and the wing fold (kept from the file start)
have phase zeros ``dt = tstart_main - tstart_wing`` apart: the wing arrays are rolled by
``-frac(dt / P) * nbin`` bins (:func:`wing_roll_bins`) into the main fold's frame.

Only reads; nothing is written under the psrfold root.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

__all__ = ["wing_roll_bins", "combine_folds", "ring_rows"]


def _num(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def _a(arrays: Mapping, key: str, ndim: int) -> np.ndarray:
    a = arrays.get(key)
    if a is None:
        return np.zeros((0,) * ndim)
    try:
        a = np.asarray(a, np.float64)
    except (TypeError, ValueError):
        return np.zeros((0,) * ndim)
    if a.ndim != ndim:
        return a.ravel() if ndim == 1 and a.size else np.zeros((0,) * ndim)
    return a


def _period_s(*metas: Mapping) -> float:
    """The period the rows were folded with: the ephemeris' topocentric period (phase_time
    is folded at the ephemeris, not at the best trial), else the best trial / catalogue."""
    for m in metas:
        for k in ("p_topo_ephem", "best_p", "p0_cat"):
            p = _num(m.get(k))
            if p > 0:
                return p
    return math.nan


def wing_roll_bins(main_meta: Mapping, wing_meta: Mapping, nbin: int) -> Optional[int]:
    """``np.roll`` shift (bins, ``0 <= k < nbin``) taking the wing fold's phase axis into the
    main fold's; None without both fold start times or a period."""
    t_m, t_w = _num(main_meta.get("tstart_mjd")), _num(wing_meta.get("tstart_mjd"))
    p = _period_s(wing_meta, main_meta)
    if math.isnan(t_m) or math.isnan(t_w) or math.isnan(p) or int(nbin) < 1:
        return None
    turns = (t_m - t_w) * 86400.0 / p
    return int(round(-(turns % 1.0) * int(nbin))) % int(nbin)


def _span(arrays: Mapping, meta: Mapping) -> Tuple[float, float]:
    """``(start, end)`` MJD of a fold (meta tstart + tobs, else the sub-integration times)."""
    t0, tobs = _num(meta.get("tstart_mjd")), _num(meta.get("tobs_s"))
    sub = _a(arrays, "sub_mjd", 1)
    n = sub.size
    if math.isnan(t0) and n:
        w = (float(np.median(np.diff(sub))) if n > 1 else (tobs / 86400.0 if tobs > 0 else 0.0))
        t0 = float(sub[0]) - 0.5 * w
        if math.isnan(tobs):
            tobs = w * n * 86400.0
    if math.isnan(t0):
        return math.nan, math.nan
    return t0, t0 + (tobs if tobs > 0 else 0.0) / 86400.0


def ring_rows(sub_mjd_wing, main_lo: float, main_hi: float) -> np.ndarray:
    """bool mask of the wing fold's rows that belong to the wings: mid time outside the main
    window ``[main_lo, main_hi]`` (the rows inside it are the wing fold's zero-filled gap)."""
    s = np.asarray(sub_mjd_wing, np.float64).ravel()
    return np.isfinite(s) & ((s < main_lo) | (s > main_hi))


def _src(meta: Mapping, name: str) -> Dict[str, Any]:
    s = (meta.get("sources") or {}).get(name) if isinstance(meta.get("sources"), Mapping) else None
    if isinstance(s, Mapping) and _num(s.get("duration_s")) > 0:
        return dict(s)
    return dict(snr=meta.get("snr"), snr_expected=meta.get("snr_expected"),
                duration_s=meta.get("tobs_s"))


def _weighted_pf(pf_m: np.ndarray, pf_w: np.ndarray, w_m: float, w_w: float) -> np.ndarray:
    """Unit-noise channel profiles combined as one fold of both sample sets would be:
    ``(w_m a + w_w b) / sqrt(w_m^2 + w_w^2)``; a row zapped (all-NaN) in one fold keeps the
    other's row unchanged."""
    if pf_w.shape != pf_m.shape or pf_m.size == 0:
        return pf_m
    ok_m = np.isfinite(pf_m).all(axis=1)
    ok_w = np.isfinite(pf_w).all(axis=1)
    out = np.full(pf_m.shape, np.nan)
    both = ok_m & ok_w
    if both.any():
        out[both] = (w_m * pf_m[both] + w_w * pf_w[both]) / math.sqrt(w_m * w_m + w_w * w_w)
    out[ok_m & ~ok_w] = pf_m[ok_m & ~ok_w]
    out[ok_w & ~ok_m] = pf_w[ok_w & ~ok_m]
    return out


def combine_folds(main_arrays: Mapping[str, Any], main_meta: Mapping[str, Any],
                  wing_arrays: Mapping[str, Any], wing_meta: Mapping[str, Any]
                  ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``(arrays, meta)`` of the joined box + ring-wing fold (module docstring). Raises
    ValueError when the two folds' phase axes do not match (different ``nbin``)."""
    pt_m, pt_w = _a(main_arrays, "phase_time", 2), _a(wing_arrays, "phase_time", 2)
    if pt_m.size == 0:
        raise ValueError("main fold has no phase_time")
    nbin = pt_m.shape[1]
    if pt_w.size and pt_w.shape[1] != nbin:
        raise ValueError(f"wing fold nbin {pt_w.shape[1]} != main fold nbin {nbin}")
    k = wing_roll_bins(main_meta, wing_meta, nbin)
    roll = (lambda a: np.roll(a, k, axis=-1)) if k else (lambda a: a)
    lo, hi = _span(main_arrays, main_meta)
    w_lo, w_hi = _span(wing_arrays, wing_meta)
    sub_m, sub_w = _a(main_arrays, "sub_mjd", 1), _a(wing_arrays, "sub_mjd", 1)
    if sub_m.size != pt_m.shape[0]:
        raise ValueError("main fold sub_mjd does not match its phase_time")
    ring = (ring_rows(sub_w, lo, hi) if (pt_w.size and sub_w.size == pt_w.shape[0]
                                         and math.isfinite(lo)) else np.zeros(0, bool))
    rows = np.concatenate([pt_m, roll(pt_w[ring])]) if ring.any() else pt_m
    mjd = np.concatenate([sub_m, sub_w[ring]]) if ring.any() else sub_m
    src = np.array(["box"] * pt_m.shape[0] + ["ring"] * int(ring.sum()), dtype=object)
    order = np.argsort(mjd, kind="stable")
    rows, mjd, src = rows[order], mjd[order], src[order]

    t0 = min(x for x in (lo, w_lo) if math.isfinite(x)) if math.isfinite(lo) else float(mjd[0])
    t1 = max(x for x in (hi, w_hi) if math.isfinite(x)) if math.isfinite(hi) else float(mjd[-1])
    sec = lambda m: (m - t0) * 86400.0                                  # noqa: E731
    seg_t, seg_src = [], []
    if ring.any() and (sub_w[ring] < lo).any():
        seg_t.append([sec(w_lo if math.isfinite(w_lo) else t0), sec(lo)])
        seg_src.append("ring")
    seg_t.append([sec(lo), sec(hi)])
    seg_src.append("box")
    if ring.any() and (sub_w[ring] > hi).any():
        seg_t.append([sec(hi), sec(w_hi if math.isfinite(w_hi) else t1)])
        seg_src.append("ring")

    box, rng = _src(main_meta, "box"), _src(wing_meta, "ring")
    n_m = _num(box.get("n_samples"))
    n_w = _num(rng.get("n_samples"))
    if not (n_m > 0 and n_w > 0):                     # fall back to the folded durations
        n_m, n_w = _num(box.get("duration_s")), _num(rng.get("duration_s"))
    pf_m, pf_w = _a(main_arrays, "phase_freq", 2), _a(wing_arrays, "phase_freq", 2)
    pf = (_weighted_pf(pf_m, roll(pf_w), math.sqrt(n_m), math.sqrt(n_w))
          if n_m > 0 and n_w > 0 and pf_w.shape == pf_m.shape else pf_m)

    arrays: Dict[str, Any] = {
        "phase_time": rows, "sub_mjd": mjd, "sub_source": src.astype(str),
        "seg_t": np.asarray(seg_t, np.float64), "seg_src": np.asarray(seg_src),
        "profile": _a(main_arrays, "profile", 1),
        "profile_ring": roll(_a(wing_arrays, "profile", 1)),
        "phase_freq": pf, "freqs_mhz": _a(main_arrays, "freqs_mhz", 1),
        "dm_trials": _a(main_arrays, "dm_trials", 1), "dm_snr": _a(main_arrays, "dm_snr", 1),
        "dm_trials_ring": _a(wing_arrays, "dm_trials", 1),
        "dm_snr_ring": _a(wing_arrays, "dm_snr", 1),
        "p_trials_s": _a(main_arrays, "p_trials_s", 1), "p_snr": _a(main_arrays, "p_snr", 1),
        "p_trials_s_ring": _a(wing_arrays, "p_trials_s", 1),
        "p_snr_ring": _a(wing_arrays, "p_snr", 1),
    }
    vf_m, vf_w = _num(main_meta.get("valid_frac")), _num(wing_meta.get("valid_frac"))
    d_m, d_w = _num(box.get("duration_s")), _num(rng.get("duration_s"))
    vf = (vf_m * d_m + vf_w * d_w) / (d_m + d_w) if (
        math.isfinite(vf_m) and math.isfinite(vf_w) and d_m > 0 and d_w > 0) else vf_m
    meta = dict(main_meta)
    meta.update(kind="wings", tstart_mjd=t0, tobs_s=(t1 - t0) * 86400.0, nsub=int(rows.shape[0]),
                nbin=int(nbin), sources={"box": box, "ring": rng}, valid_frac=vf,
                snr_label="box S/N", phase_roll_bins=k,
                ring_best_dm=wing_meta.get("best_dm"), ring_best_p=wing_meta.get("best_p"))
    if k is None:
        meta["combine_note"] = "ring phase NOT aligned (a fold start time is missing)"
    return arrays, meta
