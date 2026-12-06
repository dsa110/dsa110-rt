"""S/N vs time across one folded pulsar transit (dashboard ``/pulsars/snr_time/<job_id>.png``).

Built from the fold's own products only -- ``fold.npz`` (CONTRACT.md), never ``beam.fil``:

* **measured, per sub-integration**: ``phase_time`` rows are the sub-integration profiles
  the total S/N is measured on (best DM, ephemeris period; :func:`dsart.x2.psr.fold.fold_file`),
  each already normalised by the fold to unit per-bin noise. A row's S/N is its on-pulse sum
  at the fold's global window ``on_pulse = [i0, w]`` over ``sqrt(w)`` -- the boxcar S/N of the
  total, at the total's window (as fold.py measures its per-source S/N);
* **measured, cumulative**: the S/N of the plain sum of rows ``0..k`` (what the fold adds up),
  ``sum_i sigma_i S_i / sqrt(sum_i sigma_i^2)``, ``sigma_i`` the row's raw per-bin noise. The
  fold's samples are unit-variance, so ``sigma_i = sqrt(valid samples per bin)``; it is taken
  proportional to ``sqrt`` of the row's non-gap fraction (``sub_frac``: zero-filled tap pauses
  are the one large variation). At ``k = nsub`` this reproduces the fold's total S/N up to the
  median / noise-floor details of :func:`dsart.x2.psr.fold.noise_sigma` (a few per cent);
* **expected**: the radiometer model the fold uses (:mod:`dsart.x2.psr.expected`:
  S/N^2 accumulates as ``sum (g s)^2 v dt``), with the gain x response track built the way
  dsart_psrfold builds it for the job (:func:`gain_response_track`: the posted spec's track,
  else beam.json's positions; box map in box segments, ring map in ring segments) and
  ``v = 0`` in gap rows. Per sub-integration and cumulative, scaled so the cumulative ends at
  the fold's own ``snr_expected`` (the valid-band fraction and the constant radiometer
  factors are in that number already).

:mod:`dsart.x2.psr.expected` and :mod:`dsart.x2.psr.schedule` are only called, never changed.
"""
from __future__ import annotations

import io
import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MJD_EPOCH = datetime(1858, 11, 17, tzinfo=timezone.utc)
#: integration steps per sub-integration for the expected curves
N_PER_SUB = 32
#: categorical slots 1 / 2 (dataviz reference palette; slot 1 = dsart.x2.psr.plot.DATA)
#: log y axis: S/N at or below this (noise, negative sub-integrations) is drawn on the floor
LOG_FLOOR = 0.5
COL_SUB = "#257de0"
COL_CUM = "#f47230"
#: a wings job's ring-wing cumulative next to the box one (categorical slot 3)
COL_CUM_RING = "#00b894"


# ---------------------------------------------------------------------------- measured
def on_off(nbin: int, i0: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
    """``(on indices, off mask)`` of a circular window, with boxcar_snr's off-pulse rule
    (the window padded by ``w // 2`` each side, unpadded when too few bins remain)."""
    w = int(max(1, min(int(w), nbin)))
    on = (np.arange(int(i0), int(i0) + w)) % nbin
    pad = max(1, w // 2)
    off = np.ones(nbin, bool)
    off[(np.arange(int(i0) - pad, int(i0) + w + pad)) % nbin] = False
    if off.sum() < max(4, nbin // 4):
        off = np.ones(nbin, bool)
        off[on] = False
    return on, off


def row_ok(phase_time: np.ndarray) -> np.ndarray:
    """Rows with data: all finite and not all zero (fold.py writes 0 for an empty row)."""
    pt = np.asarray(phase_time, np.float64)
    return np.all(np.isfinite(pt), axis=1) & np.any(pt != 0.0, axis=1)


def subint_snr(phase_time, on_pulse: Sequence[int], weights=None
               ) -> Tuple[np.ndarray, np.ndarray]:
    """``(snr_sub[nsub], snr_cum[nsub])`` from unit-noise sub-integration profiles.

    ``snr_sub[i]``: the on-pulse sum of row i (less its off-pulse median) over sqrt(w);
    NaN for an empty row. ``snr_cum[k]``: the S/N of the raw sum of rows 0..k,
    ``sum w_i S_i / sqrt(sum w_i^2)`` with ``weights`` w_i proportional to each row's raw
    per-bin noise (default 1; empty rows weigh 0); NaN before the first row with data."""
    from .fold import _robust
    pt = np.asarray(phase_time, np.float64)
    nsub, nbin = pt.shape
    i0, w = int(on_pulse[0]), int(max(1, min(int(on_pulse[1]), nbin)))
    on, off = on_off(nbin, i0, w)
    ok = row_ok(pt)
    wt = np.ones(nsub) if weights is None else np.clip(np.asarray(weights, np.float64), 0.0, None)
    wt = np.where(ok & np.isfinite(wt), wt, 0.0)
    s = np.full(nsub, np.nan)
    for i in np.flatnonzero(ok):
        med = _robust(pt[i, off])[0]
        s[i] = float((pt[i, on] - med).sum() / math.sqrt(w))
    num = np.cumsum(np.where(wt > 0, wt * np.nan_to_num(s), 0.0))
    den = np.sqrt(np.cumsum(wt * wt))
    with np.errstate(invalid="ignore", divide="ignore"):
        cum = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return s, cum


def subint_weights(sub_frac, nsub: int) -> Optional[np.ndarray]:
    """Relative raw noise per row: ``sqrt(1 - gap fraction)`` from fold.npz ``sub_frac``
    (``[nsub, 3]`` box / ring / gap), None when absent / mismatched."""
    if sub_frac is None:
        return None
    try:
        f = np.asarray(sub_frac, np.float64).reshape(-1, 3)
    except (TypeError, ValueError):
        return None
    if f.shape[0] != nsub:
        return None
    return np.sqrt(np.clip(1.0 - f[:, 2], 0.0, 1.0))


def source_runs(seg_t, seg_src, tobs_s: float) -> List[Tuple[float, float, str]]:
    """``[(t0_s, t1_s, "box"|"ring"|"gap"), ...]`` from fold.npz ``seg_t`` / ``seg_src``
    (seconds from the file start); one box run for products without them."""
    try:
        t = np.asarray(seg_t, np.float64).reshape(-1, 2)
        s = [str(x) for x in np.asarray(seg_src).astype(str).ravel()]
    except (TypeError, ValueError):
        t, s = np.zeros((0, 2)), []
    if t.shape[0] == 0 or len(s) != t.shape[0]:
        return [(0.0, float(tobs_s), "box")]
    return [(float(a), float(b), x if x in ("box", "ring", "gap") else "box")
            for (a, b), x in zip(t, s)]


# ---------------------------------------------------------------------------- expected
def gain_response_track(meta: Dict[str, Any], *, track=None, positions=None,
                        cell_rad: Optional[float] = None, n_grid: Optional[int] = None,
                        response_dir=None) -> Optional[np.ndarray]:
    """``[[mjd, g * s], ...]``: primary-beam gain x image response along the job's track,
    as dsart_psrfold builds the fold's ``gain_track`` (services/psrfold.py
    ``fold_product``). ``track``: the posted spec's ``[[mjd, l, m], ...]`` (sky-offset gain
    when the fold meta has ra/dec + dec_pointing, else the image-frame gain); else
    ``positions``: beam.json's ``[[mjd, row, col], ...]``. Box jobs use the box response
    map; ring / mixed jobs the box map in box segments and the ring map in ring segments
    (meta ``job_segments``). None without a track."""
    from . import expected as _exp
    segs = meta.get("job_segments") or None
    kind = str(meta.get("kind") or "box")
    kern = meta.get("owner_kernel") or None
    op = meta.get("opoint") or None
    ng = int(n_grid or _exp.N_GRID)

    def _resp(l_, m_, cell_, t_):
        if not segs or kind == "box":
            return _exp.response_taper(l_, m_, owner_kernel=kern, opoint=op, cell_rad=cell_,
                                       n_grid=ng, directory=response_dir)[0]
        from . import schedule as _sch
        return _exp.segment_response(l_, m_, _sch.src_per_time(segs, t_), owner_kernel=kern,
                                     opoint=op, cell_rad=cell_, n_grid=ng,
                                     directory=response_dir)[0]

    if track is not None and len(track) >= 1:
        tra = np.asarray(track, np.float64).reshape(-1, 3)
        g, _dt = _exp.track_gain_dt(tra)                          # image-frame fallback
        ra, dec, dpt = meta.get("ra_deg"), meta.get("dec_deg"), meta.get("dec_pointing")
        if ra is not None and dec is not None and dpt is not None:
            try:
                from . import schedule as _sch
                ls, ms = _sch._radec_to_c1_lm(float(ra), float(dec), tra[:, 0], float(dpt),
                                              instrument=False, correct=False)
                g = _exp.gain_from_lm(ls, ms)
            except Exception:                                     # noqa: BLE001
                pass
        s = _resp(tra[:, 1], tra[:, 2], float(cell_rad or _exp.CELL_RAD), tra[:, 0])
        return np.column_stack([tra[:, 0], g * s])
    if positions is not None and len(positions) >= 1:
        pos = np.asarray(positions, np.float64).reshape(-1, 3)
        cell = float(cell_rad or _exp.CELL_RAD)
        half = ng // 2
        l_ = cell * (pos[:, 2] - half)
        m_ = cell * (pos[:, 1] - half)
        s = _resp(l_, m_, cell, pos[:, 0])
        return np.column_stack([pos[:, 0], _exp.gain_from_lm(l_, m_) * s])
    return None


def expected_curves(gs_track, tstart_mjd: float, tobs_s: float, nsub: int,
                    runs: Sequence[Tuple[float, float, str]], snr_expected: float,
                    n_per_sub: int = N_PER_SUB) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """``(exp_sub[nsub], exp_cum[nsub])``: radiometer S/N per sub-integration and
    cumulative, ``K sqrt(sum (g s)^2 v dt)`` with ``v = 0`` in gap runs and ``K`` such that
    the cumulative ends at ``snr_expected``. None when the track integrates to 0."""
    gt = np.asarray(gs_track, np.float64).reshape(-1, 2)
    if gt.shape[0] == 0 or not (snr_expected and math.isfinite(float(snr_expected))):
        return None
    n = max(1, int(n_per_sub))
    step = float(tobs_s) / (nsub * n)
    t = (np.arange(nsub * n) + 0.5) * step
    order = np.argsort(gt[:, 0])
    gs = np.interp(float(tstart_mjd) + t / 86400.0, gt[order, 0], gt[order, 1])
    v = np.ones_like(t)
    for a, b, src in runs:
        if src == "gap":
            v[(t >= a) & (t < b)] = 0.0
    inc = (gs * gs * v * step).reshape(nsub, n).sum(axis=1)
    tot = float(inc.sum())
    if not tot > 0:
        return None
    k = float(snr_expected) / math.sqrt(tot)
    return k * np.sqrt(inc), k * np.sqrt(np.cumsum(inc))


# ---------------------------------------------------------------------------- compute
def _f(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def load_npz(npz_path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """``(arrays, meta)`` of a fold.npz (only the keys this module reads)."""
    with np.load(npz_path, allow_pickle=False) as z:
        keys = set(z.files)
        arrays = {k: np.asarray(z[k]) for k in ("phase_time", "sub_mjd", "profile", "sub_frac",
                                                 "seg_t", "seg_src") if k in keys}
        raw = str(z["meta"]) if "meta" in keys else "{}"
    try:
        meta = json.loads(raw)
    except ValueError:
        meta = {}
    return arrays, (meta if isinstance(meta, dict) else {})


def compute(npz_path, *, track=None, positions=None, cell_rad: Optional[float] = None,
            response_dir=None) -> Dict[str, Any]:
    """Everything the figure shows, from one fold.npz (+ the job's track for the
    expected curves; see :func:`gain_response_track`)."""
    arrays, meta = load_npz(npz_path)
    pt = np.asarray(arrays["phase_time"], np.float64)
    if pt.ndim != 2 or pt.shape[0] < 1 or pt.shape[1] < 2:
        raise ValueError("fold.npz phase_time is not [nsub, nbin]")
    nsub, nbin = pt.shape
    sub_mjd = np.asarray(arrays.get("sub_mjd", np.zeros(0)), np.float64).ravel()
    tobs = _f(meta.get("tobs_s"))
    if math.isnan(tobs) and sub_mjd.size == nsub and nsub > 1:
        tobs = float(np.median(np.diff(sub_mjd))) * 86400.0 * nsub
    if math.isnan(tobs) or tobs <= 0:
        raise ValueError("fold has no observation length")
    tstart = _f(meta.get("tstart_mjd"))
    if math.isnan(tstart):
        if sub_mjd.size == nsub:
            tstart = float(sub_mjd[0]) - 0.5 * tobs / nsub / 86400.0
        else:
            raise ValueError("fold has no start time")
    ok = row_ok(pt)
    op = meta.get("on_pulse")
    if not (isinstance(op, (list, tuple)) and len(op) == 2):
        from .fold import boxcar_snr                       # older folds: the summed rows' window
        prof = pt[ok].sum(axis=0) if ok.any() else np.zeros(nbin)
        _s, i0, w, *_ = boxcar_snr(prof)
        op = [i0, w]
    weights = subint_weights(arrays.get("sub_frac"), nsub)
    snr_sub, snr_cum = subint_snr(pt, op, weights)
    runs = source_runs(arrays.get("seg_t"), arrays.get("seg_src"), tobs)
    snr_exp = _f(meta.get("snr_expected"))
    exp_sub = exp_cum = None
    note, src = "", None
    if math.isnan(snr_exp) or snr_exp <= 0:
        note = "no expected S/N for this fold"
    else:
        try:
            gs = gain_response_track(meta, track=track, positions=positions, cell_rad=cell_rad,
                                     response_dir=response_dir)
        except Exception as exc:                                   # noqa: BLE001
            gs, note = None, f"expected S/N track failed: {exc}"
        if gs is None:
            note = note or "no gain track (no job spec or beam.json positions)"
        else:
            src = "job track" if track is not None and len(track) else "beam.json positions"
            ec = expected_curves(gs, tstart, tobs, nsub, runs, snr_exp)
            if ec is None:
                note = "gain track integrates to zero"
            else:
                exp_sub, exp_cum = ec
    edges = tstart + np.linspace(0.0, tobs, nsub + 1) / 86400.0
    return dict(
        psr=str(meta.get("psr") or ""), job_id=str(meta.get("job_id") or ""),
        tstart_mjd=float(tstart), tobs_s=float(tobs), nsub=int(nsub), nbin=int(nbin),
        on_pulse=[int(op[0]), int(op[1])], t_edges_mjd=edges,
        t_mid_mjd=0.5 * (edges[:-1] + edges[1:]), snr_sub=snr_sub, snr_cum=snr_cum,
        weights=weights, exp_sub=exp_sub, exp_cum=exp_cum, snr_total=_f(meta.get("snr")),
        snr_expected=snr_exp, runs=runs, track_source=src, note=note,
    )


def compute_combined(main_npz, wings_npz, **kw) -> Dict[str, Any]:
    """S/N vs time across a wings job's whole transit: the main (box) fold's rows and the
    ring-wing fold's rows outside the main window, in time order (:func:`compute` of each
    fold, same ``track`` / ``positions`` keywords). Per-row S/N and expected are each fold's
    own (its on-pulse window, its expected S/N); the cumulative curves are per fold
    (``cum``: box, then ring -- broken across the box window), each ending at that fold's
    S/N and expected S/N. :func:`render_png` draws it."""
    from .combine import ring_rows

    dm = compute(main_npz, **kw)
    dw = compute(wings_npz, **kw)
    e_m = np.asarray(dm["t_edges_mjd"], np.float64)
    e_w = np.asarray(dw["t_edges_mjd"], np.float64)
    lo, hi = float(e_m[0]), float(e_m[-1])
    ring = ring_rows(dw["t_mid_mjd"], lo, hi)
    n_m, n_r = int(dm["nsub"]), int(ring.sum())

    def cat(a, b) -> np.ndarray:
        a = np.full(n_m, np.nan) if a is None else np.asarray(a, np.float64)
        b = np.full(n_r, np.nan) if b is None else np.asarray(b, np.float64)[ring]
        return np.concatenate([a, b])

    row_lo = np.concatenate([e_m[:-1], e_w[:-1][ring]])
    row_hi = np.concatenate([e_m[1:], e_w[1:][ring]])
    src = np.array(["box"] * n_m + ["ring"] * n_r)
    order = np.argsort(0.5 * (row_lo + row_hi), kind="stable")
    has_exp = dm["exp_sub"] is not None or dw["exp_sub"] is not None
    t0 = min(float(dm["tstart_mjd"]), float(dw["tstart_mjd"]))
    t1 = max(hi, float(e_w[-1]))
    lo_s, hi_s = (lo - t0) * 86400.0, (hi - t0) * 86400.0
    runs: List[Tuple[float, float, str]] = []
    off_w = (float(dw["tstart_mjd"]) - t0) * 86400.0
    for a, b, s in dw["runs"]:                    # the wing fold's runs, minus the main window
        for x, y in ((a + off_w, min(b + off_w, lo_s)), (max(a + off_w, hi_s), b + off_w)):
            if y > x:
                runs.append((x, y, s))
    off_m = (float(dm["tstart_mjd"]) - t0) * 86400.0
    runs += [(a + off_m, b + off_m, s) for a, b, s in dm["runs"]]
    runs.sort()
    idx_w = np.flatnonzero(ring)
    seg_w = (np.concatenate([[0], np.cumsum(np.diff(idx_w) > 1)]) if idx_w.size
             else np.zeros(0, int))
    cum = [dict(label="box", color=COL_CUM, x_end_mjd=e_m[1:], snr=dm["snr_cum"],
                exp=dm["exp_cum"], total=dm["snr_total"], expected=dm["snr_expected"],
                seg=np.zeros(n_m, int))]
    if n_r:
        cum.append(dict(label="ring", color=COL_CUM_RING, x_end_mjd=e_w[1:][ring],
                        snr=np.asarray(dw["snr_cum"], np.float64)[ring],
                        exp=None if dw["exp_cum"] is None else np.asarray(dw["exp_cum"])[ring],
                        total=dw["snr_total"], expected=dw["snr_expected"], seg=seg_w))
    notes = [n for n in (dm["note"], dw["note"]) if n]
    return dict(
        psr=dm["psr"], job_id=dm["job_id"], tstart_mjd=t0, tobs_s=(t1 - t0) * 86400.0,
        nsub=n_m + n_r, n_box=n_m, n_ring=n_r, nbin=dm["nbin"], on_pulse=dm["on_pulse"],
        on_pulse_ring=dw["on_pulse"], t_edges_mjd=None, row_lo_mjd=row_lo[order],
        row_hi_mjd=row_hi[order], t_mid_mjd=(0.5 * (row_lo + row_hi))[order],
        src=src[order], snr_sub=cat(dm["snr_sub"], dw["snr_sub"])[order], snr_cum=None,
        exp_sub=cat(dm["exp_sub"], dw["exp_sub"])[order] if has_exp else None, exp_cum=None,
        snr_total=dm["snr_total"], snr_expected=dm["snr_expected"], runs=runs,
        track_source=dm["track_source"] or dw["track_source"],
        note="; ".join(dict.fromkeys(notes)), cum=cum, combined=True)


# ---------------------------------------------------------------------------- figure
def _dt(mjd) -> np.ndarray:
    return np.array([MJD_EPOCH + timedelta(days=float(m)) for m in np.atleast_1d(mjd)])


def render_png(d: Dict[str, Any], *, dpi: int = 100) -> bytes:
    """PNG bytes of the S/N-vs-time figure for :func:`compute`'s or
    :func:`compute_combined`'s dict (matplotlib object API, Agg: no pyplot state, safe in
    the dashboard's threads)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter, date2num
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    from .plot import GRID, INK, INK2, SPINE, SRC_STYLE, ZAP_FACE, ZAP_HATCH

    fig = Figure(figsize=(10.0, 4.4), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.055], hspace=0.06,
                          left=0.065, right=0.85 if d.get("combined") else 0.875,
                          top=0.8, bottom=0.14)
    ax = fig.add_subplot(gs[0])
    st = fig.add_subplot(gs[1], sharex=ax)
    for a in (ax, st):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(SPINE)
            a.spines[s].set_linewidth(0.8)
        a.tick_params(colors=INK2, labelcolor=INK, labelsize=8, width=0.6, length=3)
    ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    combined = bool(d.get("combined"))
    title = ("S/N vs time" + (f" — PSR {d['psr']}" if d.get("psr") else "")
             + ("  ·  box window + ring wings" if combined else ""))
    ax.set_ylabel("S/N", fontsize=9, color=INK)

    t0 = float(d["tstart_mjd"])
    x_mid = _dt(d["t_mid_mjd"])
    t_of = (lambda sec: MJD_EPOCH + timedelta(days=t0 + sec / 86400.0))
    x_lo, x_hi = t_of(0.0), t_of(float(d["tobs_s"]))
    # cumulative curves: one per fold (a combined dict's ``cum``), else this fold's own
    cums = d.get("cum") or [dict(label=None, x_end_mjd=np.asarray(d["t_edges_mjd"])[1:],
                                 snr=d["snr_cum"], exp=d["exp_cum"], total=d.get("snr_total"),
                                 expected=d.get("snr_expected"), seg=None)]

    # source segments: gaps hatched across the panel, the strip below names every run
    for a_s, b_s, src in d["runs"]:
        sty = SRC_STYLE.get(src, SRC_STYLE["box"])
        st.axvspan(t_of(a_s), t_of(b_s), facecolor=sty["face"], edgecolor=sty["edge"],
                   hatch=sty["hatch"], lw=0.0)
        if src == "gap":
            ax.axvspan(t_of(a_s), t_of(b_s), facecolor=ZAP_FACE, edgecolor=ZAP_HATCH,
                       hatch="////", lw=0.0, alpha=0.55, zorder=0.5)
    bounds, last = [], None
    for a_s, _b, src in d["runs"]:
        if src in ("box", "ring"):
            if last is not None and src != last:
                bounds.append(a_s)
            last = src
    for a_s in bounds:
        ax.axvline(t_of(a_s), color=INK, lw=0.9, ls=(0, (5, 2)), zorder=1.5)
    st.set_yticks([])
    st.spines["left"].set_visible(False)

    # log S/N axis (user request 2026-12-06): values <= LOG_FLOOR (noise, incl. negative
    # sub-integrations) sit ON the floor as hollow markers; cumulative curves start at the
    # first sub-integration's end (no 0 point on a log axis)
    ax.set_yscale("log")
    s_sub = np.asarray(d["snr_sub"], np.float64)
    lw = 1.5                                                  # ~2 px at 100 dpi
    fl = LOG_FLOOR
    dash = (0, (4, 2.5))
    if d.get("exp_sub") is not None:
        ax.plot(x_mid, np.maximum(np.asarray(d["exp_sub"], np.float64), fl), color=COL_SUB,
                lw=lw, ls=dash, zorder=2)
    for c in cums:
        x_e = _dt(c["x_end_mjd"])
        col = c.get("color") or COL_CUM
        seg = np.zeros(x_e.size, int) if c.get("seg") is None else np.asarray(c["seg"])
        for g in np.unique(seg):                          # a ring curve: one piece per wing
            k = seg == g
            if c.get("exp") is not None:
                ax.plot(x_e[k], np.maximum(np.asarray(c["exp"], np.float64)[k], fl),
                        color=col, lw=lw, ls=dash, zorder=2,
                        gid=f"exp-cum-{c['label']}" if c.get("label") else None)
            ax.plot(x_e[k], np.maximum(np.asarray(c["snr"], np.float64)[k], fl), color=col,
                    lw=lw, zorder=3, gid=f"cum-{c['label']}" if c.get("label") else None)
    low = ~(s_sub > fl)                                       # <= floor or non-finite-safe
    ax.plot(x_mid, np.where(np.isfinite(s_sub), np.maximum(s_sub, fl), np.nan), color=COL_SUB,
            lw=lw, zorder=3)
    ax.plot(np.asarray(x_mid)[~low], s_sub[~low], ls="none", marker="o", ms=5.5, color=COL_SUB,
            mec="white", mew=0.9, zorder=3.5)
    lo_x = [x for x, b, v in zip(x_mid, low, s_sub) if b and np.isfinite(v)]
    if lo_x:
        ax.plot(lo_x, [fl] * len(lo_x), ls="none", marker="o", ms=5.5, mfc="white",
                mec=COL_SUB, mew=1.2, zorder=3.5, clip_on=False)
    parts = [s_sub]
    for c in cums:
        parts += [np.asarray(c["snr"], np.float64),
                  [_f(c.get("total")), _f(c.get("expected")) if c.get("exp") is not None
                   else math.nan]]
    if d.get("exp_sub") is not None:
        parts.append(np.asarray(d["exp_sub"], np.float64))
    vals = np.concatenate([np.asarray(p, np.float64) for p in parts])
    vals = vals[np.isfinite(vals) & (vals > fl)]
    hi = float(vals.max()) if vals.size else 10.0
    lo = max(fl, float(vals.min())) if vals.size else fl
    lo = fl if lo_x else lo
    ax.set_ylim(lo / 1.25, hi * 1.6)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(3.0, 4.0, 6.0, 7.0, 8.0, 9.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(x_lo, x_hi)
    # direct labels right of each cumulative curve's end: that fold's totals
    lab_kw = dict(fontsize=8, color=INK, ha="left", zorder=6, annotation_clip=False,
                  textcoords="offset points",
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9))
    for c in cums:
        tot = _f(c.get("total"))
        etot = _f(c.get("expected")) if c.get("exp") is not None else math.nan
        pre = f"{c['label']} " if c.get("label") else ""
        x_e = _dt(c["x_end_mjd"])
        if not x_e.size:
            continue
        close = (math.isfinite(tot) and math.isfinite(etot) and tot > 0 and etot > 0
                 and abs(math.log10(tot / etot)) < 0.07 * math.log10(hi * 1.6 / (lo / 1.25)))
        up_tot = not math.isfinite(etot) or tot >= etot
        x_last = float(date2num(x_e[-1]))
        if math.isfinite(tot):
            ax.plot([x_e[-1]], [tot], marker="D", ms=6, color=INK, mec="white", mew=0.8,
                    zorder=5, clip_on=False)
            ax.annotate(f"{pre}fold S/N {tot:.1f}", (x_last, tot),
                        xytext=(7, (4 if up_tot else -4) if close else 0),
                        va=("bottom" if up_tot else "top") if close else "center", **lab_kw)
        if math.isfinite(etot):
            ax.annotate(f"{pre}expected {etot:.1f}", (x_last, etot),
                        xytext=(7, (-4 if up_tot else 4) if close else 0),
                        va=("top" if up_tot else "bottom") if close else "center", **lab_kw)
    if d.get("note"):
        ax.text(0.01, 0.97, d["note"], transform=ax.transAxes, ha="left", va="top",
                fontsize=8, color=INK2,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.9))

    loc = AutoDateLocator(minticks=4, maxticks=9)
    st.xaxis.set_major_locator(loc)
    st.xaxis.set_major_formatter(ConciseDateFormatter(loc))
    ax.tick_params(labelbottom=False)
    st.set_xlabel("UTC", fontsize=9, color=INK)

    handles = [Line2D([], [], color=COL_SUB, lw=lw, marker="o", ms=5.5, mec="white",
                      label="per sub-integration")]
    if any(c.get("label") for c in cums):
        handles += [Line2D([], [], color=c.get("color") or COL_CUM, lw=lw,
                           label=f"cumulative · {c['label']}") for c in cums]
    else:
        handles.append(Line2D([], [], color=COL_CUM, lw=lw, label="cumulative"))
    if d.get("exp_sub") is not None:
        handles += [Line2D([], [], color=INK2, lw=lw, ls=(0, (4, 2.5)),
                           label="expected (dashed)")]
    present = [s for s in ("box", "ring", "gap") if any(r[2] == s for r in d["runs"])]
    handles += [Patch(facecolor=SRC_STYLE[s]["face"], edgecolor=SRC_STYLE[s]["edge"],
                      hatch=SRC_STYLE[s]["hatch"], lw=0.6, label=SRC_STYLE[s]["label"])
                for s in present]
    if bounds:
        handles.append(Line2D([], [], color=INK, lw=0.9, ls=(0, (5, 2)), label="box/ring switch"))
    rows = 1 if len(handles) <= 5 else 2
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0),
              ncol=int(math.ceil(len(handles) / rows)), fontsize=7.5, frameon=False,
              handlelength=2.2, columnspacing=1.1, borderaxespad=0.2, labelcolor=INK)
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=8 + 13 * rows,
                 fontweight="semibold")
    sub_s = d["tobs_s"] / max(1, d["nsub"])
    if combined:
        foot = (f"{d['n_box']} box + {d['n_ring']} ring sub-integrations of ~{sub_s:.0f} s · "
                "each fold's own on-pulse window"
                + (f" · expected from the {d['track_source']}, scaled per fold"
                   if d.get("track_source") else ""))
    else:
        foot = (f"{d['nsub']} sub-integrations of {sub_s:.0f} s · on-pulse window "
                f"bins {d['on_pulse'][0]}+{d['on_pulse'][1]} of {d['nbin']}"
                + (f" · expected from the {d['track_source']}, scaled to the fold's expected S/N"
                   if d.get("track_source") else ""))
    fig.text(0.065, 0.02, foot, fontsize=7.5, color=INK2, ha="left", va="bottom")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    return buf.getvalue()


def render_file(npz_path, out_png, **kw) -> str:
    """Compute + render to ``out_png`` (CLI / dev use)."""
    with open(out_png, "wb") as fh:
        fh.write(render_png(compute(npz_path, **kw)))
    return str(out_png)


if __name__ == "__main__":                                       # pragma: no cover
    import sys
    print(render_file(sys.argv[1], sys.argv[2]))
