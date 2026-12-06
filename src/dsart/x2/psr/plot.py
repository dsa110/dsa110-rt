"""Diagnostic plot of one folded pulsar transit (``fold.npz`` -> ``plot.png``).

Modelled on PulsarX ``psrfold_fil``'s plotX / PRESTO prepfold page: a header
block (source, transit time, catalogue vs best P/DM, measured vs expected S/N,
efficiency, data quality), the integrated profile over two turns, phase-time
(sub-integrations), phase-frequency (channels; all-NaN rows = zapped), S/N vs
trial DM and S/N vs trial period. ``fold.npz`` schema: docs/x2/psrfold/
CONTRACT.md (FOLD writes it, this module only reads it).

Only numpy + matplotlib (Agg, object API -- no pyplot state, safe inside the
dashboard's threads). Every panel degrades to a short note instead of raising
on empty / all-NaN / missing inputs (no detection, all channels zapped, a
truncated transit).

    python -m dsart.x2.psr.plot fold.npz out.png
    python -m dsart.x2.psr.plot --synthetic out_dir/   # dev data (fold.npz + plot.png)

Library: :func:`render` (path -> PNG), :func:`render_fold` (arrays + meta ->
PNG), :func:`combined_png` (a wings job's box fold + ring-wing fold on one page: the
second fold's profile / DM / period curves drawn over the first's in :data:`RING`;
:mod:`dsart.x2.psr.combine`), :func:`render_ppdot` / :func:`render_ppdot_file` (prepfold-style P-Pdot
optimisation figure, ``ppdot.png``), :func:`load_fold`, :func:`synthetic_fold` /
:func:`write_fold_npz`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Style: ink text, recessive grid/spines, one blue for data, single-hue map
# ---------------------------------------------------------------------------

INK = "#191919"
INK2 = "#666666"
INK3 = "#9c9c9c"
GRID = "#ebebeb"
SPINE = "#bdbdbd"
DATA = "#257de0"          # data lines (categorical slot 1)
DATA_DARK = "#0f4a96"     # best-fit marker (same hue, darker step)
RING = "#f47230"          # the ring-wing fold drawn over the box fold (categorical slot 2)
RING_DARK = "#b84a12"     # its best-fit marker (same hue, darker step)
ZAP_FACE = "#e4e4e4"      # zapped / no-data cells
ZAP_HATCH = "#b8b8b8"
# Single-hue sequential ramp (white -> deep blue), monotone in lightness.
RAMP = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e",
        "#08244a"]

MJD_EPOCH = datetime(1858, 11, 17, tzinfo=timezone.utc)
DASH = "–"           # en dash for missing values

# Tap source of each sub-integration (fold.npz ``sub_source``; x2/fu-psr): told apart by
# lightness AND pattern AND a text label, so the strip reads in greyscale.
SRC_STYLE = {
    "box": dict(face="#f4f4f4", edge="#9c9c9c", hatch="", label="box"),
    "ring": dict(face="#6e6e6e", edge="#2b2b2b", hatch="xxx", label="ring (fan)"),
    "mixed": dict(face="#c2c2c2", edge="#4d4d4d", hatch="...", label="box+ring"),
    "gap": dict(face=ZAP_FACE, edge=ZAP_HATCH, hatch="////", label="no data"),
}
KIND_LABEL = {"ring": "ring beam", "mixed": "box + ring", "wings": "box + ring wings"}


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap

    cm = LinearSegmentedColormap.from_list("psr_blue", RAMP, N=256)
    cm.set_bad(ZAP_FACE)
    return cm


# ---------------------------------------------------------------------------
# Loading + small helpers
# ---------------------------------------------------------------------------


def _parse_meta(raw: Any) -> dict:
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    try:
        a = np.asarray(raw)
        v = a.item() if a.size == 1 else a.ravel()[0]
    except Exception:                                      # noqa: BLE001
        v = raw
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    if isinstance(v, Mapping):
        return dict(v)
    try:
        d = json.loads(str(v))
    except (TypeError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def load_fold(path: str) -> tuple[dict, dict]:
    """``(arrays, meta)`` from a fold.npz (no pickle)."""
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: np.asarray(z[k]) for k in z.files}
    meta = _parse_meta(arrays.pop("meta", None))
    return arrays, meta


def _num(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def _arr(arrays: Mapping, key: str, ndim: int) -> np.ndarray:
    """float64 array of exactly ``ndim`` dims, or an empty one."""
    a = arrays.get(key)
    if a is None:
        return np.zeros((0,) * ndim)
    try:
        a = np.asarray(a, dtype=np.float64)
    except (TypeError, ValueError):
        return np.zeros((0,) * ndim)
    if a.ndim != ndim:
        if ndim == 1 and a.size:
            return a.ravel()
        return np.zeros((0,) * ndim)
    return a


def _fmt(v: Any, spec: str = ".2f", unit: str = "") -> str:
    v = _num(v)
    if math.isnan(v):
        return DASH
    return f"{v:{spec}}{unit}"


def mjd_to_utc(mjd: Any) -> Optional[datetime]:
    v = _num(mjd)
    if math.isnan(v) or not (10000.0 < v < 100000.0):
        return None
    return MJD_EPOCH + timedelta(days=v)


def _flag(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y")
    try:
        return bool(int(v))
    except (TypeError, ValueError):
        return False


def _clim(a: np.ndarray) -> tuple[float, float]:
    """Colour limits: the noise floor (median) maps to white, the top
    0.1 % to the darkest step (at least median + 3 robust sigma), so the
    pulse stands out of a pale noise background."""
    f = a[np.isfinite(a)]
    if f.size == 0:
        return 0.0, 1.0
    q25, med, q75, top = np.percentile(f, [25.0, 50.0, 75.0, 99.9])
    rsig = (q75 - q25) / 1.349
    lo, hi = med, max(top, med + 3.0 * rsig)
    if not hi > lo:
        lo, hi = float(f.min()), float(f.max())
        if not hi > lo:
            return lo - 1.0, lo + 1.0
    return float(lo), float(hi)


def _edges(centres: np.ndarray, fallback_width: float = 1.0) -> np.ndarray:
    """Cell edges from (sorted, finite) centres."""
    c = np.asarray(centres, dtype=np.float64)
    if c.size == 0:
        return np.array([0.0, 1.0])
    if c.size == 1:
        h = 0.5 * fallback_width
        return np.array([c[0] - h, c[0] + h])
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid,
                           [c[-1] + (c[-1] - mid[-1])]])


def _style(ax, title: str = "") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SPINE)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=8, width=0.6,
                   length=3)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
    if title:
        ax.set_title(title, loc="left", fontsize=9.5, color=INK, pad=4,
                     fontweight="semibold")


def _grid(ax, axis: str = "both") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def _note(ax, text: str) -> None:
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center",
            fontsize=9, color=INK2)


def _hatch_bg(ax) -> None:
    """No-data cells (masked) show as a light grey background."""
    ax.set_facecolor(ZAP_FACE)


def _hatch_rows(ax, edges: np.ndarray, empty: np.ndarray) -> None:
    """Hatch the all-NaN rows (zapped channels / empty sub-integrations)."""
    i, n = 0, empty.size
    while i < n:
        if not empty[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and empty[j + 1]:
            j += 1
        ax.axhspan(edges[i], edges[j + 1], facecolor=ZAP_FACE,
                   edgecolor=ZAP_HATCH, hatch="////", lw=0.0, zorder=2.5)
        i = j + 1


def _two_turns(a: np.ndarray) -> np.ndarray:
    return np.concatenate([a, a], axis=-1)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------


def _panel_profile(ax, prof: np.ndarray, ring: Optional[np.ndarray] = None) -> None:
    """``ring``: a second profile (the ring-wing fold, already in this fold's phase frame)
    drawn over the first in :data:`RING`."""
    _style(ax, "integrated profile")
    _grid(ax, "y")
    ax.set_xlim(0.0, 2.0)
    ax.axvline(1.0, color=GRID, lw=0.8, zorder=0)
    if prof.size == 0 or not np.isfinite(prof).any():
        _note(ax, "no profile")
        return
    nbin = prof.size
    x = (np.arange(2 * nbin) + 0.5) / nbin
    ax.plot(x, _two_turns(prof), color=DATA, lw=1.1, drawstyle="steps-mid",
            zorder=3, gid="box-profile")
    if ring is not None and ring.size == nbin and np.isfinite(ring).any():
        ax.plot(x, _two_turns(ring), color=RING, lw=1.1, drawstyle="steps-mid",
                zorder=3.2, gid="ring-profile")
    ax.axhline(0.0, color=SPINE, lw=0.6, zorder=1)
    ax.set_ylabel("amplitude (σ)")
    ax.margins(y=0.08)


def _src_labels(sub_source: Any, nsub: int) -> Optional[np.ndarray]:
    """``sub_source`` as a str array of length ``nsub`` (unknown labels -> "box"), or
    None when absent / mismatched (pre-x2/fu-psr folds)."""
    if sub_source is None:
        return None
    try:
        a = np.asarray(sub_source).astype(str).ravel()
    except (TypeError, ValueError):
        return None
    if a.size != nsub:
        return None
    return np.array([s if s in SRC_STYLE else "box" for s in a], dtype=object)


def _src_boundaries(seg_t: Any, seg_src: Any) -> list:
    """``[(t_s, src_before, src_after), ...]``: times (s from the file start) where the
    tap source changes between box and ring (gaps between them are skipped)."""
    try:
        t = np.asarray(seg_t, np.float64).reshape(-1, 2)
        s = [str(x) for x in np.asarray(seg_src).astype(str).ravel()]
    except (TypeError, ValueError):
        return []
    if len(s) != t.shape[0]:
        return []
    out, last = [], None
    for (a, _b), src in zip(t, s):
        if src not in ("box", "ring"):
            continue
        if last is not None and src != last:
            out.append((float(a), last, src))
        last = src
    return out


def _source_strip(ax, ye: np.ndarray, labels: np.ndarray, bounds_y: list) -> None:
    """Thin strip right of the phase-time panel: one cell per sub-integration styled by
    its tap source (:data:`SRC_STYLE`), runs labelled in text; dashed lines across the
    panel at each box / ring change, each side labelled; a legend above the panel."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    st = ax.inset_axes([1.012, 0.0, 0.05, 1.0])
    st.set_xlim(0.0, 1.0)
    st.set_ylim(ax.get_ylim())
    st.set_xticks([])
    st.set_yticks([])
    for sp in st.spines.values():
        sp.set_color(SPINE)
        sp.set_linewidth(0.6)
    span = abs(float(ye[-1] - ye[0])) or 1.0
    n = labels.size
    i = 0
    while i < n:
        j = i
        while j + 1 < n and labels[j + 1] == labels[i]:
            j += 1
        sty = SRC_STYLE[labels[i]]
        st.axhspan(ye[i], ye[j + 1], facecolor=sty["face"], edgecolor=sty["edge"],
                   hatch=sty["hatch"], lw=0.0)
        if abs(ye[j + 1] - ye[i]) >= 0.07 * span:
            st.text(0.5, 0.5 * (ye[i] + ye[j + 1]), labels[i], rotation=90, ha="center",
                    va="center", fontsize=7, color=INK, gid="src-strip-label",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9))
        i = j + 1
    for y, before, after in bounds_y:
        for a in (ax, st):
            a.axhline(y, color=INK, lw=0.9, ls=(0, (5, 2)), zorder=4, gid="src-boundary")
        kw = dict(transform=ax.get_yaxis_transform(), ha="right", fontsize=7, color=INK,
                  zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
        # later times are UP (ylim ascending): the new source above the line
        ax.text(0.985, y, f"{after} ↑", va="bottom", gid="src-boundary-label", **kw)
        ax.text(0.985, y, f"{before} ↓", va="top", gid="src-boundary-label", **kw)
    present = [s for s in ("box", "ring", "mixed", "gap") if s in set(labels.tolist())]
    handles = [Patch(facecolor=SRC_STYLE[s]["face"], edgecolor=SRC_STYLE[s]["edge"],
                     hatch=SRC_STYLE[s]["hatch"], lw=0.6, label=SRC_STYLE[s]["label"])
               for s in present]
    if bounds_y:
        handles.append(Line2D([], [], color=INK, lw=0.9, ls=(0, (5, 2)),
                              label="switch"))
    leg = ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.065, 1.0),
                    ncol=len(handles), fontsize=7, frameon=False, handlelength=1.6,
                    handleheight=1.0, columnspacing=0.9, borderaxespad=0.15)
    leg.set_gid("src-legend")


def _panel_phase_time(ax, pt: np.ndarray, sub_mjd: np.ndarray,
                      mjd_transit: float, tobs_s: float, cmap, *,
                      sub_source: Any = None, seg_t: Any = None, seg_src: Any = None,
                      tstart_mjd: float = math.nan, kind: Optional[str] = None) -> None:
    _style(ax, "phase – time")
    _hatch_bg(ax)
    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel("pulse phase (turns)")
    if pt.ndim != 2 or pt.size == 0:
        _note(ax, "no sub-integrations")
        return
    nsub, nbin = pt.shape
    labels = _src_labels(sub_source, nsub)
    t0 = mjd_transit
    ylabel = "minutes from transit"
    if math.isnan(t0):
        t0 = float(sub_mjd[0]) if sub_mjd.size else math.nan
        ylabel = "minutes from start"
    if sub_mjd.size == nsub and np.isfinite(sub_mjd).all() and not math.isnan(t0):
        y = (sub_mjd - t0) * 1440.0
        order = np.argsort(y)
        y, pt = y[order], pt[order]
        if labels is not None:
            labels = labels[order]
        sub_w = (tobs_s / 60.0 / nsub) if tobs_s > 0 else 1.0
        ye = _edges(y, sub_w)
        t_file0 = tstart_mjd if not math.isnan(tstart_mjd) else float(sub_mjd.min()) - 0.5 * (
            sub_w / 1440.0)

        def y_of(t_s: float) -> float:
            return (t_file0 + t_s / 86400.0 - t0) * 1440.0
    else:
        ye = np.arange(nsub + 1, dtype=np.float64)
        ylabel = "sub-integration"

        def y_of(t_s: float) -> float:
            return t_s / (tobs_s / nsub) if tobs_s > 0 else math.nan
    xe = np.arange(2 * nbin + 1, dtype=np.float64) / nbin
    z = np.ma.masked_invalid(_two_turns(pt))
    if z.mask.all():
        _hatch_rows(ax, ye, np.ones(nsub, dtype=bool))
        _note(ax, "all sub-integrations empty")
        ax.set_ylim(ye[0], ye[-1])
        ax.set_ylabel(ylabel)
        return
    lo, hi = _clim(z.filled(np.nan))
    ax.pcolormesh(xe, ye, z, cmap=cmap, vmin=lo, vmax=hi, shading="flat",
                  rasterized=True, zorder=2)
    _hatch_rows(ax, ye, ~np.isfinite(pt).any(axis=1))
    ax.set_ylim(ye[0], ye[-1])
    ax.set_ylabel(ylabel)
    has_ring = labels is not None and bool(np.isin(labels, ("ring", "mixed")).any())
    if has_ring:
        bounds = [(y_of(t), b, a) for t, b, a in _src_boundaries(seg_t, seg_src)]
        lo_y, hi_y = sorted((float(ye[0]), float(ye[-1])))
        bounds = [b for b in bounds if math.isfinite(b[0]) and lo_y < b[0] < hi_y]
        _source_strip(ax, ye, labels, bounds)
    else:
        # a box job: as before x2/fu-psr plus an unobtrusive tag naming the beam
        tag = "box beam" if kind in (None, "", "box") else KIND_LABEL.get(str(kind), str(kind))
        ax.text(1.0, 1.01, tag, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7, color=INK3, gid="src-tag")


def _panel_phase_freq(ax, pf: np.ndarray, freqs: np.ndarray, cmap,
                      name: str = "phase – frequency") -> int:
    """Returns the number of zapped (all-NaN) channels."""
    _hatch_bg(ax)
    ax.set_xlim(0.0, 2.0)
    ax.set_xlabel("pulse phase (turns)")
    if pf.ndim != 2 or pf.size == 0:
        _style(ax, name)
        _note(ax, "no channel data")
        return 0
    nchan, nbin = pf.shape
    zapped_rows = ~np.isfinite(pf).any(axis=1)
    nzap = int(zapped_rows.sum())
    _style(ax, f"{name}   ({nzap}/{nchan} channels zapped)" if nzap else name)
    if freqs.size == nchan and np.isfinite(freqs).all():
        order = np.argsort(freqs)
        f, pf = freqs[order], pf[order]
        df = float(np.median(np.abs(np.diff(f)))) if nchan > 1 else 1.0
        ye = _edges(f, df)
        ylabel = "frequency (MHz)"
    else:
        ye = np.arange(nchan + 1, dtype=np.float64)
        ylabel = "channel"
    ax.set_ylim(ye[0], ye[-1])
    ax.set_ylabel(ylabel)
    if nzap == nchan:
        _hatch_rows(ax, ye, np.ones(nchan, dtype=bool))
        ax.text(0.5, 0.5, "all channels zapped", transform=ax.transAxes,
                ha="center", va="center", fontsize=9, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=3),
                zorder=5)
        return nzap
    xe = np.arange(2 * nbin + 1, dtype=np.float64) / nbin
    z = np.ma.masked_invalid(_two_turns(pf))
    lo, hi = _clim(z.filled(np.nan))
    ax.pcolormesh(xe, ye, z, cmap=cmap, vmin=lo, vmax=hi, shading="flat",
                  rasterized=True, zorder=2)
    _hatch_rows(ax, ye, ~np.isfinite(pf).any(axis=1))
    return nzap


def _ref_lines(ax, best: float, cat: float) -> None:
    """Solid line at the best trial, dashed at the catalogue value; the two
    labels sit on opposite sides so they never overprint."""
    lo, hi = sorted(ax.get_xlim())
    cat_left = (not math.isnan(best)) and (not math.isnan(cat)) and cat <= best
    for x, label, is_best in ((cat, "catalogue", False), (best, "best", True)):
        if math.isnan(x) or not (lo <= x <= hi):
            continue
        if is_best:
            ax.axvline(x, color=DATA_DARK, lw=0.9, zorder=2)
            left = not cat_left and not math.isnan(cat) and cat > best
        else:
            ax.axvline(x, color=INK3, lw=0.9, ls=(0, (3, 2)), zorder=2)
            left = cat_left
        ax.annotate(label, (x, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(-3 if left else 3, -1), textcoords="offset points",
                    ha="right" if left else "left", va="top", fontsize=7.5,
                    color=INK2)


def _curve(ax, x: np.ndarray, y: np.ndarray, *, color: str = DATA,
           dark: str = DATA_DARK, gid: Optional[str] = None, union: bool = False) -> bool:
    """S/N vs trial: line, small markers, the peak marked. ``union``: widen the current
    x limits to also cover this curve (an overlay) instead of setting them."""
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return False
    o = np.argsort(x[ok])
    xs, ys = x[ok][o], y[ok][o]
    ax.plot(xs, ys, color=color, lw=1.1, zorder=3, gid=gid)
    if xs.size <= 80:
        ax.plot(xs, ys, ls="none", marker="o", ms=2.6, color=color, zorder=3)
    k = int(np.argmax(ys))
    ax.plot([xs[k]], [ys[k]], ls="none", marker="o", ms=5.5,
            mfc=dark, mec="white", mew=1.0, zorder=4)
    pad = 0.02 * (xs[-1] - xs[0]) if xs[-1] > xs[0] else 0.5
    lo, hi = xs[0] - pad, xs[-1] + pad
    if union:
        a, b = ax.get_xlim()
        lo, hi = min(lo, a), max(hi, b)
    ax.set_xlim(lo, hi)
    return True


def _panel_dm(ax, dm: np.ndarray, snr: np.ndarray, best_dm: float,
              dm_cat: float, ring: Optional[tuple] = None) -> None:
    """``ring``: ``(dm_trials, snr)`` of the ring-wing fold, drawn over in :data:`RING`."""
    _style(ax, "S/N vs DM")
    _grid(ax)
    ax.set_xlabel("DM (pc cm$^{-3}$)")
    ax.set_ylabel("S/N")
    if dm.size == 0 or dm.size != snr.size or not _curve(ax, dm, snr, gid="box-dm"):
        _note(ax, "no DM trials")
        return
    if ring is not None and ring[0].size and ring[0].size == ring[1].size:
        _curve(ax, ring[0], ring[1], color=RING, dark=RING_DARK, gid="ring-dm", union=True)
    _ref_lines(ax, best_dm, dm_cat)


def _panel_period(ax, p: np.ndarray, snr: np.ndarray, best_p: float,
                  p_cat: float, ring: Optional[tuple] = None) -> None:
    """``ring``: ``(p_trials_s, snr)`` of the ring-wing fold, drawn over in :data:`RING`
    on the same offset axis."""
    _style(ax, "S/N vs period")
    _grid(ax)
    ax.set_ylabel("S/N")
    if p.size == 0 or p.size != snr.size or not np.isfinite(p).any():
        ax.set_xlabel("period offset")
        _note(ax, "no period trials")
        return
    pf = p[np.isfinite(p)]
    if not math.isnan(best_p) and pf.min() <= best_p <= pf.max():
        ref, ref_name = best_p, "best"
    else:
        ref, ref_name = float(np.median(pf)), "grid centre"
    span = float(pf.max() - pf.min())
    if span >= 1e-6 or span == 0.0:
        scale, unit = 1e6, "µs"
    else:
        scale, unit = 1e9, "ns"
    ax.set_xlabel(f"P − {ref * 1e3:.6f} ms ({ref_name}) [{unit}]")
    if not _curve(ax, (p - ref) * scale, snr, gid="box-period"):
        _note(ax, "no period trials")
        return
    if ring is not None and ring[0].size and ring[0].size == ring[1].size:
        _curve(ax, (ring[0] - ref) * scale, ring[1], color=RING, dark=RING_DARK,
               gid="ring-period", union=True)
    _ref_lines(ax, (best_p - ref) * scale, (p_cat - ref) * scale)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------


def _header(ax, meta: Mapping, nzap: int, shapes: Mapping[str, int]) -> None:
    ax.set_axis_off()
    snr = _num(meta.get("snr"))
    exp = _num(meta.get("snr_expected"))
    eff = _num(meta.get("efficiency"))
    if math.isnan(eff) and not math.isnan(snr) and exp > 0:
        eff = snr / exp
    p_cat, p_best = _num(meta.get("p0_cat")), _num(meta.get("best_p"))
    tobs = _num(meta.get("tobs_s"))
    utc = mjd_to_utc(meta.get("mjd_transit"))
    nbin = meta.get("nbin", shapes.get("nbin"))
    nsub = meta.get("nsub", shapes.get("nsub"))
    nchan = meta.get("nchan", shapes.get("nchan"))
    flags = [n for k, n in (("binary", "binary"), ("low_dm", "low DM"))
             if _flag(meta.get(k))]
    kind = str(meta.get("kind") or "box")
    if kind in KIND_LABEL:
        flags.insert(0, KIND_LABEL[kind])

    def ms(v, spec):
        return _fmt(v * 1e3 if not math.isnan(v) else v, spec, " ms")

    w_eff = _num(meta.get("w_eff_ms"))
    w_key, w_row = "W50", _fmt(meta.get("w50_ms"), ".2f", " ms")
    if not math.isnan(w_eff):
        # catalogue W50 / the effective width the expected S/N used (measured | model)
        src = {"measured": "meas"}.get(str(meta.get("width_source") or ""),
                                       str(meta.get("width_source") or ""))
        w_key = "W50 / W_eff"
        w_row = f"{_fmt(meta.get('w50_ms'), '.2f')} / {w_eff:.1f} ms" + (f" ({src})" if src else "")
    col_a = [
        ("transit (UTC)", utc.strftime("%Y-%m-%d %H:%M:%S") if utc else DASH),
        ("transit MJD", _fmt(meta.get("mjd_transit"), ".5f")),
        ("pointing dec", _fmt(meta.get("dec_pointing"), "+.2f", "°")),
        ("S1400", _fmt(meta.get("s1400_mjy"), ".2f", " mJy")),
        (w_key, w_row),
        ("flags", ", ".join(flags) if flags else "none"),
    ]
    col_b = [
        ("P0 catalogue", ms(p_cat, ".6f")),
        ("P best (topo)", ms(p_best, ".6f")),
        ("DM catalogue", _fmt(meta.get("dm_cat"), ".2f")),
        ("DM best", _fmt(meta.get("best_dm"), ".2f")),
        ("t_obs", (_fmt(tobs, ".0f", " s") + f"  ({tobs / 60:.1f} min)")
         if not math.isnan(tobs) else DASH),
        ("nbin / nsub / nchan", f"{nbin if nbin is not None else DASH} / "
                                f"{nsub if nsub is not None else DASH} / "
                                f"{nchan if nchan is not None else DASH}"),
        ("valid fraction", _fmt(meta.get("valid_frac"), ".3f")
         + (f"   ({nzap} ch zapped)" if nzap else "")),
    ]
    y0, dy = 0.98, 0.135
    for x_k, x_v, col in ((0.0, 0.17, col_a), (0.37, 0.56, col_b)):
        for i, (k, v) in enumerate(col):
            y = y0 - i * dy
            ax.text(x_k, y, k, transform=ax.transAxes, ha="left", va="top",
                    fontsize=8.5, color=INK2)
            ax.text(x_v, y, v, transform=ax.transAxes, ha="left", va="top",
                    fontsize=8.5, color=INK)
    # Hero: measured S/N, then expected + efficiency. A non-detection (fold.detection:
    # S/N below detect_snr_min) says so, and its efficiency is the upper limit.
    xh = 0.80
    nd = meta.get("detected") is False
    eff_txt = _fmt(eff, ".2f")
    if nd:
        up = _num(meta.get("efficiency_upper"))
        eff_txt = f"< {up:.2f}" if not math.isnan(up) else DASH
    snr_label = str(meta.get("snr_label") or "S/N")
    ax.text(xh, y0, (f"{snr_label}  ·  not detected (< {_fmt(meta.get('detect_snr_min'), 'g')})"
                     if nd else snr_label), transform=ax.transAxes, ha="left", va="top",
            fontsize=8.5, color=INK2, gid="snr-label")
    ax.text(xh, y0 - 0.12, _fmt(snr, ".1f") if not math.isnan(snr)
            else "no detection", transform=ax.transAxes, ha="left", va="top",
            fontsize=24 if not math.isnan(snr) else 14, color=INK,
            fontweight="semibold")
    ax.text(xh, y0 - 0.48, "expected", transform=ax.transAxes, ha="left",
            va="top", fontsize=8.5, color=INK2)
    ax.text(xh + 0.085, y0 - 0.48, _fmt(exp, ".1f"), transform=ax.transAxes,
            ha="left", va="top", fontsize=8.5, color=INK)
    ax.text(xh, y0 - 0.615, "efficiency", transform=ax.transAxes, ha="left",
            va="top", fontsize=8.5, color=INK2)
    ax.text(xh + 0.085, y0 - 0.615, eff_txt, transform=ax.transAxes,
            ha="left", va="top", fontsize=8.5, color=INK, gid="eff-value")
    # ring / mixed jobs: measured (expected) S/N per tap source; time per source in col A
    srcs = meta.get("sources") if isinstance(meta.get("sources"), Mapping) else {}
    if kind in KIND_LABEL and srcs:
        names = [n_ for n_ in ("box", "ring") if isinstance(srcs.get(n_), Mapping)]
        for i, name in enumerate(names):
            s_ = srcs[name]
            ax.text(xh, y0 - 0.75 - 0.135 * i, f"{name} S/N", transform=ax.transAxes,
                    ha="left", va="top", fontsize=8.5, color=INK2, gid="src-snr-label")
            ax.text(xh + 0.085, y0 - 0.75 - 0.135 * i,
                    f"{_fmt(s_.get('snr'), '.1f')} (exp {_fmt(s_.get('snr_expected'), '.1f')})",
                    transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=INK)
        mins = [_num(srcs[n_].get("duration_s")) / 60.0 for n_ in names]
        y = y0 - 6 * dy
        ax.text(0.0, y, "t " + " / ".join(names), transform=ax.transAxes, ha="left", va="top",
                fontsize=8.5, color=INK2, gid="src-time-label")
        ax.text(0.17, y, " / ".join(_fmt(m_, ".1f") for m_ in mins) + " min",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=INK)


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------


def render_fold(arrays: Mapping[str, Any], meta: Mapping[str, Any],
                out_png: str, *, dpi: int = 100) -> str:
    """Render one fold to ``out_png`` (written atomically). Returns the path."""
    fig = figure_fold(arrays, meta, dpi=dpi)
    out_png = os.fspath(out_png)
    d = os.path.dirname(os.path.abspath(out_png))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".plot-", suffix=".png", dir=d)
    os.close(fd)
    try:
        fig.savefig(tmp, format="png", dpi=dpi, facecolor="white")
        os.chmod(tmp, 0o644)
        os.replace(tmp, out_png)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return out_png


def figure_fold(arrays: Mapping[str, Any], meta: Mapping[str, Any], *, dpi: int = 100):
    """The fold page as a matplotlib ``Figure`` (Agg canvas attached; nothing written)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    meta = dict(meta or {})
    prof = _arr(arrays, "profile", 1)
    pt = _arr(arrays, "phase_time", 2)
    pf = _arr(arrays, "phase_freq", 2)
    sub_mjd = _arr(arrays, "sub_mjd", 1)
    freqs = _arr(arrays, "freqs_mhz", 1)
    dm, dm_snr = _arr(arrays, "dm_trials", 1), _arr(arrays, "dm_snr", 1)
    p, p_snr = _arr(arrays, "p_trials_s", 1), _arr(arrays, "p_snr", 1)
    shapes = {"nbin": prof.size or (pt.shape[1] if pt.size else None),
              "nsub": pt.shape[0] if pt.size else None,
              "nchan": pf.shape[0] if pf.size else None}

    cmap = _cmap()
    fig = Figure(figsize=(14.0, 9.0), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 3, left=0.055, right=0.985, top=0.905,
                          bottom=0.065, width_ratios=[1.0, 1.0, 0.9],
                          height_ratios=[1.0, 2.6], wspace=0.26, hspace=0.12)
    ax_prof = fig.add_subplot(gs[0, 0])
    ax_pt = fig.add_subplot(gs[1, 0], sharex=ax_prof)
    ax_hdr = fig.add_subplot(gs[0, 1:])
    ax_pf = fig.add_subplot(gs[1, 1])
    right = gs[1, 2].subgridspec(2, 1, hspace=0.42)
    ax_dm = fig.add_subplot(right[0])
    ax_p = fig.add_subplot(right[1])

    mjd_t = _num(meta.get("mjd_transit"))
    prof_r = _arr(arrays, "profile_ring", 1)
    overlay = prof_r.size > 0 or "dm_snr_ring" in arrays or "p_snr_ring" in arrays
    _panel_profile(ax_prof, prof, ring=prof_r if prof_r.size else None)
    ax_prof.tick_params(labelbottom=False)
    _panel_phase_time(ax_pt, pt, sub_mjd, mjd_t, _num(meta.get("tobs_s")),
                      cmap, sub_source=arrays.get("sub_source"), seg_t=arrays.get("seg_t"),
                      seg_src=arrays.get("seg_src"), tstart_mjd=_num(meta.get("tstart_mjd")),
                      kind=meta.get("kind"))
    nzap = _panel_phase_freq(ax_pf, pf, freqs, cmap,
                             name="phase – frequency (box + ring)" if overlay
                             else "phase – frequency")
    ring_dm = ((_arr(arrays, "dm_trials_ring", 1), _arr(arrays, "dm_snr_ring", 1))
               if overlay else None)
    ring_p = ((_arr(arrays, "p_trials_s_ring", 1), _arr(arrays, "p_snr_ring", 1))
              if overlay else None)
    _panel_dm(ax_dm, dm, dm_snr, _num(meta.get("best_dm")),
              _num(meta.get("dm_cat")), ring=ring_dm)
    _panel_period(ax_p, p, p_snr, _num(meta.get("best_p")),
                  _num(meta.get("p0_cat")), ring=ring_p)
    _header(ax_hdr, meta, nzap, shapes)
    if overlay:
        from matplotlib.lines import Line2D
        leg = fig.legend(handles=[Line2D([], [], color=DATA, lw=1.6, label="box (main window)"),
                                  Line2D([], [], color=RING, lw=1.6, label="ring wings")],
                         loc="upper right", bbox_to_anchor=(0.985, 0.985), ncol=2, fontsize=8.5,
                         frameon=False, handlelength=2.0, columnspacing=1.2, labelcolor=INK)
        leg.set_gid("overlay-legend")
        if meta.get("combine_note"):
            fig.text(0.985, 0.94, str(meta["combine_note"]), ha="right", va="center",
                     fontsize=8, color=INK2)

    psr = str(meta.get("psr") or "unknown pulsar")
    fig.text(0.055, 0.965, f"PSR {psr}", ha="left", va="center",
             fontsize=15, color=INK, fontweight="semibold")
    sub = str(meta.get("job_id") or "")
    if overlay:
        sub += "  ·  box window and ring wings on the same axes"
    fig.text(0.055 + 0.0105 * (len(psr) + 5), 0.964, sub, ha="left",
             va="center", fontsize=9, color=INK2)
    fig.text(0.985, 0.012,
             "dsart.x2.psr.plot · 2x search pulsar beam · rendered "
             + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
             ha="right", va="bottom", fontsize=7, color=INK3)
    return fig


def render(npz_path: str, out_png: str, *, dpi: int = 100) -> str:
    """fold.npz -> PNG. Returns ``out_png``."""
    arrays, meta = load_fold(npz_path)
    return render_fold(arrays, meta, out_png, dpi=dpi)


def combined_png(main_npz: str, wings_npz: str, *, dpi: int = 100) -> bytes:
    """PNG bytes of a wings job's box fold and ring-wing fold on one page
    (:func:`dsart.x2.psr.combine.combine_folds`)."""
    import io

    from .combine import combine_folds

    arrays, meta = combine_folds(*load_fold(main_npz), *load_fold(wings_npz))
    fig = figure_fold(arrays, meta, dpi=dpi)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    return buf.getvalue()


def _save(fig, out_png: str, dpi: int) -> str:
    out_png = os.fspath(out_png)
    d = os.path.dirname(os.path.abspath(out_png))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".plot-", suffix=".png", dir=d)
    os.close(fd)
    try:
        fig.savefig(tmp, format="png", dpi=dpi, facecolor="white")
        os.chmod(tmp, 0o644)
        os.replace(tmp, out_png)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return out_png


def _pow10_scale(span: float) -> tuple[float, int]:
    """``(scale, exponent)`` so ``value * scale`` is O(1-100) (exponent multiple of 3)."""
    if not span > 0 or not math.isfinite(span):
        return 1.0, 0
    e = int(math.floor(math.log10(span) / 3.0) * 3)
    return 10.0 ** -e, e


def render_ppdot(arrays: Mapping[str, Any], meta: Mapping[str, Any], out_png: str, *,
                 dpi: int = 100) -> Optional[str]:
    """prepfold-style P-Pdot optimisation figure -> ``out_png``: S/N over the
    (P, Pdot) grid relative to the ephemeris (dashed cross-hair), the best trial
    (ring), and slices through it (S/N vs P at the best Pdot above, S/N vs Pdot
    at the best P right). Returns None (writes nothing) when the fold has no
    P-Pdot grid (folds before 2026-12-05)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    meta = dict(meta or {})
    p = _arr(arrays, "p_trials_s", 1)
    pd = _arr(arrays, "pd_trials", 1)
    z = _arr(arrays, "ppdot_snr", 2)
    if p.size < 2 or pd.size < 2 or z.shape != (pd.size, p.size) or not np.isfinite(z).any():
        return None
    p_eph = _num(meta.get("p_topo_ephem"))
    pd_eph = _num(meta.get("pdot_topo_ephem"))
    p_eph = float(np.median(p)) if math.isnan(p_eph) else p_eph
    pd_eph = float(np.median(pd)) if math.isnan(pd_eph) else pd_eph
    # axes relative to the ephemeris, sorted ascending (P = 1/(f + df) runs backwards)
    ox, oy = np.argsort(p), np.argsort(pd)
    zz = np.where(np.isfinite(z), z, np.nan)[np.ix_(oy, ox)]
    span_p = float(np.ptp(p))
    xs_scale, unit_p = (1e6, "µs") if span_p >= 1e-6 or span_p == 0.0 else (1e9, "ns")
    xs = (p[ox] - p_eph) * xs_scale
    ys_scale, ey = _pow10_scale(float(np.max(np.abs(pd - pd_eph))))
    ys = (pd[oy] - pd_eph) * ys_scale
    jb, ib = np.unravel_index(int(np.nanargmax(zz)), zz.shape)
    peak = float(zz[jb, ib])

    fig = Figure(figsize=(9.6, 8.2), dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 3, left=0.105, right=0.93, top=0.81, bottom=0.08,
                          width_ratios=[1.0, 0.30, 0.035], height_ratios=[0.30, 1.0],
                          wspace=0.06, hspace=0.06)
    ax = fig.add_subplot(gs[1, 0])
    ax_t = fig.add_subplot(gs[0, 0], sharex=ax)
    ax_r = fig.add_subplot(gs[1, 1], sharey=ax)
    cax = fig.add_subplot(gs[1, 2])

    _style(ax)
    lo = float(np.nanmin(zz))
    mesh = ax.pcolormesh(_edges(xs), _edges(ys), zz, cmap=_cmap(), vmin=lo,
                         vmax=peak if peak > lo else lo + 1.0, shading="flat",
                         rasterized=True)
    if peak > 0 and np.isfinite(zz).all():
        levels = [f * peak for f in (0.5, 0.75, 0.9) if f * peak > lo]
        if levels:
            cs = ax.contour(xs, ys, zz, levels=levels, colors="white", linewidths=0.8)
            ax.clabel(cs, fmt={lv: f"{int(round(100 * lv / peak))}%" for lv in levels},
                      fontsize=7, inline=True)
    ax.axvline(0.0, color=INK3, lw=0.9, ls=(0, (3, 2)), zorder=3)
    ax.axhline(0.0, color=INK3, lw=0.9, ls=(0, (3, 2)), zorder=3)
    ax.plot([xs[ib]], [ys[jb]], ls="none", marker="o", ms=9, mfc="none",
            mec=DATA_DARK, mew=2.0, zorder=4)
    ax.annotate("ephemeris", (0.0, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -2),
                textcoords="offset points", ha="left", va="top", fontsize=7.5, color=INK2)
    ax.set_xlabel(f"P − P$_{{eph}}$ (topocentric) [{unit_p}]")
    ylab = r"$\dot{P}$ − $\dot{P}_{eph}$ [s/s]" if ey == 0 else \
        rf"$\dot{{P}}$ − $\dot{{P}}_{{eph}}$ [10$^{{{ey}}}$ s/s]"
    ax.set_ylabel(ylab)
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("S/N", color=INK, fontsize=9)
    cb.ax.tick_params(labelsize=8, colors=INK2, labelcolor=INK)
    cb.outline.set_edgecolor(SPINE)

    # slices through the best trial
    _style(ax_t, "")
    _grid(ax_t, "y")
    ax_t.plot(xs, zz[jb], color=DATA, lw=1.1)
    ax_t.plot([xs[ib]], [zz[jb, ib]], ls="none", marker="o", ms=5, mfc=DATA_DARK, mec="white")
    ax_t.axvline(0.0, color=INK3, lw=0.9, ls=(0, (3, 2)))
    ax_t.set_ylabel("S/N")
    ax_t.tick_params(labelbottom=False)
    ax_t.text(0.0, 1.04, r"S/N vs P at the best $\dot{P}$", transform=ax_t.transAxes,
              fontsize=8.5, color=INK2, ha="left", va="bottom")
    _style(ax_r, "")
    _grid(ax_r, "x")
    ax_r.plot(zz[:, ib], ys, color=DATA, lw=1.1)
    ax_r.plot([zz[jb, ib]], [ys[jb]], ls="none", marker="o", ms=5, mfc=DATA_DARK, mec="white")
    ax_r.axhline(0.0, color=INK3, lw=0.9, ls=(0, (3, 2)))
    ax_r.set_xlabel("S/N")
    ax_r.tick_params(labelleft=False)
    ax_r.text(0.0, 1.01, r"S/N vs $\dot{P}$" + "\nat the best P", transform=ax_r.transAxes,
              fontsize=8.5, color=INK2, ha="left", va="bottom")
    ax.set_xlim(_edges(xs)[0], _edges(xs)[-1])
    ax.set_ylim(_edges(ys)[0], _edges(ys)[-1])

    psr = str(meta.get("psr") or "unknown pulsar")
    fig.text(0.105, 0.955, f"PSR {psr} — P–Ṗ optimisation", ha="left", va="center",
             fontsize=14, color=INK, fontweight="semibold")
    best_p = float(p[ox][ib])
    best_pd = float(pd[oy][jb]) + 0.0                       # (+ 0.0: never print "-0")
    fig.text(0.105, 0.915, f"{meta.get('job_id') or ''}    best: P {best_p * 1e3:.9f} ms, "
             f"Ṗ {best_pd:+.3e}, S/N {peak:.1f}", ha="left", va="center", fontsize=9,
             color=INK)
    fig.text(0.105, 0.89, f"ephemeris (topocentric, apparent): P {p_eph * 1e3:.9f} ms, "
             f"Ṗ {pd_eph + 0.0:+.3e}", ha="left", va="center", fontsize=8.5, color=INK2)
    fig.text(0.105, 0.865, "grid: ±1 turn of linear and of quadratic phase drift over the "
             "observation; contours at 50 / 75 / 90 % of the peak S/N",
             ha="left", va="center", fontsize=8, color=INK3)
    fig.text(0.93, 0.012, "dsart.x2.psr.plot · rendered "
             + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
             ha="right", va="bottom", fontsize=7, color=INK3)
    return _save(fig, out_png, dpi)


def render_ppdot_file(npz_path: str, out_png: str, *, dpi: int = 100) -> Optional[str]:
    """fold.npz -> P-Pdot PNG, or None when the fold has no P-Pdot grid."""
    arrays, meta = load_fold(npz_path)
    return render_ppdot(arrays, meta, out_png, dpi=dpi)


# ---------------------------------------------------------------------------
# Synthetic folds (dev / tests only)
# ---------------------------------------------------------------------------


def synthetic_fold(*, psr: str = "B1933+16", job_id: Optional[str] = None,
                   mjd_transit: float = 61378.94042, p0: float = 0.358738,
                   dm: float = 158.52, snr: float = 45.0,
                   snr_expected: float = 70.0, nbin: int = 128, nsub: int = 32,
                   nchan: int = 64, tobs_s: float = 840.0,
                   zap: tuple = (5, 6, 7, 30, 31), detect: bool = True,
                   seed: int = 0) -> tuple[dict, dict]:
    """A plausible fold (arrays, meta) following the CONTRACT.md schema.

    ``detect=False`` gives pure noise and a NaN S/N (a non-detection).
    """
    rng = np.random.default_rng(seed)
    f32 = np.float32
    phase = (np.arange(nbin) + 0.5) / nbin
    w = 0.012
    shape = np.exp(-0.5 * ((phase - 0.3) / w) ** 2)
    shape += 0.35 * np.exp(-0.5 * ((phase - 0.33) / (0.6 * w)) ** 2)
    amp = 1.0 if detect else 0.0
    t_rel = (np.arange(nsub) + 0.5) / nsub - 0.5          # -0.5 .. 0.5
    beam = np.exp(-0.5 * (t_rel / 0.3) ** 2)               # drift through beam
    pt = rng.standard_normal((nsub, nbin)) + amp * 2.5 * beam[:, None] * shape
    freqs = 1498.5 - 2.9297 * np.arange(nchan)
    spec = (freqs / 1400.0) ** -1.6
    pf = rng.standard_normal((nchan, nbin)) + amp * 1.6 * spec[:, None] * shape
    zapped = sorted({int(z) for z in zap if 0 <= int(z) < nchan})
    pf[zapped, :] = np.nan
    prof = pt.mean(axis=0)
    off = np.abs(phase - 0.3) > 0.1
    prof = (prof - np.median(prof[off])) / (np.std(prof[off]) or 1.0)
    sub_mjd = mjd_transit + t_rel * tobs_s / 86400.0
    dm_trials = dm + np.linspace(-6.0, 6.0, 61)
    p_trials = p0 + np.linspace(-2.0e-6, 2.0e-6, 61)
    if detect:
        dm_snr = snr / np.sqrt(1.0 + ((dm_trials - dm - 0.2) / 1.2) ** 2)
        p_snr = snr / np.sqrt(1.0 + ((p_trials - p0 - 1.5e-7) / 4e-7) ** 2)
        best_dm, best_p, s = dm + 0.2, p0 + 1.5e-7, snr
    else:
        dm_snr = np.zeros_like(dm_trials)
        p_snr = np.zeros_like(p_trials)
        best_dm, best_p, s = math.nan, math.nan, math.nan
    dm_snr = dm_snr + rng.normal(0.0, 0.6, dm_trials.size) + (0 if detect else 3)
    p_snr = p_snr + rng.normal(0.0, 0.6, p_trials.size) + (0 if detect else 3)
    pd_trials = np.linspace(-2.0e-6, 2.0e-6, 41)           # topocentric Pdot grid (s/s)
    if detect:
        ppdot = snr / np.sqrt(1.0 + ((p_trials[None, :] - best_p) / 4e-7) ** 2
                              + ((pd_trials[:, None] - 1.0e-7) / 3e-7) ** 2)
    else:
        ppdot = np.zeros((pd_trials.size, p_trials.size))
    ppdot = ppdot + rng.normal(0.0, 0.6, ppdot.shape) + (0 if detect else 3)
    if job_id is None:
        utc = mjd_to_utc(mjd_transit)
        job_id = f"{psr}_{utc:%Y%m%dT%H%M%S}" if utc else f"{psr}_synthetic"
    meta = {
        "psr": psr, "job_id": job_id, "mjd_transit": mjd_transit,
        "dm_cat": dm, "p0_cat": p0, "best_dm": best_dm, "best_p": best_p,
        "snr": s, "snr_expected": snr_expected,
        "efficiency": (s / snr_expected) if detect else math.nan,
        "nbin": nbin, "nsub": nsub, "nchan": nchan, "tobs_s": tobs_s,
        "valid_frac": 1.0 - len(zapped) / max(nchan, 1), "s1400_mjy": 42.0,
        "w50_ms": 2.1, "dec_pointing": 16.27, "binary": False, "low_dm": False,
        "p_topo_ephem": p0, "pdot_topo_ephem": 0.0,
        "best_pdot": 1.0e-7 if detect else math.nan,
    }
    arrays = {
        "pd_trials": pd_trials.astype(np.float64), "ppdot_snr": ppdot.astype(f32),
        "profile": prof.astype(f32), "phase_time": pt.astype(f32),
        "phase_freq": pf.astype(f32), "sub_mjd": sub_mjd.astype(np.float64),
        "freqs_mhz": freqs.astype(f32), "dm_trials": dm_trials.astype(f32),
        "dm_snr": dm_snr.astype(f32), "p_trials_s": p_trials.astype(np.float64),
        "p_snr": p_snr.astype(f32),
    }
    return arrays, meta


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def meta_json(meta: Mapping) -> str:
    """JSON text with NaN -> null (strict JSON for result.json / npz meta)."""
    clean = {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
             for k, v in dict(meta).items()}
    return json.dumps(clean, default=_json_default, allow_nan=False)


def write_fold_npz(path: str, arrays: Mapping[str, Any],
                   meta: Mapping[str, Any]) -> str:
    """Write a fold.npz in the CONTRACT.md layout (``meta`` = 0-d str)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    np.savez(path, meta=np.array(meta_json(meta)), **dict(arrays))
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m dsart.x2.psr.plot",
        description="Render a folded pulsar transit (fold.npz) to a PNG.")
    ap.add_argument("npz", nargs="?", help="fold.npz")
    ap.add_argument("png", nargs="?", help="output PNG")
    ap.add_argument("--synthetic", metavar="DIR",
                    help="write a synthetic fold.npz + plot.png into DIR")
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--ppdot", metavar="PNG",
                    help="also write the P-Pdot optimisation figure here")
    a = ap.parse_args(argv)
    if a.synthetic:
        arrays, meta = synthetic_fold()
        npz = write_fold_npz(os.path.join(a.synthetic, "fold.npz"), arrays,
                             meta)
        print(render(npz, os.path.join(a.synthetic, "plot.png"), dpi=a.dpi))
        return 0
    if not (a.npz and a.png):
        ap.error("need fold.npz and out.png (or --synthetic DIR)")
    print(render(a.npz, a.png, dpi=a.dpi))
    if a.ppdot:
        print(render_ppdot_file(a.npz, a.ppdot, dpi=a.dpi) or "no P-Pdot grid in this fold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
