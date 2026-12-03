"""Diagnostic figures for one elevation-calibration run (Agg, PNG).

``summary.png``: offsets per antenna, on the array, distribution, collim
before/after, slew telemetry, flagging per frequency and band
contamination. ``transits.png``: one panel per antenna - the reference
baseline's beam (data divided by the hour-angle factor so it is
comparable across the slew) against reported-minus-source elevation, both
polarisations, with the fitted beam and the offset marked.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

POL_COLORS = {"A": "#2a6fdb", "B": "#e07b20"}
FAIL_COLOR = "#9aa0a6"
REF_COLOR = "#222222"


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def summary_figure(path: str, *, results, decisions, summary: Dict, refs: Sequence[int],
                   positions_enu: Dict[int, np.ndarray], telemetry: Dict[int, np.ndarray],
                   freqs_hz: np.ndarray, chan_flag_frac: np.ndarray, detail: Dict,
                   meta: Dict) -> None:
    plt = _mpl()
    fig = plt.figure(figsize=(15, 11.5))
    gs = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.28)
    refs = [int(r) for r in refs]
    ants = sorted(decisions)

    # (a) offsets per antenna: per-pol per-reference values + combined
    ax = fig.add_subplot(gs[0, :])
    for a in ants:
        r = results.get(a)
        if r is None:
            continue
        for ref, v in r.per_ref.items():
            for pol, pv in v["pols"].items():
                f = pv["final"]
                if np.isfinite(f.get("delta", np.nan)):
                    ax.plot(a, f["delta"], ".", color=POL_COLORS.get(pol, "k") if f["ok"] else FAIL_COLOR,
                            ms=4, alpha=0.7)
        if r.ok:
            ax.errorbar(a, r.delta, yerr=r.delta_err, fmt="o", color="k", ms=4, mfc="none", lw=0.8)
    for a in refs:
        ax.axvline(a, color=REF_COLOR, lw=0.6, ls=":")
    failed = [a for a in summary.get("failed", {})]
    for a in failed:
        ax.axvline(int(a), color="#d93025", lw=0.6, alpha=0.4)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("antenna")
    ax.set_ylabel("offset δ = reported − true (deg)")
    ax.set_title(f"offsets per antenna — black circles: combined; dots: per polarisation "
                 f"(A blue, B orange, grey = rejected); red lines: failed; dotted: references {refs}")
    lo, hi = np.nanpercentile([r.delta for r in results.values() if r.ok] or [0], [1, 99])
    ax.set_ylim(min(lo - 0.3, -0.5), max(hi + 0.3, 0.5))

    # (b) on the array (core only; outriggers listed)
    ax = fig.add_subplot(gs[1, 0])
    core = [a for a in ants if a in positions_enu and np.hypot(*positions_enu[a][:2]) < 600]
    vals = [results[a].delta if a in results and results[a].ok else np.nan for a in core]
    vmax = max(0.3, float(np.nanmax(np.abs(vals))) if np.isfinite(vals).any() else 0.3)
    xy = np.array([positions_enu[a][:2] for a in core])
    good = np.isfinite(vals)
    sc = ax.scatter(xy[good, 0], xy[good, 1], c=np.asarray(vals)[good], cmap="RdBu_r",
                    vmin=-vmax, vmax=vmax, s=22, edgecolor="none")
    ax.scatter(xy[~good, 0], xy[~good, 1], marker="x", color=FAIL_COLOR, s=18)
    fig.colorbar(sc, ax=ax, shrink=0.8, label="δ (deg)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("east (m)"); ax.set_ylabel("north (m)")
    ax.set_title("δ on the core array (x = no measurement)")

    # (c) distribution
    ax = fig.add_subplot(gs[1, 1])
    d = np.array([r.delta for r in results.values() if r.ok])
    if d.size:
        ax.hist(d, bins=min(30, max(8, d.size // 3)), color="#5f6368")
        ax.axvline(np.median(d), color="k", lw=1)
    ax.set_xlabel("δ (deg)"); ax.set_ylabel("antennas")
    ax.set_title(f"median {summary.get('delta_median', np.nan):+.3f}°, robust σ "
                 f"{summary.get('delta_mad_std', np.nan):.3f}°, n={summary.get('n_measured_ok')}")

    # (d) collim before the run vs after
    ax = fig.add_subplot(gs[1, 2])
    prior = meta.get("collim_prior", {})
    for a in ants:
        dd = decisions[a]
        before = prior.get(a, prior.get(str(a)))
        if before is None:
            continue
        col = {"measured": "k", "neighbour_fill": "#7b61ff", "unchanged": FAIL_COLOR}[dd.source]
        ax.plot(before, dd.new, ".", color=col, ms=5)
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, color="k", lw=0.5)
    ax.set_xlabel("collim before this run (deg)"); ax.set_ylabel("collim after (deg)")
    ax.set_title("collim: measured (black), neighbour fill (purple), kept (grey)")

    # (e) slew telemetry
    ax = fig.add_subplot(gs[2, 0:2])
    t0 = meta.get("transit_mjd")
    for a, v in telemetry.items():
        if not len(v):
            continue
        x = (v[:, 0] - t0) * 1440.0 if t0 else v[:, 0]
        ax.plot(x, v[:, 1], lw=0.5, color=REF_COLOR if int(a) in refs else "#5f6368",
                alpha=0.9 if int(a) in refs else 0.25)
    if meta.get("source_el") is not None:
        ax.axhline(meta["source_el"], color="#d93025", lw=1, ls="--")
        ax.set_ylim(meta["source_el"] - 9, meta["source_el"] + 9)
    for k in ("slew_start_mjd", "slew_end_mjd"):
        if meta.get(k) and t0:
            ax.axvline((meta[k] - t0) * 1440.0, color="k", lw=0.6, ls=":")
    ax.set_xlabel("minutes from transit" if t0 else "MJD")
    ax.set_ylabel("reported elevation (deg)")
    ax.set_title("dish elevations (references dark; red dashed: source transit elevation)")

    # (f) flagging / bands
    ax = fig.add_subplot(gs[2, 2])
    ax.plot(freqs_hz / 1e6, chan_flag_frac, color="#5f6368", lw=0.8)
    ax.set_xlabel("frequency (MHz)"); ax.set_ylabel("fraction flagged")
    bc = detail.get("band_contaminated_frac", {})
    ax.set_title("flagged per channel; band contaminated: " +
                 ", ".join(f"{k.split(' ')[0]}:{v:.0%}" for k, v in bc.items()), fontsize=8)
    ax.set_ylim(0, 1)

    fig.suptitle(meta.get("title", "elevation calibration"), fontsize=12, y=0.995)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


def transits_figure(path: str, *, results, detail: Dict, refs: Sequence[int],
                    ants: Sequence[int], ncols: int = 12, xlim: float = 7.0) -> None:
    plt = _mpl()
    ants = [a for a in ants if a not in refs]
    nrows = int(np.ceil(len(ants) / ncols)) or 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.75, nrows * 1.45),
                             squeeze=False)
    ref0 = str(refs[0]) if refs else None
    for ax, a in zip(axes.ravel(), ants):
        r = results.get(a)
        title_col = "k" if (r is not None and r.ok) else "#d93025"
        plotted = False
        for ref in [str(x) for x in refs]:
            if r is None or ref not in r.per_ref:
                continue
            for pol, pv in r.per_ref[ref]["pols"].items():
                ser = detail["series"].get(f"{a}-{ref}-{pol}")
                if not ser:
                    continue
                x = np.array([np.nan if v is None else v for v in ser["erel"]], float)
                y = np.array([np.nan if v is None else v for v in ser["y"]], float)
                h = np.array([np.nan if v is None else v for v in ser["hfac"]], float)
                f = pv["final"]
                c = f.get("offset", 0.0) if np.isfinite(f.get("offset", np.nan)) else 0.0
                yc = (y - c) / np.clip(h, 0.05, None) + c
                ls = "-" if ref == ref0 else ":"
                ax.plot(x, yc, ".", color=POL_COLORS.get(pol, "k"), ms=2.2, alpha=0.8 if ref == ref0 else 0.45)
                if f.get("ok") and np.isfinite(f.get("delta", np.nan)):
                    xs = np.linspace(np.nanmin(x), np.nanmax(x), 120)
                    ax.plot(xs, c + f["amp"] * np.exp(-(xs - f["delta"]) ** 2 / (2 * f["width"] ** 2)),
                            ls, color=POL_COLORS.get(pol, "k"), lw=0.7)
                plotted = True
        if r is not None and r.ok:
            ax.axvline(r.delta, color="k", lw=0.7)
        ax.axvline(0, color=FAIL_COLOR, lw=0.5)
        lab = f"{a}: {r.delta:+.2f}" if (r is not None and r.ok) else f"{a}: {r.reason if r else 'no data'}"
        ax.set_title(lab, fontsize=7, color=title_col, pad=2)
        ax.set_xlim(-xlim, xlim)
        ax.tick_params(labelsize=6)
        if not plotted:
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", fontsize=7)
    for ax in axes.ravel()[len(ants):]:
        ax.axis("off")
    fig.supxlabel("reported − source elevation (deg)", fontsize=9)
    fig.supylabel("visibility (HA-corrected, pre-slew = 1)", fontsize=9)
    fig.suptitle(f"beam transits against references {list(refs)} (solid: {refs[0]}, dotted: others); "
                 "A blue, B orange; black line = δ, grey = 0", fontsize=10)
    fig.tight_layout(rect=(0.01, 0.01, 1, 0.98))
    fig.savefig(path, dpi=80)
    plt.close(fig)
