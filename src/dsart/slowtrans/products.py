"""Per-chunk detection -> events -> products (DESIGN.md §Detection and §Bundle). Entry point for the h20 worker:

    dsart.slowtrans.products.run(ctx) -> dict

ctx: cfg, job, stamp, key, outdir (bundle dir, exists), cube (float32 (n_carry+24, ny, nx), Jy/beam image units,
NaN = invalid; the first n_carry planes are carried from the previous chunk), n_carry, mjd (per-plane mid-time
MJD), header (FITS header dict of the residual images), plane_src (per plane ("prev"|"this", time index in that
chunk's MS)), ms {"this": core MS, "prev": core MS | None}, data_column (str for this chunk's MS; the previous chunk's MS uses
CORRECTED_DATA if present else DATA; or a dict {"this": col, "prev": col}), fluxscale (image units per NVSS Jy),
bright_sources, psf_fits, make_all_ms (callable(which) -> all-antenna MS path), injection (None | {id, ra, dec,
s_true_mjy, t0, nint}), skip_outriggers (optional).

Writes <outdir>/events.json and, per event, <event_id>_panels.png, _lc.png and (full products) _sblc.png,
_spec.png, _diag.npz. Visibility spectra are computed at every event position (up to products.max_plot_events)
and run the auto-reject tests (spectra.event_checks: narrow-band, not in the visibilities; group.moving_events:
on a moving-source track, with the previous chunk's events as support); rejected events are DROPPED (user decision
2026-12-07: they must never reach the DB) and listed only in <outdir>/rejected.json. Of the rest only the
products.max_events_per_chunk (2, user decision 2026-12-07) highest-S/N events are kept (the test injection always
is); the others are listed in rejected.json with reason 'rank'. Full
products (spectra plots + outrigger cutouts) go to the products.max_full_events (10) highest-S/N kept events;
outrigger cutouts to at most
products.max_outrigger_events (default 2) of them (3 tclean images, ~15 s each, plus make_all_ms ~40 s per chunk).
"""
from __future__ import annotations

import json
import logging
import math
import os
import time

import numpy as np

from . import group as G
from . import spectra as SP
from .common import parse_utc
from .detect import Geometry, detect, noise_summary

log = logging.getLogger("dsart.slowtrans.products")

TINT_S = 12.885
CUT_PX = 96
NB_SIDE = 4                      # before / after windows: up to 4 integrations each side of the event span


# ----------------------------------------------------------------------------------------------- helpers
def _fluxscale(v) -> float:
    if isinstance(v, dict):
        v = v.get("value")
    try:
        v = float(v)
    except (TypeError, ValueError):
        v = 0.46
    return v if v > 0 and math.isfinite(v) else 0.46


def cutout(img: np.ndarray, x: int, y: int, n: int = CUT_PX) -> np.ndarray:
    """n x n cutout centred on (x, y) (pixel (x, y) lands at [n//2, n//2]); NaN-padded at the edges."""
    h = n // 2
    out = np.full((n, n), np.nan, np.float32)
    ny, nx = img.shape
    y0, y1, x0, x1 = y - h, y - h + n, x - h, x - h + n
    sy0, sy1, sx0, sx1 = max(y0, 0), min(y1, ny), max(x0, 0), min(x1, nx)
    if sy0 < sy1 and sx0 < sx1:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def side_windows(a0: int, b0: int, T: int, nb: int = NB_SIDE) -> tuple[tuple, tuple]:
    return (max(a0 - nb, 0), a0), (b0, min(b0 + nb, T))


def field_gain_points(geom, fluxscale: float, bright_sources, ra: float, dec: float, t_mjd: float, fg: dict,
                      shape: tuple, seed: int = 0) -> dict:
    """Pixels for spectra.field_gain_check: the field sources (NVSS >= nvss_min_mjy, apparent > min_app_mjy at t_mjd,
    unpeeled, > exclude_arcmin from the event, at most max_sources brightest), the apparent flux of the NVSS (40 mJy
    catalogue) sources within event_src_arcmin of the event, and n_random random pixels in the inner image.
    Returns dict(src_xy (n, 2) int, src_app (n,) Jy, ev_app Jy, rand_xy (m, 2) int)."""
    ny, nx = int(shape[-2]), int(shape[-1])
    m = 8
    br, bd = geom.beam_centre(t_mjd)
    nv = G.nvss(int(fg.get("nvss_min_mjy", 100)))
    sel = np.abs(nv["dec_deg"] - geom.dec0) < 4.0
    idx = np.nonzero(sel)[0]
    src_xy, src_app = np.zeros((0, 2), int), np.zeros(0)
    if idx.size:
        r = G.ang_sep_deg(nv["ra_deg"][idx], nv["dec_deg"][idx], float(br), float(bd))
        app = nv["flux_mjy"][idx] / 1e3 * G.pb_gauss(r, 1.405e9, geom.fwhm) * fluxscale
        sep_ev = G.ang_sep_deg(nv["ra_deg"][idx], nv["dec_deg"][idx], ra, dec) * 60.0
        keep = (app * 1e3 >= float(fg["min_app_mjy"])) & (sep_ev > float(fg["exclude_arcmin"]))
        peeled = [(float(b["ra"]), float(b["dec"])) for b in (bright_sources or [])
                  if isinstance(b, dict) and b.get("peeled") and b.get("ra") is not None]
        for pra, pdec in peeled:
            keep &= G.ang_sep_deg(nv["ra_deg"][idx], nv["dec_deg"][idx], pra, pdec) * 60.0 > 1.0
        k = idx[keep]
        if k.size:
            x, y = geom.world2pix(nv["ra_deg"][k], nv["dec_deg"][k])
            xi, yi = np.round(x).astype(int), np.round(y).astype(int)
            inside = (xi >= m) & (xi < nx - m) & (yi >= m) & (yi < ny - m) & np.isfinite(x) & np.isfinite(y)
            a = app[keep][inside]
            order = np.argsort(-a)[:int(fg["max_sources"])]
            src_xy = np.stack([xi[inside][order], yi[inside][order]], 1)
            src_app = a[order]
    nv40 = G.nvss(40)
    near = G.nvss_near(nv40, ra, dec, float(fg["event_src_arcmin"]) / 60.0)
    ev_app = 0.0
    if near["idx"].size:
        i = near["idx"]
        r = G.ang_sep_deg(nv40["ra_deg"][i], nv40["dec_deg"][i], float(br), float(bd))
        ev_app = float(np.sum(nv40["flux_mjy"][i] / 1e3 * G.pb_gauss(r, 1.405e9, geom.fwhm) * fluxscale))
    rng = np.random.default_rng(seed)
    n = int(fg["n_random"])
    rand_xy = np.stack([rng.integers(int(0.2 * nx), int(0.8 * nx), n), rng.integers(int(0.2 * ny), int(0.8 * ny), n)], 1)
    return dict(src_xy=src_xy, src_app=src_app, ev_app=ev_app, rand_xy=rand_xy)


def mean_planes(cube: np.ndarray, a: int, b: int, x: int, y: int, n: int = CUT_PX):
    if b <= a:
        return None
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack([cutout(cube[i], x, y, n) for i in range(a, b)]), 0)


def _diff(during, before, after):
    sides = [s for s in (before, after) if s is not None]
    if during is None:
        return None
    if not sides:
        return during
    return during - sum(sides) / len(sides)


def _clean_event(e: dict) -> dict:
    order = ["event_id", "stamp", "name", "utc_peak", "utc_start", "utc_end", "ra", "dec", "r_deg", "pb", "snr",
             "s_app_mjy", "s_true_mjy", "duration_s", "window_s", "stat", "windows_fired", "n_det", "members",
             "nvss", "vetoes", "injection", "files"]
    out = {k: e[k] for k in order if k in e}
    for k, v in e.items():
        if not k.startswith("_") and k not in out:
            out[k] = v
    return json.loads(json.dumps(out, default=_json_default))


def elongation_reject(evs: list, cube: np.ndarray, psf, ec: dict) -> int:
    """Auto-reject 'elongated' (user decision 2026-12-12): checks.elongation = group.event_elongation (detection
    image axis ratio / PSF axis ratio); > ec['max'] appends 'elongated' to checks.reasons (planets / pulsars stay
    exempt downstream). Image-only, so it also tests events beyond max_plot_events that got no spectra. Returns the
    number flagged."""
    if not ec.get("enabled", True) or ec.get("max") is None:
        return 0
    n = 0
    for e in evs:
        el = G.event_elongation(e, cube, psf)
        ch = e.setdefault("checks", dict(tested=False, reasons=[]))
        ch["elongation"] = el
        if el is not None and el > float(ec["max"]):
            ch.setdefault("reasons", []).append("elongated")
            n += 1
    return n


def _bundle_events(d: str | None) -> list:
    """The events (kept and rejected) of a finished chunk's bundle as dicts t_s / ra / dec / snr; [] if absent."""
    out = []
    for f in ("events.json", "rejected.json"):
        p = os.path.join(d, f) if d else None
        if not p or not os.path.exists(p):
            continue
        try:
            js = json.load(open(p))
            for e in (js if isinstance(js, list) else js.get("events", [])):
                out.append(dict(t_s=parse_utc(e["utc_peak"]).timestamp(), ra=float(e["ra"]), dec=float(e["dec"]),
                                snr=float(e["snr"])))
        except Exception:                                   # support only: never fail a chunk on it
            log.exception("could not read %s", p)
    return out


def _prev_injection_result(evs: list, rejected: list, pinj: dict | None, n_carry: int) -> dict | None:
    """The previous chunk's injection as seen in this chunk: recovered (a presented event), its event_id, and whether
    a REJECTED event matched it (the completeness campaign counts a detection in either chunk)."""
    if not pinj:
        return None
    rec, k = G.match_prev_injection(evs, pinj, n_carry)
    rrec, rk = G.match_prev_injection(rejected, pinj, n_carry)
    return dict(id=pinj.get("id"), t0=pinj.get("t0"), nint=pinj.get("nint"), recovered=bool(rec),
                event_id=evs[k].get("event_id") if k is not None else None,
                snr=evs[k].get("snr") if k is not None else None, rejected_match=bool(rrec),
                rejected_reasons=((rejected[rk].get("checks") or {}).get("reasons") if rk is not None else None))


def _write_rejected(outdir: str, rejected: list, rej: dict, stamp: str) -> None:
    """<bundle>/rejected.json: the events dropped by the auto-reject tests (never loaded into the DB), so a
    rejection can be audited. Written for every chunk (possibly empty) so its absence means 'tests not run'."""
    out = dict(stamp=stamp, thresholds=rej, events=[
        dict(name=G.cand_name(e["utc_peak"], e["ra"], e["dec"]), utc_peak=e.get("utc_peak"), ra=e.get("ra"),
             dec=e.get("dec"), snr=e.get("snr"), s_true_mjy=e.get("s_true_mjy"), duration_s=e.get("duration_s"),
             window_s=e.get("window_s"), stat=e.get("stat"), injection=bool(e.get("injection")), checks=e.get("checks"),
             **({"event_id": e["event_id"], "files": e["files"]} if e.get("files") else {}))
        for e in sorted(rejected, key=lambda e: -e["snr"])])
    tmp = os.path.join(outdir, "rejected.json.tmp")
    with open(tmp, "w") as f:
        json.dump(json.loads(json.dumps(out, default=_json_default)), f, indent=1)
    os.replace(tmp, os.path.join(outdir, "rejected.json"))


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def _finite_or_none(v, nd=2):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


# ----------------------------------------------------------------------------------------------- plots
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_panels(path: str, e: dict, core: dict, outr: dict | None, pix_arcmin: float, title: str,
                o_res: dict | None = None) -> None:
    """core / outr: {before, during, after, diff: 2-D arrays or None}. The diff panels also give their robust sigma
    away from the centre (spectra._rstd_outside, the outrigger test's noise), and o_res (spectra.outrigger_check)
    adds a line saying whether the outrigger images are deep enough to judge the event (user request 2026-12-08)."""
    plt = _plt()
    oc = SP.REJECT_DEFAULTS.get("not_in_outriggers", {})
    rmin = {"core": float(oc.get("core_rmin_px", 6)), "core+outr.": float(oc.get("noise_rmin_px", 20))}
    names = ("before", "during", "after", "diff")
    labels = {"before": "before", "during": "during", "after": "after", "diff": "dur.−½(bef.+aft.)"}
    rows = [("core", core, pix_arcmin)]
    if outr is not None:
        rows.append(("core+outr.", outr, 3.0 / 60.0))
    if isinstance(o_res, dict) and o_res.get("tested"):
        def g(k, fmt=".1f"):
            v = o_res.get(k)
            return "–" if v is None else format(v, fmt)
        title += (f"\noutriggers {o_res.get('verdict') or '?'} (test depth {g('depth')}σ): core σ "
                  f"{g('sigma_core_mjy', '.2f')}, core+outr. σ {g('sigma_outr_mjy', '.2f')} mJy; the event would be "
                  f"{g('expect_snr')}σ in the outriggers, measured {g('outr_snr')}σ ({g('ratio', '.2f')}× core)")
    head = 0.27 + 0.2 * title.count("\n")                 # inches above the panels for the title lines
    fig_h = 2.55 * len(rows) + 0.08 + head
    fig, ax = plt.subplots(len(rows), 4, figsize=(9.6, fig_h), squeeze=False)
    for r, (tag, ims, pa) in enumerate(rows):
        dur = ims.get("during")
        ref = [ims.get(k) for k in names if ims.get(k) is not None]
        n = (dur if dur is not None else (ref[0] if ref else np.zeros((CUT_PX, CUT_PX)))).shape[0]
        c = n // 2
        if dur is not None and np.isfinite(dur).any():
            v = float(np.nanmax(dur[c - 2:c + 3, c - 2:c + 3])) if np.isfinite(dur[c - 2:c + 3, c - 2:c + 3]).any() else 0.0
            v = max(v, float(np.nanpercentile(np.abs(dur), 99.5)), 1e-4)
        else:
            v = 1e-3
        half = n * pa / 2
        for k, nm in enumerate(names):
            a = ax[r, k]
            im = ims.get(nm)
            if im is None or not np.isfinite(im).any():
                a.text(0.5, 0.5, "n/a", ha="center", va="center", transform=a.transAxes, color="#888")
                a.set_title(f"{tag} {labels[nm]}", fontsize=7.5)
            else:
                a.imshow(im * 1e3, origin="lower", cmap="gray_r", vmin=-0.3 * v * 1e3, vmax=v * 1e3,
                         extent=[half, -half, -half, half], interpolation="nearest")
                cc = im[c - 1:c + 2, c - 1:c + 2]
                val = float(np.nanmax(cc)) * 1e3 if np.isfinite(cc).any() else float("nan")
                a.set_title(f"{tag} {labels[nm]}: {val:.1f} mJy", fontsize=7.5)
                if nm == "diff":
                    sg = SP._rstd_outside(np.asarray(im, float), rmin.get(tag, 6.0)) * 1e3
                    if np.isfinite(sg) and sg > 0:
                        a.text(0.03, 0.97, f"σ {sg:.2f} mJy · {val / sg:.1f}σ", transform=a.transAxes, ha="left",
                               va="top", fontsize=7, color="#1a5276",
                               bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
                a.plot([half * 0.4, half * 0.18], [0, 0], color="#d35400", lw=0.9)
                a.plot([0, 0], [half * 0.4, half * 0.18], color="#d35400", lw=0.9)
            a.tick_params(labelsize=6)
            if k == 0:
                a.set_ylabel("ΔDec (arcmin)", fontsize=6.5)
            if r == len(rows) - 1:
                a.set_xlabel("ΔRA (arcmin)", fontsize=6.5)
    fig.suptitle(title, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 1.0 - 0.27 / fig_h))   # matplotlib >= 3.3 also makes room for the suptitle
    fig.savefig(path, dpi=90)
    plt.close(fig)


def _mdates(mjd):
    import matplotlib.dates as mdates
    return mdates.date2num([G.mjd2dt(m) for m in mjd])


def plot_lc(path: str, e: dict, mjd: np.ndarray, n_carry: int, inj_planes=None) -> None:
    plt = _plt()
    import matplotlib.dates as mdates
    lc = e["_lc_true"] * 1e3
    tt = _mdates(mjd)
    dt = TINT_S / 86400.0
    fig, a = plt.subplots(figsize=(4.2, 1.9))
    a0, b0 = e["_a0"], e["_b0"]
    a.axvspan(_mdates([mjd[a0] - dt / 2])[0], _mdates([mjd[b0 - 1] + dt / 2])[0], color="#f4d03f", alpha=0.5, lw=0)
    if n_carry > 0:
        a.axvspan(tt[0] - dt / 2, _mdates([mjd[n_carry - 1] + dt / 2])[0], color="#d5d8dc", alpha=0.6, lw=0)
    if inj_planes is not None:
        ia, ib = inj_planes
        ia, ib = max(ia, 0), min(ib, len(mjd))
        if ib > ia:
            a.axvspan(_mdates([mjd[ia] - dt / 2])[0], _mdates([mjd[ib - 1] + dt / 2])[0], ymin=0, ymax=0.05,
                      color="#7d3c98", lw=0)
    a.axhline(0, color="#999", lw=0.5)
    a.plot(tt, lc, "-", lw=0.9, color="#1b3a5c")
    c = np.arange(len(lc)) < n_carry
    a.plot(tt[~c], lc[~c], "o", ms=2.6, color="#1b3a5c")
    if c.any():
        a.plot(tt[c], lc[c], "o", ms=2.6, mfc="white", mec="#1b3a5c", mew=0.8)
    a.axhline(e["s_true_mjy"], color="#c0392b", lw=0.6, ls="--")
    a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    a.set_xlabel("UTC", fontsize=7)
    a.set_ylabel("mJy (beam-corr.)", fontsize=7)
    a.tick_params(labelsize=6)
    a.set_title(f"peak pixel; yellow: span {e['duration_s']:.0f} s, {e['s_true_mjy']:.1f} mJy (red dashed)"
                + (f"; grey (open): previous chunk's last {n_carry} integrations" if n_carry > 0 else "") + ("; purple: injected" if inj_planes else ""),
                fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_sblc(path: str, e: dict, sm: dict, mjd: np.ndarray, n_carry: int) -> None:
    plt = _plt()
    sb = sm["sb"]                         # (n_sb, T) true mJy
    nsb, T = sb.shape
    tmin = (mjd - mjd[0]) * 1440.0
    dtm = TINT_S / 60.0
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.0), gridspec_kw=dict(width_ratios=[1.0, 1.15]))
    finite = sb[np.isfinite(sb)]
    lim = max(float(np.nanpercentile(np.abs(finite), 99)) if finite.size else 1.0, 1e-3)
    fmhz = sm["sb_freq"] / 1e6
    df = (fmhz[1] - fmhz[0]) if nsb > 1 else 12.0
    im = a1.imshow(sb, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest",
                   extent=[tmin[0] - dtm / 2, tmin[-1] + dtm / 2, fmhz[0] - df / 2, fmhz[-1] + df / 2])
    cb = fig.colorbar(im, ax=a1, pad=0.01)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("mJy (beam-corr.)", fontsize=6.5)
    for a in (a1, a2):
        a.axvline(tmin[e["_a0"]] - dtm / 2, color="#d4ac0d", lw=0.9)
        a.axvline(tmin[e["_b0"] - 1] + dtm / 2, color="#d4ac0d", lw=0.9)
        if n_carry > 0:
            a.axvline(tmin[n_carry] - dtm / 2, color="#7f8c8d", lw=0.7, ls=":")
        a.tick_params(labelsize=6)
        a.set_xlabel("min since " + G.mjd2dt(mjd[0]).strftime("%H:%M:%S") + " UTC", fontsize=6.5)
    a1.set_ylabel("sub-band centre (MHz)", fontsize=6.5)
    a1.set_title("16 sub-band light curves (residual vis., phase-rotated)", fontsize=7)
    rob = 1.4826 * np.nanmedian(np.abs(finite - np.nanmedian(finite))) if finite.size else 1.0
    step = max(4.0 * rob, 0.35 * max(e["s_true_mjy"], 1.0))
    for k in range(nsb):
        a2.plot(tmin, sb[k] + k * step, "-", lw=0.8, color="#1b3a5c" if k % 2 == 0 else "#5d8aa8")
        a2.text(tmin[-1] + 0.6 * dtm, k * step, f"{fmhz[k]:.0f}", fontsize=5, va="center")
    a2.axvspan(tmin[e["_a0"]] - dtm / 2, tmin[e["_b0"] - 1] + dtm / 2, color="#f4d03f", alpha=0.3, lw=0)
    a2.set_yticks([])
    a2.set_title(f"offset {step:.1f} mJy per sub-band (MHz at right)", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_spec(path: str, e: dict, sm: dict) -> None:
    plt = _plt()
    f = sm["bin_freq"] / 1e6
    fig, a = plt.subplots(figsize=(4.6, 2.3))
    err = sm["on_err"] if np.isfinite(sm["on_err"]).any() else None
    a.errorbar(f, sm["on"], yerr=err, fmt="o", ms=2.2, lw=0.6, color="#c0392b", ecolor="#e6b0aa",
               label=f"on (event span, {len(sm['on_planes'])} int): {sm['on_mjy']:.1f} mJy")
    if np.isfinite(sm["off"]).any():
        a.plot(f, sm["off"], "s", ms=2.0, color="#5d6d7e",
               label=f"off (before+after, {len(sm['off_planes'])} int): {sm['off_mjy']:.1f} mJy")
    a.axhline(0, color="#999", lw=0.5)
    a.axhline(e["s_true_mjy"], color="#1b3a5c", lw=0.7, ls="--", label=f"image-plane span flux {e['s_true_mjy']:.1f} mJy")
    al, ae = sm.get("alpha"), sm.get("alpha_err")
    a.set_title("residual-vis. spectrum at the event position (beam-corr.)"
                + (f"; α = {al:+.1f} ± {ae:.1f}" if al is not None and np.isfinite(al) and ae is not None
                   and np.isfinite(ae) else ""), fontsize=7)
    vals = np.concatenate([np.asarray(sm["on"], float), np.asarray(sm["off"], float), [0.0, float(e["s_true_mjy"])]])
    vals = vals[np.isfinite(vals)]
    if vals.size > 4:                     # robust range: single RFI-hit bins must not set the scale
        lo, hi = np.percentile(vals, [2, 98])
        pad = 0.25 * max(hi - lo, 1.0)
        a.set_ylim(min(lo, 0.0) - pad, max(hi, float(e["s_true_mjy"])) + pad)
    a.set_xlabel("frequency (MHz)", fontsize=7)
    a.set_ylabel("mJy", fontsize=7)
    a.tick_params(labelsize=6)
    a.legend(fontsize=5.5, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- run
def run(ctx: dict) -> dict:
    T_start = time.time()
    cfg = ctx["cfg"]
    cs = dict(cfg.get("search", {}))
    cs.setdefault("search_radius_deg", cfg.get("imaging", {}).get("search_radius_deg", 3.1))
    cp = cfg.get("products", {}) or {}
    fwhm = float(cfg.get("imaging", {}).get("pb_fwhm_deg_at_1405", 3.4))
    tint = float(cs.get("tint_s", TINT_S))
    n_threads = int((cfg.get("h20") or {}).get("threads_per_worker", 12))
    outdir, key, stamp = ctx["outdir"], ctx["key"], ctx["stamp"]
    cube = np.asarray(ctx["cube"], np.float32)
    n_carry = int(ctx.get("n_carry") or 0)
    mjd = np.asarray(ctx["mjd"], float)
    T = cube.shape[0]
    assert mjd.size == T, (mjd.size, T)
    plane_src = list(ctx.get("plane_src") or [("this", i - n_carry) for i in range(T)])
    fluxscale = _fluxscale(ctx.get("fluxscale"))
    geom = Geometry(ctx["header"], mjd, n_carry, fwhm, phase_mjd_mid=ctx.get("phase_mjd_mid"))

    # ---- detection, grouping
    dets, noise = detect(cube, n_carry, geom, fluxscale, cs, n_threads=n_threads, test_kw=ctx.get("test_kw"))
    psf = G.PSF.from_fits(ctx.get("psf_fits"))
    dets1 = G.sidelobe_merge(dets, geom.pix_arcmin, float(cs.get("sidelobe_merge_arcmin", 20)))
    groups = G.same_position_groups(dets1, float(cs.get("same_pos_arcmin", 3)))
    evs = G.build_events(groups, cube, geom, n_carry, fluxscale, tint)
    inj = ctx.get("injection")
    # the previous chunk's injection where it lies in this chunk's carried / window planes (worker.prev_injection_
    # in_cube): its events are injections too, and a test the previous window deferred can only recover it here
    pinj = ctx.get("prev_injection")
    pext = [pinj] if pinj else None
    sigma_mjy, sigma_true = noise_summary(noise, fluxscale)
    t_detect = time.time() - T_start
    _say(ctx, f"detect: {len(dets)} raw detections -> {len(dets1)} after sidelobe merge -> {len(evs)} events "
              f"({t_detect:.1f} s); sigma_mjy {sigma_mjy}")

    # ---- visibility spectra at the event positions (one pass over each MS) and the auto-reject tests
    max_plot = int(cp.get("max_plot_events", 60))
    n_sb = int(cp.get("n_subbands", 16))
    rej = SP.reject_cfg(cfg)
    spec_evs = sorted(evs, key=lambda e: -e["snr"])[:max_plot]
    spec_res, t_spec = None, 0.0
    if spec_evs:
        try:
            spec_res = SP.cube_spectra(
                plane_src, ctx.get("ms") or {}, ctx.get("data_column", "DATA"), [(e["ra"], e["dec"]) for e in spec_evs],
                n_threads, briggs=SP.briggs_from_cfg(cfg.get("imaging", {})))
            t_spec = spec_res["timing_s"]
        except Exception as ex:                                     # no spectra -> no tests: keep every event
            log.exception("%s: spectra failed", key)
            spec_res = dict(error=f"{type(ex).__name__}: {ex}")
    G.annotate_planets(evs, float(cs.get("planet_annotate_arcmin", G.PLANET_ANNOTATE_ARCMIN)))
    G.annotate_pulsars(evs, float(cs.get("pulsar_annotate_arcmin", G.PULSAR_ANNOTATE_ARCMIN)))
    rejected: list = []
    if spec_res is not None and spec_res.get("flux") is not None:
        freq = spec_res["freq"]
        for k, e in enumerate(spec_evs):
            e["_spec_k"] = k
            e["_pbf"] = G.pb_gauss(geom.r_beam(e["ra"], e["dec"], mjd)[:, None], freq[None, :], fwhm)
            e["_ftrue"] = spec_res["flux"][k] / fluxscale / np.maximum(e["_pbf"], 1e-6) * 1e3     # true mJy
            (ba, bb), (aa, ab) = side_windows(e["_a0"], e["_b0"], T)
            try:
                e["checks"] = SP.event_checks(e["_ftrue"], spec_res["wsum"], e["_lc_true"] * 1e3, (e["_a0"], e["_b0"]),
                                              (ba, bb), (aa, ab), freq, spec_res.get("have"), n_sb, rej)
            except Exception as ex:                                 # a failed test never rejects
                log.exception("%s: auto-reject tests failed", key)
                e["checks"] = dict(tested=False, reasons=[], error=f"{type(ex).__name__}: {ex}")
    if rej["enabled"]:
        # user decision 2026-12-07: rejected events are dropped here and never reach events.json or the DB
        mv = rej["moving"]
        if mv.get("enabled") and evs:                               # satellites: needs no spectra
            prev = _bundle_events(ctx.get("prev_outdir")) if mv.get("use_prev_chunk", True) else []
            tracks = G.moving_events([dict(t_s=parse_utc(e["utc_peak"]).timestamp(), ra=e["ra"], dec=e["dec"],
                                           snr=e["snr"]) for e in evs], prev, mv["min_n"], mv["tol_arcmin"],
                                     mv["v_deg_min"], bool(mv.get("iterate", True)))
            for k, t in tracks.items():
                ch = evs[k].setdefault("checks", dict(tested=False, reasons=[]))
                ch.setdefault("reasons", []).append("moving")
                ch["track"] = t
        elongation_reject(evs, cube, psf, rej.get("elongated") or {})   # user decision 2026-12-12
        G.match_injection(evs, inj, n_carry, extra=pext)            # flags only: shows a rejected injection
        for e in evs:                                   # user 2026-12-07/08: keep planets and pulsars, label them
            if G.exempt_reason(e) and (e.get("checks") or {}).get("reasons"):
                e["checks"]["exempt"] = G.exempt_reason(e)
        rejected = [e for e in evs if (e.get("checks") or {}).get("reasons") and not G.exempt_reason(e)]
        evs = [e for e in evs if not ((e.get("checks") or {}).get("reasons") and not G.exempt_reason(e))]
    recovered, inj_k = G.match_injection(evs, inj, n_carry, extra=pext)
    # user decision 2026-12-07: present only the brightest products.max_events_per_chunk events of a chunk (the
    # ones that get outrigger cutouts); the test injection is always kept so its recovery is still measured
    max_ev = int(cp.get("max_events_per_chunk", 0) or 0)
    max_outr = int(cp.get("max_outrigger_events", 2))     # ~45 s each (3 tclean images) + make_all_ms once
    do_outr = bool(cp.get("outriggers", True)) and not ctx.get("skip_outriggers") and bool(ctx.get("make_all_ms"))
    oc = rej.get("not_in_outriggers") or {}             # .get: a chunk that imported the old spectra mid-deploy
    test_outr = bool(rej["enabled"] and oc.get("enabled") and do_outr and max_outr > 0)
    sf = rej.get("structured_field") or {}
    test_struct = bool(rej["enabled"] and sf.get("enabled") and do_outr and max_outr > 0)
    # user request 2026-12-08: an event rejected by the outrigger test frees its slot for the next-brightest
    # (at most `promote` spares per chunk, each one more outrigger imaging run, ~50 s)
    n_promote = int(oc.get("promote", 0) or 0) if (test_outr or test_struct) else 0
    n_rank = 0
    if max_ev > 0 and len(evs) > max_ev:
        order = sorted(range(len(evs)), key=lambda k: -evs[k]["snr"])
        _, pinj_k = G.match_prev_injection(evs, pinj, n_carry)
        injs = {k for k in (inj_k, pinj_k) if k is not None}
        keep = set(order[:max_ev]) | injs
        for k in injs:
            if k not in order[:max_ev]:
                evs[k]["_extra"] = True                     # kept beyond the slots: takes none
        for k in [k for k in order if k not in keep][:n_promote]:
            evs[k]["_spare"] = True                         # presented only if a slot is freed
            keep.add(k)
        for k in order:
            if k not in keep:
                evs[k].setdefault("checks", dict(tested=False, reasons=[])).setdefault("reasons", []).append("rank")
                rejected.append(evs[k])
                n_rank += 1
        evs = [evs[k] for k in sorted(keep)]
        recovered, inj_k = G.match_injection(evs, inj, n_carry, extra=pext)
    G.name_events(evs, key, stamp)
    G.annotate(evs, cube, geom, fluxscale, psf, ctx.get("bright_sources"))

    # ---- products
    T1 = time.time()
    fg = SP.field_gain_cfg(cfg) if hasattr(SP, "field_gain_cfg") else dict(enabled=False)
    max_full = int(cp.get("max_full_events", 10))
    full = sorted(evs, key=lambda e: -e["snr"])[:max_full]
    full_ids = {e["event_id"] for e in full}
    # panels + lc for at most max_plot_events by S/N (RFI storms: the rest are listed without PNGs)
    plot_ids = {e["event_id"] for e in sorted(evs, key=lambda e: -e["snr"])[:max_plot]}

    all_ms_cache: dict = {}
    t_outr = 0.0
    outr_left = max_outr if do_outr else 0                # outrigger cutouts, brightest first
    n_slots = 0                                           # presented events (not the extra injection)
    outr_rejected, unpromoted = [], []
    for e in sorted(evs, key=lambda e: -e["snr"]):
        eid = e["event_id"]
        if e.get("_spare"):
            if n_slots >= max_ev:                         # no slot freed: dropped by rank, as before
                unpromoted.append(e)
                continue
            _say(ctx, f"{eid}: promoted into a slot freed by the outrigger test")
        files = dict(panels=f"{eid}_panels.png", lc=f"{eid}_lc.png", sblc=None, spec=None, npz=None, outriggers=False)
        if eid not in plot_ids:
            e["files"] = dict(files, panels=None, lc=None)
            continue
        errors = {}
        x, y, a0, b0 = e["_x"], e["_y"], e["_a0"], e["_b0"]
        (ba, bb), (aa, ab) = side_windows(a0, b0, T)
        core = dict(before=mean_planes(cube, ba, bb, x, y), during=mean_planes(cube, a0, b0, x, y),
                    after=mean_planes(cube, aa, ab, x, y))
        core["diff"] = _diff(core["during"], core["before"], core["after"])
        if fg.get("enabled"):
            # user request 2026-12-08: LABEL an event that a field-wide gain excursion explains (never rejects)
            try:
                pts = field_gain_points(geom, fluxscale, ctx.get("bright_sources"), e["ra"], e["dec"],
                                        geom.window_mjd(a0, b0), fg, cube.shape)
                sx, sy = pts["src_xy"][:, 0], pts["src_xy"][:, 1]
                rx, ry = pts["rand_xy"][:, 0], pts["rand_xy"][:, 1]
                e["field_gain"] = SP.field_gain_check(cube[:, sy, sx].T, pts["src_app"], cube[:, y, x], pts["ev_app"],
                                                      cube[:, ry, rx].T, (a0, b0), (ba, bb), (aa, ab), fg)
            except Exception as ex:                               # a label only: never fails the chunk
                log.exception("%s: field gain test failed", eid)
                e["field_gain"] = dict(tested=False, glitch=False, error=f"{type(ex).__name__}: {ex}")
        npz = dict(core_before=core["before"], core_during=core["during"], core_after=core["after"],
                   core_diff=core["diff"])
        outr = None
        if outr_left > 0 and eid in full_ids:
            outr_left -= 1
            t0 = time.time()
            try:
                outr = _outriggers(ctx, e, plane_src, (ba, bb), (a0, b0), (aa, ab), all_ms_cache, n_threads)
                if outr.get("_errors"):
                    errors["outriggers"] = outr["_errors"]
                outr = {k: v for k, v in outr.items() if not k.startswith("_")}
                if all(v is None for v in outr.values()):
                    outr = None
                else:
                    files["outriggers"] = True
                    for k, v in outr.items():
                        npz[f"outr_{k}"] = v
            except Exception as ex:
                log.exception("%s: outrigger cutouts failed", eid)
                errors["outriggers"] = f"{type(ex).__name__}: {ex}"
                outr = None
            t_outr += time.time() - t0
        o_res = None
        if outr is not None and oc:
            # measured whenever there are outrigger images (the noise / usefulness line on the panels and the web,
            # user request 2026-12-08); it rejects only when the test is enabled
            try:
                o_res = SP.outrigger_check(core, outr, oc)
            except Exception as ex:                               # a failed test never rejects
                log.exception("%s: outrigger test failed", eid)
                o_res = dict(tested=False, error=f"{type(ex).__name__}: {ex}")
            ch = e.setdefault("checks", dict(tested=False, reasons=[]))
            ch.setdefault("reasons", [])
            ch["outriggers"] = o_res
            try:
                s_res = SP.structure_check(core, outr, o_res, sf) if sf else dict(tested=False)
            except Exception as ex:                               # a failed test never rejects
                log.exception("%s: structured-field test failed", eid)
                s_res = dict(tested=False, error=f"{type(ex).__name__}: {ex}")
            ch["structure"] = s_res
            fails = [r for r, f, on in (("not_in_outriggers", o_res.get("fail"), test_outr),
                                        ("structured_field", s_res.get("fail"), test_struct)) if f and on]
            if fails:
                ch["reasons"].extend(fails)
                if G.exempt_reason(e):
                    ch["exempt"] = G.exempt_reason(e)
                else:
                    e["_outr_rejected"] = True
                    outr_rejected.append(e)
                    outr_left += 1                                # the slot goes to the next event
        if not e.get("_extra") and not e.get("_outr_rejected"):
            n_slots += 1
        title = (f"{e['name']}  S/N {e['snr']:.1f}  "
                 f"{e['s_true_mjy']:.1f} mJy (beam-corr.)  {e['duration_s']:.0f} s  w={e['window_s']:.0f} s {e['stat']}"
                 + ("  [injection]" if e.get("injection") else ""))
        try:
            plot_panels(os.path.join(outdir, files["panels"]), e, core, outr, geom.pix_arcmin, title, o_res)
        except Exception as ex:
            log.exception("%s: panels failed", eid)
            errors["panels"] = str(ex)
            files["panels"] = None
        inj_planes = None
        if e.get("injection") and inj:
            inj_planes = (n_carry + int(inj.get("t0", 0)), n_carry + int(inj.get("t0", 0)) + int(inj.get("nint", 1)))
        try:
            plot_lc(os.path.join(outdir, files["lc"]), e, mjd, n_carry, inj_planes)
        except Exception as ex:
            log.exception("%s: lc failed", eid)
            errors["lc"] = str(ex)
            files["lc"] = None
        npz.update(lc_app_jy=e["_lc"], lc_true_mjy=e["_lc_true"] * 1e3, pb_t=e["_pb_t"], mjd=mjd,
                   span=np.array([a0, b0]), before=np.array([ba, bb]), after=np.array([aa, ab]), n_carry=n_carry,
                   xy=np.array([x, y]))
        if eid in full_ids and e.get("_ftrue") is not None:
            try:
                fl = spec_res["flux"][e["_spec_k"]]                 # (T, nch) Jy apparent
                freq = spec_res["freq"]
                pbf, ftrue = e["_pbf"], e["_ftrue"]                 # true mJy
                off = list(range(ba, bb)) + list(range(aa, ab))
                sm = SP.summarise(ftrue, spec_res["wsum"], freq, (a0, b0), off,
                                  int(cp.get("n_subbands", 16)), int(cp.get("spectra_bin_ch", 8)))
                files.update(sblc=f"{eid}_sblc.png", spec=f"{eid}_spec.png")
                plot_sblc(os.path.join(outdir, files["sblc"]), e, sm, mjd, n_carry)
                plot_spec(os.path.join(outdir, files["spec"]), e, sm)
                lag, lag_c = vis_image_lag(ftrue, spec_res["wsum"], e["_lc_true"] * 1e3)
                if lag not in (0, None):
                    errors["vis_image_lag"] = (f"visibility light curve best matches the image light curve shifted by "
                                               f"{lag:+d} plane(s) (corr {lag_c:.2f}): plane/integration misalignment?")
                e["spectrum"] = dict(vis_lag=lag, on_mjy=_finite_or_none(sm["on_mjy"]), off_mjy=_finite_or_none(sm["off_mjy"]),
                                     alpha=_finite_or_none(sm["alpha"]), alpha_err=_finite_or_none(sm["alpha_err"]), n_on=int(len(sm["on_planes"])),
                                     n_off=int(len(sm["off_planes"])))
                npz.update(freq=freq, vis_flux_app_jy=fl.astype(np.float32), vis_wsum=spec_res["wsum"].astype(np.float32),
                           vis_flux_true_mjy=ftrue.astype(np.float32), pb_tf=pbf.astype(np.float32),
                           sb_true_mjy=sm["sb"], sb_freq=sm["sb_freq"], bin_freq=sm["bin_freq"], on_spec=sm["on"],
                           off_spec=sm["off"], on_err=sm["on_err"], on_planes=sm["on_planes"],
                           off_planes=sm["off_planes"], vis_have=spec_res["have"])
            except Exception as ex:
                log.exception("%s: spectral products failed", eid)
                errors["spectra"] = f"{type(ex).__name__}: {ex}"
                files.update(sblc=None, spec=None)
        elif eid in full_ids and spec_res is not None and spec_res.get("error"):
            errors["spectra"] = spec_res["error"]
        if eid in full_ids:                    # beyond the top max_full: panels + light curve only
            try:
                files["npz"] = f"{eid}_diag.npz"
                np.savez_compressed(os.path.join(outdir, files["npz"]),
                                    **{k: (np.asarray(v) if v is not None else np.array([])) for k, v in npz.items()})
            except Exception as ex:
                errors["npz"] = str(ex)
                files["npz"] = None
        e["files"] = files
        if errors:
            e["product_errors"] = errors
    t_products = time.time() - T1
    if outr_rejected or unpromoted:
        for e in unpromoted:
            e.setdefault("checks", dict(tested=False, reasons=[])).setdefault("reasons", []).append("rank")
            n_rank += 1
        drop = {id(e) for e in outr_rejected + unpromoted}
        rejected += outr_rejected + unpromoted
        evs = [e for e in evs if id(e) not in drop]
        recovered, inj_k = G.match_injection(evs, inj, n_carry, extra=pext)
    rej_counts = {r: sum(1 for e in rejected if r in e["checks"]["reasons"])
                  for r in ("narrowband", "not_in_vis", "elongated", "moving", "not_in_outriggers", "structured_field",
                            "rank")}
    _write_rejected(outdir, rejected, rej, stamp)
    if rejected:
        _say(ctx, f"auto-reject: dropped {len(rejected) - n_rank} of {len(evs) + len(rejected)} events "
                  f"(narrowband {rej_counts['narrowband']}, not_in_vis {rej_counts['not_in_vis']}, elongated "
                  f"{rej_counts['elongated']}, moving "
                  f"{rej_counts['moving']}, not_in_outriggers {rej_counts['not_in_outriggers']}, structured_field "
                  f"{rej_counts['structured_field']}); "
                  f"{n_rank} more beyond the brightest {max_ev}"
                  + ("; THE INJECTION WAS REJECTED" if any(e.get("injection") for e in rejected) else ""))

    out_evs = [_clean_event(e) for e in evs]
    tmp = os.path.join(outdir, "events.json.tmp")
    with open(tmp, "w") as f:
        json.dump(out_evs, f, indent=1)
    os.replace(tmp, os.path.join(outdir, "events.json"))
    res = dict(n_detections=int(sum(e["n_det"] for e in evs)), n_detections_raw=len(dets), n_events=len(evs),
               n_vetoed=len(rejected), rejected=dict(n=len(rejected), **rej_counts), sigma_mjy=sigma_mjy,
               sigma_true_centre_mjy=sigma_true,
               injection_recovered=(None if not inj else bool(recovered)),
               injection_event=(evs[inj_k]["event_id"] if inj_k is not None else None),
               prev_injection=_prev_injection_result(evs, rejected, pinj, n_carry),
               timings=dict(detect=round(t_detect, 1), products=round(t_products, 1), spectra=round(t_spec, 1),
                            outriggers=round(t_outr, 1)))
    if inj and inj_k is not None:
        ie = evs[inj_k]
        res["injection_measured"] = dict(s_true_mjy=ie["s_true_mjy"], duration_s=ie["duration_s"], snr=ie["snr"],
                                         sep_arcmin=round(float(G.ang_sep_deg(ie["ra"], ie["dec"], inj["ra"], inj["dec"])) * 60, 2))
    _say(ctx, f"products: {len(evs)} events ({len(full_ids)} full), detect {t_detect:.1f} s, products {t_products:.1f} s "
              f"(spectra {t_spec:.1f} s, outriggers {t_outr:.1f} s)"
              + (f"; injection recovered: {res['injection_recovered']}" if inj else ""))
    return res


def vis_image_lag(ftrue: np.ndarray, wsum: np.ndarray, lc_img: np.ndarray, max_lag: int = 2, min_corr: float = 0.5):
    """Sanity check of the plane <-> MS-integration mapping: the lag (planes) maximising the correlation of the
    band-averaged visibility light curve with the image-plane one. Returns (lag, corr) or (None, nan) when the
    curves are too noisy / short to tell (best corr < min_corr)."""
    from .spectra import wmean
    vis, _ = wmean(ftrue, wsum, 1)
    ok = np.isfinite(vis) & np.isfinite(lc_img)
    if ok.sum() < 8:
        return None, float("nan")
    best = (None, -np.inf)
    T = len(vis)
    for lag in range(-max_lag, max_lag + 1):
        i = np.arange(max(0, -lag), min(T, T - lag))        # compare vis[i] with img[i + lag]
        m = ok[i] & ok[i + lag]
        if m.sum() < 8:
            continue
        a, b = vis[i][m], lc_img[i + lag][m]
        if a.std() == 0 or b.std() == 0:
            continue
        c = float(np.corrcoef(a, b)[0, 1])
        if c > best[1]:
            best = (lag, c)
    return (best[0], best[1]) if best[1] >= min_corr else (None, float("nan"))


def _say(ctx: dict, msg: str) -> None:
    log.info("%s: %s", ctx.get("key"), msg)
    f = ctx.get("log")
    if callable(f):
        try:
            f(msg)
        except Exception:
            pass


def _outriggers(ctx, e, plane_src, before, during, after, cache, n_threads) -> dict:
    """Core+outrigger dirty images from the all-antenna MS of the chunk holding the event peak."""
    from .cutouts import outrigger_images
    lc = e["_lc"]
    a0, b0 = during
    seg = lc[a0:b0]
    p = a0 + (int(np.nanargmax(seg)) if np.isfinite(seg).any() else 0)
    # the chunk holding most of the event span (tie: the one holding the peak plane)
    n_this = sum(1 for i in range(a0, b0) if plane_src[i][0] == "this")
    n_prev = (b0 - a0) - n_this
    which = plane_src[p][0] if n_this == n_prev else ("this" if n_this > n_prev else "prev")
    if which not in cache:
        cache[which] = None                   # a failed build is not retried for the next event
        cache[which] = ctx["make_all_ms"](which)
    ms = cache[which]
    if not ms:
        return {"_errors": f"no all-antenna MS for {which}"}

    def idx(rng):
        ii = [int(plane_src[i][1]) for i in range(*rng) if plane_src[i][0] == which]
        return (min(ii), max(ii) + 1) if ii else None

    wins = {k: idx(r) for k, r in (("before", before), ("during", during), ("after", after))}
    wins = {k: v for k, v in wins.items() if v is not None}
    res = outrigger_images(ms, e["ra"], e["dec"], wins, n_threads=n_threads)
    out = {k: res.get(k) for k in ("before", "during", "after")}
    errs = dict(res.get("_errors") or {})
    for k, v in out.items():
        if v is not None and not np.isfinite(v).any():
            out[k] = None
            errs[k] = "all-NaN image"
    out["diff"] = _diff(out["during"], out["before"], out["after"])
    out["_errors"] = errs or None
    out["_timing_s"] = res.get("_timing_s")
    return out
