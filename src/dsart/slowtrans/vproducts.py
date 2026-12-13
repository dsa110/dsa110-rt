"""Stokes V: per-chunk signed detection -> events -> products (the V twin of products.run; the I path is untouched).

    dsart.slowtrans.vproducts.run(ctx) -> dict

ctx as products.run (cfg, job, stamp, key, outdir, cube = the DETRENDED V cube (carry/window planes first), n_carry,
mjd, header, plane_src, ms {"this": 4-pol MS, "prev": 4-pol MS | None}, fluxscale, psf_fits, injection (V injection
| None), prev_injection, prev_outdir (the previous chunk's V bundle), test_kw, phase_mjd_mid, log) plus
i_cubes (ICubes | callable returning one | None: the I worker's raw residual cubes for the I cutouts / light
curves; a callable is only called when there are events).

Detection (stokes_v.widths 1/2/4/8 integrations, stokes_v.nsig two-sided): detect.detect on +V (sym, step both signs)
and on -V (sym only). A step image is the same for both signs (D and -D), so a step detection is ambiguous: +V
switching on looks like -V switching off. Each step detection is given the orientation whose bright window stands
higher above the pixel's median level (the off state, for a source on for less than half the cube); its twin is the
other reading. Detections of both signs then share the sidelobe merge per test image (a bright source's negative
sidelobes are not -V events), and are grouped into events per sign (group.same_position_groups / build_events on
the sign-flipped cube, so every event flux / S/N is positive; events.json carries "sign").

Vetoes reused from I (spectra.event_checks on the V visibilities phase-rotated to the event, x sign): narrowband,
not_in_vis; group.moving_events with the previous V bundle as support; planets / pulsars labelled and exempt. V-only
rejects (v_extra_reasons, 2026-12-12): elongated (sidelobe spokes of direction-dependent I->V leakage), weak_in_vis. Not
used for V v1: not_in_outriggers / structured_field (no core+outrigger imaging of V) and the field-gain label (a gain
glitch has no V). New LABEL (never a reject): `leakage` = an NVSS source within stokes_v.leakage.radius_arcmin whose
apparent I (S_NVSS x PB x fluxscale, image units like the V flux) is so bright that |V| / I < leakage.max_frac.

Products per presented event (file names and npz keys as the I bundle): _panels.png (row 1: V x sign before /
during / after / diff; row 2: the I residual at the same planes from the I worker's raw cubes, detrended here),
_lc.png (V with its sign and I, true mJy), _sblc.png / _spec.png (V visibilities), _diag.npz (+ i_* arrays).
"""
from __future__ import annotations

import json
import logging
import os
import time

import numpy as np

from . import group as G
from . import products as P
from . import spectra as SP
from .common import ang_sep_deg, parse_utc, pb_gauss
from .detect import Geometry, detect, detrend_cube, detrend_joint, noise_summary

log = logging.getLogger("dsart.slowtrans.vproducts")

TINT_S = 12.885
CUT_PX = P.CUT_PX
V_DEFAULTS = dict(nsig=7.0, widths=[1, 2, 4, 8], min_true_mjy=None, max_events_per_chunk=2, twin_max_ratio=0.7,
                  leakage=dict(radius_arcmin=1.0, max_frac=0.03), sign_contrast=True,
                  reject=dict(elongation_max=2.5, weak_in_vis_snr_max=3.0), moving_use_i=True, i_bundle_wait_s=600)


def vcfg(cfg: dict) -> dict:
    sv = dict(V_DEFAULTS, **((cfg or {}).get("stokes_v") or {}))
    sv["leakage"] = dict(V_DEFAULTS["leakage"], **(sv.get("leakage") or {}))
    sv["reject"] = dict(V_DEFAULTS["reject"], **(sv.get("reject") or {}))
    return sv


def v_extra_reasons(e: dict, vrej: dict) -> list:
    """The V-only auto-reject tests (user decision 2026-12-12), on an event whose checks / elongation are filled:
    'elongated'   elongation > elongation_max: a sidelobe spoke / stripe, not an unresolved source (the first V day:
                  3 of 5 sky candidates, e.g. a 3C228 spoke at 2.9-4.6; injections <= 1.94);
    'weak_in_vis' visibility S/N < weak_in_vis_snr_max whatever the flux ratio (I's not_in_vis also needs flux ratio
                  < 0.4): the V visibilities at the position are dominated by time-variable leakage confusion (3 of 5
                  sky candidates at 0.9-2.9; 82 I injections at image S/N 7-10 all >= 3.3, V injections >= 6.4).
    Either threshold None disables that test."""
    out = []
    ch = e.get("checks") or {}
    el, emax = e.get("_elongation"), vrej.get("elongation_max")
    if emax is not None and el is not None and float(el) > float(emax):
        out.append("elongated")
    vs, vmax = ch.get("vis_snr"), vrej.get("weak_in_vis_snr_max")
    if vmax is not None and vs is not None and np.isfinite(float(vs)) and float(vs) < float(vmax) \
            and "not_in_vis" not in (ch.get("reasons") or []):
        out.append("weak_in_vis")
    return out


def moving_support(ctx: dict, mv: dict, sv: dict) -> list:
    """Support events for the V moving test (never rejected themselves): the previous V bundle's events and, with
    stokes_v.moving_use_i (user decision 2026-12-13), the Stokes I events (kept and rejected) of this chunk and the
    previous one from ctx['i_events'] (a callable that waits, bounded, for the I bundle). A satellite is brighter
    in I and leaves many more events there, so its I track catches V events that the V events alone cannot define
    (cand 973: 7 V events, 1-4' scatter; 20 I events on the same pass, the V event 1.3' from their line)."""
    out = P._bundle_events(ctx.get("prev_outdir")) if mv.get("use_prev_chunk", True) else []
    ie = ctx.get("i_events")
    if sv.get("moving_use_i", True) and callable(ie):
        try:
            out = out + list(ie() or [])
        except Exception:                                   # support only: never fails the chunk
            log.exception("I events for the V moving test")
    return out


def search_cfg(cfg: dict) -> dict:
    """search config for V detection: windows = stokes_v.widths, nsig = stokes_v.nsig, min_true_mjy override."""
    sv = vcfg(cfg)
    cs = dict(cfg.get("search", {}))
    cs.setdefault("search_radius_deg", (cfg.get("imaging") or {}).get("search_radius_deg", 3.1))
    cs["windows"] = [int(w) for w in sv["widths"]]
    cs["nsig"] = float(sv["nsig"])
    if sv.get("min_true_mjy") is not None:
        cs["min_true_mjy"] = float(sv["min_true_mjy"])
    return cs


# ----------------------------------------------------------------------------------------------- signed detection
def _rebright(d: dict, geom, fluxscale: float, fwhm: float, t_new: int, stat_new: str, sign: int) -> dict:
    """The twin reading of a step detection: same test image / pixel / value, other sign and bright window."""
    e = dict(d)
    w = int(d["w"])
    mjd_b = geom.window_mjd(t_new, t_new + w)
    r = float(geom.r_beam(d["ra"], d["dec"], mjd_b))
    pb = float(pb_gauss(r, 1.405e9, fwhm))
    e.update(t=int(t_new), stat=stat_new, sign=int(sign), mjd=float(mjd_b), r_deg=r, pb=pb,
             s_true_mjy=float(d["val"] / fluxscale / max(pb, 1e-6) * 1e3))
    return e


def bright_contrast(lc: np.ndarray, t: int, w: int) -> float:
    """mean(lc[t:t+w]) - median(lc) (NaN-aware): how far the bright window stands above the pixel's usual level."""
    seg = lc[max(t, 0):t + w]
    if not np.isfinite(seg).any() or not np.isfinite(lc).any():
        return float("nan")
    return float(np.nanmean(seg) - np.nanmedian(lc))


def resolve_steps(dets_p: list, cube: np.ndarray, geom, fluxscale: float, fwhm: float, min_true_mjy: float) -> dict:
    """In place on the +V pass: every step / step_off detection keeps the +V reading or becomes its -V twin
    ('step' D>0 at t_test: +V on in [t_test, t_test+w)  <->  -V off, bright -V window [t_test-w, t_test);
     'step_off' D<0: +V off, bright +V window [t_test-w, t_test)  <->  -V on in [t_test, t_test+w)),
    whichever bright window has the larger contrast in its own orientation. Returns counts."""
    n = dict(step_plus=0, step_minus=0)
    for k, d in enumerate(dets_p):
        d["sign"] = 1
        if d["stat"] not in ("step", "step_off"):
            continue
        w, tt = int(d["w"]), int(d["t_test"])
        lc = cube[:, d["y"], d["x"]].astype(float)
        if d["stat"] == "step":
            tw, sw = tt - w, "step_off"
        else:
            tw, sw = tt, "step"
        cp = bright_contrast(lc, int(d["t"]), w)
        cm = bright_contrast(-lc, tw, w)
        if np.isfinite(cm) and (not np.isfinite(cp) or cm > cp):
            e = _rebright(d, geom, fluxscale, fwhm, tw, sw, -1)
            if e["s_true_mjy"] < min_true_mjy:
                e["_below_floor"] = True
            dets_p[k] = e
            n["step_minus"] += 1
        else:
            n["step_plus"] += 1
    return n


def signed_events(cube: np.ndarray, n_carry: int, geom, fluxscale: float, cs: dict, n_threads: int, test_kw,
                  tint: float, fwhm: float):
    """Two-sided detection -> (events with 'sign', noise (from the +V pass), stats, raw detections)."""
    dets_p, noise = detect(cube, n_carry, geom, fluxscale, cs, n_threads=n_threads, test_kw=test_kw)
    neg = np.negative(cube)
    dets_m, _ = detect(neg, n_carry, geom, fluxscale, dict(cs, statistics=["sym"]), n_threads=n_threads,
                       test_kw=test_kw)
    for d in dets_m:
        d["sign"] = -1
    st = resolve_steps(dets_p, cube, geom, fluxscale, fwhm, float(cs.get("min_true_mjy", 30.0)) / 1e3 * 1e3)
    dets = [d for d in dets_p + dets_m if not d.get("_below_floor")]
    dets1 = G.sidelobe_merge(dets, geom.pix_arcmin, float(cs.get("sidelobe_merge_arcmin", 20)))
    evs = []
    for sgn, cb in ((1, cube), (-1, neg)):
        groups = G.same_position_groups([d for d in dets1 if d["sign"] == sgn], float(cs.get("same_pos_arcmin", 3)))
        for e in G.build_events(groups, cb, geom, n_carry, fluxscale, tint):
            e["sign"] = sgn
            evs.append(e)
    evs.sort(key=lambda e: -e["snr"])
    st.update(n_raw_plus=len(dets_p), n_raw_minus=len(dets_m), n_after_merge=len(dets1),
              n_events_plus=sum(1 for e in evs if e["sign"] > 0), n_events_minus=sum(1 for e in evs if e["sign"] < 0))
    return evs, noise, st, dets, neg


# ----------------------------------------------------------------------------------------------- labels
def leakage_label(e: dict, geom, fluxscale: float, lk: dict, nv=None) -> dict | None:
    """The brightest NVSS source within lk.radius_arcmin of the event: its apparent I (image units, at the event's
    peak time) and |V| / I; leakage = |V| / I < lk.max_frac. None when there is no NVSS source there."""
    try:
        nv = nv if nv is not None else G.nvss(40)
    except Exception:                                    # catalogue missing: no label
        return None
    near = G.nvss_near(nv, e["ra"], e["dec"], float(lk["radius_arcmin"]) / 60.0)
    if not near["idx"].size:
        return None
    i = near["idx"]
    r = geom.r_beam(nv["ra_deg"][i], nv["dec_deg"][i], e["_mjd_pk"])
    app = nv["flux_mjy"][i] * pb_gauss(r, 1.405e9, geom.fwhm) * fluxscale            # mJy, image units
    j = int(np.argmax(app))
    v = abs(float(e["s_app_mjy"]))
    ratio = v / float(app[j]) if app[j] > 0 else float("inf")
    return dict(label=bool(ratio < float(lk["max_frac"])), name=str(nv["name"][i[j]]),
                sep_arcmin=round(float(near["sep"][j]), 2), nvss_mjy=round(float(nv["flux_mjy"][i[j]]), 1),
                i_app_mjy=round(float(app[j]), 2), v_app_mjy=round(v, 2), v_over_i=round(ratio, 4),
                max_frac=float(lk["max_frac"]))


def match_injection_signed(evs: list, inj: dict | None, n_carry: int, extra=None, radius_arcmin: float = 3.0):
    """group.match_injection restricted to events of the injection's sign. Returns (recovered, index)."""
    for e in evs:
        e["injection"] = False
    for x in extra or []:
        if not x:
            continue
        xs = 1 if float(x.get("sign", 1)) >= 0 else -1
        for e in evs:
            if e["sign"] == xs and G._injection_hit(e, x, n_carry, radius_arcmin):
                e["injection"] = True
    if not inj:
        return None, None
    s = 1 if float(inj.get("sign", 1)) >= 0 else -1
    best = None
    for k, e in enumerate(evs):
        if e["sign"] == s and G._injection_hit(e, inj, n_carry, radius_arcmin):
            e["injection"] = True
            if best is None or e["snr"] > evs[best]["snr"]:
                best = k
    return best is not None, best


def sign_twins(evs: list, radius_arcmin: float, max_ratio: float, max_gap: int) -> dict:
    """{index: index of its parent} of opposite-sign 'sym' twins: a transient of amplitude A makes the sym statistic
    D = S_w(t) - (S_w(t-w) + S_w(t+w)) / 2 negative (-A/2 at most) in the windows next to it, so two-sided detection
    sees a twin of the other sign at <= ~half the S/N at the same place. An event is a twin when an opposite-sign event
    within radius_arcmin, no more than max_gap planes away in time, has S/N >= its own / max_ratio."""
    out = {}
    order = sorted(range(len(evs)), key=lambda k: -evs[k]["snr"])
    for j in order:
        e = evs[j]
        for k in order:
            p = evs[k]
            if k == j or k in out or p["sign"] == e["sign"] or p["snr"] * max_ratio < e["snr"]:
                continue
            gap = max(int(e["_a0"]) - int(p["_b0"]), int(p["_a0"]) - int(e["_b0"]), 0)
            if gap <= max_gap and ang_sep_deg(e["ra"], e["dec"], p["ra"], p["dec"]) * 60.0 <= radius_arcmin:
                out[j] = k
                break
    return out


def unsigned_hit(evs: list, inj: dict | None, n_carry: int, radius_arcmin: float = 3.0) -> list:
    """Indices of events at an injection (either sign): used to report that an I injection is (not) seen in V."""
    if not inj or inj.get("ra") is None:
        return []
    return [k for k, e in enumerate(evs) if G._injection_hit(e, inj, n_carry, radius_arcmin)]


# ----------------------------------------------------------------------------------------------- I products
class ICubes:
    """The I worker's RAW residual cubes of this chunk and the previous one (cubes/<key>.npy + .json): I light curves
    and cutouts at V event positions, reprojected onto the V grid and detrended here (joint line + boundary step over
    both chunks' 48 planes, detect.detrend_joint, as the I search; one chunk alone: detect.detrend_cube)."""

    def __init__(self, cubes_dir: str, key: str, prevkey: str | None):
        self.c = {}
        for tag, k in (("this", key), ("prev", prevkey)):
            if not k:
                continue
            npy, js = os.path.join(cubes_dir, k + ".npy"), os.path.join(cubes_dir, k + ".json")
            if os.path.exists(npy) and os.path.exists(js):
                try:
                    meta = json.load(open(js))
                    self.c[tag] = dict(key=k, meta=meta, cube=np.load(npy, mmap_mode="r"),
                                       mjd=np.asarray(meta["mjd"], float), wcs=_wcs(meta["header"]))
                except Exception as ex:                      # an unreadable cube: no I products
                    log.warning("I cube %s unreadable: %s", k, ex)

    @property
    def available(self) -> bool:
        return "this" in self.c

    def fluxscale(self) -> float | None:
        try:
            return float(self.c["this"]["meta"].get("fluxscale"))
        except (KeyError, TypeError, ValueError):
            return None

    def info(self) -> dict:
        return {t: dict(key=v["key"], fluxscale=v["meta"].get("fluxscale"), n=int(v["cube"].shape[0]),
                        detrended=v["meta"].get("detrended"), window_n_carry=v["meta"].get("window_n_carry"))
                for t, v in self.c.items()}

    def stack(self, geom, x: int, y: int, mjd, n: int = CUT_PX) -> np.ndarray | None:
        """(T, n, n) detrended I residual on the V cutout grid centred on V pixel (x, y), one plane per V plane mjd
        (NaN where no I plane matches within 2 s). None without this chunk's I cube."""
        if not self.available:
            return None
        from .carry import reproject
        h = n // 2
        yy, xx = np.mgrid[y - h:y - h + n, x - h:x - h + n]
        ra, dec = geom.wcs.pixel_to_world_values(xx.ravel().astype(float), yy.ravel().astype(float))
        det = {}
        for tag, c in self.c.items():
            xp, yp = c["wcs"].world_to_pixel_values(ra, dec)
            xp, yp = np.asarray(xp).reshape(n, n), np.asarray(yp).reshape(n, n)
            ny, nx = c["cube"].shape[1:]
            fin = np.isfinite(xp) & np.isfinite(yp)
            if not fin.any():
                continue
            x0, x1 = max(int(np.floor(xp[fin].min())) - 1, 0), min(int(np.ceil(xp[fin].max())) + 2, nx)
            y0, y1 = max(int(np.floor(yp[fin].min())) - 1, 0), min(int(np.ceil(yp[fin].max())) + 2, ny)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            sub = np.asarray(c["cube"][:, y0:y1, x0:x1], np.float32)
            det[tag] = reproject(sub, yp - y0, xp - x0)
        if "this" not in det:
            return None
        if "prev" in det:
            pr, th = detrend_joint(det["prev"], det["this"])
            det = dict(prev=pr, this=th)
        else:
            det["this"] = detrend_cube(det["this"])
        out = np.full((len(mjd), n, n), np.nan, np.float32)
        for i, m in enumerate(mjd):
            for tag in ("this", "prev"):
                if tag not in det:
                    continue
                dt = np.abs(self.c[tag]["mjd"] - float(m)) * 86400.0
                j = int(np.argmin(dt))
                if dt[j] < 2.0:
                    out[i] = det[tag][j]
                    break
        return out


def _wcs(header: dict):
    from .carry import _celestial_wcs
    return _celestial_wcs(header)


# ----------------------------------------------------------------------------------------------- plots
def plot_vpanels(path: str, rows: list, pix_arcmin: float, title: str) -> None:
    """rows: [(label, {before, during, after, diff})]; the same 20" grid for every row."""
    plt = P._plt()
    names = ("before", "during", "after", "diff")
    labels = {"before": "before", "during": "during", "after": "after", "diff": "dur.−½(bef.+aft.)"}
    head = 0.27 + 0.2 * title.count("\n")
    fig_h = 2.55 * len(rows) + 0.08 + head
    fig, ax = plt.subplots(len(rows), 4, figsize=(9.6, fig_h), squeeze=False)
    for r, (tag, ims) in enumerate(rows):
        dur = ims.get("during") if ims else None
        n = CUT_PX
        c = n // 2
        if dur is not None and np.isfinite(dur).any():
            cc = dur[c - 2:c + 3, c - 2:c + 3]
            v = float(np.nanmax(cc)) if np.isfinite(cc).any() else 0.0
            v = max(v, float(np.nanpercentile(np.abs(dur), 99.5)), 1e-4)
        else:
            v = 1e-3
        half = n * pix_arcmin / 2
        for k, nm in enumerate(names):
            a = ax[r, k]
            im = ims.get(nm) if ims else None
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
                    sg = SP._rstd_outside(np.asarray(im, float), 6.0) * 1e3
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
    fig.tight_layout(rect=(0, 0, 1, 1.0 - 0.27 / fig_h))
    fig.savefig(path, dpi=90)
    plt.close(fig)


def plot_vlc(path: str, e: dict, mjd: np.ndarray, n_carry: int, i_lc=None, inj_planes=None) -> None:
    """V light curve WITH its sign (true mJy) and, when available, the I residual light curve at the same pixel."""
    plt = P._plt()
    import matplotlib.dates as mdates
    sgn = int(e["sign"])
    lc = e["_lc_true"] * 1e3 * sgn
    tt = P._mdates(mjd)
    dt = TINT_S / 86400.0
    fig, a = plt.subplots(figsize=(4.2, 1.9))
    a0, b0 = e["_a0"], e["_b0"]
    a.axvspan(P._mdates([mjd[a0] - dt / 2])[0], P._mdates([mjd[b0 - 1] + dt / 2])[0], color="#f4d03f", alpha=0.5, lw=0)
    if n_carry > 0:
        a.axvspan(tt[0] - dt / 2, P._mdates([mjd[n_carry - 1] + dt / 2])[0], color="#d5d8dc", alpha=0.6, lw=0)
    if inj_planes is not None:
        ia, ib = max(inj_planes[0], 0), min(inj_planes[1], len(mjd))
        if ib > ia:
            a.axvspan(P._mdates([mjd[ia] - dt / 2])[0], P._mdates([mjd[ib - 1] + dt / 2])[0], ymin=0, ymax=0.05,
                      color="#7d3c98", lw=0)
    a.axhline(0, color="#999", lw=0.5)
    if i_lc is not None and np.isfinite(i_lc).any():
        a.plot(tt, i_lc, "-", lw=0.8, color="#7f8c8d", label="I (residual)")
    a.plot(tt, lc, "-", lw=0.9, color="#1b3a5c", label="V")
    c = np.arange(len(lc)) < n_carry
    a.plot(tt[~c], lc[~c], "o", ms=2.6, color="#1b3a5c")
    if c.any():
        a.plot(tt[c], lc[c], "o", ms=2.6, mfc="white", mec="#1b3a5c", mew=0.8)
    a.axhline(sgn * e["s_true_mjy"], color="#c0392b", lw=0.6, ls="--")
    a.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    a.set_xlabel("UTC", fontsize=7)
    a.set_ylabel("mJy (beam-corr.)", fontsize=7)
    a.tick_params(labelsize=6)
    a.legend(fontsize=5.5, frameon=False, loc="best")
    a.set_title(f"Stokes {'+' if sgn > 0 else '−'}V at the peak pixel; yellow: span {e['duration_s']:.0f} s, "
                f"{sgn * e['s_true_mjy']:+.1f} mJy (red dashed)"
                + (f"; grey (open): previous chunk's last {n_carry} integrations" if n_carry > 0 else "")
                + ("; purple: injected" if inj_planes else ""), fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _step(lc, span, before, after):
    v = SP.window_step(np.asarray(lc, float), span, before, after)
    return None if v is None or not np.isfinite(v) else float(v)


# ----------------------------------------------------------------------------------------------- run
def run(ctx: dict) -> dict:
    T_start = time.time()
    cfg = ctx["cfg"]
    sv = vcfg(cfg)
    cs = search_cfg(cfg)
    cp = cfg.get("products", {}) or {}
    fwhm = float(cfg.get("imaging", {}).get("pb_fwhm_deg_at_1405", 3.4))
    tint = float(cs.get("tint_s", TINT_S))
    n_threads = int(sv.get("threads_per_worker") or (cfg.get("h20") or {}).get("threads_per_worker", 12))
    outdir, key, stamp = ctx["outdir"], ctx["key"], ctx["stamp"]
    cube = np.asarray(ctx["cube"], np.float32)
    n_carry = int(ctx.get("n_carry") or 0)
    mjd = np.asarray(ctx["mjd"], float)
    T = cube.shape[0]
    assert mjd.size == T, (mjd.size, T)
    plane_src = list(ctx.get("plane_src") or [("this", i - n_carry) for i in range(T)])
    fluxscale = P._fluxscale(ctx.get("fluxscale"))
    geom = Geometry(ctx["header"], mjd, n_carry, fwhm, phase_mjd_mid=ctx.get("phase_mjd_mid"))

    # ---- two-sided detection, grouping
    evs, noise, sstat, dets, neg = signed_events(cube, n_carry, geom, fluxscale, cs, n_threads, ctx.get("test_kw"),
                                                 tint, fwhm)
    cubes = {1: cube, -1: neg}
    inj = ctx.get("injection")
    pinj = ctx.get("prev_injection")
    tw = sign_twins(evs, max(float(cs.get("same_pos_arcmin", 3)), 3.0), float(sv.get("twin_max_ratio", 0.7)),
                    2 * max(int(w) for w in sv["widths"]))
    twins = []
    for j, k in tw.items():
        evs[j]["checks"] = dict(tested=False, reasons=["sign_twin"], twin_snr=evs[k]["snr"],
                                twin_ra=evs[k]["ra"], twin_dec=evs[k]["dec"])
        twins.append(evs[j])
    evs = [e for j, e in enumerate(evs) if j not in tw]
    sstat["n_sign_twins"] = len(twins)
    pext = [pinj] if pinj else None
    sigma_mjy, sigma_true = noise_summary(noise, fluxscale)
    t_detect = time.time() - T_start
    _say(ctx, f"detect V: {len(dets)} raw detections (+{sstat['n_raw_plus']} / -{sstat['n_raw_minus']}; steps "
              f"{sstat['step_plus']} +V / {sstat['step_minus']} -V) -> {sstat['n_after_merge']} after sidelobe merge -> "
              f"{len(evs)} events ({sstat['n_events_plus']} +V, {sstat['n_events_minus']} -V) ({t_detect:.1f} s); "
              f"sigma_mjy {sigma_mjy}")

    # ---- V visibility spectra at the event positions + the auto-reject tests that apply to V
    max_plot = int(cp.get("max_plot_events", 60))
    n_sb = int(cp.get("n_subbands", 16))
    rej = SP.reject_cfg(cfg)
    spec_evs = sorted(evs, key=lambda e: -e["snr"])[:max_plot]
    spec_res, t_spec = None, 0.0
    if spec_evs:
        try:
            spec_res = SP.cube_spectra(plane_src, ctx.get("ms") or {}, {"this": "DATA", "prev": "DATA"},
                                       [(e["ra"], e["dec"]) for e in spec_evs], n_threads,
                                       briggs=SP.briggs_from_cfg(cfg.get("imaging", {})), stokes="V")
            t_spec = spec_res["timing_s"]
        except Exception as ex:                                     # no spectra -> no tests: keep every event
            log.exception("%s: V spectra failed", key)
            spec_res = dict(error=f"{type(ex).__name__}: {ex}")
    G.annotate_planets(evs, float(cs.get("planet_annotate_arcmin", G.PLANET_ANNOTATE_ARCMIN)))
    G.annotate_pulsars(evs, float(cs.get("pulsar_annotate_arcmin", G.PULSAR_ANNOTATE_ARCMIN)))
    rejected: list = []
    psf_obj = G.PSF.from_fits(ctx.get("psf_fits"))
    if spec_res is not None and spec_res.get("flux") is not None:
        freq = spec_res["freq"]
        for k, e in enumerate(spec_evs):
            e["_spec_k"] = k
            e["_pbf"] = G.pb_gauss(geom.r_beam(e["ra"], e["dec"], mjd)[:, None], freq[None, :], fwhm)
            # x sign: the event's orientation (positive), as its image light curve
            e["_ftrue"] = e["sign"] * spec_res["flux"][k] / fluxscale / np.maximum(e["_pbf"], 1e-6) * 1e3
            (ba, bb), (aa, ab) = P.side_windows(e["_a0"], e["_b0"], T)
            try:
                e["checks"] = SP.event_checks(e["_ftrue"], spec_res["wsum"], e["_lc_true"] * 1e3, (e["_a0"], e["_b0"]),
                                              (ba, bb), (aa, ab), freq, spec_res.get("have"), n_sb, rej)
            except Exception as ex:                                 # a failed test never rejects
                log.exception("%s: auto-reject tests failed", key)
                e["checks"] = dict(tested=False, reasons=[], error=f"{type(ex).__name__}: {ex}")
    if rej["enabled"]:
        mv = rej["moving"]
        if mv.get("enabled") and evs:
            prev = moving_support(ctx, mv, sv)
            tracks = G.moving_events([dict(t_s=parse_utc(e["utc_peak"]).timestamp(), ra=e["ra"], dec=e["dec"],
                                           snr=e["snr"]) for e in evs], prev, mv["min_n"], mv["tol_arcmin"],
                                     mv["v_deg_min"], bool(mv.get("iterate", True)))
            for k, t in tracks.items():
                ch = evs[k].setdefault("checks", dict(tested=False, reasons=[]))
                ch.setdefault("reasons", []).append("moving")
                ch["track"] = t
        vrej = sv["reject"]
        for e in evs:                         # V-only tests: elongated (sidelobe spokes), weak_in_vis
            e["_elongation"] = G.event_elongation(e, cubes[e["sign"]], psf_obj)
            extra = v_extra_reasons(e, vrej)
            ch = e.setdefault("checks", dict(tested=False, reasons=[]))
            ch["elongation"] = e["_elongation"]
            if extra:
                ch.setdefault("reasons", []).extend(extra)
        match_injection_signed(evs, inj, n_carry, extra=pext)
        for e in evs:
            if G.exempt_reason(e) and (e.get("checks") or {}).get("reasons"):
                e["checks"]["exempt"] = G.exempt_reason(e)
        rejected = [e for e in evs if (e.get("checks") or {}).get("reasons") and not G.exempt_reason(e)]
        evs = [e for e in evs if not ((e.get("checks") or {}).get("reasons") and not G.exempt_reason(e))]
    rejected += twins                         # never exempt: the parent event carries the detection
    recovered, inj_k = match_injection_signed(evs, inj, n_carry, extra=pext)
    max_ev = int(sv.get("max_events_per_chunk", cp.get("max_events_per_chunk", 0)) or 0)
    n_rank = 0
    if max_ev > 0 and len(evs) > max_ev:
        order = sorted(range(len(evs)), key=lambda k: -evs[k]["snr"])
        injs = {k for k, e in enumerate(evs) if e.get("injection")}
        keep = set(order[:max_ev]) | injs
        for k in order:
            if k not in keep:
                evs[k].setdefault("checks", dict(tested=False, reasons=[])).setdefault("reasons", []).append("rank")
                rejected.append(evs[k])
                n_rank += 1
        evs = [evs[k] for k in sorted(keep)]
        recovered, inj_k = match_injection_signed(evs, inj, n_carry, extra=pext)
    # names: event ids <key>_V_<n> (unique against the I events <key>_<n>); candidate-style names SV...
    for k, e in enumerate(sorted(evs, key=lambda e: -e["snr"])):
        e["event_id"] = f"{key}_V_{k}"
        e["stamp"] = stamp
        e["name"] = "SV" + G.cand_name(e["utc_peak"], e["ra"], e["dec"])[2:]
    for e in rejected:
        e.setdefault("stamp", stamp)
    for sgn in (1, -1):                       # informational annotations on the sign-flipped cube
        sub = [e for e in evs if e["sign"] == sgn]
        if sub:
            G.annotate(sub, cubes[sgn], geom, fluxscale, psf_obj, ctx.get("bright_sources"))
    try:
        nv = G.nvss(40)
    except Exception:
        nv = None
    for e in evs + rejected:
        e["stokes"] = "V"
        e["v_app_mjy"] = round(e["sign"] * e["s_app_mjy"], 2)
        e["v_true_mjy"] = round(e["sign"] * e["s_true_mjy"], 2)
        e["leakage"] = leakage_label(e, geom, fluxscale, sv["leakage"], nv) if nv is not None else None

    # ---- products
    T1 = time.time()
    icubes = ctx.get("i_cubes")
    if callable(icubes) and not isinstance(icubes, ICubes):
        icubes = icubes() if evs else None                        # lazy: the worker may wait for the I cube
    max_full = int(cp.get("max_full_events", 10))
    full_ids = {e["event_id"] for e in sorted(evs, key=lambda e: -e["snr"])[:max_full]}
    plot_ids = {e["event_id"] for e in sorted(evs, key=lambda e: -e["snr"])[:max_plot]}
    for e in sorted(evs, key=lambda e: -e["snr"]):
        eid = e["event_id"]
        sgn = int(e["sign"])
        files = dict(panels=f"{eid}_panels.png", lc=f"{eid}_lc.png", sblc=None, spec=None, npz=None, outriggers=False)
        if eid not in plot_ids:
            e["files"] = dict(files, panels=None, lc=None)
            continue
        errors = {}
        cb = cubes[sgn]
        x, y, a0, b0 = e["_x"], e["_y"], e["_a0"], e["_b0"]
        (ba, bb), (aa, ab) = P.side_windows(a0, b0, T)
        core = dict(before=P.mean_planes(cb, ba, bb, x, y), during=P.mean_planes(cb, a0, b0, x, y),
                    after=P.mean_planes(cb, aa, ab, x, y))
        core["diff"] = P._diff(core["during"], core["before"], core["after"])
        npz = dict(core_before=core["before"], core_during=core["during"], core_after=core["after"],
                   core_diff=core["diff"], sign=np.array(sgn))
        irow, i_lc_true = None, None
        if icubes is not None and icubes.available:
            try:
                ist = icubes.stack(geom, x, y, mjd)
                if ist is not None:
                    irow = dict(before=P.mean_planes(ist, ba, bb, CUT_PX // 2, CUT_PX // 2),
                                during=P.mean_planes(ist, a0, b0, CUT_PX // 2, CUT_PX // 2),
                                after=P.mean_planes(ist, aa, ab, CUT_PX // 2, CUT_PX // 2))
                    irow["diff"] = P._diff(irow["during"], irow["before"], irow["after"])
                    ifs = icubes.fluxscale() or fluxscale
                    i_lc_app = ist[:, CUT_PX // 2, CUT_PX // 2].astype(float)
                    i_lc_true = i_lc_app / ifs / np.maximum(e["_pb_t"], 1e-6) * 1e3
                    st_ = _step(i_lc_true, (a0, b0), (ba, bb), (aa, ab))
                    e["i_true_mjy"] = None if st_ is None else round(st_, 2)
                    e["i_fluxscale"] = round(float(ifs), 4)
                    npz.update(i_before=irow["before"], i_during=irow["during"], i_after=irow["after"],
                               i_diff=irow["diff"], i_lc_app_jy=i_lc_app, i_lc_true_mjy=i_lc_true)
            except Exception as ex:
                log.exception("%s: I products failed", eid)
                errors["i_products"] = f"{type(ex).__name__}: {ex}"
        if "i_true_mjy" not in e:
            e["i_true_mjy"] = None
        title = (f"{e['name']}  Stokes {'+' if sgn > 0 else '−'}V  S/N {e['snr']:.1f}  {sgn * e['s_true_mjy']:+.1f} mJy "
                 f"(beam-corr.)  {e['duration_s']:.0f} s  w={e['window_s']:.0f} s {e['stat']}"
                 + ("  [injection]" if e.get("injection") else "")
                 + (f"\nleakage? NVSS {e['leakage']['name']} {e['leakage']['sep_arcmin']:.1f}': |V|/I "
                    f"{e['leakage']['v_over_i']:.3f}" if (e.get("leakage") or {}).get("label") else "")
                 + (f"\nI residual at the V span: {e['i_true_mjy']:+.1f} mJy" if e.get("i_true_mjy") is not None else ""))
        try:
            plot_vpanels(os.path.join(outdir, files["panels"]),
                         [(f"V×{sgn:+d}", core), ("I resid.", irow)], geom.pix_arcmin, title)
        except Exception as ex:
            log.exception("%s: panels failed", eid)
            errors["panels"] = str(ex)
            files["panels"] = None
        inj_planes = None
        if e.get("injection") and inj and int(np.sign(float(inj.get("sign", 1)))) == sgn:
            inj_planes = (n_carry + int(inj.get("t0", 0)), n_carry + int(inj.get("t0", 0)) + int(inj.get("nint", 1)))
        try:
            plot_vlc(os.path.join(outdir, files["lc"]), e, mjd, n_carry, i_lc_true, inj_planes)
        except Exception as ex:
            log.exception("%s: lc failed", eid)
            errors["lc"] = str(ex)
            files["lc"] = None
        npz.update(lc_app_jy=e["_lc"], lc_true_mjy=e["_lc_true"] * 1e3, v_lc_true_mjy=sgn * e["_lc_true"] * 1e3,
                   pb_t=e["_pb_t"], mjd=mjd, span=np.array([a0, b0]), before=np.array([ba, bb]),
                   after=np.array([aa, ab]), n_carry=n_carry, xy=np.array([x, y]))
        if eid in full_ids and e.get("_ftrue") is not None:
            try:
                fl = spec_res["flux"][e["_spec_k"]]
                freq = spec_res["freq"]
                pbf, ftrue = e["_pbf"], e["_ftrue"]
                off = list(range(ba, bb)) + list(range(aa, ab))
                sm = SP.summarise(ftrue, spec_res["wsum"], freq, (a0, b0), off, n_sb, int(cp.get("spectra_bin_ch", 8)))
                files.update(sblc=f"{eid}_sblc.png", spec=f"{eid}_spec.png")
                P.plot_sblc(os.path.join(outdir, files["sblc"]), e, sm, mjd, n_carry)
                P.plot_spec(os.path.join(outdir, files["spec"]), e, sm)
                lag, lag_c = P.vis_image_lag(ftrue, spec_res["wsum"], e["_lc_true"] * 1e3)
                if lag not in (0, None):
                    errors["vis_image_lag"] = (f"V visibility light curve best matches the image light curve shifted by "
                                               f"{lag:+d} plane(s) (corr {lag_c:.2f})")
                e["spectrum"] = dict(vis_lag=lag, on_mjy=P._finite_or_none(sm["on_mjy"]),
                                     off_mjy=P._finite_or_none(sm["off_mjy"]), alpha=P._finite_or_none(sm["alpha"]),
                                     alpha_err=P._finite_or_none(sm["alpha_err"]), n_on=int(len(sm["on_planes"])),
                                     n_off=int(len(sm["off_planes"])))
                npz.update(freq=freq, vis_flux_app_jy=(sgn * fl).astype(np.float32),
                           vis_wsum=spec_res["wsum"].astype(np.float32), vis_flux_true_mjy=ftrue.astype(np.float32),
                           pb_tf=pbf.astype(np.float32), sb_true_mjy=sm["sb"], sb_freq=sm["sb_freq"],
                           bin_freq=sm["bin_freq"], on_spec=sm["on"], off_spec=sm["off"], on_err=sm["on_err"],
                           on_planes=sm["on_planes"], off_planes=sm["off_planes"], vis_have=spec_res["have"])
            except Exception as ex:
                log.exception("%s: spectral products failed", eid)
                errors["spectra"] = f"{type(ex).__name__}: {ex}"
                files.update(sblc=None, spec=None)
        elif eid in full_ids and spec_res is not None and spec_res.get("error"):
            errors["spectra"] = spec_res["error"]
        if eid in full_ids:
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
    rej_counts = {r: sum(1 for e in rejected if r in e["checks"]["reasons"])
                  for r in ("narrowband", "not_in_vis", "elongated", "weak_in_vis", "moving", "rank", "sign_twin")}
    P._write_rejected(outdir, rejected, dict(rej, stokes="V", v_reject=sv["reject"]), stamp)
    _patch_rejected(outdir, rejected)
    if rejected:
        _say(ctx, f"auto-reject: dropped {len(rejected) - n_rank} of {len(evs) + len(rejected)} V events (narrowband "
                  f"{rej_counts['narrowband']}, not_in_vis {rej_counts['not_in_vis']}, elongated {rej_counts['elongated']}, "
                  f"weak_in_vis {rej_counts['weak_in_vis']}, moving {rej_counts['moving']}, "
                  f"opposite-sign twins {rej_counts['sign_twin']}); "
                  f"{n_rank} more beyond the brightest {max_ev}"
                  + ("; THE INJECTION WAS REJECTED" if any(e.get("injection") for e in rejected) else ""))
    out_evs = [P._clean_event(e) for e in sorted(evs, key=lambda e: -e["snr"])]
    tmp = os.path.join(outdir, "events.json.tmp")
    with open(tmp, "w") as f:
        json.dump(out_evs, f, indent=1)
    os.replace(tmp, os.path.join(outdir, "events.json"))
    i_inj = (ctx.get("job") or {}).get("injection")
    res = dict(n_detections=int(sum(e["n_det"] for e in evs)), n_detections_raw=len(dets), n_events=len(evs),
               n_events_plus=sum(1 for e in evs if e["sign"] > 0), n_events_minus=sum(1 for e in evs if e["sign"] < 0),
               n_vetoed=len(rejected), rejected=dict(n=len(rejected), **rej_counts), sigma_mjy=sigma_mjy,
               sigma_true_centre_mjy=sigma_true, signed_detection=sstat,
               injection_recovered=(None if not inj else bool(recovered)),
               injection_event=(evs[inj_k]["event_id"] if inj_k is not None else None),
               prev_injection=_prev_inj(evs, rejected, pinj, n_carry),
               i_injection_in_v=(bool(unsigned_hit(evs + rejected, _i_inj_planes(i_inj), n_carry)) if i_inj else None),
               timings=dict(detect=round(t_detect, 1), products=round(t_products, 1), spectra=round(t_spec, 1)))
    if inj and inj_k is not None:
        ie = evs[inj_k]
        res["injection_measured"] = dict(s_true_mjy=ie["s_true_mjy"], v_true_mjy=ie["v_true_mjy"],
                                         duration_s=ie["duration_s"], snr=ie["snr"], sign=ie["sign"],
                                         sep_arcmin=round(float(ang_sep_deg(ie["ra"], ie["dec"], inj["ra"], inj["dec"])) * 60, 2))
    _say(ctx, f"products V: {len(evs)} events ({len(full_ids)} full), detect {t_detect:.1f} s, products {t_products:.1f} s "
              f"(spectra {t_spec:.1f} s)" + (f"; V injection recovered: {res['injection_recovered']}" if inj else ""))
    return res


def _i_inj_planes(i_inj):
    return dict(i_inj, sign=1) if isinstance(i_inj, dict) else None


def _prev_inj(evs, rejected, pinj, n_carry):
    if not pinj:
        return None
    s = 1 if float(pinj.get("sign", 1)) >= 0 else -1
    hit = [i for i, e in enumerate(evs) if e["sign"] == s and G._injection_hit(e, pinj, n_carry, 3.0)]
    rhit = [i for i, e in enumerate(rejected) if e["sign"] == s and G._injection_hit(e, pinj, n_carry, 3.0)]
    best = max(hit, key=lambda i: evs[i]["snr"]) if hit else None
    rb = max(rhit, key=lambda i: rejected[i]["snr"]) if rhit else None
    for i in hit:
        evs[i]["injection"] = True
    return dict(id=pinj.get("id"), t0=pinj.get("t0"), nint=pinj.get("nint"), sign=s, recovered=best is not None,
                event_id=evs[best].get("event_id") if best is not None else None,
                snr=evs[best].get("snr") if best is not None else None, rejected_match=rb is not None,
                rejected_reasons=((rejected[rb].get("checks") or {}).get("reasons") if rb is not None else None))


def _patch_rejected(outdir: str, rejected: list) -> None:
    """rejected.json entries gain stokes / sign (products._write_rejected writes the I fields)."""
    p = os.path.join(outdir, "rejected.json")
    try:
        js = json.load(open(p))
        by = sorted(rejected, key=lambda e: -e["snr"])
        for d, e in zip(js.get("events", []), by):
            d["stokes"] = "V"
            d["sign"] = int(e["sign"])
            d["name"] = "SV" + str(d.get("name", ""))[2:]
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump(js, f, indent=1)
        os.replace(tmp, p)
    except Exception:                                           # bookkeeping only
        log.exception("could not patch %s", p)


def _say(ctx: dict, msg: str) -> None:
    log.info("%s: %s", ctx.get("key"), msg)
    f = ctx.get("log")
    if callable(f):
        try:
            f(msg)
        except Exception:
            pass
