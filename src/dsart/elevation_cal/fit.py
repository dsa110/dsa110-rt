"""Forward-modelled beam fits -> per-antenna elevation offsets.

Model for the (reference r, dish i) baseline, per integration j:

    m_j = c + a * < exp(-(E_i - E_src - delta)^2 / (2 s^2) - dH^2 / s^2) >_j

* ``E_i`` - dish i's REPORTED elevation (1 Hz telemetry; settled values,
  linear ramps across the brief moves);
* ``E_src`` - the source's elevation in the meridian plane,
  ``90 - lat + atan(tan(dec_app) / cos(HA))`` (= its transit elevation at
  HA 0), ``dH = asin(cos(dec_app) sin(HA))`` its offset across it;
* ``<.>_j`` - average over the 12.9 s integration (so integrations that
  straddle a step are modelled, not discarded);
* the voltage-beam width ``s`` (~2.0 deg) is shared by both axes; the
  hour-angle term is the product of both dishes' voltage beams, hence
  ``dH^2 / s^2`` (measured on the 2026-12-02 0521+166 transit with the
  dishes still: s = 2.02 deg from the HA drift alone).

``delta`` is the reported-minus-true elevation at the beam peak, i.e. the
correction to ADD to the LabJack ``collim`` term.

Data are the real part of the bandpass-calibrated band averages (phase
~0 after calibration), which is unbiased in the beam wings where |V| is
not. Fit 1 uses everything; fit 2 only the main lobe (|E - E_src - delta|
<= ``main_lobe_deg``). Per band and per polarisation, then combined.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .reduce import Reduced

SUBSAMPLE_S = 1.0


@dataclass
class AntTelemetry:
    """1 Hz ``/mon/ant/N`` samples for one antenna."""
    t_mjd: np.ndarray
    el: np.ndarray
    state: np.ndarray            # drv_state: 0 halt, 1 seek, 2 acquired

    #: antenna-control.lua reports the mean of the last 90 x 25 ms readings,
    #: i.e. the position ~1.1 s earlier while the dish is moving.
    REPORT_LAG_S = 1.125

    def profile(self, t_mjd: np.ndarray, lag_s: Optional[float] = None) -> np.ndarray:
        """Elevation at ``t_mjd`` from every 1 Hz reading (settled or not;
        dishes spend ~half of a 0.4-deg-step slew seeking/overshooting),
        advanced by the report lag, linearly interpolated, held at the ends."""
        lag = self.REPORT_LAG_S if lag_s is None else lag_s
        t, e = self.t_mjd, self.el
        good = np.isfinite(e) & np.isfinite(t)
        if not good.any():
            return np.full(np.shape(t_mjd), np.nan)
        t, e = t[good], e[good]
        o = np.argsort(t)
        return np.interp(t_mjd, t[o] - lag / 86400.0, e[o])

    def settled_fraction(self, t0: float, t1: float) -> float:
        m = (self.t_mjd >= t0) & (self.t_mjd <= t1)
        return float((self.state[m] == 2).mean()) if m.any() else 0.0


@dataclass
class FitResult:
    ok: bool
    reason: str
    delta: float = float("nan")
    delta_err: float = float("nan")
    width: float = float("nan")
    amp: float = float("nan")
    offset: float = float("nan")
    snr: float = float("nan")
    chi2r: float = float("nan")
    n: int = 0


@dataclass
class QC:
    min_snr: float = 10.0              # fitted peak / median per-integration noise
    max_delta_err: float = 0.1         # deg
    width_range: Tuple[float, float] = (1.4, 3.0)
    max_abs_delta: float = 1.5         # deg (combine mode: a correction; reset: use ~3)
    edge_margin_deg: float = 0.4       # peak must be this far inside the visited range
    max_chi2r: float = 6.0             # contamination guard
    main_lobe_deg: float = 3.5
    band_tol_deg: float = 0.12         # band peak vs median of bands
    band_tol_sigma: float = 4.0
    pol_tol_deg: float = 0.5           # |A - B|
    ref_tol_deg: float = 0.3           # between the two reference baselines
    min_settled_frac: float = 0.2      # sanity only: dishes seek ~half of a slew


def _source_track(dec_app_deg: np.ndarray, ha_deg: np.ndarray, lat_deg: float
                  ) -> Tuple[np.ndarray, np.ndarray]:
    d, h = np.radians(dec_app_deg), np.radians(ha_deg)
    e_src = 90.0 - lat_deg + np.degrees(np.arctan2(np.tan(d), np.cos(h)))
    dh = np.degrees(np.arcsin(np.cos(d) * np.sin(h)))
    return e_src, dh


class ModelGrid:
    """Sub-sampled geometry for one antenna over the fitted integrations."""

    def __init__(self, t_int: np.ndarray, int_time_s: float, tel: AntTelemetry,
                 times_mjd: np.ndarray, ha_deg: np.ndarray, dec_app_deg: np.ndarray,
                 lat_deg: float):
        k = max(3, int(round(int_time_s / SUBSAMPLE_S)))
        off = (np.arange(k) + 0.5) / k - 0.5                    # in units of the integration
        ts = t_int[:, None] + off[None, :] * int_time_s / 86400.0
        self.E = tel.profile(ts)
        ha = np.interp(ts, times_mjd, ha_deg)
        dec = np.interp(ts, times_mjd, dec_app_deg)
        self.Es, self.dH = _source_track(dec, ha, lat_deg)
        self.Erel = self.E - self.Es                            # reported - source

    def model(self, p: np.ndarray, rows: np.ndarray) -> np.ndarray:
        a, delta, s, c = p
        x = self.Erel[rows] - delta
        return c + a * np.exp(-x * x / (2 * s * s) - self.dH[rows] ** 2 / (s * s)).mean(axis=1)


def fit_one(grid: ModelGrid, y: np.ndarray, sig: np.ndarray, qc: QC,
            visited: Tuple[float, float]) -> FitResult:
    """Fit one series (real part of a band average) for one antenna."""
    from scipy.optimize import least_squares

    rows = np.nonzero(np.isfinite(y) & np.isfinite(sig) & (sig > 0)
                      & np.isfinite(grid.Erel).all(axis=1))[0]
    if rows.size < 12:
        return FitResult(False, "too_few_points", n=int(rows.size))
    erel = grid.Erel[rows].mean(axis=1)
    # initial guess: peak of a 3-point running mean
    order = np.argsort(erel)
    ys = np.convolve(y[rows][order], np.ones(3) / 3, mode="same")
    d0 = float(erel[order][int(np.nanargmax(ys))])
    a0 = max(float(np.nanmax(ys)), 0.1)
    p0 = np.array([a0, d0, 2.0, 0.0])
    lo = np.array([0.0, visited[0] - 1.0, 0.8, -1.0])
    hi = np.array([50.0, visited[1] + 1.0, 5.0, 1.0])

    def run(sel, p_init):
        def res(p):
            return (y[sel] - grid.model(p, sel)) / sig[sel]
        return least_squares(res, np.clip(p_init, lo + 1e-6, hi - 1e-6), bounds=(lo, hi),
                             loss="soft_l1", f_scale=3.0, x_scale=[0.3, 0.3, 0.3, 0.05])

    try:
        r1 = run(rows, p0)
        sel = rows[np.abs(grid.Erel[rows].mean(axis=1) - r1.x[1]) <= qc.main_lobe_deg]
        r = run(sel, r1.x) if sel.size >= 10 else r1
        if sel.size < 10:
            sel = rows
    except Exception as exc:                                        # noqa: BLE001
        return FitResult(False, f"fit_error:{type(exc).__name__}", n=int(rows.size))
    resid = (y[sel] - grid.model(r.x, sel)) / sig[sel]
    dof = max(1, sel.size - 4)
    chi2r = float(np.sum(resid ** 2) / dof)
    try:
        J = r.jac
        cov = np.linalg.inv(J.T @ J) * max(chi2r, 1.0)
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        err = np.full(4, np.nan)
    a, delta, s, c = map(float, r.x)
    # detection significance: peak over the per-integration noise (a / err(a)
    # is deflated by the a-s-c covariance and rejected good fits)
    noise = float(np.median(sig[sel]))
    snr = a / noise if noise > 0 else float("nan")
    out = FitResult(True, "ok", delta=delta, delta_err=float(err[1]), width=s, amp=a,
                    offset=c, snr=float(snr), chi2r=chi2r, n=int(sel.size))
    if not r.success:
        out.ok, out.reason = False, "no_convergence"
    elif not np.isfinite(snr) or snr < qc.min_snr:
        out.ok, out.reason = False, "low_snr"
    elif not (qc.width_range[0] <= s <= qc.width_range[1]):
        out.ok, out.reason = False, "bad_width"
    elif not (visited[0] + qc.edge_margin_deg <= delta <= visited[1] - qc.edge_margin_deg):
        out.ok, out.reason = False, "peak_at_edge"
    elif not np.isfinite(out.delta_err) or out.delta_err > qc.max_delta_err:
        out.ok, out.reason = False, "poor_precision"
    elif chi2r > qc.max_chi2r:
        out.ok, out.reason = False, "high_chi2"
    elif abs(delta) > qc.max_abs_delta:
        out.ok, out.reason = False, "offset_too_large"
    return out


@dataclass
class AntennaResult:
    ant: int
    ok: bool
    reason: str
    delta: float = float("nan")
    delta_err: float = float("nan")
    per_ref: Dict[str, Dict[str, object]] = field(default_factory=dict)
    bands_used: List[str] = field(default_factory=list)
    settled_frac: float = float("nan")

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _combine_bands(red: Reduced, i: int, p: int, good: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse-variance mean of the chosen bands' series for baseline i, pol p."""
    v = red.vb[i][:, good, p].real                                  # (nt, nb)
    s = red.sigma[i][:, good, p]
    w = np.where(np.isfinite(v) & np.isfinite(s) & (s > 0), 1.0 / np.maximum(s, 1e-12) ** 2, 0.0)
    ws = w.sum(axis=1)
    y = np.where(ws > 0, np.nansum(np.where(w > 0, v, 0.0) * w, axis=1) / np.maximum(ws, 1e-30), np.nan)
    sig = np.where(ws > 0, 1.0 / np.sqrt(np.maximum(ws, 1e-30)), np.nan)
    return y, sig


def fit_all(red: Reduced, telemetry: Dict[int, AntTelemetry], refs: Sequence[int],
            dec_app_deg: np.ndarray, lat_deg: float, slew_window_mjd: Tuple[float, float],
            qc: Optional[QC] = None, pad_s: float = 0.0
            ) -> Tuple[Dict[int, AntennaResult], Dict[str, object]]:
    """Fit every (antenna, reference, polarisation), test each band for
    contamination, and combine into one offset per antenna."""
    qc = qc or QC()
    refs = [int(r) for r in refs]
    t0 = slew_window_mjd[0] - pad_s / 86400.0
    t1 = slew_window_mjd[1] + pad_s / 86400.0
    tsel = np.nonzero((red.times_mjd >= t0) & (red.times_mjd <= t1))[0]
    nb = len(red.band_edges) - 1
    bnames = red.band_names()
    pol_names = ["B" if p == -5 else "A" if p == -6 else str(p) for p in red.pols]
    band_fail_counts = np.zeros(nb, int)
    band_tested = 0
    results: Dict[int, AntennaResult] = {}
    detail: Dict[str, object] = {"pols": pol_names, "bands": bnames, "series": {}}

    for ant in sorted(set(int(a) for a in red.ant) - set(refs)):
        tel = telemetry.get(ant)
        if tel is None or tel.t_mjd.size == 0:
            results[ant] = AntennaResult(ant, False, "no_telemetry")
            continue
        sf = tel.settled_fraction(*slew_window_mjd)
        grid = ModelGrid(red.times_mjd[tsel], red.int_time_s, tel, red.times_mjd,
                         red.ha_deg, dec_app_deg, lat_deg)
        erel_int = np.nanmean(grid.Erel, axis=1)
        visited = (float(np.nanmin(erel_int)), float(np.nanmax(erel_int))) \
            if np.isfinite(erel_int).any() else (0.0, 0.0)
        per_ref: Dict[str, Dict[str, object]] = {}
        ref_vals: List[Tuple[float, float, int]] = []
        bands_used_all: List[str] = []
        for ref in refs:
            idx = np.nonzero((red.ant == ant) & (red.ref == ref))[0]
            if idx.size == 0:
                continue
            i = int(idx[0])
            pol_out: Dict[str, object] = {}
            pol_vals: List[Tuple[float, float]] = []
            for p in range(len(red.pols)):
                # 1. each band alone
                band_fits = [fit_one(grid, red.vb[i, tsel, k, p].real, red.sigma[i, tsel, k, p],
                                     qc, visited) for k in range(nb)]
                full = fit_one(grid, red.vb[i, tsel, nb, p].real, red.sigma[i, tsel, nb, p],
                               qc, visited)
                ok_b = [k for k, f in enumerate(band_fits) if f.ok]
                contaminated: List[int] = []
                if ok_b:
                    med = float(np.median([band_fits[k].delta for k in ok_b]))
                    for k, f in enumerate(band_fits):
                        tol = max(qc.band_tol_deg, qc.band_tol_sigma * (f.delta_err if f.ok else 0.0))
                        # a band that fails while others fit, or disagrees with them,
                        # is contaminated (RFI) - whatever the failing check was
                        if not f.ok and f.reason != "too_few_points":
                            contaminated.append(k)
                        elif f.ok and abs(f.delta - med) > tol:
                            contaminated.append(k)
                band_tested += 1
                for k in contaminated:
                    band_fail_counts[k] += 1
                # 2. full band unless some band is contaminated -> good bands only
                y_used = red.vb[i, tsel, nb, p].real
                s_used = red.sigma[i, tsel, nb, p]
                if contaminated and len(contaminated) < nb:
                    good = [k for k in range(nb) if k not in contaminated]
                    y, s = _combine_bands(red, i, p, good)
                    y_used, s_used = y[tsel], s[tsel]
                    final = fit_one(grid, y_used, s_used, qc, visited)
                    used = [bnames[k] for k in good]
                else:
                    final, used = full, ["full band"]
                    if contaminated and len(contaminated) == nb:
                        final = FitResult(False, "all_bands_contaminated")
                width = final.width if np.isfinite(final.width) else 2.0
                hfac = np.exp(-grid.dH ** 2 / width ** 2).mean(axis=1)
                pol_out[pol_names[p]] = {
                    "final": asdict(final), "bands_used": used,
                    "contaminated": [bnames[k] for k in contaminated],
                    "bands": [asdict(f) for f in band_fits], "full": asdict(full)}
                if final.ok:
                    pol_vals.append((final.delta, final.delta_err))
                    bands_used_all += used
                rnd = lambda arr, n=4: [None if not np.isfinite(x) else round(float(x), n) for x in arr]
                detail["series"][f"{ant}-{ref}-{pol_names[p]}"] = {
                    "erel": rnd(erel_int), "y": rnd(y_used), "sig": rnd(s_used, 5),
                    "hfac": rnd(hfac), "t": [round(float(x), 7) for x in red.times_mjd[tsel]],
                    "bands": {bnames[k]: rnd(red.vb[i, tsel, k, p].real) for k in range(nb)}}
            # polarisations -> one value per reference
            okp = [pol_out[n]["final"]["ok"] for n in pol_names]
            if all(okp) and len(pol_vals) == 2:
                (dA, eA), (dB, eB) = pol_vals
                if abs(dA - dB) <= qc.pol_tol_deg:
                    ref_vals.append(((dA + dB) / 2, 0.5 * np.hypot(eA, eB), ref))
                    pr = "both_pols"
                else:
                    pr = "pols_disagree"
            elif len(pol_vals) == 1:
                ref_vals.append((pol_vals[0][0], pol_vals[0][1], ref))
                pr = "single_pol"
            else:
                pr = "no_good_pol"
            per_ref[str(ref)] = {"pols": pol_out, "status": pr}
        # references -> one value per antenna
        res = AntennaResult(ant, False, "no_reference_fit", per_ref=per_ref, settled_frac=sf,
                            bands_used=sorted(set(bands_used_all)))
        if sf < qc.min_settled_frac:
            res.reason = "dish_not_settling"
        elif len(ref_vals) >= 2:
            (d1, e1, _), (d2, e2, _) = ref_vals[:2]
            if abs(d1 - d2) <= qc.ref_tol_deg:
                w1, w2 = 1 / max(e1, 1e-3) ** 2, 1 / max(e2, 1e-3) ** 2
                res.ok, res.reason = True, "ok"
                res.delta = (d1 * w1 + d2 * w2) / (w1 + w2)
                res.delta_err = 1 / np.sqrt(w1 + w2)
            else:
                res.reason = "refs_disagree"
        elif len(ref_vals) == 1:
            res.ok, res.reason = True, "single_ref"
            res.delta, res.delta_err = ref_vals[0][0], ref_vals[0][1]
        else:
            # surface the most informative per-pol reason
            reasons = [v["pols"][n]["final"]["reason"] for v in per_ref.values() for n in v["pols"]]
            reasons = [r for r in reasons if r != "ok"]
            if reasons:
                res.reason = max(set(reasons), key=reasons.count)
        results[ant] = res

    detail["band_contaminated_frac"] = {bnames[k]: (float(band_fail_counts[k]) / band_tested
                                                    if band_tested else 0.0) for k in range(nb)}
    detail["n_series"] = band_tested
    return results, detail
