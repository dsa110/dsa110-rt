"""Elevation-calibration fit and offsets on synthetic data (CPU only)."""

from __future__ import annotations

import numpy as np
import pytest

from dsart.elevation_cal import fit as F
from dsart.elevation_cal import geometry as G
from dsart.elevation_cal import offsets as O
from dsart.elevation_cal.reduce import Reduced

LAT = G.LAT_DEG
DEC = 16.64
TRANSIT = 61377.35
INT_S = 12.884902


def _slew_telemetry(delta_true, src_el, t0, n_steps=30, step=0.4, step_s=11.0, start_off=-6.0,
                    direction=1):
    """1 Hz telemetry of a stepping slew; the dish REPORTS true + delta."""
    t, el, st = [], [], []
    k_t = t0
    for k in range(n_steps + 1):
        true = src_el + direction * (start_off + k * step)
        for s in range(int(step_s)):
            moving = s < 3
            t.append(k_t + s / 86400.0)
            el.append(true + delta_true + (0.0 if not moving else -direction * step * (1 - s / 3)))
            st.append(1 if moving else 2)
        k_t += step_s / 86400.0
    return F.AntTelemetry(np.array(t), np.array(el), np.array(st))


def _synth(deltas, *, noise=0.02, rfi_band=None, direction=1, seed=1):
    rng = np.random.default_rng(seed)
    n_steps, step_s = 30, 11.0
    t_first = TRANSIT - n_steps * step_s / 2 / 86400
    times = np.arange(t_first - 300 / 86400, t_first + (n_steps + 1) * step_s / 86400 + 60 / 86400,
                      INT_S / 86400)
    ha, dec_app = G.source_hadec(30.0, DEC, times)
    # put the transit at TRANSIT: shift HA so that HA=0 at TRANSIT
    ha = (times - TRANSIT) * G.SIDEREAL_DEG_PER_DAY
    dec_app = np.full_like(times, DEC)
    src_el = 90 + DEC - LAT
    ants = sorted(deltas)
    tel, vb, sg = {}, [], []
    for a in ants:
        tel[a] = _slew_telemetry(deltas[a], src_el, t_first, direction=direction)
        grid = F.ModelGrid(times, INT_S, tel[a], times, ha, dec_app, LAT)
        y = grid.model(np.array([2.2, deltas[a], 2.0, -0.15]), np.arange(len(times)))
        bands = np.stack([y + rng.normal(0, noise, len(times)) for _ in range(5)], axis=1)
        if rfi_band is not None:
            bands[:, rfi_band] += rng.normal(0, 1.5, len(times)) + 0.8 * np.sin(np.arange(len(times)))
        vb.append(bands[:, :, None].repeat(2, axis=2).astype(np.complex64))
        sg.append(np.full((len(times), 5, 2), noise, np.float32))
    nch = 768
    red = Reduced(times_mjd=times, int_time_s=INT_S, ha_deg=ha, freqs_hz=np.linspace(1.31e9, 1.5e9, nch),
                  pols=np.array([-5, -6]), ant=np.array(ants), ref=np.full(len(ants), 104),
                  band_edges=[(k * 192, (k + 1) * 192) for k in range(4)] + [(0, nch)],
                  vb=np.stack(vb), sigma=np.stack(sg), nused=np.full((len(ants), len(times), 5, 2), 150),
                  chan_flag_frac=np.zeros(nch), flag_frac=0.0, bp_window_mjd=(times[0], times[10]))
    slew = (t_first, t_first + (n_steps + 1) * step_s / 86400)
    return red, tel, dec_app, slew


@pytest.mark.parametrize("direction", [1, -1])
def test_recovers_offsets_with_hour_angle_drift(direction):
    deltas = {1: -0.8, 2: 0.0, 3: 0.35, 4: -1.9}
    red, tel, dec_app, slew = _synth(deltas, direction=direction)
    res, det = F.fit_all(red, tel, [104], dec_app, LAT, slew, qc=F.QC(max_abs_delta=3.0))
    for a, d in deltas.items():
        assert res[a].ok, res[a].reason
        assert res[a].delta == pytest.approx(d, abs=0.03)


def test_rfi_band_is_detected_and_excluded():
    deltas = {1: 0.2, 2: -0.4}
    red, tel, dec_app, slew = _synth(deltas, rfi_band=1)
    res, det = F.fit_all(red, tel, [104], dec_app, LAT, slew)
    for a, d in deltas.items():
        assert res[a].ok and res[a].delta == pytest.approx(d, abs=0.04)
        pol = res[a].per_ref["104"]["pols"]["B"]
        assert pol["contaminated"] and "full band" not in pol["bands_used"]
    assert max(det["band_contaminated_frac"].values()) > 0.9


def test_offsets_combine_reset_fill_and_guards():
    enu = {a: np.array([6.0 * a, 0.0, 0.0]) for a in range(1, 12)}
    enu[104] = np.array([2000.0, 500.0, 0.0])
    mk = lambda d: F.AntennaResult(0, True, "ok", delta=d, delta_err=0.02)
    res = {a: mk(0.1 * a) for a in range(1, 11)}
    res[5] = F.AntennaResult(5, False, "low_snr")
    dec, summ = O.compute(res, [104], {a: -0.5 for a in list(range(1, 11)) + [104]}, enu,
                          list(range(1, 11)) + [104])
    assert dec[3].source == "measured" and dec[3].new == pytest.approx(-0.5 + 0.3)
    assert dec[5].source == "neighbour_fill"                          # 3,4,6,7 measured nearby
    assert dec[5].new == pytest.approx(-0.5 + np.median([0.4, 0.6, 0.3, 0.7]), abs=0.006)
    assert dec[104].source == "unchanged" and dec[104].new == -0.5    # outrigger: no neighbours
    assert summ["apply"]
    # reset: an unmeasurable outrigger gets its PRE-reset value, not 0
    dec, _ = O.compute(res, [104], {a: 0.0 for a in range(1, 11)} | {104: 0.0}, enu,
                       list(range(1, 11)) + [104], mode="reset", collim_fallback={104: -0.5})
    assert dec[104].new == -0.5
    # too many failures -> hold
    bad = {a: F.AntennaResult(a, False, "low_snr") for a in range(1, 11)}
    _, summ = O.compute(bad, [104], {}, enu, list(range(1, 11)))
    assert not summ["apply"] and "failed" in summ["hold_reason"]
    # a big common shift in combine mode -> hold
    big = {a: mk(1.4) for a in range(1, 11)}
    _, summ = O.compute(big, [104], {}, enu, list(range(1, 11)))
    assert not summ["apply"] and "median correction" in summ["hold_reason"]


def test_new_cal_tables_only_touch_collim():
    dec = {1: O.Decision(1, -0.3, -0.12, "measured", 0.18, "ok"),
           2: O.Decision(2, -0.3, -0.3, "unchanged", None, "reference")}
    cur = {1: [1.97, 2.53, 0.1, -0.3], 2: [1.9, 2.5, 0.2, -0.3]}
    out = O.new_cal_tables(dec, cur)
    assert out == {1: [1.97, 2.53, 0.1, -0.12]}


def test_transit_elevation_is_of_date():
    # 0521+166 on 2026-09-02: J2000 gives 69.406, of date 69.434 (precession)
    t = G.next_transit(80.29119175416665, 16.639458672222222, 61285.5)
    assert G.transit_elevation(80.29119175416665, 16.639458672222222, t) == pytest.approx(69.434, abs=0.003)


def test_calibrator_codes_allow_p_or_s_in_compact_configs():
    from dsart.elevation_cal.calibrators import suitable
    assert suitable({"flux_jy": 10.0, "code": "XXSS"})          # 2253+161
    assert suitable({"flux_jy": 8.47, "code": "XSPP"})          # 0521+166
    assert suitable({"flux_jy": 7.81, "code": "PPPP"})
    assert not suitable({"flux_jy": 9.0, "code": "PPPW"})
    assert not suitable({"flux_jy": 9.0, "code": "PPXP"})
    assert not suitable({"flux_jy": 4.0, "code": "SPPP"})       # too faint
