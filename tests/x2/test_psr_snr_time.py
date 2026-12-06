"""S/N vs time of a folded transit (dsart.x2.psr.snr_time): per-sub / cumulative S/N from
fold.npz, the expected curves from the gain x response track, and the figure.

CPU only (numpy + matplotlib):
    tools/x2/node_cpu_tests.sh -n n13.pro.pvt -t pulsarsui -- tests/x2/test_psr_snr_time.py
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from dsart.x2.psr import expected as E
from dsart.x2.psr import fold as F
from dsart.x2.psr import snr_time as ST

PNG = b"\x89PNG\r\n\x1a\n"


def test_subint_snr_exact_and_empty_rows():
    nbin, i0, w = 64, 10, 4
    amps = np.array([1.0, 2.0, 0.0, 3.0, 4.0, 0.5])
    pt = np.zeros((amps.size, nbin))
    for i, a in enumerate(amps):
        pt[i, i0:i0 + w] = a
    pt[0, 30] = 0.25                                    # off-pulse bin: rows 0 is not "empty"
    pt[2, :] = 0.0                                      # an empty (gap) row
    pt[3, 5] = np.nan                                   # a non-finite row
    s, cum = ST.subint_snr(pt, [i0, w])
    want = amps * w / math.sqrt(w)
    ok = np.array([1, 1, 0, 0, 1, 1], bool)
    assert np.allclose(s[ok], want[ok]) and np.isnan(s[~ok]).all()
    # cumulative: equal weights over the rows with data; empty rows add nothing
    for k in range(amps.size):
        sel = ok[:k + 1]
        assert cum[k] == pytest.approx(want[:k + 1][sel].sum() / math.sqrt(sel.sum()))
    # weights proportional to each row's raw noise
    wt = np.array([1.0, 0.5, 1.0, 1.0, 2.0, 1.0])
    _, cw = ST.subint_snr(pt, [i0, w], wt)
    m = ok
    assert cw[-1] == pytest.approx((wt[m] * want[m]).sum() / math.sqrt((wt[m] ** 2).sum()))
    # the window wraps around the profile end
    pt2 = np.zeros((1, 16))
    pt2[0, [15, 0, 1]] = 1.0
    pt2[0, 8] = 0.1
    assert ST.subint_snr(pt2, [15, 3])[0][0] == pytest.approx(3.0 / math.sqrt(3.0))


def _fold(tmp_path, *, gap=None, amp=0.08, sub_s=4.0, track=None):
    """A real fold.py fold of a synthetic filterbank (optionally with a zero-filled gap of
    rows ``gap = (first, n)``, labelled in beam.json-style segments)."""
    fil, par = tmp_path / "beam.fil", tmp_path / "psr.par"
    ns, tsamp = 120_000, 0.000524288
    hdr = F.synth_fil(fil, p0_s=0.25, dm=60.0, nsamp=ns, tsamp=tsamp, amp=amp, seed=3)
    segments = None
    if gap is not None:
        a, n = gap
        _h, data = F.read_fil(fil)
        data = np.array(data)
        data[a:a + n] = 0.0
        F.write_fil(fil, hdr, data)
        segments = [[0, a, "box"], [a, n, "gap"], [a + n, ns - a - n, "box"]]
    F.synth_par(par, p0_s=0.25, dm=60.0)
    kw = {}
    if track is not None:
        def fn(gain, dt, valid, w_eff_ms=None):
            return E.expected_snr(s1400_mjy=5.0, p0_s=0.25, w50_ms=w_eff_ms or 5.0, gain=gain,
                                  dt_s=dt, valid=valid)
        kw = dict(gain_track=track, snr_expected_fn=fn)
    res = F.fold_file(fil, par, dm=60.0, out_dir=tmp_path, phase_model="topo-const",
                      write_archive=False, sub_s=sub_s, n_dm=11, n_p=11, n_pd=3,
                      segments=segments, meta=dict(psr="J0000+0000", job_id="J0000+0000_t"), **kw)
    return res, tmp_path / "fold.npz", ns * tsamp


def test_cumulative_ends_at_the_fold_total(tmp_path):
    res, npz, tobs = _fold(tmp_path)
    assert res["snr"] > 20
    d = ST.compute(npz)
    assert d["nsub"] == res["nsub"] and d["on_pulse"] == res["on_pulse"]
    assert d["snr_cum"][-1] == pytest.approx(res["snr"], rel=0.05)
    # per-sub S/N are each about total / sqrt(nsub) (a steady pulsar)
    assert np.nanmedian(d["snr_sub"]) == pytest.approx(res["snr"] / math.sqrt(d["nsub"]), rel=0.35)
    assert d["t_edges_mjd"][0] == pytest.approx(res["tstart_mjd"])
    assert (d["t_edges_mjd"][-1] - d["t_edges_mjd"][0]) * 86400 == pytest.approx(tobs)
    assert d["exp_sub"] is None and "no expected" in d["note"]


def test_gap_rows_weigh_nothing_and_total_still_matches(tmp_path):
    ns, tsamp = 120_000, 0.000524288
    a, n = 40_000, 30_000                              # ~15.7 s of zero-filled rows
    mjd0 = 61378.9
    track = [[mjd0, 1.0], [mjd0 + ns * tsamp / 86400.0, 1.0]]
    res, npz, tobs = _fold(tmp_path, gap=(a, n), track=track)
    d = ST.compute(npz, positions=[[mjd0, 128.0, 128.0], [mjd0 + 0.001, 128.0, 128.0]])
    assert d["snr_cum"][-1] == pytest.approx(res["snr"], rel=0.05)
    sub_t = tobs / d["nsub"]
    full_gap = [i for i in range(d["nsub"])
                if i * sub_t >= a * tsamp and (i + 1) * sub_t <= (a + n) * tsamp]
    assert full_gap and all(np.isnan(d["snr_sub"][i]) for i in full_gap)
    assert all(d["snr_cum"][i] == d["snr_cum"][full_gap[0] - 1] for i in full_gap)
    assert [r[2] for r in d["runs"]] == ["box", "gap", "box"]
    # expected: zero in the gap, flat cumulative there, ends at the fold's expected S/N
    assert d["track_source"] == "beam.json positions"
    assert d["exp_cum"][-1] == pytest.approx(res["snr_expected"], rel=1e-9)
    assert all(d["exp_sub"][i] == 0.0 for i in full_gap)
    assert d["exp_cum"][full_gap[-1]] == pytest.approx(d["exp_cum"][full_gap[0] - 1])


def test_expected_curves_follow_the_radiometer_sum():
    nsub, tobs, t0 = 10, 100.0, 61000.0
    track = [[t0, 0.5], [t0 + tobs / 86400.0, 0.5]]
    runs = [(0.0, 30.0, "box"), (30.0, 50.0, "gap"), (50.0, 100.0, "ring")]
    es, ec = ST.expected_curves(track, t0, tobs, nsub, runs, 40.0)
    assert ec[-1] == pytest.approx(40.0)
    assert np.allclose(es[3:5], 0.0) and np.allclose(es[:3], es[5:].mean())
    valid_t = np.array([10, 20, 30, 30, 30, 40, 50, 60, 70, 80], float)
    assert np.allclose(ec, 40.0 * np.sqrt(valid_t / 80.0))
    # a ramped gain: S/N^2 accumulates as sum g^2 dt
    track = [[t0, 0.0], [t0 + tobs / 86400.0, 1.0]]
    es, ec = ST.expected_curves(track, t0, tobs, nsub, [(0.0, tobs, "box")], 10.0, n_per_sub=400)
    g2 = np.array([((k + 1) ** 3 - k ** 3) / 3.0 for k in range(nsub)])  # int_k^{k+1} x^2 dx
    assert np.allclose(ec ** 2 / ec[-1] ** 2, np.cumsum(g2) / g2.sum(), rtol=1e-4)
    assert ST.expected_curves(track, t0, tobs, nsub, [(0.0, tobs, "gap")], 10.0) is None


def test_gain_response_track_mirrors_the_service():
    t = 61378.93 + np.arange(5) * 1e-3
    tra = np.column_stack([t, np.linspace(-0.02, 0.03, 5), np.full(5, 0.004)])
    gs = ST.gain_response_track({"kind": "box"}, track=tra.tolist())
    g, _dt = E.track_gain_dt(tra)
    s, _k = E.response_taper(tra[:, 1], tra[:, 2], cell_rad=E.CELL_RAD)
    assert np.allclose(gs[:, 0], t) and np.allclose(gs[:, 1], g * s)
    # mixed job: box map in box segments, ring map in ring segments
    segs = [[t[0], t[2], "box"], [t[2], t[-1], "ring"]]
    gm = ST.gain_response_track({"kind": "mixed", "job_segments": segs}, track=tra.tolist())
    sm, _keys = E.segment_response(tra[:, 1], tra[:, 2], np.array(["box", "box", "ring", "ring",
                                                                    "ring"], dtype=object),
                                   cell_rad=E.CELL_RAD)
    assert np.allclose(gm[:, 1], g * sm)
    # beam.json positions: [mjd, row, col] about the image centre
    pos = [[t[0], 128.0, 100.0], [t[1], 128.0, 128.0]]
    gp = ST.gain_response_track({}, positions=pos, cell_rad=2e-4)
    l_ = 2e-4 * np.array([100.0 - 128, 0.0])
    sp, _ = E.response_taper(l_, np.zeros(2), cell_rad=2e-4)
    assert np.allclose(gp[:, 1], E.gain_from_lm(l_, np.zeros(2)) * sp)
    assert ST.gain_response_track({}) is None


def test_render_png_and_older_npz_without_window(tmp_path):
    from dsart.x2.psr import plot as P

    arrays, meta = P.synthetic_fold(nsub=24, tobs_s=720.0, seed=4)
    npz = tmp_path / "fold.npz"
    P.write_fold_npz(str(npz), arrays, meta)            # no on_pulse / tstart_mjd / sub_frac
    tr = [[meta["mjd_transit"] - 0.005, -0.02, 0.0], [meta["mjd_transit"] + 0.005, 0.02, 0.0]]
    d = ST.compute(npz, track=tr)
    assert d["nsub"] == 24 and len(d["on_pulse"]) == 2
    assert d["track_source"] == "job track" and d["exp_cum"][-1] == pytest.approx(70.0)
    assert np.nanmax(d["snr_sub"]) > 3
    png = ST.render_png(d)
    assert png.startswith(PNG) and len(png) > 10_000
    # no expected S/N, a NaN total, a gap: still renders
    meta2 = dict(meta, snr_expected=None, snr=float("nan"))
    arrays2 = dict(arrays, sub_frac=np.tile([[1.0, 0.0, 0.0]], (24, 1)).astype(np.float32),
                   seg_t=np.array([[0.0, 300.0], [300.0, 360.0], [360.0, 720.0]]),
                   seg_src=np.array(["box", "gap", "ring"]))
    arrays2["phase_time"] = np.array(arrays["phase_time"])
    arrays2["phase_time"][10:12] = 0.0
    P.write_fold_npz(str(npz), arrays2, meta2)
    d2 = ST.compute(npz)
    assert d2["exp_cum"] is None and np.isnan(d2["snr_sub"][10:12]).all()
    assert ST.render_png(d2).startswith(PNG)
    with np.load(npz) as z:
        assert json.loads(str(z["meta"]))["snr_expected"] is None
