"""A wings job's box fold and ring-wing fold on the same axes (dsart.x2.psr.combine, the
joined fold page in dsart.x2.psr.plot and snr_time.compute_combined).

The two folds are REAL fold.py folds of one synthetic filterbank, split as dsart_psrfold
splits a wings job (main window kept; the outside kept apart), so the phase-frame claim --
each fold counts phase from its first kept sample -- is tested against the folding code.

CPU only (numpy + matplotlib):
    tools/x2/node_cpu_tests.sh -n n13.pro.pvt -t pulsarsui -- tests/x2/test_psr_combine.py
"""
from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from dsart.x2.psr import combine as C          # noqa: E402
from dsart.x2.psr import expected as E         # noqa: E402
from dsart.x2.psr import fold as F             # noqa: E402
from dsart.x2.psr import plot as P             # noqa: E402
from dsart.x2.psr import snr_time as ST        # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n"
NS, TSAMP, P0, T0 = 120_000, 0.000524288, 0.25, 61378.9
A, B = 40_000, 80_000                    # main window = samples A..B (~21 s); wings outside


def _mjd(i: int) -> float:
    return T0 + i * TSAMP / 86400.0


@pytest.fixture(scope="module")
def folds(tmp_path_factory):
    d = tmp_path_factory.mktemp("wings")
    fil, par = d / "beam.fil", d / "psr.par"
    F.synth_fil(fil, p0_s=P0, dm=60.0, nsamp=NS, tsamp=TSAMP, amp=0.08, seed=5, tstart=T0)
    F.synth_par(par, p0_s=P0, dm=60.0, pepoch=T0)
    segs = [[0, A, "ring"], [A, B - A, "box"], [B, NS - B, "ring"]]
    track = [[_mjd(0), 1.0], [_mjd(NS), 1.0]]

    def fn(gain, dt, valid, w_eff_ms=None):
        return E.expected_snr(s1400_mjy=5.0, p0_s=P0, w50_ms=w_eff_ms or 5.0, gain=gain,
                              dt_s=dt, valid=valid)

    kw = dict(dm=60.0, phase_model="topo-const", write_archive=False, sub_s=4.0, n_dm=11,
              n_p=11, n_pd=3, segments=segs, gain_track=track, snr_expected_fn=fn)
    main = F.fold_file(fil, par, out_dir=d, keep_mjd=[[_mjd(A), _mjd(B)]],
                       meta=dict(psr="J0000+0000", job_id="J0000+0000_w", kind="box"), **kw)
    wing = F.fold_file(fil, par, out_dir=d / "wings",
                       keep_mjd=[[None, _mjd(A)], [_mjd(B), None]],
                       meta=dict(psr="J0000+0000", job_id="J0000+0000_w", kind="ring"),
                       fixed_w_eff_ms=main.get("w_eff_ms"), **kw)
    return d, main, wing


def _peak(prof) -> int:
    return int(np.nanargmax(np.asarray(prof, float)))


def test_the_two_folds_have_different_phase_zeros(folds):
    """The premise: the main fold starts at A, the wing fold at 0, and their pulse sits in
    different bins (frac(A tsamp / P) = 0.886 of a turn apart)."""
    d, main, wing = folds
    assert main["snr"] > 15 and wing["snr"] > 15
    assert main["tstart_mjd"] == pytest.approx(_mjd(A), abs=1e-9)
    assert wing["tstart_mjd"] == pytest.approx(T0, abs=1e-9)
    ma, _ = P.load_fold(str(d / "fold.npz"))
    wa, _ = P.load_fold(str(d / "wings" / "fold.npz"))
    nbin = ma["profile"].size
    off = (_peak(wa["profile"]) - _peak(ma["profile"])) % nbin
    want = ((A * TSAMP / P0) % 1.0) * nbin
    assert min(abs(off - want), nbin - abs(off - want)) <= 2


def test_combine_rolls_the_wings_into_the_box_frame(folds):
    d, main, wing = folds
    ma, mm = P.load_fold(str(d / "fold.npz"))
    wa, wm = P.load_fold(str(d / "wings" / "fold.npz"))
    arrays, meta = C.combine_folds(ma, mm, wa, wm)
    nbin = ma["profile"].size
    k = meta["phase_roll_bins"]
    assert k == C.wing_roll_bins(mm, wm, nbin) and 0 < k < nbin
    dp = (_peak(arrays["profile_ring"]) - _peak(arrays["profile"])) % nbin
    assert min(dp, nbin - dp) <= 2                                # aligned
    # the stitched rows: time order, box rows = the main fold's, ring rows outside the window
    mjd, src = arrays["sub_mjd"], arrays["sub_source"]
    assert np.all(np.diff(mjd) > 0) and set(src) == {"box", "ring"}
    assert (src == "box").sum() == ma["phase_time"].shape[0]
    ring_t = mjd[src == "ring"]
    assert np.all((ring_t < _mjd(A)) | (ring_t > _mjd(B)))
    assert (ring_t < _mjd(A)).any() and (ring_t > _mjd(B)).any()
    # every ring row's pulse lines up with the box rows' (summed per source)
    pt = arrays["phase_time"]
    pr = np.nansum(pt[src == "ring"], axis=0)
    assert min((_peak(pr) - _peak(arrays["profile"])) % nbin,
               (_peak(arrays["profile"]) - _peak(pr)) % nbin) <= 2
    assert list(arrays["seg_src"]) == ["ring", "box", "ring"]
    assert meta["kind"] == "wings" and meta["snr_label"] == "box S/N"
    assert meta["sources"]["box"]["snr"] == pytest.approx(main["sources"]["box"]["snr"])
    assert meta["sources"]["ring"]["snr"] == pytest.approx(wing["sources"]["ring"]["snr"])
    assert meta["snr"] == main["snr"]                             # the headline stays box-only
    assert meta["tobs_s"] == pytest.approx(NS * TSAMP, rel=1e-6)
    assert "combine_note" not in meta


def test_joined_page_draws_both_folds_on_the_same_axes(folds):
    d, _main, _wing = folds
    ma, mm = P.load_fold(str(d / "fold.npz"))
    wa, wm = P.load_fold(str(d / "wings" / "fold.npz"))
    fig = P.figure_fold(*C.combine_folds(ma, mm, wa, wm))
    gids = {a.get_gid() for ax in fig.axes for a in ax.get_children()} | {
        leg.get_gid() for leg in fig.legends}
    assert {"box-profile", "ring-profile", "box-dm", "ring-dm", "box-period", "ring-period",
            "overlay-legend", "src-boundary"} <= gids
    texts = {t.get_text() for ax in fig.axes for t in ax.texts}
    assert "box S/N" in texts and "ring S/N" in texts
    assert any(ax.get_title(loc="left").startswith("phase – frequency (box + ring)")
               for ax in fig.axes)
    png = P.combined_png(str(d / "fold.npz"), str(d / "wings" / "fold.npz"))
    assert png.startswith(PNG) and len(png) > 20_000
    # a plain box fold page is unchanged: no overlay
    fig1 = P.figure_fold(ma, mm)
    gids1 = {a.get_gid() for ax in fig1.axes for a in ax.get_children()}
    assert "ring-profile" not in gids1 and not fig1.legends


def test_snr_time_spans_the_whole_transit(folds):
    d, main, wing = folds
    pos = [[_mjd(0), 128.0, 128.0], [_mjd(NS), 128.0, 128.0]]
    dc = ST.compute_combined(str(d / "fold.npz"), str(d / "wings" / "fold.npz"), positions=pos)
    dm = ST.compute(str(d / "fold.npz"), positions=pos)
    assert dc["combined"] and dc["n_box"] == dm["nsub"] and dc["n_ring"] > 0
    assert dc["nsub"] == dc["n_box"] + dc["n_ring"] == len(dc["snr_sub"]) == len(dc["src"])
    assert np.all(np.diff(dc["t_mid_mjd"]) > 0)
    ring_t = dc["t_mid_mjd"][dc["src"] == "ring"]
    assert np.all((ring_t < _mjd(A)) | (ring_t > _mjd(B)))
    # the box rows are the main fold's own numbers
    assert np.allclose(dc["snr_sub"][dc["src"] == "box"], dm["snr_sub"], equal_nan=True)
    # one cumulative per fold, each ending at its fold's S/N and expected S/N
    box, ring = dc["cum"]
    assert box["label"] == "box" and ring["label"] == "ring"
    assert box["snr"][-1] == pytest.approx(main["snr"], rel=0.05)
    assert ring["snr"][-1] == pytest.approx(wing["snr"], rel=0.05)
    assert box["exp"][-1] == pytest.approx(main["snr_expected"], rel=1e-6)
    assert ring["exp"][-1] == pytest.approx(wing["snr_expected"], rel=1e-6)
    assert sorted(set(ring["seg"].tolist())) == [0, 1]           # broken across the box window
    srcs = [r[2] for r in dc["runs"] if r[2] != "gap" and r[1] - r[0] > 1.0]
    assert srcs[0] == "ring" and "box" in srcs and srcs[-1] == "ring"
    assert dc["tobs_s"] == pytest.approx(NS * TSAMP, rel=1e-6)
    png = ST.render_png(dc)
    assert png.startswith(PNG) and len(png) > 10_000


def test_wing_roll_bins_and_missing_start_times():
    mm = dict(tstart_mjd=61000.0 + 9.0 / 86400.0, p_topo_ephem=4.0, best_p=9.9)
    wm = dict(tstart_mjd=61000.0, p_topo_ephem=4.0)
    assert C.wing_roll_bins(mm, wm, 64) == 48         # 9 s / 4 s = 2.25 turns -> roll -16
    assert C.wing_roll_bins(dict(mm, tstart_mjd=None), wm, 64) is None
    assert C.wing_roll_bins(mm, dict(wm, p_topo_ephem=None), 64) == 48   # main's period
    arrays, meta = P.synthetic_fold(nsub=8, tobs_s=240.0, seed=1)
    wa, wmeta = P.synthetic_fold(nsub=16, tobs_s=480.0, seed=2)
    out, om = C.combine_folds(arrays, meta, wa, wmeta)        # no tstart_mjd in either meta
    assert om["phase_roll_bins"] is None and "NOT aligned" in om["combine_note"]
    assert (out["sub_source"] == "ring").sum() == 8          # the 8 wing rows outside the box
    with pytest.raises(ValueError):
        C.combine_folds(arrays, meta, dict(wa, phase_time=np.zeros((16, 7))), wmeta)


def test_phase_freq_combination_keeps_a_channel_zapped_in_one_fold():
    a = np.ones((3, 4))
    b = 3.0 * np.ones((3, 4))
    a[1] = np.nan
    b[2] = np.nan
    out = C._weighted_pf(a, b, 1.0, 1.0)
    assert np.allclose(out[0], 4.0 / math.sqrt(2.0))
    assert np.allclose(out[1], 3.0) and np.allclose(out[2], 1.0)
