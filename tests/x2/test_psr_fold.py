"""psrfold folding: synthetic beam.fil with an injected dispersed pulsar -> S/N, DM, P;
fold.npz / result.json schema (CONTRACT.md); sigproc round trip; SQLite round trip.

numpy only (no PINT: the synthetic train has a constant topocentric period, folded with
the ``topo-const`` phase model; a PINT test runs only where the chr-preview env exists).
"""
from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from dsart.x2.psr import fold as F
from dsart.x2.psr.db import PsrDb, STATES

P0, DM_TRUE, DM_CAT = 0.3587, 170.0, 158.0
NSAMP, TSAMP, NCH = 200_000, 0.000524288, 64
AMP, DUTY = 0.05, 0.01                     # per-channel peak 3*AMP on noise sigma 3


def _expected_snr(n_good: int) -> float:
    """Matched-filter S/N of the injected Gaussian train (per-channel peak AMP sigma)."""
    sig_samp = DUTY * P0 / 2.355 / TSAMP
    per_pulse = AMP * math.sqrt(math.sqrt(math.pi) * sig_samp)
    return per_pulse * math.sqrt(n_good) * math.sqrt(NSAMP * TSAMP / P0)


@pytest.fixture(scope="module")
def folded(tmp_path_factory):
    d = tmp_path_factory.mktemp("fold")
    F.synth_fil(d / "beam.fil", p0_s=P0, dm=DM_TRUE, nsamp=NSAMP, tsamp=TSAMP, nchan=NCH,
                amp=AMP, duty=DUTY, rfi_chans=(40, 41, 45), zero_frac=0.01, seed=3)
    F.synth_par(d / "psr.par", p0_s=P0, dm=DM_CAT)
    meta = dict(psr="J0000+0000", job_id="J0000+0000_20261204T220000", mjd_transit=61378.9,
                dm_cat=DM_CAT, p0_cat=P0, s1400_mjy=1.0, w50_ms=3.6, dec_pointing=16.27,
                binary=False, low_dm=False)
    res = F.fold_file(d / "beam.fil", d / "psr.par", dm=DM_CAT, out_dir=d, meta=meta,
                      phase_model="topo-const", write_archive=False,
                      gain_track=np.array([[61378.9, 1.0], [61378.9 + 200 / 86400.0, 1.0]]),
                      snr_expected_fn=lambda g, dt, v: 10.0 * float(np.sum(g * g * v * dt)) / 105.0)
    return d, res


def test_fold_recovers_snr_dm_period(folded):
    d, res = folded
    exp = _expected_snr(NCH - 3)
    assert 0.75 * exp < res["snr"] < 1.15 * exp, (res["snr"], exp)
    assert abs(res["best_dm"] - DM_TRUE) < 3.0, res["best_dm"]
    # period resolution: 1 turn of drift over ~105 s / 101 trials
    dp = P0 * P0 / (NSAMP * TSAMP) * 2 / 100
    assert abs(res["best_p"] - P0) < 3 * dp, res["best_p"]
    assert set(res["zapped_chans"]) >= {40, 41, 45}
    assert res["n_zapped"] <= 6
    assert res["nbin"] == F.nbin_for(P0, TSAMP) == 256
    assert res["nsub"] == max(1, round(NSAMP * TSAMP / 30.0))
    assert res["valid_frac"] == pytest.approx(0.99, abs=0.005)
    assert res["efficiency"] == pytest.approx(res["snr"] / res["snr_expected"])


def test_fold_npz_schema(folded):
    d, res = folded
    z = np.load(d / "fold.npz")
    nbin, nsub = res["nbin"], res["nsub"]
    shapes = dict(profile=(nbin,), phase_time=(nsub, nbin), phase_freq=(NCH, nbin), sub_mjd=(nsub,),
                  freqs_mhz=(NCH,))
    for k, shp in shapes.items():
        assert z[k].shape == shp, k
    for k in ("profile", "phase_time", "phase_freq", "freqs_mhz", "dm_trials", "dm_snr", "p_snr"):
        assert z[k].dtype == np.float32, k
    assert z["sub_mjd"].dtype == np.float64
    assert z["dm_trials"].shape == z["dm_snr"].shape and z["p_trials_s"].shape == z["p_snr"].shape
    assert z["freqs_mhz"][0] > z["freqs_mhz"][-1]
    # profile normalisation: off-pulse median 0, robust sigma 1
    prof = z["profile"].astype(np.float64)
    i0, w = res["on_pulse"]
    off = np.ones(nbin, bool)
    off[np.arange(i0 - w, i0 + 2 * w) % nbin] = False
    assert abs(np.median(prof[off])) < 0.3
    assert 0.7 < 1.4826 * np.median(np.abs(prof[off] - np.median(prof[off]))) < 1.3
    assert np.all(np.isnan(z["phase_freq"][40])) and np.all(np.isfinite(z["phase_freq"][0]))
    meta = json.loads(str(z["meta"]))
    for k in ("psr", "job_id", "mjd_transit", "dm_cat", "p0_cat", "best_dm", "best_p", "snr",
              "snr_expected", "efficiency", "nbin", "nsub", "nchan", "tobs_s", "valid_frac",
              "s1400_mjy", "w50_ms", "dec_pointing", "binary", "low_dm"):
        assert k in meta, k
    rj = json.loads((d / "result.json").read_text())
    for k in ("state", "plot", "archive", "fil"):
        assert k in rj
    assert rj["state"] == "folded" and rj["snr"] == pytest.approx(res["snr"])


def test_fold_ppdot_grid(folded):
    d, res = folded
    z = np.load(d / "fold.npz")
    pp, p_snr, pd = z["ppdot_snr"], z["p_snr"], z["pd_trials"]
    assert pp.shape == (pd.size, p_snr.size) and pd.size % 2 == 1
    assert pp.dtype == np.float32 and pd.dtype == np.float64
    # the Pdot = ephemeris row IS the 1-D period search
    np.testing.assert_allclose(pp[pd.size // 2], p_snr, rtol=1e-5, atol=1e-4)
    # (df, dfd) = (0, 0) is on the grid, so the 2-D peak is never below the fold's S/N
    assert res["snr_ppdot"] >= res["snr"] - 1e-4
    # a constant-period train: the peak sits on the ephemeris within the grid resolution
    assert abs(res["best_pdot"] - res["pdot_topo_ephem"]) <= 3 * abs(pd[1] - pd[0])
    dp = P0 * P0 / (NSAMP * TSAMP) * 2 / 100
    assert abs(res["best_p_ppdot"] - P0) < 3 * dp
    # the grid spans +-1 turn of quadratic drift at the ends: |dfd| = 8 / T^2
    tobs = NSAMP * TSAMP
    assert np.max(np.abs(pd - res["pdot_topo_ephem"])) == pytest.approx(8.0 / tobs ** 2 * P0 ** 2,
                                                                         rel=1e-3)


def test_ppdot_search_finds_an_injected_pdot():
    # sub-integrations folded with an ephemeris that is off by (df, dfd): a pulsar spinning
    # faster than the ephemeris arrives EARLIER in fold phase, phase = -(df tau + dfd tau^2/2)
    # (the 1-D period search's convention, P = 1 / (f + df)); the grid recovers both
    nsub, nbin, tobs = 24, 64, 600.0
    tau = (np.arange(nsub) + 0.5) * (tobs / nsub) - 0.5 * tobs
    df_true = 0.4 / tobs                                    # on the 21-point df grid
    dfd_true = 0.5 * 8.0 / tobs ** 2                        # half a turn at the ends
    phase0 = 0.3 - df_true * tau - 0.5 * dfd_true * tau ** 2   # the pulse's phase per sub-int
    x = (np.arange(nbin) + 0.5) / nbin
    dist = np.abs(((x[None, :] - phase0[:, None]) + 0.5) % 1.0 - 0.5)
    sub = 3.0 * np.exp(-0.5 * (dist / 0.02) ** 2)
    sub += np.random.default_rng(0).normal(0.0, 0.2, sub.shape)
    dfs = np.linspace(-1.0, 1.0, 21) / tobs
    dfds, snr = F.ppdot_search(sub, tobs, dfs, sigma=0.2 * math.sqrt(nsub), n_pd=41)
    j, i = np.unravel_index(int(np.argmax(snr)), snr.shape)
    assert dfs[i] == pytest.approx(df_true, abs=1.01 * (dfs[1] - dfs[0]))
    assert dfds[j] == pytest.approx(dfd_true, abs=1.01 * (dfds[1] - dfds[0]))
    assert snr[j, i] > 1.5 * snr[snr.shape[0] // 2].max()   # beats the whole Pdot = 0 row


def test_dm_sign_and_rotation():
    x = np.zeros(32)
    x[5] = 1.0
    assert np.argmax(F.rotate(x, 2.0)) == 3                 # out[b] = in[b + 2]
    # a higher trial DM moves low channels' pulses earlier (positive left shift)
    sh = F.dm_shift_bins(np.array([1500.0, 1400.0, 1311.0]), 5.0, 2.0, 256)
    assert sh[0] == 0.0 and sh[2] > sh[1] > 0


def test_noise_only_snr_is_small(tmp_path):
    F.synth_fil(tmp_path / "beam.fil", p0_s=P0, dm=DM_TRUE, nsamp=60_000, amp=0.0, seed=7)
    F.synth_par(tmp_path / "psr.par", p0_s=P0, dm=DM_CAT)
    res = F.fold_file(tmp_path / "beam.fil", tmp_path / "psr.par", dm=DM_CAT, out_dir=tmp_path,
                      phase_model="topo-const", write_archive=False)
    assert res["snr"] < 6.0


def test_sigproc_round_trip(tmp_path):
    hdr = dict(telescope_id=0, machine_id=0, data_type=1, source_name="J1935+1616",
               tstart=61378.93, tsamp=0.000524288, fch1=1498.7347, foff=-2.9297, nchans=4,
               nbits=32, nifs=1)
    data = np.arange(40, dtype=np.float32).reshape(10, 4)
    F.write_fil(tmp_path / "x.fil", hdr, data)
    h2, d2 = F.read_fil(tmp_path / "x.fil")
    assert h2["source_name"] == "J1935+1616" and h2["nchans"] == 4
    assert h2["tstart"] == pytest.approx(61378.93) and h2["foff"] == pytest.approx(-2.9297)
    np.testing.assert_array_equal(d2, data)
    np.testing.assert_allclose(F.channel_freqs_mhz(h2), 1498.7347 - 2.9297 * np.arange(4))


def test_pint_phase_model_if_available(tmp_path):
    if not Path(F.PULSAR_PYTHON).exists():
        pytest.skip("chr-preview (PINT) env not on this host")
    F.synth_par(tmp_path / "psr.par", p0_s=P0, dm=DM_CAT)
    m = F.pint_phase_model(tmp_path / "psr.par", 61378.9, 600.0, 1498.7)
    # topocentric frequency within Doppler (1e-4) of F0; phase advances monotonically
    assert m.freq(300.0) == pytest.approx(1.0 / P0, rel=2e-4)
    assert np.all(np.diff(m.phase_) > 0)


def test_db_round_trip(tmp_path):
    db = PsrDb(str(tmp_path / "psrfold.sqlite"))
    db.upsert_transit("J1935+1616_20261204T222847", psr="J1935+1616", mjd_transit=61378.94,
                      utc="2026-12-04T22:35:07", dec_pointing=16.27, dm_cat=158.52, p0_cat=0.358738,
                      s1400_mjy=57.8, w50_ms=float("nan"), binary=0, low_dm=0, state="scheduled",
                      snr_expected=1786.4)
    db.upsert_transit("J1935+1616_20261204T222847", state="folded", snr=900.0, efficiency=0.5)
    r = db.get_transit("J1935+1616_20261204T222847")
    assert r["state"] == "folded" and r["snr"] == 900.0 and r["dm_cat"] == 158.52
    assert r["w50_ms"] is None and r["updated_unix"] > 0
    assert db.find_transit("J1935+1616", 61378.95)["job_id"] == "J1935+1616_20261204T222847"
    db.upsert_transit("J1935+1616_20261204T222847", state="cancelled")
    assert db.find_transit("J1935+1616", 61378.95) is None
    with pytest.raises(ValueError):
        db.upsert_transit("x", state="bogus")
    with pytest.raises(KeyError):
        db.upsert_transit("x", not_a_column=1)
    db.upsert_job("J1935+1616_20261204T222847", spec_json={"a": 1}, host="n13.pro.pvt")
    assert db.get_job("J1935+1616_20261204T222847")["spec"] == {"a": 1}
    assert "cancelled" in STATES
    db.close()
    # the dashboard's read-only view sees the contract columns
    con = sqlite3.connect(f"file:{tmp_path / 'psrfold.sqlite'}?mode=ro", uri=True)
    cols = [r[1] for r in con.execute("PRAGMA table_info(transits)")]
    assert cols[:5] == ["job_id", "psr", "mjd_transit", "utc", "dec_pointing"]
    assert cols[-1] == "updated_unix" and len(cols) == 25
    assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_reads_tap_filterbank(tmp_path):
    fw = pytest.importorskip("dsart.x2.psr.filwriter")
    w = fw.FilterbankWriter(tmp_path / "beam.fil", source_name="J1935+1616", fch1=1498.7347,
                            foff=-2.9297, nchans=64, tsamp=0.000524288, tstart=61378.93,
                            src_raj=193547.8, src_dej=161639.9)
    blk = np.random.default_rng(0).standard_normal((100, 64)).astype(np.float32)
    w.write(blk)
    w.write_zeros(10)
    w.close()
    hdr, data = F.read_fil(tmp_path / "beam.fil")
    assert hdr["nchans"] == 64 and hdr["tsamp"] == pytest.approx(0.000524288)
    assert data.shape == (110, 64)
    np.testing.assert_array_equal(data[:100], blk)
    assert np.all(data[100:] == 0.0)
