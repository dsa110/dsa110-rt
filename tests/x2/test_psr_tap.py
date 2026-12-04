"""Pulsar track tap (dsart.x2.psr.tap / jobs / filwriter), CPU path.

The key check: on the owner engine's CPU path, summing the tap's per-stream
series at a fine DM's stage-2 shifts reproduces the engine's own image value
at that pixel (integer pixels), which pins the phasor sign, orientation and
Hermitian doubling from the engine's imaging. Fractional pixels are checked
against a float64 DFT of the exact decoded values; then job lifecycle
(cancel mid-window, vanished before start, budget / max-jobs / lag drops,
exceptions, a full writer queue) and the etcd link with a fake store.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dsart.x2.psr.filwriter import FilterbankWriter, read_filterbank  # noqa: E402
from dsart.x2.psr.jobs import EtcdLink, JobSnapshot, TrackJob, parse_jobs, status_key  # noqa: E402
from dsart.x2.psr.tap import (DmTapGeom, PsrTap, TapConfig, tap_phasors,  # noqa: E402
                              tap_rows)
from dsart.x2.search.codec import RowFormat  # noqa: E402
from dsart.x2.search.engine import EngineConfig, OwnerEngine  # noqa: E402
from dsart.x2.search.geometry import owner_plan_from_tiers  # noqa: E402
from dsart.x2.search.ring import MemoryRing  # noqa: E402
from dsart.x2.search.synth import (Burst, SyntheticSky, make_dm_inputs,  # noqa: E402
                                   random_value_cells)

N = 32
V = 24
MJD0 = 61378.9
NATIVE_S = 32.768e-6
CELL = 1.0e-3


def _clock(n, latch_n=None):
    return MJD0 + float(n) * NATIVE_S / 86400.0


def _setup(bursts=(), *, seed=5, n_sub=4, fine=(50.0, 52.0, 54.0, 56.0)):
    fa = np.asarray(fine, dtype=np.float64)
    plan = owner_plan_from_tiers([dict(name="A", t_native=16, coarse=np.array([53.0]), fine=fa,
                                       f2c=np.zeros(fa.size, int))],
                                 half=0, n_sub=n_sub, csf=2, n_halves=1)
    spec = plan.dms[0]
    fmt = RowFormat("frame2", n_values=V, n_heavy=2, bits=4)
    cells = random_value_cells(spec.n_stream, V, N, radius=6, seed=seed, n_unused=2)
    inp = make_dm_inputs(cells, n_grid=N, fmt=fmt, step_main=0.3534, step_heavy=0.1)
    ring = MemoryRing({0: fmt}, spec.n_stream, t_buf=4096)
    sky = SyntheticSky(plan=plan, cells={0: cells}, formats={0: fmt}, n_grid=N,
                       bursts=list(bursts), seed=seed)
    cfg = EngineConfig(n_grid=N, widths=(1, 2, 4, 8), families=("b",), layer2_n_burnin=0,
                       fft_mode="pruned", n_tap_pixels=64)
    eng = OwnerEngine(plan, {0: inp}, ring, cfg)
    return plan, ring, sky, eng, cells


def _job(jid, row, col, *, prio=1.0, d=0, mjd_start=MJD0 - 1.0, mjd_stop=MJD0 + 1.0,
         track_t=None, n_grid=N):
    l, m = CELL * (col - n_grid // 2), CELL * (row - n_grid // 2)
    tt = (MJD0 + np.arange(-10.0, 600.0, 5.0) / 86400.0) if track_t is None else track_t
    return TrackJob.from_dict(dict(
        schema=1, job_id=jid, psr="J" + jid, dm=53.0, coarse_d=d, fine_global=1,
        priority=prio, mjd_start=mjd_start, mjd_stop=mjd_stop,
        track=[[t, l, m] for t in tt], created_unix=0.0))


class _Src:
    """Mutable job source (what EtcdLink.snapshot returns)."""

    def __init__(self, jobs):
        self.jobs = {j.job_id: j for j in jobs}
        self.seq = 1

    def __call__(self):
        return JobSnapshot(dict(self.jobs), self.seq, 0.0)


def _tap(eng, tmp_path, src, *, pub=None, **kw):
    kw.setdefault("budget_ms", 1e6)          # the CPU twin path is not timed against 3 ms
    cfg = TapConfig(out_dir=str(tmp_path), **kw)
    puts = {} if pub is None else pub
    tap = PsrTap(eng, cfg=cfg, sid=13, g=1, host="n13", cell_rad=CELL, mjd_of_native=_clock,
                 jobs=src, publish=lambda k, v: puts.__setitem__(k, v))
    eng.psr_tap = tap
    return tap, puts


def _run(plan, ring, sky, eng, cycles):
    spec = plan.dms[0]
    sky.fill(ring, spec, 0, (max(cycles) + 1) * spec.hop + spec.max_neg)
    return [eng.process_cycle(k) for k in cycles]


def _beam(tmp_path, jid):
    hdr, data = read_filterbank(tmp_path / jid / "beam.fil")
    meta = json.loads((tmp_path / jid / "beam.json").read_text())
    return hdr, data, meta


# ---------------------------------------------------------------------------


PIX = [(5, 20), (17, 9), (12, 23)]          # interior, not the DC pixel (16, 16)


def test_tap_sum_reproduces_engine_image_at_integer_pixels(tmp_path):
    """sum_s tap[s, t - shifts[f, s]] == engine image[t, f, pixel] (every fine DM,
    every row of a cycle, three jobs batched on one DM, one with a burst)."""
    bursts = [Burst(d=0, f=1, t=2 * 384 + 100, l=PIX[0][0], m=PIX[0][1], amp=2.0)]
    plan, ring, sky, eng, cells = _setup(bursts)
    src = _Src([_job(f"j{i}", r, c, prio=10 - i) for i, (r, c) in enumerate(PIX)])
    tap, puts = _tap(eng, tmp_path, src)
    _run(plan, ring, sky, eng, [0, 1, 2])
    st = eng.states[0]
    spec = st.spec
    t0, t1 = spec.cycle_rows(2)
    tap.stop()
    assert spec.max_pos < spec.hop
    for i, (row, col) in enumerate(PIX):
        assert abs(eng.mask[row, col]) == 1.0
        hdr, fil, meta = _beam(tmp_path, f"j{i}")
        assert fil.shape == (3 * spec.hop, spec.n_stream) and meta["row_first"] == 0
        t = np.arange(t0, t1)
        for f in range(spec.n_fdm):
            idx = t[:, None] - spec.shifts[f][None, :] - meta["row_first"]
            pred = fil[idx, np.arange(spec.n_stream)[None, :]].astype(np.float64).sum(axis=1)
            img = st.image[np.mod(t, st.R_img), f, row * N + col].astype(np.float64)
            np.testing.assert_allclose(pred, img, rtol=2e-3, atol=3e-3)
        assert meta["state"] == "failed" and "stopped" in meta["error"]
    # the burst: fine DM 1 at row 2*384+100, pixel of job 0, positive and dominant
    hdr, fil, meta = _beam(tmp_path, "j0")
    f, tb = 1, 2 * 384 + 100
    ser = np.array([fil[tt - spec.shifts[f] , np.arange(spec.n_stream)].sum()
                    for tt in range(t0, t1)])
    assert int(np.argmax(ser)) + t0 == tb and ser.max() > 5 * np.std(ser)


def test_tap_at_production_absolute_rows(tmp_path):
    """Production row numbers (2026-12-04: rows ~5.95e8 tier A, the code / host rings
    wrapped ~1e5 times): the key identity and the per-row mapping still hold."""
    K0 = 1550739                                          # 595483776 / 384: the n01 test job
    plan, ring, sky, eng, cells = _setup(
        [Burst(d=0, f=2, t=(K0 + 2) * 384 + 57, l=PIX[1][0], m=PIX[1][1], amp=2.0)])
    spec = plan.dms[0]
    t_first = K0 * spec.hop
    assert t_first == 595483776
    mjd_c = _clock(t_first * spec.t_native)
    src = _Src([_job(f"p{i}", r, c, mjd_start=mjd_c - 1 / 86400.0, mjd_stop=mjd_c + 600 / 86400.0,
                     track_t=mjd_c + np.arange(-10.0, 600.0, 5.0) / 86400.0)
                for i, (r, c) in enumerate(PIX)])
    tap, _ = _tap(eng, tmp_path, src)
    sky.fill(ring, spec, t_first - 1000, 1000 + 3 * spec.hop)
    for k in (K0, K0 + 1, K0 + 2):
        eng.process_cycle(k)
    tap.stop()
    st = eng.states[0]
    t0, t1 = spec.cycle_rows(K0 + 2)
    t = np.arange(t0, t1)
    for i, (row, col) in enumerate(PIX):
        hdr, fil, meta = _beam(tmp_path, f"p{i}")
        assert meta["row_first"] == t_first and fil.shape == (3 * spec.hop, spec.n_stream)
        assert hdr["tstart"] == pytest.approx(mjd_c, abs=1e-9)
        assert min(meta["valid_frac_per_chan"]) == pytest.approx(1.0)
        for f in range(spec.n_fdm):
            idx = t[:, None] - spec.shifts[f][None, :] - t_first
            pred = fil[idx, np.arange(spec.n_stream)[None, :]].astype(np.float64).sum(axis=1)
            img = st.image[np.mod(t, st.R_img), f, row * N + col].astype(np.float64)
            np.testing.assert_allclose(pred, img, rtol=2e-3, atol=3e-3)
    # and the per-stream rows are the exact float64 DFT of the decoded values at those rows
    _h, fil, meta = _beam(tmp_path, "p1")
    dec = sky.decoded_block(0, t_first, 3 * spec.hop, spec.n_stream, V)
    r, c = PIX[1]
    scale = st.image_scale
    for s in (0, 17, 63):
        ce = np.asarray(cells[s])
        use = ce >= 0
        ph = np.exp(2j * np.pi * ((ce[use] // N - N // 2) * (r - N / 2)
                                  + (ce[use] % N - N // 2) * (c - N / 2)) / N)
        ref = (dec[s][:, use] * ph[None, :]).real.sum(axis=1) * scale / N ** 2
        np.testing.assert_allclose(fil[:, s], ref, rtol=1e-4, atol=1e-5 * np.abs(ref).max())


def test_nodata_rows_are_zero_and_not_counted_valid(tmp_path):
    """Ring-present rows whose codes are all 0 (the corr's NO_DATA while its sigma_hat is
    0) give exactly 0.0 and count as no data, not valid (the 2026-12-04 n01 test job)."""
    plan, ring, sky, eng, _ = _setup()
    spec = plan.dms[0]
    src = _Src([_job("nd", 5, 20)])
    tap, puts = _tap(eng, tmp_path, src)
    sky.fill(ring, spec, 0, 3 * spec.hop)
    raw, _dec = sky.rows(spec, 400, 10)
    raw[5] = 0                                            # stream 5: present, every code 0
    ring.push(0, 400, raw)
    for k in range(2):
        eng.process_cycle(k)
    tap.stop()
    _h, fil, meta = _beam(tmp_path, "nd")
    assert np.all(fil[400:410, 5] == 0.0) and np.all(fil[400:410, 6] != 0.0)
    n = 2 * spec.hop
    assert meta["valid_frac_per_chan"][5] == pytest.approx(1 - 10 / n)
    assert meta["nodata_frac_per_chan"][5] == pytest.approx(10 / n)
    assert meta["nodata_frac_per_chan"][6] == 0.0
    assert puts[status_key("nd", 13, 1)]["nodata_frac"] > 0


def test_tap_fractional_pixels_match_float64_dft(tmp_path):
    """At fractional positions the tap is the DFT of the exact decoded values
    (signed uv = cell index - N/2, row from m, col from l)."""
    plan, ring, sky, eng, cells = _setup()
    pos = [(7.3, 21.6), (16.5, 16.5), (25.81, 4.17)]
    src = _Src([_job(f"f{i}", r, c) for i, (r, c) in enumerate(pos)])
    tap, _ = _tap(eng, tmp_path, src)
    _run(plan, ring, sky, eng, [0, 1])
    tap.stop()
    spec = plan.dms[0]
    S = spec.n_stream
    scale = eng.states[0].image_scale
    n = 2 * spec.hop
    dec = sky.decoded_block(0, 0, n, S, V)
    for i, (r, c) in enumerate(pos):
        _h, fil, meta = _beam(tmp_path, f"f{i}")
        assert np.allclose(meta["positions"][0][1:], [r, c])
        ref = np.zeros((n, S))
        for s in range(S):
            ce = np.asarray(cells[s])
            use = ce >= 0
            U = ce[use] // N - N // 2
            W = ce[use] % N - N // 2
            ph = np.exp(2j * np.pi * (U * (r - N / 2) + W * (c - N / 2)) / N)
            ref[:, s] = (dec[s][:, use] * ph[None, :]).real.sum(axis=1) * scale / N ** 2
        np.testing.assert_allclose(fil[:n], ref, rtol=1e-4, atol=1e-5 * np.abs(ref).max())


def test_point_source_at_fractional_pixel_peaks_there():
    """A point source at a fractional pixel: the tap there sums every value in
    phase (= the value count); half a pixel away it is lower (smooth)."""
    rng = np.random.default_rng(1)
    S, Vv, R = 4, 40, 8
    U = rng.integers(-10, 11, size=(S, Vv)).astype(np.float64)
    W = rng.integers(-10, 11, size=(S, Vv)).astype(np.float64)
    y0, x0 = 13.37, 18.71
    vis = np.exp(-2j * np.pi * (U * (y0 - N / 2) + W * (x0 - N / 2)) / N)
    codes = np.zeros((S, Vv, R, 2), dtype=np.int8)
    codes[:, :, :, 0] = np.rint(100 * vis.real)[:, :, None]
    codes[:, :, :, 1] = np.rint(100 * vis.imag)[:, :, None]
    amp = torch.full((S, Vv), 0.01, dtype=torch.float64)
    yx = torch.tensor([[y0, x0], [y0 + 0.5, x0], [y0, x0 - 0.5], [round(y0), round(x0)]])
    q = tap_phasors(torch.from_numpy(U), torch.from_numpy(W), amp, yx, N)
    out = tap_rows(torch.from_numpy(codes), q, 3, 2).numpy().sum(axis=0)     # [J, n]
    assert np.allclose(out[0], S * Vv, rtol=2e-2)
    assert np.all(out[1:] < out[0][None, :] - 1.0)


def test_tap_rows_matches_numpy_with_ring_wrap_and_chunks():
    rng = np.random.default_rng(2)
    S, Vv, R, J = 6, 11, 50, 3
    codes = rng.integers(-8, 8, size=(S, Vv, R, 2)).astype(np.int8)
    q = rng.standard_normal((S, J, Vv, 2)).astype(np.float32)
    t0, n = 40, 30                                   # wraps at R
    slots = np.mod(np.arange(t0, t0 + n), R)
    ref = np.einsum("svtc,sjvc->sjt", codes[:, :, slots].astype(np.float64), q.astype(np.float64))
    for tmp in (1, 4096, 1 << 30):
        out = tap_rows(torch.from_numpy(codes), torch.from_numpy(q), t0, n, max_tmp_bytes=tmp)
        np.testing.assert_allclose(out.numpy(), ref, rtol=1e-5, atol=1e-4)


def test_stage2_shifts_are_standard_dedispersion_at_the_channel_refs():
    """Contract channel table: stream c = g*4+s, descending, uniform foff ~ -2.93 MHz; the
    production plan's stage 2 is rint(K DM (1/nu_bot^2 - 1/ref_c^2) / T) at exactly those
    refs, and the engine reads stream c at row t - shifts[f, c] (channel c's sample j lands
    in output row j + shifts: a standard dedisperser at ref_c delays the higher channels)."""
    from dsart.common.constants import K_DM_MS_GHZ2_PC, NATIVE_SAMPLE_US, NU_BOT_PROC_GHZ
    from dsart.x2.opoint import opoint_from_id
    from dsart.x2.plan import build_tiered_plan_for_opoint, subband_ref_freqs_GHz

    refs_ghz = subband_ref_freqs_GHz(2, 4).reshape(-1)
    refs = refs_ghz * 1e3
    assert refs.size == 64 and np.all(np.diff(refs) < 0)
    foff = refs[1] - refs[0]
    assert -3.0 < foff < -2.8
    assert np.allclose(np.diff(refs), foff, atol=1e-6)
    plan = build_tiered_plan_for_opoint(opoint_from_id("2x-gridded-ns4-cint4"))
    for d in (0, int(plan.n_coarse) - 1):
        fines = plan.fine_dm[plan.fines_of(d)]
        T = int(plan.coarse_t_native[d]) * NATIVE_SAMPLE_US
        a2 = 1e3 * K_DM_MS_GHZ2_PC * (1.0 / float(NU_BOT_PROC_GHZ) ** 2 - 1.0 / refs_ghz ** 2)
        want = np.rint(a2[None, :] * fines[:, None] / T).astype(np.int32)
        assert np.array_equal(plan.stage2_for_coarse(d), want)
        assert np.all(want[:, 0] >= want[:, -1])     # highest channel delayed most


def test_cancel_mid_window(tmp_path):
    """Key deleted while recording: closed at the next cycle (beam.fil, beam.json, DONE,
    state cancelled), never tapped again, the cycle unaffected."""
    plan, ring, sky, eng, _ = _setup()
    src = _Src([_job("c0", 5, 20, prio=2.0), _job("c1", 17, 9, prio=1.0)])
    tap, puts = _tap(eng, tmp_path, src)
    spec = plan.dms[0]
    sky.fill(ring, spec, 0, 5 * spec.hop)
    eng.process_cycle(0)
    eng.process_cycle(1)
    del src.jobs["c0"]
    res = eng.process_cycle(2)
    assert res.per_dm[0] is not None and "psr_tap" in res.phase_ms
    eng.process_cycle(3)
    tap._drain()
    _h, fil, meta = _beam(tmp_path, "c0")
    assert (tmp_path / "c0" / "DONE").exists()
    assert meta["state"] == "cancelled" and fil.shape[0] == 2 * spec.hop
    assert "track" not in meta["job"] and meta["job"]["job_id"] == "c0"
    assert puts[status_key("c0", 13, 1)]["state"] == "cancelled"
    assert "c0" not in tap.runs and "c1" in tap.runs
    # the other job keeps recording; a re-appearing key is not restarted
    src.jobs["c0"] = _job("c0", 5, 20, prio=2.0)
    eng.process_cycle(4)
    assert "c0" not in tap.runs
    tap.stop()
    _h, fil1, meta1 = _beam(tmp_path, "c1")
    assert fil1.shape[0] == 5 * spec.hop


def test_track_ending_cancels_and_window_end_is_done(tmp_path):
    plan, ring, sky, eng, _ = _setup()
    spec = plan.dms[0]
    cyc = 6144 * NATIVE_S / 86400.0
    short = _job("tr", 5, 20, track_t=[MJD0 - 1 / 86400.0, MJD0 + 0.25 / 86400.0])  # ends early
    done = _job("dn", 17, 9, mjd_stop=MJD0 + 1.5 * cyc)
    src = _Src([short, done])
    tap, puts = _tap(eng, tmp_path, src, track_slack_s=0.0)
    sky.fill(ring, spec, 0, 6 * spec.hop)
    for k in range(4):
        eng.process_cycle(k)
    tap._drain()
    assert json.loads((tmp_path / "tr" / "beam.json").read_text())["state"] == "cancelled"
    m = json.loads((tmp_path / "dn" / "beam.json").read_text())
    assert m["state"] == "done" and m["n_samples"] == 2 * spec.hop
    assert puts[status_key("dn", 13, 1)]["state"] == "done"


def test_job_vanished_before_start_never_starts(tmp_path):
    plan, ring, sky, eng, _ = _setup()
    spec = plan.dms[0]
    cyc = 6144 * NATIVE_S / 86400.0
    later = _job("late", 5, 20, mjd_start=MJD0 + 2.5 * cyc)
    other = _job("other_dm", 5, 20, d=7)                     # not owned by this half
    src = _Src([later, other])
    tap, puts = _tap(eng, tmp_path, src)
    sky.fill(ring, spec, 0, 6 * spec.hop)
    eng.process_cycle(0)
    eng.process_cycle(1)
    del src.jobs["late"]
    for k in (2, 3, 4):
        eng.process_cycle(k)
    tap.stop()
    assert not (tmp_path / "late").exists() and not (tmp_path / "other_dm").exists()
    assert not puts


def test_lag_pauses_the_tap_and_never_drops(tmp_path):
    # 2026-12-04: C2 cutout builds pushed the ring lag past 600 ms (and the tap's
    # measured GPU time to ~100 ms) while the search kept real time; the old rule
    # dropped B1916+14, J1935+1726 and B1933+16. Now the tap pauses (zero-filled
    # gap) and resumes with hysteresis; no job is dropped.
    plan, ring, sky, eng, _ = _setup()
    spec = plan.dms[0]
    src = _Src([_job("hi", 5, 20, prio=100.0), _job("lo", 17, 9, prio=1.0)])
    tap, puts = _tap(eng, tmp_path, src, budget_ms=0.0)       # always "over budget"
    lag = {0: 250.0, 1: 250.0, 2: 1000.0, 3: 500.0, 4: 3050.0, 5: 390.0, 6: 250.0, 7: 250.0}
    k_now = [0]
    tap.lag_fn = lambda: (lag[k_now[0]], 0)
    sky.fill(ring, spec, 0, 9 * spec.hop + spec.max_neg)
    paused = []
    for k in range(8):
        k_now[0] = k
        eng.process_cycle(k)
        assert sorted(tap.runs) == ["hi", "lo"]
        paused.append(tap.paused)
    # pause at 1000 ms, stay paused at 500 (> resume 400) and 3050, resume at 390
    assert paused == [False, False, True, True, True, False, False, False]
    assert tap.counters["pauses"] == 1 and tap.counters["paused_cycles"] == 3
    assert tap.counters["dropped"] == 0 and tap.counters["over_budget_cycles"] > 0
    assert puts[status_key("lo", 13, 1)]["state"] == "recording"
    tap.stop()
    for jid in ("hi", "lo"):
        _h, f, m = _beam(tmp_path, jid)
        assert m["paused_cycles"] == 3 and m["gap_rows"] == 3 * spec.hop
        assert f.shape[0] == 8 * spec.hop                    # time stays contiguous
        assert np.all(f[2 * spec.hop:5 * spec.hop] == 0.0)
        assert np.any(f[:2 * spec.hop] != 0.0) and np.any(f[5 * spec.hop:] != 0.0)


def test_over_budget_without_lag_keeps_jobs(tmp_path):
    # 2026-12-04: a C2 cutout build on the same GPU inflated the tap's measured
    # time to ~100 ms while the search kept real time; that must not drop jobs
    plan, ring, sky, eng, _ = _setup()
    spec = plan.dms[0]
    src = _Src([_job("hi", 5, 20, prio=100.0), _job("lo", 17, 9, prio=1.0)])
    tap, puts = _tap(eng, tmp_path, src, budget_ms=0.0)       # always over budget
    tap.lag_fn = lambda: (250.0, 0)                           # normal ring lag, no seeks
    sky.fill(ring, spec, 0, 10 * spec.hop)
    for k in range(8):
        eng.process_cycle(k)
        assert sorted(tap.runs) == ["hi", "lo"] and not tap.paused
    assert tap.counters["dropped"] == 0 and tap.counters["pauses"] == 0
    tap.stop()


def test_max_jobs_drop_and_seek_gap(tmp_path):
    plan, ring, sky, eng, _ = _setup()
    spec = plan.dms[0]
    src = _Src([_job("a", 5, 20, prio=3.0), _job("b", 17, 9, prio=2.0), _job("c", 12, 23, prio=1.0)])
    tap, puts = _tap(eng, tmp_path, src, max_jobs=2)
    seeks = [0]
    tap.lag_fn = lambda: (0.0, seeks[0])
    sky.fill(ring, spec, 0, 6 * spec.hop)
    eng.process_cycle(0)
    assert sorted(tap.runs) == ["a", "b"]
    assert puts[status_key("c", 13, 1)]["state"] == "dropped"
    eng.process_cycle(1)
    seeks[0] = 1                                             # a lag-recovery seek
    eng.process_cycle(3)
    assert sorted(tap.runs) == ["a", "b"]                    # a seek no longer drops a job
    assert tap.counters["seeks"] == 1
    tap.stop()
    # the seek's skipped cycle 2 is zero-filled: time stays contiguous
    for jid in ("a", "b"):
        _h, f, m = _beam(tmp_path, jid)
        assert f.shape[0] == 4 * spec.hop and m["gap_rows"] == spec.hop
        assert np.all(f[2 * spec.hop:3 * spec.hop] == 0.0)


def test_tap_exception_fails_job_never_the_cycle(tmp_path, monkeypatch):
    import dsart.x2.psr.tap as tapmod

    plan, ring, sky, eng, _ = _setup()
    spec = plan.dms[0]
    src = _Src([_job("x", 5, 20)])
    tap, puts = _tap(eng, tmp_path, src)
    sky.fill(ring, spec, 0, 4 * spec.hop)
    ref = OwnerEngine(plan, {0: eng.states[0].inp}, ring, eng.cfg)
    eng.process_cycle(0)
    ref.process_cycle(0)

    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(tapmod, "tap_rows", boom)
    r1 = eng.process_cycle(1)
    r2 = ref.process_cycle(1)
    assert [c.snr for c in r1.candidates] == [c.snr for c in r2.candidates]
    assert np.array_equal(r1.per_dm[0].sigma_applied, r2.per_dm[0].sigma_applied)
    tap._drain()
    assert json.loads((tmp_path / "x" / "beam.json").read_text())["state"] == "failed"
    assert puts[status_key("x", 13, 1)]["state"] == "failed"
    # a tap whose on_cycle itself raises is contained by the engine
    eng.psr_tap.on_cycle = boom
    eng.process_cycle(2)


def test_full_writer_queue_drops_rows_and_zero_fills(tmp_path):
    plan, ring, sky, eng, _ = _setup()
    spec = plan.dms[0]
    src = _Src([_job("q", 5, 20)])
    tap, _ = _tap(eng, tmp_path, src, queue_items=1)        # writer not started: queue fills
    sky.fill(ring, spec, 0, 5 * spec.hop)
    for k in range(3):
        eng.process_cycle(k)
    assert tap.counters["dropped_rows"] == 2 * spec.hop
    tap._drain()
    eng.process_cycle(3)
    tap.stop()
    _h, fil, meta = _beam(tmp_path, "q")
    assert fil.shape[0] == 4 * spec.hop
    assert meta["dropped_rows"] == 2 * spec.hop and meta["gap_rows"] == 2 * spec.hop
    assert np.all(fil[spec.hop:3 * spec.hop] == 0) and np.any(fil[3 * spec.hop:] != 0)


def test_writer_thread_end_to_end_and_header(tmp_path):
    plan, ring, sky, eng, _ = _setup()
    spec = plan.dms[0]
    src = _Src([_job("w", 5, 20)])
    tap, _ = _tap(eng, tmp_path, src)
    tap.start()
    sky.fill(ring, spec, 0, 4 * spec.hop)
    for k in range(3):
        eng.process_cycle(k)
    tap.stop()
    hdr, fil, meta = _beam(tmp_path, "w")
    refs = np.asarray(meta["ref_freqs_mhz"])
    assert hdr["nbits"] == 32 and hdr["nchans"] == 64 and hdr["nifs"] == 1
    assert hdr["fch1"] == pytest.approx(refs[0]) and hdr["foff"] == pytest.approx(refs[1] - refs[0])
    assert hdr["tsamp"] == pytest.approx(16 * NATIVE_S) and hdr["tstart"] == pytest.approx(MJD0)
    assert hdr["source_name"] == "Jw"
    assert fil.shape == (3 * spec.hop, 64) and len(meta["valid_frac_per_chan"]) == 64
    assert meta["valid_frac_per_chan"][0] == pytest.approx(1.0)
    assert meta["stage2_bins"] == [int(v) for v in spec.shifts[1]]
    assert (tmp_path / "w" / "DONE").exists()


def test_invalid_rows_are_zero(tmp_path):
    plan, ring, sky, eng, _ = _setup()
    spec = plan.dms[0]
    src = _Src([_job("v", 5, 20)])
    tap, _ = _tap(eng, tmp_path, src)
    sky.fill(ring, spec, 0, 3 * spec.hop)
    raw, _dec = sky.rows(spec, 400, 10)
    valid = np.ones((spec.n_stream, 10), bool)
    valid[3] = False
    ring.push(0, 400, raw, valid)
    for k in range(2):
        eng.process_cycle(k)
    tap.stop()
    _h, fil, meta = _beam(tmp_path, "v")
    assert np.all(fil[400:410, 3] == 0.0) and np.all(fil[400:410, 4] != 0.0)
    assert meta["valid_frac_per_chan"][3] == pytest.approx(1 - 10 / (2 * spec.hop))


# ---------------------------------------------------------------------------


def test_filterbank_roundtrip(tmp_path):
    w = FilterbankWriter(tmp_path / "x.fil", source_name="B1933+16", fch1=1498.5, foff=-2.93,
                         nchans=4, tsamp=0.000524288, tstart=61378.5)
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    w.write(a)
    w.write_zeros(2)
    w.close()
    hdr, d = read_filterbank(tmp_path / "x.fil")
    assert hdr["source_name"] == "B1933+16" and hdr["nbits"] == 32 and hdr["data_type"] == 1
    assert hdr["tstart"] == 61378.5 and hdr["foff"] == -2.93
    assert np.array_equal(d[:3], a) and np.all(d[3:] == 0) and d.shape == (5, 4)


def test_job_parse_interp_and_coverage():
    j = dict(schema=1, job_id="J1935+1616_20261204T222700", psr="J1935+1616", dm=158.52,
             coarse_d=7, fine_global=123, priority=2300.0, mjd_start=61378.93542,
             mjd_stop=61378.94514, track=[[61378.93554, -0.0249, 0.0001],
                                          [61378.93542, -0.0251, 0.0001]], created_unix=1.0)
    jobs, bad = parse_jobs([("/cmd/psrtrack/" + j["job_id"], json.dumps(j).encode()),
                            ("/cmd/psrtrack/bad", b"{not json"),
                            ("/cmd/psrtrack/other", json.dumps(dict(j, job_id="x")))])
    assert bad == 2 and list(jobs) == [j["job_id"]]
    tj = jobs[j["job_id"]]
    mid = 0.5 * (61378.93542 + 61378.93554)
    assert tj.lm_at(mid) == pytest.approx((-0.0250, 0.0001))
    assert tj.lm_at(61378.93554 + 30 / 86400.0) is None
    assert tj.lm_at(61378.93554 + 10 / 86400.0) is not None          # within the slack
    gap = TrackJob.from_dict(dict(j, track=[[61378.0, 0, 0], [61378.01, 0, 0]]))
    assert gap.lm_at(61378.005) is None                                # 864 s between points


def test_etcd_link_with_fake_store():
    store = {}
    fail = [False]

    def get_prefix():
        if fail[0]:
            raise ConnectionError("etcd down")
        return list(store.items())
    puts = {}
    link = EtcdLink(poll_s=5.0, get_prefix=get_prefix, put=lambda k, v: puts.__setitem__(k, v))
    j = dict(schema=1, job_id="J1", psr="J1", dm=10.0, coarse_d=0, fine_global=0, priority=1,
             mjd_start=1.0, mjd_stop=2.0, track=[[1.0, 0.0, 0.0]])
    store["/cmd/psrtrack/J1"] = json.dumps(j)
    assert link.snapshot().seq == 0
    assert link.poll_once() and list(link.snapshot().jobs) == ["J1"]
    fail[0] = True
    assert not link.poll_once()                       # a failed poll keeps the last snapshot
    assert list(link.snapshot().jobs) == ["J1"] and link.counters["poll_fail"] == 1
    fail[0] = False
    del store["/cmd/psrtrack/J1"]
    assert link.poll_once() and link.snapshot().jobs == {}
    link.publish("/mon/psrtrack/J1/s13g1", dict(state="recording", x=float("nan")))
    link.publish("/mon/psrtrack/J1/s13g1", dict(state="done", x=1.0))
    link.flush_once()
    assert puts == {"/mon/psrtrack/J1/s13g1": dict(state="done", x=1.0)}


def test_service_flags_and_config_args():
    """The search halves' yaml args parse with the service's parser and enable the tap."""
    import yaml
    from pathlib import Path

    cfg = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "opoints" / "2x"
                          / "dsart_search_rt.yaml").read_text())
    halves = [r for r in cfg["routines"] if r["name"].startswith("search_compute_")]
    assert len(halves) == 2
    for r in halves:
        args = r["args"].split()
        assert "--psrtrack-enable" in args
        assert args[args.index("--psrtrack-dir") + 1] == "/home/ubuntu/data/psrtrack"
        assert float(args[args.index("--psrtrack-budget-ms") + 1]) == 3.0
        assert int(args[args.index("--psrtrack-max-jobs") + 1]) == 8


def test_geometry_from_csr_matches_value_cells():
    plan, ring, sky, eng, cells = _setup()
    g = DmTapGeom.build(eng.states[0])
    for s in range(plan.n_stream):
        ce = np.asarray(cells[s])
        use = ce >= 0
        assert np.array_equal(g.U[s, use], ce[use] // N - N // 2)
        assert np.array_equal(g.W[s, use], ce[use] % N - N // 2)
        assert np.all(g.amp[s, ~use] == 0)


# ---------------------------------------------------------------------------
# GPU (x2_gpu: only with production stopped -- tools/x2/node_cpu_tests.sh -g 0 -n <node>
# -t psrtap -- tests/x2/test_psr_tap.py; add -s via PYTEST_ADDOPTS to see the timings)
# ---------------------------------------------------------------------------


def _gpu(fn):
    fn = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")(fn)
    return pytest.mark.x2_gpu(fn)


@_gpu
def test_gpu_tap_production_size_equals_cpu_and_engine_image_and_fits_budget(tmp_path):
    """Production-size half (the op-point's real plan + value map from the fixture
    antenna positions, the production kernels: staged K1, fused FFT, reg K3b) on a
    random-code ring: (1) the GPU tap == the torch tap on the CPU from the device code
    ring; (2) sum_s tap[t - shifts[f, s]] == the GPU engine's fp16 image at integer pixels
    (pins the orientation through the real fused K2/K3a + row fold); (3) 1 / 3 / 8 jobs on
    the tier-A DM cost < the 3 ms budget per cycle (host and GPU); prints the timings."""
    import os
    import time as _time
    from pathlib import Path

    from dsart.grid.baseline_grid import build_value_map_for_opoint
    from dsart.grid.sparsity_pattern import core_baseline_mask_from_station_numbers
    from dsart.x2.opoint import opoint_from_id
    from dsart.x2.plan import build_tiered_plan_for_opoint
    from dsart.x2.search.geometry import owner_plan_from_tiered
    from dsart.x2.search.service import PrimeRing
    from dsart.x2.search.valuemap import dm_inputs_from_value_map

    fid = os.environ.get("DSART_PSRTAP_OPOINT", "2x-gridded-ns4-cint4")
    fix = Path(__file__).resolve().parents[1] / "fixtures" / "x2" / "dsa110_antpos.npz"
    z = np.load(fix)
    op = opoint_from_id(fid)
    vm = build_value_map_for_opoint(op, z["antpos_e"], z["antpos_n"],
                                    is_core_baseline_mask=core_baseline_mask_from_station_numbers(
                                        z["station"]), dec_deg=16.27)
    s_main = {8: 0.3534, 10: 0.1932, 12: 0.1055}[int(op.bits_main)]
    s_heavy = {2: 0.0773, 4: 0.0547}[int(op.n_sub)]
    inp = dm_inputs_from_value_map(vm, s_main=s_main, s_heavy=s_heavy, bits_main=op.bits_main)
    plan = build_tiered_plan_for_opoint(op)
    oplan = owner_plan_from_tiered(plan, half=0)
    inputs = {s.d: inp for s in oplan.dms}
    ring = PrimeRing(oplan, {d: inputs[d].fmt for d in inputs})
    cfg = EngineConfig(backend="gpu", fft_mode="fused", families=("b3x",), k3b_impl="reg",
                       k1_impl="staged", wait_timeout_s=10.0)
    eng = OwnerEngine(oplan, inputs, ring, cfg)
    Ng = cfg.n_grid
    dA = oplan.dms[0].d                                   # tier A (lowest d of the half)
    st = eng.states[dA]
    spec = st.spec
    x = eng._gpu.dm[dA]

    def cycle(k):
        a = _time.perf_counter()
        eng.process_cycle(k)
        eng._gpu.pop_gpu_ms()
        return 1e3 * (_time.perf_counter() - a)

    k = 1550739 - 4                                       # production-like absolute rows
    for _ in range(4):                                    # warm-up
        cycle(k)
        k += 1
    walls_off = []
    for _ in range(10):
        walls_off.append(cycle(k))
        k += 1
    pix = [(100, 150), (148, 91), (60, 200), (200, 60)]
    frac = [(130.4, 120.7), (128.0, 128.0), (175.5, 140.1), (110.8, 99.3)]
    for r, c in pix:
        assert abs(eng.mask[r, c]) == 1.0
    report = {}
    for nj in (8, 3, 1):
        pos = (pix + frac)[:nj]
        mjd_c = _clock(k * 6144)
        jobs = [_job(f"g{nj}_{i}", r, c, prio=100 - i, d=dA, n_grid=Ng,
                     mjd_start=mjd_c - 1.0, mjd_stop=mjd_c + 1.0,
                     track_t=mjd_c + np.arange(-10.0, 3600.0, 5.0) / 86400.0)
                for i, (r, c) in enumerate(pos)]
        out_dir = tmp_path / f"j{nj}"
        tap = PsrTap(eng, cfg=TapConfig(out_dir=str(out_dir), budget_ms=3.0), sid=1, g=0,
                     host="n01", cell_rad=CELL, mjd_of_native=_clock, jobs=_Src(jobs),
                     publish=lambda kk, v: None)
        tap.start()
        eng.psr_tap = tap
        yx = np.array(pos, dtype=np.float64)
        U, W, amp = tap.geom[dA].tensors("cpu")
        q_cpu = tap_phasors(U, W, amp, torch.from_numpy(yx), Ng)
        k_first = k
        host_ms, gpu_ms, walls_on, ref_rows = [], [], [], {}
        for i in range(12):
            walls_on.append(cycle(k))
            host_ms.append(tap.last_host_ms)
            gpu_ms.append(tap.last_gpu_ms)
            if i < 3:                                     # CPU reference from the device ring
                torch.cuda.synchronize()
                t0, t1 = spec.cycle_rows(k)
                ref_rows[k] = tap_rows(x.codes.cpu(), q_cpu, t0, t1 - t0).numpy()  # [S, J, n]
            k += 1
        k_last = k - 1
        torch.cuda.synchronize()
        img = x.image.cpu().numpy()                       # [R_img, F, N*N] fp16
        eng.psr_tap = None
        tap.stop()
        report[nj] = dict(tap_host_ms=np.round(host_ms[1:], 3).tolist(),
                          tap_gpu_ms=np.round(gpu_ms[1:], 3).tolist(),
                          wall_on_ms_median=round(float(np.median(walls_on[1:])), 1))
        print(f"\npsrtap GPU {nj} jobs on DM {dA} (S={spec.n_stream}, V={inp.c_v.shape[1]}, "
              f"hop={spec.hop}): {report[nj]}; wall off median "
              f"{float(np.median(walls_off)):.1f} ms", flush=True)
        for j, job in enumerate(jobs):
            _h, fil, meta = _beam(out_dir, job.job_id)
            assert meta["row_first"] == spec.cycle_rows(k_first)[0]
            for kk, ref in ref_rows.items():
                t0, t1 = spec.cycle_rows(kk)
                got = fil[t0 - meta["row_first"]:t1 - meta["row_first"]]          # [n, S]
                np.testing.assert_allclose(got, ref[:, j, :].T, rtol=1e-4,
                                           atol=1e-4 * float(np.abs(ref).max()))
            if j < len(pix):
                r, c = pix[j]
                t0, t1 = spec.cycle_rows(k_last)
                t = np.arange(t0, t1)
                for f in range(0, spec.n_fdm, max(1, spec.n_fdm // 5)):
                    idx = t[:, None] - spec.shifts[f][None, :] - meta["row_first"]
                    pred = fil[idx, np.arange(spec.n_stream)[None, :]].astype(np.float64).sum(1)
                    got = img[np.mod(t, st.R_img), f, r * Ng + c].astype(np.float64)
                    np.testing.assert_allclose(pred, got, rtol=3e-3, atol=5e-3)
        assert not any(tap.counters[key] for key in ("errors", "dropped_rows", "dropped", "pauses"))
        assert float(np.median(host_ms[1:])) < 3.0 and float(np.max(gpu_ms[2:])) < 3.0
