"""dsart.x2.psr.beam_ref: the 64-stream pulsar beam reproduces the 2x image.

Synthetic data only (a small value map, frame-v2 rows packed with the
production codec): the sum of the per-stream beams with a fine DM's stage-2
shifts equals ``search2x_ref.reimage_from_raw`` at every integer pixel; a
point source peaks at its (fractional) position; the grid form equals the
single-position form; the value-map npz round-trips; the delays are the
plan's stage-2 shifts unrounded.
"""
from __future__ import annotations

import numpy as np
import pytest

from dsart.x2.cutout.raw_archive import RawSlab
from dsart.x2.psr import beam_ref as B
from dsart.x2.search.codec import RowFormat, pack_frame2_rows

N = 32
S = 8
V = 40
NH = 5
BITS = 8              # complex bits (4 per component)


def _vm(seed=0):
    rng = np.random.default_rng(seed)
    streams = []
    for s in range(S):
        nv = V - (s % 3)
        cr = rng.integers(2, N - 2, nv)
        cc = rng.integers(2, N - 2, nv)
        cr[-1] = -1                                   # one unused value
        cc[-1] = -1
        nc = rng.integers(1, 6, nv)
        streams.append(B.VMStream(cell_row=cr.astype(np.int64), cell_col=cc.astype(np.int64),
                                  n_contrib=nc.astype(np.int64), n_heavy=NH))
    return B.VMLite(n_grid=N, cell_lambda=1.0 / (N * 2.18e-4), normalise=True, heavy_threshold=3,
                    pattern_id=1234, n_sub=4, streams=tuple(streams))


def _slab(vm, *, n_rows=96, row0=1000, seed=1, src=None, shifts=None, t_burst=None):
    """Random codes (+ an optional dispersed point source at fractional (row, col))."""
    rng = np.random.default_rng(seed)
    fmts = [RowFormat("frame2", n_values=sv.n_values, n_heavy=sv.n_heavy, bits=BITS // 2)
            for sv in vm.streams]
    nb = max(f.row_bytes for f in fmts)
    codes = np.zeros((S, n_rows, nb), np.uint8)
    for s, (sv, f) in enumerate(zip(vm.streams, fmts)):
        re = rng.integers(-3, 4, (n_rows, sv.n_values))
        im = rng.integers(-3, 4, (n_rows, sv.n_values))
        re[:, :NH] = rng.integers(-40, 41, (n_rows, NH))
        im[:, :NH] = rng.integers(-40, 41, (n_rows, NH))
        if src is not None:
            y, x = src[0] - N // 2, src[1] - N // 2
            U = sv.cell_row - N // 2
            W = sv.cell_col - N // 2
            vis = np.exp(-2j * np.pi * (U * y + W * x) / N)
            r = t_burst - int(shifts[s]) - row0
            re[r, NH:] = np.clip(np.rint(6 * vis.real[NH:]), -7, 7)
            im[r, NH:] = np.clip(np.rint(6 * vis.imag[NH:]), -7, 7)
            re[r, :NH] = np.rint(100 * vis.real[:NH])
            im[r, :NH] = np.rint(100 * vis.imag[:NH])
        codes[s, :, :f.row_bytes] = pack_frame2_rows(re, im, f)
    valid = np.ones((S, n_rows), np.uint8)
    valid[3, 7] = 0
    sh = np.stack([np.zeros(S, np.int32), np.arange(S, dtype=np.int32) * 2]) if shifts is None \
        else np.stack([np.zeros(S, np.int32), np.asarray(shifts, np.int32)])
    return RawSlab(d=3, codes=codes, valid=valid, row0=row0, t_native=16, shifts=sh,
                   fine_global=np.array([10, 11], np.int32),
                   extra=dict(bits_main=BITS, pattern_id=1234))


def _ref_module():
    from dsart.x2.ref import search2x_ref as R
    try:
        import dsart.image.imager  # noqa: F401
        return R, None
    except ImportError:
        orig = R.ref_edge_mask

        def mask(n, kernel_support=1):
            ii, jj = np.indices((n, n))
            m = np.where((ii + jj) % 2 == 0, 1.0, -1.0)
            m[n // 2, n // 2] = 0.0
            return m
        R.ref_edge_mask = mask
        return R, orig


def test_beam_sum_equals_reference_image():
    R, orig = _ref_module()
    try:
        vm = _vm()
        slab = _slab(vm)
        f_loc = 1
        sh = slab.shifts[f_loc]
        t0, nt = 1000 + int(sh.max()), 24
        img = R.reimage_from_raw(slab, f_loc, t0, nt, ext_factor=1, value_map=vm)   # [nt, N, N]
        mask = R.ref_edge_mask(N, 1)
        rows = np.arange(t0, t0 + nt)
        for (r, c) in [(16, 17), (5, 9), (20, 3), (29, 28), (16, 16)]:
            bm, ok = B.stream_beams(slab, vm, lo=slab.row0, n=slab.n_rows, rows=r, cols=c)
            s, nval = B.dedisperse(bm, ok, sh, lo=slab.row0, out_rows=rows)
            want = img[:, r, c]
            if mask[r, c] == 0:                  # the DC pixel is masked by the imager only
                assert np.all(want == 0)
                continue
            np.testing.assert_allclose(s, want, rtol=1e-10, atol=1e-10)
        assert ok[3, 7] == 0 and ok.sum() == ok.size - 1
    finally:
        if orig is not None:
            R.ref_edge_mask = orig


def test_point_source_peaks_at_fractional_position():
    vm = _vm(seed=2)
    shifts = np.arange(S) * 3
    src = (14.3, 19.6)
    slab = _slab(vm, seed=3, src=src, shifts=shifts, t_burst=1060)
    rows = np.arange(1040, 1080)
    grid = [(dy, dx) for dy in np.arange(-1, 1.01, 0.1) for dx in np.arange(-1, 1.01, 0.1)]
    val = []
    for dy, dx in grid:
        bm, ok = B.stream_beams(slab, vm, lo=slab.row0, n=slab.n_rows, rows=src[0] + dy,
                                cols=src[1] + dx)
        s, _ = B.dedisperse(bm, ok, shifts, lo=slab.row0, out_rows=rows)
        val.append(s[rows == 1060][0])
    k = int(np.argmax(val))
    assert abs(grid[k][0]) <= 0.21 and abs(grid[k][1]) <= 0.21
    # and the burst is at t_burst in time at the true position
    bm, ok = B.stream_beams(slab, vm, lo=slab.row0, n=slab.n_rows, rows=src[0], cols=src[1])
    s, _ = B.dedisperse(bm, ok, shifts, lo=slab.row0, out_rows=rows)
    assert rows[int(np.argmax(s))] == 1060


def test_grid_equals_single_positions_and_moving_track():
    vm = _vm(seed=4)
    slab = _slab(vm, seed=5)
    n = slab.n_rows
    rr = np.linspace(12.0, 12.6, n)                    # a moving track
    cc = np.linspace(20.0, 17.0, n)
    offs = np.array([[0.0, 0.0], [1.0, -2.0], [-0.5, 0.25]])
    g, okg = B.stream_beams_grid(slab, vm, lo=slab.row0, n=n, rows=rr, cols=cc, offsets=offs,
                                 chunk=16, dtype=np.complex128)
    for p, (dy, dx) in enumerate(offs):
        b, ok = B.stream_beams(slab, vm, lo=slab.row0, n=n, rows=rr + dy, cols=cc + dx, chunk=16)
        np.testing.assert_allclose(g[p], b, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(ok, okg)
    # chunk=1 is exact per-row positions
    b1, _ = B.stream_beams(slab, vm, lo=slab.row0, n=n, rows=rr, cols=cc, chunk=1)
    for i in (0, 37, n - 1):
        bi, _ = B.stream_beams(slab, vm, lo=slab.row0, n=n, rows=rr[i], cols=cc[i])
        np.testing.assert_allclose(b1[:, i], bi[:, i], rtol=1e-10, atol=1e-12)
    # a sidereal-rate track (0.32 px/s = 1.7e-4 px per 0.52 ms row): chunking is invisible
    rs = 12.0 + 1.7e-4 * np.arange(n)
    b1, _ = B.stream_beams(slab, vm, lo=slab.row0, n=n, rows=rs, cols=cc[0], chunk=1)
    b64, _ = B.stream_beams(slab, vm, lo=slab.row0, n=n, rows=rs, cols=cc[0], chunk=64)
    assert np.max(np.abs(b1 - b64)) < 0.02 * np.max(np.abs(b1))


def test_value_map_npz_roundtrip(tmp_path):
    vm = _vm(seed=6)
    p = tmp_path / "vm.npz"
    B.value_map_to_npz(vm, p)
    vm2 = B.value_map_from_npz(p)
    assert vm2.pattern_id == vm.pattern_id and vm2.n_grid == N and vm2.normalise
    for a, b in zip(vm.streams, vm2.streams):
        np.testing.assert_array_equal(a.cell_row, b.cell_row)
        np.testing.assert_array_equal(a.cell_col, b.cell_col)
        np.testing.assert_array_equal(a.n_contrib, b.n_contrib)
        assert a.n_heavy == b.n_heavy
    assert B.image_scale(vm2) == pytest.approx(B.image_scale(vm))


def test_dm_delays_are_unrounded_stage2():
    from dsart.x2 import plan as P
    a2 = P.stage2_coeff_us(2, 4).reshape(-1)
    ref = P.subband_ref_freqs_GHz(2, 4)
    T = 16 * P.NATIVE_SAMPLE_US
    for dm in (100.0, 158.52, 523.7, 1490.0):
        d = B.dm_delays_rows(dm, ref, t_sample_s=T * 1e-6)
        np.testing.assert_allclose(d, a2 * dm / T, rtol=1e-12)
        assert np.all(np.diff(d) < 0)          # streams in descending frequency: delay to the bottom falls
    assert d.shape == (64,)


def test_fine_shifts_for_dm_on_production_plan():
    import os
    path = "/home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz"
    if not os.path.isfile(path):
        pytest.skip("production plan not on this host")
    from dsart.x2 import plan as P
    plan = P.TieredDmPlan.from_npz(path)
    d, f, sh, fdm = B.fine_shifts_for_dm(plan, 158.52)
    assert plan.fine_to_coarse[f] == d and abs(fdm - 158.52) < 3.0
    T = float(plan.coarse_t_native[d]) * P.NATIVE_SAMPLE_US * 1e-6
    np.testing.assert_array_equal(
        np.rint(B.dm_delays_rows(fdm, P.subband_ref_freqs_GHz(plan.chan_sum_factor, plan.n_sub),
                                 t_sample_s=T)).astype(np.int64), sh)
    # below the plan floor: the lowest fine DM
    d0, f0, _, fdm0 = B.fine_shifts_for_dm(plan, 3.0)
    assert fdm0 == pytest.approx(float(np.min(plan.fine_dm)))
