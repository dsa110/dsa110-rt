"""K6 re-imaging with multi-cell owner kernels (docs/x2/gridkern/PLAN.md K6, R6).

CPU (float64 references in ``x2/ref/search2x_ref.py``):

* KB axis weights: support |c - x| < W/2, sum 1, symmetric;
* the Hermitian fold and its inverse: ``ref_owner_csr`` -> ``full_plane_entries``
  returns the footprints; at nearest the fold is ``csr_from_value_cells``'s;
* the half-plane CSR image (``k1_twin`` + ``image_from_uv_twin``) equals the
  full-plane float64 gridding of the same weighted entries (needs the K1
  ``ent_weight`` twin; skipped on a branch without it);
* the exact noise map: constant ``expected_image_sigma`` at nearest, a Monte
  Carlo of noise images at KB;
* exact uv of a baselines value map: ``rint`` gives the wire cells;
* ``reimage_from_raw(centre_pix=...)``: a source OUTSIDE the box images at the
  centre with every baseline.

GPU (``x2_gpu``, n07): the cutout path's re-imaging equals the live image
ring for nearest and a synthetic KB CSR (same kernels: bit for bit), and both
equal the float64 reference.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from dsart.x2.ref import search2x_ref as R
from dsart.x2.search.owner_kernel import NEAREST, OwnerKernel

N = 32


def _rand_uv(S, V, n_grid, radius, seed):
    rng = np.random.default_rng(seed)
    h = n_grid // 2
    return [(rng.uniform(-radius, radius, V) + h, rng.uniform(-radius, radius, V) + h)
            for _ in range(S)]


def _k1_twin_has_weights() -> bool:
    """True when ``combine.k1_twin`` applies ``OwnerCsr.ent_weight`` (K1 work item)."""
    from dsart.x2.search.combine import k1_twin
    from dsart.x2.search.csr import csr_from_value_cells

    cells = [np.array([5 * 8 + 3, 2 * 8 + 6], np.int64)]
    csr = csr_from_value_cells(cells, n_grid=8)
    codes = np.ones((1, 2, 4, 2), np.int8)
    kw = dict(c_v=np.ones((1, 2), np.float32), offset=0.0, shifts=np.zeros((1, 1), np.int64),
              t_lo=1, n_t=1)
    a = k1_twin(codes, csr=csr, **kw)
    b = k1_twin(codes, csr=replace(csr, ent_weight=np.full(csr.n_entries, 2.0, np.float32)),
                **kw)
    return bool(np.allclose(b, 2 * a) and np.abs(a).max() > 0)


# ---------------------------------------------------------------------------
# footprints / fold
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("w,beta", [(1.5, 2.35), (1.75, 3.06), (1.0, 0.0)])
def test_kb_axis_support_and_normalisation(w, beta):
    x = np.array([10.0, 10.3, 10.5 - 1e-9, 10.74, -3.2])
    cells, wt = R._kb_axis(x, w, beta, "sum")
    assert np.allclose(wt.sum(axis=1), 1.0)                      # rejected variant
    ci, wi = R._kb_axis(x, w, beta)                               # production: fixed shape
    assert np.array_equal(ci, cells)
    raw = np.where(wt > 0, wi * R._kb_integral(w, beta), 0.0)
    d = np.abs(ci - x[:, None])
    assert np.allclose(raw[wt > 0], np.i0(beta * np.sqrt(1 - (2 * d[wt > 0] / w) ** 2)))
    xs = 10.0 + (np.arange(20000) + 0.5) / 20000                  # every fractional offset
    assert abs(R._kb_axis(xs, w, beta)[1].sum(axis=1).mean() - 1.0) < 1e-4
    try:                                                          # MAP's production builder
        from dsart.x2.search.owner_kernel import kb_axis
    except ImportError:
        kb_axis = None
    if kb_axis is not None:
        for norm in ("int", "sum"):
            tc, tw = kb_axis(x[:4], w, beta, norm)
            rc, rw = R._kb_axis(x[:4], w, beta, norm)
            for i in range(4):
                a_ = {int(c): v for c, v in zip(tc[i], tw[i]) if v > 0}
                b_ = {int(c): v for c, v in zip(rc[i], rw[i]) if v > 0}
                assert a_.keys() == b_.keys()
                assert np.allclose([a_[k] for k in a_], [b_[k] for k in a_], rtol=1e-12)
    for i in range(x.size):
        c = cells[i][cells[i] != -1] if x[i] > 0 else cells[i][wt[i] > 0]
        d = np.abs(c - x[i])
        assert np.all(d < w / 2) and c.size >= 1
        allc = np.arange(int(np.floor(x[i])) - 3, int(np.floor(x[i])) + 4)
        assert set(allc[np.abs(allc - x[i]) < w / 2].tolist()) == set(c.tolist())
    # symmetric about the cell centre: x = c + d and c - d mirror
    c1, w1 = R._kb_axis(np.array([7.2]), 1.75, 3.06)
    c2, w2 = R._kb_axis(np.array([6.8]), 1.75, 3.06)
    m1 = dict(zip(c1[0].tolist(), w1[0].tolist()))
    m2 = dict(zip(c2[0].tolist(), w2[0].tolist()))
    assert np.isclose(m1[7], m2[7]) and np.isclose(m1[8], m2[6])


@pytest.mark.parametrize("fold", ["col", "row"])
def test_nearest_fold_is_csr_from_value_cells(fold):
    from dsart.x2.search.csr import csr_from_value_cells
    from dsart.x2.search.synth import random_value_cells

    cells = random_value_cells(5, 30, N, radius=8, seed=3, n_unused=3)
    a = csr_from_value_cells(cells, n_grid=N, fold=fold)
    b = R.ref_owner_csr(cells, n_grid=N, fold=fold, weighted=False)
    for k in ("cell_u", "cell_w", "cell_ptr", "ent_stream", "ent_value", "ent_conj"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert b.ent_weight is None
    back = R.full_plane_entries(a)
    for s, (v, c, w) in enumerate(back):
        want = np.asarray(cells[s])
        assert w is None and np.array_equal(c, want[v]) and set(v) == set(np.nonzero(want >= 0)[0])


@pytest.mark.parametrize("kern", [OwnerKernel("kb", 1.5, 1.5), OwnerKernel("kb", 1.75, 1.75)])
def test_kb_fold_roundtrip_and_straddle(kern):
    uv = _rand_uv(4, 40, N, 6.0, 1)
    uv[0][0][0], uv[0][1][0] = N // 2 + 3.3, N // 2 + 0.3        # straddles col N/2 (u = 0)
    ent = R.kb_entries_from_uv(uv, kern, n_grid=N)
    csr = R.ref_owner_csr(ent, n_grid=N)
    assert csr.ent_weight is not None and csr.ent_weight.dtype == np.float32
    back = R.full_plane_entries(csr)
    for (v0, c0, w0), (v1, c1, w1) in zip(ent, back):
        o = np.lexsort((c0, v0))
        assert np.array_equal(v0[o], v1) and np.array_equal(c0[o], c1)
        assert np.allclose(w0[o], w1, rtol=1e-6)
    # the straddling value has direct AND conj entries
    e0 = (csr.ent_stream == 0) & (csr.ent_value == 0)
    assert set(csr.ent_conj[e0].tolist()) == {0, 1}


def test_grid_entries_equal_cells_at_nearest():
    from dsart.x2.search.synth import random_value_cells

    cells = random_value_cells(3, 12, N, radius=6, seed=5, n_unused=2)
    rng = np.random.default_rng(0)
    vals = [rng.standard_normal((20, 12)) + 1j * rng.standard_normal((20, 12)) for _ in range(3)]
    sh = rng.integers(-3, 4, size=(2, 3))
    kw = dict(row0=0, out_rows=np.arange(5, 15), n_grid=N)
    a = R.ref_grid_dedispersed(vals, cells, sh, **kw)
    ent = [(np.nonzero(c >= 0)[0], c[c >= 0], np.ones(int((c >= 0).sum()))) for c in cells]
    b = R.ref_grid_dedispersed(vals, ent, sh, **kw)
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# K1 half-plane image == full-plane float64 gridding (needs the K1 weight twin)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kern", [NEAREST, OwnerKernel("kb", 1.5, 1.5),
                                  OwnerKernel("kb", 1.75, 1.75)])
def test_k1_twin_image_equals_reference_gridding(kern):
    from dsart.x2.search.combine import k1_twin
    from dsart.x2.search.fft import FftPlan, image_from_uv_twin

    if not kern.is_nearest and not _k1_twin_has_weights():
        pytest.skip("combine.k1_twin does not apply ent_weight on this branch (K1 work item)")
    N = 64                                                       # the K3a twin's smallest N
    S, V, T = 4, 30, 12
    uv = _rand_uv(S, V, N, 9.0, 2)
    if kern.is_nearest:
        cells = [np.rint(r).astype(np.int64) * N + np.rint(c).astype(np.int64) for r, c in uv]
        ent = cells
        csr = R.ref_owner_csr(cells, n_grid=N, weighted=False)
    else:
        ent = R.kb_entries_from_uv(uv, kern, n_grid=N)
        csr = R.ref_owner_csr(ent, n_grid=N)
    rng = np.random.default_rng(4)
    codes = rng.integers(-7, 8, size=(S, V, T, 2)).astype(np.int8)
    c_v = rng.uniform(0.2, 0.5, size=(S, V)).astype(np.float32)
    sh = np.array([[0, 1, 2, 0], [1, 0, 0, 2]])
    uvh = k1_twin(codes, c_v=c_v, offset=0.0, csr=csr, shifts=sh, t_lo=4, n_t=4)
    mask = R.ref_edge_mask(N)
    img = image_from_uv_twin(uvh.reshape(-1, csr.n_active), FftPlan.build(csr),
                             mask.astype(np.float32), out_dtype=np.float32)
    vals = [((codes[s, :, :, 0].T.astype(np.float64) + 1j * codes[s, :, :, 1].T)
             * c_v[s].astype(np.float64)) for s in range(S)]
    G = R.ref_grid_dedispersed(vals, ent, sh, row0=0, out_rows=np.arange(4, 8), n_grid=N)
    ref = R.ref_image(G, mask, 1.0)
    assert np.max(np.abs(img.reshape(ref.shape) - ref)) < 1e-5 * np.abs(ref).max()


# ---------------------------------------------------------------------------
# exact noise map
# ---------------------------------------------------------------------------


def test_noise_map_nearest_is_expected_image_sigma():
    from dsart.x2.search.csr import csr_from_value_cells, expected_image_sigma
    from dsart.x2.search.synth import random_value_cells

    cells = random_value_cells(4, 25, N, radius=7, seed=8, n_unused=2)
    sig = [np.random.default_rng(s).uniform(0.5, 2.0, 25) for s in range(4)]
    m = R.ref_noise_map(cells, sig, n_grid=N)
    want = expected_image_sigma(csr_from_value_cells(cells, n_grid=N), sig)
    assert np.allclose(m, want, rtol=1e-10)


def test_noise_map_kb_matches_monte_carlo():
    kern = OwnerKernel("kb", 1.75, 1.75)
    S, V = 3, 40
    uv = _rand_uv(S, V, N, 6.0, 9)
    ent = R.kb_entries_from_uv(uv, kern, n_grid=N)
    sig = [np.full(V, 1.0 + 0.5 * s) for s in range(S)]
    m = R.ref_noise_map(ent, sig, n_grid=N)
    assert m.std() / m.mean() > 0.01                             # KB: not flat
    rng = np.random.default_rng(1)
    n_mc = 3000
    vals = [(rng.standard_normal((n_mc, V)) + 1j * rng.standard_normal((n_mc, V))) * sig[s]
            for s in range(S)]
    G = R.ref_grid_dedispersed(vals, ent, np.zeros((1, S), int), row0=0,
                               out_rows=np.arange(n_mc), n_grid=N)[0]
    img = np.fft.fftshift(np.fft.ifft2(G).real, axes=(-2, -1))
    mc = img.std(axis=0)
    assert np.max(np.abs(mc / m - 1)) < 0.08                     # 3000 samples: ~1.3% rms
    assert abs(np.mean(mc / m) - 1) < 0.005


# ---------------------------------------------------------------------------
# exact uv of the production baselines map
# ---------------------------------------------------------------------------


def _baselines_map(fid="2x-baselines-ns4-cint4"):
    from pathlib import Path

    from dsart.grid.baseline_grid import build_value_map_for_opoint
    from dsart.grid.sparsity_pattern import core_baseline_mask_from_station_numbers
    from dsart.x2.opoint import opoint_from_id

    fix = Path(__file__).resolve().parents[1] / "fixtures" / "x2" / "dsa110_antpos.npz"
    z = np.load(fix)
    op = opoint_from_id(fid)
    return op, build_value_map_for_opoint(
        op, z["antpos_e"], z["antpos_n"],
        is_core_baseline_mask=core_baseline_mask_from_station_numbers(z["station"]),
        dec_deg=16.27)


def test_value_uv_cells_round_to_the_wire_cells():
    _op, vm = _baselines_map()
    uv = R.value_uv_cells(vm)
    for sv, (row_f, col_f) in zip(vm.streams, uv):
        assert np.array_equal(np.rint(row_f).astype(np.int64), sv.cell_row.astype(np.int64))
        assert np.array_equal(np.rint(col_f).astype(np.int64), sv.cell_col.astype(np.int64))
    frac = np.concatenate([r - np.rint(r) for r, _c in uv])
    assert np.abs(frac).max() <= 0.5 and frac.std() > 0.2        # really fractional


# ---------------------------------------------------------------------------
# reimage_from_raw: owner kernel + annulus re-centring
# ---------------------------------------------------------------------------


class _SV:
    def __init__(self, row, col, nh):
        self.cell_row = row.astype(np.int64)
        self.cell_col = col.astype(np.int64)
        self.n_values = row.size
        self.n_heavy = nh
        self.n_contrib = np.full(row.size, 4, np.int32)


class _VM:
    def __init__(self, uv, n_grid, nh=2):
        self.n_grid = n_grid
        self.pattern_id = 77
        self.normalise = True
        self.heavy_threshold = 10
        self.value_uv = uv
        self.streams = [_SV(np.rint(r), np.rint(c), nh) for r, c in uv]


class _Slab:
    """A raw slab from exact decoded values (quantised with the row rule)."""

    def __init__(self, vm, vals, row0, shifts, bits=4, s_main=0.3534, s_heavy=0.1):
        from dsart.x2.search.codec import RowFormat, pack_frame2_rows

        S = len(vm.streams)
        T = vals[0].shape[0]
        fmt0 = RowFormat("frame2", n_values=vm.streams[0].n_values, n_heavy=2, bits=bits)
        self.codes = np.zeros((S, T, fmt0.row_bytes), np.uint8)
        self.dec = []
        for s, sv in enumerate(vm.streams):
            fmt = RowFormat("frame2", n_values=sv.n_values, n_heavy=sv.n_heavy, bits=bits)
            re = np.zeros(vals[s].shape, np.int64)
            im = np.zeros(vals[s].shape, np.int64)
            y = vals[s] / np.sqrt(sv.n_contrib)[None, :]
            re[:, :2], im[:, :2] = R.quantize_rowrule(y[:, :2], s_heavy, 8)
            re[:, 2:], im[:, 2:] = R.quantize_rowrule(y[:, 2:], s_main, bits)
            self.codes[s] = pack_frame2_rows(re, im, fmt)
        self.valid = np.ones((S, T), np.uint8)
        self.row0 = row0
        self.shifts = np.asarray(shifts)
        self.extra = dict(bits_main=2 * bits)

    def rows(self, s, s0, n):
        out = np.zeros((n, self.codes.shape[2]), np.uint8)
        v = np.zeros(n, np.uint8)
        lo, hi = max(s0, self.row0), min(s0 + n, self.row0 + self.codes.shape[1])
        if hi > lo:
            out[lo - s0:hi - s0] = self.codes[s, lo - self.row0:hi - self.row0]
            v[lo - s0:hi - s0] = 1
        return out, v


def _source_vals(uv, n_grid, l_pix, m_pix, amp, T, t_src, noise, seed):
    rng = np.random.default_rng(seed)
    h = n_grid // 2
    out = []
    for r, c in uv:
        v = noise * (rng.standard_normal((T, r.size)) + 1j * rng.standard_normal((T, r.size)))
        v[t_src] += amp * np.exp(-2j * np.pi * ((r - h) * (l_pix - h) + (c - h) * (m_pix - h))
                                 / n_grid)
        out.append(v)
    return out


@pytest.mark.parametrize("kern", [NEAREST, OwnerKernel("kb", 1.75, 1.75)])
def test_reimage_centre_pix_brings_an_outside_source_to_the_centre(kern):
    """A burst at a pixel OUTSIDE the image (annulus) -- re-centred with exact
    uv it images at (N/2, N/2) at ~full amplitude; unshifted it does not."""
    NG = 64
    S, V, T = 6, 60, 8
    uv = _rand_uv(S, V, NG, 10.0, 11)
    l0, m0 = -40, 90                                     # row < 0, col > NG
    vals = _source_vals(uv, NG, l0, m0, 1.5, T, 4, 0.05, 3)    # below the 4-bit clip
    vm = _VM(uv, NG)
    slab = _Slab(vm, vals, 0, np.zeros((1, S), int))
    kw = dict(ext_factor=1, value_map=vm, s_main=0.3534, s_heavy=0.1, owner_kernel=kern)
    img = R.reimage_from_raw(slab, 0, 2, 4, centre_pix=(l0, m0), **kw)[2]
    pk = np.unravel_index(np.argmax(img), img.shape)
    assert pk == (NG // 2, NG // 2)
    plain = R.reimage_from_raw(slab, 0, 2, 4, **kw)[2]
    # the re-centred peak is the matched sum over every value: compare with an
    # in-image source at the centre (same uv, same amplitude)
    vals_c = _source_vals(uv, NG, NG // 2, NG // 2, 1.5, T, 4, 0.05, 3)
    ref = R.reimage_from_raw(_Slab(vm, vals_c, 0, np.zeros((1, S), int)), 0, 2, 4, **kw)[2]
    assert img[NG // 2, NG // 2] > 0.9 * ref[NG // 2, NG // 2]
    assert plain.max() < 0.7 * img[NG // 2, NG // 2]


def test_reimage_kb_default_scale_is_the_noise_map():
    NG = 32
    S, V = 4, 30
    uv = _rand_uv(S, V, NG, 6.0, 12)
    vm = _VM(uv, NG)
    kern = OwnerKernel("kb", 1.5, 1.5)
    vals = _source_vals(uv, NG, 16, 16, 0.0, 6, 0, 1.0, 5)
    slab = _Slab(vm, vals, 0, np.zeros((1, S), int))
    kw = dict(ext_factor=1, value_map=vm, s_main=0.3534, s_heavy=0.1)
    a = R.reimage_from_raw(slab, 0, 1, 3, owner_kernel=kern, **kw)
    ent = R.ref_kb_entries(vm, kern)
    sig = [np.full(V, 2.0) for _ in range(S)]                    # sqrt(n_contrib = 4)
    nm = R.ref_noise_map(ent, sig, n_grid=NG)
    b = R.reimage_from_raw(slab, 0, 1, 3, entries=ent, image_scale=1.0 / nm, **kw)
    c = R.reimage_from_raw(slab, 0, 1, 3, csr=R.ref_owner_csr(ent, n_grid=NG), **kw)
    assert np.allclose(a, b, rtol=1e-12, atol=0)
    assert np.max(np.abs(a - c)) < 1e-6 * np.abs(a).max()           # float32 ent_weight
    near = R.reimage_from_raw(slab, 0, 1, 3, **kw)
    near_e = R.reimage_from_raw(slab, 0, 1, 3, owner_kernel=NEAREST, **kw)
    assert np.array_equal(near, near_e)                          # nearest: today's path


# ---------------------------------------------------------------------------
# engine re-centring (annulus cutouts, recentre.py) -- CPU twins
# ---------------------------------------------------------------------------


def test_split_csr_and_three_k1_runs_equal_the_rotated_values():
    """``K1(c Re P; all) + i (K1(c Im P; direct) - K1(c Im P; conj))`` is the
    half-plane grid of the phase-rotated values ``P v`` (a mirror entry reads
    ``conj(P v)``), entry by entry, nearest and KB."""
    from dsart.x2.search.combine import k1_twin
    from dsart.x2.search.recentre import combine_uv, phasors, recentred_inputs, split_csr

    NG, S, V, T = 32, 3, 12, 6
    uv = _rand_uv(S, V, NG, 5.0, 4)
    near = [np.rint(r).astype(np.int64) * NG + np.rint(c).astype(np.int64) for r, c in uv]
    for ent, weighted in ((near, False),
                          (R.kb_entries_from_uv(uv, OwnerKernel("kb", 1.5, 1.5), n_grid=NG),
                           True)):
        csr = R.ref_owner_csr(ent, n_grid=NG, weighted=weighted)
        d, c = split_csr(csr)
        assert np.array_equal(d.cell_u, csr.cell_u) and np.array_equal(c.cell_w, csr.cell_w)
        assert d.n_entries + c.n_entries == csr.n_entries
        assert not np.asarray(d.ent_conj).any() and np.asarray(c.ent_conj).all()
        if weighted:
            assert np.allclose(np.sort(np.r_[d.ent_weight, c.ent_weight]),
                               np.sort(csr.ent_weight))
            if not _k1_twin_has_weights():
                continue
        rng = np.random.default_rng(1)
        codes = rng.integers(-7, 8, size=(S, V, T, 2)).astype(np.int8)
        c_v = rng.uniform(0.2, 0.5, size=(S, V)).astype(np.float32)
        centre = (-20, 50)
        rc = recentred_inputs(c_v, csr, uv, centre, NG)
        kw = dict(offset=0.0, shifts=np.zeros((1, S), np.int64), t_lo=2, n_t=3)
        got = combine_uv(k1_twin(codes, c_v=rc["c_a"], csr=csr, **kw),
                         k1_twin(codes, c_v=rc["c_b"], csr=rc["csr_d"], **kw),
                         k1_twin(codes, c_v=rc["c_b"], csr=rc["csr_c"], **kw))
        # float64 reference over the entries
        P = phasors(uv, centre, NG, V)
        ptr = np.asarray(csr.cell_ptr)
        ew = np.ones(csr.n_entries) if csr.ent_weight is None else np.asarray(csr.ent_weight)
        want = np.zeros((3, csr.n_active), np.complex128)
        for k in range(csr.n_active):
            for e in range(ptr[k], ptr[k + 1]):
                s_, v_ = int(csr.ent_stream[e]), int(csr.ent_value[e])
                x = (codes[s_, v_, 2:5, 0] + 1j * codes[s_, v_, 2:5, 1]) * c_v[s_, v_] * P[s_, v_]
                want[:, k] += ew[e] * (np.conj(x) if csr.ent_conj[e] else x)
        want *= 0.5 * np.asarray(csr.sign)[None, :]
        assert got.shape == (1, 3, csr.n_active)
        assert np.abs(got[0] - want).max() <= 1e-5 * np.abs(want).max()
    # float [..., 2] layout (the GPU K1 output) combines identically
    ua, ud, uc = (np.random.default_rng(k).normal(size=(2, 5, 2)).astype(np.float32)
                  for k in range(3))
    cz = (ua[..., 0] + 1j * ua[..., 1]) + 1j * ((ud[..., 0] + 1j * ud[..., 1])
                                              - (uc[..., 0] + 1j * uc[..., 1]))
    r = combine_uv(ua.copy(), ud, uc)
    assert np.allclose(r[..., 0] + 1j * r[..., 1], cz, atol=1e-6)


def _recentre_engine(backend="cpu", l0=-40, m0=300, kern=NEAREST, fft_mode="fused"):
    """A 256^2 engine whose sky has a burst at an ANNULUS pixel; the value
    positions are the integer cells (exact for this synthetic sky)."""
    from dsart.x2.search.codec import RowFormat
    from dsart.x2.search.engine import EngineConfig, OwnerEngine
    from dsart.x2.search.geometry import owner_plan_from_tiers
    from dsart.x2.search.ring import MemoryRing
    from dsart.x2.search.synth import Burst, SyntheticSky, make_dm_inputs, random_value_cells

    NG, V, S = 256, 60, 16
    fa = np.array([50.0, 53.0, 56.0])
    plan = owner_plan_from_tiers([dict(name="A", t_native=16, coarse=np.array([53.0]), fine=fa,
                                       f2c=np.zeros(3, int))], half=0, n_sub=1, csf=2,
                                 n_halves=1)
    spec = plan.dms[0]
    fmt = RowFormat("frame2", n_values=V, n_heavy=2, bits=4)
    cells = random_value_cells(S, V, NG, radius=40, seed=7, n_unused=2)
    uv = [(np.where(c >= 0, c // NG, np.nan).astype(float),
           np.where(c >= 0, c % NG, np.nan).astype(float)) for c in cells]
    ring = MemoryRing({0: fmt}, 16, t_buf=4096)
    sky = SyntheticSky(plan=plan, cells={0: cells}, formats={0: fmt}, n_grid=NG,
                       bursts=[Burst(d=0, f=1, t=384 + 100, l=l0, m=m0, amp=1.2)])
    sky.fill(ring, spec, 0, 3 * 384)
    inp = make_dm_inputs(cells, n_grid=NG, fmt=fmt, step_main=0.3534, step_heavy=0.1)
    if not kern.is_nearest:
        inp = replace(inp, csr=R.ref_owner_csr(R.kb_entries_from_uv(uv, kern, n_grid=NG),
                                               n_grid=NG, fold="row"))
    eng = OwnerEngine(plan, {0: inp}, ring, EngineConfig(
        n_grid=NG, backend=backend, fft_mode=fft_mode if backend == "gpu" else "pruned",
        layer2_n_burnin=0, k1_impl="staged", k3b_impl="reg"))
    return eng, sky, uv, cells


def _recentre_ref(eng, sky, uv, cells, rows, l0, m0):
    """float64: decoded values x P, nearest cells, image x the DC-restored multiply."""
    from dsart.x2.search.recentre import dc_restored, phasors

    st = eng.states[0]
    spec = st.spec
    s_lo = int(rows[0] - spec.shifts.max())
    V = int(st.inp.c_v.shape[1])
    vals = sky.decoded_block(0, s_lo, int(rows[-1] - spec.shifts.min()) + 1 - s_lo,
                             spec.n_stream, V)
    P = phasors(uv, (l0, m0), 256, V)
    vals = [v * P[s][None, :] for s, v in enumerate(vals)]
    G = R.ref_grid_dedispersed(vals, cells, spec.shifts, row0=s_lo, out_rows=rows, n_grid=256)
    ref = R.ref_image(G, np.ones((256, 256)), 1.0) * dc_restored(st.mask_scaled)
    return np.moveaxis(ref, 0, 1)


def test_engine_recentred_reimage_cpu_puts_the_annulus_burst_at_the_centre():
    l0, m0 = -40, 300
    eng, sky, uv, cells = _recentre_engine("cpu", l0, m0)
    eng.process_cycle(1)
    rows = np.arange(484 - 8, 484 + 8)
    out = list(eng.reimage_iter(0, int(rows[0]), int(rows[-1]) + 1, batch_rows=16,
                                normalise=False, centre_pix=(l0, m0), value_uv=uv))
    img = out[0][1]                                                   # [T, F, N, N]
    ref = _recentre_ref(eng, sky, uv, cells, rows, l0, m0)
    assert np.max(np.abs(img - ref)) < 2e-3 * np.abs(ref).max()
    t = 8                                                             # row 484, fine 1
    assert np.unravel_index(np.argmax(img[t, 1]), (256, 256)) == (128, 128)
    plain = next(eng.reimage_iter(0, int(rows[0]), int(rows[-1]) + 1, batch_rows=16,
                                  normalise=False))[1]
    # integer cells alias the outside source into the box at (l0, m0) mod N, with the
    # same peak: the re-centring moved it to the centre without loss
    al = (l0 % 256, m0 % 256)
    assert np.isclose(img[t, 1, 128, 128], plain[t, 1][al], rtol=0.02)


def test_producer_recentres_an_annulus_request(tmp_path):
    from dsart.x2.search.cutout_service import CutoutProducer, CutoutRequest

    l0, m0 = -40, 300
    eng, sky, uv, cells = _recentre_engine("cpu", l0, m0)
    eng.process_cycle(1)
    eng.process_cycle(2)
    geom = dict(n_grid=256, cell_l_rad=2e-4, cell_m_rad=2e-4, l0_rad=0.0, m0_rad=0.0)
    p = CutoutProducer(eng, search_node_id=0, gpu_half=0, out_root=tmp_path, geometry=geom,
                       value_uv=uv)
    req = CutoutRequest(flags=1, event_name="261205ann", request_id=1, trigger_class_id=0,
                        t_peak_ext=484, t0_ext=452, n_t=64, raw_pre_ext=0, raw_post_ext=0,
                        width_ext=1, stamp_half_px=3, dm_peak_pc_cc=53.0, snr_peak=20.0,
                        l_rad=0.0, m_rad=0.0, fine_global_peak=1, coarse_global_peak=0,
                        l_pix=l0, m_pix=m0, n_stamp_t=8, stamp_dm_halfwidth_pc_cc=10.0,
                        mjd_peak=0.0, plan_id=0, deadline_s=1)
    assert p.centre_of(req) == (l0, m0)
    arrays, status = p.build_arrays(req)
    import json
    meta = json.loads(str(arrays["status_json"]))
    assert meta["centre_pix"] == [l0, m0] and meta["owner_kernel"] == "nearest"
    assert int(arrays["l_pix_req"]) == 128 and int(arrays["m_pix_req"]) == 128
    assert np.isclose(float(arrays["l0_rad"]), 2e-4 * (m0 - 128))
    assert np.isclose(float(arrays["m0_rad"]), 2e-4 * (l0 - 128))
    lc = arrays["pix_lc"][:, 1]
    assert lc.shape == (64,) and int(np.argmax(lc)) == 484 - 452
    assert arrays["stamp"].shape[2:] == (7, 7)
    # a box request is untouched (no re-centring, today's pixel)
    box = replace(req, l_pix=100, m_pix=150)
    assert p.centre_of(box) is None and p.reimage_meta(box)["centre_pix"] is None
    # the service's effective kernel labels the metadata (MAP's CSR carries
    # only owner_id + ent_weight); the offline re-imager reads it back
    kb = OwnerKernel("kb", 1.75, 1.75)
    p.owner_kernel = kb
    m = p.reimage_meta(box)
    assert m["owner_kernel"] == kb.label() and m["owner_wu"] == 1.75
    assert (m["owner_beta_u"], m["owner_beta_v"]) == kb.betas() and m["owner_norm"] == "int"


# ---------------------------------------------------------------------------
# GPU (x2_gpu, n07): the cutout re-imaging == the live image ring == float64
# ---------------------------------------------------------------------------

torch = pytest.importorskip("torch")


def _gpu(fn):
    fn = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (CP1)")(fn)
    return pytest.mark.x2_gpu(fn)


def _kb_engine(kern, *, backend="gpu", fold="row", seed=1, fft_mode="fused"):
    """A 256^2 engine on a synthetic ring whose owner CSR is ``kern``'s
    footprint of fractional value positions (``ref_owner_csr``); nearest =
    the rint cells, ``ent_weight`` None (today's CSR)."""
    from dsart.x2.search.codec import RowFormat
    from dsart.x2.search.engine import EngineConfig, OwnerEngine
    from dsart.x2.search.geometry import owner_plan_from_tiers
    from dsart.x2.search.ring import MemoryRing
    from dsart.x2.search.synth import Burst, SyntheticSky, make_dm_inputs, random_value_cells

    NG, V, S = 256, 60, 16
    fa = np.array([50.0, 53.0, 56.0])
    plan = owner_plan_from_tiers([dict(name="A", t_native=16, coarse=np.array([53.0]), fine=fa,
                                       f2c=np.zeros(3, int))], half=0, n_sub=1, csf=2,
                                 n_halves=1)
    spec = plan.dms[0]
    fmt = RowFormat("frame2", n_values=V, n_heavy=2, bits=4)
    cells = random_value_cells(S, V, NG, radius=40, seed=seed, n_unused=2)
    rng = np.random.default_rng(seed)
    uv = []
    for c in cells:
        ok = c >= 0
        r = np.where(ok, c // NG + rng.uniform(-0.5, 0.5, c.size), np.nan)
        w = np.where(ok, c % NG + rng.uniform(-0.5, 0.5, c.size), np.nan)
        uv.append((r, w))
    ring = MemoryRing({0: fmt}, 16, t_buf=4096)
    sky = SyntheticSky(plan=plan, cells={0: cells}, formats={0: fmt}, n_grid=NG,
                       bursts=[Burst(d=0, f=1, t=384 + 100, l=100, m=150, amp=1.5)])
    sky.fill(ring, spec, 0, 3 * 384)
    inp = make_dm_inputs(cells, n_grid=NG, fmt=fmt, step_main=0.3534, step_heavy=0.1)
    if kern.is_nearest:
        ent = [(np.nonzero(c >= 0)[0], c[c >= 0], None) for c in cells]
        csr = R.ref_owner_csr(cells, n_grid=NG, fold=fold, weighted=False)
    else:
        ent = R.kb_entries_from_uv(uv, kern, n_grid=NG)
        csr = R.ref_owner_csr(ent, n_grid=NG, fold=fold)
    inp = replace(inp, csr=csr)
    eng = OwnerEngine(plan, {0: inp}, ring, EngineConfig(
        n_grid=NG, backend=backend, fft_mode=fft_mode if backend == "gpu" else "pruned",
        layer2_n_burnin=0, k1_impl="staged", k3b_impl="reg"))
    return eng, sky, ent


@_gpu
@pytest.mark.parametrize("kern", [NEAREST, OwnerKernel("kb", 1.5, 1.5),
                                  OwnerKernel("kb", 1.75, 1.75)])
@pytest.mark.parametrize("fold", ["row", "col"])
def test_gpu_reimage_equals_live_image_ring(kern, fold):
    """The cutout path's re-imaging (low stream, private ring, same kernels)
    is the live detection image bit for bit, for nearest and KB CSRs; with
    the K1 weight kernels the live image is the float64 weighted gridding."""
    eng, sky, ent = _kb_engine(kern, fold=fold)
    eng.process_cycle(1)
    st = eng.states[0]
    x = eng._gpu.dm[0]
    lo = st.image_hi - 96
    got = []
    for rows, img, vf in eng.reimage_iter(0, lo, lo + 64, batch_rows=32, normalise=False):
        got.append((rows, img))
    torch.cuda.synchronize()
    for rows, img in got:
        live = x.image[torch.as_tensor(np.mod(rows, st.R_img), device=x.image.device)]
        live = live.float().cpu().numpy().reshape(img.shape)
        assert np.array_equal(img, live)
    # with reduce_pix (the cutout's form): same float16 images, reductions on them
    for rows, img16, vf, red in eng.reimage_iter(0, lo, lo + 32, batch_rows=32, normalise=False,
                                                 reduce_pix=(100, 150)):
        assert np.array_equal(img16.astype(np.float32), got[0][1])
        assert np.array_equal(red[2], img16[:, :, 100, 150].astype(np.float32))
    if not kern.is_nearest and not _k1_twin_has_weights():
        pytest.skip("K1 ent_weight kernels not on this branch: live == reimage checked only")
    spec = st.spec
    rows = np.arange(lo, lo + 32)
    s_lo = int(rows[0] - spec.shifts.max())
    vals = sky.decoded_block(0, s_lo, int(rows[-1] - spec.shifts.min()) + 1 - s_lo,
                             spec.n_stream, int(st.inp.c_v.shape[1]))
    G = R.ref_grid_dedispersed(vals, ent, spec.shifts, row0=s_lo, out_rows=rows, n_grid=256)
    ref = R.ref_image(G, np.ones((256, 256)), 1.0) * st.mask_scaled.astype(np.float64)
    ref = np.moveaxis(ref, 0, 1)                                       # [T, F, N, N]
    tol = 2e-3 * np.abs(ref).max()
    assert np.max(np.abs(got[0][1] - ref)) < tol


@_gpu
def test_gpu_reimage_handles_an_annulus_request_pixel():
    """A request pixel outside the image (annulus candidate) must not index out
    of range: no light curve, same images."""
    eng, _sky, _ent = _kb_engine(NEAREST)
    eng.process_cycle(1)
    st = eng.states[0]
    lo = st.image_hi - 64
    a = next(eng.reimage_iter(0, lo, lo + 32, batch_rows=32, reduce_pix=(-40, 300)))
    b = next(eng.reimage_iter(0, lo, lo + 32, batch_rows=32, reduce_pix=(-1, -1)))
    assert a[3][2].shape == (0, st.spec.n_fdm) and np.array_equal(a[1], b[1])


@_gpu
@pytest.mark.parametrize("kern", [NEAREST, OwnerKernel("kb", 1.75, 1.75)])
def test_gpu_recentred_reimage_matches_reference_and_the_live_box(kern):
    """GPU re-centring (doubled staged K1 + fused FFT, low stream): the burst
    at an annulus pixel lands on the centre; nearest equals the float64
    reference; the live image ring is untouched by the request."""
    l0, m0 = -40, 300
    eng, sky, uv, cells = _recentre_engine("gpu", l0, m0, kern=kern)
    eng.process_cycle(1)
    st = eng.states[0]
    x = eng._gpu.dm[0]
    before = x.image.clone()
    rows = np.arange(484 - 16, 484 + 16)
    out = list(eng.reimage_iter(0, int(rows[0]), int(rows[-1]) + 1, batch_rows=32,
                                normalise=False, centre_pix=(l0, m0), value_uv=uv))
    torch.cuda.synchronize()
    assert torch.equal(before, x.image)
    img = out[0][1]
    assert np.unravel_index(np.argmax(img[16, 1]), (256, 256)) == (128, 128)
    if kern.is_nearest:
        ref = _recentre_ref(eng, sky, uv, cells, rows, l0, m0)
        assert np.max(np.abs(img - ref)) < 2e-3 * np.abs(ref).max()
    # reduce_pix at the centre (the producer's form) == the images there
    r = next(eng.reimage_iter(0, int(rows[0]), int(rows[-1]) + 1, batch_rows=32,
                              normalise=False, centre_pix=(l0, m0), value_uv=uv,
                              reduce_pix=(128, 128)))
    assert np.array_equal(r[3][2], r[1][:, :, 128, 128].astype(np.float32))
    assert np.allclose(r[1].astype(np.float32), img, rtol=0, atol=0)
