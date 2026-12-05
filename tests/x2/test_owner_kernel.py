"""Owner-side KB kernel: footprints, the KB owner CSR, owner id (gridkern/PLAN.md K1-MAP).

* per-axis KB footprints: support |c - x| < W/2, fixed shape KB / K_int ("int", the
  default: sum_t w = 1 on average over x, K_int = W sinh(beta) / beta) or sum w = 1
  per value ("sum"), 1-2 cells per axis for W <= 2;
* NEAREST returns today's CSR (same arrays, same pattern_id, ent_weight None);
* the KB CSR (col and row fold) images EXACTLY like full-plane KB gridding
  ``fftshift(Re(ifft2(G_full)))`` -- incl. footprints straddling the fold line and
  the self-mirror line (synthetic straddle values + the production map);
* owner id: deterministic, separates kernels, None for nearest, wire id untouched;
* production ns4-cint4 entry counts vs the PLAN appendix / 2026-12-04 survey,
  FFT lines and active cells (fused K23 tables unaffected).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from dsart.x2.search.owner_kernel import (NEAREST, OwnerKernel, kb_axis, owner_csr, owner_id,
                                          parse_owner_kernel)

from .owner_kernel_util import (full_plane_image, image_numpy, k1_matrices, prod_inputs,
                                prod_map, uv_reference)

KB15 = parse_owner_kernel("kb", "1.5,1.5")
KB175 = parse_owner_kernel("kb", "1.75,1.75")


# ---------------------------------------------------------------------------------------
# footprints
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("W,beta", [(1.5, 2.35), (1.75, 2.69), (1.75, 3.06), (2.0, 4.0), (3.0, 5.0)])
def test_kb_axis_support_and_normalisation(W, beta):
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.uniform(-80, 80, 4000), [0.0, 0.5, -0.5, 3.25, -3.25, 1e-12, 0.75, 0.875]])
    from dsart.x2.search.owner_kernel import kb_integral

    cells, w = kb_axis(x, W, beta, "sum")
    d = cells - x[:, None]
    used = w > 0
    assert np.all(np.abs(d[used]) < W / 2) and not np.any((np.abs(d) < W / 2) & ~used)
    assert np.allclose(w.sum(axis=1), 1.0, rtol=0, atol=1e-15)
    n = used.sum(axis=1)
    assert n.min() >= 1 and n.max() <= int(np.ceil(W))
    if W <= 2:
        assert n.max() <= 2
    # the weight is the KB shape of the offset
    want = np.i0(beta * np.sqrt(np.clip(1 - (2 * d / W) ** 2, 0, None)))
    assert np.allclose(w[used], (want * used / (want * used).sum(1, keepdims=True))[used], rtol=1e-14)
    # default "int": ONE constant per axis, K_int = int KB = W sinh(beta)/beta
    dd = np.linspace(-W / 2, W / 2, 200001)
    kint = np.trapezoid(np.i0(beta * np.sqrt(np.clip(1 - (2 * dd / W) ** 2, 0, None))), dd)
    assert kb_integral(W, beta) == pytest.approx(kint, rel=1e-8)
    ci, wi = kb_axis(x, W, beta)
    assert np.array_equal(ci, cells)
    assert np.allclose(wi[used], want[used] / kb_integral(W, beta), rtol=1e-14)
    tot = wi.sum(axis=1)
    assert abs(tot[:4000].mean() - 1.0) < 0.01                  # mean over f
    assert 0.7 < tot.min() and tot.max() < 1.3                    # per value within +-30 %
    # exactly on a cell: one cell for W < 2 (weight 1 for "sum", I0(beta)/K_int for "int")
    c0, w0 = kb_axis(np.array([7.0]), W, beta, "sum")
    if W < 2:
        assert (w0 > 0).sum() == 1 and c0[0][w0[0] > 0][0] == 7 and w0.max() == 1.0
        assert kb_axis(np.array([7.0]), W, beta)[1].max() == pytest.approx(
            np.i0(beta) / kb_integral(W, beta), rel=1e-14)


def test_owner_kernel_spec_and_parse():
    assert parse_owner_kernel() is NEAREST and NEAREST.is_nearest and NEAREST.label() == "nearest"
    k = parse_owner_kernel("kb", "1.75,1.75", "auto")
    assert k.betas() == (2.69, 3.06) and k.norm == "int" and k.label() == "kb1.75x1.75b2.69,3.06"
    assert parse_owner_kernel("kb", "1.5").betas() == (2.35, 2.35)
    assert parse_owner_kernel("kb", "1.5", "2.0,2.5").betas() == (2.0, 2.5)
    assert parse_owner_kernel("kb", "1.5", norm="sum").label().endswith("nsum")
    for bad in ("max", "peak"):
        with pytest.raises(ValueError):
            parse_owner_kernel("kb", "1.5", norm=bad)
    with pytest.raises(ValueError):
        parse_owner_kernel("gauss")
    assert OwnerKernel("kb", 1.5, 1.5, None, None) == KB15         # positional (stub) form


# ---------------------------------------------------------------------------------------
# nearest: today's CSR, bit-identical
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("fold", ["auto", "col", "row"])
def test_nearest_is_todays_csr(fold):
    from dsart.x2.search.csr import choose_fold, csr_from_owner, csr_from_value_cells
    from dsart.x2.search.valuemap import dm_inputs_from_value_map

    vm = prod_map()
    cells = [sv.cell_row.astype(np.int64) * 256 + sv.cell_col for sv in vm.streams]
    f = choose_fold(cells, 256) if fold == "auto" else fold
    want = (csr_from_owner(vm.owner)[0] if f == "col"
            else csr_from_value_cells(cells, n_grid=256, fold=f, extra_id=f"{vm.pattern_id:016x}"))
    got, _w = owner_csr(vm, NEAREST, fold=fold)
    for fld in dataclasses.fields(want):
        a, b = getattr(want, fld.name), getattr(got, fld.name)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and np.array_equal(a, b), fld.name
        else:
            assert a == b, fld.name
    assert got.ent_weight is None and got.owner_id is None
    i0 = dm_inputs_from_value_map(vm, s_main=0.3534, s_heavy=0.0547, bits_main=8, fold=fold)
    i1 = dm_inputs_from_value_map(vm, s_main=0.3534, s_heavy=0.0547, bits_main=8, fold=fold,
                                  owner_kernel=NEAREST)
    assert i0.csr.pattern_id == i1.csr.pattern_id == got.pattern_id
    assert np.array_equal(i0.c_v, i1.c_v) and np.array_equal(i0.w_v, i1.w_v)


# ---------------------------------------------------------------------------------------
# the KB CSR images exactly like full-plane KB gridding
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("kernel", [KB15, KB175, parse_owner_kernel("kb", "1.75,1.5", norm="sum")])
@pytest.mark.parametrize("fold", ["col", "row"])
def test_kb_csr_equals_full_plane_gridding_production(kernel, fold):
    from dsart.x2.search.owner_kernel import kb_footprints

    vm, inp = prod_inputs(kernel, fold=fold)
    csr = inp.csr
    assert csr.fold == fold and csr.ent_weight is not None and csr.ent_weight.dtype == np.float32
    rng = np.random.default_rng(5)
    nv = vm.n_values
    z = [rng.standard_normal(n) + 1j * rng.standard_normal(n) for n in nv]
    uv = uv_reference(csr, np.concatenate(z)[None, :], k1_matrices(csr, nv))
    got = image_numpy(csr, uv)[0]
    fps = kb_footprints(vm, kernel)
    # the reference uses the SAME f32 weights the CSR carries
    fps32 = [(v, r, c, w.astype(np.float32).astype(np.float64)) for v, r, c, w in fps]
    want = full_plane_image(fps32, z, 256)
    assert np.max(np.abs(got - want)) <= 1e-12 * np.max(np.abs(want))
    # the production map really does touch both fold lines: NS values straddle u = 0
    # (col 128, several columns), EW values sit ON v = 0 (row 128; design E/N give
    # dv = 0 exactly, one row) -- the self-mirror line of the row fold
    n_col = n_row = 0
    for (v, r, c, _w), n in zip(fps, nv):
        for ax, key in ((c, "col"), (r, "row")):
            lo = np.full(n, 10 ** 6)
            hi = np.full(n, -1)
            np.minimum.at(lo, v, ax)
            np.maximum.at(hi, v, ax)
            k = int(np.count_nonzero((lo <= 128) & (hi >= 128) & ((hi > lo) | (key == "row"))))
            n_col, n_row = (n_col + k, n_row) if key == "col" else (n_col, n_row + k)
    assert n_col > 1000 and n_row > 1000


class _FakeMap:
    """Minimal ValueMap stand-in for synthetic footprints (build_kb_csr's inputs)."""

    def __init__(self, pos, n_grid=32):
        from types import SimpleNamespace
        self.n_grid = n_grid
        self.kind = "baselines"
        self.pattern_id = 0x1234
        self._pos = pos
        h = n_grid // 2
        self.streams = tuple(SimpleNamespace(
            n_values=len(r), cell_row=(np.rint(r) + h).astype(np.uint16),
            cell_col=(np.rint(c) + h).astype(np.uint16)) for r, c in pos)
        self.n_streams = len(self.streams)
        self.n_values = np.array([s.n_values for s in self.streams])


@pytest.mark.parametrize("fold", ["col", "row"])
@pytest.mark.parametrize("kernel", [KB15, KB175, parse_owner_kernel("kb", "2.5,3", norm="sum")])
def test_kb_csr_fold_straddles_synthetic(monkeypatch, fold, kernel):
    """Values ON and NEXT TO both fold lines (u = 0 / v = 0, the self-mirror lines) and
    next to the DC cell: the folded CSR images exactly like the full plane."""
    from dsart.grid import baseline_grid
    from dsart.x2.search import owner_kernel as ok

    rng = np.random.default_rng(11)
    pos = [  # (row_off, col_off) per stream, cells from the grid centre
        (np.array([0.0, 0.3, -0.4, 5.2, -6.6, 0.1, 2.0, -0.49]),
         np.array([3.3, 0.0, 0.2, -0.45, 0.5, 4.0, -0.3, 7.7])),
        (rng.uniform(-9, 9, 40), np.concatenate([rng.uniform(-0.9, 0.9, 20), rng.uniform(-9, 9, 20)])),
        (np.concatenate([rng.uniform(-0.9, 0.9, 20), rng.uniform(-9, 9, 20)]), rng.uniform(-9, 9, 40)),
    ]
    vm = _FakeMap(pos)
    monkeypatch.setattr(baseline_grid, "owner_value_uv", lambda _vm: _vm._pos)
    csr = ok.build_kb_csr(vm, kernel, fold=fold)
    fps = ok.kb_footprints(vm, kernel)
    # self-mirror line entries exist (both direct and conj of one value in one line)
    line = csr.cell_line
    assert np.any(np.repeat(line, np.diff(csr.cell_ptr)) == 16)
    z = [rng.standard_normal(len(r)) + 1j * rng.standard_normal(len(r)) for r, _c in pos]
    uv = uv_reference(csr, np.concatenate(z)[None, :], k1_matrices(csr, vm.n_values))
    got = image_numpy(csr, uv)[0]
    fps32 = [(v, r, c, w.astype(np.float32).astype(np.float64)) for v, r, c, w in fps]
    want = full_plane_image(fps32, z, 32)
    assert np.max(np.abs(got - want)) <= 1e-12 * np.max(np.abs(want))
    # sum w = 1 per value (both axes normalised)
    if kernel.norm == "sum":
        for s, (v, r, c, w) in enumerate(fps):
            tot = np.bincount(v, weights=w, minlength=len(pos[s][0]))
            assert np.allclose(tot, 1.0, atol=1e-12)


@pytest.mark.parametrize("fold", ["col", "row"])
def test_csr_value_footprints_round_trip(fold):
    """De-folding the CSR gives back every value's full-plane footprint exactly once with
    its f32 weight (what the psr tap / re-imaging build multi-cell phasors from)."""
    from dsart.x2.search.owner_kernel import csr_value_footprints, kb_footprints

    vm, inp = prod_inputs(KB175, fold=fold)
    s, v, r, c, w = csr_value_footprints(inp.csr)
    got = np.stack([s, v, r, c])
    want = []
    for si, (fv, fr, fc, fw) in enumerate(kb_footprints(vm, KB175)):
        want.append(np.stack([np.full(fv.size, si), fv, fr, fc, fw.astype(np.float32)]))
    want = np.concatenate(want, axis=1)
    o = np.lexsort((want[3], want[2], want[1], want[0]))    # by stream, value, row, col
    want = want[:, o]
    assert np.array_equal(got, want[:4].astype(np.int64))
    assert np.array_equal(w, want[4])
    _vm, inp0 = prod_inputs(NEAREST, fold=fold)
    s0, v0, r0, c0, w0 = csr_value_footprints(inp0.csr)
    assert np.all(w0 == 1.0) and s0.size == int(vm.n_values.sum())     # one cell per value
    cells = np.concatenate([sv.cell_row.astype(np.int64) * 256 + sv.cell_col for sv in vm.streams])
    assert np.array_equal(r0 * 256 + c0, cells)              # (stream, value) order


def test_kb_needs_baselines_map():
    vm = prod_map("2x-gridded-ns4-cint4")
    with pytest.raises(ValueError, match="baselines"):
        owner_csr(vm, KB15)


# ---------------------------------------------------------------------------------------
# owner id, DmInputs wiring
# ---------------------------------------------------------------------------------------
def test_owner_id_and_dm_inputs():
    vm, inp = prod_inputs(KB175)
    pid = vm.pattern_id
    assert inp.pattern_id == pid                       # the wire id is untouched
    oid = inp.csr.owner_id
    assert oid == owner_id(pid, KB175) and len(oid) == 16
    assert owner_id(pid, NEAREST) is None
    ids = {owner_id(pid, k) for k in (KB15, KB175, parse_owner_kernel("kb", "1.75,1.75", "2.69,3.0"),
                                      parse_owner_kernel("kb", "1.75,1.75", norm="sum"),
                                      parse_owner_kernel("kb", "1.75,1.5"))}
    assert len(ids) == 5 and oid in ids
    assert owner_id(pid ^ 1, KB175) != oid
    # the fold does not change the image, so not the owner id either
    assert prod_inputs(KB175, fold="row")[1].csr.owner_id == oid
    # w_v stays the per-value f32(sqrt(n)); the kernel product is per entry
    for s, sv in enumerate(vm.streams):
        assert np.array_equal(inp.w_v[s, :sv.n_values],
                              np.sqrt(sv.n_contrib.astype(np.float64)).astype(np.float32))
    ew = inp.csr.ent_weight
    assert ew.shape == (inp.csr.n_entries,) and np.all(ew > 0) and np.all(ew < 1.0)
    from dsart.x2.search.owner_kernel import effective_owner_id
    assert effective_owner_id(inp.csr, pid) == oid
    _vm, inp0 = prod_inputs(NEAREST)
    assert effective_owner_id(inp0.csr, pid) == f"{pid:016x}"


def test_owner_value_uv_rounds_to_wire_cells():
    from dsart.grid.baseline_grid import owner_value_uv

    vm = prod_map()
    for (r, c), sv in zip(owner_value_uv(vm), vm.streams):
        assert np.all(np.abs(r + 128 - sv.cell_row) <= 0.5) and np.all(np.abs(c + 128 - sv.cell_col) <= 0.5)
    with pytest.raises(ValueError):
        owner_value_uv(prod_map("2x-gridded-ns4-cint4"))


# ---------------------------------------------------------------------------------------
# production sizes (PLAN appendix: per-class survey 2026-12-04)
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("kernel,survey,max_ne", [(NEAREST, 114048, 64), (KB15, 253893, 92),
                                                  (KB175, 348667, 159)])
def test_production_entry_counts_and_fft_lines(kernel, survey, max_ne):
    from dsart.x2.search.fft import FftPlan

    vm, inp = prod_inputs(kernel, fold="auto")
    csr = inp.csr
    assert csr.fold == "col"                           # 112 col lines < 123 row lines
    assert abs(csr.n_entries - survey) <= 0.01 * survey
    assert csr.max_entries == max_ne
    assert csr.fft_lines.size == 112 and csr.const_lines.size == 0
    plan = FftPlan.build(csr)
    assert np.all(plan.cell_line_slot >= 0)
    assert 7000 < csr.n_active < 8000
    # cells line-major and gap-free per line (k23 v2 "contig" tables)
    ln, ps = csr.cell_line, csr.cell_pos
    assert np.all(np.diff(ln) >= 0) and np.all((np.diff(ln) > 0) | (np.diff(ps) > 0))
