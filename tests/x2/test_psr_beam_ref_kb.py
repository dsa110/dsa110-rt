"""beam_ref with multi-cell owner-kernel footprints (gridkern PLAN.md K5); torch-free.

A synthetic KB 1.5 / 1.75 owner CSR (each value at a jittered exact (u, v) spread over
<= 2 x 2 cells, mirror-folded) attached to a small value map: the per-stream beams
equal the decoded values times the kernel's separable phasor at the exact (u, v); the
grid form equals single positions; the npz round-trips the footprints; nearest
footprints change nothing; the flattening gain is 1 for nearest and averages to 1
(``<V>`` is the full-grid mean of ``V(x)``) for KB.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from dsart.x2.psr import beam_ref as B
from dsart.x2.search.csr import OwnerCsr, csr_from_value_cells

from .test_psr_beam_ref import N, S, _slab, _vm  # noqa: E402

KERNELS = {"kb1.5": (1.5, 1.5, 2.35, 2.35), "kb1.75": (1.75, 1.75, 2.69, 3.06)}


def _axis(x, W, beta):
    t = np.arange(int(np.floor(x - W / 2.0)) - 1, int(np.ceil(x + W / 2.0)) + 2)
    d = t - x
    keep = np.abs(d) < W / 2.0
    t, d = t[keep], d[keep]
    w = np.i0(beta * np.sqrt(np.clip(1.0 - (2.0 * d / W) ** 2, 0.0, None)))
    return t, w / w.sum()


def _kb_csr(pos, n_grid, kern):
    """Col-fold KB owner CSR of exact positions (see test_psr_tap_kb.kb_csr)."""
    wu, wv, bu, bv = kern
    ents = []
    for s, P in enumerate(pos):
        for v, (r, c) in enumerate(P):
            if not np.isfinite(r):
                continue
            tr, wr = _axis(r, wv, bv)
            tc, wc = _axis(c, wu, bu)
            for a, b in itertools.product(range(tr.size), range(tc.size)):
                rr, cc, ww = int(tr[a]) % n_grid, int(tc[b]) % n_grid, wr[a] * wc[b]
                if cc <= n_grid // 2:
                    ents.append((rr, cc, s, v, 0, ww))
                mr, mc = (n_grid - rr) % n_grid, (n_grid - cc) % n_grid
                if mc <= n_grid // 2:
                    ents.append((mr, mc, s, v, 1, ww))
    E = np.array(ents)
    u, w, st, v, cj, wt = (E[:, i] for i in range(6))
    u, w, st, v, cj = (x.astype(np.int64) for x in (u, w, st, v, cj))
    order = np.lexsort((v, cj, st, u, w))
    u, w, st, v, cj, wt = (x[order] for x in (u, w, st, v, cj, wt))
    key = w * n_grid + u
    starts = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1])
    return OwnerCsr(n_grid=n_grid, n_stream=len(pos),
                    n_values=np.array([len(P) for P in pos], np.int32),
                    cell_u=u[starts].astype(np.int32), cell_w=w[starts].astype(np.int32),
                    cell_ptr=np.concatenate([starts, [key.size]]).astype(np.int32),
                    ent_stream=st.astype(np.int32), ent_value=v.astype(np.int32),
                    ent_conj=cj.astype(np.int8), pattern_id="kb", fold="col",
                    ent_weight=wt.astype(np.float32), owner_id="kb-owner")


def _positions(vm, seed):
    rng = np.random.default_rng(seed)
    pos = []
    V = max(sv.n_values for sv in vm.streams)
    for sv in vm.streams:
        P = np.full((V, 2), np.nan)
        k = sv.n_values
        P[:k, 0] = sv.cell_row + rng.uniform(-0.5, 0.5, k)
        P[:k, 1] = sv.cell_col + rng.uniform(-0.5, 0.5, k)
        P[:k][np.asarray(sv.cell_row) < 0] = np.nan
        pos.append(P)
    pos[0][0] = (N // 2 + 0.3, N // 2 - 4.2)            # straddles the fold line u = 0
    pos[1][1] = (N // 2 - 3.1, N // 2 + 0.45)
    return pos


def _ref_P(P, kern, y, x):
    wu, wv, bu, bv = kern
    out = np.zeros(P.shape[0], np.complex128)
    for v, (r, c) in enumerate(P):
        if not np.isfinite(r):
            continue
        tr, wr = _axis(r, wv, bv)
        tc, wc = _axis(c, wu, bu)
        out[v] = ((wr * np.exp(2j * np.pi * (tr - N // 2) * (y - N // 2) / N)).sum()
                  * (wc * np.exp(2j * np.pi * (tc - N // 2) * (x - N // 2) / N)).sum())
    return out


def _vm_fixed(vm, pos):
    """The value map's cells re-derived as rint(pos) (so the CSR's used set matches)."""
    streams = []
    for sv, P in zip(vm.streams, pos):
        k = sv.n_values
        use = np.isfinite(P[:k, 0])
        cr = np.where(use, np.rint(np.nan_to_num(P[:k, 0])), -1).astype(np.int64)
        cc = np.where(use, np.rint(np.nan_to_num(P[:k, 1])), -1).astype(np.int64)
        streams.append(B.VMStream(cell_row=cr, cell_col=cc, n_contrib=sv.n_contrib,
                                  n_heavy=sv.n_heavy))
    return B.VMLite(n_grid=vm.n_grid, cell_lambda=vm.cell_lambda, normalise=vm.normalise,
                    heavy_threshold=vm.heavy_threshold, pattern_id=vm.pattern_id,
                    n_sub=vm.n_sub, streams=tuple(streams))


@pytest.mark.parametrize("kname", sorted(KERNELS))
def test_kb_stream_beams_match_exact_uv_reference(kname):
    kern = KERNELS[kname]
    vm0 = _vm(seed=8)
    pos = _positions(vm0, 9)
    vm = _vm_fixed(vm0, pos)
    csr = _kb_csr(pos, N, kern)
    vmk = B.with_footprints(vm, csr, owner_kernel=kname)
    assert vmk.owner_kernel == kname and vmk.owner_id == "kb-owner"
    assert max(sv.fp_row.shape[1] for sv in vmk.streams) == 4
    slab = _slab(vm, seed=10)
    sc = B.image_scale(vm)
    for (r, c) in [(16.0, 16.0), (16.0, 3.4), (28.6, 16.0), (3.3, 28.7), (12.37, 19.81)]:
        bm, ok = B.stream_beams(slab, vmk, lo=slab.row0, n=slab.n_rows, rows=r, cols=c)
        for s in range(S):
            v, _ = B.decode_stream(slab, s, vm, slab.row0, slab.n_rows)
            P = _ref_P(pos[s][:vm.streams[s].n_values], kern, r, c)
            ref = sc * np.real(v @ P)
            np.testing.assert_allclose(bm[s], ref, rtol=1e-6, atol=1e-6 * np.abs(ref).max())


def test_kb_grid_equals_single_positions():
    kern = KERNELS["kb1.75"]
    vm0 = _vm(seed=11)
    pos = _positions(vm0, 12)
    vm = _vm_fixed(vm0, pos)
    vmk = B.with_footprints(vm, _kb_csr(pos, N, kern))
    slab = _slab(vm, seed=13)
    n = slab.n_rows
    rr = np.linspace(12.0, 12.6, n)
    cc = np.linspace(20.0, 17.0, n)
    offs = np.array([[0.0, 0.0], [1.0, -2.0], [-0.5, 0.25]])
    g, okg = B.stream_beams_grid(slab, vmk, lo=slab.row0, n=n, rows=rr, cols=cc, offsets=offs,
                                 chunk=16, dtype=np.complex128)
    for p, (dy, dx) in enumerate(offs):
        b, ok = B.stream_beams(slab, vmk, lo=slab.row0, n=n, rows=rr + dy, cols=cc + dx, chunk=16)
        np.testing.assert_allclose(g[p], b, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(ok, okg)


def test_nearest_footprints_change_nothing_and_gain_is_one(tmp_path):
    vm = _vm(seed=14)
    cells = []
    for sv in vm.streams:
        ce = np.where(np.asarray(sv.cell_row) >= 0, sv.cell_row * N + sv.cell_col, -1)
        cells.append(ce.astype(np.int64))
    csr = csr_from_value_cells(cells, n_grid=N, fold="col")
    vmn = B.with_footprints(vm, csr)
    assert vmn.owner_kernel == "nearest" and all(sv.fp_row.shape[1] == 1 for sv in vmn.streams)
    slab = _slab(vm, seed=15)
    for (r, c) in [(12.3, 19.7), (16.0, 16.0)]:
        b0, _ = B.stream_beams(slab, vm, lo=slab.row0, n=slab.n_rows, rows=r, cols=c)
        b1, _ = B.stream_beams(slab, vmn, lo=slab.row0, n=slab.n_rows, rows=r, cols=c)
        assert np.array_equal(b0, b1)
    np.testing.assert_array_equal(B.flatten_gain(vmn, [3.0, 16.0, 20.5], [7.0, 16.0, 11.25]), 1.0)
    p = tmp_path / "vmn.npz"
    B.value_map_to_npz(vm, p, csr=csr)
    vm2 = B.value_map_from_npz(p)
    b2, _ = B.stream_beams(slab, vm2, lo=slab.row0, n=slab.n_rows, rows=12.3, cols=19.7)
    b0, _ = B.stream_beams(slab, vm, lo=slab.row0, n=slab.n_rows, rows=12.3, cols=19.7)
    assert np.array_equal(b0, b2)


def test_kb_npz_roundtrip_and_flatten_gain_mean(tmp_path):
    kern = KERNELS["kb1.5"]
    vm0 = _vm(seed=16)
    pos = _positions(vm0, 17)
    vm = _vm_fixed(vm0, pos)
    csr = _kb_csr(pos, N, kern)
    p = tmp_path / "vmk.npz"
    B.value_map_to_npz(vm, p, csr=csr, owner_kernel="kb1.5x1.5b2.35,2.35")
    vm2 = B.value_map_from_npz(p)
    vmk = B.with_footprints(vm, csr)
    assert vm2.owner_kernel == "kb1.5x1.5b2.35,2.35" and vm2.owner_id == "kb-owner"
    for a, b in zip(vmk.streams, vm2.streams):
        m = a.fp_row.shape[1]
        np.testing.assert_array_equal(a.fp_row, b.fp_row[:, :m])
        np.testing.assert_array_equal(a.fp_w, b.fp_w[:, :m])
        assert np.all(b.fp_w[:, m:] == 0)
    slab = _slab(vm, seed=18)
    b1, _ = B.stream_beams(slab, vmk, lo=slab.row0, n=slab.n_rows, rows=10.2, cols=22.9)
    b2, _ = B.stream_beams(slab, vm2, lo=slab.row0, n=slab.n_rows, rows=10.2, cols=22.9)
    np.testing.assert_allclose(b1, b2, rtol=1e-12, atol=1e-14)
    # <V> is the full-grid mean of V(x): mean over all N^2 pixels of 1/gain^2 is 1
    yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    g = B.flatten_gain(vm2, yy.ravel(), xx.ravel())
    assert np.mean(1.0 / g ** 2) == pytest.approx(1.0, rel=1e-9)
    assert g.min() < 0.999 and g.max() > 1.001                        # KB is not flat
    bf, _ = B.stream_beams(slab, vm2, lo=slab.row0, n=slab.n_rows, rows=10.2, cols=22.9,
                           flatten=True)
    np.testing.assert_allclose(bf, b2 * B.flatten_gain(vm2, 10.2, 22.9)[0], rtol=1e-12)
