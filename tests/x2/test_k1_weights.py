"""Owner-kernel entry weights in K1 (plan gridkern K2/K3/K3b).

``OwnerCsr.ent_weight`` (KB ``w_u * w_v`` per entry, None = nearest) folds
into the second decode multiply, ``W_e = fl32(w_v * w_e)``:

* CPU: ``csr_from_entries`` == ``csr_from_value_cells`` for single-cell
  records; the fold of a footprint straddling the fold line; every twin
  (``k1_twin``, ``k1_staged_twin``, ``cpu_fast.k1_fast``) bit for bit on
  multi-cell weighted CSRs with up to ~160 entries per cell; weights of 1
  give today's result bit for bit; the decode against a float64 reference;
  ``expected_image_sigma`` (weighted) vs a Monte Carlo of noise images;
  the tail-drop transform.
* GPU (``x2_gpu``): staged CUDA and Triton == the twins bit for bit, nearest
  and weighted, on synthetic CSRs and on the production 2x map spread by the
  synthetic KB footprints.
"""
from __future__ import annotations

import numpy as np
import pytest

from dsart.x2.search.combine import k1_twin
from dsart.x2.search.cpu_fast import k1_fast
from dsart.x2.search.csr import (csr_drop_small_weights, csr_from_entries,
                                 csr_from_value_cells, expected_image_sigma,
                                 synthetic_kb_entries)
from dsart.x2.search.k1_staged import k1_staged_twin, staged_geometry

torch = pytest.importorskip("torch")


def _gpu(fn):
    fn = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")(fn)
    return pytest.mark.x2_gpu(fn)


def _cells(rng, N, S, V, heavy=False):
    out = []
    for _ in range(S):
        c = rng.choice(N * N, size=V, replace=False)
        c[:4] = c[4:8]                                     # many-to-one
        if heavy:
            c[8:8 + V // 3] = N * (N // 2) + N // 2 + 3      # one heavily shared cell
        c[-2:] = -1
        out.append(c.astype(np.int64))
    return out


def _weighted_case(seed=0, N=16, S=5, V=40, R=96, F=6, support=(1.75, 1.75), fold="col",
                   heavy=True):
    rng = np.random.default_rng(seed)
    cells = _cells(rng, N, S, V, heavy=heavy)
    st, va, ce, wt = synthetic_kb_entries(cells, n_grid=N, support=support, seed=seed)
    csr = csr_from_entries(st, va, ce, wt, n_values=[V] * S, n_grid=N, fold=fold)
    codes = rng.integers(-8, 8, size=(S, V, R, 2)).astype(np.int8)
    cv = rng.uniform(0.05, 0.4, size=(S, V)).astype(np.float32)
    wv = np.sqrt(rng.integers(1, 4000, size=(S, V)).astype(np.float64)).astype(np.float32)
    base = rng.integers(0, 60, size=S)
    shifts = (base[None, :] + rng.integers(0, 7, size=(F, S))).astype(np.int32)
    return csr, codes, cv, wv, shifts


def _eq(a, b):
    return np.array_equal(a.real, b.real) and np.array_equal(a.imag, b.imag)


# --------------------------------------------------------------------------- CSR
@pytest.mark.parametrize("fold", ["col", "row"])
def test_csr_from_entries_single_cell_equals_value_cells(fold):
    rng = np.random.default_rng(3)
    N, S, V = 16, 4, 30
    cells = _cells(rng, N, S, V)
    want = csr_from_value_cells(cells, n_grid=N, fold=fold)
    st = np.concatenate([np.full((c >= 0).sum(), s) for s, c in enumerate(cells)])
    va = np.concatenate([np.nonzero(c >= 0)[0] for c in cells])
    ce = np.concatenate([c[c >= 0] for c in cells])
    got = csr_from_entries(st, va, ce, None, n_values=[V] * S, n_grid=N, fold=fold)
    for k in ("cell_u", "cell_w", "cell_ptr", "ent_stream", "ent_value", "ent_conj",
              "n_values"):
        assert np.array_equal(getattr(got, k), getattr(want, k)), k
    assert got.ent_weight is None and got.fold == want.fold
    w1 = csr_from_entries(st, va, ce, np.ones(st.size, np.float32), n_values=[V] * S,
                          n_grid=N, fold=fold)
    assert np.array_equal(w1.ent_value, want.ent_value) and np.all(w1.ent_weight == 1)


def test_fold_straddle_puts_direct_and_conj_entries():
    """A footprint across the col fold line (w = N/2 and w = N/2 + 1): the
    w = N/2 + 1 cell enters as conj at its mirror; the self-mirror column
    w = N/2 takes both a direct and a conj entry of the same value."""
    N = 16
    u0 = 5
    ce = np.array([u0 * N + N // 2, u0 * N + N // 2 + 1])
    csr = csr_from_entries([0, 0], [0, 0], ce, [0.75, 0.25], n_values=[1], n_grid=N,
                           fold="col")
    got = {}
    for a in range(csr.n_active):
        for e in range(csr.cell_ptr[a], csr.cell_ptr[a + 1]):
            got[(int(csr.cell_u[a]), int(csr.cell_w[a]), int(csr.ent_conj[e]))] = \
                float(csr.ent_weight[e])
    mu = (N - u0) % N
    assert got == {(u0, N // 2, 0): 0.75, (mu, N // 2, 1): 0.75,
                   (mu, N // 2 - 1, 1): 0.25}
    with pytest.raises(ValueError):
        csr_from_entries([0, 0], [0, 0], [ce[0], ce[0]], None, n_values=[1], n_grid=N)


@pytest.mark.parametrize("support,lo,hi", [((1.5, 1.5), 2.0, 2.5), ((1.75, 1.75), 2.8, 3.3)])
def test_synthetic_kb_footprints(support, lo, hi):
    rng = np.random.default_rng(0)
    N, S, V = 64, 3, 400
    cells = []
    for _ in range(S):
        pool = (np.arange(10, 50)[:, None] * N + np.arange(10, 50)[None, :]).ravel()
        cells.append(rng.choice(pool, size=V, replace=False).astype(np.int64))
    st, va, ce, wt = synthetic_kb_entries(cells, n_grid=N, support=support, seed=1)
    per_value = np.bincount(st * V + va)
    assert lo < per_value.mean() < hi and per_value.max() <= 4
    tot = np.bincount(st * V + va, weights=wt.astype(np.float64))
    assert np.allclose(tot, 1.0, atol=1e-6)                     # separable sums of 1


# --------------------------------------------------------------------------- twins
@pytest.mark.parametrize("fold", ["col", "row"])
@pytest.mark.parametrize("support", [(1.5, 1.5), (1.75, 1.75)])
@pytest.mark.parametrize("offset", [0.0, 0.5])
def test_weighted_twins_bit_for_bit(fold, support, offset):
    csr, codes, cv, wv, shifts = _weighted_case(support=support, fold=fold)
    assert csr.ent_weight is not None and csr.max_entries > 64
    kw = dict(c_v=cv, offset=offset, csr=csr, shifts=shifts, t_lo=90, n_t=50, w_v=wv)
    want = k1_twin(codes, **kw)
    assert _eq(k1_fast(codes, **kw), want)
    for geo in (dict(), dict(cpb=3, smem_cap=600)):
        g = staged_geometry(shifts, n_t=50, **geo)
        assert _eq(k1_staged_twin(codes, geom=g, **kw), want)


def test_160_entries_per_cell():
    """KB 1.75 cells carry up to ~159 entries: no cap anywhere."""
    rng = np.random.default_rng(5)
    N, S, V, R, F = 16, 4, 60, 64, 3
    c0 = 7 * N + 5
    st, va, ce, wt = [], [], [], []
    for s in range(S):
        for v in range(V):
            for dc in (0, 1, N):                              # 3 cells per value
                st.append(s); va.append(v); ce.append(c0 + dc)
                wt.append(rng.uniform(0.01, 1.0))
    csr = csr_from_entries(st, va, ce, np.float32(wt), n_values=[V] * S, n_grid=N)
    assert csr.max_entries >= 160
    codes = rng.integers(-8, 8, size=(S, V, R, 2)).astype(np.int8)
    cv = rng.uniform(0.05, 0.4, size=(S, V)).astype(np.float32)
    wv = rng.uniform(1, 60, size=(S, V)).astype(np.float32)
    shifts = rng.integers(0, 9, size=(F, S)).astype(np.int32)
    kw = dict(c_v=cv, offset=0.0, csr=csr, shifts=shifts, t_lo=70, n_t=37, w_v=wv)
    want = k1_twin(codes, **kw)
    assert _eq(k1_fast(codes, **kw), want)
    assert _eq(k1_staged_twin(codes, **kw), want)


def test_nearest_is_todays_decode_and_unit_weights_agree():
    """``ent_weight=None`` is today's decode (two roundings, bit for bit with
    the original CSR arrays); unit KB weights give the KB decode
    ``(code + off) * fl32(c_v * w_v)``, within one fp32 rounding per value of
    it, and every twin agrees with every other bit for bit on both."""
    rng = np.random.default_rng(2)
    N, S, V = 16, 5, 30
    cells = _cells(rng, N, S, V, heavy=True)
    csr0 = csr_from_value_cells(cells, n_grid=N)
    import dataclasses
    csr1 = dataclasses.replace(csr0, ent_weight=np.ones(csr0.n_entries, np.float32))
    codes = rng.integers(-8, 8, size=(S, V, 96, 2)).astype(np.int8)
    cv = rng.uniform(0.05, 0.4, size=(S, V)).astype(np.float32)
    wv = np.sqrt(rng.integers(1, 4000, size=(S, V)).astype(np.float64)).astype(np.float32)
    shifts = rng.integers(0, 30, size=(4, S)).astype(np.int32)
    kw = dict(c_v=cv, offset=0.0, shifts=shifts, t_lo=60, n_t=40, w_v=wv)
    a0, b0 = k1_twin(codes, csr=csr0, **kw), k1_twin(codes, csr=csr1, **kw)
    for fn in (k1_fast, k1_staged_twin):
        assert _eq(fn(codes, csr=csr0, **kw), a0), fn.__name__
        assert _eq(fn(codes, csr=csr1, **kw), b0), fn.__name__
    assert np.max(np.abs(a0 - b0)) <= 1e-5 * np.max(np.abs(a0))


def test_weighted_decode_vs_float64():
    csr, codes, cv, wv, shifts = _weighted_case(seed=4, F=2)
    S, V, R, _ = codes.shape
    t_lo, n_t = 90, 8
    got = k1_twin(codes, c_v=cv, offset=0.25, csr=csr, shifts=shifts, t_lo=t_lo, n_t=n_t,
                  w_v=wv)
    want = np.zeros((2, n_t, csr.n_active), complex)
    ew = csr.ent_weight.astype(np.float64)
    for a in range(csr.n_active):
        for e in range(csr.cell_ptr[a], csr.cell_ptr[a + 1]):
            s, v = int(csr.ent_stream[e]), int(csr.ent_value[e])
            for f in range(2):
                rows = np.mod(t_lo + np.arange(n_t) - shifts[f, s], R)
                x = (codes[s, v, rows, 0] + 0.25) + 1j * (codes[s, v, rows, 1] + 0.25)
                x = x * float(cv[s, v]) * float(wv[s, v]) * ew[e]
                want[f, :, a] += np.conj(x) if csr.ent_conj[e] else x
    want *= 0.5 * csr.sign[None, None, :]
    assert np.max(np.abs(got - want)) <= 2e-5 * np.max(np.abs(want))


# --------------------------------------------------------------------------- sigma / drop
def test_expected_image_sigma_weighted_vs_monte_carlo():
    """Weighted scalar sigma = the pixel-RMS of the image noise (col fold,
    irfft2 of the half plane), independent complex values of unequal sigma."""
    rng = np.random.default_rng(7)
    N, S, V = 32, 3, 80
    cells = []
    for _ in range(S):
        pool = (np.arange(4, 28)[:, None] * N + np.arange(4, 28)[None, :]).ravel()
        cells.append(rng.choice(pool, size=V, replace=False).astype(np.int64))
    st, va, ce, wt = synthetic_kb_entries(cells, n_grid=N, support=(1.75, 1.75), seed=2)
    csr = csr_from_entries(st, va, ce, wt, n_values=[V] * S, n_grid=N, fold="col")
    vs = [rng.uniform(0.5, 2.0, V) for _ in range(S)]
    want = expected_image_sigma(csr, vs)
    acc = 0.0
    n_mc = 300
    sig = np.array([vs[s][v] for s, v in zip(csr.ent_stream, csr.ent_value)])
    for _ in range(n_mc):
        vals = [(rng.standard_normal(V) + 1j * rng.standard_normal(V)) * vs[s]
                for s in range(S)]
        x = np.array([vals[s][v] for s, v in zip(csr.ent_stream, csr.ent_value)])
        x = np.where(csr.ent_conj.astype(bool), np.conj(x), x) * csr.ent_weight
        G = np.zeros((N, N // 2 + 1), complex)
        cell_of = np.repeat(np.arange(csr.n_active), np.diff(csr.cell_ptr))
        np.add.at(G, (csr.cell_u[cell_of], csr.cell_w[cell_of]), 0.5 * x)
        img = np.fft.irfft2(G, s=(N, N))
        acc += np.mean(img ** 2)
    mc = np.sqrt(acc / n_mc)
    assert sig.size and abs(mc / want - 1) < 0.03
    # unit weights: the weighted path equals today's loop
    import dataclasses
    c1 = dataclasses.replace(csr, ent_weight=np.ones(csr.n_entries, np.float32))
    c0 = dataclasses.replace(csr, ent_weight=None)
    assert np.isclose(expected_image_sigma(c1, vs), expected_image_sigma(c0, vs), rtol=1e-12)


def test_drop_small_weights():
    csr, *_ = _weighted_case(seed=8, N=32, V=120, heavy=False)
    out, info = csr_drop_small_weights(csr, 0.06)
    assert info["n_dropped"] == int((csr.ent_weight < 0.06).sum()) > 0
    assert out.n_entries == csr.n_entries - info["n_dropped"]
    assert np.all(out.ent_weight >= 0.06) and np.all(np.diff(out.cell_ptr) > 0)
    assert 0 < info["frac_w2"] < info["frac_w"] < 0.1
    same, info0 = csr_drop_small_weights(csr, 0.0)
    assert same is csr and info0["n_dropped"] == 0


# --------------------------------------------------------------------------- GPU
FIX = __import__("pathlib").Path(__file__).resolve().parents[1] / "fixtures" / "x2" / \
    "dsa110_antpos.npz"


def _map(fid):
    """The production 2x value map (as tests/x2/test_search_gpu.py)."""
    from dsart.grid.baseline_grid import build_value_map_for_opoint
    from dsart.grid.sparsity_pattern import core_baseline_mask_from_station_numbers
    from dsart.x2.opoint import opoint_from_id
    from dsart.x2.search.valuemap import dm_inputs_from_value_map

    z = np.load(FIX)
    op = opoint_from_id(fid)
    vm = build_value_map_for_opoint(op, z["antpos_e"], z["antpos_n"],
                                    is_core_baseline_mask=core_baseline_mask_from_station_numbers(
                                        z["station"]), dec_deg=71.63)
    s_main = {8: 0.3534, 10: 0.1932, 12: 0.1055}[int(op.bits_main)]
    s_heavy = {2: 0.0773, 4: 0.0547}.get(int(op.n_sub), 0.1)
    return op, vm, dm_inputs_from_value_map(vm, s_main=s_main, s_heavy=s_heavy,
                                            bits_main=op.bits_main)


def _gpu_run(csr, codes, cv, wv, shifts, *, t_lo, n_t, offset, triton=True):
    from dsart.x2.search.k1_staged import k1_staged
    from dsart.x2.search.kernels_triton import csr_tensors, k1_combine

    dev = torch.device("cuda")
    ct = csr_tensors(csr, dev)
    g = staged_geometry(shifts, n_t=n_t)
    ct["smax"] = torch.as_tensor(g.smax, dtype=torch.int32, device=dev)
    args = (torch.from_numpy(codes).to(dev), torch.as_tensor(cv, device=dev), ct,
            torch.from_numpy(shifts).to(dev))
    w = torch.as_tensor(wv, device=dev)
    st = k1_staged(*args, t_lo=t_lo, n_t=n_t, offset=offset, w_v=w, geom=g).cpu().numpy()
    tr = (k1_combine(*args, t_lo=t_lo, n_t=n_t, offset=offset, w_v=w).cpu().numpy()
          if triton else None)
    return st, tr


def _as_c(x):
    return (x[..., 0] + 1j * x[..., 1]).astype(np.complex64)


@_gpu
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("offset", [0.0, 0.5])
def test_gpu_k1_weighted_equals_twin(weighted, offset):
    csr, codes, cv, wv, shifts = _weighted_case(seed=11, N=32, S=6, V=200, R=160, F=20)
    if not weighted:
        import dataclasses
        csr = dataclasses.replace(csr, ent_weight=None)
    t_lo, n_t = 150, 64                                    # wraps the 160-slot ring
    want = k1_staged_twin(codes, c_v=cv, offset=offset, csr=csr, shifts=shifts, t_lo=t_lo,
                          n_t=n_t, w_v=wv)
    st, tr = _gpu_run(csr, codes, cv, wv, shifts, t_lo=t_lo, n_t=n_t, offset=offset)
    assert _eq(_as_c(st), want)
    assert _eq(_as_c(tr), want)


@_gpu
def test_gpu_k1_160_entries():
    rng = np.random.default_rng(6)
    N, S, V, R, F = 16, 4, 60, 128, 9
    st_, va, ce, wt = [], [], [], []
    for s in range(S):
        for v in range(V):
            for dc in (0, 1, N):
                st_.append(s); va.append(v); ce.append(7 * N + 5 + dc)
                wt.append(rng.uniform(0.01, 1.0))
    csr = csr_from_entries(st_, va, ce, np.float32(wt), n_values=[V] * S, n_grid=N)
    assert csr.max_entries >= 160
    codes = rng.integers(-8, 8, size=(S, V, R, 2)).astype(np.int8)
    cv = rng.uniform(0.05, 0.4, size=(S, V)).astype(np.float32)
    wv = rng.uniform(1, 60, size=(S, V)).astype(np.float32)
    shifts = rng.integers(0, 40, size=(F, S)).astype(np.int32)
    want = k1_twin(codes, c_v=cv, offset=0.0, csr=csr, shifts=shifts, t_lo=100, n_t=64, w_v=wv)
    stg, tr = _gpu_run(csr, codes, cv, wv, shifts, t_lo=100, n_t=64, offset=0.0)
    assert _eq(_as_c(stg), want) and _eq(_as_c(tr), want)


@_gpu
@pytest.mark.parametrize("support", [None, (1.5, 1.5), (1.75, 1.75)])
def test_gpu_k1_on_the_2x_map(support):
    """Production 2x baselines map (fold auto), nearest and KB -- the MAP
    builder's production CSR (``owner_kernel.owner_csr``: up to 159 entries per
    cell at 1.75) when the tree has it, else the synthetic footprints: staged
    CUDA == Triton == k1_fast on 2 rows of 3 fine DMs (k1_fast == k1_twin is
    proven above)."""
    _op, vm, inp = _map("2x-baselines-ns4-cint4")
    csr = inp.csr
    try:
        from dsart.x2.search.owner_kernel import OwnerKernel, owner_csr
    except ImportError:
        owner_csr = None
    if support is not None and owner_csr is not None:
        csr = owner_csr(vm, OwnerKernel("kb", *support))[0]
        assert csr.ent_weight is not None and csr.max_entries > 64
    elif support is not None:
        N = csr.n_grid
        cells = [np.asarray(sv.cell_row, np.int64) * N + np.asarray(sv.cell_col, np.int64)
                 for sv in vm.streams]
        st, va, ce, wt = synthetic_kb_entries(cells, n_grid=N, support=support, seed=0)
        csr = csr_from_entries(st, va, ce, wt, n_values=[len(c) for c in cells], n_grid=N,
                               fold=csr.fold)
    rng = np.random.default_rng(2)
    S, V = inp.c_v.shape
    R = 512
    codes = rng.integers(-7, 8, size=(S, V, R, 2)).astype(np.int8)
    F = 18
    base = rng.integers(0, 300, size=S)
    sh = (base[None, :] + rng.integers(0, 50, size=(F, S))).astype(np.int32)
    wv = inp.weights()
    stg, tr = _gpu_run(csr, codes, inp.c_v, wv, sh, t_lo=700, n_t=64, offset=inp.offset)
    assert np.array_equal(stg, tr)
    want = k1_fast(codes, c_v=inp.c_v, offset=inp.offset, csr=csr, shifts=sh[:3], t_lo=700,
                   n_t=2, w_v=wv)
    assert _eq(_as_c(stg[:3, :2]), want)


@_gpu
@pytest.mark.parametrize("support", [(1.5, 1.5), (1.75, 1.75)])
def test_gpu_engine_equals_cpu_engine_with_a_kb_csr(support):
    """A KB owner CSR end to end: the same synthetic 2x ring through
    backend='cpu' (K1 twin) and backend='gpu' (k1_staged_kb, two K1 passes)
    gives the same sigma and candidates, and the burst is found."""
    import dataclasses

    from dsart.x2.search.codec import RowFormat
    from dsart.x2.search.engine import EngineConfig, OwnerEngine
    from dsart.x2.search.geometry import owner_plan_from_tiers
    from dsart.x2.search.ring import MemoryRing
    from dsart.x2.search.synth import Burst, SyntheticSky, make_dm_inputs, random_value_cells

    N, V = 256, 60
    fa = np.array([50.0, 53.0, 56.0])
    plan = owner_plan_from_tiers([dict(name="A", t_native=16, coarse=np.array([53.0]), fine=fa,
                                       f2c=np.zeros(3, int))], half=0, n_sub=1, csf=2,
                                 n_halves=1)
    spec = plan.dms[0]
    fmt = RowFormat("frame2", n_values=V, n_heavy=2, bits=4)
    cells = random_value_cells(16, V, N, radius=40, seed=1, n_unused=2)
    ring = MemoryRing({0: fmt}, 16, t_buf=4096)
    SyntheticSky(plan=plan, cells={0: cells}, formats={0: fmt}, n_grid=N,
                 bursts=[Burst(d=0, f=1, t=384 + 100, l=100, m=150, amp=1.5)]).fill(
        ring, spec, 0, 3 * 384)
    inp = make_dm_inputs(cells, n_grid=N, fmt=fmt, step_main=0.3534, step_heavy=0.1)
    st, va, ce, wt = synthetic_kb_entries(cells, n_grid=N, support=support, seed=3)
    kb = csr_from_entries(st, va, ce, wt, n_values=[V] * len(cells), n_grid=N,
                          fold=inp.csr.fold)
    inp = dataclasses.replace(inp, csr=kb)
    out = {}
    for backend, fmode in (("cpu", "pruned"), ("gpu", "fused")):
        eng = OwnerEngine(plan, {0: inp}, ring, EngineConfig(
            n_grid=N, backend=backend, fft_mode=fmode, layer2_n_burnin=0, k1_impl="staged",
            k3b_impl="reg", k1_fdm_per_pass=2))
        out[backend] = eng.process_cycle(1, keep_maps=True).per_dm[0]
    a, b = out["cpu"], out["gpu"]
    assert np.allclose(a.sigma_applied, b.sigma_applied, rtol=1e-3)
    ca = {(c.t_tier, c.fdm_local, c.l, c.m) for c in a.candidates}
    cb = {(c.t_tier, c.fdm_local, c.l, c.m) for c in b.candidates}
    assert ca == cb and (484, 1, 100, 150) in ca


@_gpu
@pytest.mark.parametrize("F", [7, 30, 36])
def test_gpu_kb_fine_dm_counts(F):
    """FMAX 8 / 32 / 40 builds of k1_staged_kb (the launch-bound cap relaxes
    above 32) == the twin."""
    csr, codes, cv, wv, shifts = _weighted_case(seed=12, N=32, S=4, V=120, R=128, F=F)
    want = k1_staged_twin(codes, c_v=cv, offset=0.0, csr=csr, shifts=shifts, t_lo=40, n_t=40,
                          w_v=wv)
    st, _ = _gpu_run(csr, codes, cv, wv, shifts, t_lo=40, n_t=40, offset=0.0, triton=False)
    assert _eq(_as_c(st), want)


@_gpu
def test_gpu_kb_meta_cache_follows_the_constants():
    """The packed records are rebuilt when c_v / w_v storage changes."""
    from dsart.x2.search.k1_staged import kb_meta
    from dsart.x2.search.kernels_triton import csr_tensors

    csr, codes, cv, wv, shifts = _weighted_case(seed=13)
    dev = torch.device("cuda")
    ct = csr_tensors(csr, dev)
    c1, w1 = torch.as_tensor(cv, device=dev), torch.as_tensor(wv, device=dev)
    m1 = kb_meta(ct, c1, w1)
    assert kb_meta(ct, c1, w1) is m1
    m2 = kb_meta(ct, c1 * 2, w1)
    assert m2 is not m1
    k1 = m1[:, 2].view(torch.float32).cpu().numpy()
    want = (cv[csr.ent_stream, csr.ent_value] * wv[csr.ent_stream, csr.ent_value]) \
        * csr.ent_weight
    assert np.array_equal(k1, want.astype(np.float32))
    ki = m1[:, 3].view(torch.float32).cpu().numpy()
    assert np.array_equal(ki, np.where(csr.ent_conj == 1, -want, want).astype(np.float32))
