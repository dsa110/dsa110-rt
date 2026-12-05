"""K4 noise-flattening map (gridkern/PLAN.md K4-MAP).

* nearest: V(x) is flat (= expected_image_sigma^2) and the engine keeps today's
  scalar image scale, bit for bit;
* V(x) from the 5 x 5 C_Delta table == the exact per-pixel variance of the linear
  imaging map (direct DFT of every value's footprint) at centre / half / edge / corner;
* Monte Carlo of noise images (white complex noise per value with the decoded
  per-component sigma, K1 reference with the KB CSR, irfft2, the engine's pixel
  multiply): unit variance at every pixel to <= 1 % (block means), and the
  un-flattened variance follows V(x) where it varies by up to x2.4;
* the engine (CPU, production KB inputs) carries mask x image_scale x flat, the scalar
  ``image_scale`` = 1/sqrt(<V>) and ``noise_flat``; GPU engine == CPU engine with the
  per-pixel (fp32 ``pix``) table on the fused FFT.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from dsart.x2.search.engine import EngineConfig, OwnerEngine
from dsart.x2.search.owner_kernel import (NEAREST, kb_footprints, noise_flat_map, noise_table,
                                          noise_variance_map, parse_owner_kernel)

from .owner_kernel_util import (image_numpy, k1_matrices, prod_inputs, value_sigma_flat)

KB15 = parse_owner_kernel("kb", "1.5,1.5")
KB175 = parse_owner_kernel("kb", "1.75,1.75")
KB175P = parse_owner_kernel("kb", "1.75,1.75", norm="peak")


def _mask():
    from dsart.image.imager import compute_edge_mask
    return compute_edge_mask(n_grid=256, kernel_support=1, dtype=np.float64)


def _pixel_multiply(inp, cfg=None):
    """What the engine multiplies the raw irfft2 image by (OwnerEngine._image_scale +
    DmState's mask product)."""
    sc = OwnerEngine._image_scale(SimpleNamespace(cfg=cfg or EngineConfig()), inp)
    return sc, _mask() * sc


def test_nearest_is_flat_and_scalar():
    from dsart.x2.search.csr import expected_image_sigma

    vm, inp = prod_inputs(NEAREST)
    V = noise_variance_map(inp.csr, inp.value_sigma)
    sig = expected_image_sigma(inp.csr, inp.value_sigma)
    assert np.allclose(V, sig ** 2, rtol=1e-12, atol=0)
    C, D = noise_table(inp.csr, inp.value_sigma)
    assert D == 0 and C.shape == (1, 1)
    sc, flat = noise_flat_map(inp.csr, inp.value_sigma)
    assert np.allclose(flat, 1.0, atol=1e-12) and sc == pytest.approx(1 / sig, rel=1e-12)
    s0, _ = _pixel_multiply(inp)
    assert isinstance(s0, float) and s0 == 1.0 / sig       # today's expression exactly


@pytest.mark.parametrize("kernel", [KB15, KB175, KB175P])
@pytest.mark.parametrize("fold", ["col", "row"])
def test_noise_map_equals_exact_linear_variance(kernel, fold):
    vm, inp = prod_inputs(kernel, fold=fold)
    V = noise_variance_map(inp.csr, inp.value_sigma)
    C, D = noise_table(inp.csr, inp.value_sigma)
    assert D == 1 and C.shape == (3, 3) and np.allclose(C, C[::-1, ::-1])
    fps = kb_footprints(vm, kernel)
    N, h = 256, 128
    pix = [(128, 128), (128, 190), (190, 128), (128, 252), (252, 128), (252, 252), (4, 4),
           (4, 252), (77, 201)]
    for y, x in pix:
        var = 0.0
        for (v, r, c, w), sv in zip(fps, vm.streams):
            w32 = w.astype(np.float32).astype(np.float64)     # the CSR's f32 weights
            ph = np.exp(2j * np.pi * (r * (y + h) + c * (x + h)) / N) * w32
            a = np.bincount(v, weights=ph.real, minlength=sv.n_values) \
                + 1j * np.bincount(v, weights=ph.imag, minlength=sv.n_values)
            var += float(np.sum(sv.n_contrib * np.abs(a) ** 2))
        var /= float(N) ** 4
        assert V[y, x] == pytest.approx(var, rel=1e-9), (y, x)
    # <V> over the image is the C_0 term = sum_values sigma^2 sum_e w_e^2
    assert V.mean() == pytest.approx(C[D, D] / N ** 4, rel=1e-12)


def _mc_variance(inp, vm, mult, M, seed, batch=250):
    """Per-pixel variance of ``mult * raw image`` over M white-noise realisations."""
    rng = np.random.default_rng(seed)
    mats = k1_matrices(inp.csr, vm.n_values)
    sig = value_sigma_flat(vm)
    acc = np.zeros((256, 256))
    for b0 in range(0, M, batch):
        n = min(batch, M - b0)
        z = (rng.standard_normal((n, sig.size)) + 1j * rng.standard_normal((n, sig.size))) * sig
        uv = (mats[0] @ z.T + mats[1] @ np.conj(z.T)).T
        img = image_numpy(inp.csr, uv) * mult
        acc += np.sum(img * img, axis=0)
    return acc / M


def _blocks(a, lo=4, hi=252, nb=8):
    e = np.linspace(lo, hi, nb + 1).astype(int)
    return np.array([[a[e[i]:e[i + 1], e[j]:e[j + 1]].mean() for j in range(nb)] for i in range(nb)])


@pytest.mark.parametrize("kernel", [NEAREST, KB15, KB175, KB175P])
def test_noise_map_vs_monte_carlo(kernel):
    vm, inp = prod_inputs(kernel)
    M = 2000
    sc, mult = _pixel_multiply(inp)
    var = _mc_variance(inp, vm, np.abs(mult), M, seed=7)
    act = _mask() != 0
    # flattened: unit variance; block means (31 x 31 px) within 1 %
    assert abs(var[act].mean() - 1.0) < 0.005
    blk = _blocks(var)
    assert np.max(np.abs(blk - 1.0)) <= 0.01, np.round(blk, 4)
    # per pixel: scatter consistent with the MC noise (sqrt(2/M)), no residual structure
    rel = var[act] - 1.0
    assert np.std(rel) < 1.15 * np.sqrt(2.0 / M)
    if kernel.is_nearest:
        assert isinstance(sc, float)
        return
    # the un-flattened variance follows V(x) (which varies by up to x2.4 over the box)
    V = noise_variance_map(inp.csr, inp.value_sigma)
    raw = var / (np.abs(mult) ** 2 + (~act)) * act      # undo the multiply (active pixels)
    ratio = np.where(act, raw / V, 1.0)
    assert np.max(np.abs(_blocks(ratio) - 1.0)) <= 0.01
    box = V[4:252, 4:252]
    assert box.max() / box.min() > (1.4 if kernel.wu == 1.5 else 2.0)


# ---------------------------------------------------------------------------------------
# engine wiring
# ---------------------------------------------------------------------------------------
def _prod_engine(inp, backend="cpu", fft_mode="pruned", **kw):
    from dsart.x2.search.geometry import owner_plan_from_tiers
    from dsart.x2.search.ring import MemoryRing

    fa = np.array([300.0, 303.0, 306.0])
    plan = owner_plan_from_tiers([dict(name="A", t_native=16, coarse=np.array([303.0]), fine=fa,
                                       f2c=np.zeros(3, int))], half=0, n_sub=4, csf=2, n_halves=1)
    ring = MemoryRing({0: inp.fmt}, plan.n_stream, t_buf=4096)
    cfg = EngineConfig(n_grid=256, backend=backend, fft_mode=fft_mode, layer2_n_burnin=0, **kw)
    return plan, ring, OwnerEngine(plan, {0: inp}, ring, cfg)


@pytest.mark.parametrize("kernel", [NEAREST, KB175])
def test_engine_dmstate_pixel_scale(kernel):
    from dsart.x2.search.csr import expected_image_sigma

    _vm, inp = prod_inputs(kernel)
    _plan, _ring, eng = _prod_engine(inp)
    st = eng.states[0]
    mask = eng.mask
    if kernel.is_nearest:
        sc = 1.0 / expected_image_sigma(inp.csr, inp.value_sigma)
        assert st.noise_flat is None and st.image_scale == sc
        assert np.array_equal(st.mask_scaled, (mask * sc).astype(np.float32))
        return
    sc, flat = noise_flat_map(inp.csr, inp.value_sigma)
    assert st.image_scale == pytest.approx(sc, rel=1e-12)
    assert np.allclose(st.noise_flat, flat, rtol=1e-12)
    assert np.array_equal(st.mask_scaled, (mask * (sc * flat)).astype(np.float32))
    assert eng.status()["dms"][0]["image_scale"] == st.image_scale
    # cfg.image_scale override keeps the flattening
    _p, _r, eng2 = _prod_engine(inp, image_scale=2.0)
    assert eng2.states[0].image_scale == pytest.approx(2.0, rel=1e-12)
    assert np.allclose(eng2.states[0].noise_flat, flat, rtol=1e-12)


def _fill_random(ring, inp, spec, n_rows, seed=3):
    from dsart.x2.search.codec import as_stream_formats, pack_frame2_rows

    rng = np.random.default_rng(seed)
    fms = as_stream_formats(inp.fmt, spec.n_stream)
    raw = np.zeros((spec.n_stream, n_rows, fms.row_bytes), np.uint8)
    for s in range(spec.n_stream):
        f = fms[s]
        lo = -(1 << (f.bits - 1)) + 1
        re = rng.integers(lo, -lo + 1, size=(n_rows, f.n_values))
        im = rng.integers(lo, -lo + 1, size=(n_rows, f.n_values))
        re[:, :f.n_heavy] = rng.integers(-40, 41, size=(n_rows, f.n_heavy))
        im[:, :f.n_heavy] = rng.integers(-40, 41, size=(n_rows, f.n_heavy))
        raw[s, :, :f.row_bytes] = pack_frame2_rows(re, im, f)
    ring.push(spec.d, 0, raw)


torch = pytest.importorskip("torch")


@pytest.mark.x2_gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("kernel", [NEAREST, KB175])
def test_gpu_engine_kb_pixel_map_equals_cpu(kernel):
    """Same random ring through backend='cpu' and backend='gpu' (fused K23): the image
    rings agree (fp16 / fp32-FFT tolerance) and the KB map uses the fp32 pix table
    (nearest keeps the 1-byte pcode table). K1 on both paths applies whatever
    ``ent_weight`` semantics the K1 work item gives them -- this checks the pixel map."""
    _vm, inp = prod_inputs(kernel)
    rings = {}
    for backend, fmode in (("cpu", "pruned"), ("gpu", "fused")):
        plan, ring, eng = _prod_engine(inp, backend=backend, fft_mode=fmode, k1_impl="staged",
                                       k3b_impl="fused")
        spec = plan.dms[0]
        _fill_random(ring, inp, spec, 3 * spec.hop + spec.max_neg + spec.max_pos + 8)
        res = eng.process_cycle(1, keep_maps=True).per_dm[0]
        st = eng.states[0]
        if backend == "cpu":
            img = st.image.astype(np.float32)
        else:
            x = eng._gpu.dm[0]
            img = x.image.float().cpu().numpy()
            pc = getattr(x, "k23", {}).get("pcode") if getattr(x, "k23", None) else None
            assert (pc is not None) == kernel.is_nearest
        rows = np.arange(res.t0 - st.history, res.t0 + spec.hop) % st.R_img
        rings[backend] = (img[rows], res)
    a, b = rings["cpu"][0], rings["gpu"][0]
    sig = float(np.std(a))
    # uniform random codes (~1.5 sigma_hat); x ~1.8 more for KB while K1 ignores
    # ent_weight (pre-K1-work-item kernels sum every footprint entry unweighted)
    assert 0.5 < sig < 5.0
    assert np.max(np.abs(a - b)) / sig <= 5e-3
    assert np.allclose(rings["cpu"][1].sigma_applied, rings["gpu"][1].sigma_applied, rtol=1e-3)
