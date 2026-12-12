"""Cross-hand (XY, YX) slow visibilities for the Stokes V search.

``SlowCorrKernel.compute_cross_split`` / ``cross_hands_split`` against the
plain-numpy definition ``correlate_reference_numpy``, plus the guarantee
that the parallel-hand path (``compute_split``, what bada carries) is
unchanged by computing the cross hands on the same tensors.

CPU tests run in float32 (CPU fp16 GEMMs take minutes); the fp16 production
path is covered by the ``gpu_required`` test and tools/ops/xpol_node_test.py.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dsart.services.slow_corr_kernel import (
    _FADA_VOLT_SHAPE,
    _GEMM_LAYOUT_SHAPE,
    LEGACY_FLUFF_SCALE,
    SlowCorrKernel,
    correlate_reference_numpy,
    cross_hands_split,
    fluff_int4_numpy,
    unpack_int4_split,
    upper_tri_indices,
)

gpu_required = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)


def _gemm_split(volts: np.ndarray, dtype=torch.float64):
    """complex (npkt, nants, nchan, n_tsub, pol) -> real/imag tensors in the
    (nchan, n_tsub, pol, npkt, nants) GEMM layout of unpack_int4_split."""
    g = np.ascontiguousarray(volts.transpose(2, 3, 4, 0, 1))
    return (torch.from_numpy(g.real.copy()).to(dtype),
            torch.from_numpy(g.imag.copy()).to(dtype))


def _cross_generic(volts: np.ndarray, *, half_fac: int = 1) -> np.ndarray:
    nants = volts.shape[1]
    a, b = upper_tri_indices(nants)
    rv, iv = _gemm_split(volts)
    out = cross_hands_split(rv, iv, torch.from_numpy(a), torch.from_numpy(b),
                            half_fac=half_fac, accum_dtype=torch.float64)
    return out.numpy()


# ---------------------------------------------------------------------------
# small, exact (float64) cases
# ---------------------------------------------------------------------------


def test_cross_hand_sign_convention_by_hand():
    """One sample, two antennas: k = a(a+1)/2 + b, so k=1 is (a=1, b=0).
    XY_1 = x_1 conj(y_0), YX_1 = y_1 conj(x_0) (the parallel hands'
    antenna roles: XX_1 = x_1 conj(x_0))."""
    volts = np.zeros((1, 2, 1, 1, 2), dtype=np.complex128)
    x0, y0, x1, y1 = 1.0 + 0j, 2.0 - 1j, 0 + 1j, 3.0 + 0j
    volts[0, 0, 0, 0] = [x0, y0]
    volts[0, 1, 0, 0] = [x1, y1]
    cross = _cross_generic(volts)
    assert cross.shape == (3, 1, 2)
    # k=0 (0,0) auto, k=1 (1,0) cross baseline, k=2 (1,1) auto
    np.testing.assert_allclose(cross[1, 0, 0], x1 * np.conj(y0))   # XY
    np.testing.assert_allclose(cross[1, 0, 1], y1 * np.conj(x0))   # YX
    np.testing.assert_allclose(cross[0, 0, 0], x0 * np.conj(y0))
    np.testing.assert_allclose(cross[2, 0, 1], y1 * np.conj(x1))
    par, crs = correlate_reference_numpy(volts)
    np.testing.assert_allclose(crs, cross)
    np.testing.assert_allclose(par[1, 0, 0], x1 * np.conj(x0))      # XX roles


@pytest.mark.parametrize("half_fac", [1, 2])
def test_cross_generic_matches_reference_random(half_fac):
    rng = np.random.default_rng(7 + half_fac)
    shape = (8, 5, 3, 2, 2)              # (npkt, nants, nchan, n_tsub, pol)
    volts = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    _, ref = correlate_reference_numpy(volts)
    got = _cross_generic(volts, half_fac=half_fac)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
    # autos: XY_aa = conj(YX_aa)
    a, b = upper_tri_indices(5)
    auto = a == b
    np.testing.assert_allclose(got[auto, :, 0], np.conj(got[auto, :, 1]),
                               rtol=1e-12, atol=1e-12)


def test_reference_parallel_matches_compute_split_convention():
    """correlate_reference_numpy's parallel hands are compute_split's
    (checked on the real kernel in the full-size test); here: hermitian
    structure of the definition itself."""
    rng = np.random.default_rng(3)
    shape = (4, 3, 2, 2, 2)
    volts = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    par, crs = correlate_reference_numpy(volts, channels=[1])
    assert par.shape == crs.shape == (6, 1, 2)
    a, b = upper_tri_indices(3)
    auto = a == b
    assert np.allclose(par[auto].imag, 0.0)


def test_fluff_int4_numpy_nibbles():
    raw = np.array([0x00, 0x07, 0x08, 0xF0, 0x7F, 0x88, 0x1E], dtype=np.uint8)
    got = fluff_int4_numpy(raw, shape=(7,), scale=1.0)
    # low nibble = real, high nibble = imag, both two's complement
    want = np.array([0, 7, -8, -1j, -1 + 7j, -8 - 8j, -2 + 1j])
    np.testing.assert_array_equal(got, want.astype(np.complex64))
    assert fluff_int4_numpy(raw.reshape(7, 1), scale=1.0).shape == (7, 1)


# ---------------------------------------------------------------------------
# full-size block through the production kernel (CPU, float32)
# ---------------------------------------------------------------------------

CHANNELS = [0, 191, 383]


@pytest.fixture(scope="module")
def full_block():
    rng = np.random.default_rng(0xC0DE)
    raw = rng.integers(0, 256, size=int(np.prod(_FADA_VOLT_SHAPE)), dtype=np.uint8)
    rv, iv = unpack_int4_split(raw, device="cpu", out_dtype=torch.float32)
    sub = raw.reshape(_FADA_VOLT_SHAPE)[:, :, CHANNELS]
    volts = fluff_int4_numpy(sub)                 # (npkt, nants, 3, 2t, 2p)
    par_ref, crs_ref = correlate_reference_numpy(volts)
    return raw, rv, iv, volts, par_ref, crs_ref


def test_fluff_numpy_matches_unpack_int4_split(full_block):
    _, rv, iv, volts, _, _ = full_block
    assert tuple(rv.shape) == _GEMM_LAYOUT_SHAPE
    for ci, c in enumerate(CHANNELS):
        # unpack layout (nchan, 2t, 2p, npkt, nants) vs fada (npkt, nants, ch, 2t, 2p)
        want = volts[:, :, ci].transpose(2, 3, 0, 1)      # -> (2t, 2p, npkt, nants)
        np.testing.assert_array_equal(rv[c].numpy(), want.real)
        np.testing.assert_array_equal(iv[c].numpy(), want.imag)
    assert np.isclose(np.abs(volts.real).max(), 8 * LEGACY_FLUFF_SCALE)


def _max_rel(got: np.ndarray, ref: np.ndarray) -> float:
    return float(np.abs(got - ref).max() / np.abs(ref).max())


def test_full_block_cross_and_parallel_vs_reference(full_block):
    _, rv, iv, _, par_ref, crs_ref = full_block
    k = SlowCorrKernel(device=torch.device("cpu"))
    rv0, iv0 = rv.clone(), iv.clone()
    par1 = k.compute_split(rv, iv)
    crs = k.compute_cross_split(rv, iv)
    par2 = k.compute_split(rv, iv)
    # inputs only read; the parallel hands are bit-identical either side
    assert torch.equal(rv, rv0) and torch.equal(iv, iv0)
    assert torch.equal(par1, par2)
    assert crs.shape == par1.shape == (4656, 384, 2)
    assert crs.dtype == torch.complex64
    crs_np = crs.numpy()[:, CHANNELS]
    par_np = par1.numpy()[:, CHANNELS]
    for p in (0, 1):
        assert _max_rel(par_np[..., p], par_ref[..., p]) < 1e-5
        assert _max_rel(crs_np[..., p], crs_ref[..., p]) < 1e-5
    # the cross hands are not just the parallel hands relabelled
    assert _max_rel(crs_np[..., 0], par_ref[..., 0]) > 0.1
    # autos: XY = conj(YX) to float32 rounding
    a, b = upper_tri_indices(96)
    auto = np.flatnonzero(a == b)
    full = crs.numpy()
    np.testing.assert_allclose(full[auto, :, 0], np.conj(full[auto, :, 1]),
                               rtol=0, atol=1e-5 * np.abs(full[auto]).max())


@gpu_required
def test_full_block_fp16_gpu_cross_vs_reference(full_block):
    raw, _, _, _, _, crs_ref = full_block
    dev = torch.device("cuda:0")
    rv, iv = unpack_int4_split(raw, device=dev, out_dtype=torch.float16)
    k = SlowCorrKernel(device=dev)
    par1 = k.compute_split(rv, iv)
    crs = k.compute_cross_split(rv, iv).cpu().numpy()[:, CHANNELS]
    par2 = k.compute_split(rv, iv)
    assert torch.equal(par1, par2)
    for p in (0, 1):
        assert _max_rel(crs[..., p], crs_ref[..., p]) < 5e-3
