"""HI zoom: the PFB correction matrix K = B inv(A) (dsart.hizoom.pfb) and the frequency convention (constants)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from dsart.hizoom import constants as C  # noqa: E402
from dsart.hizoom import pfb  # noqa: E402

SCRATCH_MODEL = Path("/home/ubuntu/vikram/dev/scratch/hizoom/pfb_model.py")

#: K = B inv(A) of scratch/hizoom/pfb_model.py (32 coarse x 32 fine, 4-tap Hamming, n_chan 512), 2026-12-21
REF = {(0, 0): 114.21130670868074, (15, 15): 32.010715322117974, (16, 16): 32.010739383558594,
       (512, 512): 114.45910787690538, (511, 512): 8.60104198703301, (0, 32): -87.75608811649757,
       (16, 48): -0.00026748345158599196}
REF_TRACE = 50229.600454425265
REF_ROWSUM = {0: 63.52788485, 100: 49.03868313, 1023: 63.52788485}


@pytest.fixture(scope="module")
def K(tmp_path_factory):
    return pfb.correction_matrix(cache_dir=tmp_path_factory.mktemp("kcache"))


def test_K_shape_and_reference_numbers(K):
    assert K.shape == (1024, 1024) and K.dtype == np.float64
    for (i, j), v in REF.items():
        assert K[i, j] == pytest.approx(v, rel=1e-9, abs=1e-12), (i, j)
    assert np.trace(K) == pytest.approx(REF_TRACE, rel=1e-10)
    rs = K.sum(1)
    for i, v in REF_ROWSUM.items():
        assert rs[i] == pytest.approx(v, rel=1e-8)


@pytest.mark.skipif(not SCRATCH_MODEL.exists(), reason="scratch model only on h23")
def test_K_equals_scratch_model(K):
    spec = importlib.util.spec_from_file_location("hizoom_pfb_model_scratch", SCRATCH_MODEL)
    pm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pm)
    K0 = pm.nopfb_matrix(32) @ np.linalg.inv(pm.full_matrix(32, 32, True, 4, "hamming"))
    assert np.array_equal(K, K0)


def test_flat_sky_is_flat_after_K(K):
    # the model response is integrated directly (expected_spectrum, 4x finer grid than A): independent of A's grid
    _, P = pfb.expected_spectrum(lambda X: np.ones_like(X), 32, oversamp=64)
    assert P.min() < 0.6 * P.max()                         # raw: ~5 dB scalloping at the coarse edges
    out = K @ P
    assert np.abs(out[64:-64] - 1.0).max() < 1e-6
    assert np.abs(out - 1.0).max() < 1e-6                   # replicate edges: even the end channels


def test_K_is_persymmetric(K):
    # symmetric window + half-bin grid: reversing the axis (stored <-> sky order) leaves K unchanged
    assert np.allclose(K, K[::-1, ::-1], rtol=0, atol=1e-8 * np.abs(K).max())


def test_cache_roundtrip(tmp_path):
    K1 = pfb.correction_matrix(nchan=4, cache_dir=tmp_path)
    files = list(tmp_path.glob("hizoom_K_*.npy"))
    assert len(files) == 1
    K2 = pfb.correction_matrix(nchan=4, cache_dir=tmp_path)
    assert np.array_equal(K1, K2)
    files[0].write_bytes(b"garbage")                       # corrupt cache is recomputed, not trusted
    assert np.array_equal(pfb.correction_matrix(nchan=4, cache_dir=tmp_path), K1)


def _simulate_white(n_chan, n_spec, M=32, taps=4, win="hamming", seed=0):
    """Vectorised version of the scratch model's simulate_pfb for a white sky."""
    rng = np.random.default_rng(seed)
    h = pfb.prototype(n_chan, taps, win) * n_chan
    nsamp = n_spec * M + taps - 1
    s = (rng.standard_normal(nsamp * n_chan) + 1j * rng.standard_normal(nsamp * n_chan)) / np.sqrt(2)
    frames = s.reshape(nsamp, n_chan)
    hw = h.reshape(taps, n_chan)
    nout = nsamp - taps + 1
    acc = np.zeros((nout, n_chan), complex)
    for t in range(taps):
        acc += frames[t:t + nout] * hw[t]
    blk = np.fft.fft(acc, axis=1)[: n_spec * M].reshape(n_spec, M, n_chan)
    blk = blk * np.exp(-1j * np.pi * np.arange(M) / M)[None, :, None]
    P = (np.abs(np.fft.fftshift(np.fft.fft(blk, axis=1), axes=1)) ** 2).mean(0)
    order = np.argsort(np.fft.fftfreq(n_chan) * n_chan)
    return np.concatenate([P[:, c] for c in order])


def test_corrected_noise_gain_edge_vs_centre():
    """Study (results_noise.json, pfbonly): corrected noise ~2.3x radiometer at the outermost fine bins, ~1.0 in the
    centre. Cheap MC (32-channel PFB, 4 x 2000 spectra), loose bounds for the small sample."""
    nch, ns = 32, 2000
    K = pfb.compute_correction_matrix(nch, n_proto=nch)
    flat = pfb.full_matrix(nch, n_chan=nch).sum(1)
    res = []
    for seed in range(4):
        Pw = _simulate_white(nch, ns, seed=seed)
        Pw = Pw / (Pw.mean() / flat.mean())
        res.append((K @ Pw).reshape(nch, 32)[4:-4])
    v = np.concatenate(res)
    g = v.std(0) * np.sqrt(ns)
    assert abs(v.mean() - 1.0) < 0.01
    assert 0.9 < g[8:24].mean() < 1.1
    assert 1.6 < g[[0, 31]].mean() < 3.0
    assert g[[0, 31]].mean() > 1.5 * g[8:24].mean()


def test_fine_freq_convention():
    f = C.fine_freq_hz()
    assert f.shape == (1024,)
    d = np.diff(f)
    assert np.allclose(d, -C.DF_HZ / 32, rtol=0, atol=1e-6)     # contiguous, descending
    assert f[0] == pytest.approx(1530e6 - (3328 + 248) * C.DF_HZ + 15.5 / 32 * C.DF_HZ, abs=1e-6)
    assert f[-1] == pytest.approx(1530e6 - (3328 + 279) * C.DF_HZ - 15.5 / 32 * C.DF_HZ, abs=1e-6)
    # stored s = (L-248)*32 + (31-j)
    L, j = 263, 7
    assert f[C.stored_index(L, j)] == pytest.approx(C.coarse_centre_hz(L) + (j - 15.5) / 32 * C.DF_HZ)
    # HI at local channel 263.18; velocity range about -101..+105 km/s
    s = int(np.argmin(np.abs(f - C.F_HI_HZ)))
    assert s // 32 + 248 == 263
    v = C.radio_velocity_kms(f)
    assert -103 < v[0] < -99 and 103 < v[-1] < 107


def test_baseline_order():
    ant1, ant2 = C.baseline_antennas()
    assert ant1.shape == (C.NBLS,)
    assert np.all(ant1 <= ant2)
    a, b = 37, 12
    assert ant1[C.bls_index(a, b)] == b and ant2[C.bls_index(a, b)] == a
    au = C.auto_bls()
    assert np.all(ant1[au] == ant2[au]) and np.all(np.diff(au) > 0)
