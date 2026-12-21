"""HI zoom producer (dsart.hizoom.zoom_gpu) against an independent numpy reference, on CPU at toy size."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from dsart.hizoom import constants as C
from dsart.hizoom.zoom_gpu import FsTable, HiZoom, no_table, parse_mode

NANT, NCH_TOT, CHAN_LO, NCHAN, M, NPKT, NBLK = 4, 4, 1, 2, 32, 64, 3
NBLS = NANT * (NANT + 1) // 2
NSPEC = NPKT * 2 // M
SCALE = 0.05


class _Ctl:
    def __init__(self, table: FsTable, enabled: bool = True):
        self.enabled = enabled
        self.table = table

    def start_time(self, fallback_unix):
        return (60000.0, 60000.0, "test")

    def stop(self):
        pass


def _levels(rng):
    """Integer voltage levels in GEMM layout (ch, 2t, 2p, pkt, ant), as unpack_int4_split produces (before scale)."""
    shape = (NCH_TOT, 2, 2, NPKT, NANT)
    return rng.integers(-7, 8, size=shape).astype(np.float32), rng.integers(-7, 8, size=shape).astype(np.float32)


def _table(rng):
    bwd = rng.normal(0, 0.5, size=(NBLK, NBLS))
    mid = rng.normal(0, 100.0, size=NBLS)
    autos = [a * (a + 1) // 2 + a for a in range(NANT)]
    bwd[:, autos] = 0.0                                # as in real tables: w of an auto is 0
    mid[autos] = 0.0
    return FsTable(dec_deg=16.27, dec_grid_deg=16.25, path="/x/fringestopping_table_test.npz", bw_diff_m=bwd,
                   bw_mid_m=mid, antenna_order=np.arange(1, NANT + 1))


def _reference(blocks, table: FsTable | None):
    """Independent reference: same conventions as scratch/hizoom/vdump_upchan.py + bada baseline order."""
    a_idx = np.concatenate([np.full(a + 1, a) for a in range(NANT)])
    b_idx = np.concatenate([np.arange(a + 1) for a in range(NANT)])
    ramp = np.exp(-1j * np.pi * np.arange(M) / M)
    acc = np.zeros((NBLS, NCHAN * M, 2), np.complex128)
    for k, (re, im) in enumerate(blocks):
        for c in range(NCHAN):
            L = CHAN_LO + c
            fc = C.coarse_centre_hz(CHAN_LO + c)
            for p in range(2):
                # time n = pkt*2 + t
                x = (re[L, :, p] + 1j * im[L, :, p]).transpose(1, 0, 2).reshape(NPKT * 2, NANT)   # (n, ant)
                F = np.fft.fftshift(np.fft.fft(x.reshape(NSPEC, M, NANT) * ramp[None, :, None], axis=1), axes=1)
                V = np.einsum("sja,sjb->jab", F.conj(), F)            # V[j, i, l] = sum conj(X_i) X_l
                vis = V[:, b_idx, a_idx]                               # (j, bls): conj(E_b) E_a
                if table is not None and table.bw_diff_m is not None:
                    vis = vis * np.exp(-2j * np.pi * fc * table.bw_diff_m[k] / C.C_M_S)[None, :]
                for j in range(M):
                    acc[:, c * M + (M - 1 - j), p] += vis[j]
    return acc / (len(blocks) * NSPEC)


def _run(tmp_path, blocks_levels, table, *, enabled=True, skip=None, last_ms=None, start_idx=0):
    ctl = _Ctl(table if table is not None else no_table(None, NANT), enabled)
    hz = HiZoom("cpu", control=ctl, nant=NANT, chan_lo=CHAN_LO, nchan=NCHAN, m=M, nblk_int=NBLK, npkt=NPKT,
                spool_dir=tmp_path, skip_ms=skip if skip is not None else 1e9, fada_header={"UTC_START": "x"})
    for i, (re, im) in enumerate(blocks_levels):
        rv = torch.as_tensor(re * SCALE)
        iv = torch.as_tensor(im * SCALE)
        hz.on_block(rv, iv, start_idx + i, None if last_ms is None else last_ms[i])
    hz.close()
    return hz


def _read_spool(tmp_path):
    out = []
    for j in sorted(Path(tmp_path).glob("int_*.json")):
        meta = json.loads(j.read_text())
        arr = np.load(j.with_suffix(".npy"))
        out.append((meta, arr))
    return out


def test_matches_numpy_reference(tmp_path):
    rng = np.random.default_rng(1)
    blocks = [_levels(rng) for _ in range(NBLK)]
    tab = _table(rng)
    hz = _run(tmp_path, blocks, tab)
    assert not hz.fused, hz.stats.fuse_reason
    (meta, arr), = _read_spool(tmp_path)
    assert arr.dtype == np.float16 and arr.shape == (NBLS, NCHAN * M, 2, 2)
    got = arr[..., 0].astype(np.float64) + 1j * arr[..., 1].astype(np.float64)
    ref = _reference(blocks, tab)
    scale = np.abs(ref).max()
    assert np.max(np.abs(got - ref)) / scale < 2e-3          # fp16 storage
    # autos are real, positive and ~ 32 * E|x|^2 (uniform levels -7..7: var 18.67 per component)
    autos = [a * (a + 1) // 2 + a for a in range(NANT)]
    assert np.all(np.abs(got[autos].imag) < 1e-3 * got[autos].real.max())
    assert 0.7 < got[autos].real.mean() / (M * 2 * 18.67) < 1.3
    assert meta["n_blocks"] == NBLK and meta["n_spectra"] == NBLK * NSPEC
    assert meta["fine_order"] == C.FINE_ORDER and meta["fstable"] == "fringestopping_table_test.npz"
    assert meta["mjd_start"] == 60000.0
    run = np.load(meta["run_file"])
    np.testing.assert_array_equal(run["bw_mid_m"], tab.bw_mid_m)
    np.testing.assert_array_equal(run["a_idx"], np.concatenate([np.full(a + 1, a) for a in range(NANT)]))


def test_no_table_means_no_phasor(tmp_path):
    rng = np.random.default_rng(2)
    blocks = [_levels(rng) for _ in range(NBLK)]
    _run(tmp_path, blocks, None)
    (meta, arr), = _read_spool(tmp_path)
    got = arr[..., 0].astype(np.float64) + 1j * arr[..., 1].astype(np.float64)
    ref = _reference(blocks, None)
    assert np.max(np.abs(got - ref)) / np.abs(ref).max() < 2e-3
    assert meta["fringestop"] == "none" and meta["fstable"] == ""


def test_tone_lands_on_documented_frequency(tmp_path):
    """A tone at baseband offset x_j0 must land at stored index c*32 + 31 - j0, whose fine_freq_hz is f_c + x_j0*DF."""
    j0, c = 21, 1
    nu = (j0 - (M - 1) / 2.0) / M                      # cycles per sample
    n = np.arange(NPKT * 2)
    tone = 6.0 * np.exp(2j * np.pi * nu * n)           # (n,)
    blocks = []
    for _ in range(NBLK):
        re = np.zeros((NCH_TOT, 2, 2, NPKT, NANT), np.float32)
        im = np.zeros_like(re)
        t = tone.reshape(NPKT, 2).T                     # (t, pkt), n = pkt*2 + t
        re[CHAN_LO + c, :, :, :, :] = t.real[:, None, :, None]
        im[CHAN_LO + c, :, :, :, :] = t.imag[:, None, :, None]
        blocks.append((re, im))
    _run(tmp_path, blocks, None)
    (_, arr), = _read_spool(tmp_path)
    auto0 = arr[0, :, 0, 0].astype(np.float64)
    s = int(np.argmax(auto0))
    assert s == c * M + (M - 1 - j0)
    # same convention as dsart.hizoom.constants (stored order is descending sky frequency)
    ff = C.fine_freq_hz()
    df_expected = C.coarse_centre_hz(C.CHAN_LO + c) + nu * C.DF_HZ
    assert ff[c * M + (M - 1 - j0)] == pytest.approx(df_expected)


def test_disabled_writes_nothing(tmp_path):
    rng = np.random.default_rng(3)
    _run(tmp_path, [_levels(rng) for _ in range(NBLK)], None, enabled=False)
    assert _read_spool(tmp_path) == []


def test_waits_for_boundary_and_watchdog_skips(tmp_path):
    rng = np.random.default_rng(4)
    blocks = [_levels(rng) for _ in range(2 * NBLK)]
    # start mid-integration (block 1): the first partial cycle is ignored; block 4 (k=1) is skipped by the watchdog
    last_ms = [None, None, 10.0, 10.0, 500.0, 10.0]
    hz = _run(tmp_path, blocks[1:], None, skip=100.0, last_ms=last_ms[1:], start_idx=1)
    (meta, arr), = _read_spool(tmp_path)
    assert meta["block_first"] == NBLK and meta["n_blocks"] == NBLK - 1
    assert hz.stats.n_blocks_skipped == 1
    got = arr[..., 0].astype(np.float64) + 1j * arr[..., 1].astype(np.float64)
    ref = _reference([blocks[3], blocks[5]], None)
    assert np.max(np.abs(got - ref)) / np.abs(ref).max() < 2e-3


def test_bad_input_fuses_without_raising(tmp_path):
    ctl = _Ctl(no_table(None, NANT))
    hz = HiZoom("cpu", control=ctl, nant=NANT, chan_lo=CHAN_LO, nchan=NCHAN, m=M, nblk_int=NBLK, npkt=NPKT,
                spool_dir=tmp_path, skip_ms=1e9)
    bad = torch.zeros((NCH_TOT, 2, 2, NPKT + 1, NANT))
    hz.on_block(bad, bad, 0, None)
    assert hz.fused and "on_block" in hz.stats.fuse_reason
    hz.on_block(bad, bad, 1, None)                      # still no exception
    hz.close()


@pytest.mark.parametrize("payload,expected", [
    ({"mode": "enabled"}, True), ({"mode": "ENABLED "}, True), ({"mode": "disabled"}, False),
    (None, False), ({}, False), ('{"mode": "enabled"}', True), ("garbage", False), (["enabled"], False),
])
def test_parse_mode(payload, expected):
    assert parse_mode(payload) is expected


def test_fstable_phasor_sign_matches_dsamfs():
    """dsamfs: vis /= exp(2 pi i f bw / c). Ours: vis *= exp(-2 pi i f (bw - bw_mid)/c) now, exp(-2 pi i f bw_mid/c) later."""
    f, bw, mid = 1.42e9, 0.37, -12.0
    dsamfs = 1.0 / np.exp(2j * np.pi * f * bw / C.C_M_S)
    ours = np.exp(-2j * np.pi * f * (bw - mid) / C.C_M_S) * np.exp(-2j * np.pi * f * mid / C.C_M_S)
    assert abs(dsamfs - ours) < 1e-9
    assert math.isclose(C.coarse_centre_hz(263), 1530e6 - (3328 + 263) * C.DF_HZ)
