"""tools/ops/xpol_compare.py on small synthetic UVH5-like files."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "ops" / "xpol_compare.py"
_spec = importlib.util.spec_from_file_location("xpol_compare", _TOOL)
xc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xc)

NANT, NCHAN, NT = 3, 4, 5
A1, A2 = np.triu_indices(NANT)             # (ant_1 <= ant_2), autos included
NBL = A1.size


def _write(path, vis, *, pols, t0=2461000.5, products=None, times=None):
    times = np.arange(NT) * 12.885 / 86400 + t0 if times is None else times
    with h5py.File(path, "w") as f:
        h = f.create_group("Header")
        h["time_array"] = np.repeat(times, NBL)
        h["ant_1_array"] = np.tile(A1, len(times))
        h["ant_2_array"] = np.tile(A2, len(times))
        h["polarization_array"] = np.array(pols)
        h["freq_array"] = np.linspace(1.3e9, 1.5e9, NCHAN)[None]
        e = h.create_group("extra_keywords")
        if products:
            e["dsart_xpol_products"] = products.encode()
        f.create_group("Data")["visdata"] = vis[:, None].astype(np.complex64)
    return str(path)


def _par(rng):
    v = rng.normal(size=(NT * NBL, NCHAN, 2)) + 1j * rng.normal(size=(NT * NBL, NCHAN, 2))
    auto = np.tile(A1 == A2, NT)
    v[auto] = np.abs(v[auto]) + 5.0                 # real, positive autos
    return v


def test_parallel_identical_passes_and_a_perturbation_fails(tmp_path):
    rng = np.random.default_rng(0)
    v = _par(rng)
    prod = _write(tmp_path / "p.hdf5", v, pols=[-5, -6])
    same = _write(tmp_path / "x.hdf5", v, pols=[-5, -6], products="XX,YY")
    assert xc.main(["--prod", prod, "--xpol", same]) == 0
    w = v.copy()
    w[7, 2, 1] *= 1.001
    bad = _write(tmp_path / "y.hdf5", w, pols=[-5, -6], products="XX,YY")
    assert xc.main(["--prod", prod, "--xpol", bad]) == 1


def test_parallel_aligns_on_time_overlap_and_row_order(tmp_path):
    rng = np.random.default_rng(1)
    v = _par(rng)
    prod = _write(tmp_path / "p.hdf5", v, pols=[-5, -6])
    times = np.arange(NT) * 12.885 / 86400 + 2461000.5
    # xpol file: only the last 3 integrations, rows of each time reversed
    rows = np.concatenate([np.arange(i * NBL, (i + 1) * NBL)[::-1] for i in range(2, NT)])
    with h5py.File(tmp_path / "x.hdf5", "w") as f:
        h = f.create_group("Header")
        h["time_array"] = np.repeat(times[2:], NBL)
        h["ant_1_array"] = np.tile(A1[::-1], 3)
        h["ant_2_array"] = np.tile(A2[::-1], 3)
        h["polarization_array"] = np.array([-5, -6])
        h["freq_array"] = np.linspace(1.3e9, 1.5e9, NCHAN)[None]
        h.create_group("extra_keywords")
        f.create_group("Data")["visdata"] = v[rows][:, None].astype(np.complex64)
    p, x = xc.load([prod]), xc.load([str(tmp_path / "x.hdf5")])
    ia, ib, n_t = xc.align(p, x, 1.0)
    assert n_t == 3 and len(ia) == 3 * NBL
    assert xc.main(["--prod", prod, "--xpol", str(tmp_path / "x.hdf5")]) == 0


def test_cross_mode_sanity(tmp_path):
    rng = np.random.default_rng(2)
    par = _par(rng)
    prod = _write(tmp_path / "p.hdf5", par, pols=[-5, -6])
    crs = 0.05 * (rng.normal(size=par.shape) + 1j * rng.normal(size=par.shape))
    auto = np.tile(A1 == A2, NT)
    crs[auto, :, 1] = np.conj(crs[auto, :, 0])      # XY_aa = conj(YX_aa)
    x = _write(tmp_path / "x.hdf5", crs, pols=[-7, -8], products="XY,YX")
    assert xc.main(["--prod", prod, "--xpol", x]) == 0
    crs[auto, :, 1] *= 1.5                          # break the autos
    bad = _write(tmp_path / "y.hdf5", crs, pols=[-7, -8], products="XY,YX")
    assert xc.main(["--prod", prod, "--xpol", bad]) == 1
