"""Point-source S/N of the owner chain vs the gridding study (gridkern/PLAN.md K10).

The CPU chain: per value the decoded visibility of a unit point source at its EXACT
uv position (n_v per value, per-component noise sqrt(n_v)), K1 reference with the
owner CSR (incl. ``ent_weight``), the engine's irfft2 layout, the engine's pixel
multiply (mask x image_scale x noise-flattening map). The image value at the source
pixel is then its S/N (noise is unit at every pixel, test_noise_map.py), and
``rho = S/N / sqrt(sum n)`` is the fraction of a perfect (direct-DFT) image.

Compared at centre / half-way / edge / corner with ``docs/x2/gridkern/study3.rho_sb``
(per-baseline histogram model, design positions; the default fixed-shape "int"
normalisation is the study's kernel up to a constant) and with the same model for the
per-value "sum" normalisation. Both
within 1 %; the exact per-value model (this map's own uv) within 1e-6.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dsart.x2.search.engine import EngineConfig, OwnerEngine
from dsart.x2.search.owner_kernel import NEAREST, kb_footprints, parse_owner_kernel

from .owner_kernel_util import (image_numpy, k1_matrices, point_source_flat, prod_inputs)

GK = Path(__file__).resolve().parents[2] / "docs" / "x2" / "gridkern"

#: (label, image row offset y', image column offset x') -- study3 index (p_u = x', p_v = y')
POSITIONS = [("centre", 0, 0), ("half l", 0, 62), ("half m", 62, 0), ("edge l", 0, 124),
             ("edge m", 124, 0), ("corner", 124, 124)]


@pytest.fixture(scope="module")
def study():
    sys.path.insert(0, str(GK))
    import study as S  # noqa: F401
    import study3 as B
    return S, B


def _rho_norm(S, B, ku, kv):
    """study3.rho_sb with each value's per-axis weights normalised to sum 1."""
    def A_norm(f, x, kernel, W):
        f = np.asarray(f, float)[:, None]
        x = np.asarray(x, float)[None, :]
        out, tot = 0, 0
        for t in range(-int(np.ceil(W / 2)) - 1, int(np.ceil(W / 2)) + 2):
            d = t - f
            w = kernel(d) * (np.abs(d) < W / 2)
            out = out + w * np.exp(2j * np.pi * d * x)
            tot = tot + w
        return out / tot
    u, v = B.uv_sb(1, 1)
    fu, fv = u - np.floor(u), v - np.floor(v)
    H, _, _ = np.histogram2d(fu, fv, bins=S.NB, range=[[0, 1], [0, 1]])
    x = S.p / S.N_IMG
    Au = A_norm(S.FB, x, S.kb(ku[0], ku[1]), ku[1])
    Av = A_norm(S.FB, x, S.kb(kv[0], kv[1]), kv[1])
    num = np.einsum("ix,ij,jy->xy", Au, H, Av)
    den = np.einsum("ix,ij,jy->xy", np.abs(Au) ** 2, H, np.abs(Av) ** 2)
    return num.real / np.sqrt(H.sum() * den)


def _study_rho(S, B, kernel):
    if kernel.is_nearest:
        return B.rho_sb(1, 1, None, None)
    bu, bv = kernel.betas()
    ku, kv = (bu, kernel.wu), (bv, kernel.wv)
    return B.rho_sb(1, 1, ku, kv) if kernel.norm == "int" else _rho_norm(S, B, ku, kv)


def _chain_rho(vm, inp, positions):
    # the engine's pixel multiply without the edge mask's zeros (it drops the DC pixel
    # (128, 128), the study's "centre"): its sign is the (-1)^(y+x) checkerboard
    mask = _mask()
    chk = np.where((np.add.outer(np.arange(256), np.arange(256)) & 1) == 1, -1.0, 1.0)
    assert np.array_equal(mask[mask != 0], chk[mask != 0])
    mult = chk * OwnerEngine._image_scale(SimpleNamespace(cfg=EngineConfig()), inp)
    mats = k1_matrices(inp.csr, vm.n_values)
    ntot = float(sum(int(st.n_contrib.sum()) for st in vm.streams))
    out = {}
    for lab, yo, xo in positions:
        l_pix, m_pix = 128 + yo, 128 + xo
        z = point_source_flat(vm, l_pix, m_pix)[None, :]
        uv = (mats[0] @ z.T + mats[1] @ np.conj(z.T)).T
        img = image_numpy(inp.csr, uv)[0] * mult
        if lab in ("centre", "half l", "half m"):
            assert np.unravel_index(np.argmax(img), img.shape) == (l_pix, m_pix)
        out[lab] = float(img[l_pix, m_pix]) / np.sqrt(ntot)
    return out


def _mask():
    from dsart.image.imager import compute_edge_mask
    return compute_edge_mask(n_grid=256, kernel_support=1, dtype=np.float64)


def _exact_rho(vm, kernel, yo, xo):
    """rho from this map's own exact uv: Re sum n A / sqrt(sum n * sum n |A|^2)."""
    from dsart.grid.baseline_grid import owner_value_uv
    N = 256
    num = den = ntot = 0.0
    if kernel.is_nearest:
        for (ru, cu), st in zip(owner_value_uv(vm), vm.streams):
            n = st.n_contrib.astype(np.float64)
            d = (np.rint(ru) - ru) * yo + (np.rint(cu) - cu) * xo
            num += float(np.sum(n * np.cos(2 * np.pi * d / N)))
            den += float(np.sum(n))
            ntot += float(np.sum(n))
        return num / np.sqrt(ntot * den)
    for (v, r, c, w), (ru, cu), st in zip(kb_footprints(vm, kernel), owner_value_uv(vm), vm.streams):
        n = st.n_contrib.astype(np.float64)
        w32 = w.astype(np.float32).astype(np.float64)
        ph = w32 * np.exp(2j * np.pi * ((r - 128 - ru[v]) * yo + (c - 128 - cu[v]) * xo) / N)
        A = np.bincount(v, ph.real, st.n_values) + 1j * np.bincount(v, ph.imag, st.n_values)
        num += float(np.sum(n * A.real))
        den += float(np.sum(n * np.abs(A) ** 2))
        ntot += float(np.sum(n))
    return num / np.sqrt(ntot * den)


KERNELS = [NEAREST, parse_owner_kernel("kb", "1.5,1.5"), parse_owner_kernel("kb", "1.75,1.75"),
           parse_owner_kernel("kb", "1.5,1.5", norm="sum"),
           parse_owner_kernel("kb", "1.75,1.75", norm="sum")]


@pytest.mark.parametrize("kernel", KERNELS, ids=lambda k: k.label())
def test_point_source_snr_vs_study(study, kernel):
    S, B = study
    vm, inp = prod_inputs(kernel)
    got = _chain_rho(vm, inp, POSITIONS)
    rr = _study_rho(S, B, kernel)
    c = len(S.p) // 2
    idx = {0: c, 62: c + 31, 124: len(S.p) - 1}
    lines = []
    for lab, yo, xo in POSITIONS:
        want = float(rr[idx[xo], idx[yo]])              # study axis 0 = u-conjugate = column
        ex = _exact_rho(vm, kernel, yo, xo)
        lines.append(f"{lab}: chain {got[lab]:.4f} exact {ex:.4f} study {want:.4f}")
        assert got[lab] == pytest.approx(ex, rel=1e-6, abs=1e-6), lab
        assert got[lab] == pytest.approx(want, rel=0.01), "; ".join(lines)
    print(kernel.label(), " | ".join(lines))


def test_kb_gain_over_nearest_at_edges(study):
    """README: KB 1.5 (study kernel) edges x1.08-1.10, corners x1.2, centre -1.8 %."""
    vm0, inp0 = prod_inputs(NEAREST)
    base = _chain_rho(vm0, inp0, POSITIONS)
    vm, inp = prod_inputs(parse_owner_kernel("kb", "1.5,1.5"))
    kb = _chain_rho(vm, inp, POSITIONS)
    g = {k: kb[k] / base[k] for k in base}
    assert g["centre"] == pytest.approx(0.982, abs=0.006)
    assert 1.06 <= g["edge l"] <= 1.11 and 1.05 <= g["edge m"] <= 1.10
    assert 1.15 <= g["corner"] <= 1.25
