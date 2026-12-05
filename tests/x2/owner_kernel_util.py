"""Shared helpers for the owner-kernel (gridkern K1-MAP) and noise-map (K4-MAP) tests.

Float64 references that do not depend on the K1 kernels/twins (which learn
``ent_weight`` in the separate K1 work item): a sparse-matrix K1 (``0.5 * sign *
sum_e w_e (v_e | conj v_e)``), the engine's irfft2 image layout, and the
full-plane KB gridding ``fftshift(Re(ifft2(G_full)))``.
"""
from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "x2" / "dsa110_antpos.npz"
PROD_OPOINT = "2x-baselines-ns4-cint4"


@functools.lru_cache(maxsize=4)
def prod_map(opoint: str = PROD_OPOINT, dec_deg: float = 15.87):
    from dsart.grid.baseline_grid import build_value_map_for_opoint
    from dsart.grid.sparsity_pattern import core_baseline_mask_from_station_numbers
    from dsart.x2.opoint import opoint_from_id

    z = np.load(FIX)
    return build_value_map_for_opoint(opoint_from_id(opoint), z["antpos_e"], z["antpos_n"],
                                      is_core_baseline_mask=core_baseline_mask_from_station_numbers(
                                          z["station"]), dec_deg=dec_deg)


def prod_inputs(kernel, *, fold: str = "auto", opoint: str = PROD_OPOINT, dec_deg: float = 15.87):
    from dsart.x2.search.valuemap import dm_inputs_from_value_map

    vm = prod_map(opoint, dec_deg)
    return vm, dm_inputs_from_value_map(vm, s_main=0.3534, s_heavy=0.0547, bits_main=8, fold=fold,
                                        owner_kernel=kernel)


def value_offsets(n_values):
    off = np.zeros(len(n_values) + 1, dtype=np.int64)
    off[1:] = np.cumsum(np.asarray(n_values, dtype=np.int64))
    return off


def k1_matrices(csr, n_values):
    """``(A_d, A_c)`` scipy CSR ``[n_act, sum n_values]``: ``uv = A_d @ z + A_c @ conj(z)``
    (float64; includes 0.5 * sign and ent_weight)."""
    import scipy.sparse as sp

    off = value_offsets(n_values)
    ne = np.diff(np.asarray(csr.cell_ptr, dtype=np.int64))
    cell = np.repeat(np.arange(csr.n_active), ne)
    col = off[np.asarray(csr.ent_stream, np.int64)] + np.asarray(csr.ent_value, np.int64)
    w = (np.ones(cell.size) if csr.ent_weight is None
         else np.asarray(csr.ent_weight, dtype=np.float64))
    w = w * 0.5 * np.asarray(csr.sign, dtype=np.float64)[cell]
    cj = np.asarray(csr.ent_conj).astype(bool)
    shape = (csr.n_active, int(off[-1]))
    A_d = sp.csr_matrix((w[~cj], (cell[~cj], col[~cj])), shape=shape)
    A_c = sp.csr_matrix((w[cj], (cell[cj], col[cj])), shape=shape)
    return A_d, A_c


def uv_reference(csr, z_flat: np.ndarray, mats=None) -> np.ndarray:
    """``z_flat [B, sum n_values]`` complex -> ``uv [B, n_act]`` complex128."""
    A_d, A_c = mats if mats is not None else k1_matrices(csr, csr.n_values)
    zt = np.asarray(z_flat).T
    return np.asarray(A_d @ zt + A_c @ np.conj(zt)).T


def image_numpy(csr, uv: np.ndarray) -> np.ndarray:
    """The engine's raw image (``fft.image_from_uv_torch`` ``mode="irfft2"`` layout,
    before the pixel multiply) in float64: ``[B, N, N]``."""
    N = csr.n_grid
    nh = N // 2 + 1
    uv = np.atleast_2d(uv)
    G = np.zeros((uv.shape[0], N, nh), dtype=np.complex128)
    G[:, np.asarray(csr.cell_pos), np.asarray(csr.cell_line)] = uv
    img = np.fft.irfft2(G, s=(N, N))
    if csr.fold == "row":
        img = np.swapaxes(img, 1, 2)
    return img


def full_plane_image(fps, z_list, N: int) -> np.ndarray:
    """Full-plane KB gridding of per-stream values ``z_list[s] [V_s]`` with footprints
    ``fps[s] = (value, row, col, w)``: ``fftshift(Re(ifft2(G_full)))`` [N, N]."""
    G = np.zeros((N, N), dtype=np.complex128)
    for (v, r, c, w), z in zip(fps, z_list):
        np.add.at(G, (r, c), w * z[v])
    return np.fft.fftshift(np.fft.ifft2(G).real)


def point_source_flat(vm, l_pix: int, m_pix: int, *, exact: bool = True) -> np.ndarray:
    """Per value (flattened over streams) the decoded visibility of a unit point source
    per (baseline, channel) that images at (row ``l_pix``, column ``m_pix``):
    ``n_v * exp(-2 pi i (U y' + W x') / N)`` at the value's EXACT (``exact``) or wire-cell
    uv position, ``(y', x') = (l - N/2, m - N/2)`` (``search2x_ref.point_source_values``
    convention; positive through the engine's mask)."""
    from dsart.grid.baseline_grid import owner_value_uv

    N = vm.n_grid
    h = N // 2
    out = []
    pos = owner_value_uv(vm) if exact else None
    for i, st in enumerate(vm.streams):
        if exact:
            u, w = pos[i]
        else:
            u = st.cell_row.astype(np.float64) - h
            w = st.cell_col.astype(np.float64) - h
        ph = -2.0 * np.pi * (u * (l_pix - h) + w * (m_pix - h)) / N
        out.append(st.n_contrib.astype(np.float64) * np.exp(1j * ph))
    return np.concatenate(out)


def value_sigma_flat(vm) -> np.ndarray:
    return np.concatenate([np.sqrt(st.n_contrib.astype(np.float64)) for st in vm.streams])
