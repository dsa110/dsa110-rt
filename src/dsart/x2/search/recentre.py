"""Re-centred re-imaging for annulus cutouts (docs/x2/gridkern/PLAN.md R6).

An annulus candidate lies OUTSIDE the imaged box (its pixel may be < 0 or
>= N). Its cutout re-images the window with every value phase-rotated to the
candidate, so the source lands on the image centre with every baseline (full
sensitivity, x 1/0.71 in S/N over the fan-beam detection):

    v'  =  P v,     P = exp(+2 pi i ((r_f - N/2) y0 + (c_f - N/2) x0) / N)

``(r_f, c_f)`` the value's EXACT grid position in cells (``value_uv``: the
``grid.baseline_grid._cells`` arithmetic without ``rint``;
``search2x_ref.value_uv_cells``), ``(y0, x0) = (l_pix, m_pix) - N/2`` on the
image's (row, col) axes. A point source at that pixel then has ``v' = |v|``.

The K1 decode is a REAL scalar per value (``code * c_v * w_v [* ent_w]``), so
the complex phasor cannot ride on it directly. K1 is linear, so with
``P = a + i b`` the re-centred half-plane grid is three runs of the SAME
kernel over the SAME codes::

    uv = K1(c_v a; every entry) + i (K1(c_v b; direct entries) - K1(c_v b; conj entries))

(a direct entry needs ``i b v``; a mirror entry ``conj(i b v) = -i b conj(v)``
-- K1 already conjugates what a mirror entry reads). The two partial CSRs
keep every cell (cells without entries of that kind are empty) so the three
outputs add cell by cell; ``ent_weight`` rides along. Everything after K1
(FFT, scale) is today's, except that the centre pixel -- the DC residual
today's mask drops -- now holds the candidate and is restored (sign +1, the
mean scale of its four neighbours).

Cost: K1 over twice the entries and two more uv buffers ([F, n, A] complex,
~65 MB each at production size) for the re-centred request only -- never a
second code ring (150-500 MB per DM); box cutouts are untouched.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Optional, Sequence

import numpy as np

__all__ = ["phasors", "split_csr", "recentred_inputs", "combine_uv", "dc_restored",
           "box_contains", "box_lo", "BOX_LO"]

#: The searched box covers pixels BOX_LO .. N - 1 - BOX_LO on both axes: the box image's
#: edge-mask pad, ``image.imager.image_mask_npad`` = ``kernel_support // 2 + 2`` = 2 at the
#: search engine's ``EngineConfig.edge_kernel_support`` = 1 (production; :func:`box_lo`
#: derives it from a config). Until 2026-12-21 this was 3 (from the npad docstring's
#: ``ceil``), so box candidates at pixel 2 or N - 3 -- searched, and seen in production
#: event CSVs -- were taken for annulus ones and re-centred. The ANNULUS keeps its own
#: exclusion box 3 .. N - 4 (``annulus.build_annulus_inputs``), so pixels 2 and N - 3 on an
#: axis are searched by both; such an annulus candidate is in the box image and gets a
#: box (un-centred) cutout.
BOX_LO = 2


def box_lo(n_grid: int = 256, edge_kernel_support: int = 1) -> int:
    """The searched box's first pixel for the box image's edge mask of gridding-kernel
    support ``edge_kernel_support`` (``image_mask_npad`` with no envelope term, as the
    search engine builds its mask)."""
    from ...image.imager import image_mask_npad
    return int(image_mask_npad(n_grid=int(n_grid), kernel_support=int(edge_kernel_support)))


def box_contains(l_pix: int, m_pix: int, n_grid: int, lo: int = BOX_LO) -> bool:
    """True when ``(l_pix, m_pix)`` lies in the searched box on both axes."""
    hi = int(n_grid) - 1 - int(lo)
    return lo <= int(l_pix) <= hi and lo <= int(m_pix) <= hi


def phasors(value_uv: Sequence[tuple], centre_pix: tuple, n_grid: int,
            n_values: Optional[int] = None) -> np.ndarray:
    """``[S, V]`` complex128 ``P`` per (stream, value); 0 for unused values
    (NaN position) and for padding beyond a stream's values."""
    N = int(n_grid)
    h = N // 2
    y0 = float(centre_pix[0]) - h
    x0 = float(centre_pix[1]) - h
    S = len(value_uv)
    V = int(n_values if n_values is not None else max(len(r) for r, _c in value_uv))
    out = np.zeros((S, V), dtype=np.complex128)
    for s, (r, c) in enumerate(value_uv):
        r = np.asarray(r, np.float64)
        c = np.asarray(c, np.float64)
        p = np.exp(2j * np.pi * ((r - h) * y0 + (c - h) * x0) / N)
        out[s, :r.size] = np.where(np.isfinite(p), p, 0.0)
    return out


def split_csr(csr) -> tuple:
    """``(direct, conj)``: the owner CSR restricted to its direct / mirror
    entries, both over EVERY cell of ``csr`` (a cell without entries of that
    kind is empty), entry order and ``ent_weight`` kept."""
    ptr = np.asarray(csr.cell_ptr, np.int64)
    cj = np.asarray(csr.ent_conj).astype(bool)
    cell_of = np.repeat(np.arange(ptr.size - 1), np.diff(ptr))
    ew = getattr(csr, "ent_weight", None)
    out = []
    for want, tag in ((False, "direct"), (True, "conj")):
        sel = np.nonzero(cj == want)[0]
        cnt = np.bincount(cell_of[sel], minlength=ptr.size - 1)
        out.append(replace(
            csr, cell_ptr=np.concatenate([[0], np.cumsum(cnt)]).astype(np.int32),
            ent_stream=np.asarray(csr.ent_stream)[sel].astype(np.int32),
            ent_value=np.asarray(csr.ent_value)[sel].astype(np.int32),
            ent_conj=np.asarray(csr.ent_conj)[sel].astype(np.int8),
            ent_weight=None if ew is None else np.asarray(ew, np.float32)[sel],
            pattern_id=f"{csr.pattern_id}+{tag}",
            owner_id=None if getattr(csr, "owner_id", None) is None
            else f"{csr.owner_id}+{tag}"))
    return tuple(out)


def recentred_inputs(c_v: np.ndarray, csr, value_uv: Sequence[tuple], centre_pix: tuple,
                     n_grid: int) -> dict:
    """Host arrays of the three K1 runs: ``c_a = c_v Re P``, ``c_b = c_v Im P``
    (float32 ``[S, V]``) and the partial CSRs ``csr_d`` / ``csr_c``."""
    c_v = np.asarray(c_v, np.float32)
    S, V = c_v.shape
    P = phasors(value_uv, centre_pix, n_grid, V)
    if P.shape[0] != S:
        raise ValueError(f"value_uv has {P.shape[0]} streams, inputs {S}")
    csr_d, csr_c = split_csr(csr)
    return dict(c_a=(c_v.astype(np.float64) * P.real).astype(np.float32),
                c_b=(c_v.astype(np.float64) * P.imag).astype(np.float32),
                csr_d=csr_d, csr_c=csr_c)


def combine_uv(uv_a, uv_d, uv_c):
    """``uv_a + i (uv_d - uv_c)`` in place on ``uv_a``: complex arrays, or
    float ``[..., 2]`` (re, im) tensors (the GPU K1 layout); numpy or torch."""
    f = getattr(uv_a, "is_complex", None)
    if (bool(f()) if callable(f) else np.iscomplexobj(uv_a)):
        uv_a += 1j * (uv_d - uv_c)
        return uv_a
    b = uv_d - uv_c
    uv_a[..., 0] -= b[..., 1]
    uv_a[..., 1] += b[..., 0]
    return uv_a


def dc_restored(mask_scaled: np.ndarray) -> np.ndarray:
    """``[N, N]`` per-pixel multiply with the centre pixel restored (today's
    mask drops it as the phase centre's DC residual; re-centred, the
    candidate is there): sign ``(-1)^(N/2 + N/2) = +1`` times the mean
    magnitude of its four neighbours (the scale / noise map is smooth)."""
    m = np.array(mask_scaled, dtype=np.float32, copy=True)
    N = m.shape[-1]
    h = N // 2
    nb = np.abs(np.array([m[h - 1, h], m[h + 1, h], m[h, h - 1], m[h, h + 1]], np.float64))
    if m[h, h] == 0:
        m[h, h] = np.float32(nb.mean())
    return m
