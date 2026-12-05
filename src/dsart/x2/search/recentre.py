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
``P = a + i b``::

    P v = a (re + i im) + b (-im + i re)

i.e. the SAME kernel over a doubled stream set: streams ``0..S-1`` carry the
codes with ``c_v * a``, streams ``S..2S-1`` the component-swapped codes
``(-im, re)`` with ``c_v * b``, every CSR entry duplicated for stream
``s + S`` (same cell, conj, weight). A mirror (conj) entry negates the
imaginary part of whatever it reads, which is exactly ``conj(P v)`` for both
halves. Everything after K1 (FFT, scale) is today's, except that the centre
pixel -- the DC residual today's mask drops -- now holds the candidate and is
restored (sign +1, the mean scale of its four neighbours).

Cost: K1 over twice the entries for the re-centred request only; box
cutouts are untouched.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Optional, Sequence

import numpy as np

__all__ = ["phasors", "doubled_csr", "recentred_inputs", "swap_codes", "dc_restored",
           "box_contains", "BOX_LO"]

#: The searched box covers pixels BOX_LO .. N - 1 - BOX_LO on both axes
#: (``image_mask_npad`` = 3 at kernel support 1; gridkern PLAN §4).
BOX_LO = 3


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


def doubled_csr(csr):
    """The owner CSR over ``2 S`` streams: each cell's entries, then the same
    entries for stream ``s + S`` (the order stays ``(stream, conj, value)``;
    ``ent_weight`` duplicated)."""
    S = int(csr.n_stream)
    ptr = np.asarray(csr.cell_ptr, np.int64)
    ne = np.diff(ptr)
    n_act = ne.size
    new_ptr = (2 * ptr).astype(np.int32)
    # entry k of cell a goes to 2*ptr[a] + k; its copy to 2*ptr[a] + ne[a] + k
    cell_of = np.repeat(np.arange(n_act), ne)
    k = np.arange(int(ptr[-1])) - ptr[cell_of]
    dst0 = 2 * ptr[cell_of] + k
    dst1 = dst0 + ne[cell_of]
    E2 = 2 * int(ptr[-1])

    def dup(a, add=0):
        a = np.asarray(a)
        out = np.empty(E2, dtype=a.dtype)
        out[dst0] = a
        out[dst1] = a + add
        return out

    ew = getattr(csr, "ent_weight", None)
    return replace(csr, n_stream=2 * S,
                   n_values=np.concatenate([csr.n_values, csr.n_values]).astype(np.int32),
                   cell_ptr=new_ptr, ent_stream=dup(csr.ent_stream, S).astype(np.int32),
                   ent_value=dup(csr.ent_value).astype(np.int32),
                   ent_conj=dup(csr.ent_conj).astype(np.int8),
                   ent_weight=None if ew is None else dup(np.asarray(ew, np.float32)),
                   pattern_id=f"{csr.pattern_id}+recentre",
                   owner_id=None if getattr(csr, "owner_id", None) is None
                   else f"{csr.owner_id}+recentre")


def recentred_inputs(c_v: np.ndarray, w_v: Optional[np.ndarray], csr, shifts: np.ndarray,
                     value_uv: Sequence[tuple], centre_pix: tuple, n_grid: int) -> dict:
    """Host arrays of the doubled K1 problem: ``c_v2 [2S, V]`` float32
    (``c_v * Re P`` then ``c_v * Im P``), ``w_v2``, ``csr2``, ``shifts2
    [F, 2S]``. The codes are doubled by :func:`swap_codes`."""
    c_v = np.asarray(c_v, np.float32)
    S, V = c_v.shape
    P = phasors(value_uv, centre_pix, n_grid, V)
    if P.shape[0] != S:
        raise ValueError(f"value_uv has {P.shape[0]} streams, inputs {S}")
    c2 = np.concatenate([(c_v.astype(np.float64) * P.real),
                         (c_v.astype(np.float64) * P.imag)]).astype(np.float32)
    w = np.ones_like(c_v) if w_v is None else np.asarray(w_v, np.float32)
    sh = np.asarray(shifts)
    return dict(c_v=c2, w_v=np.concatenate([w, w]).astype(np.float32), csr=doubled_csr(csr),
                shifts=np.concatenate([sh, sh], axis=1))


def swap_codes(codes):
    """``[S, V, R, 2]`` int8 (numpy or torch) -> ``[2S, V, R, 2]``: the codes,
    then ``(-im, re)`` (``i`` times the value). Codes are clamped to +-127
    first (K0 already zero-fills the -128 "no data" sentinel)."""
    try:
        import torch
        if isinstance(codes, torch.Tensor):
            c = codes.clamp(-127, 127)
            sw = torch.stack((-c[..., 1], c[..., 0]), dim=-1)
            return torch.cat((codes, sw), dim=0).contiguous()
    except ImportError:                                          # pragma: no cover
        pass
    c = np.clip(np.asarray(codes), -127, 127).astype(np.int8)
    sw = np.stack((-c[..., 1], c[..., 0]), axis=-1).astype(np.int8)
    return np.ascontiguousarray(np.concatenate([np.asarray(codes, np.int8), sw], axis=0))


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
