"""Per-value owner footprints from an owner CSR (gridkern PLAN.md K5; torch-free).

The engine image of one stream row is, at ANY (fractional) pixel ``(y, x)``
(``y' = y - N/2``, ``x' = x - N/2``)::

    img(y, x) = A(y, x) * sum_v Re( val_v * P_v(y, x) ),
    P_v(y, x) = sum_k a_vk exp(2 pi i (U_vk y' + W_vk x') / N)

with ``(U_vk, W_vk)`` the value's own full-plane cells minus ``N/2`` (a ``conj``
entry sits at the mirror of the value's cell, so its own cell is the mirror back)
and ``a_vk`` the summed effective entry weights of that own cell:

* an entry adds ``0.5 * ent_weight * val`` (or its conjugate) to its half-plane
  cell (K1: ``0.5`` times the fftshift checkerboard);
* the C2R doubles every half-plane line except the two self-mirror lines (fold
  axis coordinate ``0`` and ``N/2``), whose real part it takes -- so an entry off
  those lines carries ``ent_weight`` and an entry on them ``0.5 * ent_weight``.
  A self-mirror-line footprint cell has a direct AND a mirror entry (the
  ``build_owner_csr`` fold), so it sums back to ``ent_weight``.

Nearest (``ent_weight`` None, one cell per value): ``a = 1.0`` exactly (``1.0``,
or ``0.5 + 0.5``), one own cell per value -- today's tap tables bit for bit. KB
(PLAN K1): each value spreads over <= 2 x 2 cells at support 1.75 (<= 2 per axis
for W < 2) with separable weights ``w_u * w_v``; a footprint that straddles the
fold line has entries in both halves, with conj flags, and the rule above holds
entry by entry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

__all__ = ["Footprints", "csr_footprints"]


@dataclass
class Footprints:
    """``[S, V, M]`` own cells and weights (``M`` = max cells per value; unused
    slots have weight 0 and cell ``N/2``, i.e. ``U = W = 0``)."""

    U: np.ndarray            # [S, V, M] float64 signed row-axis frequency (cells)
    W: np.ndarray            # [S, V, M] float64 signed col-axis frequency (cells)
    a: np.ndarray            # [S, V, M] float64 effective weight (0 = unused slot)
    has: np.ndarray          # [S, V] bool: value used by the CSR
    n_grid: int

    @property
    def n_slots(self) -> int:
        return int(self.U.shape[2])

    @property
    def unit_single(self) -> bool:
        """One cell per value, weight exactly 1 (today's nearest-cell CSR)."""
        return self.n_slots == 1 and bool(np.all(self.a[..., 0][self.has] == 1.0))


def csr_footprints(csr, n_values: Optional[int] = None) -> Footprints:
    """:class:`Footprints` of an ``x2.search.csr.OwnerCsr`` (any fold, any
    ``ent_weight``). ``n_values``: the V axis (default ``max(csr.n_values)``)."""
    N = int(csr.n_grid)
    S = int(csr.n_stream)
    V = int(n_values) if n_values is not None else int(np.max(np.asarray(csr.n_values), initial=0))
    ne = np.diff(np.asarray(csr.cell_ptr, dtype=np.int64))
    cell = np.repeat(np.arange(csr.n_active), ne)
    u = np.asarray(csr.cell_u, np.int64)[cell]
    w = np.asarray(csr.cell_w, np.int64)[cell]
    cj = np.asarray(csr.ent_conj).astype(bool)
    line = w if str(getattr(csr, "fold", "col")) == "col" else u
    selfm = (line == 0) | (line == N // 2)
    ew = getattr(csr, "ent_weight", None)
    f = np.ones(u.shape[0]) if ew is None else np.asarray(ew, np.float64).reshape(-1)
    if f.shape[0] != u.shape[0]:
        raise ValueError(f"owner CSR: {f.shape[0]} entry weights for {u.shape[0]} entries")
    f = np.where(selfm, 0.5 * f, f)
    uo = np.where(cj, (N - u) % N, u)                    # the value's own full-plane cell
    wo = np.where(cj, (N - w) % N, w)
    s = np.asarray(csr.ent_stream, np.int64)
    v = np.asarray(csr.ent_value, np.int64)
    if s.size and (s.max() >= S or v.max() >= V or s.min() < 0 or v.min() < 0):
        raise ValueError("owner CSR: entry (stream, value) outside [S, V]")
    key = ((s * V + v) * N + uo) * N + wo
    uk, inv = np.unique(key, return_inverse=True)
    asum = np.bincount(inv, weights=f, minlength=uk.size)
    sv = uk // (N * N)
    cu = (uk // N) % N
    cw = uk % N
    # slot = rank of the own cell within its (stream, value) group (keys are sorted)
    first = np.ones(uk.size, dtype=bool)
    first[1:] = sv[1:] != sv[:-1]
    start = np.maximum.accumulate(np.where(first, np.arange(uk.size), 0))
    slot = np.arange(uk.size) - start
    M = int(slot.max(initial=-1)) + 1 if uk.size else 1
    M = max(M, 1)
    U = np.zeros((S * V, M))
    W = np.zeros((S * V, M))
    a = np.zeros((S * V, M))
    U[sv, slot] = cu - N // 2
    W[sv, slot] = cw - N // 2
    a[sv, slot] = asum
    has = np.zeros(S * V, dtype=bool)
    has[sv] = True
    return Footprints(U=U.reshape(S, V, M), W=W.reshape(S, V, M), a=a.reshape(S, V, M),
                      has=has.reshape(S, V), n_grid=N)
