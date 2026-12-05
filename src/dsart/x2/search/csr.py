"""Owner-side cell CSR for the K1 combine (SPEC §3 owner form).

The combine writes, for every ACTIVE half-plane cell ``(u, w)``
(``w in [0, N/2]``, today's irfft2 layout, ``lin = u * N + w``), the
Hermitian fold of the gridded sum

    G_h[u, w] = 0.5 * sum_e  (v_e  or  conj(v_e))       (fixed entry order)

times today's fftshift checkerboard ``(-1)^(u+w)``. An entry ``e`` is
``(stream, value, conj)``, ordered ``(stream, conj, value)`` (SPEC §3); a value sitting at full-plane cell ``(u, w)``
contributes directly to half-cell ``(u, w)`` when ``w <= N/2`` and as
``conj`` to the mirror half-cell ``((N-u) % N, (N-w) % N)`` when that
mirror's column is ``<= N/2`` -- exactly the ``k`` / ``km`` pair
``tiled_combine_cuda.build_sparse_cell_csr`` builds from the inverse LUT.
Static per-value scales (row-rule step, ``sqrt(n)``, ``sqrt(mult)``) are
NOT here: they live in the per-value decode constant (``codec``), so K1 is
pure fp32 adds in a fixed order and its numpy twin is bit-exact.

The Hermitian half axis is selectable (``fold``): ``"col"`` is today's
irfft2 layout (``w <= N/2``), ``"row"`` folds along rows (``u <= N/2``).
Active cells are ordered line-major (line = the half-axis coordinate), so
K2 reads a line's cells contiguously; :attr:`OwnerCsr.fft_lines` lists the
lines holding a cell off position 0 along the full axis (they need a K2
FFT) and :attr:`OwnerCsr.const_lines` the lines whose only cell is at
position 0 (its IFFT is that value everywhere -- an exact constant for
K3a). With today's DC-at-centre grid the DSA-110 core spans 112 half
columns but 57 half rows: 2x folds along rows (:func:`choose_fold`).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

__all__ = [
    "OwnerCsr",
    "csr_from_owner",
    "csr_from_value_cells",
    "csr_from_entries",
    "csr_drop_small_weights",
    "synthetic_kb_entries",
    "choose_fold",
    "csr_from_lut_1x",
    "csr_matches_v4",
    "expected_image_sigma",
]


@dataclass(frozen=True)
class OwnerCsr:
    """Static owner CSR (build once per pattern / declination).

    Attributes:
        n_grid: image side N.
        n_stream: streams (chgroup x sub-band).
        n_values: ``[n_stream]`` values per stream.
        cell_u, cell_w: ``[n_act]`` int32 half-plane cell coordinates.
        cell_ptr: ``[n_act + 1]`` int32 into the entry arrays.
        ent_stream, ent_value: ``[n_ent]`` int32.
        ent_conj: ``[n_ent]`` int8 (1 = conjugate the value).
        pattern_id: 16-hex id over every input.
        ent_weight: ``[n_ent]`` float32 per-entry owner-kernel weight (KB
            ``w_u * w_v``), or None = 1 for every entry (nearest cell: today's
            CSR, bit-identical). The per-value ``w_v`` (f32 sqrt(n)) and the
            codec constants stay in ``DmInputs``; this is ONLY the kernel
            product (plan gridkern/PLAN.md K2).
        owner_id: owner-side id (wire pattern_id + owner kernel), None for
            nearest (= ``pattern_id``).
    """

    n_grid: int
    n_stream: int
    n_values: np.ndarray
    cell_u: np.ndarray
    cell_w: np.ndarray
    cell_ptr: np.ndarray
    ent_stream: np.ndarray
    ent_value: np.ndarray
    ent_conj: np.ndarray
    pattern_id: str
    fold: str = "col"
    ent_weight: Optional[np.ndarray] = None
    owner_id: Optional[str] = None

    @property
    def n_half(self) -> int:
        return self.n_grid // 2 + 1

    @property
    def n_active(self) -> int:
        return int(self.cell_u.shape[0])

    @property
    def n_entries(self) -> int:
        return int(self.ent_stream.shape[0])

    @property
    def max_entries(self) -> int:
        return int(np.diff(self.cell_ptr).max(initial=0))

    @property
    def sign(self) -> np.ndarray:
        """``[n_act]`` float32 fftshift checkerboard ``(-1)^(u+w)``."""
        return np.where(((self.cell_u + self.cell_w) & 1) == 1, -1.0, 1.0).astype(np.float32)

    @property
    def cell_line(self) -> np.ndarray:
        """Half-axis coordinate of each cell (col fold: w; row fold: u)."""
        return self.cell_w if self.fold == "col" else self.cell_u

    @property
    def cell_pos(self) -> np.ndarray:
        """Full-axis coordinate (col fold: u; row fold: w) -- the K2 FFT axis."""
        return self.cell_u if self.fold == "col" else self.cell_w

    @property
    def fft_lines(self) -> np.ndarray:
        """Half-axis lines holding at least one cell off position 0 (K2)."""
        return np.unique(self.cell_line[self.cell_pos != 0]).astype(np.int32)

    @property
    def const_lines(self) -> np.ndarray:
        """Lines whose ONLY cell is at position 0 (exact constants in K3a)."""
        lines = np.unique(self.cell_line[self.cell_pos == 0])
        return np.setdiff1d(lines, self.fft_lines).astype(np.int32)

    def line_ptr(self, lines: np.ndarray) -> np.ndarray:
        """``[len(lines) + 1]`` offsets of each line's cells in the active
        order (cells are sorted line-major)."""
        cl = self.cell_line
        if np.any(np.diff(cl) < 0):
            raise AssertionError("cells not line-sorted")
        lo = np.searchsorted(cl, lines, side="left")
        hi = np.searchsorted(cl, lines, side="right")
        return np.concatenate([lo, hi[-1:]]).astype(np.int32) if len(lines) else np.zeros(1, np.int32)

    def summary(self) -> dict:
        ne = np.diff(self.cell_ptr)
        return dict(n_grid=self.n_grid, n_stream=self.n_stream, n_active=self.n_active,
                    n_entries=self.n_entries, max_entries=int(ne.max(initial=0)),
                    mean_entries=float(ne.mean()) if ne.size else 0.0,
                    fold=self.fold, n_fft_lines=int(self.fft_lines.size),
                    n_const_lines=int(self.const_lines.size),
                    fft_line_range=(int(self.fft_lines.min(initial=-1)),
                                    int(self.fft_lines.max(initial=-1))),
                    pattern_id=self.pattern_id, weighted=self.ent_weight is not None,
                    owner_id=self.owner_id)


def _pid(*parts) -> str:
    h = hashlib.blake2b(digest_size=8)
    for p in parts:
        h.update(np.ascontiguousarray(p).tobytes() if isinstance(p, np.ndarray) else repr(p).encode())
    return h.hexdigest()


def _half_lines(value_cells, N: int, fold: str) -> int:
    u_all, w_all = [], []
    for cells in value_cells:
        c = np.asarray(cells, dtype=np.int64)
        c = c[c >= 0]
        u_all.append(c // N)
        w_all.append(c % N)
    u = np.concatenate(u_all)
    w = np.concatenate(w_all)
    if fold == "row":
        a, b = u, w
    else:
        a, b = w, u
    a_half = np.where(a <= N // 2, a, (N - a) % N)
    b_half = np.where(a <= N // 2, b, (N - b) % N)
    return int(np.unique(a_half[b_half != 0]).size)


def choose_fold(value_cells: Sequence[np.ndarray], n_grid: int) -> str:
    """The Hermitian half axis that minimises the K2 line count. With
    today's DC-at-centre grid the DSA-110 core occupies 112 half-plane
    columns but only 57 half-plane rows, so 2x folds along rows."""
    return "row" if _half_lines(value_cells, n_grid, "row") < \
        _half_lines(value_cells, n_grid, "col") else "col"


def csr_from_value_cells(value_cells: Sequence[np.ndarray], *, n_grid: int,
                         extra_id: Optional[str] = None, fold: str = "col") -> OwnerCsr:
    """Build the owner CSR from per-stream full-plane cell maps.

    Args:
        value_cells: per stream ``s``, an int array ``[n_values_s]`` of the
            full-plane linear cell ``u * N + w`` each value is gridded at
            (``-1`` = value unused). Several values may share a cell
            (per-baseline formats, many-to-one).
        n_grid: N (even).

    Entry order inside a cell: ``(stream, conj, value)`` ascending -- the
    frozen SPEC §3 owner order (for 1x: v4's stream-ascending order).

    ``fold`` picks the Hermitian half axis: ``"col"`` (today's irfft2
    layout, ``w <= N/2``; required for the 1x bit-exactness with v4),
    ``"row"`` (``u <= N/2``) or ``"auto"`` (:func:`choose_fold`). Both give
    the same image ``Re(ifft2(G_full))``.
    """
    N = int(n_grid)
    if N % 2:
        raise ValueError("n_grid must be even")
    if fold == "auto":
        fold = choose_fold(value_cells, N)
    if fold not in ("col", "row"):
        raise ValueError(f"fold={fold!r}")
    us, ws, ss, vs, cs = [], [], [], [], []
    n_values = np.array([len(v) for v in value_cells], dtype=np.int32)
    for s, cells in enumerate(value_cells):
        cells = np.asarray(cells, dtype=np.int64)
        vidx = np.nonzero(cells >= 0)[0]
        if vidx.size == 0:
            continue
        lin = cells[vidx]
        if lin.max() >= N * N:
            raise ValueError(f"stream {s}: cell index {int(lin.max())} >= N^2")
        u = lin // N
        w = lin % N
        mu = (N - u) % N
        mw = (N - w) % N
        if fold == "col":
            d = w <= N // 2                             # direct into (u, w)
            m = mw <= N // 2                            # conj into the mirror
        else:
            d = u <= N // 2
            m = mu <= N // 2
        us.append(u[d]); ws.append(w[d]); ss.append(np.full(int(d.sum()), s)); vs.append(vidx[d])
        cs.append(np.zeros(int(d.sum()), dtype=np.int8))
        us.append(mu[m]); ws.append(mw[m]); ss.append(np.full(int(m.sum()), s)); vs.append(vidx[m])
        cs.append(np.ones(int(m.sum()), dtype=np.int8))
    if not us:
        raise ValueError("no active values")
    u = np.concatenate(us).astype(np.int64)
    w = np.concatenate(ws).astype(np.int64)
    s = np.concatenate(ss).astype(np.int64)
    v = np.concatenate(vs).astype(np.int64)
    c = np.concatenate(cs).astype(np.int64)
    line, pos = (w, u) if fold == "col" else (u, w)
    order = np.lexsort((v, c, s, pos, line))           # line-major cells; entries (stream, conj, value)
    u, w, s, v, c = u[order], w[order], s[order], v[order], c[order]
    line, pos = (w, u) if fold == "col" else (u, w)
    key = line * N + pos                                # unique per cell
    starts = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1])
    cell_ptr = np.concatenate([starts, [key.size]]).astype(np.int32)
    return OwnerCsr(
        n_grid=N, n_stream=len(value_cells), n_values=n_values,
        cell_u=u[starts].astype(np.int32), cell_w=w[starts].astype(np.int32),
        cell_ptr=cell_ptr, ent_stream=s.astype(np.int32), ent_value=v.astype(np.int32),
        ent_conj=c.astype(np.int8),
        pattern_id=_pid(N, fold, *[np.asarray(x, dtype=np.int64) for x in value_cells],
                        extra_id or ""),
        fold=fold,
    )


def csr_from_entries(stream, value, cell, weight=None, *, n_values, n_grid: int,
                     fold: str = "col", extra_id: Optional[str] = None) -> OwnerCsr:
    """Multi-cell (owner-kernel) form of :func:`csr_from_value_cells`.

    One record per (stream, value, full-plane cell): ``stream``, ``value``,
    ``cell`` (``u * N + w``, the same full-plane convention as
    ``csr_from_value_cells``) int arrays of one length, and ``weight`` the
    record's kernel weight (KB ``w_u * w_v``; None = unweighted, giving
    ``ent_weight=None``). Each record is folded exactly like a single-cell
    value: directly into ``(u, w)`` when that is in the half plane, and as a
    ``conj`` entry into the mirror cell when the mirror is -- so a footprint
    straddling the fold line puts entries in both halves (a value can then
    carry a direct and a conj entry in the same half cell: distinct entries).
    Entry order inside a cell is the frozen ``(stream, conj, value)``;
    ``ent_weight`` follows the entries. With one record per value and no
    weights this is ``csr_from_value_cells`` array for array (tested).

    ``n_values``: ``[n_stream]`` values per stream (the code ring's ``V``
    bound per stream; ``len(n_values)`` streams). A repeated ``(stream,
    value, cell)`` record is an error.
    """
    N = int(n_grid)
    if N % 2:
        raise ValueError("n_grid must be even")
    if fold not in ("col", "row"):
        raise ValueError(f"fold={fold!r}")
    st = np.asarray(stream, dtype=np.int64).ravel()
    va = np.asarray(value, dtype=np.int64).ravel()
    ce = np.asarray(cell, dtype=np.int64).ravel()
    if not (st.size == va.size == ce.size):
        raise ValueError("stream / value / cell lengths differ")
    wt = None if weight is None else np.asarray(weight, dtype=np.float32).ravel()
    if wt is not None and wt.size != st.size:
        raise ValueError("weight length differs")
    n_values = np.asarray(n_values, dtype=np.int32)
    if st.size == 0:
        raise ValueError("no active values")
    if ce.min() < 0 or ce.max() >= N * N:
        raise ValueError("cell index outside [0, N^2)")
    if st.min() < 0 or st.max() >= n_values.size or np.any(va < 0) \
            or np.any(va >= n_values[st]):
        raise ValueError("stream / value outside n_values")
    u = ce // N
    w = ce % N
    mu = (N - u) % N
    mw = (N - w) % N
    if fold == "col":
        d = w <= N // 2
        m = mw <= N // 2
    else:
        d = u <= N // 2
        m = mu <= N // 2
    u = np.concatenate([u[d], mu[m]])
    w = np.concatenate([w[d], mw[m]])
    s = np.concatenate([st[d], st[m]])
    v = np.concatenate([va[d], va[m]])
    c = np.concatenate([np.zeros(int(d.sum()), np.int64), np.ones(int(m.sum()), np.int64)])
    ew = None if wt is None else np.concatenate([wt[d], wt[m]])
    line, pos = (w, u) if fold == "col" else (u, w)
    order = np.lexsort((v, c, s, pos, line))
    u, w, s, v, c = u[order], w[order], s[order], v[order], c[order]
    if ew is not None:
        ew = ew[order]
    line, pos = (w, u) if fold == "col" else (u, w)
    key = line * N + pos
    dup = (np.diff(key) == 0) & (np.diff(s) == 0) & (np.diff(c) == 0) & (np.diff(v) == 0)
    if np.any(dup):
        raise ValueError("repeated (stream, value, cell) record")
    starts = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1])
    cell_ptr = np.concatenate([starts, [key.size]]).astype(np.int32)
    return OwnerCsr(
        n_grid=N, n_stream=int(n_values.size), n_values=n_values,
        cell_u=u[starts].astype(np.int32), cell_w=w[starts].astype(np.int32),
        cell_ptr=cell_ptr, ent_stream=s.astype(np.int32), ent_value=v.astype(np.int32),
        ent_conj=c.astype(np.int8),
        pattern_id=_pid(N, fold, st, va, ce, wt if wt is not None else "", extra_id or ""),
        fold=fold, ent_weight=ew,
    )


def csr_drop_small_weights(csr: OwnerCsr, eps: float) -> tuple:
    """K3b option: drop the KB tail entries with ``ent_weight < eps``.

    Returns ``(csr', info)``: cells left with no entry leave the active set
    (the FFT plan must be rebuilt from ``csr'``); the remaining entries keep
    their order and weights (NO renormalisation -- the rate / noise check is
    the MAP item's). ``info``: entries / cells dropped and the dropped
    fractions of ``sum w`` (signal) and ``sum w^2`` (noise power). A CSR
    without weights is returned unchanged."""
    if csr.ent_weight is None or eps <= 0:
        return csr, dict(eps=float(eps), n_dropped=0, n_cells_dropped=0, frac_w=0.0,
                         frac_w2=0.0)
    ew = np.asarray(csr.ent_weight, dtype=np.float32)
    keep = ew >= np.float32(eps)
    ptr = csr.cell_ptr.astype(np.int64)
    cell_of = np.repeat(np.arange(csr.n_active), np.diff(ptr))
    n_keep = np.bincount(cell_of[keep], minlength=csr.n_active)
    live = n_keep > 0
    new_ptr = np.concatenate([[0], np.cumsum(n_keep[live])]).astype(np.int32)
    w64 = ew.astype(np.float64)
    info = dict(eps=float(eps), n_dropped=int((~keep).sum()),
                n_cells_dropped=int((~live).sum()),
                frac_w=float(w64[~keep].sum() / max(w64.sum(), 1e-300)),
                frac_w2=float((w64[~keep] ** 2).sum() / max((w64 ** 2).sum(), 1e-300)))
    out = OwnerCsr(
        n_grid=csr.n_grid, n_stream=csr.n_stream, n_values=csr.n_values,
        cell_u=csr.cell_u[live], cell_w=csr.cell_w[live], cell_ptr=new_ptr,
        ent_stream=csr.ent_stream[keep], ent_value=csr.ent_value[keep],
        ent_conj=csr.ent_conj[keep], pattern_id=_pid(csr.pattern_id, "drop", float(eps)),
        fold=csr.fold, ent_weight=ew[keep],
        owner_id=None if csr.owner_id is None else _pid(csr.owner_id, "drop", float(eps)),
    )
    return out, info


def _kb_axis(x: np.ndarray, width: float, beta: float) -> tuple:
    """Cells ``c`` with ``|c - x| < W/2`` (at most 3 for W <= 2) and their KB
    weights ``I0(beta sqrt(1 - (2 d / W)^2))`` normalised to sum 1:
    ``(cells [n, 3] int64, w [n, 3] float64)``, ``w = 0`` for unused slots."""
    c0 = np.rint(x).astype(np.int64)
    cells = c0[:, None] + np.array([-1, 0, 1], dtype=np.int64)[None, :]
    d = np.abs(cells - x[:, None])
    inside = d < 0.5 * width
    if width <= 1.0:                     # nearest: the rounded cell only
        inside = np.zeros_like(inside)
        inside[:, 1] = True
    arg = np.clip(1.0 - (2.0 * d / width) ** 2, 0.0, None)
    w = np.where(inside, np.i0(beta * np.sqrt(arg)), 0.0)
    w = w / w.sum(axis=1, keepdims=True)
    return cells, w


def synthetic_kb_entries(value_cells: Sequence[np.ndarray], *, n_grid: int,
                         support: tuple = (1.75, 1.75), beta: Optional[tuple] = None,
                         seed: int = 0) -> tuple:
    """SYNTHETIC KB footprints for tests and K1 benches (NOT the MAP item's
    footprint builder, ``owner_kernel``): each value's exact position is its
    nearest cell plus a uniform sub-cell offset in [-0.5, 0.5) per axis, and
    it is spread over the cells within ``W/2`` per axis with separable KB
    weights (sum 1 per axis; ``beta`` default
    ``owner_kernel.DEFAULT_BETA``). Mean cells per value: ``Wu * Wv`` (2.25
    at 1.5^2, 3.06 at 1.75^2; the real map has 2.20 / 3.00).

    Returns ``(stream, value, cell, weight)`` records for
    :func:`csr_from_entries` (``value_cells`` as for
    :func:`csr_from_value_cells`; ``-1`` = unused; full-plane ``u * N + w``)."""
    from .owner_kernel import DEFAULT_BETA

    N = int(n_grid)
    wu, wv = float(support[0]), float(support[1])
    if beta is None:
        bu = DEFAULT_BETA.get(wu, DEFAULT_BETA[1.5])[0]
        bv = DEFAULT_BETA.get(wv, DEFAULT_BETA[1.5])[1]
    else:
        bu, bv = float(beta[0]), float(beta[1])
    rng = np.random.default_rng(seed)
    out_s, out_v, out_c, out_w = [], [], [], []
    for s, cells in enumerate(value_cells):
        cells = np.asarray(cells, dtype=np.int64)
        vidx = np.nonzero(cells >= 0)[0]
        if vidx.size == 0:
            continue
        u = (cells[vidx] // N).astype(np.float64) + rng.uniform(-0.5, 0.5, vidx.size)
        w = (cells[vidx] % N).astype(np.float64) + rng.uniform(-0.5, 0.5, vidx.size)
        cu, wu_ = _kb_axis(u, wu, bu)
        cw, ww_ = _kb_axis(w, wv, bv)
        ww2 = wu_[:, :, None] * ww_[:, None, :]                       # [n, 3, 3]
        cu3 = np.broadcast_to(cu[:, :, None], ww2.shape)
        cw3 = np.broadcast_to(cw[:, None, :], ww2.shape)
        ok = (ww2 > 0) & (cu3 >= 0) & (cu3 < N) & (cw3 >= 0) & (cw3 < N)
        n_i, _, _ = np.nonzero(ok)
        out_s.append(np.full(n_i.size, s, np.int64))
        out_v.append(vidx[n_i])
        out_c.append(cu3[ok] * N + cw3[ok])
        out_w.append(ww2[ok].astype(np.float32))
    return (np.concatenate(out_s), np.concatenate(out_v), np.concatenate(out_c),
            np.concatenate(out_w))


def csr_from_owner(owner) -> tuple:
    """WS-P ``baseline_grid.OwnerCsr`` (row-major ``cell_uw``, entries
    ``(stream, conj, value)``, ``ent_weight``) -> ``(OwnerCsr, weight)``:
    the same cells re-ordered column-major for K2 (each cell's entry block
    kept verbatim, so the fp32 accumulation order is the frozen one) and the
    per-entry weights in the new entry order."""
    N = int(owner.n_grid)
    nh = N // 2 + 1
    uw = np.asarray(owner.cell_uw, dtype=np.int64)
    ptr = np.asarray(owner.cell_ptr, dtype=np.int64)
    u, w = uw // nh, uw % nh
    order = np.lexsort((u, w))
    ne = np.diff(ptr)[order]
    new_ptr = np.concatenate([[0], np.cumsum(ne)]).astype(np.int32)
    take = np.concatenate([np.arange(ptr[a], ptr[a + 1]) for a in order]) if order.size \
        else np.zeros(0, np.int64)
    S = int(np.asarray(owner.ent_stream).max(initial=-1)) + 1
    n_values = np.zeros(S, dtype=np.int32)
    es = np.asarray(owner.ent_stream)
    ev = np.asarray(owner.ent_value)
    for s in range(S):
        sel = ev[es == s]
        n_values[s] = int(sel.max(initial=-1)) + 1
    csr = OwnerCsr(
        n_grid=N, n_stream=S, n_values=n_values,
        cell_u=u[order].astype(np.int32), cell_w=w[order].astype(np.int32), cell_ptr=new_ptr,
        ent_stream=es[take].astype(np.int32), ent_value=ev[take].astype(np.int32),
        ent_conj=np.asarray(owner.ent_conj)[take].astype(np.int8),
        pattern_id=_pid(N, uw, ptr, es, ev, np.asarray(owner.ent_conj)),
    )
    return csr, np.asarray(owner.ent_weight, dtype=np.float32)[take]


def csr_from_lut_1x(lut: np.ndarray, n_filled: np.ndarray, *, n_grid: int) -> OwnerCsr:
    """Today's compact LUT (``lut[g, k]`` = full-plane cell of value ``k``
    of stream ``g``; ``n_filled[g]`` valid) -> owner CSR. Same cell set and
    per-cell stream lists as ``build_sparse_cell_csr(build_inverse_lut(..))``
    (checked by :func:`csr_matches_v4`)."""
    lut = np.asarray(lut)
    n_filled = np.asarray(n_filled)
    cells = []
    for g in range(lut.shape[0]):
        row = np.full(lut.shape[1], -1, dtype=np.int64)
        nf = int(n_filled[g])
        row[:nf] = lut[g, :nf]
        bad = (row < 0) | (row >= n_grid * n_grid)
        row[bad] = -1
        cells.append(row)
    return csr_from_value_cells(cells, n_grid=n_grid, extra_id="lut1x")


def csr_matches_v4(csr: OwnerCsr, v4) -> tuple:
    """Compare with a production ``SparseCellCsr`` (torch, any device).

    Returns ``(ok, message)``: same active cells, and per cell the same
    ``(stream, k, km)`` triples as v4's ``ent_g / ent_k / ent_km``.
    """
    N = csr.n_grid
    nh = N // 2 + 1
    uw = v4.cell_uw.detach().cpu().numpy().astype(np.int64)
    ptr = v4.cell_ptr.detach().cpu().numpy().astype(np.int64)
    eg = v4.ent_g.detach().cpu().numpy()
    ek = v4.ent_k.detach().cpu().numpy()
    ekm = v4.ent_km.detach().cpu().numpy()
    want = {}
    for a in range(uw.size):
        u, w = divmod(int(uw[a]), nh)
        trip = []
        for e in range(ptr[a], ptr[a + 1]):
            trip.append((int(eg[e]), int(ek[e]), int(ekm[e])))
        want[(u, w)] = sorted(trip)
    got = {}
    for a in range(csr.n_active):
        u, w = int(csr.cell_u[a]), int(csr.cell_w[a])
        per = {}
        for e in range(csr.cell_ptr[a], csr.cell_ptr[a + 1]):
            g = int(csr.ent_stream[e])
            k, km = per.get(g, (-1, -1))
            if csr.ent_conj[e]:
                km = int(csr.ent_value[e])
            else:
                k = int(csr.ent_value[e])
            per[g] = (k, km)
        got[(u, w)] = sorted((g, k, km) for g, (k, km) in per.items())
    if set(got) != set(want):
        return False, f"active cells differ: {len(got)} vs v4 {len(want)}"
    for key, trip in want.items():
        if got[key] != trip:
            return False, f"cell {key}: {got[key]} vs v4 {trip}"
    return True, f"{len(got)} cells match"


def expected_image_sigma(csr: OwnerCsr, value_sigma: Sequence[np.ndarray]) -> float:
    """Per-pixel image noise std for independent value noise.

    ``value_sigma[s][v]`` = per-component std of decoded value ``v`` of
    stream ``s`` (including its decode constant). Exact for independent,
    equal-re/im-variance values: the irfft2 output is
    ``(1/N^2) [sum over half cells of 2 Re(G_h e^{i theta})]`` with the
    self-mirror columns counted once per conjugate pair (see module doc);
    tested against the float64 reference's exact linear map.

    With ``csr.ent_weight`` (an owner kernel spreading a value over several
    cells) each entry contributes ``0.25 (sigma_v w_e)^2``. The image noise
    is then position dependent (a value's cells are correlated): this
    scalar is its RMS over the image (the cross-cell terms average to zero
    over pixels; a value's direct + conj entries in one cell add as
    independent for equal re/im variance) -- the fallback only; the K4
    per-pixel noise map supersedes it whenever ``ent_weight`` is set.
    ``ent_weight=None`` runs today's loop unchanged (bit-identical).
    """
    N = csr.n_grid
    if csr.ent_weight is not None:
        es = csr.ent_stream.astype(np.int64)
        ev = csr.ent_value.astype(np.int64)
        sv = np.empty(csr.n_entries, dtype=np.float64)
        for s in np.unique(es):
            sel = es == s
            sv[sel] = np.asarray(value_sigma[int(s)], dtype=np.float64)[ev[sel]]
        sv = sv * np.asarray(csr.ent_weight, dtype=np.float64)
        cell_of = np.repeat(np.arange(csr.n_active), np.diff(csr.cell_ptr.astype(np.int64)))
        var = np.bincount(cell_of, weights=0.25 * sv * sv, minlength=csr.n_active)
    else:
        var = np.zeros(csr.n_active)
        for a in range(csr.n_active):
            acc = 0.0
            for e in range(csr.cell_ptr[a], csr.cell_ptr[a + 1]):
                sv = float(value_sigma[csr.ent_stream[e]][csr.ent_value[e]])
                acc += 0.25 * sv * sv
            var[a] = acc
    selfcol = (csr.cell_line == 0) | (csr.cell_line == N // 2)
    factor = np.where(selfcol, 2.0, 4.0)
    return float(np.sqrt(np.sum(factor * var)) / (N * N))
