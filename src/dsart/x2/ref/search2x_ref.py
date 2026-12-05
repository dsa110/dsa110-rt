"""Float64 numpy reference of the owner search chain (plan "Correctness 2").

Independent of every production / engine code path it checks:

* decode: SPEC §4 owner decode ``(code + offset) * c_v`` in float64
  (1x: offset 0, ``c_v = 1`` -- codes summed raw as today);
* gridding: ``np.add.at`` of every (stream, value) into its FULL-plane cell
  at the stream row ``t - shift[f, s]`` (no CSR, no Hermitian fold);
* imaging: the textbook ``fftshift(Re(ifft2(G)))`` (not the half-plane
  irfft2 + checkerboard form the GPU uses), times today's edge mask
  (``image.imager.compute_edge_mask``, which carries the (-1)^(i+j) DC
  correction) and a scalar image scale (1x: the uv prescale 1/256);
* Layer-1: 3 x 3-sigma median-centred clipped std over the active cells
  (optionally over a given subsample, to compare with production);
* filters: cascades of integer box stages -- boxcar (``b``), triangle
  (``t``), FWHM-matched B3 (``q``) and the Phase 0 ``b3x`` bank -- with taps
  by explicit convolution, centred ``a = L // 2`` (today's boxcar
  convention ``[c - w//2, c - w//2 + w - 1]``), evaluated as float64
  prefix-sum box stages on ``clip(x / sigma, +-clip)``;
* chunk maxima over 64 consecutive centres and every filter, packed
  ``(t, k)``; and today's decoder (top-k over cells, merge-radius
  suppression ``|dt|<=128, |df|<=5, |dl|,|dm|<=3``, AND semantics).

Plus synthetic-data helpers (point-source dispersed bursts in the stream
domain; a reference row-rule quantiser) used by tests and the I1 harness.
Geometries are small (N = 16..64): this is for exactness, not speed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

__all__ = [
    "RefFilter",
    "ref_filter",
    "ref_filter_bank",
    "ref_decode",
    "ref_grid_dedispersed",
    "value_uv_cells",
    "ref_kb_entries",
    "kb_entries_from_uv",
    "ref_owner_csr",
    "full_plane_entries",
    "ref_noise_map",
    "ref_image",
    "ref_edge_mask",
    "ref_sigma_clipped_std",
    "ref_layer1",
    "ref_filter_scores",
    "ref_chunk_max",
    "ref_decode_topk",
    "RefCycleResult",
    "ref_search_cycle",
    "point_source_values",
    "inject_dispersed_burst",
    "quantize_rowrule",
]


# ---------------------------------------------------------------------------
# filters
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RefFilter:
    name: str
    width: int           # nominal width (tier samples)
    stages: tuple        # box stage lengths of the cascade (integer sums)
    taps: np.ndarray     # float64 [L]
    a: int               # output at centre c = sum_j taps[j] x[c - a + j]

    @property
    def length(self) -> int:
        return int(self.taps.shape[0])

    @property
    def norm(self) -> float:
        return float(np.sqrt(np.sum(self.taps ** 2)))


def ref_filter(name: str, width: int, stages) -> RefFilter:
    """A cascade of integer box stages; taps by explicit convolution."""
    taps = np.ones(1)
    for L in stages:
        taps = np.convolve(taps, np.ones(int(L)))
    return RefFilter(name, int(width), tuple(int(L) for L in stages), taps,
                     int(taps.shape[0]) // 2)


#: Phase 0 study 5 quadratic B-spline stage lengths (FWHM-matched).
REF_B3 = {2: (1, 2, 2), 4: (3, 3, 3), 8: (6, 6, 7), 16: (12, 13, 13), 32: (25, 25, 26),
          64: (50, 50, 51)}


def ref_filter_bank(widths: Sequence[int], family: str = "b") -> List[RefFilter]:
    """``b`` boxcar, ``t`` equal triangle (w, w), ``q`` FWHM-matched B3
    (Phase 0 table), ``b3x`` the 8-filter Phase 0 bank (widths ignored)."""
    if family == "b3x":
        return ([ref_filter("b1", 1, (1,)), ref_filter("b2", 2, (2,)),
                 ref_filter("t2", 2, (2, 2))]
                + [ref_filter(f"q{w}", w, REF_B3[w]) for w in (4, 8, 16, 32, 64)])
    out = []
    for w in widths:
        w = int(w)
        st = {"b": (w,), "t": (w, w),
              "q": REF_B3.get(w, (max(1, round(w / 1.268)),) * 3)}[family]
        out.append(ref_filter(f"{family}{w}", w, st))
    return out


# ---------------------------------------------------------------------------
# decode + gridding + imaging
# ---------------------------------------------------------------------------


def ref_decode(re: np.ndarray, im: np.ndarray, c_v: np.ndarray, offset: float) -> np.ndarray:
    """codes ``[..., V]`` -> complex128 ``(re + off) c_v + i (im + off) c_v``."""
    c = np.asarray(c_v, dtype=np.float64)
    return ((np.asarray(re, np.float64) + offset) * c
            + 1j * (np.asarray(im, np.float64) + offset) * c)


def _as_entries(cells_s) -> tuple:
    """One stream's gridding entries ``(value idx [E], full-plane cell [E],
    weight [E] float64 | None)`` from either a ``[V]`` cell map (one cell per
    value, ``-1`` = unused; weight None = 1) or an ``(vidx, cell, weight)``
    tuple (multi-cell owner kernels, gridkern PLAN K6)."""
    if isinstance(cells_s, tuple):
        vidx, cel, wt = cells_s
        vidx = np.asarray(vidx, dtype=np.int64)
        cel = np.asarray(cel, dtype=np.int64)
        wt = None if wt is None else np.asarray(wt, dtype=np.float64)
        ok = cel >= 0
        return vidx[ok], cel[ok], (None if wt is None else wt[ok])
    cel = np.asarray(cells_s, dtype=np.int64)
    use = np.nonzero(cel >= 0)[0]
    return use, cel[use], None


def ref_grid_dedispersed(
    values: Sequence[np.ndarray],
    cells: Sequence,
    shifts: np.ndarray,
    *,
    row0: int,
    out_rows: Sequence[int],
    n_grid: int,
) -> np.ndarray:
    """Full-plane dedispersed uv grids ``G[f, t, N, N]`` (complex128).

    Args:
        values: per stream ``[T_s, V_s]`` complex decoded values; row ``i``
            is absolute stream row ``row0 + i``.
        cells: per stream either ``[V_s]`` full-plane linear cell
            (``u*N + w``, ``-1`` = unused; today's one cell per value) or an
            entry tuple ``(vidx [E], cell [E], weight [E] | None)``: value
            ``vidx[e]`` is added at ``cell[e]`` times ``weight[e]`` (an owner
            kernel's footprint, e.g. :func:`ref_kb_entries`).
        shifts: ``[F, S]``; out row ``t`` of fine DM ``f`` reads stream ``s``
            at absolute row ``t - shifts[f, s]`` (zero outside the data).
        out_rows: absolute output rows.
    """
    F, S = shifts.shape
    out_rows = np.asarray(out_rows, dtype=np.int64)
    G = np.zeros((F, out_rows.size, n_grid * n_grid), dtype=np.complex128)
    for s in range(S):
        val = np.asarray(values[s])
        use, cel, wt = _as_entries(cells[s])
        for f in range(F):
            src = out_rows - int(shifts[f, s]) - int(row0)
            ok = (src >= 0) & (src < val.shape[0])
            ti = np.nonzero(ok)[0]
            if ti.size == 0 or use.size == 0:
                continue
            blk = val[src[ti]][:, use]                              # [nt, ne]
            if wt is not None:
                blk = blk * wt[None, :]
            tt = np.repeat(ti, use.size)
            cc = np.tile(cel, ti.size)
            np.add.at(G[f], (tt, cc), blk.reshape(-1))
    return G.reshape(F, out_rows.size, n_grid, n_grid)


# ---------------------------------------------------------------------------
# owner kernels (gridkern PLAN K1/K6): exact uv, KB footprints, the half-plane
# fold, the exact noise map -- float64 references, independent of owner_kernel.py
# ---------------------------------------------------------------------------


def value_uv_cells(vm) -> List[tuple]:
    """Per stream ``(row_f [V], col_f [V])`` float64: the EXACT grid position of
    each value in array-index cells (uv = 0 at ``N // 2``), the
    ``grid.baseline_grid._cells`` arithmetic without ``np.rint`` (F20
    negation, class-mean E/N, sub-band centre frequency). ``np.rint`` of it is
    the wire map's ``cell_row`` / ``cell_col``. Baselines value maps only (a
    gridded value is already a cell: returned as integers)."""
    N = int(vm.n_grid)
    half = N // 2
    out = []
    if getattr(vm, "value_uv", None) is not None:                 # precomputed / synthetic maps
        return [(np.asarray(r, np.float64), np.asarray(c, np.float64)) for r, c in vm.value_uv]
    if getattr(vm, "kind", "baselines") == "gridded" or getattr(vm, "classes", None) is None:
        for sv in vm.streams:
            out.append((np.asarray(sv.cell_row, np.float64), np.asarray(sv.cell_col, np.float64)))
        return out
    from ...grid.baseline_grid import _chgroup_nu_GHz
    from ...grid.sparsity_pattern import SPEED_OF_LIGHT_M_PER_S

    cu = np.asarray(vm.classes.class_uvw_m[:, 0], np.float64)
    cv = np.asarray(vm.classes.class_uvw_m[:, 1], np.float64)
    for sv in vm.streams:
        nu = _chgroup_nu_GHz(int(sv.chgroup), int(vm.chan_sum_factor))
        per = nu.size // int(vm.n_sub)
        s = int(sv.sub_band)
        nu_c = float(nu[s * per:(s + 1) * per].mean())
        lam = SPEED_OF_LIGHT_M_PER_S / (nu_c * 1e9)
        cid = np.asarray(sv.class_id, np.int64)
        col = -cu[cid] / lam / float(vm.cell_lambda) + half
        row = -cv[cid] / lam / float(vm.cell_lambda) + half
        out.append((row, col))
    return out


def _kb_integral(width: float, beta: float) -> float:
    """``K_int = int_{-W/2}^{W/2} I0(beta sqrt(1 - (2 d / W)^2)) dd``
    ``= W sinh(beta) / beta`` (``W`` at beta 0): the mean over the fractional
    offset of a value's per-axis KB sum."""
    b = float(beta)
    return float(width) * (np.sinh(b) / b if b != 0.0 else 1.0)


def _kb_axis(x: np.ndarray, width: float, beta: float, norm: str = "int") -> tuple:
    """Per value: the integer cells within ``width / 2`` of ``x`` and their KB
    weights ``I0(beta sqrt(1 - (2 d / W)^2))`` -> ``(cells [V, K], w [V, K])``
    (unused slots w = 0, cell = -1). ``norm="int"`` (production, gridkern PLAN
    K1 as changed 2026-12-05 / study9): FIXED SHAPE, divided by the one
    constant :func:`_kb_integral` (rows sum to 1 on average over x);
    ``"sum"``: each row divided by its own sum (rejected: box rate x0.983)."""
    x = np.asarray(x, np.float64)
    h = 0.5 * float(width)
    K = int(np.ceil(float(width))) + 1
    c0 = np.floor(x - h).astype(np.int64)                         # first candidate cell
    cells = c0[:, None] + np.arange(K + 1)[None, :]
    d = np.abs(cells - x[:, None])
    inside = d < h
    arg = np.clip(1.0 - (d / h) ** 2, 0.0, None)
    w = np.where(inside, np.i0(float(beta) * np.sqrt(arg)), 0.0)
    if norm == "int":
        w = w / _kb_integral(width, beta)
    elif norm == "sum":
        w = w / w.sum(axis=1, keepdims=True)
    else:
        raise ValueError(f"owner kernel norm {norm!r}: int | sum")
    return np.where(inside, cells, -1), w


def ref_kb_entries(vm, kernel=None, *, uv: Optional[List[tuple]] = None) -> List[tuple]:
    """Per stream the owner gridding entries ``(vidx, full-plane cell, weight)``
    of ``kernel`` (``owner_kernel.OwnerKernel``; None / nearest = the wire
    map's own cell, weight None): separable KB over the cells within W/2 of the
    exact position (:func:`value_uv_cells`), ``w_u * w_v``, each axis
    normalised per ``kernel.norm`` (``"int"`` fixed shape when the kernel has
    no ``norm``; :func:`_kb_axis`); cells off the grid are dropped (none for
    the DSA-110 core).
    Feed to :func:`ref_grid_dedispersed` / :func:`ref_owner_csr`."""
    N = int(vm.n_grid)
    if kernel is None or getattr(kernel, "is_nearest", True):
        out = []
        for sv in vm.streams:
            r = np.asarray(sv.cell_row, np.int64)
            c = np.asarray(sv.cell_col, np.int64)
            out.append((np.arange(r.size), r * N + c, None))
        return out
    return kb_entries_from_uv(uv if uv is not None else value_uv_cells(vm), kernel, n_grid=N)


def kb_entries_from_uv(uv: Sequence[tuple], kernel, *, n_grid: int) -> List[tuple]:
    """:func:`ref_kb_entries` from explicit per-stream exact positions
    ``(row_f [V], col_f [V])`` (array-index cells; NaN = unused value)."""
    N = int(n_grid)
    bu, bv = kernel.betas()
    norm = str(getattr(kernel, "norm", "int") or "int")
    out = []
    for row_f, col_f in uv:
        row_f = np.asarray(row_f, np.float64)
        col_f = np.asarray(col_f, np.float64)
        bad = ~(np.isfinite(row_f) & np.isfinite(col_f))
        row_f = np.where(bad, -1e6, row_f)                         # -> off-grid, dropped
        col_f = np.where(bad, -1e6, col_f)
        cr, wr = _kb_axis(row_f, kernel.wv, bv, norm)             # rows = v axis
        cc, wc = _kb_axis(col_f, kernel.wu, bu, norm)             # cols = u axis
        V = row_f.size
        vidx = np.repeat(np.arange(V), cr.shape[1] * cc.shape[1])
        rr = np.repeat(cr, cc.shape[1], axis=1).reshape(-1)
        ccc = np.tile(cc, (1, cr.shape[1])).reshape(-1)
        ww = (wr[:, :, None] * wc[:, None, :]).reshape(-1)
        ok = (rr >= 0) & (ccc >= 0) & (rr < N) & (ccc < N) & (ww > 0)
        out.append((vidx[ok], rr[ok] * N + ccc[ok], ww[ok]))
    return out


def ref_owner_csr(entries: Sequence[tuple], *, n_grid: int, fold: str = "col",
                  weighted: bool = True, extra_id: str = ""):
    """Half-plane owner CSR (``x2.search.csr.OwnerCsr``) from full-plane
    weighted entries: a value at full-plane cell ``p`` (weight ``w``) enters
    half-cell ``p`` directly when ``p`` is in the half plane and ``conj`` at the
    mirror ``(-p) mod N`` when that is (``csr_from_value_cells`` / WS-P
    ``build_owner_csr`` rule, applied per footprint cell); cells line-major,
    entries ``(stream, conj, value)``. ``ent_weight`` carries ``w``
    (float32), or None when ``weighted`` is False (nearest: today's CSR)."""
    from ..search.csr import OwnerCsr, _pid

    N = int(n_grid)
    us, ws, ss, vs, cs, wts = [], [], [], [], [], []
    for s, ent in enumerate(entries):
        vidx, cel, wt = _as_entries(ent)
        wt = np.ones(cel.size) if wt is None else wt
        u, w = cel // N, cel % N
        mu, mw = (N - u) % N, (N - w) % N
        d = (w <= N // 2) if fold == "col" else (u <= N // 2)
        m = (mw <= N // 2) if fold == "col" else (mu <= N // 2)
        for sel, uu, ww_, cj in ((d, u, w, 0), (m, mu, mw, 1)):
            us.append(uu[sel]); ws.append(ww_[sel]); vs.append(vidx[sel]); wts.append(wt[sel])
            ss.append(np.full(int(sel.sum()), s)); cs.append(np.full(int(sel.sum()), cj))
    u = np.concatenate(us).astype(np.int64)
    w = np.concatenate(ws).astype(np.int64)
    s = np.concatenate(ss).astype(np.int64)
    v = np.concatenate(vs).astype(np.int64)
    c = np.concatenate(cs).astype(np.int64)
    wt = np.concatenate(wts).astype(np.float64)
    line, pos = (w, u) if fold == "col" else (u, w)
    order = np.lexsort((v, c, s, pos, line))
    u, w, s, v, c, wt = u[order], w[order], s[order], v[order], c[order], wt[order]
    line, pos = (w, u) if fold == "col" else (u, w)
    key = line * N + pos
    starts = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1])
    n_values = np.array([int(np.max(_as_entries(e)[0], initial=-1)) + 1 for e in entries],
                        dtype=np.int32)
    ew = wt.astype(np.float32) if weighted else None
    pid = _pid(N, fold, u, w, s, v, c, wt if weighted else 0, extra_id)
    return OwnerCsr(n_grid=N, n_stream=len(entries), n_values=n_values,
                    cell_u=u[starts].astype(np.int32), cell_w=w[starts].astype(np.int32),
                    cell_ptr=np.concatenate([starts, [key.size]]).astype(np.int32),
                    ent_stream=s.astype(np.int32), ent_value=v.astype(np.int32),
                    ent_conj=c.astype(np.int8), pattern_id=pid, fold=fold, ent_weight=ew,
                    owner_id=pid if weighted else None)


def full_plane_entries(csr) -> List[tuple]:
    """Inverse of the Hermitian fold: per stream ``(vidx, full-plane cell,
    weight | None)`` of a half-plane ``OwnerCsr`` (direct entries at their
    cell, conj entries at the mirror; a footprint cell reached both ways --
    the self-mirror lines -- counted once). ``Re(ifft2)`` of the result's grid
    equals the CSR's half-plane image exactly."""
    N = int(csr.n_grid)
    ne = np.diff(np.asarray(csr.cell_ptr, np.int64))
    u = np.repeat(np.asarray(csr.cell_u, np.int64), ne)
    w = np.repeat(np.asarray(csr.cell_w, np.int64), ne)
    cj = np.asarray(csr.ent_conj).astype(bool)
    pu = np.where(cj, (N - u) % N, u)
    pw = np.where(cj, (N - w) % N, w)
    cel = pu * N + pw
    s = np.asarray(csr.ent_stream, np.int64)
    v = np.asarray(csr.ent_value, np.int64)
    ew = getattr(csr, "ent_weight", None)
    wt = None if ew is None else np.asarray(ew, np.float64)
    key = (s * (int(np.max(v, initial=0)) + 1) + v) * (N * N) + cel
    _k, first = np.unique(key, return_index=True)
    out = []
    for st in range(int(csr.n_stream)):
        sel = first[s[first] == st]
        sel = sel[np.lexsort((cel[sel], v[sel]))]
        out.append((v[sel], cel[sel], None if wt is None else wt[sel]))
    return out


def ref_noise_map(entries: Sequence, value_sigma: Sequence[np.ndarray], *,
                  n_grid: int) -> np.ndarray:
    """Exact per-pixel std ``[N, N]`` of ``fftshift(Re(ifft2(G)))`` for
    independent value noise (per-component std ``value_sigma[s][v]``):
    ``V(p) = N^-4 sum_D C_D exp(2 pi i D . (p - N/2) / N)`` with ``C_D`` the
    sum over values of ``sigma_v^2 w_e w_e'`` over its entry pairs at cell
    offset ``D`` (gridkern PLAN K4). Nearest: the constant
    ``sqrt(sum sigma^2) / N^2`` (``csr.expected_image_sigma``)."""
    N = int(n_grid)
    C: dict = {}
    for s, ent in enumerate(entries):
        vidx, cel, wt = _as_entries(ent)
        wt = np.ones(cel.size) if wt is None else wt
        sig2 = np.asarray(value_sigma[s], np.float64)[vidx] ** 2
        o = np.argsort(vidx, kind="stable")
        vidx, cel, wt, sig2 = vidx[o], cel[o], wt[o], sig2[o]
        starts = np.concatenate([[0], np.nonzero(np.diff(vidx))[0] + 1, [vidx.size]])
        cnt = np.diff(starts)
        for k in np.unique(cnt):
            grp = np.nonzero(cnt == k)[0]
            idx = starts[grp][:, None] + np.arange(k)[None, :]          # [G, k]
            cu, cw, ww = cel[idx] // N, cel[idx] % N, wt[idx]
            du = cu[:, :, None] - cu[:, None, :]
            dw = cw[:, :, None] - cw[:, None, :]
            prod = (sig2[idx[:, 0]][:, None, None] * ww[:, :, None] * ww[:, None, :])
            keys = ((du + N) * (2 * N) + (dw + N)).reshape(-1)
            vals = prod.reshape(-1)
            uk, inv = np.unique(keys, return_inverse=True)
            acc = np.bincount(inv, weights=vals)
            for kk, a in zip(uk.tolist(), acc.tolist()):
                C[kk] = C.get(kk, 0.0) + a
    y = (np.arange(N) - N // 2).astype(np.float64)
    V = np.zeros((N, N))
    for kk, a in C.items():
        du, dw = divmod(int(kk), 2 * N)
        du, dw = du - N, dw - N
        V += a * np.cos(2 * np.pi * (du * y[:, None] + dw * y[None, :]) / N)
    return np.sqrt(np.maximum(V, 0.0)) / (N * N)


def ref_edge_mask(n_grid: int, kernel_support: int = 1, drop_dc: bool = True) -> np.ndarray:
    """Today's multiplicative edge mask (float64, carries the sign flip).
    ``drop_dc=False`` keeps the centre pixel (re-centred annulus cutouts:
    the candidate sits there, not the phase centre's DC residual)."""
    from ...image.imager import compute_edge_mask
    return compute_edge_mask(n_grid=n_grid, kernel_support=kernel_support,
                             dtype=np.float64, drop_dc=bool(drop_dc))


def ref_image(G: np.ndarray, mask: np.ndarray, scale: float) -> np.ndarray:
    """``fftshift(Re(ifft2(G))) * mask * scale`` on the last two axes."""
    img = np.fft.fftshift(np.fft.ifft2(G, axes=(-2, -1)).real, axes=(-2, -1))
    return img * mask * float(scale)


# ---------------------------------------------------------------------------
# noise normalisation
# ---------------------------------------------------------------------------


def _lower_median(s: np.ndarray) -> float:
    """``torch.nanmedian`` semantics: the LOWER middle value for even counts."""
    return float(np.partition(s, (s.size - 1) // 2)[(s.size - 1) // 2])


def ref_sigma_clipped_std(x: np.ndarray, n_sigma: float = 3.0, n_iter: int = 3) -> float:
    """Median-centred iterative clip, exactly the production estimator's
    semantics (``noise_norm.layer1.sigma_clipped_std_batched``: lower
    median, rms about it over the kept set), float64."""
    s = np.asarray(x, dtype=np.float64).reshape(-1)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return 0.0
    med = _lower_median(s)
    sig = np.sqrt(np.mean((s - med) ** 2))
    act = np.ones(s.size, dtype=bool)
    for _ in range(int(n_iter)):
        act &= (s >= med - n_sigma * sig) & (s <= med + n_sigma * sig)
        if not act.any():
            return 0.0
        med = _lower_median(s[act])
        sig = np.sqrt(np.mean((s[act] - med) ** 2))
    return float(sig)


def ref_layer1(img: np.ndarray, active: np.ndarray, *, sample_idx: Optional[np.ndarray] = None,
               floor: float = 0.0) -> np.ndarray:
    """Per-fine-DM sigma of ``img [T, F, N, N]`` over active cells.

    ``sample_idx [F, M]`` (flat ``(t, pixel)`` indices into one fine DM's
    ``[T, N*N]`` slab) reproduces a subsampled production estimate.
    """
    T, F = img.shape[:2]
    P = img.shape[2] * img.shape[3]
    act = np.asarray(active, dtype=bool).reshape(-1)
    out = np.zeros(F)
    for f in range(F):
        slab = img[:, f].reshape(T, P)
        if sample_idx is not None:
            idx = np.asarray(sample_idx[f], dtype=np.int64)
            v = slab.reshape(-1)[idx]
            v = np.where(act[idx % P], v, np.nan)
        else:
            v = slab[:, act]
        out[f] = ref_sigma_clipped_std(v)
    return np.maximum(out, floor)


# ---------------------------------------------------------------------------
# detector
# ---------------------------------------------------------------------------


def _box_axis0(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing box sum along axis 0 (zeros before row 0): out[e] = sum x[e-w+1 .. e]."""
    P = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)], axis=0)
    lo = np.maximum(np.arange(x.shape[0]) + 1 - w, 0)
    return P[1:] - P[lo]


def ref_filter_scores(x_norm: np.ndarray, row0: int, filters: Sequence[RefFilter],
                      centres: Sequence[int]) -> np.ndarray:
    """Filter outputs ``[K, n_c, F, N, N]`` at absolute centres.

    ``x_norm [R, F, N, N]`` is the clipped, sigma-normalised input; row ``i``
    is absolute row ``row0 + i``; rows outside are zero. Each B-spline is
    evaluated as ``m`` cascaded float64 prefix-sum box filters over the
    whole (zero-extended) row axis, then read at the window end
    ``c - a + L - 1`` (independent of the engine's fp32 running sums).
    """
    centres = np.asarray(centres, dtype=np.int64)
    R = x_norm.shape[0]
    out = np.zeros((len(filters), centres.size) + x_norm.shape[1:], dtype=np.float64)
    pad = max(f.length for f in filters)
    xp = np.concatenate([np.asarray(x_norm, dtype=np.float64),
                         np.zeros((pad,) + x_norm.shape[1:])], axis=0)
    for k, flt in enumerate(filters):
        y = xp
        for L in flt.stages:
            y = _box_axis0(y, int(L))
        e = centres - flt.a + flt.length - 1 - row0
        ok = (e >= 0) & (e < R + pad)
        out[k, ok] = y[e[ok]]
    return out


def ref_chunk_max(snr: np.ndarray, chunk: int = 64) -> tuple:
    """``snr [K, n_c, ...]`` -> per (chunk, cell) max over (centre, filter).

    Returns ``(max [n_ch, ...], t_in_chunk [n_ch, ...], k [n_ch, ...])``;
    ties resolve to the earliest centre, then the lowest filter index.
    """
    K, n_c = snr.shape[:2]
    n_ch = n_c // chunk
    mx = np.empty((n_ch,) + snr.shape[2:])
    tin = np.empty((n_ch,) + snr.shape[2:], dtype=np.int64)
    kk = np.empty((n_ch,) + snr.shape[2:], dtype=np.int64)
    for ci in range(n_ch):
        v = np.moveaxis(snr[:, ci * chunk:(ci + 1) * chunk], 0, 1)     # [chunk, K, ...]
        flat = v.reshape((chunk * K,) + snr.shape[2:])
        arg = np.argmax(flat, axis=0)                                  # earliest (t, k)
        mx[ci] = np.take_along_axis(flat, arg[None], axis=0)[0]
        tin[ci] = arg // K
        kk[ci] = arg % K
    return mx, tin, kk


def ref_decode_topk(score: np.ndarray, *, threshold: float, n_top: int,
                    radius_t: int = 128, radius_f: int = 5, radius_lm: int = 3,
                    t_of=None) -> list:
    """Today's ``decode_topk_argmax_lowmem`` selection on a max cube.

    ``score [T, F, N, N]``. Returns ``[(t, f, l, m, value), ...]`` in
    descending value. ``t_of`` optionally maps the flat index's ``t`` to an
    absolute time (chunk-max decoding passes the packed centre).
    """
    T, F, H, W = score.shape
    flat = score.reshape(-1)
    k = min(max(1, int(n_top)), flat.size)
    idx = np.argsort(-flat, kind="stable")[:k]
    out, acc = [], []
    for ix in idx:
        v = float(flat[ix])
        if v <= threshold:
            break
        t, rem = divmod(int(ix), F * H * W)
        f, rem = divmod(rem, H * W)
        l_, m_ = divmod(rem, W)
        tt = t_of(t, f, l_, m_) if t_of is not None else t
        if any(abs(tt - a) <= radius_t and abs(f - b) <= radius_f
               and abs(l_ - c) <= radius_lm and abs(m_ - d) <= radius_lm
               for a, b, c, d in acc):
            continue
        acc.append((tt, f, l_, m_))
        out.append((tt, f, l_, m_, v))
    return out


# ---------------------------------------------------------------------------
# one cycle of one DM, end to end
# ---------------------------------------------------------------------------


@dataclass
class RefCycleResult:
    G: np.ndarray            # [F, T, N, N] full-plane dedispersed uv
    image: np.ndarray        # [T, F, N, N] scaled masked image (float64)
    sigma: np.ndarray        # [F] Layer-1 sigma used
    x_norm: np.ndarray       # [T, F, N, N] clip(image / sigma)
    scores: Optional[np.ndarray]   # [K, n_c, F, N, N] raw filter outputs (keep_scores)
    full_max: np.ndarray     # [n_c, F, N, N] max over filters of score / s_k
    full_k: np.ndarray       # winning filter (first on ties)
    chunk_max: tuple         # (max, t_in_chunk, k), ties -> earliest centre, lowest k
    centres: np.ndarray
    image_rows: np.ndarray
    candidates: list = field(default_factory=list)


def ref_search_cycle(
    *,
    values: Sequence[np.ndarray],
    cells: Sequence[np.ndarray],
    shifts: np.ndarray,
    row0: int,
    t0: int,
    hop: int,
    delay: int,
    history: int,
    n_grid: int,
    mask: np.ndarray,
    image_scale: float,
    filters: Sequence[RefFilter],
    s_k: np.ndarray,
    sigma: Optional[np.ndarray] = None,
    clip: float = 250.0,
    chunk: int = 64,
    threshold: float = 9.55,
    n_top: int = 224,
    decode: str = "chunk",
    keep_scores: bool = False,
) -> RefCycleResult:
    """Reference for one owner cycle of one DM.

    Images rows ``[t0 - history, t0 + hop)``; detects centres
    ``[t0 - delay, t0 + hop - delay)``. ``sigma`` (Layer-1) defaults to the
    cycle's own new rows ``[t0, t0 + hop)`` (2x same-cycle semantics).
    ``decode="chunk"`` decodes the per-(pixel, chunk) maxima (2x);
    ``"full"`` decodes the full max-over-filters cube exactly as today's
    ``decode_topk_argmax_lowmem`` does (its top-k can saturate on one bright
    burst -- the S2 "chunk-max decoder" item).
    """
    rows = np.arange(t0 - history, t0 + hop)
    G = ref_grid_dedispersed(values, cells, shifts, row0=row0, out_rows=rows, n_grid=n_grid)
    img = np.moveaxis(ref_image(G, mask, image_scale), 0, 1)       # [T, F, N, N]
    if sigma is None:
        sigma = ref_layer1(img[history:], mask != 0)
    sigma = np.asarray(sigma, dtype=np.float64)
    x = np.clip(img / sigma[None, :, None, None], -clip, clip)
    centres = np.arange(t0 - delay, t0 + hop - delay)
    s_k = np.asarray(s_k, dtype=np.float64)
    full = None
    kfull = None
    scores = [] if keep_scores else None
    for k, flt in enumerate(filters):                      # max over filters, first k on ties
        sc = ref_filter_scores(x, int(rows[0]), [flt], centres)[0]
        if keep_scores:
            scores.append(sc)
        v = sc / s_k[k]
        if full is None:
            full, kfull = v, np.zeros(v.shape, dtype=np.int64)
        else:
            b = v > full
            full = np.where(b, v, full)
            kfull = np.where(b, k, kfull)
    n_ch = hop // chunk
    fv = full[:n_ch * chunk].reshape((n_ch, chunk) + full.shape[1:])
    arg = np.argmax(fv, axis=1)                             # earliest centre on ties
    mx = np.take_along_axis(fv, arg[:, None], axis=1)[:, 0]
    kk = np.take_along_axis(kfull[:n_ch * chunk].reshape(fv.shape), arg[:, None], axis=1)[:, 0]
    cm = (mx, arg, kk)
    tin = arg
    cands = []
    if decode == "chunk":
        def t_of(ci, f, l_, m_):
            return int(centres[0] + ci * chunk + tin[ci, f, l_, m_])

        raw = ref_decode_topk(mx, threshold=threshold, n_top=n_top, t_of=t_of)
        for (tt, f, l_, m_, v) in raw:
            ci = (tt - int(centres[0])) // chunk
            cands.append(dict(t=tt, f=f, l=l_, m=m_, snr=v, k=int(kk[ci, f, l_, m_])))
    elif decode == "full":
        raw = ref_decode_topk(full, threshold=threshold, n_top=n_top,
                              t_of=lambda t, f, l_, m_: int(centres[t]))
        for (tt, f, l_, m_, v) in raw:
            cands.append(dict(t=tt, f=f, l=l_, m=m_, snr=v,
                              k=int(kfull[tt - int(centres[0]), f, l_, m_])))
    else:
        raise ValueError(f"decode={decode!r}")
    if keep_scores:
        scores = np.stack(scores)
    return RefCycleResult(G=G, image=img, sigma=sigma, x_norm=x, scores=scores, full_max=full,
                          full_k=kfull, chunk_max=cm, centres=centres, image_rows=rows,
                          candidates=cands)


# ---------------------------------------------------------------------------
# synthetic data
# ---------------------------------------------------------------------------


def point_source_values(cells: np.ndarray, n_grid: int, l_pix: int, m_pix: int,
                        amp: float = 1.0) -> np.ndarray:
    """Per-value visibility of a point source that images at pixel
    ``(l_pix, m_pix)`` (row, column), POSITIVE, through :func:`ref_image`
    with today's mask. The gridder puts uv = 0 at array index (N/2, N/2)
    (``compute_edge_mask`` docstring), so a value at array cell ``(u, w)``
    has physical uv ``(U, W) = (u - N/2, w - N/2)`` and carries
    ``amp * exp(-2 pi i (U y' + W x') / N)``, ``(y', x') = (l - N/2,
    m - N/2)``; the resulting ``(-1)^(l+m)`` is undone by the mask sign."""
    cells = np.asarray(cells, dtype=np.int64)
    h = n_grid // 2
    u = cells // n_grid - h
    w = cells % n_grid - h
    yp = l_pix - h
    xp = m_pix - h
    ph = -2.0 * np.pi * (u * yp + w * xp) / n_grid
    v = amp * np.exp(1j * ph)
    return np.where(cells >= 0, v, 0.0)


def inject_dispersed_burst(values: Sequence[np.ndarray], cells: Sequence[np.ndarray], *,
                           shifts_true: np.ndarray, row0: int, t_burst: int, n_grid: int,
                           l_pix: int, m_pix: int, amp: float, width: int = 1,
                           per_value_gain: Optional[Sequence[np.ndarray]] = None) -> None:
    """Add a dispersed point-source burst in place: stream ``s`` carries it
    at rows ``t_burst - shifts_true[s] + [0, width)``, so fine DM trials
    with ``shifts == shifts_true`` dedisperse it to rows
    ``t_burst .. t_burst + width - 1``."""
    for s, (val, cel) in enumerate(zip(values, cells)):
        vis = point_source_values(cel, n_grid, l_pix, m_pix, amp)
        if per_value_gain is not None:
            vis = vis * per_value_gain[s]
        for j in range(int(width)):
            r = int(t_burst) - int(shifts_true[s]) + j - int(row0)
            if 0 <= r < val.shape[0]:
                val[r] += vis


def quantize_rowrule(y: np.ndarray, step: float, bits: int, midrise: bool = False) -> tuple:
    """Reference quantiser (SPEC §4.4, test-data generator only). Mid-tread
    (default, ``x2/quant.py``): ``clip(rint(y / step), -(2^(b-1) - 1),
    2^(b-1) - 1)``; mid-rise: ``clip(floor(y / step), -2^(b-1), 2^(b-1) - 1)``."""
    hi = (1 << (bits - 1)) - 1
    lo = -(1 << (bits - 1)) if midrise else -hi
    op = np.floor if midrise else np.rint
    re = np.clip(op(np.real(y) / step), lo, hi).astype(np.int64)
    im = np.clip(op(np.imag(y) / step), lo, hi).astype(np.int64)
    return re, im


# ---------------------------------------------------------------------------
# offline re-imaging of archived raw windows (WS-D tools/x2/reimage_raw_window)
# ---------------------------------------------------------------------------

_VALUE_MAPS: dict = {}


def register_value_map(vmap) -> None:
    """Make a value map (``grid.baseline_grid.ValueMap`` or a duck-typed
    equivalent) available to :func:`reimage_from_raw` by its ``pattern_id``
    (value maps are archived once per pattern, not per event)."""
    _VALUE_MAPS[int(vmap.pattern_id)] = vmap


#: Phase 0 decode steps (sigma_hat units) by complex bits / n_sub.
_S_MAIN = {8: 0.3534, 10: 0.1932, 12: 0.1055}
_S_HEAVY = {2: 0.0773, 4: 0.0547}


def reimage_from_raw(slab, fine_local: int, t0_ext: int, n_t: int, *, ext_factor: int,
                     value_map=None, s_main: Optional[float] = None,
                     s_heavy: Optional[float] = None, image_scale=None,
                     sigma=None, kernel_support: int = 1, owner_kernel=None,
                     entries: Optional[Sequence[tuple]] = None, csr=None,
                     centre_pix: Optional[tuple] = None) -> np.ndarray:
    """Images ``[n_t, N, N]`` (float64) of fine ``fine_local`` of one archived
    coarse-DM slab (``x2.cutout.raw_archive.RawSlab``) over external rows
    ``[t0_ext, t0_ext + n_t)``; a tier-B tier sample fills ext rows 2k and
    2k+1 with the SAME image.

    Independent float64 path: frame-v2 rows unpacked (``x2.search.codec``,
    the K0 reference), mid-tread decode ``code * s`` (``s_heavy`` for heavy
    values) times ``sqrt(n)`` when the map is normalised, the ``"no data"``
    sentinel and invalid rows as 0, ``np.add.at`` gridding at
    ``stream[t - shift]``, ``fftshift(Re(ifft2))``, today's mask and the 2x
    image scale ``N^2 / sqrt(sum n)`` (raw image in sigma; Phase 0 option B)
    unless ``image_scale`` is given; divided by ``sigma`` (the Layer-1 sigma
    applied at detection: scalar or ``[n_t]``) when given.

    Owner kernel (gridkern PLAN K6): the gridding entries are, in order of
    precedence, ``entries`` (per stream ``(vidx, cell, weight)``), the
    unfolded half-plane ``csr`` (:func:`full_plane_entries`; e.g. the
    engine's ``DmInputs.csr`` with ``ent_weight``), ``owner_kernel``
    (:func:`ref_kb_entries` from the value map; an ``OwnerKernel`` or the
    slab's recorded ``owner_kernel`` label is NOT parsed here -- pass the
    object), else the wire map's single cell per value (today, bit for bit).
    With weighted entries the default scale is the exact per-pixel noise map
    (:func:`ref_noise_map`: ``1 / std(p)``, raw image in sigma at every
    pixel); ``image_scale`` may be a scalar or an ``[N, N]`` array.

    ``centre_pix=(l_pix, m_pix)`` (R6 annulus cutouts): every value is first
    phase-rotated by ``exp(+2 pi i (U_f y0 + W_f x0) / N)`` (exact uv in cells
    from :func:`value_uv_cells`, ``(y0, x0) = (l_pix, m_pix) - N/2`` on the
    (row, col) axes) so a source at that pixel -- which may lie outside the
    image -- images at ``(N/2, N/2)`` with every baseline; the mask then
    keeps the centre pixel (today's mask drops it as the DC residual).
    """
    from ..search.codec import RowFormat, unpack_cint8_rows, unpack_frame2_rows

    ex = getattr(slab, "extra", {}) or {}
    vm = value_map if value_map is not None else _VALUE_MAPS.get(int(ex.get("pattern_id", -1)))
    if vm is None:
        raise ValueError(f"no value map registered for pattern_id {ex.get('pattern_id')!r}")
    N = int(vm.n_grid)
    r = int(ext_factor)
    e_rows = np.arange(int(t0_ext), int(t0_ext) + int(n_t))
    t_rows = e_rows // r
    out_rows = np.arange(int(t_rows[0]), int(t_rows[-1]) + 1)
    sh = np.asarray(slab.shifts)[int(fine_local)]                     # [S]
    is_2x = bool(getattr(vm, "normalise", False)) or getattr(vm, "heavy_threshold", None) is not None
    bits_c = int(ex.get("bits_main", 8))
    n_sub = len(vm.streams) // 16 if len(vm.streams) >= 16 else 1
    sm = float(np.float32(s_main if s_main is not None else _S_MAIN.get(bits_c, 1.0)))
    shv = float(np.float32(s_heavy if s_heavy is not None else _S_HEAVY.get(n_sub, 0.1)))
    vals, cells, vsig, sig2 = [], [], [], 0.0
    lo = int(out_rows[0] - sh.max())
    hi = int(out_rows[-1] - sh.min()) + 1
    for s, sv in enumerate(vm.streams):
        nv = int(sv.n_values)
        nh = int(getattr(sv, "n_heavy", 0))
        codes, valid = slab.rows(s, lo, hi - lo)
        if is_2x:
            fmt = RowFormat("frame2", n_values=nv, n_heavy=nh, bits=bits_c // 2)
            re, im = unpack_frame2_rows(codes, fmt)
            sent = -(1 << (fmt.bits - 1))
            nd = np.zeros(re.shape, bool)
            nd[:, :nh] = (re[:, :nh] == -128) | (im[:, :nh] == -128)
            nd[:, nh:] = (re[:, nh:] == sent) | (im[:, nh:] == sent)
            step = np.full(nv, sm)
            step[:nh] = shv
        else:
            re, im = unpack_cint8_rows(codes, RowFormat("cint8", n_values=nv))
            nd = np.zeros(re.shape, bool)
            step = np.ones(nv)
        n = np.asarray(sv.n_contrib, dtype=np.float64)
        w = np.sqrt(n) if bool(getattr(vm, "normalise", False)) else np.ones(nv)
        v = (re.astype(np.float64) + 1j * im.astype(np.float64)) * (step * w)[None, :]
        v[nd] = 0.0
        v[np.asarray(valid) == 0] = 0.0
        vals.append(v)
        vsig.append(w)
        cel = np.asarray(sv.cell_row, np.int64) * N + np.asarray(sv.cell_col, np.int64)
        cel = np.where(np.asarray(sv.cell_row, np.int64) < 0, -1, cel)   # unused values
        cells.append(cel)
        sig2 += float(np.sum(w[cel >= 0] ** 2))
    if centre_pix is not None:
        uv = value_uv_cells(vm)
        y0, x0 = float(centre_pix[0]) - N // 2, float(centre_pix[1]) - N // 2
        for s, (row_f, col_f) in enumerate(uv):
            ph = np.exp(2j * np.pi * ((row_f - N // 2) * y0 + (col_f - N // 2) * x0) / N)
            vals[s] = vals[s] * ph[None, :]
    weighted = False
    if entries is not None:
        cells, weighted = list(entries), True
    elif csr is not None:
        cells = full_plane_entries(csr)
        weighted = getattr(csr, "ent_weight", None) is not None
    elif owner_kernel is not None and not getattr(owner_kernel, "is_nearest", True):
        cells, weighted = ref_kb_entries(vm, owner_kernel), True
    G = ref_grid_dedispersed(vals, cells, sh[None, :], row0=lo, out_rows=out_rows, n_grid=N)
    if image_scale is not None:
        scale = np.asarray(image_scale, dtype=np.float64)
        scale = float(scale) if scale.ndim == 0 else scale
    elif weighted:
        scale = 1.0 / ref_noise_map(cells, vsig, n_grid=N)
    else:
        scale = N * N / np.sqrt(sig2)
    mask = ref_edge_mask(N, kernel_support, drop_dc=centre_pix is None)
    img = ref_image(G, mask, 1.0)[0] * scale                            # [T_tier, N, N]
    out = img[t_rows - out_rows[0]]
    if sigma is not None:
        sg = np.asarray(sigma, dtype=np.float64)
        out = out / (sg[:, None, None] if sg.ndim else sg)
    return out
