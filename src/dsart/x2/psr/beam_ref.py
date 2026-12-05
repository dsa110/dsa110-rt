"""Numpy REFERENCE pulsar beam from 2x stream rows (archived raw windows).

The 2x search image of fine DM ``f`` at output row ``t`` is LINEAR in the 64
streams (chgroup ``g`` x sub-band ``s``, stream ``g * n_sub + s``)::

    img_f[t](row, col) = sum_s  b_s[t - shift[f, s]](row, col)

where ``b_s[r](row, col)`` is stream ``s``'s contribution at its own row
``r`` -- the decoded values of that row, gridded at their cells and imaged.
At ANY (fractional) pixel it is a direct Fourier sum over the stream's values
(physical uv ``U = cell_row - N/2``, ``W = cell_col - N/2``; the gridder's
DC-at-centre convention and the edge mask's ``(-1)^(i+j)`` cancel)::

    b_s[r](row, col) = scale * Re sum_v  V_v[r] exp(2 pi i (U_v (row - N/2) + W_v (col - N/2)) / N)

with ``V_v = code * step * sqrt(n_v)`` (heavy values ``s_heavy``, main
``s_main``; "no data" sentinels and invalid rows 0) and the 2x image scale
``scale = 1 / sqrt(sum_s sum_v n_v)`` -- exactly
``dsart.x2.ref.search2x_ref.reimage_from_raw`` (``N^2 / sqrt(sum n)`` times
the ``1 / N^2`` of ``ifft2``), so at an integer pixel
``sum_s b_s[t - shift[f, s]]`` reproduces that reference image value (and the
engine's, up to fp16 and the Layer-1 sigma the engine divides by).

``b_s`` is the 64-channel "pulsar beam" filterbank BEFORE stage 2: channel
``s`` is referenced to the arrival time at its sub-band reference frequency
(``dsart.x2.plan.subband_ref_freqs_GHz``), so standard incoherent
dedispersion with those frequencies reproduces stage 2.

Multi-cell owner kernels (KB, gridkern PLAN.md K5): when the owner CSR spreads a
value over several cells (``OwnerCsr.ent_weight``), its phasor is the weighted
sum over its own cells, ``P_v = sum_k a_vk exp(2 pi i (U_vk y' + W_vk x') / N)``
(:mod:`dsart.x2.psr.footprint`; the tap uses the same tables). A stream carries
them as ``VMStream.fp_row / fp_col / fp_w`` (``[V, M]``; absent = the value's one
nearest cell, weight 1); :func:`with_footprints` attaches them from the engine's
CSR. The KB image is noise-flattened per pixel (PLAN K4): ``flatten=True`` in
:func:`stream_beams` applies ``sqrt(<V> / V(x))`` with ``V(x) = sum w_v^2 |P_v(x)|^2``
(``<V>`` the full-grid mean), a smooth gain that leaves fold S/N unchanged.

Value maps are a deterministic function of the pattern (not archived per
event); building one needs the corr stack (torch), so
:func:`value_map_to_npz` exports the parts this module needs on a node (with the
owner CSR's footprints when given) and :func:`value_map_from_npz` loads them
anywhere (h23).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "S_MAIN", "S_HEAVY", "VMStream", "VMLite", "value_map_to_npz", "value_map_from_npz",
    "decode_stream", "image_scale", "stream_uv", "stream_footprint", "with_footprints",
    "flatten_gain", "stream_beams", "stream_beams_grid", "dedisperse", "fine_shifts_for_dm",
    "dm_delays_rows",
]

#: Phase 0 decode steps (sigma_hat units): complex bits -> s_main, n_sub -> s_heavy
#: (the constants ``search/service.py::main`` and ``search2x_ref`` use).
S_MAIN = {8: 0.3534, 10: 0.1932, 12: 0.1055}
S_HEAVY = {2: 0.0773, 4: 0.0547}


@dataclass
class VMStream:
    cell_row: np.ndarray     # (V,) full-grid row (v axis); < 0 = unused value
    cell_col: np.ndarray     # (V,) full-grid col (u axis)
    n_contrib: np.ndarray    # (V,) static count n
    n_heavy: int
    # multi-cell owner-kernel footprint (KB): (V, M) own full-grid cells + effective
    # weights (0 = unused slot); None = the one nearest cell above, weight 1
    fp_row: Optional[np.ndarray] = None
    fp_col: Optional[np.ndarray] = None
    fp_w: Optional[np.ndarray] = None

    @property
    def n_values(self) -> int:
        return int(self.cell_row.shape[0])

    @property
    def heavy(self) -> np.ndarray:
        return np.arange(self.n_values) < self.n_heavy


@dataclass
class VMLite:
    """The parts of a ``grid.baseline_grid.ValueMap`` the beam needs (duck-typed:
    also accepted by ``search2x_ref.reimage_from_raw``)."""

    n_grid: int
    cell_lambda: float
    normalise: bool
    heavy_threshold: Optional[int]
    pattern_id: int
    n_sub: int
    streams: Tuple[VMStream, ...]
    owner_kernel: str = "nearest"            # OwnerKernel.label() of the footprints
    owner_id: Optional[str] = None

    @property
    def cell_rad(self) -> float:
        return 1.0 / (self.n_grid * self.cell_lambda)


def value_map_to_npz(vm, path, *, csr=None, owner_kernel: Optional[str] = None) -> None:
    """Export a ValueMap's per-stream cells / counts / heavy split (node side); with
    the engine's owner ``csr`` (``DmInputs.csr``) also its per-value footprints
    (``fp_row / fp_col / fp_w [S, V, M]``) -- required for a multi-cell (KB) kernel."""
    S = len(vm.streams)
    V = max(int(sv.n_values) for sv in vm.streams)
    cr = np.full((S, V), -1, np.int32)
    cc = np.full((S, V), -1, np.int32)
    nc = np.zeros((S, V), np.int32)
    nv = np.zeros(S, np.int32)
    nh = np.zeros(S, np.int32)
    for s, sv in enumerate(vm.streams):
        k = int(sv.n_values)
        nv[s] = k
        nh[s] = int(sv.n_heavy)
        cr[s, :k] = np.asarray(sv.cell_row, np.int64)
        cc[s, :k] = np.asarray(sv.cell_col, np.int64)
        nc[s, :k] = np.asarray(sv.n_contrib, np.int64)
    meta = dict(n_grid=int(vm.n_grid), cell_lambda=float(vm.cell_lambda),
                normalise=bool(vm.normalise),
                heavy_threshold=None if vm.heavy_threshold is None else int(vm.heavy_threshold),
                pattern_id=int(vm.pattern_id), n_sub=int(getattr(vm, "n_sub", 0) or 0),
                owner_kernel=str(owner_kernel or getattr(vm, "owner_kernel", "nearest")),
                owner_id=getattr(csr, "owner_id", None) or getattr(vm, "owner_id", None))
    extra = {}
    src = with_footprints(vm, csr, owner_kernel=meta["owner_kernel"]) if csr is not None else vm
    if any(getattr(sv, "fp_row", None) is not None for sv in src.streams):
        M = max(int(sv.fp_row.shape[1]) for sv in src.streams if sv.fp_row is not None)
        fr = np.full((S, V, M), -1, np.int32)
        fc = np.full((S, V, M), -1, np.int32)
        fw = np.zeros((S, V, M), np.float64)
        for s, sv in enumerate(src.streams):
            if sv.fp_row is None:                     # (a stream the CSR does not cover)
                k = int(sv.n_values)
                fr[s, :k, 0] = np.asarray(sv.cell_row, np.int64)
                fc[s, :k, 0] = np.asarray(sv.cell_col, np.int64)
                fw[s, :k, 0] = (np.asarray(sv.cell_row) >= 0).astype(np.float64)
                continue
            k, m = sv.fp_row.shape
            fr[s, :k, :m] = sv.fp_row
            fc[s, :k, :m] = sv.fp_col
            fw[s, :k, :m] = sv.fp_w
        extra = dict(fp_row=fr, fp_col=fc, fp_w=fw)
    np.savez(path, cell_row=cr, cell_col=cc, n_contrib=nc, n_values=nv, n_heavy=nh,
             meta=np.array(json.dumps(meta)), **extra)


def value_map_from_npz(path) -> VMLite:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        cr, cc, nc = z["cell_row"], z["cell_col"], z["n_contrib"]
        nv, nh = z["n_values"], z["n_heavy"]
        fp = (z["fp_row"], z["fp_col"], z["fp_w"]) if "fp_row" in z.files else None
    streams = tuple(VMStream(cell_row=cr[s, :nv[s]].astype(np.int64),
                             cell_col=cc[s, :nv[s]].astype(np.int64),
                             n_contrib=nc[s, :nv[s]].astype(np.int64), n_heavy=int(nh[s]),
                             fp_row=None if fp is None else fp[0][s, :nv[s]].astype(np.int64),
                             fp_col=None if fp is None else fp[1][s, :nv[s]].astype(np.int64),
                             fp_w=None if fp is None else fp[2][s, :nv[s]].astype(np.float64))
                    for s in range(cr.shape[0]))
    return VMLite(n_grid=int(meta["n_grid"]), cell_lambda=float(meta["cell_lambda"]),
                  normalise=bool(meta["normalise"]), heavy_threshold=meta["heavy_threshold"],
                  pattern_id=int(meta["pattern_id"]), n_sub=int(meta.get("n_sub") or 0),
                  streams=streams, owner_kernel=str(meta.get("owner_kernel") or "nearest"),
                  owner_id=meta.get("owner_id"))


def with_footprints(vm, csr, *, owner_kernel: Optional[str] = None) -> VMLite:
    """A :class:`VMLite` copy of ``vm`` whose streams carry the owner CSR's per-value
    footprints (:func:`dsart.x2.psr.footprint.csr_footprints`): own full-grid cells
    ``fp_row / fp_col`` and effective weights ``fp_w`` ``[V, M]``. Nearest gives one
    cell per value, weight 1 (its cell)."""
    from .footprint import csr_footprints

    N = int(vm.n_grid)
    V = max(int(sv.n_values) for sv in vm.streams)
    fp = csr_footprints(csr, V)
    if fp.U.shape[0] > len(vm.streams):
        raise ValueError(f"owner CSR has {fp.U.shape[0]} streams, value map {len(vm.streams)}")
    h = N // 2
    streams = []
    for s, sv in enumerate(vm.streams):
        k = int(sv.n_values)
        base = dict(cell_row=np.asarray(sv.cell_row, np.int64)[:k],
                    cell_col=np.asarray(sv.cell_col, np.int64)[:k],
                    n_contrib=np.asarray(sv.n_contrib, np.int64)[:k],
                    n_heavy=int(getattr(sv, "n_heavy", 0)))
        if s >= fp.U.shape[0]:
            streams.append(VMStream(**base))
            continue
        use = base["cell_row"] >= 0
        if not np.array_equal(fp.has[s, :k], use):
            raise ValueError(f"stream {s}: owner CSR and value map disagree on used values")
        streams.append(VMStream(**base, fp_row=(fp.U[s, :k] + h).astype(np.int64),
                                fp_col=(fp.W[s, :k] + h).astype(np.int64),
                                fp_w=np.where(use[:, None], fp.a[s, :k], 0.0)))
    lab = owner_kernel or ("nearest" if getattr(csr, "ent_weight", None) is None else "kb?")
    return VMLite(n_grid=N, cell_lambda=float(vm.cell_lambda), normalise=bool(vm.normalise),
                  heavy_threshold=vm.heavy_threshold, pattern_id=int(vm.pattern_id),
                  n_sub=int(getattr(vm, "n_sub", 0) or 0), streams=tuple(streams),
                  owner_kernel=str(lab), owner_id=getattr(csr, "owner_id", None))


def _is_2x(vm) -> bool:
    return bool(getattr(vm, "normalise", False)) or getattr(vm, "heavy_threshold", None) is not None


def _steps(vm, slab, s_main, s_heavy) -> Tuple[float, float, int]:
    ex = getattr(slab, "extra", {}) or {}
    bits_c = int(ex.get("bits_main", 8))
    n_sub = len(vm.streams) // 16 if len(vm.streams) >= 16 else 1
    sm = float(np.float32(s_main if s_main is not None else S_MAIN.get(bits_c, 1.0)))
    sh = float(np.float32(s_heavy if s_heavy is not None else S_HEAVY.get(n_sub, 0.1)))
    return sm, sh, bits_c


def decode_stream(slab, s: int, vm, lo: int, n: int, *, s_main: Optional[float] = None,
                  s_heavy: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Decoded values ``complex128 [n, V]`` of stream ``s`` for absolute tier rows
    ``[lo, lo + n)`` and the row validity ``bool [n]``: the decode of
    ``search2x_ref.reimage_from_raw`` (frame-v2 unpack, mid-tread ``code * step``,
    times ``sqrt(n_v)`` for a normalised map, sentinels and invalid rows 0)."""
    from ..search.codec import RowFormat, unpack_cint8_rows, unpack_frame2_rows

    sv = vm.streams[s]
    nv = int(sv.n_values)
    nh = int(getattr(sv, "n_heavy", 0))
    sm, shv, bits_c = _steps(vm, slab, s_main, s_heavy)
    codes, valid = slab.rows(s, int(lo), int(n))
    if _is_2x(vm):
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
    ncon = np.asarray(sv.n_contrib, dtype=np.float64)
    w = np.sqrt(ncon) if bool(getattr(vm, "normalise", False)) else np.ones(nv)
    v = (re.astype(np.float64) + 1j * im.astype(np.float64)) * (step * w)[None, :]
    v[nd] = 0.0
    ok = np.asarray(valid) != 0
    v[~ok] = 0.0
    return v, ok


def image_scale(vm) -> float:
    """``1 / sqrt(sum w^2)`` over every used value of every stream (``w = sqrt(n)`` for a
    normalised map, else 1): ``reimage_from_raw``'s default ``N^2 / sqrt(sig2)`` times
    the ``1 / N^2`` of ``ifft2``."""
    sig2 = 0.0
    for sv in vm.streams:
        n = np.asarray(sv.n_contrib, np.float64)
        w = np.sqrt(n) if bool(getattr(vm, "normalise", False)) else np.ones_like(n)
        use = np.asarray(sv.cell_row) >= 0
        sig2 += float(np.sum(w[use] ** 2))
    return 1.0 / np.sqrt(sig2)


def stream_uv(vm, s: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Physical uv (cells) ``(U, W)`` of stream ``s``'s values and the used mask."""
    sv = vm.streams[s]
    h = int(vm.n_grid) // 2
    cr = np.asarray(sv.cell_row, np.int64)
    cc = np.asarray(sv.cell_col, np.int64)
    use = cr >= 0
    return (cr - h).astype(np.float64), (cc - h).astype(np.float64), use


def stream_footprint(vm, s: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(U, W, A, use)``: physical uv (cells) ``U, W`` and effective weights ``A`` of
    stream ``s``'s values' cells, ``[V, M]`` (``M = 1``, ``A = 1``: the nearest cell),
    and the used mask ``[V]``."""
    sv = vm.streams[s]
    h = int(vm.n_grid) // 2
    if getattr(sv, "fp_row", None) is None:
        U, W, use = stream_uv(vm, s)
        return U[:, None], W[:, None], np.where(use, 1.0, 0.0)[:, None], use
    use = np.asarray(sv.cell_row) >= 0
    A = np.where(use[:, None], np.asarray(sv.fp_w, np.float64), 0.0)
    return ((np.asarray(sv.fp_row, np.int64) - h).astype(np.float64),
            (np.asarray(sv.fp_col, np.int64) - h).astype(np.float64), A, use)


def _phasor(U, W, use, y, x, N, A=None) -> np.ndarray:
    """``exp(2 pi i (U y + W x) / N)`` for positions ``y, x`` (pixel offsets from N/2):
    shape ``[V]`` for scalars, ``[V, P]`` for arrays of P positions; unused values 0.
    Footprints (``U, W, A [V, M]``): ``sum_m A_m exp(...)``."""
    y = np.asarray(y, np.float64)
    x = np.asarray(x, np.float64)
    ph = np.exp(2j * np.pi * (np.multiply.outer(U, y) + np.multiply.outer(W, x)) / float(N))
    if np.ndim(U) == 2:
        if A is None:
            raise ValueError("footprint phasor needs the weights A")
        Ab = np.asarray(A, np.float64).reshape(np.shape(A) + (1,) * np.ndim(y))
        ph = (Ab * ph).sum(axis=1)
    ph[~use] = 0.0
    return ph


def _fp_single(fp) -> bool:
    return fp[0].shape[1] == 1 and bool(np.all(fp[2][fp[3], 0] == 1.0))


def _fp_phasor(fp, y, x, N) -> np.ndarray:
    U, W, A, use = fp
    if _fp_single(fp):                                    # nearest: today's numerics
        return _phasor(U[:, 0], W[:, 0], use, y, x, N)
    return _phasor(U, W, use, y, x, N, A=A)


def flatten_gain(vm, rows, cols) -> np.ndarray:
    """``sqrt(<V> / V(x))`` at (fractional) pixels ``[P]``: the per-pixel noise
    flattening of a multi-cell owner kernel (PLAN K4), ``V(x) = sum_s sum_v w_v^2
    |P_v(x)|^2`` (``w_v = sqrt(n_v)`` for a normalised map, else 1) and ``<V>`` its
    full-grid mean (``sum w_v^2 sum_m A_vm^2``: the cells are distinct). 1 for nearest."""
    N = int(vm.n_grid)
    h = N // 2
    y = np.atleast_1d(np.asarray(rows, np.float64)) - h
    x = np.atleast_1d(np.asarray(cols, np.float64)) - h
    Vx = np.zeros(y.shape, np.float64)
    Vm = 0.0
    for s, sv in enumerate(vm.streams):
        fp = stream_footprint(vm, s)
        n = np.asarray(sv.n_contrib, np.float64)
        w2 = n if bool(getattr(vm, "normalise", False)) else np.ones_like(n)
        w2 = np.where(fp[3], w2, 0.0)
        ph = _fp_phasor(fp, y, x, N)                               # [V, P]
        Vx += (w2[:, None] * np.abs(ph) ** 2).sum(axis=0)
        Vm += float(np.sum(w2 * np.sum(fp[2] ** 2, axis=1)))
    return np.sqrt(Vm / Vx)


def stream_beams(slab, vm, *, lo: int, n: int, rows, cols, chunk: int = 64,
                 s_main: Optional[float] = None, s_heavy: Optional[float] = None,
                 streams: Optional[Sequence[int]] = None, scale: Optional[float] = None,
                 flatten: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Per-stream image value at a (fractional) pixel for absolute tier rows ``[lo, lo + n)``.

    ``rows`` / ``cols``: scalars, or per-row arrays ``[n]`` (a moving track; the
    position is taken at each ``chunk``-row block's centre -- at 0.32 px/s and
    0.5 ms rows, 64 rows move 0.01 px). Returns ``(beam float64 [S, n],
    valid bool [S, n])`` in 2x image units (sigma_hat, before Layer-1).
    ``flatten``: times :func:`flatten_gain` at each chunk's position (the KB
    engine's per-pixel noise flattening; 1 for nearest)."""
    N = int(vm.n_grid)
    h = N // 2
    S = len(vm.streams)
    ss = range(S) if streams is None else list(streams)
    sc = image_scale(vm) if scale is None else float(scale)
    rr = np.broadcast_to(np.asarray(rows, np.float64), (n,))
    cc = np.broadcast_to(np.asarray(cols, np.float64), (n,))
    moving = np.ptp(rr) > 0 or np.ptp(cc) > 0
    out = np.zeros((S, n), np.float64)
    ok = np.zeros((S, n), bool)
    gain = None
    if flatten:
        if not moving:
            gain = np.full(n, float(flatten_gain(vm, rr[0], cc[0])[0]))
        else:
            cs = [(a + min(n, a + chunk) - 1) // 2 for a in range(0, n, chunk)]
            gain = np.repeat(flatten_gain(vm, rr[cs], cc[cs]), chunk)[:n]
    for s in ss:
        v, vok = decode_stream(slab, s, vm, lo, n, s_main=s_main, s_heavy=s_heavy)
        fp = stream_footprint(vm, s)
        if not moving:
            ph = _fp_phasor(fp, rr[0] - h, cc[0] - h, N)
            out[s] = sc * np.real(v @ ph)
        else:
            for a in range(0, n, chunk):
                b = min(n, a + chunk)
                c = (a + b - 1) // 2
                ph = _fp_phasor(fp, rr[c] - h, cc[c] - h, N)
                out[s, a:b] = sc * np.real(v[a:b] @ ph)
        if gain is not None:
            out[s] *= gain
        ok[s] = vok
    return out, ok


def stream_beams_grid(slab, vm, *, lo: int, n: int, rows, cols, offsets, chunk: int = 64,
                      s_main: Optional[float] = None, s_heavy: Optional[float] = None,
                      streams: Optional[Sequence[int]] = None, dtype=np.complex64,
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """:func:`stream_beams` at ``P`` positions offset from the (track) position:
    ``offsets [P, 2]`` (d_row, d_col) pixels. The track phasor is applied per
    row-chunk, the offsets by one matmul per stream (``exp`` separates).
    Returns ``(beam float32 [P, S, n], valid bool [S, n])``."""
    N = int(vm.n_grid)
    h = N // 2
    S = len(vm.streams)
    ss = range(S) if streams is None else list(streams)
    sc = image_scale(vm)
    off = np.asarray(offsets, np.float64).reshape(-1, 2)
    P = off.shape[0]
    rr = np.broadcast_to(np.asarray(rows, np.float64), (n,))
    cc = np.broadcast_to(np.asarray(cols, np.float64), (n,))
    out = np.zeros((P, S, n), np.float32)
    ok = np.zeros((S, n), bool)
    for s in ss:
        v, vok = decode_stream(slab, s, vm, lo, n, s_main=s_main, s_heavy=s_heavy)
        fp = stream_footprint(vm, s)
        if _fp_single(fp):
            # one cell per value: the offset phasor separates from the track phasor
            U, W, use = fp[0][:, 0], fp[1][:, 0], fp[3]
            y = np.empty_like(v)
            for a in range(0, n, chunk):
                b = min(n, a + chunk)
                c = (a + b - 1) // 2
                y[a:b] = v[a:b] * _phasor(U, W, use, rr[c] - h, cc[c] - h, N)[None, :]
            E = _phasor(U, W, use, off[:, 0], off[:, 1], N).astype(dtype)      # [V, P]
            out[:, s, :] = (sc * np.real(y.astype(dtype) @ E)).T
        else:
            # multi-cell: a value's weighted cell sum does not separate into track x
            # offset; the phasor at (track + offset) per chunk
            for a in range(0, n, chunk):
                b = min(n, a + chunk)
                c = (a + b - 1) // 2
                E = _fp_phasor(fp, rr[c] - h + off[:, 0], cc[c] - h + off[:, 1], N)   # [V, P]
                out[:, s, a:b] = (sc * np.real(v[a:b].astype(dtype) @ E.astype(dtype))).T
        ok[s] = vok
    return out, ok


def dedisperse(beams: np.ndarray, valid: Optional[np.ndarray], shifts, *, lo: int,
               out_rows) -> Tuple[np.ndarray, np.ndarray]:
    """``sum_s beams[..., s, t - shifts[s] - lo]`` for absolute output rows ``out_rows``
    (the search's stage 2: out row t reads stream s at row t - shift). Rows outside
    the beam window contribute 0; returns ``(series [..., T], n_valid_streams [T])``."""
    beams = np.asarray(beams)
    sh = np.asarray(shifts, np.int64)
    out_rows = np.asarray(out_rows, np.int64)
    S, n = beams.shape[-2], beams.shape[-1]
    out = np.zeros(beams.shape[:-2] + (out_rows.size,), np.float64)
    nval = np.zeros(out_rows.size, np.int32)
    for s in range(S):
        src = out_rows - sh[s] - int(lo)
        m = (src >= 0) & (src < n)
        out[..., m] += beams[..., s, src[m]]
        if valid is not None:
            nval[m] += np.asarray(valid[s, src[m]], np.int32)
        else:
            nval[m] += 1
    return out, nval


def dm_delays_rows(dm: float, ref_freqs_GHz, *, t_sample_s: float, nu_bot_GHz: Optional[float] = None,
                   ) -> np.ndarray:
    """Delays (tier rows, float) from each channel reference frequency to the bottom
    of the processed band (``plan._NU_BOT``) at ``dm``: the stage-2 shifts unrounded."""
    from .. import plan as P
    nb = float(P._NU_BOT) if nu_bot_GHz is None else float(nu_bot_GHz)
    f = np.asarray(ref_freqs_GHz, np.float64).reshape(-1)
    return 1e-3 * P._K * float(dm) * (1.0 / nb ** 2 - 1.0 / f ** 2) / float(t_sample_s)


def fine_shifts_for_dm(plan, dm: float) -> Tuple[int, int, np.ndarray, float]:
    """``(coarse_d, fine_global, stage2 shifts [S], fine_dm)`` of the plan fine DM
    nearest ``max(dm, fine_dm.min())`` (the contract's job ``coarse_d`` rule)."""
    fd = np.asarray(plan.fine_dm, np.float64)
    f = int(np.argmin(np.abs(fd - max(float(dm), float(fd.min())))))
    d = int(plan.fine_to_coarse[f])
    return d, f, np.asarray(plan.stage2_bins[f], np.int64), float(fd[f])
