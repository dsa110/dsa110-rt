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

Value maps are a deterministic function of the pattern (not archived per
event); building one needs the corr stack (torch), so
:func:`value_map_to_npz` exports the parts this module needs on a node and
:func:`value_map_from_npz` loads them anywhere (h23).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "S_MAIN", "S_HEAVY", "VMStream", "VMLite", "value_map_to_npz", "value_map_from_npz",
    "decode_stream", "image_scale", "stream_uv", "stream_beams", "stream_beams_grid",
    "dedisperse", "fine_shifts_for_dm", "dm_delays_rows",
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

    @property
    def cell_rad(self) -> float:
        return 1.0 / (self.n_grid * self.cell_lambda)


def value_map_to_npz(vm, path) -> None:
    """Export a ValueMap's per-stream cells / counts / heavy split (node side)."""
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
                pattern_id=int(vm.pattern_id), n_sub=int(getattr(vm, "n_sub", 0) or 0))
    np.savez(path, cell_row=cr, cell_col=cc, n_contrib=nc, n_values=nv, n_heavy=nh,
             meta=np.array(json.dumps(meta)))


def value_map_from_npz(path) -> VMLite:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        cr, cc, nc = z["cell_row"], z["cell_col"], z["n_contrib"]
        nv, nh = z["n_values"], z["n_heavy"]
    streams = tuple(VMStream(cell_row=cr[s, :nv[s]].astype(np.int64),
                             cell_col=cc[s, :nv[s]].astype(np.int64),
                             n_contrib=nc[s, :nv[s]].astype(np.int64), n_heavy=int(nh[s]))
                    for s in range(cr.shape[0]))
    return VMLite(n_grid=int(meta["n_grid"]), cell_lambda=float(meta["cell_lambda"]),
                  normalise=bool(meta["normalise"]), heavy_threshold=meta["heavy_threshold"],
                  pattern_id=int(meta["pattern_id"]), n_sub=int(meta.get("n_sub") or 0),
                  streams=streams)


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


def _phasor(U, W, use, y, x, N) -> np.ndarray:
    """``exp(2 pi i (U y + W x) / N)`` for positions ``y, x`` (pixel offsets from N/2):
    shape ``[V]`` for scalars, ``[V, P]`` for arrays of P positions; unused values 0."""
    y = np.asarray(y, np.float64)
    x = np.asarray(x, np.float64)
    ph = np.exp(2j * np.pi * (np.multiply.outer(U, y) + np.multiply.outer(W, x)) / float(N))
    ph[~use] = 0.0
    return ph


def stream_beams(slab, vm, *, lo: int, n: int, rows, cols, chunk: int = 64,
                 s_main: Optional[float] = None, s_heavy: Optional[float] = None,
                 streams: Optional[Sequence[int]] = None, scale: Optional[float] = None,
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Per-stream image value at a (fractional) pixel for absolute tier rows ``[lo, lo + n)``.

    ``rows`` / ``cols``: scalars, or per-row arrays ``[n]`` (a moving track; the
    position is taken at each ``chunk``-row block's centre -- at 0.32 px/s and
    0.5 ms rows, 64 rows move 0.01 px). Returns ``(beam float64 [S, n],
    valid bool [S, n])`` in 2x image units (sigma_hat, before Layer-1)."""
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
    for s in ss:
        v, vok = decode_stream(slab, s, vm, lo, n, s_main=s_main, s_heavy=s_heavy)
        U, W, use = stream_uv(vm, s)
        if not moving:
            ph = _phasor(U, W, use, rr[0] - h, cc[0] - h, N)
            out[s] = sc * np.real(v @ ph)
        else:
            for a in range(0, n, chunk):
                b = min(n, a + chunk)
                c = (a + b - 1) // 2
                ph = _phasor(U, W, use, rr[c] - h, cc[c] - h, N)
                out[s, a:b] = sc * np.real(v[a:b] @ ph)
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
        U, W, use = stream_uv(vm, s)
        y = np.empty_like(v)
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            c = (a + b - 1) // 2
            y[a:b] = v[a:b] * _phasor(U, W, use, rr[c] - h, cc[c] - h, N)[None, :]
        E = _phasor(U, W, use, off[:, 0], off[:, 1], N).astype(dtype)      # [V, P]
        out[:, s, :] = (sc * np.real(y.astype(dtype) @ E)).T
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
