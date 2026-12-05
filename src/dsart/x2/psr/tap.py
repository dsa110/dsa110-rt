"""Pulsar track tap: per-stream "pulsar beam" filterbanks from the 2x search's own data.

For each active job (``/cmd/psrtrack/<job_id>``, docs/x2/psrfold/CONTRACT.md)
whose ``coarse_d`` this half owns, every cycle computes, for every sub-band
stream ``s`` of that coarse DM and every stream row ``t`` of the cycle, the
image value the pixel at the pulsar's (fractional) position would have if only
stream ``s`` contributed, BEFORE the stage-2 (inter-sub-band) shifts:

    tap[s, t](y, x) = A * sum_v Re( val[s, v, t] * exp(2 pi i (U_v y' + W_v x') / N) )

* ``val = code * c_v * w_v`` (the engine's K1 decode; offset 0 is enforced
  by the engine), ``(U_v, W_v)`` = the value's full-plane cell minus ``N/2``
  (row/v axis, col/u axis; recovered from the owner CSR entries: a ``conj``
  entry sits at the mirror of the value's cell), ``y' = row - N/2``,
  ``x' = col - N/2`` (fractional);
* ``A = image_scale(pixel) / N^2`` -- the engine image's own normalisation
  (the per-pixel scale of ``DmState.mask_scaled`` at the job's pixel, bilinear
  between pixels: the KB noise-flattening map, gridkern PLAN.md K4; a uniform
  map gives today's scalar ``image_scale`` exactly), so
  ``sum_s tap[s, t - shifts[f, s]]`` at an integer pixel IS the engine's
  image value of fine DM ``f`` at row ``t`` (tests/x2/test_psr_tap.py pins
  this against the engine on the CPU path). The edge mask's checkerboard
  ``(-1)^(x+y)`` is exactly the DC-at-centre phase the signed ``(U, W)``
  carry, so the tap uses the mask's magnitude 1 (it does NOT zero the DC
  pixel or the edge ring -- a pulsar crossing the phase centre stays visible);
* multi-cell owner kernels (KB, gridkern PLAN.md K5): a value spread over
  several cells by the owner CSR's per-entry ``ent_weight`` contributes
  ``Re(val * P_v)``, ``P_v = sum_k a_vk exp(2 pi i (U_vk y' + W_vk x') / N)``
  over its own cells (:mod:`.footprint`: separable, <= 2 x 2 cells at KB 1.75);
  nearest (``ent_weight`` None) has one cell of weight exactly 1 and runs
  today's kernels unchanged (bit-identical phasors and folds);
* stage 2: output row ``t`` of fine DM ``f`` reads stream ``s`` at row
  ``t - shifts[f, s]`` (``shifts >= 0`` = delay from the sub-band reference
  down to nu_bot), so tap channel ``s`` holds arrival times at the stream's
  reference frequency ``subband_ref_freqs_GHz(csf, n_sub)[g, s]`` and standard
  dedispersion with those channel frequencies reproduces the search's stage 2.

RING (fan-beam) tap (x2/fu-psr; :class:`RingTapGeom`): outside the imaged box, the
annulus's per-arm 1-D fan beams (``dsart.x2.search.annulus`` CSR, ``sigma_arm``
normalisation) evaluated at the pulsar's fractional 1-D offsets (EW: column offset,
NS: row offset), per stream, before stage 2, written as ONE channel per stream:
``aw * EW + bw * NS`` (the annulus's own pair weights, ``aw^2 + bw^2 = 1``: the
optimal linear combination of the two independent-noise arms, 0.711 of the box at a
beam centre; one statistic keeps the beam.fil layout and the fold unchanged). Schema-2
jobs carry ``segments`` (box / ring per time range): the source of a cycle is the
segment at its mid time; beam.json records the per-row ``segments`` (box / ring / gap),
``rows_by_src`` and ``seg_norm``.

Host path (RESULTS 9.10): :class:`GpuTapLauncher` keeps the device / pinned buffers
and raw kernel handles, so a DM's tap is one H2D copy, two kernel launches per 8 jobs
(phasors with the output zeroing folded in, then the tap), one D2H and an event --
instead of ~15 GIL-releasing torch / cupy calls, each of which can wait a GIL switch
interval behind the engine's other threads. Phasors are bit-identical to the old
path, the output equal to fp32 atomics order (tests/x2/test_psr_tap_launcher_gpu.py);
the writer is vectorised over jobs (byte-identical files).

Real time first: the tap runs at the END of the cycle (after the engine's
last host<->device sync), on the engine's compute stream, as one batched
matmul per DM (all its jobs); the device result goes to pinned host memory
non-blocking and a writer thread waits on its event. Per-cycle cost is timed
(host wall + CUDA events read the next cycle without a sync) and reported.
The tap PAUSES while the half's ring lag is above ``budget_lag_ms`` (it costs
the cycle nothing then) and resumes once the lag is back under
``resume_lag_ms``; the paused rows, like a lag-recovery seek's skipped rows,
become a zero-filled gap so time stays contiguous. Lag never drops a job
(2026-12-04: C2 cutout builds on the same GPU pushed the lag past 600 ms and
the measured tap time to ~100 ms while the search kept real time; the old
drop rule lost B1916+14, J1935+1726 and B1933+16). Only the ``max_jobs`` cap
drops (lowest ``priority`` first). A full writer queue drops rows (counted;
zero-filled). Any exception fails only the affected job(s) and never leaves
:meth:`PsrTap.on_cycle`.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from .filwriter import FilterbankWriter
from .footprint import csr_footprints
from .jobs import SCHEMAS, SRC_GAP, TrackJob, status_key

__all__ = ["TapConfig", "DmTapGeom", "RingTapGeom", "PsrTap", "FailedTap", "tap_rows",
           "tap_phasors", "ring_phasors", "ring_tables", "ring_offsets", "gpu_tap",
           "GpuTapLauncher", "TAP_CODE_VERSION"]

_LOG = logging.getLogger("dsart.x2.psr.tap")

TAP_CODE_VERSION = ("psrtap-3 (2026-12-05: launcher host path, ring fan-beam tap, "
                    "box/ring segments)")
NATIVE_S = 32.768e-6
CYCLE_NATIVE = 6144


# ---------------------------------------------------------------------------
# the numerics (torch, any device: the CPU path and the GPU path run the same code)
# ---------------------------------------------------------------------------


def tap_rows(codes, q, t0: int, n: int, *, max_tmp_bytes: int = 32 << 20):
    """Per-stream beam values of rows ``[t0, t0 + n)``.

    ``codes``: int8 ``[S, V, R, 2]`` code ring (row ``r`` in slot ``r % R``);
    ``q``: float32 ``[S, J, V, 2]`` per-job decode-and-phase weights
    (:func:`tap_phasors`). Returns float32 ``[S, J, n]``:
    ``out[s, j, t] = sum_v code_re[s, v, t] q[s, j, v, 0] + code_im[s, v, t] q[s, j, v, 1]``
    in fp32 (one batched matmul per row chunk; the int8 -> fp32 copy is bounded
    by ``max_tmp_bytes``)."""
    import torch

    S, V, R, _ = (int(v) for v in codes.shape)
    J = int(q.shape[1])
    qm = q.reshape(S, J, 2 * V)
    out = torch.empty((S, J, int(n)), dtype=torch.float32, device=codes.device)
    m = int(max(1, min(int(n), int(max_tmp_bytes) // max(1, S * V * 2 * 4))))
    for a in range(0, int(n), m):
        b = min(int(n), a + m)
        s0 = (int(t0) + a) % R
        if s0 + (b - a) <= R:
            x = codes[:, :, s0:s0 + (b - a), :]
        else:
            idx = torch.remainder(torch.arange(int(t0) + a, int(t0) + b, device=codes.device), R)
            x = codes.index_select(2, idx)
        xf = torch.empty((S, V, 2, b - a), dtype=torch.float32, device=codes.device)
        xf.copy_(x.permute(0, 1, 3, 2))
        out[:, :, a:b] = torch.bmm(qm, xf.view(S, 2 * V, b - a))
    return out


def tap_phasors(U, W, amp, yx, n_grid: int, jscale=None):
    """``q [S, J, V, 2]`` float32 for pixel positions ``yx [J, 2]`` (fractional
    ``(row, col)``): ``amp * (cos phi, -sin phi)``, ``phi = 2 pi (U y' + W x') / N``,
    computed in float64 with the phase reduced mod 2 pi before the cos/sin.
    ``U, W, amp``: float64 ``[S, V]`` (one cell per value; ``amp = 0`` for unused
    values) or ``[S, V, M]`` (multi-cell footprints: ``q = sum_m amp_m (cos, -sin)``,
    unused slots ``amp = 0``). ``jscale``: optional float64 ``[J]`` per-job factor
    (the per-pixel image-scale ratio; None = 1, bit-identical)."""
    import torch

    N = float(n_grid)
    yx = yx.to(torch.float64)
    if U.dim() == 3:
        yp = (yx[:, 0] - N / 2.0)[None, :, None, None]
        xp = (yx[:, 1] - N / 2.0)[None, :, None, None]
        p = (U[:, None] * yp + W[:, None] * xp) / N               # [S, J, V, M]
        p = p - torch.floor(p)
        ph = (2.0 * np.pi) * p
        a = amp[:, None]
        if jscale is not None:
            a = a * torch.as_tensor(jscale, dtype=torch.float64, device=a.device)[None, :, None, None]
        return torch.stack(((a * torch.cos(ph)).sum(-1), -(a * torch.sin(ph)).sum(-1)),
                           dim=-1).to(torch.float32)
    yp = (yx[:, 0] - N / 2.0)[None, :, None]
    xp = (yx[:, 1] - N / 2.0)[None, :, None]
    p = (U[:, None, :] * yp + W[:, None, :] * xp) / N             # [S, J, V]
    p = p - torch.floor(p)
    ph = (2.0 * np.pi) * p
    a = amp[:, None, :]
    if jscale is not None:
        a = a * torch.as_tensor(jscale, dtype=torch.float64, device=a.device)[None, :, None]
    return torch.stack((a * torch.cos(ph), -a * torch.sin(ph)), dim=-1).to(torch.float32)


_CUDA_SRC = r"""
#define MAXJ 8
// q[s, j, v] = amp[s, v] * (Re P, -Im P), P = ey[j, ui[s, v]] * ex[j, wi[s, v]]
extern "C" __global__ void psr_q(const float* __restrict__ ey, const float* __restrict__ ex,
                                 const int* __restrict__ ui, const int* __restrict__ wi,
                                 const float* __restrict__ amp, float* __restrict__ q,
                                 int S, int V, int J, int N)
{
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long tot = (long long)S * J * V;
    if (i >= tot) return;
    int v = (int)(i % V);
    long long r = i / V;
    int j = (int)(r % J);
    int s = (int)(r / J);
    int sv = s * V + v;
    float a = amp[sv];
    const float* py = ey + ((long long)j * N + ui[sv]) * 2;
    const float* px = ex + ((long long)j * N + wi[sv]) * 2;
    float pr = py[0] * px[0] - py[1] * px[1];
    float pim = py[0] * px[1] + py[1] * px[0];
    q[i * 2] = a * pr;
    q[i * 2 + 1] = -a * pim;
}
// multi-cell footprints (KB owner kernel): q[s, j, v] = (Re Q, -Im Q),
// Q = sum_m amp[s, v, m] * ey[j, ui[s, v, m]] * ex[j, wi[s, v, m]]   (amp 0 = unused slot)
extern "C" __global__ void psr_qm(const float* __restrict__ ey, const float* __restrict__ ex,
                                  const int* __restrict__ ui, const int* __restrict__ wi,
                                  const float* __restrict__ amp, float* __restrict__ q,
                                  int S, int V, int J, int N, int M)
{
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long tot = (long long)S * J * V;
    if (i >= tot) return;
    int v = (int)(i % V);
    long long r = i / V;
    int j = (int)(r % J);
    int s = (int)(r / J);
    long long svm = ((long long)s * V + v) * M;
    const float* eyj = ey + (long long)j * N * 2;
    const float* exj = ex + (long long)j * N * 2;
    float qr = 0.f, qi = 0.f;
    for (int m = 0; m < M; ++m) {
        float a = amp[svm + m];
        if (a == 0.f) continue;
        const float* py = eyj + (long long)ui[svm + m] * 2;
        const float* px = exj + (long long)wi[svm + m] * 2;
        float pr = py[0] * px[0] - py[1] * px[1];
        float pim = py[0] * px[1] + py[1] * px[0];
        qr = fmaf(a, pr, qr);
        qi = fmaf(a, pim, qi);
    }
    q[i * 2] = qr;
    q[i * 2 + 1] = -qi;
}
// out[s, j0 + j, t] += sum_{v in chunk} re[s, v, slot(t)] q[s, j, v, 0] + im[...] q[s, j, v, 1]
// codes [S, V, R] char2 (time-minor ring); one thread per (stream, row), grid.z = V chunks
extern "C" __global__ void psr_tap(const char2* __restrict__ codes, const float2* __restrict__ q,
                                   float* __restrict__ out, int S, int V, int R, int J,
                                   int Jtot, int j0, long long t0, int n, int vchunk)
{
    int tt = blockIdx.x * blockDim.x + threadIdx.x;
    int s = blockIdx.y;
    int va = blockIdx.z * vchunk;
    int vb = min(V, va + vchunk);
    if (tt >= n) return;
    long long row = t0 + tt;
    int slot = (int)(((row % R) + R) % R);
    const char2* c = codes + (long long)s * V * R + slot;
    const float2* qs = q + (long long)s * J * V;
    float acc[MAXJ];
#pragma unroll
    for (int j = 0; j < MAXJ; ++j) acc[j] = 0.f;
#pragma unroll 4
    for (int v = va; v < vb; ++v) {
        char2 cv = c[(long long)v * R];
        float re = (float)cv.x, im = (float)cv.y;
#pragma unroll
        for (int j = 0; j < MAXJ; ++j) {
            if (j < J) {
                float2 w = __ldg(qs + (long long)j * V + v);
                acc[j] = fmaf(re, w.x, fmaf(im, w.y, acc[j]));
            }
        }
    }
#pragma unroll
    for (int j = 0; j < MAXJ; ++j)
        if (j < J) atomicAdd(out + ((long long)s * Jtot + j0 + j) * n + tt, acc[j]);
}
// --- launcher variants (x2/fu-psr): the psr_q / psr_qm bodies above, statement for
// statement (bit-identical q), plus a grid-stride zero of the tap output ``zout[nz]``
// (the old path's separate torch.zeros), so one launch replaces two
extern "C" __global__ void psr_q_z(const float* __restrict__ ey, const float* __restrict__ ex,
                                   const int* __restrict__ ui, const int* __restrict__ wi,
                                   const float* __restrict__ amp, float* __restrict__ q,
                                   int S, int V, int J, int N, float* __restrict__ zout,
                                   long long nz)
{
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long tot = (long long)S * J * V;
    for (long long z = i; z < nz; z += (long long)gridDim.x * blockDim.x) zout[z] = 0.f;
    if (i >= tot) return;
    int v = (int)(i % V);
    long long r = i / V;
    int j = (int)(r % J);
    int s = (int)(r / J);
    int sv = s * V + v;
    float a = amp[sv];
    const float* py = ey + ((long long)j * N + ui[sv]) * 2;
    const float* px = ex + ((long long)j * N + wi[sv]) * 2;
    float pr = py[0] * px[0] - py[1] * px[1];
    float pim = py[0] * px[1] + py[1] * px[0];
    q[i * 2] = a * pr;
    q[i * 2 + 1] = -a * pim;
}
extern "C" __global__ void psr_qm_z(const float* __restrict__ ey, const float* __restrict__ ex,
                                    const int* __restrict__ ui, const int* __restrict__ wi,
                                    const float* __restrict__ amp, float* __restrict__ q,
                                    int S, int V, int J, int N, int M, float* __restrict__ zout,
                                    long long nz)
{
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long tot = (long long)S * J * V;
    for (long long z = i; z < nz; z += (long long)gridDim.x * blockDim.x) zout[z] = 0.f;
    if (i >= tot) return;
    int v = (int)(i % V);
    long long r = i / V;
    int j = (int)(r % J);
    int s = (int)(r / J);
    long long svm = ((long long)s * V + v) * M;
    const float* eyj = ey + (long long)j * N * 2;
    const float* exj = ex + (long long)j * N * 2;
    float qr = 0.f, qi = 0.f;
    for (int m = 0; m < M; ++m) {
        float a = amp[svm + m];
        if (a == 0.f) continue;
        const float* py = eyj + (long long)ui[svm + m] * 2;
        const float* px = exj + (long long)wi[svm + m] * 2;
        float pr = py[0] * px[0] - py[1] * px[1];
        float pim = py[0] * px[1] + py[1] * px[0];
        qr = fmaf(a, pr, qr);
        qi = fmaf(a, pim, qi);
    }
    q[i * 2] = qr;
    q[i * 2 + 1] = -qi;
}
// ring (fan-beam) tap: q[s, j, v] = amp[s, v] * (Re E, -Im E), E = et[j, ui[s, v]], the
// per-job 1-D table [J, T] (both arms' k = -n1/2..n1/2, arm weight folded in)
extern "C" __global__ void psr_q1_z(const float* __restrict__ et, const int* __restrict__ ui,
                                    const float* __restrict__ amp, float* __restrict__ q,
                                    int S, int V, int J, int T, float* __restrict__ zout,
                                    long long nz)
{
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long tot = (long long)S * J * V;
    for (long long z = i; z < nz; z += (long long)gridDim.x * blockDim.x) zout[z] = 0.f;
    if (i >= tot) return;
    int v = (int)(i % V);
    long long r = i / V;
    int j = (int)(r % J);
    int s = (int)(r / J);
    int sv = s * V + v;
    float a = amp[sv];
    const float* pe = et + ((long long)j * T + ui[sv]) * 2;
    q[i * 2] = a * pe[0];
    q[i * 2 + 1] = -(a * pe[1]);
}
"""
_GPU_MOD = None
GPU_MAXJ = 8


def _gpu_module():
    global _GPU_MOD
    if _GPU_MOD is None:
        import cupy as cp
        _GPU_MOD = cp.RawModule(code=_CUDA_SRC, backend="nvrtc", options=("--std=c++14",))
        _GPU_MOD.get_function("psr_q")
        _GPU_MOD.get_function("psr_qm")
        _GPU_MOD.get_function("psr_tap")
        for name in ("psr_q_z", "psr_qm_z", "psr_q1_z"):
            _GPU_MOD.get_function(name)
    return _GPU_MOD


def phase_tables(yx: np.ndarray, n_grid: int, jscale=None, out: Optional[np.ndarray] = None
                 ) -> np.ndarray:
    """float32 ``[2, J, N, 2]``: ``exp(2 pi i k y' / N)`` (row axis) and the same for
    ``x'`` (col axis), ``k = index - N/2``; the phase reduced mod 1 in float64.
    ``jscale [J]`` (optional, float64): folded into the row-axis table of each job
    (the per-pixel image-scale ratio; None = today's tables bit for bit). ``out``: a
    float32 ``[2, J', N, 2]`` buffer (``J' >= J``) whose first J jobs are written (the
    GPU launcher's pinned staging; the same values)."""
    N = int(n_grid)
    J = int(yx.shape[0])
    k = np.arange(N, dtype=np.float64) - N // 2
    if out is None:
        out = np.empty((2, J, N, 2), dtype=np.float32)
    for a in range(2):
        p = k[None, :] * (np.asarray(yx[:, a], np.float64)[:, None] - N / 2.0) / N
        p = 2.0 * np.pi * (p - np.floor(p))
        if a == 0 and jscale is not None:
            js = np.asarray(jscale, np.float64).reshape(-1, 1)
            out[a, :J, :, 0] = np.cos(p) * js
            out[a, :J, :, 1] = np.sin(p) * js
        else:
            out[a, :J, :, 0] = np.cos(p)
            out[a, :J, :, 1] = np.sin(p)
    return out


def ring_offsets(yx: np.ndarray, n_grid: int) -> np.ndarray:
    """float64 ``[J, 2]`` fan-beam offsets of fractional pixels ``yx [J, 2]`` (row, col):
    column 0 = the EW beam offset (image COLUMN - N/2), column 1 = the NS beam offset
    (image ROW - N/2) -- annulus.py's geometry (EW beam ``i`` = column offset ``i``)."""
    yx = np.asarray(yx, np.float64).reshape(-1, 2)
    h = float(int(n_grid) // 2)
    return np.stack([yx[:, 1] - h, yx[:, 0] - h], axis=1)


def ring_tables(off: np.ndarray, n1: int, arm_w=(1.0, 1.0), out: Optional[np.ndarray] = None
                ) -> np.ndarray:
    """float32 ``[J, 2 (n1 + 1), 2]``: per job, arm ``a`` and signed 1-D frequency
    ``k = -n1/2..n1/2`` (column ``a (n1 + 1) + k + n1/2``) the phasor ``arm_w[a] exp(2 pi i
    k off[j, a] / n1)``, the phase reduced mod 1 in float64 as :func:`phase_tables`.
    ``off [J, 2]``: :func:`ring_offsets`. ``out``: a ``[J', T, 2]`` buffer, ``J' >= J``."""
    n1 = int(n1)
    nh = n1 // 2
    off = np.asarray(off, np.float64).reshape(-1, 2)
    J = off.shape[0]
    if out is None:
        out = np.empty((J, 2 * (n1 + 1), 2), dtype=np.float32)
    k = np.arange(-nh, nh + 1, dtype=np.float64)
    for a in range(2):
        p = k[None, :] * off[:, a][:, None] / n1
        p = 2.0 * np.pi * (p - np.floor(p))
        w = float(arm_w[a])
        sl = slice(a * (n1 + 1), (a + 1) * (n1 + 1))
        out[:J, sl, 0] = np.cos(p) * w
        out[:J, sl, 1] = np.sin(p) * w
    return out


def ring_phasors(geom: "RingTapGeom", yx: np.ndarray) -> np.ndarray:
    """``q [S, J, V, 2]`` float32 of the ring tap at fractional pixels ``yx [J, 2]``: the
    GPU's ``psr_q1_z`` on the host, operation for operation (float32 ``amp * table``), so
    the CPU and GPU ring phasors are identical."""
    tab = ring_tables(ring_offsets(yx, geom.n_grid), geom.n1, geom.arm_w)    # [J, T, 2]
    a = geom.amp.astype(np.float32)                                          # [S, V]
    e = tab[:, geom.ui, :]                                                   # [J, S, V, 2]
    q = np.empty((a.shape[0], tab.shape[0], a.shape[1], 2), dtype=np.float32)
    q[..., 0] = a[:, None, :] * np.moveaxis(e[..., 0], 0, 1)
    q[..., 1] = -(a[:, None, :] * np.moveaxis(e[..., 1], 0, 1))
    return q


class GpuTapLauncher:
    """Persistent launch state of the GPU tap for one (tables, device, code ring, rows):
    pinned table staging (double buffered), device tables / phasors / output, cached
    kernel handles and raw-pointer arguments. A cycle's tap of one DM is ONE table H2D
    and TWO kernel launches per 8 jobs (the phasors with the output zeroing fused in,
    then the row sum), with no device or pinned allocation and no per-call cupy views.

    Why (x2/fu-psr, RESULTS §9.10): the old path made ~15 GIL-releasing torch / cupy
    calls per DM batch (pin_memory, H2D, zeros, empty, 2 contiguous, 2 launches with 9
    cupy array views, D2H, events). Each release lets another thread hold the GIL for up
    to the switch interval before the cycle thread gets it back, which is how a ~1 ms
    tap read 4-14 ms of host time live. The kernels' arithmetic is the old path's: ``q``
    is bit-identical, the output differs only by the fp32 atomics order (as run to run).

    The returned output is a device VIEW, valid until the next launch on this launcher;
    callers copy it out on the same stream before relaunching (``gpu_backend``)."""

    def __init__(self, geom, codes, n: int, jcap: int) -> None:
        import torch

        self.dev = codes.device
        self.S, self.V, self.R, _ = (int(v) for v in codes.shape)
        self.n = int(n)
        self.jcap = max(1, int(jcap))
        self.ring = getattr(geom, "kind", "box") == "ring"
        self.geom = geom
        if self.ring:
            self.T = 2 * (int(geom.n1) + 1)
            tshape = (self.jcap, self.T, 2)
        else:
            self.N = int(geom.n_grid)
            tshape = (2, self.jcap, self.N, 2)
        self.tab_pin = [torch.empty(tshape, dtype=torch.float32).pin_memory() for _ in range(2)]
        self.tab_np = [t.numpy() for t in self.tab_pin]
        self.tab_guard: list = [None, None]  # event after the slot's last H2D (None = free)
        self.slot = 0
        self.tab_dev = torch.empty(tshape, dtype=torch.float32, device=self.dev)
        self.q_dev = torch.empty((self.S, GPU_MAXJ, self.V, 2), dtype=torch.float32,
                                 device=self.dev)
        self.out_dev = torch.empty(self.S * self.jcap * self.n, dtype=torch.float32,
                                   device=self.dev)
        self.codes = codes
        mod = _gpu_module()
        self.f_tap = mod.get_function("psr_tap")
        u64 = np.uint64
        if self.ring:
            ui, amp = geom.gpu_tables(self.dev)
            self.f_q = mod.get_function("psr_q1_z")
            self._static = (ui, amp)
            self.p_ui, self.p_amp = u64(ui.data_ptr()), u64(amp.data_ptr())
        else:
            ui, wi, amp = geom.gpu_tables(self.dev)
            self.M = int(geom.n_slots)
            self.f_q = mod.get_function("psr_q_z" if self.M == 1 else "psr_qm_z")
            self._static = (ui, wi, amp)
            self.p_ui, self.p_wi, self.p_amp = (u64(ui.data_ptr()), u64(wi.data_ptr()),
                                                u64(amp.data_ptr()))
        self.p_codes = u64(codes.data_ptr())
        self.p_tab = int(self.tab_dev.data_ptr())
        self.p_q = u64(self.q_dev.data_ptr())
        self.p_out = u64(self.out_dev.data_ptr())
        self._cstreams: dict = {}
        self.counters = dict(launches=0, staging_fallbacks=0)

    def matches(self, codes, n: int, J: int) -> bool:
        return (codes.data_ptr() == int(self.p_codes) and tuple(int(v) for v in codes.shape[:3])
                == (self.S, self.V, self.R) and int(n) == self.n and int(J) <= self.jcap)

    def _cstream(self, stream):
        import cupy as cp

        key = int(stream.cuda_stream)
        cs = self._cstreams.get(key)
        if cs is None:
            cs = self._cstreams[key] = cp.cuda.ExternalStream(key)
        return cs

    def _stage(self, yx: np.ndarray, jscale):
        """Host tables into a free pinned slot. Never waits: a slot whose last H2D has not
        completed (not expected: the engine syncs every cycle and the slots alternate)
        falls back to a fresh pinned buffer, counted."""
        import torch

        b = self.slot
        self.slot ^= 1
        g = self.tab_guard[b]
        pin, buf = self.tab_pin[b], self.tab_np[b]
        if g is not None and not g.query():
            pin = torch.empty_like(self.tab_pin[b]).pin_memory()
            buf = pin.numpy()
            self.counters["staging_fallbacks"] += 1
        if self.ring:
            ring_tables(ring_offsets(yx, self.geom.n_grid), self.geom.n1, self.geom.arm_w,
                        out=buf)
        else:
            phase_tables(yx, self.N, jscale, out=buf)
        return b, pin

    def launch(self, yx: np.ndarray, t0: int, n: int, *, jscale=None, vchunk: int = 96,
               guard_event=None):
        """Enqueue the tap of rows ``[t0, t0 + n)`` for the jobs at ``yx [J, 2]`` on the
        CURRENT torch stream; returns the ``[S, J, n]`` float32 device view.
        ``guard_event``: "caller" = the caller records an event after its D2H of the output
        and hands it to :meth:`set_guard`; None = the launcher records its own guard."""
        import torch

        J = int(yx.shape[0])
        if J > self.jcap or int(n) != self.n:
            raise ValueError(f"launcher for {self.jcap} jobs x {self.n} rows, got {J} x {n}")
        S, V, R = self.S, self.V, self.R
        stream = torch.cuda.current_stream(self.dev)
        cs = self._cstream(stream)
        b, pin = self._stage(yx, jscale)
        self.tab_dev.copy_(pin, non_blocking=True)
        i32, u64 = np.int32, np.uint64
        for j0 in range(0, J, GPU_MAXJ):
            jn = min(GPU_MAXJ, J - j0)
            tot = S * jn * V
            grid = ((tot + 255) // 256,)
            nz = np.int64(S * J * int(n) if j0 == 0 else 0)
            if self.ring:
                p_t = u64(self.p_tab + j0 * self.T * 8)
                self.f_q(grid, (256,), (p_t, self.p_ui, self.p_amp, self.p_q, i32(S), i32(V),
                                        i32(jn), i32(self.T), self.p_out, nz), stream=cs)
            else:
                p_ey = u64(self.p_tab + j0 * self.N * 8)
                p_ex = u64(self.p_tab + (self.jcap + j0) * self.N * 8)
                if self.M == 1:
                    self.f_q(grid, (256,), (p_ey, p_ex, self.p_ui, self.p_wi, self.p_amp,
                                            self.p_q, i32(S), i32(V), i32(jn), i32(self.N),
                                            self.p_out, nz), stream=cs)
                else:
                    self.f_q(grid, (256,), (p_ey, p_ex, self.p_ui, self.p_wi, self.p_amp,
                                            self.p_q, i32(S), i32(V), i32(jn), i32(self.N),
                                            i32(self.M), self.p_out, nz), stream=cs)
            self.f_tap(((int(n) + 127) // 128, S, (V + vchunk - 1) // vchunk), (128,),
                       (self.p_codes, self.p_q, self.p_out, i32(S), i32(V), i32(R), i32(jn),
                        i32(J), i32(j0), np.int64(t0), i32(n), i32(vchunk)), stream=cs)
        if guard_event is None:
            ev = torch.cuda.Event()
            ev.record(stream)
            self.tab_guard[b] = ev
        else:
            self.tab_guard[b] = None if guard_event == "caller" else guard_event
        self.counters["launches"] += 1
        return self.out_dev[:S * J * int(n)].view(S, J, int(n))

    def set_guard(self, event) -> None:
        """Guard the table slot of the LAST launch with ``event`` (recorded after it)."""
        self.tab_guard[self.slot ^ 1] = event


def tap_launcher(geom, codes, n: int, jcap: int) -> GpuTapLauncher:
    """The geometry's cached :class:`GpuTapLauncher` for this code ring / row count (a new
    one when the ring, the row count or the needed job capacity changed)."""
    key = ("launcher", str(codes.device))
    ln = geom.dev.get(key)
    if ln is None or not ln.matches(codes, n, jcap):
        cap = max(int(jcap), ln.jcap if ln is not None else 0)
        ln = geom.dev[key] = GpuTapLauncher(geom, codes, n, cap)
    return ln


_AUTO = object()


def gpu_tap(codes, geom, yx: np.ndarray, t0: int, n: int, *, vchunk: int = 96,
            jscale=_AUTO, jcap: Optional[int] = None, guard_event=None):
    """The GPU tap (current torch stream): ``[S, J, n]`` float32 device tensor, the same
    numbers as :func:`tap_phasors` + :func:`tap_rows` (box) or :func:`ring_phasors` +
    :func:`tap_rows` (ring) in fp32 (the ``v`` sum in chunks with atomics, so the order
    differs). No host sync, no copy of the codes, no allocation after the first call
    (:class:`GpuTapLauncher`). ``jscale [J]``: per-job image-scale ratio (None = 1),
    folded into the phase tables; default ``geom.ratio_at(yx)`` (the engine's per-pixel
    scale map; None for a ring geometry). ``jcap``: launcher job capacity (default J).
    The result is a VIEW of the launcher's output, valid until the next call with this
    geometry and code ring."""
    yx = np.ascontiguousarray(yx, dtype=np.float64).reshape(-1, 2)
    J = int(yx.shape[0])
    if jscale is _AUTO:
        jscale = geom.ratio_at(yx)
    ln = tap_launcher(geom, codes, int(n), max(J, int(jcap or 0)))
    return ln.launch(yx, int(t0), int(n), jscale=jscale, vchunk=vchunk, guard_event=guard_event)


def _fill_inactive(r: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """``r`` with every ``~ok`` pixel set from its active 4-neighbours (mean), grown
    pass by pass (the edge ring is a few pixels; the DC hole one)."""
    r = np.where(ok, r, 0.0)
    ok = ok.copy()
    for _ in range(r.shape[0]):
        if ok.all():
            break
        acc = np.zeros_like(r)
        cnt = np.zeros_like(r)
        for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
            acc += np.roll(np.where(ok, r, 0.0), sh, axis=ax)
            cnt += np.roll(ok.astype(np.float64), sh, axis=ax)
        new = (~ok) & (cnt > 0)
        if not new.any():
            break
        r = np.where(new, acc / np.maximum(cnt, 1.0), r)
        ok = ok | new
    return np.where(ok, r, 1.0)


def _host(x):
    """A torch tensor (any device) as numpy; anything else unchanged."""
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        return x.detach().cpu().numpy()
    return x


def pixel_scale_map(st, n_grid: int):
    """``(scale_ref, ratio)`` of a DM state: the engine's per-pixel image scale is
    ``scale_ref * ratio[row, col]``. ``ratio`` is None when the map is uniform (today:
    ``mask_scaled = mask * image_scale`` with ``|mask|`` 1 or 0 -- the tap then uses
    the scalar ``image_scale``, bit-identical); else a float64 ``[N, N]`` map
    (``|mask_scaled| / f32(image_scale)`` on the active pixels, the masked edge ring
    and DC pixel filled from their neighbours: the tap keeps those visible).
    Accepts the KB noise-flattening forms of gridkern PLAN.md K4: ``mask_scaled``
    ``[N, N]`` or flat ``[N*N]`` per pixel, ``image_scale`` scalar or per pixel."""
    N = int(n_grid)
    isc = np.asarray(_host(getattr(st, "image_scale", 1.0)), dtype=np.float64)
    if isc.ndim > 0 and isc.size == N * N:
        m = isc.reshape(N, N)
        ok = np.isfinite(m) & (m > 0)
        if not ok.any():
            raise ValueError("per-pixel image_scale has no positive pixel")
        ref = float(np.median(m[ok]))
        r = _fill_inactive(m / ref, ok)
        return ref, (None if np.all(r == 1.0) else r)
    if isc.ndim > 0:
        if isc.size != 1:
            raise ValueError(f"image_scale of {isc.size} values for an {N}x{N} image")
        isc = isc.reshape(())
    ref = float(isc)
    ms = getattr(st, "mask_scaled", None)
    if ms is None:
        return ref, None
    ms = np.asarray(_host(ms), dtype=np.float32)
    if ms.size != N * N:
        if ms.size == 1:
            return ref, None
        raise ValueError(f"mask_scaled of {ms.size} values for an {N}x{N} image")
    am = np.abs(ms.reshape(N, N)).astype(np.float64)
    ok = am > 0
    if not ok.any():
        raise ValueError("mask_scaled has no active pixel")
    r = am / float(np.float32(ref))
    if np.all(r[ok] == 1.0):
        return ref, None
    return ref, _fill_inactive(r, ok)


@dataclass
class DmTapGeom:
    """Static per-DM tap tables from the owner CSR + decode constants.

    One cell per value (nearest, today): ``U, W, amp`` are ``[S, V]``. Multi-cell
    footprints (KB owner kernel): ``[S, V, M]`` (:func:`.footprint.csr_footprints`;
    ``amp`` 0 for unused slots)."""

    U: np.ndarray            # [S, V] or [S, V, M] float64 signed row-axis frequency (cells)
    W: np.ndarray            # [S, V] or [S, V, M] float64 signed col-axis frequency (cells)
    amp: np.ndarray          # c_v * w_v * a_vk * image_scale / N^2 (0 = unused)
    n_grid: int
    image_scale: float
    ratio: Optional[np.ndarray] = None      # [N, N] per-pixel scale / image_scale (None = 1)
    owner_id: Optional[str] = None
    dev: dict = field(default_factory=dict)     # device copies (torch)
    kind = "box"

    @property
    def n_slots(self) -> int:
        return 1 if self.U.ndim == 2 else int(self.U.shape[2])

    @classmethod
    def build(cls, st, fp_cache: Optional[dict] = None) -> "DmTapGeom":
        inp = st.inp
        csr = inp.csr
        N = int(csr.n_grid)
        V = int(np.asarray(inp.c_v).shape[1])
        key = (id(csr), V)
        fp = fp_cache.get(key) if fp_cache is not None else None
        if fp is None:
            fp = csr_footprints(csr, V)
            if fp_cache is not None:
                fp_cache[key] = fp          # (a cache local to one set-up: csrs alive)
        cw = np.asarray(inp.c_v, np.float64) * np.asarray(inp.weights(), np.float64)
        # the engine decodes in fp32: ((code * f32(c)) * f32(w)); fold both into amp
        scale, ratio = pixel_scale_map(st, N)
        amp_v = np.where(fp.has, cw * (scale / float(N * N)), 0.0)
        if fp.n_slots == 1:
            # one cell per value: today's [S, V] tables (a == 1.0 exactly for nearest)
            U = np.ascontiguousarray(fp.U[..., 0])
            W = np.ascontiguousarray(fp.W[..., 0])
            amp = amp_v * fp.a[..., 0]
        else:
            U, W = fp.U, fp.W
            amp = amp_v[..., None] * fp.a
        return cls(U=U, W=W, amp=amp, n_grid=N, image_scale=scale, ratio=ratio,
                   owner_id=getattr(csr, "owner_id", None))

    def ratio_at(self, yx: np.ndarray) -> Optional[np.ndarray]:
        """Per-job ``[J]`` image-scale ratio at fractional pixels ``yx [J, 2]``
        (bilinear; exact at integer pixels), or None for a uniform map."""
        if self.ratio is None:
            return None
        N = self.n_grid
        yx = np.asarray(yx, np.float64).reshape(-1, 2)
        y = np.clip(yx[:, 0], 0.0, N - 1.0)
        x = np.clip(yx[:, 1], 0.0, N - 1.0)
        y0 = np.minimum(np.floor(y).astype(np.int64), N - 2)
        x0 = np.minimum(np.floor(x).astype(np.int64), N - 2)
        fy, fx = y - y0, x - x0
        r = self.ratio
        out = ((1 - fy) * ((1 - fx) * r[y0, x0] + fx * r[y0, x0 + 1])
               + fy * ((1 - fx) * r[y0 + 1, x0] + fx * r[y0 + 1, x0 + 1]))
        return out

    def gpu_tables(self, device):
        """``(ui, wi, amp)`` device int32 / int32 / float32 ``[S, V]`` (``[S, V, M]``
        multi-cell) for :func:`gpu_tap`."""
        import torch

        key = "g:" + str(device)
        if key not in self.dev:
            h = self.n_grid // 2
            self.dev[key] = (
                torch.as_tensor((self.U + h).astype(np.int32), device=device).contiguous(),
                torch.as_tensor((self.W + h).astype(np.int32), device=device).contiguous(),
                torch.as_tensor(self.amp.astype(np.float32), device=device).contiguous())
        return self.dev[key]

    def tensors(self, device):
        import torch

        key = str(device)
        if key not in self.dev:
            self.dev[key] = tuple(torch.as_tensor(a, dtype=torch.float64, device=device)
                                  for a in (self.U, self.W, self.amp))
        return self.dev[key]


@dataclass
class RingTapGeom:
    """Static per-DM tables of the RING tap: the annulus's per-arm 1-D fan beams
    (``annulus.py`` R1/R2) evaluated per stream, before the stage-2 shifts, at the
    pulsar's fractional 1-D offsets. For a value ``v`` on arm ``a`` at signed 1-D cell
    ``k_v`` (the annulus CSR: a ``conj`` entry at cell ``|k|`` is ``k = -|k|``) the K1 ->
    ``irfft(n1)`` -> offset ``i`` chain is exactly

        beam_a(i) = sum_v c_v Re(val_v exp(2 pi i k_v i / n1)) / (n1 sigma_arm[a])

    with ``c_v = 1`` except ``|k_v| = n1/2`` (``c = 1/2``: irfft's real Nyquist line);
    the ``(-1)^k`` checkerboard cancels the ``n1/2`` output shift. ``i`` is the EW beam
    offset (image column - N/2) for EW values and the NS beam offset (row - N/2) for NS
    values; values on neither arm have ``amp = 0``. The written channel value is the
    annulus PAIR statistic's linear combination ``aw * EW + bw * NS`` (``arm_w``; natural
    weights ``sqrt(a2), sqrt(b2)`` normalised, unit noise): the best linear
    combination of the two arms' independent noise, so the stage-2 sum of the channels
    at a beam position is the annulus co-add (0.711 of the box image S/N at a beam
    centre). ``arm_w = (1, 0)`` / ``(0, 1)`` give the single arms (tests)."""

    ui: np.ndarray           # [S, V] int32 table column a (n1 + 1) + k + n1/2 (0 unused)
    amp: np.ndarray          # [S, V] float64 c_v w_v c / (n1 sigma_arm[a]) (0 = unused)
    k: np.ndarray            # [S, V] int64 signed 1-D frequency (0 unused)
    arm: np.ndarray          # [S, V] int8 0 EW, 1 NS, -1 unused
    n1: int
    n_grid: int
    arm_w: tuple
    sigma_arm: tuple
    expected_ratio: float
    pattern_id: str = ""
    dev: dict = field(default_factory=dict)
    kind = "ring"
    n_slots = 1
    ratio = None
    image_scale = 1.0

    @property
    def owner_id(self) -> str:
        return self.pattern_id

    @classmethod
    def build(cls, st, ann=None, *, arm_w=None) -> "RingTapGeom":
        inp = st.inp
        ann = ann if ann is not None else getattr(inp, "annulus", None)
        if ann is None:
            raise ValueError("no annulus inputs on this DM (the ring tap needs --annulus "
                             "shadow|emit: AnnulusInputs)")
        csr = ann.csr
        n1 = int(ann.n1)
        nh = n1 // 2
        S = int(np.asarray(inp.c_v).shape[0])
        V = int(np.asarray(inp.c_v).shape[1])
        ne = np.diff(np.asarray(csr.cell_ptr, dtype=np.int64))
        cell = np.repeat(np.arange(csr.n_active), ne)
        s = np.asarray(csr.ent_stream, np.int64)
        v = np.asarray(csr.ent_value, np.int64)
        if s.size and (s.max() >= S or v.max() >= V or s.min() < 0 or v.min() < 0):
            raise ValueError("annulus CSR: entry (stream, value) outside [S, V]")
        a = np.asarray(ann.cell_arm, np.int64)[cell]
        kk = np.asarray(ann.cell_k, np.int64)[cell]
        ks = np.where(np.asarray(csr.ent_conj).astype(bool), -kk, kk)
        k = np.zeros((S, V), np.int64)
        arm = np.full((S, V), -1, np.int8)
        k[s, v] = ks
        arm[s, v] = a
        if not (np.array_equal(k[s, v], ks) and np.array_equal(arm[s, v], a)):
            raise ValueError("annulus CSR: a value with two different 1-D cells")
        used = arm >= 0
        c = np.where(np.abs(k) == nh, 0.5, 1.0)
        sig = np.asarray(ann.sigma_arm, np.float64)
        cw = np.asarray(inp.c_v, np.float64) * np.asarray(inp.weights(), np.float64)
        amp = np.where(used, cw * c / (n1 * sig[np.maximum(arm, 0)]), 0.0)
        ui = np.where(used, arm.astype(np.int64) * (n1 + 1) + k + nh, 0).astype(np.int32)
        aw = (float(ann.aw), float(ann.bw)) if arm_w is None else tuple(float(x) for x in arm_w)
        return cls(ui=ui, amp=amp, k=k, arm=arm, n1=n1, n_grid=int(ann.n_grid), arm_w=aw,
                   sigma_arm=tuple(float(x) for x in sig),
                   expected_ratio=float(ann.expected_ratio),
                   pattern_id=str(getattr(ann, "pattern_id", "")))

    def ratio_at(self, yx: np.ndarray) -> None:
        return None

    def gpu_tables(self, device):
        """``(ui, amp)`` device int32 / float32 ``[S, V]``."""
        import torch

        key = "g:" + str(device)
        if key not in self.dev:
            self.dev[key] = (torch.as_tensor(self.ui, device=device).contiguous(),
                             torch.as_tensor(self.amp.astype(np.float32),
                                             device=device).contiguous())
        return self.dev[key]

    def meta(self) -> dict:
        return dict(n1=self.n1, arm_weights=list(self.arm_w), sigma_arm=list(self.sigma_arm),
                    expected_ratio=self.expected_ratio, pattern_id=self.pattern_id)


class FailedTap:
    """Stand-in for a tap whose set-up failed (``start_psr_tap``): the engine's
    per-cycle call is a no-op and :meth:`status` carries the error, so the half's
    mon payload shows ``psrtrack.error`` while the search runs on."""

    def __init__(self, error: str) -> None:
        self.error = str(error)

    def on_cycle(self, engine, k: int) -> None:
        return None

    def start(self) -> None:
        return None

    def stop(self, timeout_s: float = 0.0) -> None:
        return None

    def status(self) -> dict:
        return dict(enabled=False, error=self.error, jobs_recording=0)


# ---------------------------------------------------------------------------
# job bookkeeping
# ---------------------------------------------------------------------------


def _kernel_label(owner_kernel, engine=None) -> str:
    """The owner kernel's label (``OwnerKernel.label()``, e.g. "nearest",
    "kb1.75x1.75b2.69,3.06"): the explicit argument (a label or an ``OwnerKernel``),
    else the engine's / its config's ``owner_kernel``, else from the CSRs ("nearest"
    when no DM carries ``ent_weight``)."""
    for k in (owner_kernel, getattr(engine, "owner_kernel", None),
              getattr(getattr(engine, "cfg", None), "owner_kernel", None)):
        if k is None or k == "":
            continue
        lab = getattr(k, "label", None)
        return str(lab() if callable(lab) else k)
    states = getattr(engine, "states", {}) or {}
    if all(getattr(st.inp.csr, "ent_weight", None) is None for st in states.values()):
        return "nearest"
    ids = sorted({str(getattr(st.inp.csr, "owner_id", None) or "") for st in states.values()})
    return "kb?" + (":" + ",".join(i for i in ids if i) if any(ids) else "")


@dataclass
class TapConfig:
    out_dir: str = "/home/ubuntu/data/psrtrack"
    #: per-cycle tap cost (host or GPU, ms) above which the cycle is counted in
    #: ``over_budget_cycles`` (telemetry only: lag, not this, pauses the tap; the
    #: GPU time is inflated by anything else on the GPU, e.g. a cutout build)
    budget_ms: float = 3.0
    #: pause the tap while the half's ring lag is above this (normal 190-260 ms;
    #: C2 cutout builds push it to 1-3 s for a few seconds), resume once it is
    #: back under ``resume_lag_ms``
    budget_lag_ms: float = 600.0
    resume_lag_ms: float = 400.0
    max_jobs: int = 8
    queue_items: int = 256              # writer queue (cycle batches); full -> rows dropped
    positions_every_s: float = 1.0
    status_every_s: float = 5.0
    track_slack_s: float = 15.0
    track_max_gap_s: float = 60.0
    max_tmp_bytes: int = 32 << 20


@dataclass
class JobRun:
    job: TrackJob
    d: int
    state: str = "recording"
    error: str = ""
    path: Optional[Path] = None
    row_first: Optional[int] = None
    tstart: float = 0.0
    tsamp: float = 0.0
    next_row: Optional[int] = None      # writer side: next row expected in the file
    n_samples: int = 0
    n_valid_chan: Optional[np.ndarray] = None
    n_nodata_chan: Optional[np.ndarray] = None   # ring-valid but all-zero (NO_DATA) samples
    gap_rows: int = 0
    dropped_rows: int = 0               # queue-full drops (zero-filled)
    paused_cycles: int = 0              # cycles the tap paused on ring lag (zero-filled gap)
    tap_ms_max: float = 0.0
    positions: list = field(default_factory=list)
    last_pos_mjd: float = -1e30
    last_status: float = 0.0
    finished: bool = False              # writer closed it (beam.json + DONE written)
    write_error: str = ""               # set by the writer thread; the cycle thread fails the job
    writer: Optional[FilterbankWriter] = None
    meta: dict = field(default_factory=dict)
    #: writer side: ``[[first sample, n samples, "box" | "ring" | "gap"], ...]`` of beam.fil
    segments: list = field(default_factory=list)
    rows_by_src: dict = field(default_factory=dict)       # src -> samples written

    def add_segment(self, src: str, n: int) -> None:
        if n <= 0:
            return
        self.rows_by_src[src] = self.rows_by_src.get(src, 0) + int(n)
        if self.segments and self.segments[-1][2] == src:
            self.segments[-1][1] += int(n)
        else:
            self.segments.append([int(self.n_samples), int(n), src])


class PsrTap:
    """The half's pulsar track tap; the engine calls :meth:`on_cycle` per cycle."""

    def __init__(self, engine, *, cfg: Optional[TapConfig] = None, sid: int, g: int,
                 host: str, cell_rad: float, mjd_of_native: Callable,
                 jobs: Callable, publish: Optional[Callable[[str, dict], None]] = None,
                 lag_fn: Optional[Callable[[], tuple]] = None,
                 owner_kernel: Optional[str] = None, opoint: Optional[str] = None) -> None:
        self.eng = engine
        self.cfg = cfg or TapConfig()
        self.sid, self.g, self.host = int(sid), int(g), str(host)
        self.cell = float(cell_rad)
        self.N = int(engine.cfg.n_grid)
        self.mjd_of_native = mjd_of_native
        self.jobs_source = jobs
        self.publish_fn = publish
        self.lag_fn = lag_fn
        self.geom: Dict[int, DmTapGeom] = {}
        self.geom_errors: Dict[int, str] = {}     # DM -> set-up error (its jobs fail loudly)
        self.opoint = str(opoint) if opoint else ""
        self.owner_kernel = _kernel_label(owner_kernel, engine)
        self.runs: Dict[str, JobRun] = {}         # recording (cycle thread owns the set)
        self.seen: Dict[str, str] = {}            # job_id -> final state on this half
        self.refs_mhz = self._ref_freqs_mhz()
        # writer: bounded data queue + always-accepted control items, FIFO
        self._q: deque = deque()
        self._n_data = 0
        self._cv = threading.Condition()
        self._stop = False
        self._writer: Optional[threading.Thread] = None
        # timing / drop policy
        self._pend_ev: list = []                  # previous cycle's (start, end) CUDA events
        self.last_host_ms = 0.0
        self.last_gpu_ms = 0.0
        self.last_lag_ms = 0.0
        self.paused = False
        self._seeks0: Optional[int] = None
        self.counters = dict(cycles=0, errors=0, dropped_rows=0, over_budget_cycles=0,
                             pauses=0, paused_cycles=0, seeks=0, dropped_max_jobs=0,
                             cancelled=0, done=0, failed=0, dropped=0)
        self._last_err_log = 0.0
        # static tables for every owned DM up front (and on the device: no H2D
        # of them, and no first-use sync, inside a cycle)
        gpu = getattr(engine, "_gpu", None)
        fp_cache: dict = {}                       # DMs share one CSR: footprints once
        for d, st in engine.states.items():
            try:
                self.geom[d] = DmTapGeom.build(st, fp_cache=fp_cache)
                if gpu is not None:
                    self.geom[d].gpu_tables(gpu.dev)
            except Exception as exc:                       # noqa: BLE001 -- loud, per DM
                self.geom.pop(d, None)
                self.geom_errors[d] = f"DM {d} tap tables: {exc!r}"
                _LOG.error("psrtrack: %s (its jobs will fail)", self.geom_errors[d],
                           exc_info=True)
        if not self.geom:
            raise RuntimeError("psrtrack: no DM tap tables: " + "; ".join(
                self.geom_errors.values()))
        self.n_slots = max(g.n_slots for g in self.geom.values())
        # ring (fan-beam) tap tables for every DM carrying annulus inputs (x2/fu-psr);
        # a DM without them fails its ring jobs loudly, box jobs are unaffected
        self.ring_geom: Dict[int, RingTapGeom] = {}
        self.ring_errors: Dict[int, str] = {}
        rcache: dict = {}
        for d, st in engine.states.items():
            ann = getattr(st.inp, "annulus", None)
            if ann is None:
                self.ring_errors[d] = f"DM {d}: no annulus inputs (ring jobs need --annulus)"
                continue
            try:
                key = (id(ann), id(st.inp))
                rg = rcache.get(key)
                if rg is None:
                    rg = rcache[key] = RingTapGeom.build(st, ann)
                self.ring_geom[d] = rg
                if gpu is not None:
                    rg.gpu_tables(gpu.dev)
            except Exception as exc:                       # noqa: BLE001 -- loud, per DM
                self.ring_errors[d] = f"DM {d} ring tables: {exc!r}"
                _LOG.error("psrtrack: %s (its ring jobs will fail)", self.ring_errors[d],
                           exc_info=True)
        if gpu is not None:
            _gpu_module()                                  # NVRTC compile before the first cycle
            try:
                self._gpu_warmup(gpu)
            except Exception:                              # noqa: BLE001
                _LOG.warning("psrtrack: GPU tap warm-up failed", exc_info=True)

    @property
    def jcap(self) -> int:
        return max(1, int(self.cfg.max_jobs))

    def _gpu_warmup(self, gpu) -> None:
        """One tap per owned DM and kind at the full job capacity, before the first cycle:
        the launcher's device / pinned allocations (a cudaMalloc syncs the device) and
        kernel loads happen here, not inside a live cycle (G2: first tap 2.5-8 ms)."""
        J = self.jcap
        for d, st in self.eng.states.items():
            for g in (self.geom.get(d), self.ring_geom.get(d)):
                if g is None:
                    continue
                yx = np.full((J, 2), self.N / 2.0)
                _host, (_e0, e1) = gpu.psr_tap(st, g, yx, 0, int(st.spec.hop), jcap=J)
                e1.synchronize()

    # ------------------------------------------------------------------
    def _ref_freqs_mhz(self) -> np.ndarray:
        from ..plan import subband_ref_freqs_GHz

        ex = getattr(self.eng.plan, "extra", {}) or {}
        S = int(self.eng.plan.n_stream)
        n_sub = int(ex.get("n_sub", max(1, S // 16)))
        csf = int(ex.get("chan_sum_factor", 2))
        refs = np.asarray(subband_ref_freqs_GHz(csf, n_sub), dtype=np.float64).reshape(-1) * 1e3
        if refs.size != S:
            raise ValueError(f"{refs.size} reference frequencies for {S} streams")
        return refs

    def start(self) -> None:
        if self._writer is None:
            self._writer = threading.Thread(target=self._writer_loop, daemon=True,
                                            name=f"x2-psrtrack-w{self.g}")
            self._writer.start()

    def stop(self, timeout_s: float = 20.0) -> None:
        """Close every recording job (state ``failed``: the half stopped), drain the writer."""
        for jid in list(self.runs):
            self._finish(jid, "failed", "search half stopped")
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if self._writer is not None:
            self._writer.join(timeout_s)
        else:
            self._drain()

    def status(self) -> dict:
        """For the half's mon key (another thread: copies, never iterates live state)."""
        return dict(jobs_recording=len(self.runs), tap_host_ms=round(self.last_host_ms, 3),
                    tap_gpu_ms=round(self.last_gpu_ms, 3), queue=self._n_data,
                    paused=bool(self.paused), lag_ms=round(self.last_lag_ms, 1),
                    enabled=True, error="; ".join(self.geom_errors.values()),
                    owner_kernel=self.owner_kernel, n_slots=int(self.n_slots),
                    # psrfold posts schema-2 (ring / mixed) jobs only when every half says so
                    ring=bool(self.ring_geom), schemas=list(SCHEMAS),
                    ring_error="; ".join(self.ring_errors.values()) if not self.ring_geom
                    else "", code_version=TAP_CODE_VERSION, **dict(self.counters))

    # ------------------------------------------------------------------
    def on_cycle(self, engine, k: int) -> None:
        """Run the tap for cycle ``k``. Never raises."""
        a = time.perf_counter()
        try:
            self.counters["cycles"] += 1
            self._harvest_timing()
            self._policy()
            self._refresh(int(k))
            if self.runs:
                if self.paused:
                    self._paused_cycle()
                else:
                    self._tap(int(k))
        except Exception as exc:                           # noqa: BLE001
            self.counters["errors"] += 1
            now = time.monotonic()
            if now - self._last_err_log > 30.0:
                self._last_err_log = now
                _LOG.warning("psrtrack tap: cycle %d failed: %r", k, exc, exc_info=True)
        finally:
            self.last_host_ms = 1e3 * (time.perf_counter() - a)
            ms = max(self.last_host_ms, self.last_gpu_ms)
            for r in self.runs.values():
                r.tap_ms_max = max(r.tap_ms_max, ms)

    # -- timing + drop policy -------------------------------------------
    def _harvest_timing(self) -> None:
        if not self._pend_ev:
            self.last_gpu_ms = 0.0
            return
        tot, done = 0.0, True
        for e0, e1 in self._pend_ev:
            if e1.query():                                 # never waits
                tot += float(e0.elapsed_time(e1))
            else:
                done = False
        self._pend_ev = []
        # not finished one cycle later = it is costing the next cycle: count it over budget
        self.last_gpu_ms = tot if done else max(tot, 2.0 * float(self.cfg.budget_ms))

    def _policy(self) -> None:
        """Pause / resume the tap on the half's ring lag (hysteresis). Never drops a job:
        a paused tap costs the cycle nothing, and its rows become a zero-filled gap."""
        cfg = self.cfg
        lag_ms, seeks = 0.0, None
        if self.lag_fn is not None:
            try:
                lag_ms, seeks = self.lag_fn()
            except Exception:                              # noqa: BLE001
                lag_ms, seeks = 0.0, None
        lag_ms = float(lag_ms)
        self.last_lag_ms = lag_ms
        if self.runs and max(self.last_host_ms, self.last_gpu_ms) > float(cfg.budget_ms):
            self.counters["over_budget_cycles"] += 1
        if seeks is not None:
            if self._seeks0 is not None and int(seeks) > self._seeks0:
                self.counters["seeks"] += 1                # skipped rows: zero-filled gap
            self._seeks0 = int(seeks)
        if not self.paused and lag_ms > float(cfg.budget_lag_ms):
            self.paused = True
            self.counters["pauses"] += 1
            if self.runs:
                _LOG.info("psrtrack: pausing %d job(s): ring lag %.0f ms > %.0f ms (last tap "
                          "%.1f ms)", len(self.runs), lag_ms, cfg.budget_lag_ms,
                          max(self.last_host_ms, self.last_gpu_ms))
        elif self.paused and lag_ms <= float(cfg.resume_lag_ms):
            self.paused = False
            if self.runs:
                _LOG.info("psrtrack: resuming %d job(s): ring lag %.0f ms", len(self.runs), lag_ms)

    def _paused_cycle(self) -> None:
        self.counters["paused_cycles"] += 1
        now = time.monotonic()
        for r in self.runs.values():
            r.paused_cycles += 1
            if now - r.last_status >= self.cfg.status_every_s:
                self._publish_status(r)

    # -- job set ----------------------------------------------------------
    def _refresh(self, k: int) -> None:
        snap = self.jobs_source()
        jobs = getattr(snap, "jobs", None)
        valid_snap = jobs is not None and getattr(snap, "seq", 1) > 0
        if jobs is None:
            jobs = snap if isinstance(snap, dict) else {}
        n0, n1 = k * CYCLE_NATIVE, (k + 1) * CYCLE_NATIVE
        mjd_lo = self.mjd_of_native(n0, latch_n=n1)
        mjd_hi = self.mjd_of_native(n1, latch_n=n1)
        mjd_mid = 0.5 * (mjd_lo + mjd_hi)
        cfg = self.cfg
        # running jobs: cancelled (key gone / track gone), done (window over)
        for jid in list(self.runs):
            r = self.runs[jid]
            if r.write_error:
                self._finish(jid, "failed", r.write_error)
            elif valid_snap and jid not in jobs:
                self._finish(jid, "cancelled", "job key deleted")
            elif mjd_lo > r.job.mjd_stop:
                self._finish(jid, "done", "")
            elif not r.job.covers(mjd_mid, slack_s=cfg.track_slack_s,
                                  max_gap_s=cfg.track_max_gap_s):
                self._finish(jid, "cancelled", "track does not cover the cycle")
        if not valid_snap:
            return
        owned = self.eng.states
        cands = []
        for jid, job in jobs.items():
            if jid in self.runs or jid in self.seen:
                continue
            if int(job.coarse_d) not in owned:
                continue
            if mjd_hi <= job.mjd_start or mjd_lo > job.mjd_stop:
                continue
            if not job.covers(mjd_mid, slack_s=cfg.track_slack_s, max_gap_s=cfg.track_max_gap_s):
                continue
            cands.append(job)
        if not cands:
            return
        # cap: keep the highest priorities among running + new
        allj = [(r.job.priority, jid, True) for jid, r in self.runs.items()]
        allj += [(j.priority, j.job_id, False) for j in cands]
        allj.sort(key=lambda x: (-x[0], x[1]))
        keep = {jid for _p, jid, _r in allj[:max(0, int(cfg.max_jobs))]}
        for _p, jid, running in allj:
            if jid in keep:
                continue
            self.counters["dropped_max_jobs"] += 1
            if running:
                self._finish(jid, "dropped", f"max jobs ({cfg.max_jobs}) per half")
            else:
                self.seen[jid] = "dropped"
                self._publish_status_job(jobs[jid], "dropped",
                                         f"max jobs ({cfg.max_jobs}) per half")
        for job in cands:
            if job.job_id in keep:
                self._start(job, k)

    def _start(self, job: TrackJob, k: int) -> None:
        d = int(job.coarse_d)
        st = self.eng.states[d]
        spec = st.spec
        t0, _t1 = spec.cycle_rows(k)
        run = JobRun(job=job, d=d)
        try:
            if d in self.geom_errors:
                raise RuntimeError(self.geom_errors[d])
            if d not in self.geom:
                self.geom[d] = DmTapGeom.build(st)
            if job.kind != "box" and d not in self.ring_geom:
                raise RuntimeError(self.ring_errors.get(d, f"DM {d}: no ring tap tables"))
            run.path = Path(self.cfg.out_dir) / job.job_id
            run.row_first = int(t0)
            run.next_row = int(t0)
            run.tsamp = float(spec.t_native) * NATIVE_S
            run.tstart = float(self.mjd_of_native(int(t0) * int(spec.t_native),
                                                  latch_n=(k + 1) * CYCLE_NATIVE))
            run.n_valid_chan = np.zeros(spec.n_stream, dtype=np.int64)
            run.n_nodata_chan = np.zeros(spec.n_stream, dtype=np.int64)
            fg = np.asarray(spec.fine_global)
            sel = np.nonzero(fg == int(job.fine_global))[0]
            f = int(sel[0]) if sel.size else int(np.argmin(np.abs(spec.fine_dm - job.dm)))
            run.meta = dict(coarse_dm=float(spec.coarse_dm), tier=str(spec.tier),
                            t_native=int(spec.t_native), fine_local=f,
                            fine_global_used=int(fg[f]), fine_dm_used=float(spec.fine_dm[f]),
                            stage2_bins=[int(v) for v in spec.shifts[f]],
                            image_scale=float(self.geom[d].image_scale),
                            owner_kernel=self.owner_kernel, opoint=self.opoint,
                            owner_id=self.geom[d].owner_id,
                            n_slots=int(self.geom[d].n_slots),
                            pix_scale_ratio=None if self.geom[d].ratio is None else [],
                            kind=job.kind)
            if job.kind != "box":
                run.meta["ring"] = self.ring_geom[d].meta()
                run.meta["job_segments"] = [[float(a), float(b), s_] for (a, b), s_ in
                                            zip(job.seg_mjd.tolist(), job.seg_src)]
        except Exception as exc:                           # noqa: BLE001
            self.seen[job.job_id] = "failed"
            self.counters["failed"] += 1
            self._publish_status_job(job, "failed", f"start: {exc!r}")
            return
        self.runs[job.job_id] = run
        _LOG.info("psrtrack: job %s (%s, DM %.2f, coarse %d) recording from row %d (MJD %.7f)",
                  job.job_id, job.psr, job.dm, d, t0, run.tstart)
        self._publish_status(run, force=True)

    def _finish(self, jid: str, state: str, error: str) -> None:
        r = self.runs.pop(jid, None)
        if r is None:
            return
        r.state, r.error = state, error
        self.seen[jid] = state
        self.counters[state] = self.counters.get(state, 0) + 1
        self._enqueue(("finish", r), control=True)

    # -- the tap itself ------------------------------------------------------
    def _tap(self, k: int) -> None:
        by_d: Dict[int, List[JobRun]] = {}
        for r in self.runs.values():
            by_d.setdefault(r.d, []).append(r)
        gpu = getattr(self.eng, "_gpu", None)
        for d, runs_d in by_d.items():
            try:
                st = self.eng.states[d]
                spec = st.spec
                t0, t1 = spec.cycle_rows(k)
                n = t1 - t0
                n_mid = (t0 + 0.5 * n) * int(spec.t_native)
                mjd_mid = float(self.mjd_of_native(n_mid, latch_n=(k + 1) * CYCLE_NATIVE))
                # this cycle's source per job (a mixed job switches at its segment edges)
                by_src: Dict[str, List[JobRun]] = {}
                for r in runs_d:
                    by_src.setdefault(r.job.src_at(mjd_mid), []).append(r)
                rows = np.arange(t0, t1)
                valid = np.array(st.streams.valid[:, st.streams.slots(rows)], dtype=bool)
            except Exception as exc:                       # noqa: BLE001
                self._tap_failed(d, runs_d, exc)
                continue
            for src, runs in by_src.items():
                try:
                    self._tap_batch(st, src, runs, k, int(t0), int(n), mjd_mid, valid, gpu)
                except Exception as exc:                   # noqa: BLE001
                    self._tap_failed(d, runs, exc)

    def _tap_failed(self, d: int, runs: List[JobRun], exc: Exception) -> None:
        self.counters["errors"] += 1
        _LOG.warning("psrtrack: tap of DM %d failed, failing its jobs: %r", d, exc,
                     exc_info=True)
        for r in runs:
            self._finish(r.job.job_id, "failed", f"tap: {exc!r}")

    def _tap_batch(self, st, src: str, runs: List[JobRun], k: int, t0: int, n: int,
                   mjd_mid: float, valid: np.ndarray, gpu) -> None:
        """One batched tap of the jobs ``runs`` of one DM with source ``src`` ("box": the
        image tap; "ring": the fan-beam tap)."""
        import torch

        d = st.spec.d
        yx = np.zeros((len(runs), 2), dtype=np.float64)
        for j, r in enumerate(runs):
            lm = r.job.lm_at(mjd_mid, slack_s=self.cfg.track_slack_s,
                             max_gap_s=self.cfg.track_max_gap_s)
            if lm is None:                       # (refresh cancelled these already)
                raise RuntimeError(f"job {r.job.job_id}: no track at {mjd_mid}")
            yx[j, 0] = lm[1] / self.cell + self.N // 2    # row from m
            yx[j, 1] = lm[0] / self.cell + self.N // 2    # col from l
            if not np.all(np.isfinite(yx[j])):
                raise RuntimeError(f"job {r.job.job_id}: non-finite position")
            if mjd_mid - r.last_pos_mjd >= self.cfg.positions_every_s / 86400.0:
                r.positions.append([mjd_mid, float(yx[j, 0]), float(yx[j, 1])])
                r.last_pos_mjd = mjd_mid
        if src == "ring":
            geom = self.ring_geom.get(d)
            if geom is None:
                raise RuntimeError(self.ring_errors.get(d, f"DM {d}: no ring tap tables"))
            js = None
        else:
            geom = self.geom[d]
            js = geom.ratio_at(yx)
            if js is not None:
                for j, r in enumerate(runs):            # (min, max) along the track
                    pr = r.meta.get("pix_scale_ratio")
                    v = float(js[j])
                    r.meta["pix_scale_ratio"] = ([v, v] if not pr else
                                                 [min(pr[0], v), max(pr[1], v)])
        if gpu is not None:
            host, ev = gpu.psr_tap(st, geom, yx, t0, n, max_tmp_bytes=self.cfg.max_tmp_bytes,
                                   jscale=js, jcap=self.jcap)
            self._pend_ev.append(ev)
            end_ev = ev[1]
        else:
            if src == "ring":
                q = torch.from_numpy(ring_phasors(geom, yx))
            else:
                U, W, amp = geom.tensors("cpu")
                q = tap_phasors(U, W, amp, torch.from_numpy(yx), self.N, jscale=js)
            host = tap_rows(torch.from_numpy(st.streams.codes), q, t0, n,
                            max_tmp_bytes=self.cfg.max_tmp_bytes)
            end_ev = None
        item = ("data", end_ev, host, t0, n, valid, list(enumerate(runs)), src)
        if not self._enqueue(item, control=False):
            for r in runs:
                r.dropped_rows += int(n)
            self.counters["dropped_rows"] += int(n) * len(runs)
        now = time.monotonic()
        for r in runs:
            if now - r.last_status >= self.cfg.status_every_s:
                self._publish_status(r)

    # -- writer -----------------------------------------------------------
    def _enqueue(self, item, *, control: bool) -> bool:
        with self._cv:
            if not control and self._n_data >= int(self.cfg.queue_items):
                return False
            self._q.append(item)
            if not control:
                self._n_data += 1
            self._cv.notify()
        return True

    def _writer_loop(self) -> None:
        while True:
            with self._cv:
                while not self._q and not self._stop:
                    self._cv.wait(1.0)
                if not self._q and self._stop:
                    return
                item = self._q.popleft()
                if item[0] == "data":
                    self._n_data -= 1
            self._handle(item)

    def _drain(self) -> None:
        while True:
            with self._cv:
                if not self._q:
                    return
                item = self._q.popleft()
                if item[0] == "data":
                    self._n_data -= 1
            self._handle(item)

    def _handle(self, item) -> None:
        if item[0] == "finish":
            r = item[1]
            try:
                self._close(r)
            except Exception as exc:                       # noqa: BLE001
                _LOG.warning("psrtrack writer: closing %s failed: %r", r.job.job_id, exc,
                             exc_info=True)
                r.state, r.error = "failed", f"close: {exc!r}"
                r.finished = True
                self._publish_status(r, force=True)
            return
        try:
            self._write_data(item)
        except Exception as exc:                           # noqa: BLE001
            _LOG.warning("psrtrack writer: %r", exc, exc_info=True)
            for _j, r in item[6]:
                if not r.write_error:
                    r.write_error = f"writer: {exc!r}"      # the cycle thread fails the job

    def _open(self, r: JobRun) -> None:
        r.path.mkdir(parents=True, exist_ok=True)
        for name in ("DONE",):
            try:
                (r.path / name).unlink()
            except FileNotFoundError:
                pass
        refs = self.refs_mhz
        r.writer = FilterbankWriter(r.path / "beam.fil", source_name=r.job.psr,
                                    fch1=float(refs[0]), foff=float(refs[1] - refs[0])
                                    if refs.size > 1 else 0.0, nchans=int(refs.size),
                                    tsamp=r.tsamp, tstart=r.tstart)

    def _write_data(self, item) -> None:
        _kind, ev, host, t0, n, valid, runs = item[:7]
        src = item[7] if len(item) > 7 else "box"
        if ev is not None:
            ev.synchronize()                                # writer thread only
        arr = host.numpy() if hasattr(host, "numpy") else np.asarray(host)   # [S, J, n]
        # all jobs of the batch at once (x2/fu-psr; the per-job loop below only writes):
        # [J, n, S] with invalid rows 0.0 -- what ``blk[~vv] = 0.0`` on each job's
        # transposed block gave, value for value. A sample exactly 0.0 had no data: every
        # code of the stream row was 0 or the frame-v2 NO_DATA sentinel (the corr codes
        # NO_DATA while its sigma_hat is 0 -- quantiser warm-up / skipped blocks -- and the
        # ring still flags the row present, so ring validity alone overstates the data)
        vT = np.ascontiguousarray(valid.T)                  # [n, S]
        blks = np.where(vT[None], np.moveaxis(arr, 0, 2), np.float32(0.0)).astype(
            np.float32, copy=False)                         # [J, n, S]
        nz = blks != 0.0
        n_val = (vT[None] & nz).sum(axis=1)                 # [J, S]
        n_nod = (vT[None] & ~nz).sum(axis=1)
        for j, r in runs:
            if r.finished or r.write_error:
                continue
            if r.writer is None:
                self._open(r)
            if t0 > r.next_row:                             # seek / dropped rows: zero-fill
                gap = t0 - r.next_row
                r.writer.write_zeros(gap)
                r.gap_rows += gap
                r.add_segment(SRC_GAP, gap)
                r.n_samples += gap
                r.next_row = t0
            skip = r.next_row - t0                         # (overlap: never expected)
            if skip >= n:
                continue
            if skip:                                       # the per-job path (not expected)
                blk = np.ascontiguousarray(blks[j, skip:])
                nzj = blk != 0.0
                vv = vT[skip:]
                r.writer.write(blk)
                r.n_valid_chan += (vv & nzj).sum(axis=0)
                r.n_nodata_chan += (vv & ~nzj).sum(axis=0)
            else:
                blk = blks[j]
                r.writer.write(blk)
                r.n_valid_chan += n_val[j]
                r.n_nodata_chan += n_nod[j]
            r.add_segment(src, blk.shape[0])
            r.n_samples += blk.shape[0]
            r.next_row = t0 + n

    def _close(self, r: JobRun) -> None:
        if r.finished:
            return
        if r.writer is None and r.path is not None:
            self._open(r)                                   # an empty (header-only) file
        if r.writer is not None:
            r.writer.close()
        refs = self.refs_mhz
        nvc = r.n_valid_chan if r.n_valid_chan is not None else np.zeros(refs.size, np.int64)
        meta = dict(r.job.spec)
        meta.update(
            job=dict(r.job.spec), state=r.state, error=r.error, host=self.host,
            search_node_id=self.sid, gpu_half=self.g, coarse_d=int(r.d), tsamp=r.tsamp,
            tstart=r.tstart, row_first=r.row_first, n_samples=int(r.n_samples),
            nchans=int(refs.size), fch1=float(refs[0]),
            foff=float(refs[1] - refs[0]) if refs.size > 1 else 0.0,
            valid_frac_per_chan=[float(x) / max(1, r.n_samples) for x in nvc],
            nodata_frac_per_chan=[float(x) / max(1, r.n_samples) for x in
                                  (r.n_nodata_chan if r.n_nodata_chan is not None
                                   else np.zeros(refs.size))],
            valid_definition="ring row present AND tap value != 0 (exact 0 = no data: all "
                             "codes 0 / NO_DATA)",
            ref_freqs_mhz=[float(x) for x in refs], cell_rad=self.cell, n_grid=self.N,
            positions=r.positions, tap_ms_max=float(r.tap_ms_max),
            dropped_rows=int(r.dropped_rows), gap_rows=int(r.gap_rows),
            paused_cycles=int(r.paused_cycles),
            units="engine image units (sum over channels at the fine DM's stage-2 shifts = the "
                  "search image pixel value)" if r.meta.get("kind", "box") == "box" else
                  "box rows: engine image units; ring rows: the annulus pair combination "
                  "aw*EW + bw*NS of the per-arm fan beams in sigma_arm units (different "
                  "scales: normalise within one segment, see segments / seg_norm; ring "
                  "point-source response = seg_norm.ring.response of the box's)",
            segments=r.segments,
            rows_by_src={k_: int(v_) for k_, v_ in r.rows_by_src.items()},
            seg_norm=dict(box=dict(noise=1.0, response=1.0),
                          ring=dict(noise=1.0, response=float(
                              (r.meta.get("ring") or {}).get("expected_ratio", 0.0)))),
            channel_order="channel c = stream g*n_sub + s, descending frequency; times = arrival "
                          "at each channel's reference frequency",
            code_version=TAP_CODE_VERSION, t_unix=time.time(), **r.meta)
        tmp = r.path / "beam.json.tmp"
        tmp.write_text(json.dumps(meta, indent=1, default=float))
        os.replace(tmp, r.path / "beam.json")
        (r.path / "DONE").touch()
        r.finished = True
        _LOG.info("psrtrack: job %s %s (%d samples, %d gap, %d dropped)%s", r.job.job_id,
                  r.state, r.n_samples, r.gap_rows, r.dropped_rows,
                  f": {r.error}" if r.error else "")
        self._publish_status(r, force=True)

    # -- status -------------------------------------------------------------
    def _payload(self, job: TrackJob, state: str, error: str, r: Optional[JobRun] = None) -> dict:
        p = dict(state=state, host=self.host, path=str(Path(self.cfg.out_dir) / job.job_id),
                 n_samples=0, n_valid=0, mjd_first=0.0, mjd_last=0.0, tap_ms_max=0.0,
                 error=error, t_unix=time.time(), psr=job.psr, coarse_d=int(job.coarse_d),
                 owner_kernel=self.owner_kernel, opoint=self.opoint,
                 kind=getattr(job, "kind", "box"))
        if r is not None:
            nv = r.n_valid_chan
            p.update(n_samples=int(r.n_samples),
                     n_valid=int(round(float(nv.sum()) / max(1, nv.size))) if nv is not None else 0,
                     mjd_first=float(r.tstart),
                     mjd_last=float(r.tstart + r.n_samples * r.tsamp / 86400.0),
                     tap_ms_max=float(r.tap_ms_max), dropped_rows=int(r.dropped_rows),
                     gap_rows=int(r.gap_rows), paused_cycles=int(r.paused_cycles),
                     paused=bool(self.paused),
                     nodata_frac=(float(r.n_nodata_chan.sum()) / max(1, r.n_nodata_chan.size)
                                  / max(1, r.n_samples)) if r.n_nodata_chan is not None else 0.0)
        return p

    def _publish_status(self, r: JobRun, force: bool = False) -> None:
        r.last_status = time.monotonic()
        # the final state only once beam.fil is closed and beam.json + DONE exist
        state = r.state if r.finished else "recording"
        self._put(status_key(r.job.job_id, self.sid, self.g),
                  self._payload(r.job, state, r.error, r))

    def _publish_status_job(self, job: TrackJob, state: str, error: str) -> None:
        self._put(status_key(job.job_id, self.sid, self.g), self._payload(job, state, error))

    def _put(self, key: str, payload: dict) -> None:
        if self.publish_fn is None:
            return
        try:
            self.publish_fn(key, payload)
        except Exception:                                  # noqa: BLE001
            pass
