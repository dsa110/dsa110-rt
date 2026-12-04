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
* ``A = image_scale / N^2`` -- the engine image's own normalisation, so
  ``sum_s tap[s, t - shifts[f, s]]`` at an integer pixel IS the engine's
  image value of fine DM ``f`` at row ``t`` (tests/x2/test_psr_tap.py pins
  this against the engine on the CPU path). The edge mask's checkerboard
  ``(-1)^(x+y)`` is exactly the DC-at-centre phase the signed ``(U, W)``
  carry, so the tap uses the mask's magnitude 1 (it does NOT zero the DC
  pixel or the edge ring -- a pulsar crossing the phase centre stays visible);
* stage 2: output row ``t`` of fine DM ``f`` reads stream ``s`` at row
  ``t - shifts[f, s]`` (``shifts >= 0`` = delay from the sub-band reference
  down to nu_bot), so tap channel ``s`` holds arrival times at the stream's
  reference frequency ``subband_ref_freqs_GHz(csf, n_sub)[g, s]`` and standard
  dedispersion with those channel frequencies reproduces the search's stage 2.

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
from .jobs import TrackJob, status_key

__all__ = ["TapConfig", "DmTapGeom", "PsrTap", "tap_rows", "tap_phasors", "TAP_CODE_VERSION"]

_LOG = logging.getLogger("dsart.x2.psr.tap")

TAP_CODE_VERSION = "psrtap-1 (2026-12-04)"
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


def tap_phasors(U, W, amp, yx, n_grid: int):
    """``q [S, J, V, 2]`` float32 for pixel positions ``yx [J, 2]`` (fractional
    ``(row, col)``): ``amp * (cos phi, -sin phi)``, ``phi = 2 pi (U y' + W x') / N``,
    computed in float64 with the phase reduced mod 2 pi before the cos/sin.
    ``U, W, amp``: float64 ``[S, V]`` (``amp = 0`` for unused values)."""
    import torch

    N = float(n_grid)
    yx = yx.to(torch.float64)
    yp = (yx[:, 0] - N / 2.0)[None, :, None]
    xp = (yx[:, 1] - N / 2.0)[None, :, None]
    p = (U[:, None, :] * yp + W[:, None, :] * xp) / N             # [S, J, V]
    p = p - torch.floor(p)
    ph = (2.0 * np.pi) * p
    a = amp[:, None, :]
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
"""
_GPU_MOD = None
GPU_MAXJ = 8


def _gpu_module():
    global _GPU_MOD
    if _GPU_MOD is None:
        import cupy as cp
        _GPU_MOD = cp.RawModule(code=_CUDA_SRC, backend="nvrtc", options=("--std=c++14",))
        _GPU_MOD.get_function("psr_q")
        _GPU_MOD.get_function("psr_tap")
    return _GPU_MOD


def phase_tables(yx: np.ndarray, n_grid: int) -> np.ndarray:
    """float32 ``[2, J, N, 2]``: ``exp(2 pi i k y' / N)`` (row axis) and the same for
    ``x'`` (col axis), ``k = index - N/2``; the phase reduced mod 1 in float64."""
    N = int(n_grid)
    k = np.arange(N, dtype=np.float64) - N // 2
    out = np.empty((2, yx.shape[0], N, 2), dtype=np.float32)
    for a in range(2):
        p = k[None, :] * (np.asarray(yx[:, a], np.float64)[:, None] - N / 2.0) / N
        p = 2.0 * np.pi * (p - np.floor(p))
        out[a, :, :, 0] = np.cos(p)
        out[a, :, :, 1] = np.sin(p)
    return out


def gpu_tap(codes, geom: "DmTapGeom", yx: np.ndarray, t0: int, n: int, *, vchunk: int = 96):
    """The GPU tap (current torch stream): ``[S, J, n]`` float32 device tensor, the
    same numbers as :func:`tap_phasors` + :func:`tap_rows` (fp32; the ``v`` sum in
    chunks with atomics, so the order differs). No host sync, no copy of the codes:
    one small kernel for the phasors, one over the code ring rows."""
    import cupy as cp
    import torch

    from ...image.tiled_combine_cuda import _ptr

    mod = _gpu_module()
    dev = codes.device
    S, V, R, _ = (int(v) for v in codes.shape)
    J = int(yx.shape[0])
    N = int(geom.n_grid)
    ui, wi, amp = geom.gpu_tables(dev)
    tabs = torch.from_numpy(phase_tables(yx, N)).pin_memory().to(dev, non_blocking=True)
    out = torch.zeros((S, J, int(n)), dtype=torch.float32, device=dev)
    stream = torch.cuda.current_stream()
    with cp.cuda.ExternalStream(stream.cuda_stream):
        for j0 in range(0, J, GPU_MAXJ):
            jn = min(GPU_MAXJ, J - j0)
            q = torch.empty((S, jn, V, 2), dtype=torch.float32, device=dev)
            ey = tabs[0, j0:j0 + jn].contiguous()
            ex = tabs[1, j0:j0 + jn].contiguous()
            tot = S * jn * V
            mod.get_function("psr_q")(
                ((tot + 255) // 256,), (256,),
                (_ptr(ey), _ptr(ex), _ptr(ui), _ptr(wi), _ptr(amp), _ptr(q), np.int32(S),
                 np.int32(V), np.int32(jn), np.int32(N)))
            mod.get_function("psr_tap")(
                ((int(n) + 127) // 128, S, (V + vchunk - 1) // vchunk), (128,),
                (_ptr(codes), _ptr(q), _ptr(out), np.int32(S), np.int32(V), np.int32(R),
                 np.int32(jn), np.int32(J), np.int32(j0), np.int64(t0), np.int32(n),
                 np.int32(vchunk)))
    return out


@dataclass
class DmTapGeom:
    """Static per-DM tap tables from the owner CSR + decode constants."""

    U: np.ndarray            # [S, V] float64 signed row-axis frequency (cells)
    W: np.ndarray            # [S, V] float64 signed col-axis frequency (cells)
    amp: np.ndarray          # [S, V] float64 c_v * w_v * image_scale / N^2 (0 = unused)
    n_grid: int
    image_scale: float
    dev: dict = field(default_factory=dict)     # device copies (torch)

    @classmethod
    def build(cls, st) -> "DmTapGeom":
        inp = st.inp
        csr = inp.csr
        N = int(csr.n_grid)
        S = int(csr.n_stream)
        V = int(np.asarray(inp.c_v).shape[1])
        ne = np.diff(np.asarray(csr.cell_ptr, dtype=np.int64))
        cell = np.repeat(np.arange(csr.n_active), ne)
        u = np.asarray(csr.cell_u, np.int64)[cell]
        w = np.asarray(csr.cell_w, np.int64)[cell]
        cj = np.asarray(csr.ent_conj).astype(bool)
        u = np.where(cj, (N - u) % N, u)                    # the value's own full-plane cell
        w = np.where(cj, (N - w) % N, w)
        s = np.asarray(csr.ent_stream, np.int64)
        v = np.asarray(csr.ent_value, np.int64)
        U = np.zeros((S, V))
        W = np.zeros((S, V))
        has = np.zeros((S, V), dtype=bool)
        U[s, v] = u - N // 2
        W[s, v] = w - N // 2
        has[s, v] = True
        # every entry of one value must name the same cell (direct / mirror pair)
        if not (np.array_equal(U[s, v], u - N // 2) and np.array_equal(W[s, v], w - N // 2)):
            raise ValueError("owner CSR: a value's entries disagree on its cell")
        cw = np.asarray(inp.c_v, np.float64) * np.asarray(inp.weights(), np.float64)
        # the engine decodes in fp32: ((code * f32(c)) * f32(w)); fold both into amp
        scale = float(st.image_scale)
        amp = np.where(has, cw * (scale / float(N * N)), 0.0)
        return cls(U=U, W=W, amp=amp, n_grid=N, image_scale=scale)

    def gpu_tables(self, device):
        """``(ui, wi, amp)`` device int32 / int32 / float32 ``[S, V]`` for :func:`gpu_tap`."""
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


# ---------------------------------------------------------------------------
# job bookkeeping
# ---------------------------------------------------------------------------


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


class PsrTap:
    """The half's pulsar track tap; the engine calls :meth:`on_cycle` per cycle."""

    def __init__(self, engine, *, cfg: Optional[TapConfig] = None, sid: int, g: int,
                 host: str, cell_rad: float, mjd_of_native: Callable,
                 jobs: Callable, publish: Optional[Callable[[str, dict], None]] = None,
                 lag_fn: Optional[Callable[[], tuple]] = None) -> None:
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
        for d, st in engine.states.items():
            self.geom[d] = DmTapGeom.build(st)
            if gpu is not None:
                self.geom[d].gpu_tables(gpu.dev)
        if gpu is not None:
            _gpu_module()                                  # NVRTC compile before the first cycle
            try:
                self._gpu_warmup(gpu)
            except Exception:                              # noqa: BLE001
                _LOG.warning("psrtrack: GPU tap warm-up failed", exc_info=True)

    def _gpu_warmup(self, gpu) -> None:
        """One tap per owned DM at the largest job batch, before the first cycle: the
        first use's device / pinned allocations (a cudaMalloc syncs the device) and
        kernel loads happen here, not inside a live cycle (G2: first tap 2.5-8 ms)."""
        J = max(1, min(GPU_MAXJ, int(self.cfg.max_jobs)))
        for d, st in self.eng.states.items():
            yx = np.full((J, 2), self.N / 2.0)
            _host, (_e0, e1) = gpu.psr_tap(st, self.geom[d], yx, 0, int(st.spec.hop))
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
                    **dict(self.counters))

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
            elif r.job.lm_at(mjd_mid, slack_s=cfg.track_slack_s,
                             max_gap_s=cfg.track_max_gap_s) is None:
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
            if job.lm_at(mjd_mid, slack_s=cfg.track_slack_s, max_gap_s=cfg.track_max_gap_s) is None:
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
            if d not in self.geom:
                self.geom[d] = DmTapGeom.build(st)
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
                            image_scale=float(self.geom[d].image_scale))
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
        import torch

        by_d: Dict[int, List[JobRun]] = {}
        for r in self.runs.values():
            by_d.setdefault(r.d, []).append(r)
        gpu = getattr(self.eng, "_gpu", None)
        for d, runs in by_d.items():
            try:
                st = self.eng.states[d]
                spec = st.spec
                t0, t1 = spec.cycle_rows(k)
                n = t1 - t0
                n_mid = (t0 + 0.5 * n) * int(spec.t_native)
                mjd_mid = float(self.mjd_of_native(n_mid, latch_n=(k + 1) * CYCLE_NATIVE))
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
                geom = self.geom[d]
                rows = np.arange(t0, t1)
                valid = np.array(st.streams.valid[:, st.streams.slots(rows)], dtype=bool)
                if gpu is not None:
                    host, ev = gpu.psr_tap(st, geom, yx, int(t0), int(n),
                                           max_tmp_bytes=self.cfg.max_tmp_bytes)
                    self._pend_ev.append(ev)
                    end_ev = ev[1]
                else:
                    U, W, amp = geom.tensors("cpu")
                    q = tap_phasors(U, W, amp, torch.from_numpy(yx), self.N)
                    host = tap_rows(torch.from_numpy(st.streams.codes), q, int(t0), int(n),
                                    max_tmp_bytes=self.cfg.max_tmp_bytes)
                    end_ev = None
                item = ("data", end_ev, host, int(t0), int(n), valid, list(enumerate(runs)))
                if not self._enqueue(item, control=False):
                    for r in runs:
                        r.dropped_rows += int(n)
                    self.counters["dropped_rows"] += int(n) * len(runs)
                now = time.monotonic()
                for r in runs:
                    if now - r.last_status >= self.cfg.status_every_s:
                        self._publish_status(r)
            except Exception as exc:                       # noqa: BLE001
                self.counters["errors"] += 1
                _LOG.warning("psrtrack: tap of DM %d failed, failing its jobs: %r", d, exc,
                             exc_info=True)
                for r in runs:
                    self._finish(r.job.job_id, "failed", f"tap: {exc!r}")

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
        _kind, ev, host, t0, n, valid, runs = item
        if ev is not None:
            ev.synchronize()                                # writer thread only
        arr = host.numpy() if hasattr(host, "numpy") else np.asarray(host)   # [S, J, n]
        for j, r in runs:
            if r.finished or r.write_error:
                continue
            if r.writer is None:
                self._open(r)
            if t0 > r.next_row:                             # seek / dropped rows: zero-fill
                gap = t0 - r.next_row
                r.writer.write_zeros(gap)
                r.gap_rows += gap
                r.n_samples += gap
                r.next_row = t0
            skip = r.next_row - t0                         # (overlap: never expected)
            if skip >= n:
                continue
            blk = np.ascontiguousarray(arr[:, j, skip:].T, dtype=np.float32)   # [n', S]
            vv = valid[:, skip:].T
            blk[~vv] = 0.0
            # a sample exactly 0.0 had no data: every code of the stream row was 0 or
            # the frame-v2 NO_DATA sentinel (the corr codes NO_DATA while its sigma_hat
            # is 0 -- quantiser warm-up / skipped blocks -- and the ring still flags the
            # row present, so the ring validity alone overstates the data, 2026-12-04)
            nz = blk != 0.0
            r.writer.write(blk)
            r.n_valid_chan += (vv & nz).sum(axis=0)
            r.n_nodata_chan += (vv & ~nz).sum(axis=0)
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
                  "search image pixel value)",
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
                 error=error, t_unix=time.time(), psr=job.psr, coarse_d=int(job.coarse_d))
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
