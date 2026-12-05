"""Phase O (``docs/x2/gridkern/PLAN.md`` §2): host/GPU overlap helpers of the owner engine.

The engine's per-cycle ring copies (ring -> host staging, the GPU path's pinned
buffers) are :class:`FetchJob` s on the engine's copy pool:

* **O1** a job may be split into ``fetch_chunks`` STREAM ranges, one pool task each
  (``ring.wait_window_into(..., streams=(s0, s1))``): the staging is ``[S, n,
  row_bytes]``, so every chunk writes one contiguous slice. A single
  ``preadv`` stream copy runs at ~2.1 GB/s on a search node (n13, 2026-12-05: 27.8 ms
  per 58 MB tier-A window, the whole of the measured ``k0_ms``); 8-12 threads reach
  12-13 GB/s.
* **O2** a job may be submitted a cycle EARLY (``prefetch_next``): once cycle ``k``'s
  phase-B kernels are launched the engine computes cycle ``k + 1``'s windows from the
  DM states (pure), asks the ring whether those rows are already released (a
  NON-blocking ``write_pos`` check) and submits only those. ``process_cycle(k + 1)``
  takes a job only when its ``(k, start, n)`` equals what it would fetch itself; any
  other job (a lag-recovery seek, a gap, a re-anchor) is drained and discarded.
* :class:`StagingSlots` -- per DM, one (or with prefetch two) staging buffers, each
  with the event of the last H2D that read it: a slot is handed to a new job only
  when no unconsumed job holds it, and written only after that event (cycle ``k``'s
  H2D may still be reading slot A while cycle ``k + 1``'s copy fills slot B).

Nothing here touches results: the bytes a cycle consumes are the ring's rows
``[start, start + n)`` whichever thread, chunk or slot copied them.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, wait
from typing import Callable, Dict, List, Optional

import numpy as np

__all__ = ["StagingSlots", "FetchJob", "OverlapStats", "chunk_bounds", "wait_first_done"]


def chunk_bounds(n_stream: int, chunks: int) -> List[tuple]:
    """``chunks`` contiguous stream ranges ``[(s0, s1), ...]`` covering ``[0, n_stream)``
    (fewer when ``n_stream < chunks``; never an empty range)."""
    c = max(1, min(int(chunks), int(n_stream)))
    b = np.linspace(0, int(n_stream), c + 1).astype(int)
    return [(int(b[i]), int(b[i + 1])) for i in range(c) if b[i + 1] > b[i]]


class StagingSlots:
    """Per-DM host staging buffers, each with a release event.

    ``alloc(nbytes) -> (owner, uint8 1-D ndarray)`` (pinned torch tensor + its numpy view on
    the GPU path; ``np.empty`` on the CPU path / in tests). ``pick`` (main thread, at submit)
    reserves a slot that no unconsumed job holds -- preferring one already large enough,
    least recently used first; ``view`` (copy thread) waits for the slot's last H2D, grows it
    if needed and returns ``[:nbytes]``; ``release(i, event)`` (main thread, after the H2D
    from the slot was ENQUEUED, or after a discarded job drained) records the event the
    next writer waits for and frees the slot."""

    def __init__(self, alloc: Callable, n_slots: int = 1) -> None:
        self._alloc = alloc
        self.n = max(1, int(n_slots))
        self.bufs: List[Optional[tuple]] = [None] * self.n
        self.evs: List[Optional[object]] = [None] * self.n
        self.busy = [False] * self.n
        self.last_use = [0] * self.n
        self._tick = 0
        self._lock = threading.Lock()
        self.n_grow = 0

    def capacity(self, i: int) -> int:
        b = self.bufs[i]
        return 0 if b is None else int(b[1].size)

    def ensure(self, i: int, nbytes: int) -> None:
        """Allocate slot ``i`` to at least ``nbytes`` now (warm-up: a cudaHostAlloc of
        ~100 MB inside a cycle costs ~1 s)."""
        with self._lock:
            if self.capacity(i) < int(nbytes):
                self.bufs[i] = self._alloc(int(nbytes))

    def pick(self, nbytes: int) -> int:
        free = [i for i in range(self.n) if not self.busy[i]]
        if not free:
            raise RuntimeError("no free staging slot (an unconsumed job holds every slot)")
        fit = [i for i in free if self.capacity(i) >= int(nbytes)]
        i = min(fit or free, key=lambda j: self.last_use[j])
        self._tick += 1
        self.busy[i], self.last_use[i] = True, self._tick
        return i

    def view(self, i: int, nbytes: int) -> np.ndarray:
        with self._lock:
            ev = self.evs[i]
            if ev is not None:
                ev.synchronize()                   # the last H2D from this slot is done
                self.evs[i] = None
            if self.capacity(i) < int(nbytes):
                self.bufs[i] = self._alloc(int(nbytes))
                self.n_grow += 1
            return self.bufs[i][1][:int(nbytes)]

    def peek(self, i: int, nbytes: int) -> np.ndarray:
        """``[:nbytes]`` of slot ``i`` without waiting (its job's chunks already did)."""
        return self.bufs[i][1][:int(nbytes)]

    def slot_of(self, ptr: int) -> Optional[int]:
        for i, b in enumerate(self.bufs):
            if b is not None and b[1].ctypes.data == int(ptr):
                return i
        return None

    def release(self, i: int, ev=None) -> None:
        """Free slot ``i``; ``ev`` (if not None) is the H2D its next writer must wait for.
        Without one the slot keeps any event it has (a discarded job whose chunks were
        cancelled before running never waited for the previous H2D)."""
        if ev is not None:
            self.evs[i] = ev
        self.busy[i] = False


class FetchJob:
    """One DM window ``[start, start + n)`` being copied for cycle ``k`` (one future per
    stream chunk). ``slot`` is the staging slot (None: the ring returns its own arrays)."""

    __slots__ = ("d", "k", "start", "n", "slot", "nbytes", "shape", "futs", "t_submit",
                 "t_done", "prefetched", "staging", "consumed", "dev", "cancel", "streaming",
                 "valid", "incomplete", "cond", "avail", "sdone")

    def __init__(self, d: int, k: int, start: int, n: int, *, slot: Optional[int],
                 staging: Optional[StagingSlots], nbytes: int, shape: tuple,
                 prefetched: bool) -> None:
        self.d, self.k, self.start, self.n = int(d), int(k), int(start), int(n)
        self.slot, self.staging = slot, staging
        self.nbytes, self.shape = int(nbytes), tuple(shape)
        self.futs: list = []
        self.t_submit = time.perf_counter()
        self.t_done: Optional[float] = None
        self.prefetched = bool(prefetched)
        self.consumed = False
        self.dev = None              # GPU: h2d_ahead handle (draw, dval, h0, end event)
        self.cancel = threading.Event()   # set by drain(): a streaming chunk stops polling
        self.streaming = False       # rows copied as the ring releases them (O2, caught up)
        self.valid: Optional[np.ndarray] = None   # streaming: [S, n] filled per increment
        self.incomplete = False      # streaming chunk gave up (bounded wait): copy afresh
        self.cond: Optional[threading.Condition] = None   # streaming: chunk 0 -> others
        self.avail: Optional[np.ndarray] = None   # streaming, per stream: rows takeable now
        self.sdone: Optional[np.ndarray] = None   # streaming, per stream: rows copied

    def h2d_event(self):
        """The end event of an H2D already enqueued from this job's slot, else None."""
        return None if self.dev is None else self.dev[3]

    @property
    def window(self) -> tuple:
        return self.start, self.n

    def done(self) -> bool:
        return all(f.done() for f in self.futs)

    def result(self) -> tuple:
        """``(raw [S, n, row_bytes], valid bool [S, n])`` once every chunk landed (raises
        what a chunk raised)."""
        parts = [f.result() for f in self.futs]
        if len(parts) == 1:
            return parts[0]
        raw = self.staging.peek(self.slot, self.nbytes).reshape(self.shape)
        valid = np.concatenate([np.asarray(p[1], bool) for p in parts], axis=0)
        return raw, valid

    def drain(self) -> None:
        """Cancel the chunks not started and wait for the running ones (a discarded
        job must not write into a slot a later job owns); exceptions are swallowed."""
        self.cancel.set()
        if self.cond is not None:
            with self.cond:
                self.cond.notify_all()
        for f in self.futs:
            f.cancel()
        for f in self.futs:
            if not f.cancelled():
                try:
                    f.result()
                except BaseException:                       # noqa: BLE001 -- discarded
                    pass


def wait_first_done(jobs: List[FetchJob]) -> None:
    """Block until at least one of ``jobs`` has all its chunks done."""
    while jobs and not any(j.done() for j in jobs):
        futs = [f for j in jobs for f in j.futs if not f.done()]
        if not futs:
            return
        wait(futs, return_when=FIRST_COMPLETED)


class OverlapStats:
    """O5 telemetry: prefetch outcomes, copy throughput, per-cycle phase times."""

    KEYS = ("hit", "miss", "mismatch", "seek_discard", "not_ready", "submitted", "drained",
            "streamed", "stale")

    def __init__(self, history: int = 256) -> None:
        self.counts: Dict[str, int] = {k: 0 for k in self.KEYS}
        self.copy_bytes = 0
        self.copy_s = 0.0                 # summed chunk thread-seconds
        self.copy_window_s = 0.0          # summed job wall (submit -> last chunk)
        self.copy_windows = 0
        self.phase = deque(maxlen=int(history))      # per-cycle phase_ms dicts
        self.copy_ms_dm: Dict[int, deque] = {}       # per DM: submit -> landed (ms)
        self.late_ms_dm: Dict[int, deque] = {}       # per DM: cycle start -> landed (ms)
        self.cycle_hits = deque(maxlen=int(history))  # (hits, dms fetched) per cycle
        self._lock = threading.Lock()

    def add(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + int(n)

    def chunk_done(self, nbytes: int, seconds: float) -> None:
        with self._lock:
            self.copy_bytes += int(nbytes)
            self.copy_s += float(seconds)

    def job_done(self, seconds: float, d: Optional[int] = None,
                 late_s: Optional[float] = None) -> None:
        with self._lock:
            self.copy_window_s += float(seconds)
            self.copy_windows += 1
            if d is not None:
                self.copy_ms_dm.setdefault(int(d), deque(maxlen=256)).append(1e3 * seconds)
                if late_s is not None:
                    self.late_ms_dm.setdefault(int(d), deque(maxlen=256)).append(
                        1e3 * max(0.0, late_s))

    def status(self) -> dict:
        c = dict(self.counts)
        fetched = c["hit"] + c["miss"] + c["mismatch"] + c["seek_discard"]
        out = dict(prefetch_hits_total=c["hit"], prefetch_misses_total=c["miss"],
                   prefetch_mismatch_total=c["mismatch"],
                   prefetch_seek_discards_total=c["seek_discard"],
                   prefetch_not_ready_total=c["not_ready"],
                   prefetch_submitted_total=c["submitted"], fetch_drained_total=c["drained"],
                   prefetch_streamed_total=c["streamed"], prefetch_stale_total=c["stale"],
                   prefetch_hit_fraction=float(c["hit"] / fetched) if fetched else 0.0,
                   copy_bytes_total=int(self.copy_bytes),
                   copy_gbps_per_thread=(float(self.copy_bytes / self.copy_s / 1e9)
                                         if self.copy_s > 0 else 0.0),
                   copy_window_ms_mean=(float(1e3 * self.copy_window_s / self.copy_windows)
                                        if self.copy_windows else 0.0))
        ph = list(self.phase)
        if ph:
            keys = sorted({k for p in ph for k in p})
            for k in keys:
                v = np.array([p.get(k, 0.0) for p in ph], dtype=np.float64)
                out[f"phase_{k}_p50"] = float(np.percentile(v, 50))
                out[f"phase_{k}_p99"] = float(np.percentile(v, 99))
        for name, dd in (("copy_ms", self.copy_ms_dm), ("landed_after_start_ms", self.late_ms_dm)):
            for d, v in sorted(dd.items()):
                if v:
                    out[f"dm{d}_{name}_p50"] = float(np.percentile(list(v), 50))
        hits = list(self.cycle_hits)
        if hits:
            out["prefetch_hit_fraction_recent"] = float(
                sum(h for h, _n in hits) / max(1, sum(n for _h, n in hits)))
        return out
