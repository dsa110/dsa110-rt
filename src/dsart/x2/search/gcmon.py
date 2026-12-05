"""Python garbage-collector pause telemetry for an x2 search half (+ optional ``gc.freeze``).

2026-12-05 (gridkern RESULTS §6.2): after the KB deploy the live halves showed ~100 ms stalls
that hit every phase of a cycle at random (wall p99 over 64 cycles ~240 ms, p50 ~158 ms).
The process never froze its start-up heap (torch, cupy, numba, the engine, ~0.5-1 M tracked
objects), so every generation-2 collection walks all of it; corr_fast already does
``gc.collect(); gc.freeze()`` after warm-up for the same reason. This module measures the
pauses (``gc.callbacks``, start -> stop of every collection, any thread) for the mon payload,
and freezes the heap when asked (``DSART_X2_GC_FREEZE_HALVES``, comma list of GPU halves, so
both halves carry one env and an A/B needs no per-half config).
"""
from __future__ import annotations

import gc
import os
import time
from collections import deque
from typing import Optional

import numpy as np

FREEZE_ENV = "DSART_X2_GC_FREEZE_HALVES"


def freeze_requested(gpu_half: int, env: Optional[str] = None) -> bool:
    """True when ``gpu_half`` is listed in ``$DSART_X2_GC_FREEZE_HALVES`` (e.g. ``"0,1"``;
    ``"all"`` freezes every half; unset / empty = no freeze, today's behaviour)."""
    raw = os.environ.get(FREEZE_ENV, "") if env is None else env
    items = {s.strip().lower() for s in raw.split(",") if s.strip()}
    return "all" in items or str(int(gpu_half)) in items


class GcMon:
    """Times every collection via ``gc.callbacks``. ``status()`` is cheap (no heap walk)."""

    def __init__(self, maxlen: int = 1024) -> None:
        self.n = [0, 0, 0]
        self.ms_total = [0.0, 0.0, 0.0]
        self.ms_max = [0.0, 0.0, 0.0]
        self.recent: deque = deque(maxlen=int(maxlen))     # (monotonic, gen, ms)
        self.frozen = 0
        self.freeze_ms = 0.0
        self._t: Optional[float] = None
        self._installed = False

    def _cb(self, phase: str, info: dict) -> None:
        # NO LOCK HERE. The callback runs on whichever thread's allocation triggered the
        # collection, with the GIL held, and the collector is not re-entrant: these
        # updates are already atomic. A lock shared with status() self-deadlocked live
        # (2026-12-05, n01 h1): an allocation inside status()'s locked section ran a
        # collection on the same thread, _cb blocked on the held lock forever, and every
        # later collection on any thread -- the cycle thread included -- would have too.
        if phase == "start":
            self._t = time.perf_counter()
            return
        t = self._t
        self._t = None
        if t is None:
            return
        ms = 1e3 * (time.perf_counter() - t)
        g = min(2, max(0, int(info.get("generation", 0))))
        self.n[g] += 1
        self.ms_total[g] += ms
        if ms > self.ms_max[g]:
            self.ms_max[g] = ms
        self.recent.append((time.monotonic(), g, ms))

    def install(self) -> "GcMon":
        if not self._installed:
            gc.callbacks.append(self._cb)
            self._installed = True
        return self

    def uninstall(self) -> None:
        if self._installed:
            try:
                gc.callbacks.remove(self._cb)
            except ValueError:
                pass
            self._installed = False

    def freeze(self) -> int:
        """``gc.collect(); gc.freeze()``: the current heap moves to the permanent generation
        (never scanned again). Returns the frozen object count."""
        t = time.perf_counter()
        gc.collect()
        gc.freeze()
        self.freeze_ms = 1e3 * (time.perf_counter() - t)
        self.frozen = int(gc.get_freeze_count())
        return self.frozen

    def _snapshot(self) -> list:
        """``list(recent)`` copies in C without allocating per item; a collection on
        another thread can still append mid-copy ("deque mutated during iteration"):
        retry, never lock (see ``_cb``)."""
        for _ in range(100):
            try:
                return list(self.recent)
            except RuntimeError:
                continue
        return []

    def status(self, window_s: float = 60.0) -> dict:
        now = time.monotonic()
        snap = self._snapshot()
        rec = [(g, ms) for t, g, ms in snap if now - t <= window_s]
        out = dict(collections_total=list(self.n),
                   ms_total=[round(x, 1) for x in self.ms_total],
                   ms_max=[round(x, 1) for x in self.ms_max])
        for g in (0, 1, 2):
            v = np.array([ms for gg, ms in rec if gg == g])
            out[f"gen{g}_last_{int(window_s)}s"] = dict(
                n=int(v.size), ms_sum=round(float(v.sum()), 1) if v.size else 0.0,
                ms_p99=round(float(np.percentile(v, 99)), 2) if v.size else 0.0,
                ms_max=round(float(v.max()), 2) if v.size else 0.0)
        out.update(frozen=self.frozen, freeze_ms=round(self.freeze_ms, 1),
                   count=list(gc.get_count()), threshold=list(gc.get_threshold()))
        return out
