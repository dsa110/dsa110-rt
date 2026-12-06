"""2x search half as a service: scheduler + engine + per-cycle C1 + cutouts + mon.

``python -m dsart.services.search_compute --opoint 2x-<kind>-ns<n>-cint<b> ...``
dispatches here (the 1x path never imports this module). One process = one
search half (node, GPU), as today.

* :class:`CycleScheduler` -- cycle ``k`` covers native samples
  ``[k*6144, (k+1)*6144)``; a cycle runs when every owned DM's ring
  frontier covers its rows (+ the negative stage-2 extent); if the newest
  complete cycle is more than ``max_lag_cycles`` ahead the scheduler seeks
  forward (counted -- today's lag-recovery seek, per cycle).
* :class:`OwnerService` -- per cycle: ``engine.process_cycle(k)``, the
  half's candidates pooled ONCE through :class:`~dsart.x2.search.c1_cycle.
  C1CyclePool`, one C1 batch per cycle (``C1BatchHeader`` in external
  samples: ``sample_period_specnum`` = 8, ``sample_period_us`` = 524.288 in
  2x; ``dm_idx_global`` = the plan's global fine index, ``fine_dm_idx`` =
  the index within its coarse bucket), monitoring accumulators.
* :func:`c1_geometry` / :class:`MjdClock` / :func:`c1_batch_header` /
  :func:`make_c1_emit` -- the C1 path of :func:`main`: rows in radians
  (``1 / (N cell_lambda)`` per pixel, the 1x convention), one batch per
  cycle with the 2x header (``event_specnum_start = k * 384`` external
  samples, ``sample_period_specnum`` = 8 x 65.536 us, ``mjd_start`` from
  the capture arm record), shipped by the production ``C1TcpEmitter``;
  cutouts by :class:`~dsart.x2.search.cutout_service.CutoutListener` on
  ``cutout_base_port + gpu_half``.
* :func:`mon_payloads` -- the keys WS-D's D11 monitoring reads:
  ``/mon/search_rt/<cn>/compute/<g>``, ``/mon/search_rt/<cn>/dm/<d>``,
  ``/mon/search_rt/<cn>/cutout/<g>`` (published at <= 2 Hz from the host
  thread; GPU duty from the engine's own CUDA-event timing, no extra sync).
* gridkern/PLAN.md wiring (K7, Phase O, Phase R): :func:`add_kbring_arguments`,
  :func:`owner_kernel_from_args`, :func:`engine_config_from_args`,
  :func:`build_dm_inputs`, :func:`build_annulus_inputs` -- the owner kernel
  (``--owner-kernel nearest|kb``), the host/GPU overlap flags and the fan-beam
  annulus mode, shared by :func:`main` and the b8 bench. The defaults (nearest,
  overlap off, annulus off) are today's search, bit for bit.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from .geometry import CYCLE_NATIVE, SEARCH_NODES

__all__ = ["CycleScheduler", "NoCycleYet", "OwnerService", "PrimeRing", "prime_engine",
           "mon_payloads", "c1_rows_for_cycle",
           "c1_geometry", "MjdClock", "MjdEpochError", "c1_batch_header", "make_c1_emit", "main",
           "add_kbring_arguments", "owner_kernel_from_args", "engine_config_from_args",
           "build_dm_inputs", "build_annulus_inputs", "decode_steps"]

_LOG = logging.getLogger("dsart.x2.search.service")
NATIVE_S = 32.768e-6
CYCLE_S = CYCLE_NATIVE * NATIVE_S


class NoCycleYet(TimeoutError):
    """No complete cycle within ``next_cycle``'s timeout (no data: before the arm, or an
    outage upstream); raised before any processing, so the caller may simply wait on."""


class CycleScheduler:
    def __init__(self, plan, ring, *, max_lag_cycles: int = 8) -> None:
        self.plan = plan
        self.ring = ring
        self.max_lag = int(max_lag_cycles)
        self.k: Optional[int] = None
        self.n_seeks = 0
        self.n_skipped = 0
        self.n_startup_skipped = 0
        self._armed = True                      # disarmed while the first cycle runs

    def _ready_cycle(self, pos_name: str = "write_pos") -> Optional[int]:
        """Newest cycle whose rows are released on every owned DM."""
        wp = getattr(self.ring, pos_name, None)
        if wp is None:
            return None
        return int(min((wp(s.d) - s.max_neg) // s.hop for s in self.plan.dms)) - 1

    def peek_next(self, k_done: int) -> int:
        """Non-blocking, no side effects: the cycle :meth:`next_cycle` would hand out
        after ``k_done`` were its rows released now -- ``k_done + 1``, or the target of
        a lag-recovery seek / start-up re-anchor when the newest released cycle is more
        than ``max_lag_cycles`` ahead. The engine's cross-cycle prefetch (PLAN §2 O2)
        copies ahead only when this is ``k_done + 1``."""
        nxt = int(k_done) + 1
        if self.k is None or int(k_done) != self.k:
            return nxt
        ready = self._ready_cycle()
        if ready is not None and ready - nxt > self.max_lag:
            return int(ready)
        return nxt

    def next_cycle(self, *, poll_s: float = 0.002, timeout_s: Optional[float] = None) -> int:
        t_end = None if timeout_s is None else time.monotonic() + float(timeout_s)
        while True:
            ready = self._ready_cycle()
            if ready is None:                                    # no frontier API: block in K0
                self.k = 0 if self.k is None else self.k + 1
                return self.k
            if self.k is None:
                # start at the newest cycle the fan-in QUORUM has (the ring
                # starts empty and its flows start one by one: the deadline
                # edge would hand out a cycle the data has not reached yet)
                q = self._ready_cycle("quorum_pos")
                first = ready if q is None else min(ready, q)
                if first >= 0:
                    self.k, self._armed = first, False
                    return self.k
            else:
                nxt = self.k + 1
                if not self._armed:
                    # the lag clock arms after the first cycle (kernel first
                    # use, history imaging): its backlog is a start-up
                    # re-anchor to the frontier, not a lag-recovery seek
                    self._armed = True
                    if ready - nxt > self.max_lag:
                        self.n_startup_skipped += ready - nxt
                        _LOG.info("start-up re-anchor: cycle %d -> %d", nxt, ready)
                        nxt = ready
                if ready - nxt > self.max_lag:
                    self.n_seeks += 1
                    self.n_skipped += ready - nxt
                    _LOG.warning("lag-recovery seek: cycle %d -> %d", nxt, ready)
                    nxt = ready
                if nxt <= ready:
                    self.k = nxt
                    return self.k
            if t_end is not None and time.monotonic() >= t_end:
                raise NoCycleYet("no complete cycle")
            time.sleep(poll_s)

    def lag_ms(self, k: int) -> Dict[int, float]:
        wp = getattr(self.ring, "write_pos", None)
        if wp is None:
            return {}
        return {s.d: max(0.0, (wp(s.d) - (k + 1) * s.hop) * s.t_native * 32.768e-3)
                for s in self.plan.dms}


class PrimeRing:
    """In-memory stand-in for :class:`~dsart.x2.search.ring.RingV4Source`, used only by
    :func:`prime_engine`: every row of every owned DM is available at once, payload drawn from a
    small random pool (noise-like codes, every row valid)."""

    def __init__(self, plan, formats, pool_rows: int = 2048, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.plan, self.fmt = plan, formats
        self.pool = {s.d: rng.integers(0, 256, size=(s.n_stream, pool_rows, formats[s.d].row_bytes),
                                       dtype=np.uint8) for s in plan.dms}

    def dms(self):
        return sorted(self.pool)

    def row_format(self, d):
        return self.fmt[d]

    def write_pos(self, d):
        return 1 << 40

    @property
    def row_bytes(self):
        return max(int(p.shape[2]) for p in self.pool.values())

    def valid_mask(self, d, t_first, n_rows):
        return np.ones((self.plan.by_d(d).n_stream, int(n_rows)), bool)

    def wait_window(self, d, t_first, n_rows, timeout_s=None):
        return self.wait_window_into(d, t_first, n_rows, out=None, timeout_s=timeout_s)

    supports_stream_ranges = True                 # PLAN §2 O1 chunked copies

    def wait_window_into(self, d, t_first, n_rows, *, out=None, timeout_s=None, streams=None):
        pool = self.pool[d]
        S, n_pool, rb = pool.shape
        s0, s1 = (0, S) if streams is None else (int(streams[0]), int(streams[1]))
        if out is None:
            out = np.empty((s1 - s0, n_rows, self.row_bytes), np.uint8)
        idx = (int(t_first) + np.arange(int(n_rows))) % n_pool
        out[:, :n_rows, :rb] = pool[s0:s1, idx]
        return out, np.ones((s1 - s0, n_rows), bool)

    def counters(self):
        return {}


def prime_engine(oplan, inputs, cfg, *, cycles: int = 2) -> dict:
    """Run ``cycles`` throwaway cycles of a TWIN OwnerEngine on in-memory data before the live
    engine is built, so the first-use costs land here instead of in the live engine's first cycle:
    CUDA caching-allocator growth, FFT plans, first kernel launches, pinned staging. G2 2026-11-06:
    without it the first live cycle took 0.7-0.9 s of a 0.2 s cycle on every half and one half's
    2 s start-up backlog was counted as a lag-recovery seek. The twin and its state are discarded
    (the cache is NOT emptied: the live engine reuses its blocks); GPU backend only."""
    if cycles <= 0 or getattr(cfg, "backend", "gpu") != "gpu":
        return {"cycles": 0}
    import gc
    from .engine import OwnerEngine

    t0 = time.monotonic()
    twin = OwnerEngine(oplan, inputs, PrimeRing(oplan, {d: inputs[d].fmt for d in inputs}), cfg)
    walls = []
    for i in range(int(cycles)):
        t = time.monotonic()
        twin.process_cycle(64 + i)
        walls.append(round(1e3 * (time.monotonic() - t), 1))
    if twin._gpu is not None:
        twin._gpu.pop_gpu_ms()
    if hasattr(twin, "close"):
        twin.close()                     # its prefetched copies + copy pool (PLAN §2 O2)
    del twin
    gc.collect()
    try:
        import torch
        torch.cuda.synchronize()
    except Exception:  # noqa: BLE001 -- CPU-only interpreter
        pass
    out = {"cycles": int(cycles), "cycle_ms": walls, "prime_s": round(time.monotonic() - t0, 2)}
    _LOG.info("engine primed: %s", out)
    return out


def c1_rows_for_cycle(cands, *, geom: dict):
    """2x C1 rows (``services.c1_emit.C1CandidateRow``) for one cycle.

    Sky offsets are LINEAR in the pixel, ``(pix - N // 2) * cell``, never
    wrapped modulo N: an annulus candidate (``candidates.ANNULUS_FLAG``,
    gridkern R6) carries pixels outside the image (< 0 or >= N, out to the
    10 % beam point, ~230 px from the centre), and its row keeps them as they
    are (the C1 wire is ASCII; the cutout request's int16 holds them). Axis
    convention as the 1x rows: candidate ``l`` (image row) is sky m, ``m``
    (image column) is sky l (``cluster.features.centred_pix_offset``)."""
    from ...services.c1_emit import C1CandidateRow

    N = int(geom["n_grid"])
    h = float(N // 2) if N > 0 else 0.0
    rows = []
    for c in cands:
        rows.append(C1CandidateRow(
            snr=float(c.snr),
            l_rad=float(geom.get("l0_rad", 0.0)) + float(geom["cell_l_rad"])
            * (float(c.m) - h),
            m_rad=float(geom.get("m0_rad", 0.0)) + float(geom["cell_m_rad"])
            * (float(c.l) - h),
            l_pix=int(c.l), m_pix=int(c.m), dm_pc_cc=float(c.dm),
            dm_idx_global=int(c.fine_global), fine_dm_idx=int(c.fdm_local),
            event_specnum=int(c.event_specnum), width_samples=int(c.width_ext),
            kernel_id=f"unit:d1:{c.filt}", flags=int(c.flags)))
    return rows


def c1_geometry(cell_lambda: float, n_grid: int) -> dict:
    """C1 / cutout pixel geometry: ``cell_{l,m}_rad = 1 / (N * cell_lambda)``
    -- the 1x ``image_cell_rad`` (``services/search_compute.py``) from the
    value map's own ``cell_lambda`` (the corr grids with the same one);
    ``l0 = m0 = 0``: offsets from the phase centre at pixel ``N // 2``
    (``centred_pix_offset``)."""
    if not (np.isfinite(cell_lambda) and cell_lambda > 0):
        raise ValueError(f"cell_lambda={cell_lambda} must be > 0")
    cell = 1.0 / (float(n_grid) * float(cell_lambda))
    return dict(n_grid=int(n_grid), cell_l_rad=cell, cell_m_rad=cell, l0_rad=0.0, m0_rad=0.0)


class MjdEpochError(RuntimeError):
    """The capture epoch needed to label candidates is unavailable or inconsistent."""


def _read_arm_record():
    """``(ArmRecord | None, reason)`` from ``/mon/snap/1/armed_mjd`` (``prod_inputs``)."""
    from ..prod_inputs import read_arm_record
    return read_arm_record()


class MjdClock:
    """MJD of native sample ``n`` = ``mjd_at_native_0 + n * 32.768 us``.

    Native indices are absolute (SPEC §9: 2 x SNAP specnum; corr_fast ``--x2-epoch
    capture`` starts the first page after an arm at specnum ``u`` at native
    ``prod_inputs.capture_native0(u)``). The anchor is resolved once, at the first query:

    * an explicit ``mjd_at_native_0`` (> 0: replays, tests), else
    * the capture arm record (``read_arm`` -> ``(ArmRecord, reason)``):
      ``armed_mjd - capture_native0(arm_seq) x 32.768 us`` -- the record 1x labels its
      candidates from (``SearchComputeService._read_capture_anchor_mjd``), accepted when
      the first query's data time lags the wall clock by -2..120 s (the 1x rule);
    * otherwise ``strict`` (production) raises :class:`MjdEpochError`; non-strict
      (development) falls back to a wall latch at that query (late by the pipeline
      latency, logged).
    """

    def __init__(self, mjd_at_native_0: float = 0.0, *, read_arm=_read_arm_record,
                 wall=time.time, strict: bool = True) -> None:
        self.anchor: Optional[float] = float(mjd_at_native_0) if mjd_at_native_0 > 0 else None
        self.source = "explicit" if self.anchor is not None else ""
        self._read_arm = read_arm
        self._wall = wall
        self.strict = bool(strict)
        self.record = None

    def _latch(self, n_now: int) -> float:
        wall_anchor = 40587.0 + self._wall() / 86400.0 - float(n_now) * NATIVE_S / 86400.0
        rec, why = self._read_arm() if self._read_arm is not None else (None, "no arm reader")
        if rec is not None:
            anchor = float(rec.mjd_at_native_0)
            lag_s = (wall_anchor - anchor) * 86400.0
            if -2.0 <= lag_s <= 120.0:
                self.anchor, self.source, self.record = anchor, f"arm:{rec.source}", rec
                _LOG.info("x2 mjd_at_native_0 = %.9f from the arm record (armed_mjd %.9f, "
                          "arm_seq %d, %s); native %d lags the wall clock by %.2f s",
                          anchor, rec.armed_mjd, rec.arm_seq, rec.source or "?", n_now, lag_s)
                return self.anchor
            why = (f"the arm record (armed_mjd {rec.armed_mjd:.9f}, arm_seq {rec.arm_seq}) puts "
                   f"native sample {n_now} {lag_s:+.1f} s behind the wall clock (want -2..120 s): "
                   "not this data's arm, or corr_fast is not on --x2-epoch capture")
        if self.strict:
            _LOG.error("x2 MJD epoch unavailable: %s", why)
            raise MjdEpochError(f"x2 MJD epoch unavailable: {why}")
        _LOG.warning("x2 MJD epoch: %s; using the wall latch (labels late by the pipeline "
                     "latency)", why)
        self.anchor, self.source = wall_anchor, "wall"
        _LOG.info("x2 mjd_at_native_0 = %.9f (%s)", self.anchor, self.source)
        return self.anchor

    def mjd_of_native(self, n: int, *, latch_n: Optional[int] = None) -> float:
        """``latch_n``: the newest native sample in hand (the wall latch's
        "now"), default ``n``."""
        anchor = self.anchor if self.anchor is not None else self._latch(
            int(n if latch_n is None else latch_n))
        return float(anchor + float(n) * NATIVE_S / 86400.0)


def c1_batch_header(k: int, *, plan, n_rows: int, search_node_id: int, gpu_half: int,
                    n_grid: int, clock: MjdClock):
    """The C1 batch header of cycle ``k`` of one half (``coinc.wire``): the
    cycle's first external sample, its MJD, ``sample_period_specnum`` in
    65.536-us spec-nums (8 in 2x, 16 in 1x-compat), the half's fine count."""
    from ...coinc import wire
    from ...common.constants import SPECNUM_PERIOD_US

    ext = int(plan.ext_native)
    e0 = int(k) * (CYCLE_NATIVE // ext)
    period_us = float(plan.ext_period_us)
    return wire.build_header(
        cube_id=int(k), event_specnum_start=e0,
        mjd_start=clock.mjd_of_native(e0 * ext, latch_n=(int(k) + 1) * CYCLE_NATIVE),
        sample_period_specnum=int(round(period_us / SPECNUM_PERIOD_US)),
        sample_period_us=period_us, n_grid=int(n_grid),
        n_fdm_in_cube=int(sum(s.n_fdm for s in plan.dms)),
        search_node_id=int(search_node_id), gpu_half=int(gpu_half), n_candidates=int(n_rows))


def make_c1_emit(sender, *, plan, search_node_id: int, gpu_half: int, n_grid: int,
                 clock: MjdClock) -> Callable:
    """:class:`OwnerService` ``emit`` callback: one batch per cycle (also an
    empty one -- C2's per-half liveness) through ``sender.submit(header,
    candidates, rows=...)`` (the production ``services.c1_emit.C1TcpEmitter``)."""
    def emit(k: int, kept, rows) -> bool:
        hdr = c1_batch_header(k, plan=plan, n_rows=len(rows), search_node_id=search_node_id,
                              gpu_half=gpu_half, n_grid=n_grid, clock=clock)
        return bool(sender.submit(hdr, kept, rows=rows))
    return emit


@dataclass
class _Mon:
    cycles: int = 0
    wall_ms: deque = field(default_factory=lambda: deque(maxlen=64))
    gpu_ms: deque = field(default_factory=lambda: deque(maxlen=64))
    lag_ms: Dict[int, float] = field(default_factory=dict)
    cubes_total: Dict[int, int] = field(default_factory=dict)
    fanin: Dict[int, int] = field(default_factory=dict)
    cands: Dict[int, deque] = field(default_factory=dict)
    t_first: Optional[float] = None
    c1_rows: int = 0
    c1_batches: int = 0


class OwnerService:
    def __init__(self, engine, *, search_node_id: int, gpu_half: int, c1_pool=None,
                 emit: Optional[Callable] = None, cutout=None, geom: Optional[dict] = None,
                 max_lag_cycles: int = 8) -> None:
        self.eng = engine
        self.sid = int(search_node_id)
        self.g = int(gpu_half)
        self.sched = CycleScheduler(engine.plan, engine.ring, max_lag_cycles=max_lag_cycles)
        # PLAN §2 O2: the engine prefetches cycle k + 1 only when the scheduler
        # would hand out exactly k + 1 (not a seek target)
        if hasattr(engine, "next_cycle_hint"):
            engine.next_cycle_hint = self.sched.peek_next
        self.c1 = c1_pool
        self.emit = emit
        self.cutout = cutout
        self.geom = dict(geom or dict(n_grid=engine.cfg.n_grid, cell_l_rad=1.0, cell_m_rad=1.0))
        self.mon = _Mon()
        self._stop = threading.Event()

    def step(self, *, timeout_s: Optional[float] = None):
        k = self.sched.next_cycle(timeout_s=timeout_s)
        t_a = time.monotonic()
        res = self.eng.process_cycle(k)
        gms = self.eng._gpu.pop_gpu_ms() if self.eng._gpu is not None else {}
        m = self.mon
        m.cycles += 1
        m.t_first = m.t_first or t_a
        m.wall_ms.append(1e3 * (time.monotonic() - t_a))
        m.gpu_ms.append(float(sum(gms.values())))
        m.lag_ms = self.sched.lag_ms(k)
        for d, r in res.per_dm.items():
            m.cubes_total[d] = m.cubes_total.get(d, 0) + 1
            st = self.eng.states[d]
            rows = (r.t0 + np.arange(st.spec.hop))[:, None] - st.spec.shifts.min(axis=0)[None]
            ok = st.streams.valid[np.arange(st.spec.n_stream)[None, :],
                                  st.streams.slots(rows)].all(axis=0)
            m.fanin[d] = int(ok.sum())
            m.cands.setdefault(d, deque(maxlen=64)).append(len(r.candidates))
        kept, legacy = res.candidates, []
        if self.c1 is not None:
            kept, legacy = self.c1.filter(res.candidates, now_s=time.monotonic(),
                                          search_node_id=self.sid, gpu_half=self.g)
        if self.emit is not None:
            self.emit(k, kept, c1_rows_for_cycle(kept, geom=self.geom))
            m.c1_batches += 1
            m.c1_rows += len(kept)
        return k, res, kept

    def run(self) -> None:
        while not self._stop.is_set():
            self.step(timeout_s=5.0)

    def stop(self) -> None:
        self._stop.set()


def _ring_fanin(ring, d: int) -> dict:
    """Ring v4 fan-in of DM ``d`` for its D11 key (empty for other rings).

    ``fanin_rows_missing_total`` (rows copied without RV_PRESENT) splits by state into
    ``ring_rows_{hole,missing,lapped,mismatch}_total``: ``hole`` = rows the RX writer
    declared lost, ``missing`` = rows not yet written when this half copied them (taken
    early by the fan-in rule). ``ring_writer_rows_{written,hole,late}_total`` are the
    RX writer's DM-wide totals (``late``: a datagram arriving after its rows were already
    final). For the windows counted ``fan_in`` / ``deadline``:
    ``fanin_late_by_stream`` (per stream, how often it was not yet final) and
    ``fanin_short_rows_sum`` (rows the furthest-behind stream was short of the window
    end, summed; / partial+deadline windows = the mean)."""
    fan = getattr(ring, "fan_in", None)
    if fan is None:
        return {}
    f = fan(d)
    w = f["windows"]
    out = dict(fanin_last_status=f["last_status"], fanin_last_n_final=int(f["last_n_final"]),
               fanin_last_wait_ms=float(f["last_waited_ms"]),
               fanin_windows_complete_total=int(w.get("complete", 0)),
               fanin_windows_partial_total=int(w.get("fan_in", 0)),
               fanin_windows_deadline_total=int(w.get("deadline", 0)),
               fanin_rows_missing_total=int(f["rows_missing"]),
               fanin_rows_lapped_total=int(f["rows_lapped"]))
    if "late_by_stream" in f:
        late = [int(x) for x in f["late_by_stream"]]
        top = max(range(len(late)), key=late.__getitem__) if late and max(late) > 0 else -1
        # the list stays in etcd (the Influx pusher keeps scalars only): the most-late
        # stream and its count are the scalar summary
        out.update(fanin_late_by_stream=late,
                   fanin_most_late_stream=top,
                   fanin_most_late_count=late[top] if top >= 0 else 0,
                   fanin_short_rows_sum=int(f.get("short_rows_sum", 0)),
                   fanin_last_short_rows=int(f.get("last_short_rows", 0)))
    rs = getattr(ring, "row_states", None)
    if rs is not None:
        try:
            st = rs(d)
        except Exception:                                    # noqa: BLE001 -- telemetry only
            st = {}
        r, wr = st.get("reader") or {}, st.get("writer") or {}
        if r:
            out.update(ring_rows_present_total=r["present"], ring_rows_hole_total=r["hole"],
                       ring_rows_missing_total=r["missing"],
                       ring_rows_lapped_total=r["lapped"],
                       ring_rows_mismatch_total=r["pattern_mismatch"])
        if wr:
            out.update(ring_writer_rows_written_total=wr["rows_written"],
                       ring_writer_rows_hole_total=wr["rows_hole"],
                       ring_writer_rows_late_total=wr["rows_late"])
    return out


def _status_call(eng, name: str) -> dict:
    """``eng.<name>()`` as a dict ({} when the engine has no such status; ``error`` when it
    raises): the mon thread never dies on a status call."""
    fn = getattr(eng, name, None)
    if not callable(fn):
        return {}
    try:
        st = fn()
        return dict(st) if isinstance(st, dict) else {"status": st}
    except Exception as exc:                                 # noqa: BLE001
        return {"error": f"{name}: {exc!r}"[:300]}


def _kbring_mon(svc: OwnerService) -> dict:
    """gridkern/PLAN.md mon fields of the compute key: ``owner_kernel`` (label),
    ``owner_id`` (the CSR's owner id; = its pattern id for nearest), ``overlap`` (the
    Phase O settings + ``eng.overlap_status()``) and ``annulus`` (mode, set-up error,
    ``eng.annulus_status()``)."""
    from .owner_kernel import NEAREST

    eng = svc.eng
    cfg = eng.cfg
    ok = getattr(svc, "owner_kernel", None) or NEAREST
    owner_id = ""
    for st in getattr(eng, "states", {}).values():
        csr = st.inp.csr
        owner_id = str(getattr(csr, "owner_id", None) or getattr(csr, "pattern_id", "") or "")
        break
    overlap = dict(fetch_threads=int(getattr(cfg, "fetch_threads", 0)),
                   fetch_chunks=int(getattr(cfg, "fetch_chunks", 1)),
                   prefetch_next=bool(getattr(cfg, "prefetch_next", False)),
                   dm_order=str(getattr(cfg, "dm_order", "tier")),
                   layer1_device=bool(getattr(cfg, "layer1_device", False)),
                   gil_switch_ms=round(1e3 * sys.getswitchinterval(), 3),
                   ring_copy=str(getattr(getattr(eng.ring, "r", None), "copy_impl", "")),
                   ring_ranges=bool(getattr(eng.ring, "supports_ranges", False)))
    overlap.update(_status_call(eng, "overlap_status"))
    annulus = dict(mode=str(getattr(cfg, "annulus_mode", "off")))
    req = getattr(svc, "annulus_requested", None)
    if req and req != annulus["mode"]:
        annulus["requested"] = str(req)
    err = getattr(svc, "annulus_error", "")
    if err:
        annulus["error"] = str(err)[:300]
    annulus.update(_status_call(eng, "annulus_status"))
    return dict(owner_kernel=ok.label(), owner_id=owner_id, overlap=overlap, annulus=annulus)


#: compute-key field -> C1CyclePool counter: the width cap / escape governor for every row,
#: and the fan-beam annulus rows' path through C1 (in -> per-cycle cap -> width cap ->
#: escape governor -> metering -> out = sent to C2). Flat scalars (the Influx pusher keeps
#: scalars only); a pool without a counter reads 0.
C1_WIDTH_ANNULUS_MON = (
    ("c1_cands_dropped_width_total", "dropped_width"),
    ("c1_cands_width_escaped_total", "width_escaped"),
    ("c1_cands_escape_throttled_total", "escape_throttled"),
    ("c1_annulus_in_total", "annulus_in"),
    ("c1_annulus_dropped_cap_total", "dropped_annulus_cap"),
    ("c1_annulus_dropped_width_total", "annulus_dropped_width"),
    ("c1_annulus_width_escaped_total", "annulus_width_escaped"),
    ("c1_annulus_dropped_throttled_total", "annulus_dropped_throttled"),
    ("c1_annulus_dropped_meter_total", "annulus_dropped_meter"),
    ("c1_annulus_rows_total", "annulus_out"),
)


def _c1_width_annulus_mon(pool) -> dict:
    cnt = getattr(pool, "counters", None) or {}
    return {k: int(cnt.get(c, 0)) for k, c in C1_WIDTH_ANNULUS_MON}


def mon_payloads(svc: OwnerService, *, opoint: str) -> Dict[str, dict]:
    """``{etcd key: payload}`` for WS-D's D11 keys (``cn`` = search_node_id)."""
    eng, m = svc.eng, svc.mon
    plan = eng.plan
    now = time.time()
    wall = np.array(m.wall_ms) if m.wall_ms else np.zeros(1)
    gpu = np.array(m.gpu_ms) if m.gpu_ms else np.zeros(1)
    dt = max(1e-9, time.monotonic() - (m.t_first or time.monotonic()))
    n_dm = len(plan.dms)
    out = {}
    base = f"/mon/search_rt/{svc.sid}"
    out[f"{base}/compute/{svc.g}"] = dict(
        search_node_id=svc.sid, gpu_half=svc.g, opoint=opoint,
        coarse_dms=",".join(str(s.d) for s in plan.dms), n_dm_owned=n_dm,
        gpu_duty=float(gpu.mean() / (1e3 * CYCLE_S)),
        cubes_per_s=float(sum(m.cubes_total.values()) / dt) if m.t_first else 0.0,
        cubes_per_s_nominal=float(n_dm / CYCLE_S),
        cycle_ms_p50=float(np.percentile(wall, 50)), cycle_ms_p99=float(np.percentile(wall, 99)),
        host_ms_p99=float(np.percentile(np.maximum(wall - gpu, 0.0), 99)),
        ring_lag_ms_max=float(max(m.lag_ms.values(), default=0.0)),
        lag_recovery_seeks_total=svc.sched.n_seeks, cycles_skipped_total=svc.sched.n_skipped,
        c1_batches_sent_total=m.c1_batches, c1_rows_total=m.c1_rows,
        c1_cands_dropped_color_total=(svc.c1.counters["dropped_color"] if svc.c1 else 0),
        c1_cands_dropped_dmfloor_total=(svc.c1.counters["dropped_dmfloor"] if svc.c1 else 0),
        c1_cands_dropped_meter_total=(svc.c1.counters["dropped_meter"] if svc.c1 else 0),
        **_c1_width_annulus_mon(svc.c1),
        pattern_build_ok=int(all(v.get("ok") for v in eng.build_status.values())),
        pattern_id=str(next(iter(eng.build_status.values()), {}).get("pattern_id", "")),
        plan_id=plan.plan_id, ts_wall_unix=now)
    tap = getattr(eng, "psr_tap", None)
    if tap is not None:
        try:
            out[f"{base}/compute/{svc.g}"]["psrtrack"] = tap.status()
        except Exception:                                    # noqa: BLE001
            pass
    out[f"{base}/compute/{svc.g}"].update(_kbring_mon(svc))
    gcm = getattr(svc, "gcmon", None)
    if gcm is not None:
        try:
            out[f"{base}/compute/{svc.g}"]["gc"] = gcm.status()
        except Exception:                                    # noqa: BLE001
            pass
    for s in plan.dms:
        st = eng.states[s.d]
        sk = st.layer2._s_k.detach().cpu().numpy()
        sig = st.sigma_prev if st.sigma_prev is not None else np.zeros(1)
        out[f"{base}/dm/{s.d}"] = dict(
            d=s.d, tier=s.tier, gpu_half=svc.g, n_fdm=s.n_fdm,
            cubes_total=int(m.cubes_total.get(s.d, 0)),
            ring_lag_ms=float(m.lag_ms.get(s.d, 0.0)),
            fanin_streams_present=int(m.fanin.get(s.d, 0)), fanin_streams_expected=s.n_stream,
            **_ring_fanin(eng.ring, s.d),
            s_k_median=float(np.median(sk)), s_k_max=float(np.max(sk)),
            layer1_sigma_median=float(np.median(sig)), layer1_sigma_min=float(np.min(sig)),
            c1_cands_per_cycle_mean=float(np.mean(m.cands.get(s.d, [0]))), ts_wall_unix=now)
    cut = dict(search_node_id=svc.sid, gpu_half=svc.g, ts_wall_unix=now)
    wp = getattr(eng.ring, "write_pos", None)
    if wp is not None:
        cut["raw_ring_newest_ext"] = int(min((wp(s.d) - s.max_neg) * plan.ext_factor(s) - 1
                                             for s in plan.dms))
    if svc.cutout is not None:
        c = svc.cutout.counters
        cut.update(cutout_requests_total=c["requests"], cutout_accepted_total=c["accepted"],
                   cutout_done_total=c["done"], cutout_partial_total=c["partial"],
                   cutout_failed_total=c["failed"],
                   cutout_failed_queue_full_total=c["failed_queue_full"],
                   cutout_failed_plan_mismatch_total=c["failed_plan_mismatch"],
                   c2_trigger_v1_ignored=c["c2_trigger_v1_ignored"],
                   cutout_queue_depth=len(svc.cutout._q),
                   cutout_last_latency_ms=getattr(svc.cutout, "last_latency_ms", 0))
    out[f"{base}/cutout/{svc.g}"] = cut
    return out


class MonThread(threading.Thread):
    """Publishes :func:`mon_payloads` every ``interval_s`` (>= 0.5 s)."""

    def __init__(self, svc: OwnerService, *, opoint: str, put: Callable[[str, dict], None],
                 interval_s: float = 2.0) -> None:
        super().__init__(daemon=True, name="x2-mon")
        self.svc, self.opoint, self.put = svc, opoint, put
        self.interval = max(0.5, float(interval_s))
        self.stop_ev = threading.Event()

    def run(self) -> None:
        while not self.stop_ev.wait(self.interval):
            try:
                for k, v in mon_payloads(self.svc, opoint=self.opoint).items():
                    self.put(k, v)
            except Exception:                                    # noqa: BLE001
                _LOG.warning("x2 mon publish failed", exc_info=True)


def _etcd_put() -> Callable[[str, dict], None]:
    store = None

    def put(key: str, payload: dict) -> None:
        nonlocal store
        if store is None:
            from dsautils.dsa_store import DsaStore
            store = DsaStore()
        store.put_dict(key, payload)
    return put


# ---------------------------------------------------------------------------
# gridkern/PLAN.md wiring: owner kernel (K7), host/GPU overlap (Phase O), annulus (Phase R)
# ---------------------------------------------------------------------------

ANNULUS_MODES = ("off", "shadow", "emit")
DM_ORDERS = ("tier", "ready")
DEFAULT_ANNULUS_DIR = "/home/ubuntu/data/psrtrack/annulus"


def _positive_int(v: str) -> int:
    try:
        x = int(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{v!r} is not an integer") from None
    if x < 1:
        raise argparse.ArgumentTypeError(f"{x} must be >= 1")
    return x


def _positive_float(v: str) -> float:
    try:
        x = float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{v!r} is not a number") from None
    if not (np.isfinite(x) and x > 0):
        raise argparse.ArgumentTypeError(f"{x} must be > 0")
    return x


def _unit_fraction(v: str) -> float:
    try:
        x = float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{v!r} is not a number") from None
    if not (np.isfinite(x) and 0.0 <= x <= 1.0):
        raise argparse.ArgumentTypeError(f"{x} must be in [0, 1]")
    return x


RING_C_ENV = "DSART_X2_RING_C_HALVES"


def ring_copy_c_requested(gpu_half: int, env: Optional[str] = None) -> bool:
    """Whether this GPU half copies the ring with ``rx4_pread_copy`` (one GIL-free C call;
    gridkern RESULTS §6.6) rather than the numpy pread path. ``$DSART_X2_RING_C_HALVES``
    is a comma list of GPU halves (``"0"``, ``"0,1"``, ``"all"``) that both halves
    carry, so an A/B needs no per-half config (as ``DSART_X2_GC_FREEZE_HALVES``).
    Unset = every half (C wherever the loaded ``.so`` has it); empty = none. The copy
    returns the same bytes and validity either way: only its GIL traffic differs."""
    raw = os.environ.get(RING_C_ENV) if env is None else env
    if raw is None:
        return True
    items = {s.strip().lower() for s in raw.split(",") if s.strip()}
    return "all" in items or str(int(gpu_half)) in items


def _r_px_arg(v: str) -> Optional[float]:
    """``auto`` (None: the 10 % primary-beam point) or a radius > 0 in pixels."""
    s = str(v).strip().lower()
    if s in ("auto", "none", ""):
        return None
    try:
        x = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{v!r}: auto or a radius in pixels") from None
    if not (np.isfinite(x) and x > 0):
        raise argparse.ArgumentTypeError(f"{v!r}: the radius must be > 0")
    return x


def add_kbring_arguments(p: argparse.ArgumentParser) -> None:
    """The gridkern/PLAN.md flags. Every default is today's search, bit for bit: nearest
    owner kernel, overlap off (the flags left unset keep the ``EngineConfig`` defaults),
    annulus off."""
    g = p.add_argument_group("owner kernel (gridkern/PLAN.md K7)")
    g.add_argument("--owner-kernel", default="nearest", choices=("nearest", "kb"),
                   help="owner-side gridding of each class value: nearest = its one cell "
                        "(today); kb = Kaiser-Bessel over --owner-kernel-support cells "
                        "(baselines op-points only; on a gridded op-point it falls back to "
                        "nearest, the op-point rollback)")
    g.add_argument("--owner-kernel-support", default="1.5,1.5", metavar="WU,WV",
                   help="KB support in cells per axis (one number = both axes); ignored "
                        "for nearest")
    g.add_argument("--owner-kernel-beta", default="auto", metavar="auto|BU,BV",
                   help="KB shape per axis; auto = the study's beta for the support "
                        "(owner_kernel.DEFAULT_BETA)")
    o = p.add_argument_group("host/GPU overlap (gridkern/PLAN.md Phase O; candidates unchanged)")
    o.add_argument("--fetch-threads", type=_positive_int, default=None,
                   help="ring -> pinned copy threads (O1; unset = EngineConfig, 3)")
    o.add_argument("--fetch-chunks", type=_positive_int, default=None,
                   help="copy each DM window in this many stream ranges (O1; unset = 1)")
    o.add_argument("--prefetch-next", action=argparse.BooleanOptionalAction, default=None,
                   help="copy cycle k+1's rows while cycle k runs (O2; unset = off)")
    o.add_argument("--dm-order", choices=DM_ORDERS, default=None,
                   help="tier = tier A first (today); ready = whichever DM's copy lands first "
                        "(O3; unset = tier)")
    o.add_argument("--layer1-device", action=argparse.BooleanOptionalAction, default=None,
                   help="Layer-1 update on the device, no A->B D2H (O4; unset = off)")
    o.add_argument("--stream-poll-ms", type=_positive_float, default=None,
                   help="streaming prefetch: the lead chunk's shortest ring-poll sleep "
                        "(unset = EngineConfig, 1 ms)")
    o.add_argument("--stream-max-sleep-ms", type=_positive_float, default=None,
                   help="streaming prefetch: the lead chunk's longest ring-poll sleep "
                        "(unset = EngineConfig, 4 ms)")
    o.add_argument("--gil-switch-ms", type=_positive_float, default=None,
                   help="sys.setswitchinterval for this process: bounds how long the cycle "
                        "thread waits for the GIL behind the copy threads (unset = Python's "
                        "5 ms)")
    r = p.add_argument_group("fan-beam annulus (gridkern/PLAN.md Phase R)")
    r.add_argument("--annulus", default="off", choices=ANNULUS_MODES,
                   help="off (today); shadow = detect + log (node log, JSONL under "
                        "--annulus-dir, mon counts), nothing to C1; emit = also to C1 (needs "
                        "the h23 side). Baselines op-points only; a set-up failure logs, "
                        "publishes annulus.error in mon and runs the box search alone")
    r.add_argument("--annulus-dir", default=DEFAULT_ANNULUS_DIR,
                   help="shadow-mode candidate log directory")
    r.add_argument("--annulus-n1", type=_positive_int, default=None,
                   help="1-D grid cells at 45\" sampling (unset = EngineConfig, 2048)")
    r.add_argument("--annulus-r-px", type=_r_px_arg, default=None, metavar="auto|PX",
                   help="disc radius in image pixels (auto = the 10%% primary-beam point, "
                        "230.4 px at 1405 MHz)")
    r.add_argument("--annulus-emit-min-vf", type=_unit_fraction, default=None, metavar="F",
                   help="emit gate: a partial-fan-in cycle is emitted only if at least this "
                        "fraction of its images had every stream row (unset = EngineConfig, "
                        "1.0 = drop any cycle with a missing row; 0.9 keeps the ring searching "
                        "~90-95 %% of the time, gridkern RESULTS 10.10)")


def owner_kernel_from_args(a):
    """``OwnerKernel`` of ``--owner-kernel / -support / -beta`` (ValueError when invalid)."""
    from .owner_kernel import parse_owner_kernel
    return parse_owner_kernel(getattr(a, "owner_kernel", "nearest"),
                              getattr(a, "owner_kernel_support", None),
                              getattr(a, "owner_kernel_beta", None))


#: EngineConfig fields set from the Phase O / R flags when given (unset = the dataclass default).
_ENGINE_FLAG_FIELDS = ("fetch_threads", "fetch_chunks", "prefetch_next", "dm_order",
                       "layer1_device", "stream_poll_ms", "stream_max_sleep_ms",
                       "annulus_n1", "annulus_r_px", "annulus_emit_min_vf")


def engine_config_from_args(a, **base):
    """``EngineConfig(**base)`` plus the Phase O / R flags of ``a``; a flag left unset keeps
    the dataclass default (today's behaviour), ``--annulus`` sets ``annulus_mode``."""
    from .engine import EngineConfig

    kw = dict(base)
    for name in _ENGINE_FLAG_FIELDS:
        v = getattr(a, name, None)
        if v is not None:
            kw[name] = v
    kw.setdefault("annulus_mode", str(getattr(a, "annulus", "off") or "off"))
    if kw["annulus_mode"] not in ANNULUS_MODES:
        raise ValueError(f"annulus mode {kw['annulus_mode']!r}: one of {ANNULUS_MODES}")
    if kw.get("dm_order", "tier") not in DM_ORDERS:
        raise ValueError(f"dm_order {kw['dm_order']!r}: one of {DM_ORDERS}")
    return EngineConfig(**kw)


def decode_steps(op) -> tuple:
    """Frame-v2 decode steps ``(s_main, s_heavy)`` in sigma_hat units (Phase 0):
    s_main by bits_main (8: 0.3534, 10: 0.1932, 12: 0.1055), s_heavy by n_sub
    (2: 0.0773, 4: 0.0547)."""
    s_main = {8: 0.3534, 10: 0.1932, 12: 0.1055}[int(op.bits_main)]
    s_heavy = {2: 0.0773, 4: 0.0547}[int(op.n_sub)]
    return s_main, s_heavy


def effective_kbring(op, owner_kernel, annulus_mode: str) -> tuple:
    """``(owner_kernel, annulus_mode, notes)`` actually run on op-point ``op``. KB and the
    annulus need the exact (u, v) of each class value, so on a gridded op-point (the
    op-point rollback, which renders the same 2x template) they fall back to nearest / off
    with a note instead of failing the half."""
    from .owner_kernel import NEAREST

    notes = []
    if getattr(op, "value_kind", "baselines") != "baselines":
        if not owner_kernel.is_nearest:
            notes.append(f"--owner-kernel {owner_kernel.label()} needs a baselines op-point; "
                         f"{op.opoint_id} is {op.value_kind}: running nearest")
            owner_kernel = NEAREST
        if annulus_mode != "off":
            notes.append(f"--annulus {annulus_mode} needs a baselines op-point; "
                         f"{op.opoint_id} is {op.value_kind}: annulus off")
            annulus_mode = "off"
    return owner_kernel, annulus_mode, notes


def _accepts(fn, name: str) -> bool:
    import inspect
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in ps or any(p.kind is p.VAR_KEYWORD for p in ps.values())


def build_dm_inputs(vm, op, owner_kernel=None):
    """The half's ``DmInputs`` from the value map: nearest = today's call exactly
    (bit-identical); kb = MAP's ``dm_inputs_from_value_map(..., owner_kernel=...)`` (KB
    CSR weights + noise map). RuntimeError when this build cannot honour the kernel."""
    from .valuemap import dm_inputs_from_value_map

    s_main, s_heavy = decode_steps(op)
    kw = dict(s_main=s_main, s_heavy=s_heavy, bits_main=op.bits_main)
    if owner_kernel is None or owner_kernel.is_nearest:
        return dm_inputs_from_value_map(vm, **kw)
    if getattr(op, "value_kind", "") != "baselines":
        raise RuntimeError(f"owner kernel {owner_kernel.label()} needs a baselines op-point, "
                           f"not {op.opoint_id}")
    if not _accepts(dm_inputs_from_value_map, "owner_kernel"):
        raise RuntimeError(f"owner kernel {owner_kernel.label()}: this build's "
                           "valuemap.dm_inputs_from_value_map takes no owner_kernel "
                           "(gridkern/PLAN.md K1-MAP is not in it); run --owner-kernel nearest")
    return dm_inputs_from_value_map(vm, owner_kernel=owner_kernel, **kw)


#: Where :func:`build_annulus_inputs` looks for ANN's builder (PLAN §4 R1), in order.
ANNULUS_BUILDERS = ("AnnulusInputs.from_value_map", "AnnulusInputs.build",
                    "build_annulus_inputs", "annulus_inputs_from_value_map")


def build_annulus_inputs(vm, inp, op, *, mode: str, n1: Optional[int] = None,
                         r_px: Optional[float] = None, out_dir: Optional[str] = None) -> tuple:
    """``(AnnulusInputs | None, error)`` for ``DmInputs.annulus`` (PLAN §4 R1). ``mode`` off
    -> ``(None, "")``. Never raises: a missing module / builder or a failing build comes
    back as ``(None, reason)`` and the caller runs the box search alone. The builder gets
    the value map positionally and whichever of ``dm_inputs``, ``n1``, ``r_px``, ``out_dir``
    it accepts (None values are not passed)."""
    if mode == "off":
        return None, ""
    if getattr(op, "value_kind", "") != "baselines":
        return None, f"--annulus {mode} needs a baselines op-point, not {op.opoint_id}"
    try:
        from . import annulus as ann_mod
    except ImportError as exc:
        return None, f"--annulus {mode}: dsart.x2.search.annulus is not in this build ({exc})"
    builder = None
    for path in ANNULUS_BUILDERS:
        obj = ann_mod
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if callable(obj):
            builder = obj
            break
    if builder is None:
        return None, (f"--annulus {mode}: dsart.x2.search.annulus has none of "
                      f"{', '.join(ANNULUS_BUILDERS)}")
    kw = {}
    for name, val in (("dm_inputs", inp), ("n1", n1), ("r_px", r_px), ("out_dir", out_dir)):
        if val is not None and _accepts(builder, name):
            kw[name] = val
    try:
        return builder(vm, **kw), ""
    except Exception as exc:                                 # noqa: BLE001 -- box search first
        _LOG.exception("annulus set-up failed")
        return None, f"--annulus {mode}: set-up failed: {exc!r}"[:500]


def main(argv: Optional[List[str]] = None) -> int:
    """2x search half. Arguments mirror the 1x service where they apply."""
    p = argparse.ArgumentParser(description="dsart 2x search half (owner engine)")
    p.add_argument("--opoint", required=True)
    p.add_argument("--plan-path", required=True, help="TieredDmPlan npz (SPEC §2)")
    p.add_argument("--plan-id", default=None,
                   help="refuse a plan whose plan_id differs (the set's ${plan_id}, SPEC §10)")
    p.add_argument("--t-int-search-us", type=float, default=None,
                   help="must equal the op-point's T_ext (SPEC §10 explicit time units)")
    p.add_argument("--chan-sum-factor", type=int, default=None,
                   help="must equal the op-point's chan_sum_factor (SPEC §10)")
    p.add_argument("--search-node-id", type=int, required=True, help="cn: 1, 2, 9, 13")
    p.add_argument("--gpu-half", type=int, required=True)
    p.add_argument("--shm-name", required=True, help="ring v4 (WS-T)")
    p.add_argument("--antpos-path", required=True,
                   help="cal blob (antennas.out) or an antpos npz (value map, SPEC §3)")
    p.add_argument("--obs-dec-deg", type=float, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fft-mode", default="fused", choices=("fused", "warp", "pruned", "irfft2"))
    p.add_argument("--bank", default="b3x", choices=("b3x", "box"))
    p.add_argument("--c1-host", default="", help="C2 host (C1 batches, cutout status); '' = off")
    p.add_argument("--c1-port", type=int, default=11500)
    p.add_argument("--c1-queue-depth", type=int, default=16)
    p.add_argument("--mjd-at-native-0", type=float, default=0.0,
                   help="MJD of native sample 0 (replays); 0 = from the capture arm record")
    p.add_argument("--mjd-epoch", default="capture", choices=("capture", "capture-or-wall"),
                   help="capture: the arm record or refuse to label (production); "
                        "capture-or-wall: fall back to a wall latch (development)")
    p.add_argument("--cutout-bind-host", default="", help="'' = no cutout listener")
    p.add_argument("--cutout-base-port", type=int, default=11227)
    p.add_argument("--cutout-status-port", type=int, default=11501)
    p.add_argument("--cutout-root", default="/home/ubuntu/data/c2/cutouts")
    p.add_argument("--upload-dest-host", default="", help="cutout/raw uploads (rsync); '' = off")
    p.add_argument("--upload-dest-root", default="/dataz/dsa110/candidates")
    p.add_argument("--raw-bwlimit-kbps", type=int, default=50_000)
    # age/size backstop over --cutout-root (today's c1.retention over c1.dump_root; the
    # sweeper sweeps the x2 cutouts / raw_s product dirs per half)
    p.add_argument("--cutout-retention-max-age-h", type=float, default=96.0)
    p.add_argument("--cutout-retention-max-total-gb", type=float, default=150.0,
                   help="0 = no retention sweeper")
    p.add_argument("--cutout-retention-low-water-gb", type=float, default=120.0)
    p.add_argument("--max-lag-cycles", type=int, default=8,
                   help="seek forward when the newest complete cycle is this far ahead "
                        "(2026-11-11: 8 = 1.6 s made every half seek ~10 s after each C2 dump, "
                        "during the cutout build)")
    p.add_argument("--cutout-batch-pause-s", type=float, default=0.0,
                   help="pause between cutout re-imaging batches (spreads the build's PCIe / "
                        "host-memory load against the live search)")
    p.add_argument("--mon-interval-s", type=float, default=2.0)
    p.add_argument("--max-cycles", type=int, default=0)
    p.add_argument("--ring-access", default="pread", choices=("pread", "mmap"),
                   help="ring v4 read path (SPEC §6; pread maps nothing -- the n13 incident)")
    p.add_argument("--ring-attach-timeout-s", type=float, default=60.0)
    p.add_argument("--k3b", default="reg", choices=("v1", "fused", "cuda", "reg"))   # G0 timing pick
    p.add_argument("--k1", default="staged", choices=("triton", "staged"))
    p.add_argument("--prime-cycles", type=int, default=2,
                   help="throwaway cycles of a twin engine on in-memory data before the live engine "
                        "(first-use costs out of the first live cycle; 0 = off)")
    # pulsar track tap (docs/x2/psrfold/CONTRACT.md): jobs from etcd /cmd/psrtrack/,
    # per-stream pulsar-beam filterbanks under --psrtrack-dir/<job_id>/
    p.add_argument("--psrtrack-enable", action="store_true",
                   help="run the pulsar track tap (default off)")
    p.add_argument("--psrtrack-dir", default="/home/ubuntu/data/psrtrack")
    p.add_argument("--psrtrack-budget-ms", type=float, default=3.0,
                   help="per-cycle tap cost (host or GPU) reported as over budget (telemetry; "
                        "ring lag, not this, pauses the tap)")
    p.add_argument("--psrtrack-max-jobs", type=int, default=8, help="concurrent jobs per half")
    p.add_argument("--psrtrack-poll-s", type=float, default=5.0, help="etcd job poll period")
    p.add_argument("--psrtrack-budget-lag-ms", type=float, default=600.0,
                   help="the tap pauses (rows zero-filled) while the half's ring lag is above "
                        "this (normal 190-260 ms)")
    p.add_argument("--psrtrack-resume-lag-ms", type=float, default=400.0,
                   help="a paused tap resumes once the ring lag is back under this")
    p.add_argument("--psrtrack-lag-drop-ms", type=float, default=None,
                   help="deprecated, ignored (2026-12-04: lag pauses the tap, never drops a job)")
    p.add_argument("--log-level", default="INFO")
    add_kbring_arguments(p)
    a = p.parse_args(argv)                  # strict: a stray (e.g. 1x) argument fails loudly
    logging.basicConfig(level=getattr(logging, a.log_level.upper(), logging.INFO))
    import dataclasses

    from ...x2.opoint import opoint_from_id
    from ..prod_inputs import load_plan, node_index_of_cn
    from .c1_cycle import C1CycleConfig, C1CyclePool
    from .engine import OwnerEngine
    from .geometry import owner_plan_from_tiered

    op = opoint_from_id(a.opoint)
    if a.t_int_search_us is not None and abs(a.t_int_search_us - op.t_ext_us) > 1e-6:
        p.error(f"--t-int-search-us {a.t_int_search_us} != {op.opoint_id} T_ext {op.t_ext_us}")
    if a.chan_sum_factor is not None and a.chan_sum_factor != op.chan_sum_factor:
        p.error(f"--chan-sum-factor {a.chan_sum_factor} != {op.opoint_id} "
                f"{op.chan_sum_factor}")
    if a.gpu_half not in (0, 1):
        p.error(f"--gpu-half {a.gpu_half}: 0 or 1")
    try:
        okern = owner_kernel_from_args(a)
    except ValueError as exc:
        p.error(str(exc))
    okern, ann_mode, kb_notes = effective_kbring(op, okern, a.annulus)
    for note in kb_notes:
        _LOG.warning("x2 %s", note)
    a.owner_kernel_requested, a.owner_kernel = a.owner_kernel, okern   # psr tap: the EFFECTIVE kernel
    try:
        cfg = engine_config_from_args(
            a, backend="gpu", fft_mode=a.fft_mode,
            families=("b3x",) if a.bank == "b3x" else ("b",), wait_timeout_s=10.0,
            k3b_impl=a.k3b, k1_impl=a.k1, annulus_mode=ann_mode)
    except (TypeError, ValueError) as exc:
        p.error(str(exc))
    half = node_index_of_cn(a.search_node_id) * 2 + int(a.gpu_half)
    node = SEARCH_NODES[half // 2]
    plan = load_plan(a.plan_path, op, a.plan_id)
    oplan = owner_plan_from_tiered(plan, half=half)
    vm = _value_map_for(op, a.antpos_path, a.obs_dec_deg)
    try:
        inp = build_dm_inputs(vm, op, okern)
    except RuntimeError as exc:
        _LOG.error("x2 half %d: %s", half, exc)
        return 2
    ann_err = "; ".join(n for n in kb_notes if "--annulus" in n)
    if cfg.annulus_mode != "off":
        ann, why = build_annulus_inputs(vm, inp, op, mode=cfg.annulus_mode, n1=cfg.annulus_n1,
                                        r_px=cfg.annulus_r_px, out_dir=a.annulus_dir)
        if ann is None:
            _LOG.error("x2 half %d: %s -- the box search runs without the annulus", half, why)
            ann_err = why
            cfg = dataclasses.replace(cfg, annulus_mode="off")
        else:
            inp = dataclasses.replace(inp, annulus=ann)
    from .ring import RingV4Source                           # WS-T reader, SPEC §6
    if not ring_copy_c_requested(a.gpu_half):
        os.environ["DSART_RX4_PREAD_C"] = "0"                # recv_ring: the numpy pread path
    ring = RingV4Source.open(a.shm_name, owned=[s.d for s in oplan.dms], access=a.ring_access,
                             attach_timeout_s=a.ring_attach_timeout_s)
    inputs = {s.d: inp for s in oplan.dms}
    ring.validate(oplan, inputs, vmap=vm)                    # fail loudly (SPEC §7)
    prime_engine(oplan, inputs, cfg, cycles=a.prime_cycles)
    eng = OwnerEngine(oplan, inputs, ring, cfg)
    _LOG.info("x2 half %d (%s g%d) status: %s", half, node, a.gpu_half, eng.status())
    _LOG.info("x2 half %d owner kernel %s (owner id %s); overlap fetch_threads=%d "
              "fetch_chunks=%d prefetch_next=%s dm_order=%s layer1_device=%s; annulus %s%s",
              half, okern.label(), getattr(inp.csr, "owner_id", None) or inp.csr.pattern_id,
              cfg.fetch_threads, cfg.fetch_chunks, cfg.prefetch_next, cfg.dm_order,
              cfg.layer1_device, cfg.annulus_mode,
              f" (requested {a.annulus}: {ann_err})" if ann_err else "")
    pool = C1CyclePool(C1CycleConfig(chan_sum_factor=int(op.chan_sum_factor),
                                     ext_period_us=float(op.t_ext_us)))
    geom = c1_geometry(vm.cell_lambda, cfg.n_grid)
    clock = MjdClock(a.mjd_at_native_0, strict=a.mjd_epoch == "capture")
    emitter = emit = None
    if a.c1_host:
        from ...services.c1_emit import C1EmitConfig, C1TcpEmitter
        emitter = C1TcpEmitter(config=C1EmitConfig(
            host=a.c1_host, port=int(a.c1_port), search_node_id=int(a.search_node_id),
            gpu_half=int(a.gpu_half), queue_depth=int(a.c1_queue_depth)))
        emitter.start()
        emit = make_c1_emit(emitter, plan=oplan, search_node_id=a.search_node_id,
                            gpu_half=a.gpu_half, n_grid=cfg.n_grid, clock=clock)
    producer = listener = retention = None
    if a.cutout_bind_host:
        from pathlib import Path

        from .cutout_service import CutoutListener, CutoutProducer, make_uploaders
        ext = int(oplan.ext_native)
        producer = CutoutProducer(eng, search_node_id=a.search_node_id, gpu_half=a.gpu_half,
                                  out_root=Path(a.cutout_root), plan=plan,
                                  plan_id=int(plan.plan_id), geometry=geom, value_map=vm,
                                  owner_kernel=okern,
                                  clock_mjd=lambda t0e: clock.mjd_of_native(int(t0e) * ext),
                                  batch_pause_s=float(a.cutout_batch_pause_s))
        if a.upload_dest_host:
            producer.uploaders = make_uploaders(sid=a.search_node_id, g=a.gpu_half,
                                                dest_host=a.upload_dest_host,
                                                dest_root=a.upload_dest_root,
                                                raw_bwlimit_kbps=a.raw_bwlimit_kbps)
            for up in producer.uploaders:
                up.start()
        listener = CutoutListener(producer, bind_host=a.cutout_bind_host,
                                  base_port=a.cutout_base_port, c2_host=a.c1_host or "h23",
                                  status_port=a.cutout_status_port, event_root=Path(a.cutout_root))
        threading.Thread(target=listener.run, daemon=True, name="x2-cutout").start()
        if a.cutout_retention_max_total_gb > 0:
            from ...dump.cube_retention import CubeRetentionConfig, CubeRetentionSweeper
            Path(a.cutout_root).mkdir(parents=True, exist_ok=True)
            retention = CubeRetentionSweeper(CubeRetentionConfig(
                dump_root=Path(a.cutout_root), max_age_h=a.cutout_retention_max_age_h,
                max_total_gb=a.cutout_retention_max_total_gb,
                low_water_gb=a.cutout_retention_low_water_gb),
                thread_name=f"cutout-retention-g{a.gpu_half}")
            retention.start()
    svc = OwnerService(eng, search_node_id=a.search_node_id, gpu_half=a.gpu_half, c1_pool=pool,
                       emit=emit, cutout=producer, geom=geom,
                       max_lag_cycles=int(a.max_lag_cycles))
    svc.owner_kernel = okern                                 # mon: owner_kernel / annulus
    svc.annulus_requested = a.annulus
    svc.annulus_error = ann_err
    from .gcmon import FREEZE_ENV, GcMon, freeze_requested
    svc.gcmon = GcMon().install()                            # mon "gc": collector pauses
    if freeze_requested(a.gpu_half):
        n_frozen = svc.gcmon.freeze()
        _LOG.info("x2 half %d: gc.freeze moved %d objects to the permanent generation "
                  "(%.0f ms; %s)", half, n_frozen, svc.gcmon.freeze_ms, FREEZE_ENV)
    else:
        _LOG.info("x2 half %d: gc not frozen (%s=%r); collector pauses timed in mon 'gc'",
                  half, FREEZE_ENV, os.environ.get(FREEZE_ENV, ""))
    if a.gil_switch_ms is not None:
        sys.setswitchinterval(1e-3 * a.gil_switch_ms)
    _LOG.info("x2 half %d: GIL switch interval %.2f ms (%s); stream poll %.1f-%.1f ms; "
              "ring copy %s%s", half, 1e3 * sys.getswitchinterval(),
              "--gil-switch-ms" if a.gil_switch_ms is not None else "Python default",
              cfg.stream_poll_ms, cfg.stream_max_sleep_ms,
              getattr(getattr(ring, "r", None), "copy_impl", "?"),
              " (+ ragged increments)" if getattr(ring, "supports_ranges", False) else "")
    mon = MonThread(svc, opoint=a.opoint, put=_etcd_put(), interval_s=a.mon_interval_s)
    mon.start()
    tap, tap_link = (start_psr_tap(svc, a, node=node, geom=geom, clock=clock)
                     if a.psrtrack_enable else (None, None))
    n = 0
    idle_s = 0.0
    try:
        while a.max_cycles <= 0 or n < a.max_cycles:
            try:
                svc.step(timeout_s=30.0)
            except NoCycleYet:
                # no data yet (dsart_rt starts the halves before the arm) or a corr /
                # search_rx outage: keep waiting, the scheduler re-anchors on the data
                idle_s += 30.0
                _LOG.warning("x2 half %d: no complete cycle for %.0f s (not armed yet, or no "
                             "frames reach the ring); waiting", half, idle_s)
                continue
            idle_s = 0.0
            n += 1
    finally:
        mon.stop_ev.set()
        if tap is not None:
            eng.psr_tap = None
            tap.stop()
        if tap_link is not None:
            tap_link.stop()
        if listener is not None:
            listener.stop()
        if emitter is not None:
            emitter.stop()
        if retention is not None:
            retention.stop()
        try:
            eng.close()                  # drain prefetch / streaming jobs + copy pool (PLAN §2 O2)
        except Exception:  # noqa: BLE001 - shutdown path
            _LOG.exception("x2 half %d: engine close", half)
    return 0


def start_psr_tap(svc: "OwnerService", a, *, node: str, geom: dict, clock: "MjdClock") -> tuple:
    """Attach the pulsar track tap to the half's engine: ``(PsrTap, EtcdLink)``.

    A set-up failure is LOUD (gridkern PLAN.md K5): logged at ERROR, and a
    :class:`~dsart.x2.psr.tap.FailedTap` takes the tap's place so the half's mon
    payload (``/mon/search_rt/<sid>/compute/<g>``) carries ``psrtrack.error`` (and
    ``psrtrack.enabled = False``); the search runs on. Returns ``(FailedTap, None)``
    then. A running tap publishes ``psrtrack.error`` too: "" or the DMs whose tap
    tables failed (their jobs fail with that error)."""
    link = None
    try:
        from ..psr.jobs import EtcdLink
        from ..psr.tap import PsrTap, TapConfig

        link = EtcdLink(poll_s=a.psrtrack_poll_s)
        sched, m = svc.sched, svc.mon

        def lag():
            return float(max(m.lag_ms.values(), default=0.0)), int(sched.n_seeks)

        kern = getattr(a, "owner_kernel", None)
        if kern is not None and not hasattr(kern, "label"):
            try:
                from .owner_kernel import parse_owner_kernel
                kern = parse_owner_kernel(str(kern), getattr(a, "owner_kernel_support", None),
                                          getattr(a, "owner_kernel_beta", None))
            except Exception:                                # noqa: BLE001
                kern = str(kern)
        tap = PsrTap(svc.eng, cfg=TapConfig(out_dir=a.psrtrack_dir,
                                            budget_ms=float(a.psrtrack_budget_ms),
                                            max_jobs=int(a.psrtrack_max_jobs),
                                            budget_lag_ms=float(a.psrtrack_budget_lag_ms),
                                            resume_lag_ms=float(a.psrtrack_resume_lag_ms)),
                     sid=svc.sid, g=svc.g, host=node, cell_rad=float(geom["cell_l_rad"]),
                     mjd_of_native=clock.mjd_of_native, jobs=link.snapshot,
                     publish=link.publish, lag_fn=lag, owner_kernel=kern,
                     opoint=getattr(a, "opoint", None))
        link.start()
        tap.start()
        svc.eng.psr_tap = tap
        _LOG.info("psrtrack tap on: dir %s, budget %.1f ms, max %d jobs, owner kernel %s "
                  "(%d cell(s) per value)%s", a.psrtrack_dir, a.psrtrack_budget_ms,
                  a.psrtrack_max_jobs, tap.owner_kernel, tap.n_slots,
                  f"; ERRORS: {tap.status()['error']}" if tap.geom_errors else "")
        return tap, link
    except Exception as exc:                                 # noqa: BLE001 -- search first
        _LOG.error("psrtrack tap set-up FAILED; the search runs without it (mon "
                   "psrtrack.error): %r", exc, exc_info=True)
        if link is not None and link.is_alive():
            try:
                link.stop()
            except Exception:                                # noqa: BLE001
                pass
        from ..psr.tap import FailedTap
        failed = FailedTap(f"set-up failed: {exc!r}"[:500])
        svc.eng.psr_tap = failed
        return failed, None


def _value_map_for(op, antpos_path: str, dec_deg: float):
    """The value map corr_fast and search_rx build for the same inputs
    (``dsart.x2.prod_inputs``: cal blob or antpos npz, the canonical DEC)."""
    from ..prod_inputs import value_map_for
    return value_map_for(op, antpos_path, dec_deg)
