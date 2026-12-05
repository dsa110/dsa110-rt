"""Phase O host/GPU overlap (docs/x2/gridkern/PLAN.md §2), CPU path.

The engine's ring copies are pool jobs (``overlap.FetchJob``): O1 stream chunks, O2
cross-cycle prefetch (cycle k + 1's copies submitted once its rows are released, taken iff
``(k, start, n)`` match), O3 ready order. The CPU path runs the SAME fetch logic as the GPU
path when any Phase O flag is on, so these tests pin it without a GPU:

* hit: every cycle after the first takes the prefetched copy; results bit-identical;
* miss: the next cycle's rows are not released during the cycle -> nothing prefetched;
* mismatch / seek: a prefetched job for k + 1 when the cycle run is k + j -> drained;
* gap: lost rows (invalid, zero-filled) and a skipped cycle (window reload);
* double buffer: a slot is never handed to a new job while an unconsumed job holds it,
  a writer waits for the slot's last H2D event, prefetch alternates the two slots;
* a failing copy drains every job and frees every slot; the next cycle works;
* the scheduler's non-blocking ``peek_next``; prefetch only when it is k + 1.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from dsart.x2.search.codec import RowFormat
from dsart.x2.search.engine import EngineConfig, OwnerEngine
from dsart.x2.search.geometry import owner_plan_from_tiers
from dsart.x2.search.overlap import FetchJob, StagingSlots, chunk_bounds
from dsart.x2.search.ring import MemoryRing, RingTimeout
from dsart.x2.search.service import CycleScheduler, OwnerService
from dsart.x2.search.synth import Burst, SyntheticSky, make_dm_inputs, random_value_cells

N, V, S = 32, 20, 16


class FakeRing(MemoryRing):
    """MemoryRing + ``wait_window_into`` (with stream ranges) + a controllable release edge
    (``limit[d]``: rows released, None = everything written) + a call log."""

    supports_stream_ranges = True

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.limit = {}
        self.calls = []
        self.fail_at = None             # (d, t_first): raise RingTimeout for that window
        self.delay_s = 0.0
        self._lk = threading.Lock()

    def write_pos(self, d):
        lim = self.limit.get(d)
        hi = super().write_pos(d)
        return hi if lim is None else min(hi, int(lim))

    def wait_window_into(self, d, t_first, n_rows, *, out=None, timeout_s=None, streams=None):
        s0, s1 = (0, self._S) if streams is None else (int(streams[0]), int(streams[1]))
        if self.fail_at == (d, int(t_first)):
            raise RingTimeout(f"injected: dm {d} rows {t_first}")
        if self.delay_s:
            time.sleep(self.delay_s)
        with self._lk:
            self.calls.append((d, int(t_first), int(n_rows), s0, s1,
                               None if out is None else out.ctypes.data))
        raw, valid = super().wait_window(d, t_first, n_rows, timeout_s=timeout_s)
        if out is None:
            out = np.empty((s1 - s0, n_rows, raw.shape[2]), np.uint8)
        out[:, :, :raw.shape[2]] = raw[s0:s1]
        return out, valid[s0:s1]


def _setup(last_cycle=8, bursts=None, ring_cls=FakeRing):
    fa = np.array([50.0, 53.0, 56.0])
    fb = np.array([100.0, 106.0])
    tiers = [dict(name="A", t_native=16, coarse=np.array([53.0]), fine=fa, f2c=np.zeros(3, int)),
             dict(name="B", t_native=32, coarse=np.array([103.0]), fine=fb, f2c=np.zeros(2, int))]
    plan = owner_plan_from_tiers(tiers, half=0, n_sub=1, csf=2, n_halves=1)
    fmt = RowFormat("frame2", n_values=V, n_heavy=2, bits=4)
    cells, inputs = {}, {}
    for s in plan.dms:
        cells[s.d] = random_value_cells(S, V, N, radius=6, seed=s.d + 9, n_unused=2)
        inputs[s.d] = make_dm_inputs(cells[s.d], n_grid=N, fmt=fmt, step_main=0.3534,
                                     step_heavy=0.1)
    ring = ring_cls({s.d: fmt for s in plan.dms}, S, t_buf=8192)
    if bursts is None:
        bursts = [Burst(d=0, f=1, t=3 * 384 + 120, l=9, m=20, amp=2.0),
                  Burst(d=1, f=0, t=5 * 192 + 40, l=17, m=7, amp=2.5)]
    sky = SyntheticSky(plan=plan, cells=cells, formats={s.d: fmt for s in plan.dms}, n_grid=N,
                       bursts=list(bursts))
    for s in plan.dms:
        sky.fill(ring, s, 0, (last_cycle + 2) * s.hop + s.max_neg + 8)
    return plan, inputs, ring


def _cfg(**kw):
    base = dict(n_grid=N, families=("b",), widths=(1, 2, 4), fft_mode="pruned",
                n_tap_pixels=32, layer2_n_burnin=0, threshold=6.0)
    base.update(kw)
    return EngineConfig(**base)


ON = dict(prefetch_next=True, fetch_chunks=3, dm_order="ready", fetch_threads=4)


def _key(res):
    return [(c.fine_global, c.t_tier, c.l, c.m, c.filt, float(c.snr), c.flags)
            for c in res.candidates]


def _same(a, b):
    assert a.cycle == b.cycle
    assert _key(a) == _key(b)
    assert list(a.per_dm) == list(b.per_dm)
    for d in a.per_dm:
        x, y = a.per_dm[d], b.per_dm[d]
        assert np.array_equal(x.sigma_applied, y.sigma_applied)
        assert np.array_equal(x.s_k_applied, y.s_k_applied)
        assert x.valid_fraction == y.valid_fraction
        assert np.array_equal(x.best, y.best) and np.array_equal(x.tk, y.tk)
        assert _key_c(x.candidates) == _key_c(y.candidates)


def _key_c(cands):
    return [(c.fine_global, c.t_tier, c.l, c.m, c.filt, float(c.snr), c.flags) for c in cands]


def _run(eng, ks):
    return [eng.process_cycle(k, keep_maps=True) for k in ks]


def test_defaults_are_off():
    plan, inputs, ring = _setup(last_cycle=2)
    eng = OwnerEngine(plan, inputs, ring, _cfg())
    assert not eng._overlap_on
    eng.process_cycle(0)
    # today's serial path: no pool jobs, the ring's own wait_window, no staging
    assert eng.ovl.counts["submitted"] == 0 and not eng._cpu_stage and not ring.calls
    assert eng.overlap_status()["prefetch_next"] is False


def test_bad_flags_fail_loudly():
    plan, inputs, ring = _setup(last_cycle=1)
    for kw in (dict(dm_order="fastest"), dict(fetch_chunks=0), dict(layer1_device=True)):
        with pytest.raises(ValueError):
            OwnerEngine(plan, inputs, ring, _cfg(**kw))


def test_prefetch_hit_bit_identical():
    ks = list(range(0, 8))
    plan, inputs, ring = _setup()
    off = _run(OwnerEngine(plan, inputs, ring, _cfg()), ks)
    assert sum(len(r.candidates) for r in off) > 0
    eng = OwnerEngine(plan, inputs, ring, _cfg(**ON))
    on = _run(eng, ks)
    for a, b in zip(off, on):
        _same(a, b)
    st = eng.overlap_status()
    n_dm = len(plan.dms)
    # first cycle: nothing prefetched yet; every later cycle takes the prefetched copy
    assert st["prefetch_misses_total"] == n_dm
    assert st["prefetch_hits_total"] == n_dm * (len(ks) - 1)
    assert st["prefetch_mismatch_total"] == 0 and st["prefetch_seek_discards_total"] == 0
    assert st["prefetch_pending"] == n_dm            # cycle 8's copies are in flight / landed
    # chunks: every steady window was copied as 3 stream ranges covering [0, S)
    rng_ = sorted({(c[3], c[4]) for c in ring.calls})
    assert rng_ == chunk_bounds(S, 3)
    eng.close()
    assert eng.overlap_status()["prefetch_pending"] == 0


@pytest.mark.parametrize("kw", [dict(fetch_chunks=4), dict(dm_order="ready"),
                                dict(prefetch_next=True)])
def test_each_flag_alone_bit_identical(kw):
    ks = list(range(0, 5))
    plan, inputs, ring = _setup(last_cycle=6)
    off = _run(OwnerEngine(plan, inputs, ring, _cfg()), ks)
    on = _run(OwnerEngine(plan, inputs, ring, _cfg(**kw)), ks)
    for a, b in zip(off, on):
        _same(a, b)


def test_prefetch_miss_when_rows_not_released():
    """The release edge sits exactly at each cycle's own need while it runs: nothing for
    k + 1 is released, so nothing is prefetched (counted not_ready) and every cycle
    copies its own rows -- same results."""
    ks = list(range(0, 5))
    plan, inputs, ring = _setup(last_cycle=6)
    off = _run(OwnerEngine(plan, inputs, ring, _cfg()), ks)
    eng = OwnerEngine(plan, inputs, ring, _cfg(**ON))
    on = []
    for k in ks:
        for s in plan.dms:
            ring.limit[s.d] = (k + 1) * s.hop + s.max_neg
        on.append(eng.process_cycle(k, keep_maps=True))
    for a, b in zip(off, on):
        _same(a, b)
    st = eng.overlap_status()
    assert st["prefetch_hits_total"] == 0 and st["prefetch_submitted_total"] == 0
    assert st["prefetch_not_ready_total"] == len(plan.dms) * len(ks)
    assert st["prefetch_misses_total"] == len(plan.dms) * len(ks)


def test_partial_release_prefetches_only_released_dms():
    plan, inputs, ring = _setup(last_cycle=6)
    eng = OwnerEngine(plan, inputs, ring, _cfg(**ON))
    a, b = plan.dms[0], plan.dms[1]
    ring.limit[a.d] = 1 * a.hop + a.max_neg            # DM a: cycle 1 not released
    eng.process_cycle(0)
    assert set(eng._pending) == {b.d}
    ring.limit.clear()
    eng.process_cycle(1)
    st = eng.overlap_status()
    assert st["prefetch_hits_total"] == 1               # DM b
    assert st["prefetch_misses_total"] == len(plan.dms) + 1   # cycle 0 both, cycle 1 DM a


def test_seek_discards_prefetch_and_matches_off():
    ks = [0, 1, 2, 7, 8]                                 # a lag-recovery seek 2 -> 7
    plan, inputs, ring = _setup(last_cycle=9)
    off = _run(OwnerEngine(plan, inputs, ring, _cfg()), ks)
    eng = OwnerEngine(plan, inputs, ring, _cfg(**ON))
    on = _run(eng, ks)
    for a, b in zip(off, on):
        _same(a, b)
    st = eng.overlap_status()
    n_dm = len(plan.dms)
    assert st["prefetch_seek_discards_total"] == n_dm   # cycle 3's copies, unused
    assert st["prefetch_hits_total"] == n_dm * 3        # cycles 1, 2, 8
    assert st["fetch_drained_total"] == n_dm


def test_mismatch_same_cycle_other_window_is_drained():
    """A prefetched job for the right cycle but another window (state changed under it)
    is drained, not used."""
    plan, inputs, ring = _setup(last_cycle=4)
    eng = OwnerEngine(plan, inputs, ring, _cfg(**ON))
    eng.process_cycle(0)
    d = plan.dms[0].d
    job = eng._pending[d]
    # forge: same cycle, shifted window
    job.start += 1
    ref = OwnerEngine(plan, inputs, ring, _cfg())
    ref.process_cycle(0, keep_maps=True)
    _same(ref.process_cycle(1, keep_maps=True), eng.process_cycle(1, keep_maps=True))
    assert eng.ovl.counts["mismatch"] == 1


def test_gap_lost_rows_and_skipped_cycle():
    """Lost datagrams (rows invalid + zero-filled) and a one-cycle skip (window reload of
    two hops) give the same results with overlap on."""
    plan, inputs, ring = _setup(last_cycle=8)
    for s in plan.dms:                                   # knock out rows on two streams
        rows = np.arange(2 * s.hop + 10, 2 * s.hop + 30)
        slots = np.mod(rows, ring._T)
        ring._valid[s.d][3, slots] = False
        ring._valid[s.d][11, slots[::2]] = False
    ks = [0, 1, 2, 4, 5, 6]
    off = _run(OwnerEngine(plan, inputs, ring, _cfg()), ks)
    eng = OwnerEngine(plan, inputs, ring, _cfg(**ON))
    on = _run(eng, ks)
    for a, b in zip(off, on):
        _same(a, b)
    assert any(r.per_dm[d].valid_fraction < 1.0 for r in on for d in r.per_dm)
    st = eng.overlap_status()
    assert st["prefetch_seek_discards_total"] == len(plan.dms)   # cycle 3's copies


def test_staging_slots_double_buffer():
    class Ev:
        def __init__(self):
            self.n_sync = 0

        def synchronize(self):
            self.n_sync += 1

    allocs = []

    def alloc(nb):
        a = np.zeros(nb, np.uint8)
        allocs.append(nb)
        return a, a

    st = StagingSlots(alloc, n_slots=2)
    st.ensure(0, 1000)
    st.ensure(1, 100)
    i = st.pick(100)                       # both fit: LRU -> slot 0
    j = st.pick(100)                       # slot 0 busy -> slot 1
    assert (i, j) == (0, 1)
    with pytest.raises(RuntimeError):
        st.pick(10)                        # every slot held by an unconsumed job
    e0 = Ev()
    st.release(0, e0)                      # H2D from slot 0 enqueued
    assert st.pick(500) == 0               # only slot 0 fits 500
    v = st.view(0, 500)
    assert e0.n_sync == 1 and v.size == 500 and st.evs[0] is None
    st.release(0)
    st.release(1, Ev())
    # a cancelled job's release keeps the pending H2D event of its slot
    e1 = st.evs[1]
    st.busy[1] = True
    st.release(1)
    assert st.evs[1] is e1
    # growth on view when the picked slot is too small
    k = st.pick(5000)
    st.view(k, 5000)
    assert st.capacity(k) >= 5000 and st.n_grow == 1
    assert st.slot_of(st.bufs[k][1].ctypes.data) == k


def test_engine_prefetch_alternates_slots_and_never_reuses_a_held_slot():
    plan, inputs, ring = _setup(last_cycle=8)
    eng = OwnerEngine(plan, inputs, ring, _cfg(**ON))
    picks = {}
    for k in range(6):
        eng.process_cycle(k)
        for s in plan.dms:
            stage = eng._cpu_stage[s.d]
            assert stage.n == 2
            job = eng._pending.get(s.d)
            if job is not None:
                picks.setdefault(s.d, []).append(job.slot)
                assert stage.busy[job.slot]
                assert not stage.busy[1 - job.slot]          # the consumed one was freed
    for d, sl in picks.items():
        assert all(a != b for a, b in zip(sl, sl[1:])), sl  # alternate
    # every copy of a window went into the slot its job held
    for d, t, n, s0, s1, ptr in ring.calls:
        stage = eng._cpu_stage[d]
        assert any(b is not None and b[1].ctypes.data <= ptr < b[1].ctypes.data + b[1].size
                   for b in stage.bufs)


def test_failing_copy_drains_and_frees_then_recovers():
    plan, inputs, ring = _setup(last_cycle=8)
    eng = OwnerEngine(plan, inputs, ring, _cfg(**dict(ON, dm_order="tier")))
    eng.process_cycle(0)
    eng.process_cycle(1)
    a = plan.dms[0]                                       # tier A: first in tier order
    # cycle 3's window of DM a fails (prefetched during cycle 2)
    ring.fail_at = (a.d, 3 * a.hop + a.max_neg)
    eng.process_cycle(2)
    with pytest.raises(RingTimeout):
        eng.process_cycle(3)
    assert not eng._pending
    assert not any(any(s.busy) for s in eng._cpu_stage.values())
    ring.fail_at = None
    ref = OwnerEngine(plan, inputs, ring, _cfg())
    for k in (0, 1, 2):
        ref.process_cycle(k)
    # the failed cycle is skipped (as a raise skips it today); both reload at cycle 4
    _same(ref.process_cycle(4, keep_maps=True), eng.process_cycle(4, keep_maps=True))


def test_scheduler_peek_next_and_hint():
    plan, inputs, ring = _setup(last_cycle=8)
    eng = OwnerEngine(plan, inputs, ring, _cfg(**ON))
    svc = OwnerService(eng, search_node_id=1, gpu_half=0, max_lag_cycles=2)
    assert eng.next_cycle_hint == svc.sched.peek_next
    sched = svc.sched
    for s in plan.dms:
        ring.limit[s.d] = 2 * s.hop + s.max_neg       # cycles 0, 1 released
    k = sched.next_cycle(timeout_s=0.1)
    assert k == 1                                      # starts at the newest released
    assert sched.peek_next(k) == 2
    for s in plan.dms:
        ring.limit[s.d] = 7 * s.hop + s.max_neg       # newest 6: 6 - 2 > max_lag -> seek
    assert sched.peek_next(k) == 6
    assert sched.k == 1 and sched.n_seeks == 0         # no side effects
    eng.process_cycle(k)
    assert not eng._pending                            # the scheduler will seek: no prefetch
    for s in plan.dms:
        ring.limit[s.d] = 4 * s.hop + s.max_neg
    assert sched.peek_next(k) == 2
    eng.discard_prefetch()
    eng._prefetch(k, [eng.states[s.d] for s in eng.order_dms()])
    assert set(eng._pending) == {s.d for s in plan.dms}


def test_service_step_uses_prefetch():
    plan, inputs, ring = _setup(last_cycle=8)
    eng = OwnerEngine(plan, inputs, ring, _cfg(**ON))
    svc = OwnerService(eng, search_node_id=1, gpu_half=0, max_lag_cycles=50)
    ref = OwnerEngine(plan, inputs, ring, _cfg())
    got = []
    for i in range(5):
        for s in plan.dms:
            ring.limit[s.d] = (2 * i + 2) * s.hop + s.max_neg   # two cycles per step: behind
        k, res, _kept = svc.step(timeout_s=0.5)
        got.append((k, res))
    for k, res in got:
        r = ref.process_cycle(k)
        assert _key(r) == _key(res)
    assert eng.overlap_status()["prefetch_hits_total"] >= len(plan.dms) * 3


def test_fetchjob_drain_cancels_and_waits():
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(1)
    gate = threading.Event()
    j = FetchJob(0, 1, 10, 5, slot=None, staging=None, nbytes=0, shape=(), prefetched=True)
    j.futs.append(pool.submit(gate.wait, 5.0))
    j.futs.append(pool.submit(lambda: 1 / 0))           # queued behind the first: cancelled
    threading.Timer(0.05, gate.set).start()
    j.drain()
    assert j.futs[0].done() and j.futs[1].cancelled()
    pool.shutdown()
