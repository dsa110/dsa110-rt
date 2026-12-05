"""Phase O host/GPU overlap on the GPU (``x2_gpu``; never in CPU CI): candidates are
BIT-IDENTICAL with overlap on vs off at the production plan (docs/x2/gridkern/PLAN.md §2).

A deterministic synthetic ring (every row available, noise-like codes from a fixed pool,
a fixed-hash datagram loss so some cubes are partial) feeds two GPU engines of one owner
half -- defaults vs ``fetch_chunks=4, prefetch_next, dm_order="ready", fetch_threads=12``
-- over >= 50 cycles including a lag-recovery-style jump; the full candidate lists, the
applied Layer-1 / Layer-2 sigmas and the valid fractions must be equal.

    DSART_X2_PLAN=/home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz \\
    pytest -m x2_gpu tests/x2/test_overlap_gpu.py

``DSART_X2_OPOINTS`` (comma list, default ``2x-gridded-ns4-cint4,2x-baselines-ns4-cint4``),
``DSART_X2_HALF`` (default 0), ``DSART_X2_OVL_CYCLES`` (default 50).
"""
from __future__ import annotations

import gc
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

PLAN = os.environ.get("DSART_X2_PLAN", "/home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz")
OPOINTS = [s for s in os.environ.get(
    "DSART_X2_OPOINTS", "2x-gridded-ns4-cint4,2x-baselines-ns4-cint4").split(",") if s]
HALF = int(os.environ.get("DSART_X2_HALF", "0"))
CYCLES = int(os.environ.get("DSART_X2_OVL_CYCLES", "50"))
FIX = Path(__file__).resolve().parents[1] / "fixtures" / "x2" / "dsa110_antpos.npz"


def _gpu(fn):
    fn = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (CP1)")(fn)
    fn = pytest.mark.skipif(not Path(PLAN).exists(), reason=f"no plan {PLAN}")(fn)
    return pytest.mark.x2_gpu(fn)


class DetRing:
    """Deterministic in-memory ring: row ``r`` of DM ``d`` stream ``s`` = pool row
    ``(r * 7 + 3 * s) % P``; datagrams of 4 rows lost by a fixed hash (``loss``);
    stream ranges supported (O1)."""

    supports_stream_ranges = True

    def __init__(self, plan, formats, *, pool_rows=1031, seed=5, loss=2e-3):
        rng = np.random.default_rng(seed)
        self.plan, self.fmt, self.loss = plan, formats, float(loss)
        self.pool = {s.d: rng.integers(0, 256, size=(s.n_stream, pool_rows,
                                                     formats[s.d].row_bytes), dtype=np.uint8)
                     for s in plan.dms}

    def dms(self):
        return sorted(self.pool)

    def row_format(self, d):
        return self.fmt[d]

    def write_pos(self, d):
        return 1 << 40

    @property
    def row_bytes(self):
        return max(int(p.shape[2]) for p in self.pool.values())

    def valid(self, d, t_first, n_rows, s0, s1):
        rows = np.arange(int(t_first), int(t_first) + int(n_rows), dtype=np.int64)
        g = (rows // 4).astype(np.uint64)[None, :]
        with np.errstate(over="ignore"):
            sd = (np.arange(s0, s1, dtype=np.uint64)[:, None] * np.uint64(0xC2B2AE3D27D4EB4F)
                  + np.uint64(d + 1) * np.uint64(0x165667B19E3779F9))
            h = g * np.uint64(0x9E3779B97F4A7C15) + sd
            h ^= h >> np.uint64(29)
            h *= np.uint64(0xBF58476D1CE4E5B9)
            h ^= h >> np.uint64(32)
        return (h >> np.uint64(11)).astype(np.float64) * 2.0 ** -53 >= self.loss

    def wait_window(self, d, t_first, n_rows, timeout_s=None):
        return self.wait_window_into(d, t_first, n_rows, out=None, timeout_s=timeout_s)

    def wait_window_into(self, d, t_first, n_rows, *, out=None, timeout_s=None, streams=None):
        pool = self.pool[d]
        S, P, rb = pool.shape
        s0, s1 = (0, S) if streams is None else (int(streams[0]), int(streams[1]))
        if out is None:
            out = np.empty((s1 - s0, int(n_rows), self.row_bytes), np.uint8)
        rows = int(t_first) + np.arange(int(n_rows))
        for j, s in enumerate(range(s0, s1)):
            out[j, :, :rb] = pool[s, (rows * 7 + 3 * s) % P]
        v = self.valid(d, t_first, n_rows, s0, s1)
        out[~v] = 0
        return out, v

    def counters(self):
        return {}


def _engine(fid, ring_cls=DetRing, **kw):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench" / "timeres"))
    import b8_owner2x as b8
    from dsart.x2.search.engine import EngineConfig, OwnerEngine
    from dsart.x2.search.geometry import owner_plan_from_tiered
    from dsart.x2.search.valuemap import dm_inputs_from_value_map

    op, vm = b8._value_map(fid)
    plan = b8._plan_for(op, PLAN)
    oplan = owner_plan_from_tiered(plan, half=HALF)
    sm, sh = b8._steps(op)
    inp = dm_inputs_from_value_map(vm, s_main=sm, s_heavy=sh, bits_main=op.bits_main)
    inputs = {s.d: inp for s in oplan.dms}
    ring = ring_cls(oplan, {s.d: inp.fmt for s in oplan.dms})
    cfg = EngineConfig(backend="gpu", fft_mode="fused", families=("b3x",), n_grid=256,
                       wait_timeout_s=5.0, k1_impl="staged", k3b_impl="reg",
                       threshold=5.5, layer2_n_burnin=2, **kw)
    return OwnerEngine(oplan, inputs, ring, cfg)


def _key(c):
    return (c.d, c.fine_global, c.t_tier, c.l, c.m, c.filt, float(c.snr), int(c.flags))


@_gpu
@pytest.mark.parametrize("fid", OPOINTS)
def test_overlap_on_equals_off_bit_for_bit(fid):
    first = 64
    jump = first + CYCLES // 2
    ks = list(range(first, jump)) + list(range(jump + 5, jump + 5 + CYCLES - (jump - first)))
    assert len(ks) >= CYCLES
    runs = {}
    for name, kw in (("off", {}), ("on", dict(fetch_chunks=4, prefetch_next=True,
                                               dm_order="ready", fetch_threads=12))):
        eng = _engine(fid, **kw)
        res = []
        for k in ks:
            r = eng.process_cycle(k)
            res.append((k, [_key(c) for c in r.candidates],
                        {d: (x.sigma_applied.copy(), x.s_k_applied.copy(), x.valid_fraction,
                             sorted(_key(c) for c in x.candidates))
                         for d, x in r.per_dm.items()}))
        runs[name] = (res, eng.overlap_status())
        eng.close()
        del eng, r
        gc.collect()                          # the backend <-> engine cycle holds the GPU rings
        torch.cuda.empty_cache()
    off, on = runs["off"][0], runs["on"][0]
    n_c = sum(len(x[1]) for x in off)
    assert n_c > 0, "no candidates to compare (lower the threshold)"
    for (k, ca, da), (k2, cb, db) in zip(off, on):
        assert k == k2
        assert ca == cb, f"cycle {k}: candidate lists differ"
        assert list(da) == list(db)
        for d in da:
            assert np.array_equal(da[d][0], db[d][0]), f"cycle {k} dm {d}: Layer-1 sigma"
            assert np.array_equal(da[d][1], db[d][1]), f"cycle {k} dm {d}: Layer-2 s_k"
            assert da[d][2] == db[d][2]
            assert da[d][3] == db[d][3]
    assert any(v[2] < 1.0 for x in on for v in x[2].values()), "no partial cube exercised"
    st = runs["on"][1]
    n_dm = len(on[0][2])
    assert st["prefetch_hits_total"] == n_dm * (len(ks) - 2)       # all but first + jump
    assert st["prefetch_seek_discards_total"] == n_dm
    print(f"\n{fid}: {len(ks)} cycles, {n_c} candidates identical; overlap {st}")


class PacedDetRing(DetRing):
    """:class:`DetRing` whose rows are released at the real-time rate (the engine is
    caught up: cycle k + 1's rows arrive while cycle k runs -> streaming prefetch)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        import time
        self._time = time.monotonic
        self.t0 = self._time()
        self.start_cycle = 64

    def write_pos(self, d):
        spec = self.plan.by_d(d)
        cyc = self.start_cycle + (self._time() - self.t0) / (6144 * 32.768e-6)
        return int(cyc * spec.hop)

    def complete_pos(self, d):
        return self.write_pos(d)


@_gpu
def test_streaming_prefetch_on_equals_off_paced():
    """Real-time paced ring, scheduler-driven (OwnerService wiring of the hint): the ON
    engine streams cycle k + 1's rows while cycle k runs; the cycles it ran, re-run by
    an OFF engine on the static ring, give bit-identical candidates."""
    from dsart.x2.search.service import CycleScheduler

    fid = OPOINTS[0]
    eng = _engine(fid, ring_cls=PacedDetRing, fetch_chunks=4, prefetch_next=True,
                  dm_order="ready", fetch_threads=12)
    sched = CycleScheduler(eng.plan, eng.ring, max_lag_cycles=8)
    eng.next_cycle_hint = sched.peek_next
    eng.ring.t0 = eng.ring._time()
    got = []
    while len(got) < max(30, CYCLES // 2):
        k = sched.next_cycle(timeout_s=5.0)
        r = eng.process_cycle(k)
        got.append((k, [_key(c) for c in r.candidates]))
    st = eng.overlap_status()
    eng.close()
    del eng, r
    gc.collect()
    torch.cuda.empty_cache()
    off = _engine(fid)
    n_c = 0
    for k, cands in got:
        want = [_key(c) for c in off.process_cycle(k).candidates]
        assert cands == want, f"cycle {k}"
        n_c += len(want)
    assert n_c > 0
    assert st["prefetch_streamed_total"] > 0
    assert st["prefetch_hit_fraction"] > 0.8
    print(f"\npaced {fid}: {len(got)} cycles, {n_c} candidates identical; overlap {st}")
