"""Phase O (docs/x2/gridkern/PLAN.md §2) over WS-T's REAL ring v4 (pread access).

* ``RxRingV4Reader.copy_window(streams=(s0, s1))`` == the matching streams of a full copy
  (rows and validity), also into a per-stream-contiguous row range of a larger buffer
  (a streamed increment), with one stream stopped early (missing rows zero-filled);
* ``RingV4Source.wait_window_into(streams=)``: same bytes; window counters count once;
* the owner engine over the real ring with every Phase O flag on (chunks, prefetch incl.
  streaming increments, ready order) equals the engine with the defaults.

A small private ring (unique /dev/shm name, never a production one). Skips without WS-T's
ring v4 in recv_ring.
"""
from __future__ import annotations

import functools
import time
import uuid

import numpy as np
import pytest

rr = pytest.importorskip("dsart.transport.recv_ring")
if not hasattr(rr, "RxRingV4Writer") or not hasattr(rr._get_lib(), "rx4_create"):
    pytest.skip("recv_ring without ring v4 (WS-T)", allow_module_level=True)
f2 = pytest.importorskip("dsart.transport.prod_frame2")

from dsart.x2.search.codec import RowFormat  # noqa: E402
from dsart.x2.search.engine import EngineConfig, OwnerEngine  # noqa: E402
from dsart.x2.search.geometry import owner_plan_from_tiers  # noqa: E402
from dsart.x2.search.ring import MemoryRing, RingV4Source  # noqa: E402
from dsart.x2.search.synth import Burst, SyntheticSky, make_dm_inputs, random_value_cells  # noqa: E402,E501

N, V, S, NH = 32, 20, 16, 2
S_MAIN, S_HEAVY = float(np.float32(0.3534)), float(np.float32(0.1))
PIDS = [0x1000 + s for s in range(S)]


def _setup(last_cycle=6):
    fa = np.array([50.0, 53.0, 56.0])
    fb = np.array([100.0, 106.0])
    tiers = [dict(name="A", t_native=16, coarse=np.array([53.0]), fine=fa, f2c=np.zeros(3, int)),
             dict(name="B", t_native=32, coarse=np.array([103.0]), fine=fb, f2c=np.zeros(2, int))]
    plan = owner_plan_from_tiers(tiers, half=0, n_sub=1, csf=2, n_halves=1)
    fmt = RowFormat("frame2", n_values=V, n_heavy=NH, bits=4)
    cells, inputs = {}, {}
    for s in plan.dms:
        cells[s.d] = random_value_cells(S, V, N, radius=6, seed=s.d + 9, n_unused=2)
        inputs[s.d] = make_dm_inputs(cells[s.d], n_grid=N, fmt=fmt, step_main=S_MAIN,
                                     step_heavy=S_HEAVY)
    mr = MemoryRing({s.d: fmt for s in plan.dms}, S, t_buf=4096)
    sky = SyntheticSky(plan=plan, cells=cells, formats={s.d: fmt for s in plan.dms}, n_grid=N,
                       bursts=[Burst(d=0, f=1, t=3 * 384 + 120, l=9, m=20, amp=2.0),
                               Burst(d=1, f=0, t=4 * 192 + 40, l=17, m=7, amp=2.5)])
    for s in plan.dms:
        sky.fill(mr, s, 0, (last_cycle + 1) * s.hop + s.max_neg + 8)
    return plan, inputs, mr, fmt


def _spec(plan):
    return rr.RingV4Spec(dms=tuple(s.d for s in plan.dms),
                         t_int_factor=tuple(s.t_native for s in plan.dms),
                         t_buf=tuple(4096 for _ in plan.dms), n_stream=S, n_sub=1, bits_main=8,
                         bits_heavy=16, n_grid=N, s_main=S_MAIN, s_heavy=S_HEAVY,
                         stream_n_values=(V,) * S, stream_n_heavy=(NH,) * S, min_retention_s=0.0,
                         reorder_rows=8, hole_timeout_s=0.05)


def _ingest(w, mr, plan, fmt, *, lo=None, hi=None, stop=None, k=16):
    rb = fmt.row_bytes
    bps = f2.bytes_per_sample(V, NH, 8, 16)
    assert bps == rb
    for spec in plan.dms:
        d, tif = spec.d, spec.t_native
        a = 0 if lo is None else lo[d]
        b = mr.write_pos(d) if hi is None else hi[d]
        for s in range(S):
            end = b if stop is None or s not in stop else min(b, stop[s][d])
            for seq in range(a, end, k):
                kk = min(k, end - seq)
                payload = np.ascontiguousarray(mr._buf[d][s, seq:seq + kk, :rb])
                h = f2.Frame2Header(
                    seq_first=seq, t0_native=seq * tif, stream_id=s, dm_idx=d, k=kk, n_sub=1,
                    bits_main=8, bits_heavy=16, n_grid=N, t_int_factor=tif, value_kind=0,
                    n_values=V, pattern_id=PIDS[s], n_heavy=NH, step_main=0.5, step_heavy=0.25,
                    payload_bytes=kk * bps, s_main=S_MAIN, s_heavy=S_HEAVY,
                    flags=f2.FLAG_QUANTIZED | f2.FLAG_HEAVY_PRESENT)
                assert w.ingest(f2.pack_frame(h, payload.tobytes())) == rr.RX4_OK


def _ring(plan, mr, fmt, **kw):
    name = f"/x2ovl-test-{uuid.uuid4().hex[:10]}"
    w = rr.RxRingV4Writer.create(name, _spec(plan))
    for s in range(S):
        w.set_expected_pattern_id(s, PIDS[s])
    _ingest(w, mr, plan, fmt, **kw)
    return name, w


def test_copy_window_stream_ranges_equal_full_copy():
    plan, _inputs, mr, fmt = _setup()
    d0 = plan.dms[0].d
    stop = {5: {s.d: 300 for s in plan.dms}}             # stream 5 stops at row 300
    name, w = _ring(plan, mr, fmt, stop=stop)
    try:
        w.sweep(now_ns=rr.rx4_now_ns() + 10 ** 9)
        r = rr.RxRingV4Reader.open(name, access="pread")
        try:
            full = r.copy_window(d0, 250, 120)
            assert not (full.validity[5, 50:] & rr.RV_PRESENT).any()
            for s0, s1 in ((0, 4), (4, 9), (9, 16), (5, 6)):
                part = r.copy_window(d0, 250, 120, streams=(s0, s1))
                assert np.array_equal(part.view, full.view[s0:s1])
                assert np.array_equal(part.validity, full.validity[s0:s1])
            # into a row range of a larger, per-stream-contiguous buffer
            big = np.full((S, 300, r.fmt.row_bytes), 7, np.uint8)
            got = r.copy_window(d0, 250, 120, out=big[2:9, 100:220], streams=(2, 9))
            assert np.array_equal(big[2:9, 100:220], full.view[2:9])
            assert np.array_equal(got.validity, full.validity[2:9])
            assert (big[:2] == 7).all() and (big[2:9, :100] == 7).all()
            assert (big[2:9, 220:] == 7).all() and (big[9:] == 7).all()
            with pytest.raises(ValueError):
                r.copy_window(d0, 250, 120, out=np.empty((7, 120, r.fmt.row_bytes + 1),
                                                         np.uint8)[:, :, :-1], streams=(2, 9))
        finally:
            r.close()
        src = RingV4Source.open(name, owned=[s.d for s in plan.dms], access="pread")
        try:
            assert src.supports_stream_ranges
            raw, valid = src.wait_window(d0, 250, 120, timeout_s=0.0)
            n_win = sum(src.fan_in(d0)["windows"].values())
            for s0, s1 in ((0, 8), (8, 16)):
                rp, vp = src.wait_window_into(d0, 250, 120, timeout_s=0.0, streams=(s0, s1))
                assert np.array_equal(rp, raw[s0:s1]) and np.array_equal(vp, valid[s0:s1])
            assert sum(src.fan_in(d0)["windows"].values()) == n_win + 1   # counted once
            buf = np.zeros((S, 120, src.row_bytes), np.uint8)
            src.wait_window_into(d0, 250, 60, out=buf[:, :60], timeout_s=0.0, streams=(0, S),
                                 count_window=False)
            src.wait_window_into(d0, 310, 60, out=buf[:, 60:], timeout_s=0.0, streams=(0, S))
            assert np.array_equal(buf, raw)
        finally:
            src.close()
        mm = RingV4Source.open(name, owned=[s.d for s in plan.dms], access="mmap")
        try:
            assert not mm.supports_stream_ranges
            with pytest.raises(ValueError):
                mm.wait_window_into(d0, 250, 120, timeout_s=0.0, streams=(0, 8))
        finally:
            mm.close()
    finally:
        w.close()
        w.unlink()


def test_streams_final_takes_rows_final_on_the_range_before_release():
    """``wait_window_into(streams_final=True)``: rows final on every stream of the range
    are copied before the DM-wide release (a lagging stream holds back only ranges that
    hold it); ``note_window`` counts the window once."""
    plan, _inputs, mr, fmt = _setup()
    d0 = plan.dms[0].d
    hi = {s.d: 400 for s in plan.dms}
    stop = {5: {s.d: 300 for s in plan.dms}}             # stream 5 lags at row 300
    name, w = _ring(plan, mr, fmt, hi=hi, stop=stop)     # no sweep: stream 5 not declared lost
    try:
        r = rr.RxRingV4Reader.open(name, access="pread")
        try:
            ref = r.copy_window(d0, 250, 110)
        finally:
            r.close()
        src = RingV4Source.open(name, owned=[s.d for s in plan.dms], access="pread")
        try:
            assert src.write_pos(d0) < 360 <= int(np.sort(src.complete_through(d0))[1])
            with pytest.raises(Exception):               # not released DM-wide
                src.wait_window_into(d0, 250, 110, timeout_s=0.0, streams=(0, 4))
            buf = np.zeros((S, 110, src.row_bytes), np.uint8)
            for s0, s1 in ((0, 4), (9, 16)):
                src.wait_window_into(d0, 250, 110, out=buf[s0:s1], timeout_s=0.0,
                                     streams=(s0, s1), count_window=False, streams_final=True)
                assert np.array_equal(buf[s0:s1], ref.view[s0:s1])
            with pytest.raises(Exception):               # the range holding stream 5 waits
                src.wait_window_into(d0, 250, 110, timeout_s=0.0, streams=(4, 9),
                                     count_window=False, streams_final=True)
            n_win = sum(src.fan_in(d0)["windows"].values())
            assert src.note_window(d0, 250, 110) == "fan_in"     # 15 of 16 streams final
            assert sum(src.fan_in(d0)["windows"].values()) == n_win + 1
        finally:
            src.close()
    finally:
        w.close()
        w.unlink()


def _cfg(**kw):
    return EngineConfig(n_grid=N, families=("b",), widths=(1, 2, 4), fft_mode="pruned",
                        n_tap_pixels=32, layer2_n_burnin=0, threshold=6.0, **kw)


def _key(res):
    return [(c.fine_global, c.t_tier, c.l, c.m, c.filt, float(c.snr), c.flags)
            for c in res.candidates]


@pytest.mark.parametrize("ranges", [True, False])
def test_engine_over_real_ring_overlap_on_equals_off(ranges):
    """Prefetch over the real ring: rows of cycle k + 1 are ingested only after cycle k
    ran, in pieces from a writer thread (streaming increments, release edge in data time),
    for the ON engine; the OFF engine reads the complete ring. Bit-identical -- with the
    increments as ONE ragged ``copy_ranges`` call each (``ranges``) or as one
    ``wait_window_into`` per run of streams."""
    if ranges and not hasattr(rr._get_lib(), "rx4_pread_copy_ragged"):
        pytest.skip("_recv_ring.so predates rx4_pread_copy_ragged")
    plan, inputs, mr, fmt = _setup(last_cycle=6)
    ks = list(range(1, 6))
    name, w = _ring(plan, mr, fmt)
    try:
        src = RingV4Source.open(name, owned=[s.d for s in plan.dms], access="pread")
        eoff = OwnerEngine(plan, inputs, src, _cfg())
        off = [eoff.process_cycle(k, keep_maps=True) for k in ks]
        fan_off = {s.d: src.fan_in(s.d) for s in plan.dms}
        src.close()
    finally:
        w.close()
        w.unlink()
    assert sum(len(r.candidates) for r in off) > 0
    name, w = _ring(plan, mr, fmt, hi={s.d: 2 * s.hop + s.max_neg for s in plan.dms})
    try:
        src = RingV4Source.open(name, owned=[s.d for s in plan.dms], access="pread",
                                grace_s=1e-3)
        if not ranges:
            src._ranges = False
        assert src.supports_ranges == ranges
        calls = {"ranges": 0, "into": 0}
        cr, wi = src.copy_ranges, src.wait_window_into

        @functools.wraps(cr)
        def _cr(*a, **k):
            calls["ranges"] += 1
            return cr(*a, **k)

        @functools.wraps(wi)                 # keeps the signature the engine inspects
        def _wi(*a, **k):
            calls["into"] += 1
            return wi(*a, **k)
        src.copy_ranges, src.wait_window_into = _cr, _wi
        eng = OwnerEngine(plan, inputs, src, _cfg(prefetch_next=True, fetch_chunks=3,
                                                  dm_order="ready", fetch_threads=6))
        on = []
        for k in ks:
            on.append(eng.process_cycle(k, keep_maps=True))
            # cycle k + 1's rows arrive in 4 pieces while the prefetch streams them
            lo = {s.d: (k + 1) * s.hop + s.max_neg for s in plan.dms}
            prev = lo
            for p in range(1, 5):
                hi = {s.d: lo[s.d] + (s.hop * p) // 4 for s in plan.dms}
                _ingest(w, mr, plan, fmt, lo=prev, hi=hi)
                prev = hi
                time.sleep(0.01)
        st = eng.overlap_status()
        eng.close()
        fan_on = {s.d: src.fan_in(s.d) for s in plan.dms}
        src.close()
    finally:
        w.close()
        w.unlink()
    for a, b in zip(off, on):
        assert _key(a) == _key(b)
        for d in a.per_dm:
            assert np.array_equal(a.per_dm[d].best, b.per_dm[d].best)
            assert a.per_dm[d].valid_fraction == b.per_dm[d].valid_fraction
    assert st["prefetch_hits_total"] == len(plan.dms) * (len(ks) - 1)
    assert st["prefetch_streamed_total"] >= len(plan.dms)
    assert (calls["ranges"] > 0) == ranges and calls["into"] > 0     # cycle 1: whole windows
    # fan-in counters: each window counted once (increments do not count it), each row
    # once; ON may hold one extra window per DM (cycle 6's prefetch landed before close)
    for s_ in plan.dms:
        a, b = fan_off[s_.d], fan_on[s_.d]
        extra = sum(b["windows"].values()) - sum(a["windows"].values())
        assert extra in (0, 1)
        rows = lambda f: f["rows_present"] + f["rows_missing"]  # noqa: E731
        assert rows(b) - rows(a) == extra * S * s_.hop


@pytest.mark.skipif(not hasattr(rr._get_lib(), "rx4_pread_copy_ragged"),
                    reason="_recv_ring.so predates rx4_pread_copy_ragged")
def test_copy_ranges_takeable_and_row_states():
    """``RingV4Source.takeable`` == the engine's two-read ``_stream_avail`` rule;
    ``copy_ranges`` of the takeable rows == per-stream ``wait_window_into(streams_final,
    count_window=False)`` (bytes, validity, fan-in row counters); a window counted
    ``fan_in`` records its late stream and how far short it was; mon gets the row states."""
    from dsart.x2.search.service import _ring_fanin

    plan, _inputs, mr, fmt = _setup()
    d0 = plan.dms[0].d
    hi = {s.d: 400 for s in plan.dms}
    stop = {5: {s.d: 300 for s in plan.dms}}             # stream 5 lags at row 300
    name, w = _ring(plan, mr, fmt, hi=hi, stop=stop)     # no sweep: stream 5 not declared lost
    try:
        r = rr.RxRingV4Reader.open(name, access="pread")
        try:
            ref = r.copy_window(d0, 250, 110)
        finally:
            r.close()
        a = RingV4Source.open(name, owned=[s.d for s in plan.dms], access="pread")
        b = RingV4Source.open(name, owned=[s.d for s in plan.dms], access="pread")
        try:
            assert a.supports_ranges
            tk = a.takeable(d0, 250, 110)
            assert a.write_pos(d0) < 360
            old = np.clip(np.asarray(a.complete_through(d0), np.int64) - 250, 0, 110)
            np.testing.assert_array_equal(tk, old)
            assert tk[5] == 50 and (np.delete(tk, 5) == 110).all()
            buf = np.zeros((S, 110, a.row_bytes), np.uint8)
            val = np.zeros((S, 110), bool)
            n = a.copy_ranges(d0, 250, 110, np.zeros(S, np.int64), tk, out=buf, valid=val)
            assert n == int(tk.sum())
            buf2 = np.zeros_like(buf)
            val2 = np.zeros_like(val)
            for s_ in range(S):
                o, v = b.wait_window_into(d0, 250, int(tk[s_]), out=buf2[s_:s_ + 1, :tk[s_]],
                                          timeout_s=0.0, streams=(s_, s_ + 1),
                                          count_window=False, streams_final=True)
                val2[s_, :tk[s_]] = v[0]
            np.testing.assert_array_equal(buf, buf2)
            np.testing.assert_array_equal(val, val2)
            for s_ in range(S):
                np.testing.assert_array_equal(buf[s_, :tk[s_]], ref.view[s_, :tk[s_]])
            assert not buf[5, 50:].any() and not val[5, 50:].any()   # rows not taken
            fa, fb = a.fan_in(d0), b.fan_in(d0)
            for k in ("rows_present", "rows_missing", "rows_lapped"):
                assert fa[k] == fb[k]
            assert sum(fa["windows"].values()) == 0                   # increments only
            assert a.note_window(d0, 250, 110) == "fan_in"
            f = a.fan_in(d0)
            assert f["late_by_stream"][5] == 1 and sum(f["late_by_stream"]) == 1
            assert f["last_short_rows"] == 60 and f["short_rows_sum"] == 60
            st = a.row_states(d0)
            assert st["reader"]["present"] == fa["rows_present"]
            assert sum(st["reader"].values()) == fa["rows_present"] + fa["rows_missing"]
            assert st["writer"]["rows_hole"] == 0 and st["writer"]["rows_written"] > 0
            mon = _ring_fanin(a, d0)
            assert mon["fanin_windows_partial_total"] == 1
            assert mon["fanin_late_by_stream"][5] == 1 and mon["fanin_short_rows_sum"] == 60
            assert mon["fanin_most_late_stream"] == 5 and mon["fanin_most_late_count"] == 1
            assert mon["ring_rows_present_total"] == st["reader"]["present"]
            assert mon["ring_rows_missing_total"] == st["reader"]["missing"]
            assert mon["ring_writer_rows_hole_total"] == 0
        finally:
            a.close()
            b.close()
    finally:
        w.close()
        w.unlink()


def test_hole_vs_missing_in_row_states():
    """Rows not yet written when taken count ``missing``; a lost datagram the writer
    declared HOLE (later rows arrived past its reorder window) counts ``hole`` -- the
    split mon publishes next to ``fanin_rows_missing_total``."""
    plan, _inputs, mr, fmt = _setup()
    d0 = plan.dms[0].d
    stop = {5: {s.d: 300 for s in plan.dms}}
    name, w = _ring(plan, mr, fmt, hi={s.d: 400 for s in plan.dms}, stop=stop)
    try:
        src = RingV4Source.open(name, owned=[s.d for s in plan.dms], access="pread",
                                grace_s=1e-3)
        try:
            src.wait_window(d0, 250, 110, timeout_s=0.0)      # fan_in: stream 5 short 60
            st = src.row_states(d0)
            assert st["reader"]["missing"] == 60 and st["reader"]["hole"] == 0
            assert st["writer"]["rows_hole"] == 0
            # stream 5's rows from 320 arrive: [300, 320) fall past the reorder window
            _ingest(w, mr, plan, fmt, lo={s.d: 320 for s in plan.dms},
                    hi={s.d: 400 for s in plan.dms})
            src.wait_window(d0, 250, 110, timeout_s=0.0)      # now complete
            st2 = src.row_states(d0)
            assert st2["reader"]["missing"] == 60 and st2["reader"]["hole"] == 20
            assert st2["writer"]["rows_hole"] == 20
            f = src.fan_in(d0)
            assert f["windows"] == {"fan_in": 1, "complete": 1}
            assert f["rows_missing"] == 80
        finally:
            src.close()
    finally:
        w.close()
        w.unlink()


def test_stream_range_support_resolved_once(monkeypatch):
    """No ``inspect.signature`` per copy call (RESULTS §6.6: ~a third of
    wait_window_into's host time): resolved when the source is built."""
    import dsart.x2.search.ring as ring_mod

    plan, _inputs, mr, fmt = _setup()
    d0 = plan.dms[0].d
    name, w = _ring(plan, mr, fmt)
    try:
        src = RingV4Source.open(name, owned=[s.d for s in plan.dms], access="pread")
        try:
            def boom(*a, **k):
                raise AssertionError("inspect.signature called per copy")
            monkeypatch.setattr(ring_mod.inspect, "signature", boom)
            buf = np.zeros((S, 40, src.row_bytes), np.uint8)
            for s0, s1 in ((0, 5), (5, S)):
                src.wait_window_into(d0, 100, 20, out=buf[s0:s1, 10:30], timeout_s=0.0,
                                     streams=(s0, s1), count_window=False, takeable=True)
            assert src.supports_stream_ranges
        finally:
            src.close()
    finally:
        w.close()
        w.unlink()
