"""``rx4_pread_copy`` (the pread copy in one GIL-free C call, 2026-12-05) returns
what the numpy pread path returns: validity, bytes, steps, n_final, row counters,
for whole windows and stream ranges into strided views, on real writer states
and on arbitrary tag words written straight into the segment."""
from __future__ import annotations

import importlib.util
import os
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

from dsart.transport import prod_frame2 as f2

rr = pytest.importorskip("dsart.transport.recv_ring")
_LIB = rr._get_lib()
if _LIB is None or not hasattr(_LIB, "rx4_create"):
    pytest.skip("_recv_ring.so built without ring v4", allow_module_level=True)
if not hasattr(_LIB, "rx4_pread_copy"):
    pytest.skip("_recv_ring.so predates rx4_pread_copy", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("wst_util", Path(__file__).with_name("wst_util.py"))
wu = importlib.util.module_from_spec(_spec)
sys.modules["wst_util"] = wu
_spec.loader.exec_module(wu)

S_MAIN = float(np.float32(0.3534))
S_HEAVY = float(np.float32(0.1))


def small_spec(**kw) -> rr.RingV4Spec:
    base = dict(dms=(3, 11), t_int_factor=(16, 32), t_buf=(64, 32), n_stream=4, n_sub=2,
                bits_main=8, bits_heavy=16, n_grid=256, s_main=S_MAIN, s_heavy=S_HEAVY,
                stream_n_values=(20,) * 4, stream_n_heavy=(2,) * 4, min_retention_s=0.0,
                reorder_rows=8, hole_timeout_s=0.05)
    base.update(kw)
    return rr.RingV4Spec(**base)


def send(w, *, streams=range(4), dm=3, t0=0, t1=16, k=2, tif=None, skip=(), now_ns=None, **kw):
    tif = tif or (16 if dm == 3 else 32)
    for s in streams:
        for seq in range(t0, t1, k):
            if (s, seq) in skip:
                continue
            w.ingest(wu.synthetic_frame(stream=s, dm=dm, seq_first=seq, k=min(k, t1 - seq),
                                        t_int_factor=tif, **kw), now_ns=now_ns)


@pytest.fixture
def pair():
    """A writer in every row state, a C pread reader and a numpy pread reader."""
    name = f"/x2pc-{uuid.uuid4().hex[:10]}"
    w = rr.RxRingV4Writer.create(name, small_spec())
    w.set_expected_pattern_id(2, 99)
    send(w, streams=[0, 1, 3], t0=0, t1=70, skip={(0, 20), (1, 66)}, now_ns=10**9)
    send(w, streams=[2], t0=0, t1=8)                                      # mismatch rows
    send(w, streams=[1], t0=70, t1=74, flags=f2.FLAG_ROW_GUARD | f2.FLAG_RFI_WARMING_UP,
         step_main=2.0)
    send(w, dm=11, streams=[0, 1, 2, 3], t0=5, t1=45)                     # wraps t_buf 32
    a = rr.RxRingV4Reader.open(name, access="pread")
    b = rr.RxRingV4Reader.open(name, access="pread")
    b._pread_c = None
    try:
        assert a.copy_impl == "pread-c" and a._pread_c is not None
        yield name, w, a, b
    finally:
        a.close()
        b.close()
        w.close()
        w.unlink()


WINDOWS = ((3, 0, 8), (3, 8, 40), (3, 60, 16), (3, 70, 4), (11, 14, 31), (11, 0, 8),
           (3, 100, 8), (3, 0, 64), (11, 30, 32), (3, 63, 1))
RANGES = ((0, 4), (1, 3), (2, 4), (0, 1), (3, 4), (1, 4))


def _same(a, b, dm, t0, n):
    ca = a.copy_window(dm, t0, n, with_steps=True)
    cb = b.copy_window(dm, t0, n, with_steps=True)
    np.testing.assert_array_equal(ca.validity, cb.validity)
    np.testing.assert_array_equal(ca.view, cb.view)
    np.testing.assert_array_equal(ca.steps, cb.steps)
    assert ca.n_final_streams == cb.n_final_streams
    rb = a.fmt.row_bytes
    for s0, s1 in RANGES:
        bufs = []
        for r in (a, b):
            big = np.full((4, n + 9, rb), 0xAB, dtype=np.uint8)        # canary around the view
            out = big[s0:s1, 5:5 + n]
            w = r.copy_window(dm, t0, n, out=out, streams=(s0, s1), with_steps=True)
            assert w.view is out
            bufs.append((big, w))
        (ba, wa), (bb, wb) = bufs
        np.testing.assert_array_equal(ba, bb)
        np.testing.assert_array_equal(wa.validity, wb.validity)
        np.testing.assert_array_equal(wa.steps, wb.steps)
        assert wa.n_final_streams == wb.n_final_streams
        keep = np.ones(ba.shape[:2], bool)
        keep[s0:s1, 5:5 + n] = False
        assert (ba[keep] == 0xAB).all()                                # nothing outside the view


def test_c_matches_numpy_on_writer_states(pair):
    _name, _w, a, b = pair
    for dm, t0, n in WINDOWS:
        _same(a, b, dm, t0, n)
    for dm in (3, 11):
        assert a._rc[dm]["rows"] == b._rc[dm]["rows"]
    v = a.copy_window(3, 0, 64).validity
    seen = set(np.unique(v).tolist())
    assert {rr.RV_PRESENT, rr.RV_HOLE, rr.RV_PATTERN_MISMATCH, rr.RV_MISSING} <= seen
    assert (a.copy_window(3, 70, 4).validity[1]
            == rr.RV_PRESENT | rr.RV_ROW_GUARD | rr.RV_RFI_WARMING_UP).all()


def test_c_matches_numpy_on_arbitrary_tags(pair):
    """Every flag byte x seq relation (match / ahead / behind / WRITING, with and
    without a lapping max_end), written into DM 3's tags and flows."""
    name, _w, a, b = pair
    rng = np.random.default_rng(1205)
    loc = a._local[3]
    d = a._dmd[loc]
    tb = int(d["t_buf"])
    tags_off = int(d["tags_off"])
    flows_off = rr._RX4_OFF_FLOWS + loc * rr.RX4_MAX_STREAM * rr._RX4_FLOW_DT.itemsize
    fd = os.open("/dev/shm/" + name.lstrip("/"), os.O_RDWR)
    try:
        for trial in range(40):
            t_first = int(rng.integers(0, 4 * tb))
            tags = np.empty((4, tb), dtype="<u8")
            for s in range(4):
                for i in range(tb):
                    seq = t_first + ((i - t_first) % tb)       # the row slot i holds for this window
                    kind = rng.integers(0, 4)
                    fl = int(rng.integers(0, 256))
                    if kind == 0:
                        t = seq
                    elif kind == 1:
                        t = seq + int(rng.integers(1, 3 * tb))
                    elif kind == 2:
                        t = max(0, seq - int(rng.integers(1, 3 * tb)))
                    else:
                        tags[s, i] = 0xFFFFFFFFFFFFFFFF
                        continue
                    tags[s, i] = (fl << 56) | (t & ((1 << 56) - 1))
            for s in range(4):
                os.pwrite(fd, tags[s].tobytes(), tags_off + s * tb * 8)
                me = t_first + int(rng.integers(0, 3 * tb))       # lapping or not
                os.pwrite(fd, np.uint64(me).tobytes(), flows_off + s * 128 + 8)
            n = int(rng.integers(1, tb + 1))
            _same(a, b, 3, t_first, n)
        assert a._rc[3]["rows"] == b._rc[3]["rows"]
    finally:
        os.close(fd)


def test_env_switch_keeps_the_numpy_path(monkeypatch):
    name = f"/x2pc-{uuid.uuid4().hex[:10]}"
    w = rr.RxRingV4Writer.create(name, small_spec())
    try:
        monkeypatch.setenv("DSART_RX4_PREAD_C", "0")
        r = rr.RxRingV4Reader.open(name, access="pread")
        assert r.copy_impl == "pread-numpy" and r._pread_c is None
        r.close()
        monkeypatch.delenv("DSART_RX4_PREAD_C")
        r = rr.RxRingV4Reader.open(name, access="pread")
        assert r.copy_impl == "pread-c"
        r.close()
        r = rr.RxRingV4Reader.open(name, access="mmap")
        assert r.copy_impl == "mmap" and r._pread_c is None
        r.close()
    finally:
        w.close()
        w.unlink()
