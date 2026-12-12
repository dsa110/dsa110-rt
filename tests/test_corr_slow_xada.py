"""corr_slow_compute's optional cross-hand ring (``--xada-key``).

* :class:`XadaOutput` against fake probe / writer objects: the one-way
  fuse (never blocks, ERROR once, sentinel, never resumes) and EOD.
* :func:`run` plumbing against a fake ``psrdada`` module: bada bytes are
  identical with and without xada; xada carries one block per bada block.
* :class:`DadaRingProbe` against a REAL psrdada ring (opt-in:
  ``DSART_DADA_RING_TESTS=1`` and ``dada_db`` + psrdada-python present).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from dsart.services import corr_slow_compute as csc
from dsart.services.slow_corr_kernel import _BADA_VIS_SHAPE

BADA_BYTES = int(np.prod(_BADA_VIS_SHAPE)) * 8


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------


class FakeProbe:
    """Stands in for DadaRingProbe; behaviour driven by a shared dict."""

    def __init__(self, ctl: dict, key: int, *, expected_bufsz=None):
        if ctl.get("missing"):
            raise OSError(2, f"shmget(0x{key:x}): no such psrdada ring")
        self.ctl, self.key = ctl, key
        self.n_readers, self.nbufs = 1, 300
        self.bufsz = expected_bufsz or 4096
        self.closed = False
        ctl.setdefault("probes", []).append(self)

    def writer_lock_free(self):
        return not self.ctl.get("locked", False)

    def write_would_block(self, *, first=False, short=False):
        self.ctl.setdefault("calls", []).append((self.key, first, short))
        block = self.ctl.get("block_hdr") if self.key & 1 else self.ctl.get("block")
        if callable(block):
            block = block()
        return block or None

    def close(self):
        self.closed = True


class FakeWriter:
    def __init__(self, key: int, *, nbytes: int, registry: dict | None = None,
                 fail_on=None, page_bytes=None):
        self.key = key
        self.nbytes = nbytes
        self.page_bytes = page_bytes or nbytes
        self.header = None
        self.pages: list[bytes] = []
        self._page = None
        self.eod = False
        self.disconnected = False
        self.n_get = 0
        self.fail_on = fail_on
        if registry is not None:
            registry[key] = self

    def setHeader(self, hdr):  # noqa: N802 (psrdada API)
        self.header = dict(hdr)

    def getNextPage(self):  # noqa: N802
        self.n_get += 1
        if self.fail_on == "getNextPage":
            raise RuntimeError("boom")
        self._page = np.zeros(self.page_bytes, dtype=np.uint8)
        return memoryview(self._page)

    def markFilled(self):  # noqa: N802
        self.pages.append(self._page.tobytes())

    def markEndOfData(self):  # noqa: N802
        self.eod = True

    def disconnect(self):
        self.disconnected = True


def _vis(seed: int, shape=(6, 4, 2)) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(shape, generator=g),
                         torch.randn(shape, generator=g))


def _xada(tmp_path, ctl, *, products="cross", writer=None, nbytes=None):
    nbytes = nbytes or 6 * 4 * 2 * 8
    holder = {}

    def wf(key):
        w = writer or FakeWriter(key, nbytes=nbytes)
        holder["w"] = w
        return w

    x = csc.XadaOutput(
        0xCADA, products=products, expected_bytes=nbytes,
        sentinel_path=tmp_path / "fused",
        writer_factory=wf,
        probe_factory=lambda key, **kw: FakeProbe(ctl, key, **kw),
    )
    return x, holder


# ---------------------------------------------------------------------------
# XadaOutput
# ---------------------------------------------------------------------------


def test_open_writes_header_with_marker_and_clears_stale_sentinel(tmp_path):
    (tmp_path / "fused").write_text("old\n")
    ctl: dict = {}
    x, h = _xada(tmp_path, ctl)
    x.open({"UTC_START": "2026-12-12-00:00:00", "DSART_PRODUCER": "corr_slow_compute"})
    assert not x.fused
    assert h["w"].header["DSART_XPOL_PRODUCTS"] == "XY,YX"
    assert h["w"].header["UTC_START"] == "2026-12-12-00:00:00"
    assert not (tmp_path / "fused").exists()
    # header block probed as a first + short write; probe for it closed
    assert (0xCADB, True, True) in ctl["calls"]
    assert [p.closed for p in ctl["probes"] if p.key == 0xCADB] == [True]


def test_open_parallel_marker(tmp_path):
    x, h = _xada(tmp_path, {}, products="parallel")
    x.open({})
    assert h["w"].header["DSART_XPOL_PRODUCTS"] == "XX,YY"


@pytest.mark.parametrize("ctl, needle", [
    ({"missing": True}, "no such psrdada ring"),
    ({"locked": True}, "writer lock already held"),
    ({"block_hdr": "SODACK exhausted [0]"}, "header block: SODACK"),
])
def test_open_problems_fuse_without_a_writer(tmp_path, ctl, needle, caplog):
    x, h = _xada(tmp_path, ctl)
    with caplog.at_level("ERROR"):
        x.open({})
    assert x.fused and needle in x.fuse_reason
    assert "w" not in h                              # never took the lock
    rec = json.loads((tmp_path / "fused").read_text())
    assert rec["key"] == "cada" and needle in rec["reason"]
    assert rec["n_written"] == 0
    assert x.write(_vis(0)) is False
    x.close()                                         # no writer: nothing to do
    assert sum("FUSED" in r.getMessage() for r in caplog.records) == 1


def test_open_writer_exception_fuses(tmp_path):
    ctl: dict = {}

    def bad(key):
        raise RuntimeError("dada_hdu_connect failed")

    x = csc.XadaOutput(0xCADA, products="cross", expected_bytes=8,
                       sentinel_path=tmp_path / "fused", writer_factory=bad,
                       probe_factory=lambda key, **kw: FakeProbe(ctl, key, **kw))
    x.open({})
    assert x.fused and "dada_hdu_connect" in x.fuse_reason


def test_write_copies_bytes_and_marks_first(tmp_path):
    ctl: dict = {}
    x, h = _xada(tmp_path, ctl)
    x.open({})
    ctl["calls"].clear()
    v0, v1 = _vis(1), _vis(2)
    assert x.write(v0) and x.write(v1)
    w = h["w"]
    assert w.pages == [v0.numpy().tobytes(), v1.numpy().tobytes()]
    assert ctl["calls"] == [(0xCADA, True, False), (0xCADA, False, False)]
    assert x.stats() == {"xada_products": "cross", "xada_n_out": 2,
                         "xada_fused": False, "xada_fuse_reason": None,
                         "xada_eod_marked": False}


def test_would_block_fuses_once_and_never_resumes(tmp_path, caplog):
    ctl: dict = {}
    x, h = _xada(tmp_path, ctl)
    x.open({})
    assert x.write(_vis(1)) and x.write(_vis(2))
    ctl["block"] = "no free page (need=1, CLEAR=[0])"
    with caplog.at_level("ERROR"):
        assert x.write(_vis(3)) is False
        n_get = h["w"].n_get
        ctl["block"] = None                       # reader caught up ...
        n_calls = len(ctl["calls"])
        for s in range(4, 10):                    # ... but no resume, ever
            assert x.write(_vis(s)) is False
    assert h["w"].n_get == n_get == 2             # never asked for the page
    assert len(ctl["calls"]) == n_calls           # nor probed again
    assert x.fused and x.n_out == 2
    assert sum("FUSED" in r.getMessage() for r in caplog.records) == 1
    rec = json.loads((tmp_path / "fused").read_text())
    assert rec["n_written"] == 2 and "no free page" in rec["reason"]
    x.close()
    assert not h["w"].eod and not h["w"].disconnected   # fused: no EOD, no disconnect
    assert all(p.closed for p in ctl["probes"])


def test_write_exception_and_page_size_fuse(tmp_path):
    ctl: dict = {}
    x, h = _xada(tmp_path, ctl, writer=FakeWriter(0xCADA, nbytes=384,
                                                  fail_on="getNextPage"))
    x.open({})
    assert x.write(_vis(1)) is False and "boom" in x.fuse_reason

    x2, h2 = _xada(tmp_path / "b", {}, writer=FakeWriter(0xCADA, nbytes=384,
                                                         page_bytes=100))
    x2.open({})
    assert x2.write(_vis(1)) is False and "page size" in x2.fuse_reason
    assert h2["w"].pages == []


def test_close_marks_eod_then_disconnects(tmp_path):
    ctl: dict = {}
    x, h = _xada(tmp_path, ctl)
    x.open({})
    x.write(_vis(1))
    x.close()
    w = h["w"]
    assert w.eod and w.disconnected and x.eod_marked
    assert ctl["calls"][-1] == (0xCADA, False, True)    # EOD probed as short


def test_close_skips_eod_and_disconnect_when_it_would_wait(tmp_path):
    ctl: dict = {}
    x, h = _xada(tmp_path, ctl)
    x.open({})
    x.write(_vis(1))
    ctl["block"] = "EODACK exhausted [0]"
    n_get = h["w"].n_get
    x.close()
    assert h["w"].n_get == n_get
    assert not h["w"].eod and not h["w"].disconnected and not x.eod_marked


def test_bad_products_rejected(tmp_path):
    with pytest.raises(ValueError):
        csc.XadaOutput(1, products="stokes", expected_bytes=8,
                       sentinel_path=tmp_path / "s")


# ---------------------------------------------------------------------------
# run() plumbing with a fake psrdada
# ---------------------------------------------------------------------------


class FakeReader:
    def __init__(self, key, *, n_pages: int, page_bytes: int):
        self.key = key
        self._left = n_pages
        self.page_bytes = page_bytes
        self.isEndOfData = False
        self.n_cleared = 0
        self.disconnected = False

    def getHeader(self):  # noqa: N802
        return {"UTC_START": "2026-12-12-01:02:03", "NCHAN": "384",
                "__RAW_HEADER__": "x"}

    def getNextPage(self):  # noqa: N802
        if self._left <= 0:
            raise StopIteration
        self._left -= 1
        if self._left == 0:
            self.isEndOfData = True
        return np.full(self.page_bytes, self._left % 251, dtype=np.uint8)

    def markCleared(self):  # noqa: N802
        self.n_cleared += 1

    def disconnect(self):
        self.disconnected = True


class FakeKernel:
    """compute_split / compute_cross_split = deterministic functions of the
    (fake) voltages, full bada shape so the real pack_bada_block runs."""

    nants, nchan, _nbase, nbada_pol = 96, 384, 4656, 2
    n_cross = 0

    def __init__(self, device):
        self.device = device

    def compute_split(self, rv, iv):
        return _vis(int(rv.flatten()[0]) + 1000, _BADA_VIS_SHAPE)

    def compute_cross_split(self, rv, iv):
        FakeKernel.n_cross += 1
        if getattr(FakeKernel, "fail_cross", False):
            raise RuntimeError("cuda oom")
        return _vis(int(rv.flatten()[0]) + 2000, _BADA_VIS_SHAPE)


@pytest.fixture
def fake_env(monkeypatch, tmp_path):
    writers: dict = {}
    readers: list = []
    ctl: dict = {}

    pkg = types.ModuleType("psrdada")
    exc = types.ModuleType("psrdada.exceptions")

    class PSRDadaError(Exception):
        pass

    exc.PSRDadaError = PSRDadaError
    pkg.exceptions = exc

    def _reader(key):
        r = FakeReader(key, n_pages=ctl.get("n_pages", 3), page_bytes=64)
        readers.append(r)
        return r

    pkg.Reader = _reader
    pkg.Writer = lambda key: FakeWriter(key, nbytes=BADA_BYTES, registry=writers)
    monkeypatch.setitem(sys.modules, "psrdada", pkg)
    monkeypatch.setitem(sys.modules, "psrdada.exceptions", exc)
    monkeypatch.setattr(csc, "_install_signals", lambda state: None)
    monkeypatch.setattr(csc, "SlowCorrKernel", FakeKernel)
    monkeypatch.setattr(
        csc, "unpack_int4_split",
        lambda raw, device=None, out_dtype=None: (
            torch.from_numpy(np.asarray(raw)[:8].astype(np.float32)),
            torch.zeros(8)),
    )
    monkeypatch.setattr(csc, "build_slow_flagger", lambda **kw: (None, None))
    monkeypatch.setattr(csc, "DadaRingProbe",
                        lambda key, **kw: FakeProbe(ctl, key, **kw))
    monkeypatch.setenv("DSART_SLOW_WARMUP_BLOCKS", "0")
    FakeKernel.n_cross = 0
    FakeKernel.fail_cross = False

    def go(**kw):
        writers.clear()
        readers.clear()
        summary = csc.run(0xFADA, 0xBADA, torch.device("cpu"),
                          expected_fada_bytes=64, rfi_etcd_toggle=False, **kw)
        return summary, dict(writers), list(readers)

    return go, ctl, tmp_path


def test_run_without_xada_is_unchanged(fake_env):
    go, ctl, _ = fake_env
    summary, writers, readers = go()
    assert set(writers) == {0xBADA}
    assert not any(k.startswith("xada") for k in summary)
    assert summary["n_blocks_out"] == 3 and len(writers[0xBADA].pages) == 3
    assert FakeKernel.n_cross == 0
    assert readers[0].n_cleared == 3


def test_run_cross_writes_one_xada_block_per_bada_block(fake_env):
    go, ctl, tmp = fake_env
    base, w0, _ = go()
    summary, writers, _ = go(xada_key=0xCADA, xada_products="cross",
                             xada_fuse_sentinel=tmp / "fused")
    bada, xada = writers[0xBADA], writers[0xCADA]
    assert bada.pages == w0[0xBADA].pages              # bada byte-identical
    assert bada.header == w0[0xBADA].header
    assert xada.header["DSART_XPOL_PRODUCTS"] == "XY,YX"
    assert {k: v for k, v in xada.header.items()
            if k != "DSART_XPOL_PRODUCTS"} == bada.header
    assert len(xada.pages) == len(bada.pages) == 3
    for i, page in enumerate(xada.pages):
        first = 2 - i                                   # FakeReader fill value
        assert page == _vis(first + 2000, _BADA_VIS_SHAPE).numpy().tobytes()
    assert xada.eod and xada.disconnected and bada.eod
    assert summary["xada_n_out"] == 3 and summary["xada_fused"] is False
    # (the summary is built before the finally-block EOD; close() logs it)
    assert not (tmp / "fused").exists()


def test_run_parallel_xada_equals_bada(fake_env):
    go, _, tmp = fake_env
    _, writers, _ = go(xada_key=0xCADA, xada_products="parallel",
                       xada_fuse_sentinel=tmp / "fused")
    assert writers[0xCADA].pages == writers[0xBADA].pages
    assert writers[0xCADA].header["DSART_XPOL_PRODUCTS"] == "XX,YY"
    assert FakeKernel.n_cross == 0


def test_run_missing_ring_fuses_and_bada_is_unaffected(fake_env):
    go, ctl, tmp = fake_env
    base, w0, _ = go()
    ctl["missing"] = True
    summary, writers, readers = go(xada_key=0xCADA, xada_fuse_sentinel=tmp / "fused")
    assert set(writers) == {0xBADA}
    assert writers[0xBADA].pages == w0[0xBADA].pages
    assert summary["xada_fused"] is True and summary["xada_n_out"] == 0
    assert FakeKernel.n_cross == 0                      # fused: no wasted GEMMs
    assert readers[0].n_cleared == 3
    assert (tmp / "fused").exists()


def test_run_stalled_reader_fuses_mid_run(fake_env):
    go, ctl, tmp = fake_env
    base, w0, _ = go()
    calls = {"n": 0}

    def block():
        calls["n"] += 1
        return "no free page (need=1, CLEAR=[0])" if calls["n"] > 1 else None

    ctl["block"] = block
    summary, writers, _ = go(xada_key=0xCADA, xada_fuse_sentinel=tmp / "fused")
    assert writers[0xBADA].pages == w0[0xBADA].pages
    assert len(writers[0xCADA].pages) == 1
    assert summary["xada_fused"] is True and summary["xada_n_out"] == 1
    assert not writers[0xCADA].eod and not writers[0xCADA].disconnected
    assert FakeKernel.n_cross == 2                      # stopped after the fuse


def test_run_cross_compute_failure_fuses(fake_env):
    go, _, tmp = fake_env
    base, w0, _ = go()
    FakeKernel.fail_cross = True
    summary, writers, _ = go(xada_key=0xCADA, xada_fuse_sentinel=tmp / "fused")
    assert writers[0xBADA].pages == w0[0xBADA].pages
    assert summary["xada_fused"] is True and "cuda oom" in summary["xada_fuse_reason"]
    assert writers[0xCADA].pages == []


def test_main_rejects_xada_key_collision(monkeypatch):
    monkeypatch.setattr(csc, "run", lambda *a, **k: pytest.fail("run called"))
    rc = csc.main(["--fada-key", "fada", "--bada-key", "bada",
                   "--xada-key", "bada", "--device", "cpu"])
    assert rc != 0


# ---------------------------------------------------------------------------
# DadaRingProbe on a real ring (opt-in)
# ---------------------------------------------------------------------------

_REAL = os.environ.get("DSART_DADA_RING_TESTS") == "1"


@pytest.mark.skipif(not _REAL or shutil.which("dada_db") is None,
                    reason="set DSART_DADA_RING_TESTS=1 with dada_db on PATH")
def test_probe_tracks_psrdada_wait_condition_on_a_real_ring():
    pytest.importorskip("psrdada")
    from psrdada import Reader, Writer

    key, nbufs, bufsz = 0xC0DA, 4, 4096
    subprocess.run(["dada_db", "-k", f"{key:x}", "-d"], capture_output=True)
    subprocess.run(["dada_db", "-k", f"{key:x}", "-b", str(bufsz), "-n",
                    str(nbufs), "-r", "1"], check=True, capture_output=True)
    try:
        probe = csc.DadaRingProbe(key, expected_bufsz=bufsz)
        assert probe.nbufs == nbufs and probe.n_readers == 1
        assert probe.writer_lock_free()
        w = Writer(key)
        assert not probe.writer_lock_free()
        w.setHeader({"A": "1"})
        r = Reader(key)
        r.getHeader()
        assert probe.write_would_block(first=True) is None
        for _ in range(nbufs):
            assert probe.write_would_block() is None
            np.asarray(w.getNextPage())[:] = 1
            w.markFilled()
        assert probe.write_would_block() is not None    # ring full
        np.asarray(r.getNextPage())
        r.markCleared()
        assert probe.write_would_block() is None        # one page freed
        probe.close()
        w.getNextPage()
        w.markEndOfData()
        w.disconnect()
        r.disconnect()
    finally:
        subprocess.run(["dada_db", "-k", f"{key:x}", "-d"], capture_output=True)


@pytest.mark.skipif(not _REAL or shutil.which("dada_db") is None,
                    reason="set DSART_DADA_RING_TESTS=1 with dada_db on PATH")
def test_xada_output_fuses_without_waiting_on_a_real_full_ring(tmp_path):
    """No reader ever clears: the first nbufs blocks go in, the next write
    fuses at once (a plain getNextPage would wait forever here)."""
    import time

    pytest.importorskip("psrdada")
    from psrdada import Reader

    key, nbufs, nbytes = 0xC0DA, 4, 6 * 4 * 2 * 8
    subprocess.run(["dada_db", "-k", f"{key:x}", "-d"], capture_output=True)
    subprocess.run(["dada_db", "-k", f"{key:x}", "-b", str(nbytes), "-n",
                    str(nbufs), "-r", "1"], check=True, capture_output=True)
    x = None
    try:
        x = csc.XadaOutput(key, products="cross", expected_bytes=nbytes,
                           sentinel_path=tmp_path / "fused")
        x.open({"UTC_START": "2026-12-12-00:00:00"})
        assert not x.fused, x.fuse_reason
        vs = [_vis(i) for i in range(nbufs)]
        assert all(x.write(v) for v in vs)
        t0 = time.monotonic()
        assert x.write(_vis(99)) is False
        assert time.monotonic() - t0 < 0.5
        assert x.fused and "no free page" in x.fuse_reason
        assert (tmp_path / "fused").exists()
        t0 = time.monotonic()
        x.close()                                      # fused: returns at once
        assert time.monotonic() - t0 < 0.5
        r = Reader(key)
        assert r.getHeader()["DSART_XPOL_PRODUCTS"] == "XY,YX"
        for v in vs:
            assert np.asarray(r.getNextPage()).tobytes() == v.numpy().tobytes()
            r.markCleared()
        r.disconnect()
    finally:
        subprocess.run(["dada_db", "-k", f"{key:x}", "-d"], capture_output=True)
