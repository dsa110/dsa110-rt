"""Tests for the UTC_START capture-arm confirmation in dsart_rt (2026-12-05).

At the 10:57 UTC 2026-12-05 arm both n10 captures lost their
``UTC_START-<seq>`` loopback poke and nothing noticed for 16 min
(docs/x2/gridkern/RESULTS.md §6.1). ``RtOrchestrator._confirm_utc_start``
now reads each capture's mon shm after the poke and re-sends to any capture
that has not echoed the seq.

Everything here runs against fake shm segments in a tmp dir
(``mon_shm._SHM_DIR`` is monkeypatched) and a fake UDP sender, so no test
reads the host's real /dev/shm or sends a datagram to a production control
port. The one real-socket test binds an ephemeral loopback port.
"""
from __future__ import annotations

import logging
import os
import socket
import struct
import time
from typing import Optional

import pytest

from dsart.capture import mon_shm
from dsart.services import dsart_rt
from dsart.services.dsart_rt import (
    RtOrchestrator,
    SNAP_SEQ_WRAP,
    discover_capture_lanes,
    utc_start_echoed,
)

ARMED = int(mon_shm.ArmState.ARMED)
WAITING = int(mon_shm.ArmState.WAITING_FOR_ARM)
WRITING = int(mon_shm.ArmState.WRITING)
SEQ = 6_493_796_012            # the arm n10 missed
LANE_PORTS = {11223: 4011, 11224: 4012}


# ---------------------------------------------------------------------------
# fake shm segments
# ---------------------------------------------------------------------------


def _pack(udp_port: int, control_port: int, *, arm_state: int = WAITING,
          utc_start: int = 0, pid: Optional[int] = None,
          startup_ns: int = 1) -> bytes:
    return struct.pack(
        mon_shm._FMT,
        mon_shm._MON_MAGIC, mon_shm._MON_VERSION, udp_port, control_port,
        536870912, arm_state,
        os.getpid() if pid is None else pid, startup_ns, time.time_ns(),
        utc_start, 0, SEQ - 30_000,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0,
    )


def _write(shm_dir, udp_port: int, control_port: int, **kw) -> str:
    path = os.path.join(str(shm_dir), f"dsart-capture-{udp_port}")
    data = _pack(udp_port, control_port, **kw)
    if os.path.exists(path):
        # Rewrite in place so an open read-only mmap sees the change.
        with open(path, "r+b") as f:
            f.write(data)
    else:
        with open(path, "wb") as f:
            f.write(data)
    return path


def _dead_pid() -> int:
    """A pid that is not running (a reaped child)."""
    import subprocess
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


@pytest.fixture
def shm_dir(tmp_path, monkeypatch):
    d = tmp_path / "shm"
    d.mkdir()
    monkeypatch.setattr(mon_shm, "_SHM_DIR", str(d))
    # Fast confirmation loop for the tests (production: 0.25 s x 5).
    monkeypatch.setattr(dsart_rt, "ARM_CONFIRM_WAIT_S", 0.03)
    monkeypatch.setattr(dsart_rt, "ARM_CONFIRM_POLL_S", 0.002)
    return d


# ---------------------------------------------------------------------------
# fake orchestrator plumbing
# ---------------------------------------------------------------------------


class _FakeStore:
    def __init__(self) -> None:
        self.puts: list[tuple[str, dict]] = []

    def get_dict(self, key):
        raise KeyError(key)

    def put_dict(self, key, value):
        self.puts.append((key, dict(value)))

    def last_put(self, key):
        for k, v in reversed(self.puts):
            if k == key:
                return v
        return None


class _FakeSender:
    """Stands in for ``_send_utc_udp``; ``deliver`` decides per (port, n)
    whether the datagram "arrives" (then the fake capture arms its shm)."""

    def __init__(self, shm_dir, deliver=lambda port, n: True) -> None:
        self.shm_dir = shm_dir
        self.deliver = deliver
        self.calls: list[tuple[str, Optional[tuple[int, ...]]]] = []
        self.n_by_port: dict[int, int] = {}

    def __call__(self, payload: str, ports: Optional[tuple[int, ...]] = None):
        self.calls.append((payload, None if ports is None else tuple(ports)))
        seq = int(payload.split("-", 1)[1])
        for p in (ports if ports is not None else tuple(LANE_PORTS)):
            n = self.n_by_port.get(p, 0) + 1
            self.n_by_port[p] = n
            if self.deliver(p, n) and p in LANE_PORTS:
                _write(self.shm_dir, LANE_PORTS[p], p, arm_state=ARMED,
                       utc_start=seq)


class _FakeProc:
    def __init__(self, args, alive=True):
        self.args = args
        self._alive = alive
        self.pid = 4242

    def poll(self):
        return None if self._alive else 0


def _orch(store=None, sender=None, children=None) -> RtOrchestrator:
    o = object.__new__(RtOrchestrator)
    o._store = store if store is not None else _FakeStore()
    o._armed_at = None
    o._last_arm_verify = None
    o.utc_udp_ports = (11223, 11224)
    o.mon_key = "/mon/corr_rt/10"
    o.fqdn = "lxd110h10"
    o._children = children if children is not None else {}
    if sender is not None:
        o._send_utc_udp = sender
    return o


def _capture_children(n=2):
    binpath = "/home/ubuntu/proj/dsa110-rt/src/dsart/capture/dsart_capture_manythread"
    return {
        f"cap_{i}": _FakeProc([binpath, "-o", "dada", "-p", str(4011 + i)])
        for i in range(n)
    }


# ---------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------


def _snap(arm_state, utc_start):
    return mon_shm.CaptureMonSnapshot(
        udp_port=4011, control_port=11223, socket_rcvbuf_bytes=0,
        arm_state=mon_shm.ArmState(arm_state), pid=1, startup_utc_ns=0,
        last_update_utc_ns=0, utc_start_specnum=utc_start, utc_stop_specnum=0,
        last_seq_no=0, n_recv_packets=0, n_recv_bytes=0, n_dropped_payload=0,
        n_dropped_kernel=0, n_seq_skipped=0, n_too_late=0, n_wrong_size=0,
        n_recv_errors=0, n_block_writes=0, rate_gbps_milli=0,
        rate_drop_milli=0, rate_kernel_drop_pps=0,
    )


def test_utc_start_echoed_truth_table():
    assert utc_start_echoed(_snap(ARMED, SEQ), SEQ)
    assert utc_start_echoed(_snap(WRITING, SEQ), SEQ)
    # lifted into the capture's unwrapped era by the control thread
    assert utc_start_echoed(_snap(WRITING, SEQ + 2 * SNAP_SEQ_WRAP), SEQ)
    assert not utc_start_echoed(_snap(WAITING, SEQ), SEQ)
    assert not utc_start_echoed(_snap(ARMED, SEQ - 1), SEQ)
    assert not utc_start_echoed(_snap(WRITING, 0), SEQ)


def test_discover_capture_lanes_filters(shm_dir):
    _write(shm_dir, 4011, 11223)
    _write(shm_dir, 4012, 11224)
    _write(shm_dir, 4013, 11299)                      # control port not poked
    _write(shm_dir, 4014, 11223, pid=_dead_pid())     # stale (SIGKILLed) segment
    (shm_dir / "dsart-capture-junk").write_bytes(b"x")
    (shm_dir / "dsart-capture-4015").write_bytes(b"too short")
    lanes = discover_capture_lanes((11223, 11224))
    try:
        assert sorted(lanes) == [11223, 11224]
        assert lanes[11223].snapshot().udp_port == 4011
        assert lanes[11224].snapshot().udp_port == 4012
    finally:
        for m in lanes.values():
            m.close()


def test_discover_capture_lanes_newest_wins(shm_dir):
    _write(shm_dir, 4011, 11223, startup_ns=100)
    _write(shm_dir, 4021, 11223, startup_ns=200)
    lanes = discover_capture_lanes((11223,))
    try:
        assert lanes[11223].snapshot().udp_port == 4021
    finally:
        for m in lanes.values():
            m.close()


# ---------------------------------------------------------------------------
# _confirm_utc_start
# ---------------------------------------------------------------------------


def test_confirm_all_echoed_first_time(shm_dir):
    _write(shm_dir, 4011, 11223, arm_state=ARMED, utc_start=SEQ)
    _write(shm_dir, 4012, 11224, arm_state=WRITING, utc_start=SEQ)
    sender = _FakeSender(shm_dir)
    store = _FakeStore()
    o = _orch(store, sender, _capture_children())
    rec = o._confirm_utc_start(SEQ, f"UTC_START-{SEQ}")
    assert rec["ok"] is True
    assert sender.calls == []                         # nothing re-sent
    assert rec["unconfirmed"] == []
    assert {p: d["sends"] for p, d in rec["lanes"].items()} == {"11223": 1, "11224": 1}
    assert rec["lanes"]["11224"]["arm_state"] == "WRITING"
    assert store.last_put("/mon/corr_rt/10/arm_verify") == rec
    assert o._last_arm_verify == rec


def test_confirm_resends_lost_poke_to_both(shm_dir, caplog):
    # The n10 case: both captures missed the first datagram.
    _write(shm_dir, 4011, 11223)
    _write(shm_dir, 4012, 11224)
    sender = _FakeSender(shm_dir)
    o = _orch(None, sender, _capture_children())
    with caplog.at_level(logging.INFO, logger="dsart.services.dsart_rt"):
        rec = o._confirm_utc_start(SEQ, f"UTC_START-{SEQ}")
    assert rec["ok"] is True
    assert sender.calls == [(f"UTC_START-{SEQ}", (11223, 11224))]
    assert {p: d["sends"] for p, d in rec["lanes"].items()} == {"11223": 2, "11224": 2}
    text = caplog.text
    assert "ARM POKE NOT ECHOED" in text
    assert "ARM RECOVERED" in text
    assert "ARM FAILED" not in text


def test_confirm_resends_only_to_the_missing_port(shm_dir):
    _write(shm_dir, 4011, 11223, arm_state=ARMED, utc_start=SEQ)
    _write(shm_dir, 4012, 11224)
    sender = _FakeSender(shm_dir)
    o = _orch(None, sender, _capture_children())
    rec = o._confirm_utc_start(SEQ, f"UTC_START-{SEQ}")
    assert rec["ok"] is True
    assert sender.calls == [(f"UTC_START-{SEQ}", (11224,))]
    assert rec["lanes"]["11223"]["sends"] == 1
    assert rec["lanes"]["11224"]["sends"] == 2


def test_confirm_survives_two_lost_resends(shm_dir):
    _write(shm_dir, 4011, 11223)
    _write(shm_dir, 4012, 11224)
    # 11224's first two re-sends are lost too; the third lands.
    sender = _FakeSender(shm_dir, deliver=lambda p, n: p != 11224 or n >= 3)
    o = _orch(None, sender, _capture_children())
    rec = o._confirm_utc_start(SEQ, f"UTC_START-{SEQ}")
    assert rec["ok"] is True
    assert rec["lanes"]["11223"]["sends"] == 2
    assert rec["lanes"]["11224"]["sends"] == 4


def test_confirm_gives_up_after_max_sends(shm_dir, caplog):
    _write(shm_dir, 4011, 11223)
    _write(shm_dir, 4012, 11224)
    sender = _FakeSender(shm_dir, deliver=lambda p, n: False)
    store = _FakeStore()
    o = _orch(store, sender, _capture_children())
    with caplog.at_level(logging.INFO, logger="dsart.services.dsart_rt"):
        rec = o._confirm_utc_start(SEQ, f"UTC_START-{SEQ}")
    nmax = dsart_rt.ARM_CONFIRM_MAX_SENDS
    assert rec["ok"] is False
    assert rec["unconfirmed"] == [11223, 11224]
    assert len(sender.calls) == nmax - 1
    assert all(d["sends"] == nmax for d in rec["lanes"].values())
    assert rec["lanes"]["11223"]["arm_state"] == "WAITING_FOR_ARM"
    assert caplog.text.count("ARM FAILED") == 2
    assert store.last_put("/mon/corr_rt/10/arm_verify")["ok"] is False
    # bounded: nmax waits of ARM_CONFIRM_WAIT_S (+ slack)
    assert rec["elapsed_ms"] < 1e3 * (nmax * dsart_rt.ARM_CONFIRM_WAIT_S + 0.5)


def test_confirm_noop_without_captures(shm_dir):
    sender = _FakeSender(shm_dir)
    store = _FakeStore()
    o = _orch(store, sender, children={})
    assert o._confirm_utc_start(SEQ, f"UTC_START-{SEQ}") is None
    assert sender.calls == []
    assert store.puts == []


def test_confirm_flags_capture_without_shm(shm_dir, caplog):
    sender = _FakeSender(shm_dir)
    store = _FakeStore()
    o = _orch(store, sender, _capture_children(2))
    with caplog.at_level(logging.INFO, logger="dsart.services.dsart_rt"):
        rec = o._confirm_utc_start(SEQ, f"UTC_START-{SEQ}")
    assert rec["ok"] is False
    assert rec["n_unverifiable"] == 2
    assert "ARM UNVERIFIABLE" in caplog.text
    assert sender.calls == []


def test_n_capture_children_counts_live_capture_binaries_only():
    kids = _capture_children(2)
    kids["merge"] = _FakeProc(["/x/dsaX_merge", "-i", "dada"])
    kids["dead_cap"] = _FakeProc(["/y/dsart_capture_manythread", "-p", "4013"],
                                 alive=False)
    kids["str_cap"] = _FakeProc("taskset -c 3 /z/dsart_capture_manythread -p 4014")
    o = _orch(children=kids)
    assert o._n_capture_children() == 3


# ---------------------------------------------------------------------------
# _verb_utc_start end to end (fake store/sender) + the real UDP sender
# ---------------------------------------------------------------------------


def test_verb_utc_start_confirms_then_writes_arm_record(shm_dir):
    _write(shm_dir, 4011, 11223)
    _write(shm_dir, 4012, 11224)
    store = _FakeStore()
    lost_first = _FakeSender(shm_dir, deliver=lambda p, n: n >= 2)
    o = _orch(store, lost_first, _capture_children())
    o._verb_utc_start(SEQ)
    # first call = the verb's own poke (lost), second = the re-send
    assert lost_first.calls[0] == (f"UTC_START-{SEQ}", None)
    assert lost_first.calls[1] == (f"UTC_START-{SEQ}", (11223, 11224))
    assert store.last_put("/mon/corr_rt/10/arm_verify")["ok"] is True
    assert store.last_put("/mon/snap/1/utc_start_rt") == {"val": SEQ}
    assert store.last_put("/mon/snap/1/armed_mjd")["arm_seq"] == SEQ
    assert o._armed_at is not None


def test_verb_utc_start_survives_confirmation_crash(shm_dir):
    store = _FakeStore()
    o = _orch(store, _FakeSender(shm_dir), _capture_children())

    def boom(seq, payload):
        raise RuntimeError("shm exploded")

    o._confirm_utc_start = boom
    o._verb_utc_start(SEQ)
    assert store.last_put("/mon/snap/1/utc_start_rt") == {"val": SEQ}


def test_send_utc_udp_ports_override_real_socket():
    """The real sender honours ``ports`` (ephemeral loopback port only)."""
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(2.0)
    port = rx.getsockname()[1]
    try:
        o = _orch()
        o.utc_udp_ports = (port,)
        o._send_utc_udp("UTC_START-42")                  # default ports
        assert rx.recvfrom(64)[0] == b"UTC_START-42"
        o.utc_udp_ports = ()
        o._send_utc_udp("UTC_START-43", ports=(port,))    # narrowed re-send
        assert rx.recvfrom(64)[0] == b"UTC_START-43"
    finally:
        rx.close()
