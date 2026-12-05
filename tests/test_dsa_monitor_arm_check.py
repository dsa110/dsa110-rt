"""Tests for the dashboard post-arm check (tools/dashboard/dsa_monitor/arm_check.py).

Replays the 2026-12-05 10:57 incident (both n10 captures never armed; every
search DM on 60/64 streams) against a fake etcd, plus the shapes that must
NOT fail the arm: a transient partial fan-in cycle and n01's lossy input
link (one search node's DMs short, the rest at 64/64). No etcd, no ssh.
"""
from __future__ import annotations

import os
import sys
from typing import Any
from unittest import mock

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
DSA_MONITOR_DIR = os.path.normpath(os.path.join(HERE, "..", "tools", "dashboard", "dsa_monitor"))
if DSA_MONITOR_DIR not in sys.path:
    sys.path.insert(0, DSA_MONITOR_DIR)

import arm_check  # noqa: E402
from control_store import CORR_CN_IDS, SEARCH_CN_IDS  # noqa: E402

T0 = 1_796_468_300.0                  # 2026-12-05 10:58:20 UTC
SEQ = 6_493_796_012
SEARCH_DMS = {1: (0, 1, 8, 9, 16, 17), 2: (2, 3, 10, 11, 18, 19),
              9: (4, 5, 12, 13, 20, 21), 13: (6, 7, 14, 15, 22, 23)}


def _mjd(unix: float) -> float:
    return unix / 86400.0 + 40587.0


class FakeStore:
    """get_dict / get_prefix_dicts over a dict; ``dm_fn(sid, d, i)`` gives
    the fan-in count of DM d on search node sid at sample i."""

    def __init__(self, docs: dict[str, Any], clock, dm_fn=None,
                 dm_ts_lag: float = 0.5, silent=()):
        self.docs = docs
        self.clock = clock
        self.dm_fn = dm_fn or (lambda sid, d, i: 64)
        self.dm_ts_lag = dm_ts_lag
        self.silent = set(silent)
        self.sample = -1
        self.puts: list = []

    def get_dict(self, key):
        if key not in self.docs:
            raise KeyError(key)
        return self.docs[key]

    def put_dict(self, key, value):                 # must never be called
        self.puts.append((key, value))

    def get_prefix_dicts(self, prefix):
        sid = int(prefix.split("/")[3])
        if sid == min(SEARCH_DMS):
            self.sample += 1                        # one sample = one sweep of all sids
        t = self.clock.t - self.dm_ts_lag
        if sid in self.silent:
            t -= 600.0                              # stale docs from an old run
        return {
            f"/mon/search_rt/{sid}/dm/{d}": {
                "d": d, "fanin_streams_present": self.dm_fn(sid, d, self.sample),
                "fanin_streams_expected": 64,
                "ts_wall_unix": t + 0.001 * self.sample,
            }
            for d in SEARCH_DMS[sid]
        }


class Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def now(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += dt


def _fleet(clock: Clock, *, arm_age_s: float = 120.0, uptime_s: float = 300.0,
           cap_state=lambda cn, p: ("WRITING", SEQ), cap_age_s: float = 0.2,
           arm_verify=None) -> dict[str, Any]:
    now = clock.t
    docs: dict[str, Any] = {
        "/mon/snap/1/utc_start_rt": {"val": SEQ},
        "/mon/snap/1/armed_mjd": {"armed_mjd": _mjd(now - arm_age_s + 0.9),
                                  "arm_seq": SEQ, "verb_wall_mjd": _mjd(now - arm_age_s)},
    }
    for cn in CORR_CN_IDS:
        up = uptime_s(cn) if callable(uptime_s) else uptime_s
        docs[f"/mon/corr_rt/{cn}"] = {"state": "running", "time_mjd": _mjd(now - 1.0),
                                      "uptime_s": up}
        for p in (4011, 4012):
            state, start = cap_state(cn, p)
            docs[f"/mon/corr_rt/{cn}/capture/{p}"] = {
                "arm_state": state, "utc_start_specnum": start,
                "utc_stop_specnum": 0, "last_seq_no": SEQ + 3_000_000,
                "last_update_utc_ns": int((now - cap_age_s) * 1e9),
            }
        if arm_verify is not None and cn in arm_verify:
            docs[f"/mon/corr_rt/{cn}/arm_verify"] = arm_verify[cn]
    for sid in SEARCH_CN_IDS:
        docs[f"/mon/search_rt/{sid}"] = {"state": "running", "time_mjd": _mjd(now - 1.0)}
    return docs


def _run(store, clock, **kw):
    return arm_check.check_post_arm(store, now=clock.now, sleep=clock.sleep, **kw)


# ---------------------------------------------------------------------------


def test_pass_healthy_fleet():
    clk = Clock(T0)
    store = FakeStore(_fleet(clk), clk)
    r = _run(store, clk)
    assert r["verdict"] == "pass", r["summary"]
    assert r["captures"]["n_writing"] == 32
    assert r["streams"]["n_dms"] == 24 and r["streams"]["n_short"] == 0
    assert "32/32" in r["summary"]
    assert store.puts == []                          # read-only


def test_n10_incident_fails_and_names_the_node():
    clk = Clock(T0)
    docs = _fleet(clk, cap_state=lambda cn, p: (("WAITING_FOR_ARM", 0) if cn == 10
                                                 else ("WRITING", SEQ)))
    store = FakeStore(docs, clk, dm_fn=lambda sid, d, i: 60)
    r = _run(store, clk)
    assert r["verdict"] == "fail"
    bad = {(b["node"], b["port"]) for b in r["captures"]["bad"]}
    assert bad == {("n10", 4011), ("n10", 4012)}
    assert "never received UTC_START-%d" % SEQ in r["captures"]["bad"][0]["reason"]
    assert r["streams"]["corr_side_loss"] is True
    assert r["streams"]["common_deficit"] == 4
    assert "n10:4011" in r["summary"] and "not delivering" in r["summary"]


def test_failure_within_settle_window_is_pending():
    clk = Clock(T0)
    docs = _fleet(clk, arm_age_s=10.0,
                  cap_state=lambda cn, p: ("ARMED", SEQ))      # window not open yet
    for k, d in docs.items():
        if "/capture/" in k:
            d["last_seq_no"] = SEQ - 20_000
    store = FakeStore(docs, clk, dm_fn=lambda sid, d, i: 0)
    r = _run(store, clk, settle_s=45.0)
    assert r["verdict"] == "pending"
    assert "window not open yet" in r["captures"]["bad"][0]["reason"]


def test_transient_partial_cycle_passes():
    clk = Clock(T0)
    # One stream misses a row in one cycle on one DM: 63 in sample 1 only.
    store = FakeStore(_fleet(clk), clk,
                      dm_fn=lambda sid, d, i: 63 if (sid, d, i) == (2, 10, 1) else 64)
    r = _run(store, clk)
    assert r["verdict"] == "pass", r["summary"]


def test_lossy_search_link_warns_but_does_not_fail():
    # n01's DMs at 56..63 every sample (pre-existing input-row loss), others 64.
    clk = Clock(T0)
    store = FakeStore(_fleet(clk), clk,
                      dm_fn=lambda sid, d, i: (56 + (d + i) % 8) if sid == 1 else 64)
    r = _run(store, clk)
    assert r["verdict"] == "warn", r["summary"]
    assert r["streams"]["short_search_nodes"] == [1]
    assert r["streams"]["corr_side_loss"] is False
    assert "n01 only" in r["summary"]


def test_silent_search_node_fails():
    clk = Clock(T0)
    store = FakeStore(_fleet(clk), clk, silent={13})
    r = _run(store, clk)
    assert r["verdict"] == "fail"
    assert r["streams"]["silent_search_nodes"] == [13]
    assert "n13" in r["summary"]


def test_capture_armed_for_another_seq_fails():
    clk = Clock(T0)
    docs = _fleet(clk, cap_state=lambda cn, p: (("WRITING", SEQ - 12345)
                                                 if (cn, p) == (5, 4012) else ("WRITING", SEQ)))
    r = _run(FakeStore(docs, clk), clk)
    assert r["verdict"] == "fail"
    assert [(b["node"], b["port"]) for b in r["captures"]["bad"]] == [("n05", 4012)]
    assert "not the current arm" in r["captures"]["bad"][0]["reason"]


def test_lifted_arm_seq_matches_modulo_wrap():
    clk = Clock(T0)
    docs = _fleet(clk, cap_state=lambda cn, p: ("WRITING", SEQ + (1 << 35)))
    r = _run(FakeStore(docs, clk), clk)
    assert r["verdict"] == "pass", r["summary"]


def test_stale_capture_mon_fails():
    clk = Clock(T0)
    docs = _fleet(clk)
    docs["/mon/corr_rt/22/capture/4011"]["last_update_utc_ns"] = int((T0 - 90) * 1e9)
    r = _run(FakeStore(docs, clk), clk)
    assert r["verdict"] == "fail"
    assert "stale" in r["captures"]["bad"][0]["reason"]


def test_capture_not_running_fails():
    clk = Clock(T0)
    docs = _fleet(clk)
    docs["/mon/corr_rt/7/capture/4012"] = {"arm_state": "UNAVAILABLE",
                                           "shm_status": "missing",
                                           "reason": "shm not present"}
    r = _run(FakeStore(docs, clk), clk)
    assert r["verdict"] == "fail"
    assert "capture not running" in r["captures"]["bad"][0]["reason"]


def test_retried_poke_is_a_warning_note():
    clk = Clock(T0)
    av = {10: {"seq": SEQ, "ok": True, "lanes": {
        "11223": {"confirmed": True, "sends": 2},
        "11224": {"confirmed": True, "sends": 1}}}}
    r = _run(FakeStore(_fleet(clk, arm_verify=av), clk), clk)
    assert r["verdict"] == "warn"
    assert "n10 ctl 11223: poke needed 2 sends" in r["summary"]


def test_arm_verify_from_an_older_arm_is_ignored():
    clk = Clock(T0)
    av = {10: {"seq": SEQ - 999, "ok": False, "lanes": {
        "11223": {"confirmed": False, "sends": 5}}}}
    r = _run(FakeStore(_fleet(clk, arm_verify=av), clk), clk)
    assert r["verdict"] == "pass", r["summary"]


def test_idle_when_fleet_stopped():
    clk = Clock(T0)
    docs = _fleet(clk)
    for cn in CORR_CN_IDS:
        docs[f"/mon/corr_rt/{cn}"]["state"] = "stopped"
    store = FakeStore(docs, clk)
    r = _run(store, clk)
    assert r["verdict"] == "idle"
    assert store.sample == -1                         # no search sampling


def test_idle_when_started_after_last_arm():
    clk = Clock(T0)
    docs = _fleet(clk, arm_age_s=600.0, uptime_s=120.0)
    r = _run(FakeStore(docs, clk), clk)
    assert r["verdict"] == "idle"
    assert "not armed since" in r["summary"]


def test_single_node_restarted_after_arm_is_checked():
    # Fleet started 300 s ago, armed 200 s ago; n14 alone restarted 60 s ago
    # and is waiting for a UTC_START that will not come again.
    clk = Clock(T0)
    docs = _fleet(clk, arm_age_s=200.0,
                  uptime_s=lambda cn: 60.0 if cn == 14 else 300.0,
                  cap_state=lambda cn, p: (("WAITING_FOR_ARM", 0) if cn == 14
                                           else ("WRITING", SEQ)))
    r = _run(FakeStore(docs, clk, dm_fn=lambda sid, d, i: 60), clk)
    assert r["verdict"] == "fail"
    assert {b["node"] for b in r["captures"]["bad"]} == {"n14"}


def test_samples_are_spaced_by_interval():
    clk = Clock(T0)
    store = FakeStore(_fleet(clk), clk)
    r = _run(store, clk, samples=4, interval_s=2.0)
    assert store.sample == 3
    assert r["elapsed_s"] == pytest.approx(6.0)
    assert all(d["n"] == 4 for d in r["streams"]["dms"])


# ---------------------------------------------------------------------------
# Flask route (skipped where Flask / the dashboard deps are missing, e.g. n03)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def app_module():
    pytest.importorskip("flask")
    with mock.patch("rfi_store.RFIPoller.start", return_value=None):
        import app  # noqa: F401
        yield app


def test_route_returns_verdict_json(app_module, monkeypatch):
    clk = Clock(T0)
    docs = _fleet(clk, cap_state=lambda cn, p: (("WAITING_FOR_ARM", 0) if cn == 10
                                                 else ("WRITING", SEQ)))
    store = FakeStore(docs, clk, dm_fn=lambda sid, d, i: 60)
    monkeypatch.setattr(app_module, "control_store", store)
    calls = {}
    real = arm_check.check_post_arm

    def spy(st, **kw):
        calls.update(kw)
        return real(st, now=clk.now, sleep=clk.sleep, **kw)

    monkeypatch.setattr(arm_check, "check_post_arm", spy)
    client = app_module.app.test_client()
    resp = client.get("/control/arm_check?samples=99&interval_s=0.01&settle_s=30")
    assert resp.status_code == 200
    j = resp.get_json()
    assert j["verdict"] == "fail"
    assert calls == {"samples": 10, "interval_s": 0.5, "settle_s": 30.0}
    assert store.puts == []


def test_route_reports_errors_as_json(app_module, monkeypatch):
    def boom(st, **kw):
        raise RuntimeError("etcd down")

    monkeypatch.setattr(arm_check, "check_post_arm", boom)
    j = app_module.app.test_client().get("/control/arm_check").get_json()
    assert j["ok"] is False and j["verdict"] == "error"
    assert "etcd down" in j["summary"]
