"""GC pause telemetry + optional freeze for the x2 search half (dsart.x2.search.gcmon)."""
from __future__ import annotations

import gc

from dsart.x2.search.gcmon import GcMon, freeze_requested


def test_freeze_requested_parses_the_half_list():
    assert not freeze_requested(0, env="")
    assert not freeze_requested(0, env="1")
    assert freeze_requested(1, env="1")
    assert freeze_requested(0, env="0, 1") and freeze_requested(1, env="0,1")
    assert freeze_requested(0, env="all") and freeze_requested(1, env="ALL")


def test_collections_are_timed_per_generation_and_status_is_json_ready():
    m = GcMon().install()
    try:
        before = list(m.n)
        gc.collect(2)
        gc.collect(0)
        s = m.status()
    finally:
        m.uninstall()
    assert m.n[2] >= before[2] + 1 and m.n[0] >= before[0] + 1
    assert s["gen2_last_60s"]["n"] >= 1 and s["gen2_last_60s"]["ms_max"] > 0.0
    assert s["ms_total"][2] > 0.0 and len(s["count"]) == 3
    assert m._cb not in gc.callbacks                      # uninstall really detaches
    import json
    json.dumps(s)


def test_a_collection_inside_status_does_not_deadlock():
    """2026-12-05 n01 h1: a collection triggered by status()'s own allocations ran _cb on
    the same thread while status() held a non-reentrant lock -> the mon thread hung, and
    any later collection on any thread would have too. Force collections everywhere
    (threshold 1) while status() and other threads allocate."""
    import threading
    import time as _t
    m = GcMon().install()
    for i in range(1000):
        m.recent.append((_t.monotonic(), i % 3, 0.1))
    old = gc.get_threshold()
    done = []

    def mon():
        for _ in range(200):
            m.status()
        done.append("mon")

    def churn():
        for _ in range(20000):
            [object() for _ in range(5)]
        done.append("churn")

    ts = [threading.Thread(target=mon, daemon=True), threading.Thread(target=churn, daemon=True)]
    gc.set_threshold(1, 1, 1)
    try:
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=60)
    finally:
        gc.set_threshold(*old)
        m.uninstall()
    assert sorted(done) == ["churn", "mon"], done        # neither thread is stuck
    assert sum(m.n) > 0


def test_freeze_moves_the_heap_to_the_permanent_generation():
    m = GcMon()
    try:
        n = m.freeze()
        assert n > 0 and n == gc.get_freeze_count() and m.freeze_ms > 0.0
        assert m.status()["frozen"] == n
    finally:
        gc.unfreeze()
