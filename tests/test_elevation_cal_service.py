"""Elevation-calibration orchestrator against a fake etcd + fake dishes."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from dsart.elevation_cal import service as S


def _mjd() -> float:
    return time.time() / 86400.0 + 40587.0


class FakeEtcd:
    def __init__(self, kv: Dict[str, Any]):
        self.kv = kv

    def get(self, key: str):
        v = self.kv.get(key)
        return (json.dumps(v).encode() if v is not None else None), None

    def get_prefix(self, prefix: str):
        for k in sorted(self.kv):
            if k.startswith(prefix):
                yield json.dumps(self.kv[k]).encode(), None


class FakeStore:
    """etcd with dishes: a move settles at once; a cal write reads back."""

    def __init__(self, ants: List[int], el: float = 69.04):
        self.kv: Dict[str, Any] = {"/mon/array/dec": {"dec_deg": 16.2734}}
        self.puts: List[tuple] = []
        for a in ants:
            self.kv[f"/mon/ant/{a}"] = {"ant_num": a, "time": _mjd(), "ant_el": el, "ant_cmd_el": el,
                                        "drv_state": 2, "collim": -0.3}
            self.kv[f"/cal/ant/{a}"] = {"cal_table": [1.97, 2.53, 0.1, -0.3]}
        self.etcd = FakeEtcd(self.kv)
        self.lock = threading.Lock()

    def get_dict(self, key):
        with self.lock:
            v = self.kv.get(key)
            return json.loads(json.dumps(v)) if v is not None else None

    def put_dict(self, key, val):
        with self.lock:
            self.puts.append((key, json.loads(json.dumps(val))))
            self.kv[key] = val
            if key.startswith("/cmd/ant/"):
                m = self.kv[f"/mon/ant/{key.split('/')[-1]}"]
                m.update(ant_cmd_el=val["val"], ant_el=val["val"], drv_state=2, time=_mjd())
            elif key.startswith("/cal/ant/"):
                m = self.kv[f"/mon/ant/{key.split('/')[-1]}"]
                m.update(collim=val["cal_table"][3], time=_mjd())


ANTS = [1, 2, 3, 4, 5, 102, 104, 106]


def _svc(tmp_path: Path, store: FakeStore) -> S.ElevationCalService:
    cfg = S.ServiceConfig(base_dir=str(tmp_path), corr_dir=str(tmp_path / "corr"),
                          est_step_s=0.05, dwell_s=0.0, step_timeout_s=2, first_move_timeout_s=2,
                          return_timeout_s=2, readback_timeout_s=3, bp_minutes=0.01,
                          repoint_spacing_s=0.0)
    svc = S.ElevationCalService(store, cfg)
    svc.correlator_antennas = lambda: list(ANTS)
    return svc


def _plan(svc: S.ElevationCalService, mode="combine", dry=False) -> S.Plan:
    now = _mjd()
    refs = S.REF_PAIRS[svc.state["next_ref_pair"]]
    return S.Plan(run_id="2026-12-03_TEST_0000", mode=mode,
                  source={"name": "0318+164", "ra_deg": 49.74, "dec_deg": 16.48, "flux_jy": 7.8},
                  transit_mjd=now + 2 / 86400, source_el=69.34, observing_el=69.04, pt_dec=16.27,
                  refs=refs, direction=svc.state["next_direction"],
                  positions=[63.34, 69.34, 75.34], t_first_step_mjd=now + 1 / 86400,
                  t_bp0_mjd=now - 1 / 86400, t_bp1_mjd=now + 0.5 / 86400,
                  t_reset_mjd=(now if mode == "reset" else None),
                  moving=[a for a in ANTS if a not in refs], dry_run=dry, actor="test")


def _run(svc, plan, analyse_result, monkeypatch):
    from dsart.elevation_cal import analysis
    monkeypatch.setattr(analysis, "analyse", lambda **kw: analyse_result(kw))
    monkeypatch.setattr(svc, "_wait_for_data", lambda plan, sw: None)
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    svc.run = {"run_id": plan.run_id, "dir": str(Path(svc.cfg.base_dir) / "runs" / plan.run_id),
               "plan": plan.brief(), "plan_full": S.asdict(plan), "phases": [], "log": []}
    svc._execute(plan)


def _ok_result(new_collim=0.1, apply=True):
    def f(kw):
        tabs = {a: t[:3] + [new_collim] for a, t in kw["cal_tables"].items()}
        return {"summary": {"apply": apply, "hold_reason": "" if apply else "too many failures",
                            "n_measured_ok": 5, "n_failed": 0, "fail_frac": 0.0, "failed": {},
                            "delta_median": 0.12, "delta_mad_std": 0.05, "unusual_vs_neighbours": {}},
                "new_tables": tabs}
    return f


def test_combine_run_mutes_skips_slews_applies_and_alternates(tmp_path, monkeypatch):
    st = FakeStore(ANTS)
    svc = _svc(tmp_path, st)
    first_refs, first_dir = S.REF_PAIRS[svc.state["next_ref_pair"]], svc.state["next_direction"]
    plan = _plan(svc)
    _run(svc, plan, _ok_result(0.1), monkeypatch)
    keys = [k for k, _ in st.puts]
    mute = [v for k, v in st.puts if k == S.MUTE_KEY]
    assert mute[0]["until_unix"] > time.time() and mute[-1]["until_unix"] == 0.0
    assert st.kv[S.SKIP_KEY]["entries"][0]["calname"] == "0318+164"
    moved = {int(k.split("/")[-1]) for k in keys if k.startswith("/cmd/ant/")}
    assert set(first_refs) <= moved                       # re-pointed after the apply only
    slew_moves = [v["val"] for k, v in st.puts if k == f"/cmd/ant/{plan.moving[0]}"]
    assert slew_moves[:3] == plan.positions
    assert slew_moves[3:5] == [69.04, 69.04]            # return after the slew: twice
    assert all(st.kv[f"/cal/ant/{a}"]["cal_table"][3] == 0.1 for a in ANTS)
    # after the offsets are written every dish is re-pointed twice (stragglers)
    ref_moves = [v["val"] for k, v in st.puts if k == f"/cmd/ant/{first_refs[0]}"]
    assert ref_moves == [69.04, 69.04]
    assert slew_moves[5:] == [69.04, 69.04]
    assert svc.run == {} and svc.state["current"] is None
    assert svc.state["next_ref_pair"] != S.REF_PAIRS.index(first_refs)
    assert svc.state["next_direction"] != first_dir
    hist = [json.loads(l) for l in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert hist[-1]["state"] == "done" and hist[-1]["applied"]
    run = json.loads((tmp_path / "runs" / plan.run_id / "run.json").read_text())
    assert [p[0] for p in run["phases"]][:3] == ["scheduled", "bandpass", "slewing"]
    assert run["apply_readback"]["confirmed"] == len(ANTS)


def test_cancel_mid_slew_returns_dishes_and_unmutes(tmp_path, monkeypatch):
    st = FakeStore(ANTS)
    svc = _svc(tmp_path, st)
    plan = _plan(svc)
    orig = svc.wait_acquired
    calls = {"n": 0}

    def wait(ants, el, timeout_s, dry):
        calls["n"] += 1
        if calls["n"] == 2:
            svc._cancel.set()
        return orig(ants, el, timeout_s, dry)
    monkeypatch.setattr(svc, "wait_acquired", wait)
    monkeypatch.setattr(S.ElevationCalService, "repoint",
                        lambda self, plan, ants, repeats=1: (self.move(ants, plan.observing_el, False), 1.0)[1])
    _run(svc, plan, _ok_result(), monkeypatch)
    assert st.kv[S.MUTE_KEY]["until_unix"] == 0.0
    assert st.kv[f"/mon/ant/{plan.moving[0]}"]["ant_cmd_el"] == 69.04
    assert all(st.kv[f"/cal/ant/{a}"]["cal_table"][3] == -0.3 for a in ANTS)   # untouched
    hist = json.loads((tmp_path / "history.jsonl").read_text().splitlines()[-1])
    assert hist["state"] == "aborted"


def test_held_reset_run_restores_the_tables(tmp_path, monkeypatch):
    st = FakeStore(ANTS)
    svc = _svc(tmp_path, st)
    plan = _plan(svc, mode="reset")
    seen = {}

    def res(kw):
        seen["collim_used"] = dict(kw["collim_used"])
        seen["fallback"] = dict(kw["collim_fallback"])
        return _ok_result(0.5, apply=False)(kw)
    _run(svc, plan, res, monkeypatch)
    assert set(seen["collim_used"].values()) == {0.0}
    assert set(seen["fallback"].values()) == {-0.3}
    zeroed = [v for k, v in st.puts if k.startswith("/cal/ant/") and v["cal_table"][3] == 0.0]
    assert len(zeroed) == len(ANTS)
    assert all(st.kv[f"/cal/ant/{a}"]["cal_table"][3] == -0.3 for a in ANTS)   # reset undone
    after = json.loads((tmp_path / "runs" / plan.run_id / "cal_after.json").read_text())
    assert all(t[3] == 0.5 for t in after.values())                          # kept for apply_held
    assert json.loads((tmp_path / "history.jsonl").read_text().splitlines()[-1])["state"] == "held"


def test_restart_mid_slew_recovers_safely(tmp_path, monkeypatch):
    st = FakeStore(ANTS)
    svc = _svc(tmp_path, st)
    plan = _plan(svc)
    rdir = tmp_path / "runs" / plan.run_id
    rdir.mkdir(parents=True)
    (rdir / "run.json").write_text(json.dumps({"run_id": plan.run_id, "dir": str(rdir),
                                               "plan": plan.brief(), "plan_full": S.asdict(plan)}))
    svc.state["current"] = {"run_id": plan.run_id, "dir": str(rdir), "phase": "slewing"}
    st.put_dict(S.MUTE_KEY, {"until_unix": time.time() + 600})
    for a in plan.moving:
        st.put_dict(f"/cmd/ant/{a}", {"cmd": "move", "val": 66.0})
    svc2 = _svc(tmp_path, st)
    svc2.state = svc.state
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    svc2.recover()
    assert st.kv[S.MUTE_KEY]["until_unix"] == 0.0
    assert all(st.kv[f"/mon/ant/{a}"]["ant_cmd_el"] == 69.04 for a in plan.moving)
    assert svc2.state["current"] is None


def test_plan_centres_the_slew_on_transit(tmp_path, monkeypatch):
    st = FakeStore(ANTS)
    svc = _svc(tmp_path, st)
    from dsart.elevation_cal import calibrators as C
    t_tr = _mjd() + 1.0 / 24
    monkeypatch.setattr(C, "upcoming", lambda *a, **k: [C.Candidate(
        "0318+164", 49.74, 16.48, 7.81, "PPPP", t_tr, 69.342)])
    svc.cfg.est_step_s = 11.0
    p = svc.make_plan("combine", None, False, "t")
    n = len(p.positions) - 1
    assert n == 30 and p.positions[0] == pytest.approx(69.342 - 6.0, abs=1e-3)
    mid = p.t_first_step_mjd + n * 11.0 / 2 / 86400
    assert mid == pytest.approx(t_tr, abs=1e-6)
    assert p.t_bp1_mjd < p.t_first_step_mjd and p.t_bp0_mjd < p.t_bp1_mjd
    assert p.observing_el == pytest.approx(69.04)
    assert p.refs == [1, 102]                      # first run measures 104


def test_nan_statistics_still_publish(tmp_path):
    # a dry run (stationary dishes) has NaN statistics; strict-JSON etcd
    # rejected them and /mon/elcal froze at "analysing" (2026-12-03)
    class Strict(FakeStore):
        def put_dict(self, key, val):
            json.dumps(val, allow_nan=False)
            super().put_dict(key, val)
    st = Strict(ANTS)
    svc = _svc(tmp_path, st)
    svc.state["last"] = {"delta_median": float("nan"), "n": np.int64(3), "x": [np.float32("inf")]}
    svc.publish()
    assert st.kv[S.MON_KEY]["last"] == {"delta_median": None, "n": 3, "x": [None]}
