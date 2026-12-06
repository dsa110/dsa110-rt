"""gridkern/PLAN.md OPS wiring (CPU): the search half's owner-kernel / overlap / annulus
flags, their EngineConfig / DmInputs wiring in ``service.main``, the mon fields, and the
CLI op-point switch helper (``tools/x2/kbring_switch_opoint.py``) with fake etcd + systemd.

Defaults must be today's search exactly: nearest owner kernel (today's
``dm_inputs_from_value_map`` call), EngineConfig defaults, annulus off.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from dsart.x2.opoint import opoint_from_id
from dsart.x2.search import service as xs
from dsart.x2.search.owner_kernel import NEAREST, OwnerKernel

REPO = Path(__file__).resolve().parents[2]
FIX = REPO / "tests" / "fixtures" / "x2" / "dsa110_antpos.npz"
PROD = "2x-baselines-ns4-cint4"
GRID = "2x-gridded-ns4-cint4"
REQ = ["--opoint", PROD, "--plan-path", "/p.npz", "--search-node-id", "1", "--gpu-half", "0",
       "--shm-name", "/r", "--antpos-path", "/a", "--obs-dec-deg", "71.63"]


class _Parsed(BaseException):
    def __init__(self, ns):
        super().__init__("parsed")
        self.ns = ns


def _parse(argv, monkeypatch):
    """``service.main``'s own parser on ``argv``; stops right after parsing."""
    real = argparse.ArgumentParser.parse_args

    def fake(self, args=None, namespace=None):
        raise _Parsed(real(self, args, namespace))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", fake)
    try:
        xs.main(list(argv))
    except _Parsed as p:
        return p.ns
    finally:
        monkeypatch.setattr(argparse.ArgumentParser, "parse_args", real)
    raise AssertionError("main never parsed")


# ------------------------------------------------------------------ CLI


def test_defaults_are_todays_search(monkeypatch):
    from dsart.x2.search.engine import EngineConfig
    ns = _parse(REQ, monkeypatch)
    assert xs.owner_kernel_from_args(ns) is NEAREST
    assert ns.annulus == "off" and ns.annulus_dir == xs.DEFAULT_ANNULUS_DIR
    for f in ("fetch_threads", "fetch_chunks", "prefetch_next", "dm_order", "layer1_device",
              "stream_poll_ms", "stream_max_sleep_ms", "gil_switch_ms",
              "annulus_n1", "annulus_r_px"):
        assert getattr(ns, f) is None, f                 # unset: the dataclass default stands
    assert xs.engine_config_from_args(ns) == EngineConfig()
    assert (EngineConfig().stream_poll_ms, EngineConfig().stream_max_sleep_ms) == (1.0, 4.0)


def test_ring_copy_c_halves(monkeypatch):
    """RESULTS §6.6: one env on both halves selects which GPU halves copy the ring with
    rx4_pread_copy; unset = all of them, empty = none."""
    f = xs.ring_copy_c_requested
    monkeypatch.delenv(xs.RING_C_ENV, raising=False)
    assert f(0) and f(1)
    for raw, want in (("0", (True, False)), ("1", (False, True)), ("0,1", (True, True)),
                      ("all", (True, True)), (" ALL ", (True, True)), ("", (False, False))):
        assert (f(0, raw), f(1, raw)) == want, raw
        monkeypatch.setenv(xs.RING_C_ENV, raw)
        assert (f(0), f(1)) == want, raw


def test_gil_and_stream_poll_flags(monkeypatch):
    """RESULTS §6.3: the copy threads' numpy under the GIL stalls the cycle thread; the
    poll cadence and the switch interval are per-host knobs (hostargs)."""
    ns = _parse(REQ + ["--stream-poll-ms", "4", "--stream-max-sleep-ms", "16",
                       "--gil-switch-ms", "0.5"], monkeypatch)
    cfg = xs.engine_config_from_args(ns)
    assert (cfg.stream_poll_ms, cfg.stream_max_sleep_ms) == (4.0, 16.0)
    assert ns.gil_switch_ms == 0.5                       # applied by main, not EngineConfig


def test_flags_fill_engine_config(monkeypatch):
    ns = _parse(REQ + ["--owner-kernel", "kb", "--owner-kernel-support", "1.75",
                       "--owner-kernel-beta", "2.7,3.1", "--fetch-threads", "8",
                       "--fetch-chunks", "4", "--prefetch-next", "--dm-order", "ready",
                       "--layer1-device", "--annulus", "shadow", "--annulus-n1", "1024",
                       "--annulus-r-px", "200.5", "--annulus-dir", "/tmp/ann"], monkeypatch)
    ok = xs.owner_kernel_from_args(ns)
    assert ok == OwnerKernel("kb", 1.75, 1.75, 2.7, 3.1)
    assert ok.label() == "kb1.75x1.75b2.7,3.1"
    cfg = xs.engine_config_from_args(ns, backend="gpu", k1_impl="staged")
    assert (cfg.fetch_threads, cfg.fetch_chunks, cfg.prefetch_next, cfg.dm_order,
            cfg.layer1_device) == (8, 4, True, "ready", True)
    assert (cfg.annulus_mode, cfg.annulus_n1, cfg.annulus_r_px) == ("shadow", 1024, 200.5)
    assert (cfg.backend, cfg.k1_impl) == ("gpu", "staged")
    # the explicit "today" spelling the config set carries
    ns = _parse(REQ + ["--owner-kernel", "nearest", "--owner-kernel-support", "1.5,1.5",
                       "--owner-kernel-beta", "auto", "--fetch-threads", "3",
                       "--fetch-chunks", "1", "--no-prefetch-next", "--dm-order", "tier",
                       "--no-layer1-device", "--annulus", "off", "--annulus-n1", "2048",
                       "--annulus-r-px", "auto"], monkeypatch)
    from dsart.x2.search.engine import EngineConfig
    assert xs.owner_kernel_from_args(ns) is NEAREST
    assert xs.engine_config_from_args(ns) == EngineConfig()
    # main passes the effective annulus mode explicitly
    assert xs.engine_config_from_args(ns, annulus_mode="shadow").annulus_mode == "shadow"


@pytest.mark.parametrize("bad", [["--fetch-chunks", "0"], ["--fetch-threads", "x"],
                                 ["--annulus-r-px", "-3"], ["--owner-kernel", "gauss"],
                                 ["--dm-order", "random"], ["--annulus", "on"],
                                 ["--gil-switch-ms", "0"], ["--stream-poll-ms", "-1"],
                                 ["--stream-max-sleep-ms", "nan"]])
def test_bad_flags_exit_2(bad, monkeypatch):
    with pytest.raises(SystemExit) as e:
        _parse(REQ + bad, monkeypatch)
    assert e.value.code == 2


def test_bad_owner_kernel_values_are_refused(monkeypatch):
    for extra in (["--owner-kernel-support", "5,1.5"], ["--owner-kernel-beta", "x"]):
        ns = _parse(REQ + ["--owner-kernel", "kb"] + extra, monkeypatch)
        with pytest.raises(ValueError):
            xs.owner_kernel_from_args(ns)


def test_effective_kbring_falls_back_on_a_gridded_opoint():
    kb = OwnerKernel("kb", 1.75, 1.75)
    ok, mode, notes = xs.effective_kbring(opoint_from_id(GRID), kb, "shadow")
    assert ok is NEAREST and mode == "off" and len(notes) == 2
    assert any("--owner-kernel" in n for n in notes) and any("--annulus" in n for n in notes)
    ok, mode, notes = xs.effective_kbring(opoint_from_id(PROD), kb, "emit")
    assert ok is kb and mode == "emit" and notes == []


def test_search_compute_passes_the_new_flags_through(monkeypatch):
    import dsart.services.search_compute as sc
    seen = {}
    monkeypatch.setattr(xs, "main", lambda argv: seen.setdefault("argv", argv) and 0)
    extra = ["--owner-kernel", "kb", "--prefetch-next", "--annulus", "shadow"]
    sc.main(["--opoint", PROD] + extra)
    assert seen["argv"] == ["--opoint", PROD] + extra


# --------------------------------------------------------------- DmInputs


@pytest.fixture(scope="module")
def vm_prod():
    from dsart.x2 import prod_inputs as pi
    op = opoint_from_id(PROD)
    return op, pi.value_map_for(op, FIX, 71.63)


def test_build_dm_inputs_nearest_is_todays_call(vm_prod):
    from dsart.x2.search.valuemap import dm_inputs_from_value_map
    op, vm = vm_prod
    a = xs.build_dm_inputs(vm, op, NEAREST)
    b = dm_inputs_from_value_map(vm, s_main=0.3534, s_heavy=0.0547, bits_main=op.bits_main)
    assert xs.decode_steps(op) == (0.3534, 0.0547)
    for f in ("cell_u", "cell_w", "cell_ptr", "ent_stream", "ent_value", "ent_conj"):
        assert np.array_equal(getattr(a.csr, f), getattr(b.csr, f)), f
    assert a.csr.pattern_id == b.csr.pattern_id and a.csr.ent_weight is None
    assert np.array_equal(a.c_v, b.c_v) and np.array_equal(a.w_v, b.w_v)
    assert a.pattern_id == b.pattern_id and a.offset == b.offset and a.annulus is None


def test_build_dm_inputs_kb_needs_map_support(monkeypatch, vm_prod):
    import dsart.x2.search.valuemap as vmod
    op, vm = vm_prod
    kb = OwnerKernel("kb", 1.5, 1.5)
    monkeypatch.setattr(vmod, "dm_inputs_from_value_map",
                        lambda vmap, *, s_main=1.0, s_heavy=1.0, bits_main=8: "old")
    with pytest.raises(RuntimeError, match="K1-MAP"):
        xs.build_dm_inputs(vm, op, kb)
    seen = {}

    def new(vmap, *, s_main=1.0, s_heavy=1.0, bits_main=8, owner_kernel=None):
        seen.update(ok=owner_kernel, s=(s_main, s_heavy, bits_main))
        return "kb-inputs"
    monkeypatch.setattr(vmod, "dm_inputs_from_value_map", new)
    assert xs.build_dm_inputs(vm, op, kb) == "kb-inputs"
    assert seen == dict(ok=kb, s=(0.3534, 0.0547, 8))
    assert xs.build_dm_inputs(vm, op, NEAREST) == "kb-inputs" and seen["ok"] is None
    with pytest.raises(RuntimeError, match="baselines"):
        xs.build_dm_inputs(vm, opoint_from_id(GRID), kb)


# ---------------------------------------------------------------- annulus


def _fake_annulus(monkeypatch, **attrs):
    mod = types.ModuleType("dsart.x2.search.annulus")
    for k, v in attrs.items():
        setattr(mod, k, v)
    monkeypatch.setitem(sys.modules, "dsart.x2.search.annulus", mod)
    import dsart.x2.search as pkg
    monkeypatch.setattr(pkg, "annulus", mod, raising=False)
    return mod


def test_build_annulus_inputs(monkeypatch):
    op, opg = opoint_from_id(PROD), opoint_from_id(GRID)
    assert xs.build_annulus_inputs("vm", "inp", op, mode="off") == (None, "")
    ann, why = xs.build_annulus_inputs("vm", "inp", opg, mode="shadow")
    assert ann is None and "baselines" in why
    monkeypatch.setitem(sys.modules, "dsart.x2.search.annulus", None)   # import fails
    ann, why = xs.build_annulus_inputs("vm", "inp", op, mode="shadow")
    assert ann is None and "not in this build" in why
    _fake_annulus(monkeypatch)                                          # no builder
    ann, why = xs.build_annulus_inputs("vm", "inp", op, mode="shadow")
    assert ann is None and "AnnulusInputs.from_value_map" in why
    seen = {}

    class AnnulusInputs:
        @classmethod
        def from_value_map(cls, vmap, *, dm_inputs=None, n1=2048):
            seen.update(vmap=vmap, dm_inputs=dm_inputs, n1=n1)
            return "ANN"
    _fake_annulus(monkeypatch, AnnulusInputs=AnnulusInputs)
    ann, why = xs.build_annulus_inputs("vm", "inp", op, mode="shadow", n1=1024, r_px=None,
                                       out_dir="/tmp/x")            # out_dir not accepted
    assert (ann, why) == ("ANN", "") and seen == dict(vmap="vm", dm_inputs="inp", n1=1024)

    def boom(vmap, **kw):
        seen["kw"] = kw
        raise ValueError("bad map")
    _fake_annulus(monkeypatch, build_annulus_inputs=boom)
    ann, why = xs.build_annulus_inputs("vm", "inp", op, mode="emit", out_dir="/d")
    assert ann is None and "set-up failed" in why and "bad map" in why
    assert seen["kw"] == dict(dm_inputs="inp", out_dir="/d")       # **kw takes all non-None


# ------------------------------------------------------------- main wiring


class _Stop(BaseException):
    pass


@pytest.fixture
def wired(monkeypatch):
    """``service.main`` up to the OwnerEngine constructor, with the heavy pieces faked:
    returns ``(run(argv) -> captured, calls)``."""
    from dsart.x2 import prod_inputs
    from dsart.x2.search import engine, geometry, ring
    from dsart.x2.search.engine import DmInputs

    calls = {}
    inp0 = DmInputs(fmt=None, csr=NS(pattern_id="abc", owner_id=None), c_v=np.zeros((1, 1)))
    monkeypatch.setattr(prod_inputs, "load_plan", lambda path, op, pid: "PLAN")
    monkeypatch.setattr(geometry, "owner_plan_from_tiered",
                        lambda plan, half: NS(dms=[NS(d=0), NS(d=5)], half=half))
    monkeypatch.setattr(xs, "_value_map_for", lambda op, path, dec: "VM")

    def bdi(vm, op, ok):
        calls["build_dm_inputs"] = (vm, op.opoint_id, ok)
        return inp0
    monkeypatch.setattr(xs, "build_dm_inputs", bdi)

    def bai(vm, inp, op, **kw):
        calls["build_annulus_inputs"] = kw
        return calls.get("annulus_result", ("ANN", ""))
    monkeypatch.setattr(xs, "build_annulus_inputs", bai)

    class Ring:
        @classmethod
        def open(cls, *a, **k):
            return cls()

        def validate(self, oplan, inputs, vmap=None):
            calls["validated"] = True
    monkeypatch.setattr(ring, "RingV4Source", Ring)
    monkeypatch.setattr(xs, "prime_engine", lambda oplan, inputs, cfg, cycles=2:
                        calls.setdefault("prime_cfg", cfg))

    def eng(oplan, inputs, ring_, cfg):
        calls.update(cfg=cfg, inputs=inputs)
        raise _Stop()
    monkeypatch.setattr(engine, "OwnerEngine", eng)

    def run(argv):
        try:
            rc = xs.main(list(argv))
        except _Stop:
            return calls
        calls["rc"] = rc
        return calls
    return run, calls


def test_main_defaults_build_todays_engine(wired):
    from dsart.x2.search.engine import EngineConfig
    run, _ = wired
    c = run(REQ)
    assert c["build_dm_inputs"] == ("VM", PROD, NEAREST)
    assert "build_annulus_inputs" not in c and c["validated"]
    want = EngineConfig(backend="gpu", fft_mode="fused", families=("b3x",), wait_timeout_s=10.0,
                        k3b_impl="reg", k1_impl="staged")
    assert c["cfg"] == want and c["prime_cfg"] == want
    assert all(v.annulus is None for v in c["inputs"].values())


def test_main_kb_overlap_annulus(wired):
    run, _ = wired
    c = run(REQ + ["--owner-kernel", "kb", "--owner-kernel-support", "1.75,1.75",
                   "--fetch-chunks", "4", "--prefetch-next", "--dm-order", "ready",
                   "--annulus", "shadow", "--annulus-dir", "/tmp/annx"])
    assert c["build_dm_inputs"][2] == OwnerKernel("kb", 1.75, 1.75)
    assert c["build_annulus_inputs"] == dict(mode="shadow", n1=2048, r_px=None,
                                             out_dir="/tmp/annx")
    cfg = c["cfg"]
    assert (cfg.fetch_chunks, cfg.prefetch_next, cfg.dm_order, cfg.annulus_mode) == \
        (4, True, "ready", "shadow")
    assert {d: v.annulus for d, v in c["inputs"].items()} == {0: "ANN", 5: "ANN"}


def test_main_annulus_failure_runs_the_box_search(wired):
    run, calls = wired
    calls["annulus_result"] = (None, "no builder")
    c = run(REQ + ["--annulus", "emit"])
    assert c["cfg"].annulus_mode == "off" and c["prime_cfg"].annulus_mode == "off"
    assert all(v.annulus is None for v in c["inputs"].values())


def test_main_gridded_rollback_ignores_kb_and_annulus(wired, monkeypatch):
    run, calls = wired
    real = xs.engine_config_from_args

    def spy(a, **base):
        calls["args"] = a
        return real(a, **base)
    monkeypatch.setattr(xs, "engine_config_from_args", spy)
    argv = list(REQ)
    argv[argv.index(PROD)] = GRID
    c = run(argv + ["--owner-kernel", "kb", "--annulus", "shadow"])
    assert c["build_dm_inputs"] == ("VM", GRID, NEAREST)
    assert "build_annulus_inputs" not in c and c["cfg"].annulus_mode == "off"
    # the psr tap reads a.owner_kernel: it must get the EFFECTIVE kernel, not the request
    assert c["args"].owner_kernel == NEAREST and c["args"].owner_kernel_requested == "kb"


def test_main_refuses_kb_this_build_cannot_run(wired, monkeypatch):
    run, calls = wired

    def bdi(vm, op, ok):
        raise RuntimeError("no K1-MAP")
    monkeypatch.setattr(xs, "build_dm_inputs", bdi)
    c = run(REQ + ["--owner-kernel", "kb"])
    assert c["rc"] == 2 and "cfg" not in c


# -------------------------------------------------------------------- mon


def _svc():
    from dsart.x2.search.c1_cycle import C1CycleConfig, C1CyclePool
    from dsart.x2.search.codec import RowFormat
    from dsart.x2.search.engine import EngineConfig, OwnerEngine
    from dsart.x2.search.geometry import owner_plan_from_tiers
    from dsart.x2.search.ring import MemoryRing
    from dsart.x2.search.service import OwnerService
    from dsart.x2.search.synth import SyntheticSky, make_dm_inputs, random_value_cells

    N, V = 32, 20
    tiers = [dict(name="A", t_native=16, coarse=np.array([53.0]),
                  fine=np.array([50.0, 53.0, 56.0]), f2c=np.zeros(3, int)),
             dict(name="B", t_native=32, coarse=np.array([103.0]),
                  fine=np.array([100.0, 106.0]), f2c=np.zeros(2, int))]
    plan = owner_plan_from_tiers(tiers, half=0, n_sub=1, csf=2, n_halves=1)
    fmt = RowFormat("frame2", n_values=V, n_heavy=2, bits=4)
    cells = {s.d: random_value_cells(16, V, N, radius=6, seed=s.d + 9, n_unused=2)
             for s in plan.dms}
    inputs = {s.d: make_dm_inputs(cells[s.d], n_grid=N, fmt=fmt, step_main=0.3534,
                                  step_heavy=0.1) for s in plan.dms}
    ring = MemoryRing({s.d: fmt for s in plan.dms}, 16, t_buf=4096)
    sky = SyntheticSky(plan=plan, cells=cells, formats={s.d: fmt for s in plan.dms}, n_grid=N)
    for s in plan.dms:
        sky.fill(ring, s, 0, 4 * s.hop)
    eng = OwnerEngine(plan, inputs, ring, EngineConfig(n_grid=N, families=("b",), widths=(1, 2),
                                                       fft_mode="pruned", n_tap_pixels=32,
                                                       layer2_n_burnin=0, fetch_chunks=2))
    return OwnerService(eng, search_node_id=2, gpu_half=0,
                        c1_pool=C1CyclePool(C1CycleConfig()), emit=lambda *a: None,
                        geom=dict(n_grid=N, cell_l_rad=2e-4, cell_m_rad=2e-4))


def test_mon_payload_gridkern_fields():
    svc = _svc()
    svc.step(timeout_s=1.0)
    comp = xs.mon_payloads(svc, opoint=PROD)["/mon/search_rt/2/compute/0"]
    for f in ("gpu_duty", "cycle_ms_p50", "cycle_ms_p99", "host_ms_p99", "pattern_id",
              "lag_recovery_seeks_total"):
        assert f in comp                                  # existing keys kept
    for f, _c in xs.C1_WIDTH_ANNULUS_MON:                 # C1 width cap + annulus path, flat
        assert isinstance(comp[f], int)
    assert comp["owner_kernel"] == "nearest"
    csr = next(iter(svc.eng.states.values())).inp.csr
    assert comp["owner_id"] == csr.pattern_id             # nearest: the CSR's own id
    # the settings; OVL's eng.overlap_status() adds its telemetry keys (counters, phase p50/p99)
    want = dict(fetch_threads=3, fetch_chunks=2, prefetch_next=False, dm_order="tier",
                layer1_device=False)
    assert {k: comp["overlap"].get(k) for k in want} == want
    assert comp["annulus"] == {"mode": "off"}
    # the service's attributes + the engine's status calls (OVL / ANN), failures contained
    svc.owner_kernel = OwnerKernel("kb", 1.5, 1.5)
    svc.annulus_requested, svc.annulus_error = "shadow", "no builder"
    svc.eng.overlap_status = lambda: {"prefetch_hit_frac": 0.9, "copy_gbps": 7.5}
    svc.eng.annulus_status = lambda: 1 / 0
    comp = xs.mon_payloads(svc, opoint=PROD)["/mon/search_rt/2/compute/0"]
    assert comp["owner_kernel"] == "kb1.5x1.5b2.35,2.35"
    assert comp["overlap"]["prefetch_hit_frac"] == 0.9 and comp["overlap"]["fetch_chunks"] == 2
    assert comp["annulus"]["mode"] == "off" and comp["annulus"]["requested"] == "shadow"
    assert comp["annulus"]["error"].startswith("annulus_status: ZeroDivisionError")
    import json
    json.dumps(comp, allow_nan=False)                     # etcd put_dict encodes it


# ------------------------------------------------------- switch helper (CLI)


def _load_helper():
    spec = importlib.util.spec_from_file_location("kbring_switch_opoint",
                                                  REPO / "tools" / "x2" / "kbring_switch_opoint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def helper_env(tmp_path_factory):
    """A FakeKV with the production + rollback sets rendered from the repo configs and an
    ns4 plan, live = the rollback (gridded) op-point."""
    import yaml

    from dsart.x2 import opoint_runtime as opr
    from dsart.x2.plan import build_tiered_plan_for_opoint
    d = tmp_path_factory.mktemp("kbsw")
    plan = build_tiered_plan_for_opoint(opoint_from_id(PROD))
    plan_path = d / "plan_ns4.npz"
    plan.to_npz(plan_path)
    sets = {sel: opr.render_repo_set(sel, REPO / "configs", plan=plan, plan_path=str(plan_path))
            for sel in (PROD, GRID)}
    assert yaml is not None
    return dict(plan=plan, plan_path=plan_path, sets=sets)


class FakeKV:
    """etcd stand-in with the ControlStore surface the switch uses (as test_opoint_switch)."""

    def __init__(self, kv):
        import copy
        self._copy = copy.deepcopy
        self.kv = copy.deepcopy(kv)
        self.ops = []

    def get_dict(self, key):
        return self._copy(self.kv.get(key))

    def put_dict(self, key, value):
        self.ops.append(("put", key))
        self.kv[key] = self._copy(value)

    def delete(self, key):
        self.ops.append(("del", key))
        self.kv.pop(key, None)

    def get_prefix_dicts(self, prefix):
        return {k: self._copy(v) for k, v in self.kv.items() if k.startswith(prefix)}

    def apply_atomic(self, puts, deletes=()):
        for k, v in puts:
            self.put_dict(k, v)
        for k in deletes:
            self.delete(k)
        return "txn"


class FakeSystemd:
    UNITS = ("dsart_c2.service", "dsart_c3.service", "dsart_inject_bot.service",
             "hiplot_c1.service", "hiplot_c2.service")

    def __init__(self):
        self.calls = []
        self.pid = {u: 100 + i for i, u in enumerate(self.UNITS)}
        self.next_pid = 1000

    def available(self):
        return {"ok": True, "err": ""}

    def environment(self, unit):
        return "Environment=PYTHONHASHSEED=0"

    def stop(self, unit):
        self.calls.append(("stop", unit))
        self.pid[unit] = 0
        return {"unit": unit, "ok": True, "err": ""}

    def restart(self, unit):
        self.calls.append(("restart", unit))
        self.next_pid += 1
        self.pid[unit] = self.next_pid
        return {"unit": unit, "ok": True, "err": ""}

    def show(self, unit):
        if not self.pid.get(unit):
            return {"ActiveState": "inactive", "SubState": "dead", "MainPID": "0",
                    "NRestarts": "0"}
        return {"ActiveState": "active", "SubState": "running", "MainPID": str(self.pid[unit]),
                "NRestarts": "0"}


def _helper_kv(env, *, with_prod=True):
    from dsart.x2 import opoint_runtime as opr
    kv = {}
    for sel, s in env["sets"].items():
        if sel == PROD and not with_prod:
            continue
        for inst in opr.INSTANCES:
            kv[opr.set_key(sel, inst)] = s[inst]
        kv[opr.meta_key(sel)] = {"pushed_utc": "t", "git_sha": "abc"}
    for inst in opr.INSTANCES:
        kv[opr.LIVE_KEYS[inst]] = env["sets"][GRID][inst]
    kv[opr.ACTIVE_KEY] = opr.make_active_record(
        GRID, plan_id=env["sets"][GRID]["search_rt"]["plan_id"], plan_path=str(env["plan_path"]))
    kv["/cnf/inject/snr_calibration/dm0500@w0016"] = {"k": 77.0}
    return FakeKV(kv)


def _helper_sd():
    return FakeSystemd()


def _ready(_s):
    return {"state": "ready", "label": "READY", "detail": "stopped", "counts": {}}


def test_helper_dry_run_writes_nothing_and_restarts_nothing(helper_env):
    from dsart.x2 import opoint_runtime as opr
    h = _load_helper()
    kv, sd = _helper_kv(helper_env), _helper_sd()
    before = dict(kv.kv)
    lines = []
    rc = h.run(PROD, write=False, store=kv, systemd=sd, configs_dir=REPO / "configs",
               compute_state=_ready, out=lines.append)
    text = "\n".join(lines)
    assert rc == 0, text
    assert kv.ops == [] and kv.kv == before               # nothing written, not even audits
    assert sd.calls == []                                 # no unit stopped or restarted
    assert "WOULD SWITCH 2x-gridded-ns4-cint4 -> 2x-baselines-ns4-cint4" in text
    for key in ("/cnf/pipeline_rt", "/cnf/search_rt", opr.ACTIVE_KEY,
                "/cnf/opoints/_previous/search_rt"):
        assert f"put {key}" in text
    assert "restart dsart_c2.service" in text and "stop dsart_inject_bot.service" in text
    assert "'parked': 0, 'restored': 0" in text           # same K family: K untouched
    assert "control/start" in text


def test_helper_dry_run_refuses_an_unpushed_set_and_assume_pushed_rehearses(helper_env):
    h = _load_helper()
    kv, sd = _helper_kv(helper_env, with_prod=False), _helper_sd()
    lines = []
    rc = h.run(PROD, write=False, store=kv, systemd=sd, configs_dir=REPO / "configs",
               compute_state=_ready, out=lines.append)
    assert rc == 1 and "push_dsart_to_etcd.py --opoint" in "\n".join(lines)
    lines = []
    rc = h.run(PROD, write=False, store=kv, systemd=sd, configs_dir=REPO / "configs",
               compute_state=_ready, assume_pushed_plan=str(helper_env["plan_path"]),
               out=lines.append)
    assert rc == 0, "\n".join(lines)
    assert kv.ops == [] and sd.calls == []
    assert h.run(PROD, write=True, store=kv, systemd=sd, assume_pushed_plan="x",
                 out=lines.append) == 2


def test_helper_write_switches_and_back(helper_env):
    from dsart.x2 import opoint_runtime as opr
    h = _load_helper()
    kv, sd = _helper_kv(helper_env), _helper_sd()
    k_before = kv.get_prefix_dicts(opr.K_PREFIX)
    lines = []
    rc = h.run(PROD, write=True, store=kv, systemd=sd, configs_dir=REPO / "configs",
               compute_state=_ready, settle_s=0.0, health_timeout_s=5.0, out=lines.append)
    assert rc == 0, "\n".join(lines)
    assert opr.parse_active_record(kv.kv[opr.ACTIVE_KEY]) == PROD
    for inst in opr.INSTANCES:
        assert kv.kv[opr.LIVE_KEYS[inst]] == helper_env["sets"][PROD][inst]
        assert kv.kv[opr.backup_key(inst)] == helper_env["sets"][GRID][inst]
    assert kv.get_prefix_dicts(opr.K_PREFIX) == k_before
    assert [u for c, u in sd.calls if c == "restart"][0] == "dsart_c2.service"
    rc = h.run(GRID, write=True, store=kv, systemd=_helper_sd(), configs_dir=REPO / "configs",
               compute_state=_ready, settle_s=0.0, health_timeout_s=5.0, out=lines.append)
    assert rc == 0 and opr.parse_active_record(kv.kv[opr.ACTIVE_KEY]) == GRID


def test_overlay_store_semantics():
    h = _load_helper()

    class Base:
        def get_dict(self, k):
            return {"a": {"v": 1}, "b": {"v": 2}}.get(k)

        def get_prefix_dicts(self, p):
            return {k: v for k, v in {"/x/a": 1, "/x/b": 2}.items() if k.startswith(p)}
    o = h.OverlayStore(Base())
    o.put_dict("a", {"v": 9})
    o.delete("b")
    assert o.get_dict("a") == {"v": 9} and o.get_dict("b") is None
    o.apply_atomic([("/x/c", 3)], ["/x/a"])
    assert o.get_prefix_dicts("/x/") == {"/x/b": 2, "/x/c": 3}
    with pytest.raises(ValueError):
        o.put_dict("n", {"v": float("nan")})
    assert dataclasses.is_dataclass(OwnerKernel)
