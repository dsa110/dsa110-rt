"""HI zoom routine in the corr-node pipeline configs + the etcd helper's routine patch.

Pins: the `hizoom_writer` routine is identical in both repo yamls and in tools/ops/hizoom_etcd.py (the helper patches
the live keys structurally from that dict), is selected exactly once on every host, and dsart_rt builds the expected
pinned argv with CHGROUP substituted (6 on lxd110h10 / cn 10, where it does the work).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from dsart.services.dsart_rt import (  # noqa: E402
    PipelineConfig,
    RtOrchestrator,
    _SPL_DEFAULT_INTEGRATION_S,
    _SPL_DEFAULT_NFREQ_INT,
)

FILES = {
    "1x": _REPO / "configs" / "dsart_pipeline_rt.yaml",
    "2x": _REPO / "configs" / "opoints" / "2x" / "dsart_pipeline_rt.yaml",
}


def _tool():
    spec = importlib.util.spec_from_file_location("hizoom_etcd", _REPO / "tools" / "ops" / "hizoom_etcd.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module", params=sorted(FILES))
def raw(request):
    with FILES[request.param].open() as fh:
        return yaml.safe_load(fh)


def _orch(raw, host, cn):
    orch = RtOrchestrator.__new__(RtOrchestrator)
    orch.cn_id = cn
    orch.fqdn = host
    orch._spl = {"enabled": False, "integration_s": _SPL_DEFAULT_INTEGRATION_S,
                 "nfreq_int": _SPL_DEFAULT_NFREQ_INT}
    orch._config = PipelineConfig.from_dict(raw)
    return orch


def test_routine_matches_the_etcd_helper(raw):
    rs = [r for r in raw["routines"] if r["name"] == "hizoom_writer"]
    assert rs == [_tool().ROUTINE]
    assert raw["routines"][-1]["name"] == "hizoom_writer"        # appended: existing indices unchanged


@pytest.mark.parametrize("host,cn,chgroup", [("lxd110h10", 10, 6), ("lxd110h03", 3, 0)])
def test_argv_is_pinned_with_chgroup(raw, host, cn, chgroup):
    orch = _orch(raw, host, cn)
    sel = [r for r in orch._select_routines(orch._config.routines) if r.name == "hizoom_writer"]
    assert len(sel) == 1
    assert orch._build_argv(sel[0], 25.25) == ["taskset", "-c", "4,24", "python", "-u", "-m",
                                               "dsart.services.hizoom_writer", "--chgroup", str(chgroup),
                                               "--log-level", "INFO"]


def test_helper_patch_is_idempotent():
    t = _tool()
    doc = {"schema_version": 1, "buffers": [{"k": "dada"}], "routines": [{"name": "a"}, {"name": "b"}]}
    new, act = t.with_routine(doc)
    assert act == "append" and new["routines"][-1] == t.ROUTINE and new["routines"][:2] == doc["routines"]
    again, act2 = t.with_routine(new)
    assert act2 == "unchanged" and again == new
    stale = {**new, "routines": new["routines"][:2] + [dict(t.ROUTINE, args="old")]}
    fixed, act3 = t.with_routine(stale)
    assert act3 == "replace" and fixed == new
    back, act4 = t.without_routine(new)
    assert act4 == "remove" and back == doc
    assert t.parse_mode(None).startswith("disabled") and t.parse_mode(b"{bad").startswith("disabled")
    assert t.parse_mode(b'{"mode": "enabled"}') == "enabled"


def test_dsart_rt_reaps_an_immediate_rc0_exit_without_side_effects():
    """What the 15 non-n10 copies do: exit 0 at once. dsart_rt only logs it and drops it from the routines dict;
    its state (and so the dashboard's READY / PREPARING / PREPARED roll-up, which keys on corr_fast_ready) is
    untouched."""
    import subprocess
    import threading

    orch = RtOrchestrator.__new__(RtOrchestrator)
    orch._lock = threading.RLock()
    orch._state = "running"
    quick = subprocess.Popen([sys.executable, "-c", "pass"])
    slow = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        orch._children = {"hizoom_writer": quick, "corr_fast": slow}
        quick.wait(timeout=30)
        orch._reap_dead_children()
        assert list(orch._children) == ["corr_fast"] and orch._state == "running"
    finally:
        slow.kill()
        slow.wait()
