"""The ``xpol`` switch (cross-hand ``cada`` ring, Stokes V search) in the
corr-node pipeline configs: the 1x base file and the 2x op-point set that
production renders ``/cnf/pipeline_rt`` from.

Pins, through dsart_rt's own routine selection + argv building:

* the committed ``xpol.mode`` is one of the three STRINGS (a bare YAML
  ``off`` would be a boolean and match no corr_slow copy at all), with the
  cada buffer in ``buffers`` exactly when it is not ``disabled`` (live has
  been ``enabled`` since 2026-12-12 07:29 UTC; the repo mirrors live);
* exactly one ``corr_slow`` is selected for every mode x host x SPL state;
* ``disabled`` = today's corr_slow argv, nothing xpol-related anywhere;
* ``test`` adds the cada writer on lxd110h03 only; ``enabled`` everywhere;
* the cada buffer spec lives at ``xpol.buffer`` and is NOT in ``buffers``
  while disabled (dsart_rt creates every listed buffer unconditionally).
"""

from __future__ import annotations

import copy
import shlex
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
MODES = ("disabled", "test", "enabled")
HOSTS = {"lxd110h03": 3, "lxd110h04": 4}

#: corr_slow's argv before the xpol work (2026-12-12), byte for byte.
TODAY_CORR_SLOW_ARGS = (
    "-u -m dsart.services.corr_slow_compute --fada-key fada --bada-key bada "
    "--device cuda:0 --log-level INFO --ready-sentinel-path "
    "/tmp/dsart-corr-slow-CN.ready --chgroup CHGROUP --rfi-antpos-cal "
    "/home/ubuntu/proj/dsa110-shell/dsa110-xengine/utils/antennas.out "
    "--rfi-array-burst-mode flag"
)
XADA = "--xada-key cada --xada-fuse-sentinel /tmp/dsart-corr-slow-xpol-fused-CN"
XPOL_WORDS = ("xada", "cada", "xpol")


@pytest.fixture(scope="module", params=sorted(FILES))
def raw(request) -> dict:
    with FILES[request.param].open() as fh:
        return yaml.safe_load(fh)


def _with_mode(raw: dict, mode: str) -> dict:
    out = copy.deepcopy(raw)
    out["xpol"]["mode"] = mode
    out["buffers"] = [b for b in out["buffers"] if b["k"] != out["xpol"]["buffer"]["k"]]
    if mode != "disabled":
        out["buffers"].append(dict(out["xpol"]["buffer"]))
    return out


def _orch(raw: dict, host: str, *, spl: bool = False) -> RtOrchestrator:
    orch = RtOrchestrator.__new__(RtOrchestrator)
    orch.cn_id = HOSTS[host]
    orch.fqdn = host
    orch._spl = {"enabled": spl, "integration_s": _SPL_DEFAULT_INTEGRATION_S,
                 "nfreq_int": _SPL_DEFAULT_NFREQ_INT}
    orch._config = PipelineConfig.from_dict(raw)
    return orch


def _selected(raw: dict, host: str, *, spl: bool = False) -> dict[str, list[list[str]]]:
    orch = _orch(raw, host, spl=spl)
    out: dict[str, list[list[str]]] = {}
    for r in orch._select_routines(orch._config.routines):
        out.setdefault(r.name, []).append(orch._build_argv(r, 25.25))
    return out


def test_committed_mode_is_a_string_paired_with_the_buffer(raw):
    mode = raw["xpol"]["mode"]
    assert isinstance(mode, str) and mode in MODES
    keys = [b["k"] for b in raw["buffers"]]
    assert ("cada" in keys) == (mode != "disabled"), (mode, keys)
    if mode != "disabled":
        assert raw["buffers"][-1] == raw["xpol"]["buffer"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("host", sorted(HOSTS))
@pytest.mark.parametrize("spl", [False, True])
def test_exactly_one_corr_slow_and_at_most_one_xpol_reader(raw, mode, host, spl):
    sel = _selected(_with_mode(raw, mode), host, spl=spl)
    assert len(sel["corr_slow"]) == 1
    assert len(sel.get("meridian_fringestop_xpol", [])) == (mode != "disabled")
    assert all(len(v) == 1 for v in sel.values()), {k: len(v) for k, v in sel.items()}


def test_a_boolean_or_missing_mode_selects_no_corr_slow(raw):
    """Why the mode words are not off/on: documents the failure mode."""
    for bad in (False, True, None):
        r = copy.deepcopy(raw)
        r["xpol"]["mode"] = bad
        assert "corr_slow" not in _selected(r, "lxd110h03")
    r = copy.deepcopy(raw)
    del r["xpol"]
    assert "corr_slow" not in _selected(r, "lxd110h03")


@pytest.mark.parametrize("host", sorted(HOSTS))
def test_disabled_is_todays_pipeline(raw, host):
    sel = _selected(_with_mode(raw, "disabled"), host)
    cn = str(HOSTS[host])
    want = ["python"] + shlex.split(TODAY_CORR_SLOW_ARGS.replace("CN", cn).replace(
        "CHGROUP", str(HOSTS[host] - 3)))
    assert sel["corr_slow"] == [want]
    assert "meridian_fringestop_xpol" not in sel
    for name, argvs in sel.items():
        for argv in argvs:
            assert not any(w in tok for tok in argv for w in XPOL_WORDS), (name, argv)
    disabled = [r for r in raw["routines"] if r["name"] == "corr_slow"
                and r.get("when") == "xpol.mode == disabled"]
    assert len(disabled) == 1
    assert disabled[0]["args"] == TODAY_CORR_SLOW_ARGS
    assert not disabled[0].get("hostargs")
    assert disabled[0]["env"] == {"CUDA_VISIBLE_DEVICES": "0"}


def test_test_mode_adds_the_writer_on_h03_only(raw):
    r = _with_mode(raw, "test")
    base = _selected(_with_mode(raw, "disabled"), "lxd110h04")["corr_slow"][0]
    h04 = _selected(r, "lxd110h04")
    h03 = _selected(r, "lxd110h03")
    assert h04["corr_slow"] == [base]
    base03 = _selected(_with_mode(raw, "disabled"), "lxd110h03")["corr_slow"][0]
    assert h03["corr_slow"] == [base03 + shlex.split(XADA.replace("CN", "3"))]
    for sel in (h03, h04):
        reader = sel["meridian_fringestop_xpol"][0]
        assert reader[reader.index("--xpol-only-hosts") + 1] == "lxd110h03"


def test_enabled_mode_adds_the_writer_everywhere(raw):
    r = _with_mode(raw, "enabled")
    for host, cn in HOSTS.items():
        base = _selected(_with_mode(raw, "disabled"), host)["corr_slow"][0]
        sel = _selected(r, host)
        assert sel["corr_slow"] == [base + shlex.split(XADA.replace("CN", str(cn)))]
        assert "--xpol-only-hosts" not in sel["meridian_fringestop_xpol"][0]
    copies = {c.get("when"): c for c in raw["routines"] if c["name"] == "corr_slow"}
    assert copies["xpol.mode == enabled"]["args"] == TODAY_CORR_SLOW_ARGS + " " + XADA
    assert copies["xpol.mode == test"]["args"] == TODAY_CORR_SLOW_ARGS
    assert copies["xpol.mode == test"]["hostargs"] == {"lxd110h03": XADA}


@pytest.mark.parametrize("mode", ["test", "enabled"])
def test_xpol_reader_argv(raw, mode):
    reader = _selected(_with_mode(raw, mode), "lxd110h03")["meridian_fringestop_xpol"][0]
    writer = _selected(_with_mode(raw, mode), "lxd110h03")["corr_slow"][0]

    def val(argv, flag):
        return argv[argv.index(flag) + 1]

    assert reader[:3] == ["taskset", "-c", "2-3,22-23"]
    assert reader[3] == "/home/ubuntu/anaconda3/envs/casa38/bin/python"
    assert "--xpol" in reader and val(reader, "--xpol-key") == "cada"
    assert val(reader, "--working-dir") == val(reader, "--output-dir") == "/home/ubuntu/data/xpol"
    assert val(reader, "--xpol-fuse-sentinel") == val(writer, "--xada-fuse-sentinel") \
        == "/tmp/dsart-corr-slow-xpol-fused-3"
    assert val(reader, "--cn-id") == "3" and val(reader, "--pt-dec-deg") == "25.25"
    assert "--spl" not in reader and "--allow-regenerate" not in reader


def _cores(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def test_xpol_reader_cores_are_its_own_numa0_pair(raw):
    mine = _cores("2-3,22-23")
    assert mine <= set(range(0, 10)) | set(range(20, 30))       # h03 NUMA 0
    for r in raw["routines"]:
        if r["name"] == "meridian_fringestop_xpol" or r.get("cmd") != "taskset":
            continue
        toks = shlex.split(r["args"])
        assert not (_cores(toks[toks.index("-c") + 1]) & mine), r["name"]


def test_cada_buffer_spec_and_absence_while_disabled(raw):
    buf = raw["xpol"]["buffer"]
    keys = [b["k"] for b in _with_mode(raw, "disabled")["buffers"]]
    assert "cada" not in keys and buf["k"] == "cada"
    int(buf["k"], 16)                                         # psrdada keys are hex
    bada = next(b for b in raw["buffers"] if b["k"] == "bada")
    assert (buf["b"], buf["n"]) == (bada["b"], bada["n"])
    # NOT bound to NUMA 1 like bada: `-c` binds strictly and node 1 is full.
    assert buf["c"] == 0
    assert buf["b"] == 4656 * 384 * 2 * 8
    assert buf["r"] == 1
    low = {int(k, 16) & 0xFFFF for k in keys}
    assert int(buf["k"], 16) & 0xFFFF not in low               # shm/sem keys clear
    spec = PipelineConfig.from_dict(_with_mode(raw, "test")).buffers[-1]
    assert spec.dada_db_cmd() == ["dada_db", "-k", "cada", "-b", "28606464",
                                  "-n", "300", "-l", "-p"]


def test_1x_and_2x_xpol_parts_are_identical():
    docs = {k: yaml.safe_load(p.read_text()) for k, p in FILES.items()}

    def xpol_part(d):
        return (d["xpol"],
                [r for r in d["routines"] if r["name"] == "meridian_fringestop_xpol"
                 or (r["name"] == "corr_slow")])

    assert xpol_part(docs["1x"]) == xpol_part(docs["2x"])
