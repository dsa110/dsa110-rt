"""Repository-wide pytest configuration.

Registers the custom marks and turns on strict markers, so a mistyped mark
(e.g. ``x2_gpus``) is a collection ERROR instead of a mark that ``-m
x2_gpu`` / ``-m 'not x2_gpu'`` silently ignores. Lives here (not in
pyproject.toml) because the node test harness overlays ``tests/`` onto
the node's checkout but not ``pyproject.toml``.

Also keeps every test off the PRODUCTION fired-injection log (see
``_isolated_fired_injection_log``).
"""

import pytest

MARKS = {
    "x2_gpu": "needs a GPU; CP/G0 checkpoint runs only (tools/x2/node_cpu_tests.sh -g)",
    "x2_bench": "timing benchmark; checkpoint runs only",
    "x2_ckpt": "checkpoint acceptance test (CP runner)",
    "slow": "long-running test",
}


def pytest_configure(config):
    for name, doc in MARKS.items():
        config.addinivalue_line("markers", f"{name}: {doc}")
    # strict markers, version-independent: an unknown mark's warning is an error
    config.addinivalue_line("filterwarnings", "error::pytest.PytestUnknownMarkWarning")


@pytest.fixture(autouse=True)
def _isolated_fired_injection_log(monkeypatch, tmp_path_factory):
    """Point ``$DSART_FIRED_INJECTION_LOG`` at a per-test temp file.

    Tests that arm an injection through the dashboard append to the
    durable fired-injection log, which defaults to the production file C3
    reads. Until 2026-12-05 they did: ``phase6_auto_t1`` (DM 500, phase
    centre) and ``cal_x`` records were written on every run, and C3's
    fired-log fallback matched real events against them (261204lwra).
    """
    log = tmp_path_factory.mktemp("fired_log") / "fired_injections.jsonl"
    monkeypatch.setenv("DSART_FIRED_INJECTION_LOG", str(log))
    return log
