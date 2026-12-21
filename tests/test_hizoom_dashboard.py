"""Tests for the dsa_monitor HI zoom panel (2026-12-21).

* :mod:`hizoom_panel` state read/write against a fake DsaStore: missing
  key / bad JSON / unknown mode all read as disabled, the written
  ``/cnf/hizoom`` payload has exactly the spec's four fields, an audit
  row is written, and validation happens before any write.
* ``latest_spectrum.json`` loading: fresh, stale, missing, unreadable,
  unit handling, and the PNG renderer for each.
* The Flask routes (``/api/hizoom/status``, ``/control/hizoom``,
  ``/plot/hizoom_spectrum.png``, ``/arraysum``) with the app's
  ``control_store`` swapped for the fake, so nothing touches etcd.

Interface: scratch/hizoom/IMPLEMENTATION_SPEC.md.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any
from unittest import mock

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
DSA_MONITOR_DIR = os.path.normpath(os.path.join(
    HERE, "..", "tools", "dashboard", "dsa_monitor",
))
SRC_DIR = os.path.normpath(os.path.join(HERE, "..", "src"))
for _p in (SRC_DIR, DSA_MONITOR_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hizoom_panel as hz                                          # noqa: E402

NFINE = 1024
MJD_UNIX_EPOCH = 40587.0


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeDsaStore:
    """DsaStore stand-in: records puts, serves canned get_dict values.

    A canned value that is an Exception instance is raised instead.
    """

    def __init__(self, responses: dict[str, Any] | None = None) -> None:
        self.puts: list[tuple[str, dict[str, Any]]] = []
        self.put_raises: dict[str, Exception] = {}
        self._responses = dict(responses or {})

    def put_dict(self, key: str, payload: dict[str, Any]) -> None:
        if key in self.put_raises:
            raise self.put_raises[key]
        self.puts.append((key, json.loads(json.dumps(payload))))
        self._responses[key] = json.loads(json.dumps(payload))

    def get_dict(self, key: str) -> Any:
        v = self._responses.get(key)
        if isinstance(v, Exception):
            raise v
        return v

    def get_etcd(self):
        raise RuntimeError("no etcd in tests")


def _unix_to_mjd(t: float) -> float:
    return t / 86400.0 + MJD_UNIX_EPOCH


def make_spectrum_doc(
    *, data_unix: float, n: int = NFINE, peak: float = 0.30,
    v_peak_lsrk: float = 5.0, with_lsrk: bool = True, units: str | None = None,
    median_key: str = "median",
) -> dict[str, Any]:
    """A latest_spectrum.json as the h23 puller writes it (ratio units)."""
    # Stored order is descending sky frequency = ascending radio velocity.
    v_topo = np.linspace(-101.0, 105.0, n)
    v_lsrk = v_topo + 12.3
    line = peak * np.exp(-0.5 * ((v_lsrk - v_peak_lsrk) / 8.0) ** 2)
    med = 1.0 + line
    doc: dict[str, Any] = {
        median_key: med.tolist(),
        "p10": (med - 0.04).tolist(),
        "p25": (med - 0.015).tolist(),
        "p75": (med + 0.015).tolist(),
        "p90": (med + 0.04).tolist(),
        "v_topo_kms": v_topo.tolist(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(data_unix)),
        "mjd": _unix_to_mjd(data_unix),
        "dec_deg": 16.27,
        "glon": 51.77,
        "glat": -0.52,
        "n_inputs": 178,
        "file": "2026-12-21T06:00:00_sb06_hizoom.h5",
    }
    if with_lsrk:
        doc["v_lsrk_kms"] = v_lsrk.tolist()
    if units is not None:
        doc["units"] = units
    return doc


@pytest.fixture()
def spectrum_file(tmp_path):
    """Write a doc to a fresh tmp latest_spectrum.json; return its path."""
    def _write(doc: Any, *, raw: str | None = None) -> str:
        p = tmp_path / "latest_spectrum.json"
        p.write_text(raw if raw is not None else json.dumps(doc))
        return str(p)
    return _write


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


def test_constants_match_spec() -> None:
    assert hz.HIZOOM_KEY == "/cnf/hizoom"
    assert hz.H23_DATA_DIR == "/dataz/dsa110/hizoom"
    assert hz.DEFAULT_SPECTRUM_PATH == "/dataz/dsa110/hizoom/latest_spectrum.json"
    assert hz.HIZOOM_AUDIT_PREFIX.startswith("/mon/audit/control/")
    assert hz.HIZOOM_AUDIT_PREFIX.endswith("/")


def test_constants_pinned_to_dsart_copy_when_present() -> None:
    consts = pytest.importorskip("dsart.hizoom.constants")
    assert hz.HIZOOM_KEY == consts.ETCD_KEY
    assert hz.H23_DATA_DIR == consts.H23_DATA_DIR


# ---------------------------------------------------------------------------
# get_hizoom_state
# ---------------------------------------------------------------------------


class TestGetState:
    def test_missing_key_is_disabled(self) -> None:
        st = hz.get_hizoom_state(FakeDsaStore())
        assert st["mode"] == "disabled"
        assert st["enabled"] is False
        assert st["default"] is True
        assert st["unrecognised"] is False

    def test_enabled(self) -> None:
        st = hz.get_hizoom_state(FakeDsaStore({hz.HIZOOM_KEY: {
            "mode": "enabled", "updated_utc": "2026-12-21T06:00:00Z",
            "updated_by": "operator", "note": "test",
        }}))
        assert st["mode"] == "enabled" and st["enabled"] is True
        assert st["updated_by"] == "operator"
        assert st["note"] == "test"
        assert st["default"] is False

    def test_disabled(self) -> None:
        st = hz.get_hizoom_state(FakeDsaStore({hz.HIZOOM_KEY: {"mode": "disabled"}}))
        assert st["mode"] == "disabled" and st["unrecognised"] is False

    @pytest.mark.parametrize("raw", [
        {"mode": "ENABLED"}, {"mode": "on"}, {"mode": True}, {"note": "x"},
        ["enabled"], "enabled", 1,
    ])
    def test_anything_else_is_disabled_and_flagged(self, raw) -> None:
        st = hz.get_hizoom_state(FakeDsaStore({hz.HIZOOM_KEY: raw}))
        assert st["mode"] == "disabled"
        assert st["enabled"] is False
        assert st["unrecognised"] is True

    def test_unparseable_json_is_disabled(self) -> None:
        bad = json.JSONDecodeError("Expecting value", "garbage", 0)
        st = hz.get_hizoom_state(FakeDsaStore({hz.HIZOOM_KEY: bad}))
        assert st["mode"] == "disabled"
        assert st["unrecognised"] is True

    def test_transport_error_propagates(self) -> None:
        with pytest.raises(RuntimeError):
            hz.get_hizoom_state(FakeDsaStore({hz.HIZOOM_KEY: RuntimeError("etcd down")}))


# ---------------------------------------------------------------------------
# set_hizoom_state
# ---------------------------------------------------------------------------


class TestSetState:
    NOW = 1_797_840_000.0          # 2026-12-21T08:00:00Z

    def test_enable_writes_spec_payload_and_audit(self) -> None:
        store = FakeDsaStore()
        out = hz.set_hizoom_state(store, mode="enabled", note="HI test",
                                  actor="ops", host="h23", now_unix=self.NOW)
        assert [k for k, _ in store.puts][0] == hz.HIZOOM_KEY
        payload = store.puts[0][1]
        assert payload == {
            "mode": "enabled",
            "updated_utc": "2026-12-21T08:00:00Z",
            "updated_by": "dashboard",
            "note": "HI test",
        }
        akey, arow = store.puts[1]
        assert akey == f"{hz.HIZOOM_AUDIT_PREFIX}{int(self.NOW * 1000)}"
        assert arow["cmd"] == "hizoom_set"
        assert arow["user"] == "ops"
        assert arow["ok"] is True
        assert arow["val"] == {"mode": "enabled", "previous_mode": "disabled"}
        assert out["enabled"] is True
        assert out["previous_mode"] == "disabled"
        # Round trip: the reader sees what the writer wrote.
        assert hz.get_hizoom_state(store)["mode"] == "enabled"

    @pytest.mark.parametrize("given,want", [
        ("disabled", "disabled"), ("off", "disabled"), (False, "disabled"),
        ("on", "enabled"), ("enable", "enabled"), (True, "enabled"),
    ])
    def test_mode_aliases(self, given, want) -> None:
        store = FakeDsaStore()
        hz.set_hizoom_state(store, mode=given, now_unix=self.NOW)
        assert store.puts[0][1]["mode"] == want

    def test_empty_note_gets_default(self) -> None:
        store = FakeDsaStore()
        hz.set_hizoom_state(store, mode="disabled", note="  ", actor="10.41.0.9",
                            now_unix=self.NOW)
        assert "10.41.0.9" in store.puts[0][1]["note"]

    @pytest.mark.parametrize("kwargs", [
        {"mode": "maybe"}, {"mode": ""}, {"mode": None},
        {"mode": "enabled", "note": "x" * (hz.MAX_NOTE_LEN + 1)},
    ])
    def test_invalid_input_raises_before_any_write(self, kwargs) -> None:
        store = FakeDsaStore()
        with pytest.raises(ValueError):
            hz.set_hizoom_state(store, now_unix=self.NOW, **kwargs)
        assert store.puts == []

    def test_audit_failure_does_not_undo_the_flip(self) -> None:
        store = FakeDsaStore()
        store.put_raises[f"{hz.HIZOOM_AUDIT_PREFIX}{int(self.NOW * 1000)}"] = RuntimeError("x")
        out = hz.set_hizoom_state(store, mode="enabled", now_unix=self.NOW)
        assert out["mode"] == "enabled"
        assert [k for k, _ in store.puts] == [hz.HIZOOM_KEY]

    def test_key_write_failure_propagates(self) -> None:
        store = FakeDsaStore()
        store.put_raises[hz.HIZOOM_KEY] = RuntimeError("etcd down")
        with pytest.raises(RuntimeError):
            hz.set_hizoom_state(store, mode="enabled", now_unix=self.NOW)


# ---------------------------------------------------------------------------
# latest_spectrum.json
# ---------------------------------------------------------------------------


class TestLoadSpectrum:
    def test_missing_file(self, tmp_path) -> None:
        out = hz.load_latest_spectrum(str(tmp_path / "nope.json"))
        assert out["meta"]["status"] == "missing"
        assert out["meta"]["message"] == "no HI zoom data yet"
        assert out["arrays"] == {}

    def test_fresh_spectrum(self, spectrum_file) -> None:
        now = time.time()
        path = spectrum_file(make_spectrum_doc(data_unix=now - 60))
        out = hz.load_latest_spectrum(path, now_unix=now)
        m, a = out["meta"], out["arrays"]
        assert m["status"] == "ok"
        assert m["n_chan"] == NFINE
        assert m["frames"] == ["lsrk", "topo"]
        assert m["n_inputs"] == 178
        assert m["dec_deg"] == pytest.approx(16.27)
        assert m["file"].endswith("_sb06_hizoom.h5")
        assert 55 <= m["data_age_s"] <= 65
        # Ratio -> % above baseline.
        assert np.nanmax(a["median"]) == pytest.approx(30.0, abs=0.1)
        assert abs(np.median(a["median"][:64])) < 1e-6
        assert m["peak_pct"] == pytest.approx(30.0, abs=0.1)
        assert m["peak_v_lsrk_kms"] == pytest.approx(5.0, abs=0.3)
        assert (a["p10"] <= a["p25"]).all() and (a["p75"] <= a["p90"]).all()

    def test_stale_spectrum(self, spectrum_file) -> None:
        now = time.time()
        path = spectrum_file(make_spectrum_doc(data_unix=now - 3600))
        out = hz.load_latest_spectrum(path, now_unix=now, stale_after_s=900)
        assert out["meta"]["status"] == "stale"
        assert out["meta"]["message"].startswith("stale: last at ")
        assert out["arrays"]          # the last spectrum is still drawn

    def test_age_from_utc_when_no_mjd(self, spectrum_file) -> None:
        now = time.time()
        doc = make_spectrum_doc(data_unix=now - 1200)
        doc.pop("mjd")
        out = hz.load_latest_spectrum(spectrum_file(doc), now_unix=now,
                                      stale_after_s=900)
        assert out["meta"]["status"] == "stale"
        assert out["meta"]["data_age_s"] == pytest.approx(1200, abs=2)

    def test_bad_json(self, spectrum_file) -> None:
        out = hz.load_latest_spectrum(spectrum_file(None, raw='{"median": [1, 2'))
        assert out["meta"]["status"] == "unreadable"

    def test_missing_series(self, spectrum_file) -> None:
        doc = make_spectrum_doc(data_unix=time.time())
        doc.pop("p90")
        out = hz.load_latest_spectrum(spectrum_file(doc))
        assert out["meta"]["status"] == "unreadable"
        assert "p90" in out["meta"]["message"]

    def test_length_mismatch(self, spectrum_file) -> None:
        doc = make_spectrum_doc(data_unix=time.time())
        doc["p25"] = doc["p25"][:-1]
        out = hz.load_latest_spectrum(spectrum_file(doc))
        assert out["meta"]["status"] == "unreadable"

    def test_topo_only_and_p50_alias(self, spectrum_file) -> None:
        doc = make_spectrum_doc(data_unix=time.time(), with_lsrk=False,
                                median_key="p50")
        out = hz.load_latest_spectrum(spectrum_file(doc))
        assert out["meta"]["status"] == "ok"
        assert out["meta"]["frames"] == ["topo"]

    def test_units_percent_taken_as_is(self, spectrum_file) -> None:
        doc = make_spectrum_doc(data_unix=time.time(), units="percent above baseline")
        out = hz.load_latest_spectrum(spectrum_file(doc))
        assert np.nanmax(out["arrays"]["median"]) == pytest.approx(1.30, abs=1e-3)

    def test_null_entries_become_nan(self, spectrum_file) -> None:
        doc = make_spectrum_doc(data_unix=time.time())
        doc["median"][10] = None
        out = hz.load_latest_spectrum(spectrum_file(doc))
        assert out["meta"]["status"] == "ok"
        assert math.isnan(out["arrays"]["median"][10])


class TestRender:
    def _png(self, b: bytes) -> None:
        assert b[:8] == b"\x89PNG\r\n\x1a\n"

    @pytest.mark.parametrize("frame", ["lsrk", "topo", "bogus"])
    def test_renders_fresh(self, spectrum_file, frame) -> None:
        from plot_render import render_hizoom_spectrum
        path = spectrum_file(make_spectrum_doc(data_unix=time.time()))
        self._png(render_hizoom_spectrum(hz.load_latest_spectrum(path), frame=frame))

    def test_renders_stale_and_missing(self, spectrum_file, tmp_path) -> None:
        from plot_render import render_hizoom_spectrum
        path = spectrum_file(make_spectrum_doc(data_unix=time.time() - 7200))
        self._png(render_hizoom_spectrum(hz.load_latest_spectrum(path)))
        self._png(render_hizoom_spectrum(
            hz.load_latest_spectrum(str(tmp_path / "none.json"))))


# ---------------------------------------------------------------------------
# Flask routes (app control_store swapped for the fake; no etcd)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def app_module():
    with mock.patch("rfi_store.RFIPoller.start", return_value=None):
        import app  # noqa: F401
        yield app


@pytest.fixture()
def client(app_module, monkeypatch, tmp_path):
    fake = FakeDsaStore()
    monkeypatch.setattr(app_module.control_store, "_store", fake)
    path = tmp_path / "latest_spectrum.json"
    monkeypatch.setattr(hz, "SPECTRUM_PATH", str(path))
    return app_module.app.test_client(), fake, path


class TestRoutes:
    def test_status_missing_file_and_key(self, client) -> None:
        c, _fake, _path = client
        r = c.get("/api/hizoom/status")
        assert r.status_code == 200
        assert r.headers["Cache-Control"] == "no-store"
        j = r.get_json()
        assert j["ok"] is True
        assert j["mode"] == "disabled"
        assert j["state"]["default"] is True
        assert j["spectrum"]["status"] == "missing"
        assert "arrays" not in j

    def test_status_with_spectrum(self, client) -> None:
        c, fake, path = client
        fake._responses[hz.HIZOOM_KEY] = {"mode": "enabled"}
        path.write_text(json.dumps(make_spectrum_doc(data_unix=time.time() - 30)))
        j = c.get("/api/hizoom/status?arrays=1").get_json()
        assert j["mode"] == "enabled"
        s = j["spectrum"]
        assert s["status"] == "ok"
        assert s["n_inputs"] == 178
        assert s["file_age_s"] is not None
        assert len(j["arrays"]["median"]) == NFINE
        assert len(j["arrays"]["v_lsrk_kms"]) == NFINE

    def test_status_etcd_down_is_unknown_not_off(self, client) -> None:
        c, fake, _path = client
        fake._responses[hz.HIZOOM_KEY] = RuntimeError("etcd down")
        j = c.get("/api/hizoom/status").get_json()
        assert j["ok"] is False
        assert j["mode"] == "unknown"
        assert "etcd down" in j["state_error"]

    def test_plot_png_fresh_and_missing(self, client) -> None:
        c, _fake, path = client
        r = c.get("/plot/hizoom_spectrum.png")
        assert r.status_code == 200 and r.mimetype == "image/png"
        path.write_text(json.dumps(make_spectrum_doc(data_unix=time.time())))
        for frame in ("lsrk", "topo"):
            r = c.get(f"/plot/hizoom_spectrum.png?frame={frame}")
            assert r.status_code == 200 and r.mimetype == "image/png"

    def test_get_control_hizoom(self, client) -> None:
        c, _fake, _path = client
        j = c.get("/control/hizoom").get_json()
        assert j["ok"] is True and j["mode"] == "disabled" and j["default"] is True

    def test_post_enable(self, client) -> None:
        c, fake, _path = client
        r = c.post("/control/hizoom", data={
            "mode": "enabled", "confirm": "enable", "note": "first light",
            "user": "ops",
        })
        assert r.status_code == 200, r.get_data(as_text=True)
        j = r.get_json()
        assert j["ok"] is True and j["mode"] == "enabled"
        key, payload = fake.puts[0]
        assert key == hz.HIZOOM_KEY
        assert set(payload) == {"mode", "updated_utc", "updated_by", "note"}
        assert payload["mode"] == "enabled"
        assert payload["updated_by"] == "dashboard"
        assert payload["note"] == "first light"
        assert fake.puts[1][0].startswith(hz.HIZOOM_AUDIT_PREFIX)

    def test_post_disable(self, client) -> None:
        c, fake, _path = client
        fake._responses[hz.HIZOOM_KEY] = {"mode": "enabled"}
        r = c.post("/control/hizoom", data={"mode": "disabled", "confirm": "disable"})
        assert r.status_code == 200
        assert fake.puts[0][1]["mode"] == "disabled"
        assert fake.puts[1][1]["val"]["previous_mode"] == "enabled"

    @pytest.mark.parametrize("form", [
        {"mode": "enabled"},                                   # no confirm
        {"mode": "enabled", "confirm": "disable"},             # wrong direction
        {"mode": "disabled", "confirm": "enable"},
        {"mode": "sometimes", "confirm": "enable"},            # bad mode
        {"mode": "enabled", "confirm": "enable", "note": "x" * 241},
    ])
    def test_post_rejected_without_writing(self, client, form) -> None:
        c, fake, _path = client
        r = c.post("/control/hizoom", data=form)
        assert r.status_code == 400
        assert r.get_json()["ok"] is False
        assert fake.puts == []

    def test_post_etcd_failure_is_500(self, client) -> None:
        c, fake, _path = client
        fake.put_raises[hz.HIZOOM_KEY] = RuntimeError("etcd down")
        r = c.post("/control/hizoom", data={"mode": "enabled", "confirm": "enable"})
        assert r.status_code == 500
        assert r.get_json()["ok"] is False

    def test_arraysum_page_has_panel(self, client) -> None:
        c, fake, path = client
        fake._responses[hz.HIZOOM_KEY] = {"mode": "enabled"}
        path.write_text(json.dumps(make_spectrum_doc(data_unix=time.time() - 3600)))
        html = c.get("/arraysum").get_data(as_text=True)
        assert 'id="hizoom"' in html
        assert "/plot/hizoom_spectrum.png?frame=lsrk" in html
        assert 'id="hz-frame"' in html
        assert "HI zoom: ON" in html
        assert "stale: last at" in html
        assert "±100 km/s" in html

    def test_arraysum_page_without_data(self, client) -> None:
        c, _fake, _path = client
        html = c.get("/arraysum").get_data(as_text=True)
        assert "no HI zoom data yet" in html
        assert "HI zoom: OFF" in html
