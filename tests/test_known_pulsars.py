"""Known-pulsar label on the C3 KEEP Slack card (dsart.services.known_pulsars).

Matcher unit tests against the frozen psrcat v1.59 catalogue and synthetic
catalogues; the card main message (``SlackNotifier._metadata_line``) with a
B1933+16 fixture (261213kxez's c2 fields + C1_window peak DM), the
unlabelled / emoji-less / disabled variants; the C3_decision.json audit
block; and the injection path (zero Slack calls, matcher never consulted).
No network: requests is monkeypatched throughout.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

SRC_DIR = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from dsart.services import known_pulsars as kp            # noqa: E402
from dsart.services.known_pulsars import match_known_pulsar  # noqa: E402
from dsart.services.slack_notify import (                   # noqa: E402
    KnownPulsarLabelConfig,
    SlackNotifier,
    SlackNotifyConfig,
)

REPO = Path(SRC_DIR).parent

# 261213kxez (B1933+16 transit, 2026-12-13): Level3 c2 fields + the peak row
# of its Level2/C1_window CSV. Position -> RA 293.930, Dec +16.247 (ICRS),
# 2.12' from B1933+16 (catalogue 293.949, +16.278, DM 158.52).
PSR_NAME = "261213kxez"
PSR_C2ROW: Dict[str, Any] = {
    "snr_max": 37.60743,
    "dm_median": 159.713166,
    "l_median": 0.01614429558,
    "m_median": 0.0006544984695,
    "pointing_dec_deg": 16.273406015527343,
    "t_peak_mjd": 61387.91375876658,
    "width_median": 32.0,
}
PSR_DET_DM = 159.713166

# 261214tmnn (not a pulsar): RA 234.78, Dec +14.94, detection DM 264.0.
SKY_NAME = "261214tmnn"
SKY_C2ROW: Dict[str, Any] = {
    "snr_max": 13.32142,
    "dm_median": 264.003051,
    "l_median": 0.02050761871,
    "m_median": -0.02290744643,
    "pointing_dec_deg": 16.273406015527343,
    "t_peak_mjd": 61388.74650176885,
}
SKY_DET_DM = 264.003051

URL = "http://localhost:5778/bursts/{name}"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_C1_FIELDS = ["search_node_id", "gpu_half", "fine_dm_idx", "l_pix", "m_pix",
              "dm_pc_cc", "snr", "width_samples", "kernel_id"]


def _event_dir(root: Path, name: str, c2row: Dict[str, Any],
               det_dm: float | None) -> Path:
    """Event dir with Level3/<name>.json (c2) and, when det_dm is given, a
    Level2/C1_window CSV whose max-snr row carries det_dm."""
    ev = root / name
    (ev / "Level3").mkdir(parents=True, exist_ok=True)
    (ev / "Level3" / f"{name}.json").write_text(json.dumps({"c2": c2row}))
    if det_dm is not None:
        p = ev / "Level2" / f"C1_window_{name}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=_C1_FIELDS)
            w.writeheader()
            peak = float(c2row["snr_max"])
            for dm, snr in ((det_dm - 30.0, 0.5 * peak), (det_dm, peak)):
                w.writerow({"search_node_id": 1, "gpu_half": 1, "fine_dm_idx": 4,
                            "l_pix": 131, "m_pix": 202, "dm_pc_cc": dm, "snr": snr,
                            "width_samples": 8, "kernel_id": "unit:d1:q8"})
    return ev


def _catalogue(path: Path, rows: List[list], **head: Any) -> Path:
    doc = {"catalogue": "test", "catalogue_version": "0.0", "generated_utc": "2026-01-01",
           "columns": ["name", "jname", "ra_deg", "dec_deg", "dm", "p0_s", "s1400_mjy"],
           "rows": rows}
    doc.update(head)
    path.write_text(json.dumps(doc))
    return path


def _cfg(tmp_path: Path, **kw: Any) -> SlackNotifyConfig:
    kw.setdefault("enabled", True)
    kw.setdefault("channel", "C01NUV2M0HM")
    kw.setdefault("post_map_db", str(tmp_path / "posts.db"))
    kw.setdefault("plot_wait_s", 0.0)
    kw.setdefault("card", False)
    return SlackNotifyConfig(**kw)


def _old_line(name: str, sigma: str, dm: str, utc: str) -> str:
    """The pre-label main message, verbatim."""
    return (f"*{name}* — {sigma}σ, DM {dm} pc cm⁻³, {utc} | "
            f"<{URL.format(name=name)}|Open in dashboard>")


class _FakeResp:
    def __init__(self, doc: Dict[str, Any]) -> None:
        self._doc = doc

    def raise_for_status(self) -> None:
        pass

    def json(self) -> Dict[str, Any]:
        return self._doc


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("SLACK_TOKEN_DSA", raising=False)
    monkeypatch.setattr(time, "sleep", lambda *a, **k: None)


def _capture_post_message(monkeypatch) -> List[Dict[str, Any]]:
    sent: List[Dict[str, Any]] = []

    def _post(url, headers=None, json=None, timeout=None, **kw):
        assert url.endswith("chat.postMessage"), url
        sent.append(dict(json))
        return _FakeResp({"ok": True, "ts": "123.456"})

    def _get(*a, **k):
        raise AssertionError("unexpected GET")

    monkeypatch.setattr("requests.post", _post)
    monkeypatch.setattr("requests.get", _get)
    return sent


# ---------------------------------------------------------------------------
# frozen catalogue
# ---------------------------------------------------------------------------


def test_frozen_catalogue_is_full_psrcat_159() -> None:
    doc = json.loads(kp.CATALOGUE_PATH.read_text())
    assert doc["catalogue_version"] == "1.59"
    assert doc["generated_utc"]
    assert doc["columns"] == ["name", "jname", "ra_deg", "dec_deg", "dm", "p0_s", "s1400_mjy"]
    assert doc["n_rows"] == len(doc["rows"])
    # the full list (2,659 pulsars, 93 without a DM), not the 571-row slowtrans subset
    assert len(doc["rows"]) > 2500
    names = {r[0] for r in doc["rows"]}
    assert {"B1933+16", "B1133+16", "B0329+54", "J0006+1834"} <= names
    for r in doc["rows"]:
        assert isinstance(r[0], str) and r[0] and isinstance(r[1], str) and r[1]
        assert 0.0 <= r[2] < 360.0 and -90.0 <= r[3] <= 90.0
        assert isinstance(r[4], (int, float)) and math.isfinite(r[4])


def test_catalogue_is_inside_the_package_tree() -> None:
    # read straight from the source tree (editable install / PYTHONPATH=src),
    # like slowtrans/data/atnf_pulsars.json
    assert kp.CATALOGUE_PATH.resolve() == (
        REPO / "src" / "dsart" / "services" / "data" / "known_pulsars.json").resolve()
    assert kp.CATALOGUE_PATH.is_file()


def test_generator_parse_rows_keeps_only_rows_with_dm_and_position() -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "gen_known_pulsars", REPO / "tools" / "ops" / "gen_known_pulsars.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    text = "\n".join([
        "B1933+16;J1935+1616;19:35:47.8;+16:16:39.9;158.52;0.358738;57.80;",
        "J0002+6216;J0002+6216;00:02:58.1;+62:16:09.4;*;0.115364;*;",   # no DM
        "J0011+08;J0011+08;00:11:34;+08:10;24.90;2.552870;*;",
        "Jbad;Jbad;*;*;10.0;1.0;*;",                                      # no position
        "WARNING: something",
    ])
    rows, skipped = gen.parse_rows(text)
    assert skipped == 2
    assert [r[0] for r in rows] == ["B1933+16", "J0011+08"]
    b = rows[0]
    assert b[1] == "J1935+1616"
    assert b[2] == pytest.approx(293.949167, abs=1e-6)
    assert b[3] == pytest.approx(16.27775, abs=1e-6)
    assert b[4:] == [158.52, 0.358738, 57.8]
    assert rows[1][3] == pytest.approx(8 + 10 / 60.0, abs=1e-6)
    assert rows[1][6] is None


# ---------------------------------------------------------------------------
# matcher
# ---------------------------------------------------------------------------


def test_match_b1933_hit() -> None:
    m = match_known_pulsar(293.93007623935785, 16.247454768654375, PSR_DET_DM)
    assert m is not None
    assert m["name"] == "B1933+16" and m["jname"] == "J1935+1616"
    assert m["sep_arcmin"] == pytest.approx(2.12, abs=0.02)
    assert m["dm_catalogue"] == 158.52
    assert m["dm_detection"] == pytest.approx(159.713, abs=1e-3)
    assert m["dm_tol_eff"] == 15.0
    assert (m["radius_arcmin"], m["dm_tol_abs"], m["dm_tol_frac"]) == (5.0, 15.0, 0.05)
    assert "1.59" in m["catalogue"]
    json.dumps(m)  # audit-ready


def test_match_dm_miss_with_position_hit_b1133() -> None:
    # B1133+16 (DM 4.84) right on its catalogue position but the detection DM
    # is 120.9: a scintillating-pulsar position coincidence must NOT label.
    assert match_known_pulsar(174.013333, 15.851222, 120.9) is None
    # sanity: the same position at the pulsar's DM does match
    m = match_known_pulsar(174.013333, 15.851222, 4.84)
    assert m is not None and m["name"] == "B1133+16"


def test_match_position_miss() -> None:
    # B1933+16's DM but 1 deg east: nothing within 5'
    assert match_known_pulsar(294.95, 16.25, PSR_DET_DM) is None
    # just outside / inside a tighter radius
    assert match_known_pulsar(293.93007623935785, 16.247454768654375, PSR_DET_DM,
                              radius_arcmin=2.0) is None
    assert match_known_pulsar(293.93007623935785, 16.247454768654375, PSR_DET_DM,
                              radius_arcmin=2.2) is not None


def test_match_dm_tolerance_abs_and_frac(tmp_path: Path) -> None:
    cat = _catalogue(tmp_path / "c.json", [
        ["PLO", "JLO", 100.0, 20.0, 100.0, 1.0, None],
        ["PHI", "JHI", 200.0, 20.0, 1000.0, 1.0, None],
    ])
    hit = lambda ra, dm: match_known_pulsar(ra, 20.0, dm, catalogue_path=cat)  # noqa: E731
    assert hit(100.0, 114.9)["name"] == "PLO"           # |dDM| 14.9 <= 15 (abs wins)
    assert hit(100.0, 115.1) is None
    assert hit(100.0, 85.0)["name"] == "PLO"            # symmetric
    assert hit(200.0, 1049.0)["name"] == "PHI"          # 0.05 * 1000 = 50 > 15 (frac wins)
    assert hit(200.0, 1051.0) is None
    assert hit(200.0, 1049.0)["dm_tol_eff"] == 50.0
    # custom tolerances are honoured and recorded
    m = match_known_pulsar(100.0, 20.0, 104.0, dm_tol_abs=5.0, dm_tol_frac=0.0,
                           catalogue_path=cat)
    assert m["name"] == "PLO" and m["dm_tol_abs"] == 5.0 and m["dm_tol_frac"] == 0.0
    assert match_known_pulsar(100.0, 20.0, 106.0, dm_tol_abs=5.0, dm_tol_frac=0.0,
                              catalogue_path=cat) is None


def test_match_tie_break_smallest_separation(tmp_path: Path) -> None:
    cat = _catalogue(tmp_path / "c.json", [
        ["FAR", "JFAR", 50.0 + 3.0 / 60.0, 0.0, 50.0, 1.0, None],    # 3' away, exact DM
        ["NEAR", "JNEAR", 50.0 + 1.0 / 60.0, 0.0, 60.0, 1.0, None],  # 1' away, dDM 10
        ["NODM", "JNODM", 50.0, 0.0, 500.0, 1.0, None],              # on top, DM way off
    ])
    m = match_known_pulsar(50.0, 0.0, 50.0, catalogue_path=cat)
    assert m["name"] == "NEAR"
    assert m["sep_arcmin"] == pytest.approx(1.0, abs=1e-3)
    # equal separations: the smaller DM difference wins
    cat2 = _catalogue(tmp_path / "c2.json", [
        ["A", "JA", 50.0, 2.0 / 60.0, 62.0, 1.0, None],
        ["B", "JB", 50.0, -2.0 / 60.0, 51.0, 1.0, None],
    ])
    assert match_known_pulsar(50.0, 0.0, 50.0, catalogue_path=cat2)["name"] == "B"


def test_match_uses_jname_when_no_b_name_and_handles_ra_wrap(tmp_path: Path) -> None:
    cat = _catalogue(tmp_path / "c.json", [
        ["", "J0000+0000", 359.99, 0.0, 30.0, 1.0, None],
    ])
    m = match_known_pulsar(0.01, 0.0, 30.0, catalogue_path=cat)   # 1.2' across RA 0
    assert m is not None and m["name"] == "J0000+0000"
    assert m["sep_arcmin"] == pytest.approx(1.2, abs=1e-3)


@pytest.mark.parametrize("args", [
    (None, 16.25, 159.7),
    (293.93, None, 159.7),
    (293.93, 16.25, None),
    ("abc", 16.25, 159.7),
    (float("nan"), 16.25, 159.7),
    (293.93, float("inf"), 159.7),
    (293.93, 16.25, float("nan")),
    (293.93, 95.0, 159.7),
    ({}, [], ()),
])
def test_match_bad_inputs_return_none(args) -> None:
    assert match_known_pulsar(*args) is None


@pytest.mark.parametrize("kw", [
    {"radius_arcmin": -1.0}, {"radius_arcmin": float("nan")}, {"dm_tol_abs": None},
    {"dm_tol_frac": "x"}, {"dm_tol_abs": -1.0},
])
def test_match_bad_criteria_return_none(kw) -> None:
    assert match_known_pulsar(293.93007623935785, 16.247454768654375, PSR_DET_DM, **kw) is None


def test_match_missing_or_corrupt_catalogue_returns_none(tmp_path: Path) -> None:
    assert match_known_pulsar(293.93, 16.25, 159.7,
                              catalogue_path=tmp_path / "missing.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert match_known_pulsar(293.93, 16.25, 159.7, catalogue_path=bad) is None
    nocols = tmp_path / "nocols.json"
    nocols.write_text(json.dumps({"rows": [["a"]]}))
    assert match_known_pulsar(293.93, 16.25, 159.7, catalogue_path=nocols) is None
    empty = _catalogue(tmp_path / "empty.json", [])
    assert match_known_pulsar(293.93, 16.25, 159.7, catalogue_path=empty) is None


def test_match_skips_bad_rows(tmp_path: Path) -> None:
    cat = _catalogue(tmp_path / "c.json", [
        ["BAD1", "J1", None, 16.25, 159.7, None, None],          # no position
        ["BAD2", "J2", 293.93, 16.25, None, None, None],         # no DM
        ["BAD3", "J3", "x", 16.25, 159.7, None, None],
        ["BAD4", "J4", 293.93, 100.0, 159.7, None, None],        # impossible dec
        ["BAD5"],                                                # short row
        "not a row",
        ["GOOD", "JG", 293.94, 16.26, 158.5, 0.36, 57.8],
    ])
    m = match_known_pulsar(293.93, 16.25, 159.7, catalogue_path=cat)
    assert m is not None and m["name"] == "GOOD"


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def test_label_config_defaults() -> None:
    d = SlackNotifyConfig.from_dict(None).known_pulsar
    assert d == KnownPulsarLabelConfig()
    assert (d.enabled, d.emoji, d.radius_arcmin, d.dm_tol_abs, d.dm_tol_frac) == \
        (True, ":pulsar:", 5.0, 15.0, 0.05)
    assert SlackNotifyConfig().known_pulsar == d


def test_label_config_from_dict() -> None:
    c = SlackNotifyConfig.from_dict({"known_pulsar": {
        "enabled": False, "emoji": ":star:", "radius_arcmin": 3, "dm_tol_abs": 10,
        "dm_tol_frac": 0.1}}).known_pulsar
    assert (c.enabled, c.emoji, c.radius_arcmin, c.dm_tol_abs, c.dm_tol_frac) == \
        (False, ":star:", 3.0, 10.0, 0.1)
    # yaml `emoji:` (null) and "" both mean no emoji
    assert SlackNotifyConfig.from_dict({"known_pulsar": {"emoji": None}}).known_pulsar.emoji == ""
    assert SlackNotifyConfig.from_dict({"known_pulsar": {"emoji": ""}}).known_pulsar.emoji == ""


@pytest.mark.parametrize("rel", ["configs/opoints/2x/dsart_search_rt.yaml",
                                 "configs/dsart_search_rt.yaml"])
def test_live_yaml_carries_the_label_block(rel: str) -> None:
    from dsart.services import c3 as c3mod
    cfg = c3mod.C3Config.from_yaml(REPO / rel)
    assert cfg.slack.known_pulsar == KnownPulsarLabelConfig(
        enabled=True, emoji=":pulsar:", radius_arcmin=5.0, dm_tol_abs=15.0, dm_tol_frac=0.05)
    import yaml
    raw = yaml.safe_load((REPO / rel).read_text())["c3"]["slack"]["known_pulsar"]
    assert set(raw) == {"enabled", "emoji", "radius_arcmin", "dm_tol_abs", "dm_tol_frac"}


# ---------------------------------------------------------------------------
# card main message
# ---------------------------------------------------------------------------


PSR_LABEL = ":pulsar: likely a pulsar: B1933+16 (2.1′ away, catalogue DM 158.5)"
PSR_HEAD = "*261213kxez* — 37.6σ, DM 159.7 pc cm⁻³, 2026-12-13 21:55:48 UTC"


def test_metadata_line_labels_b1933(tmp_path: Path) -> None:
    ev = _event_dir(tmp_path, PSR_NAME, PSR_C2ROW, PSR_DET_DM)
    n = SlackNotifier(_cfg(tmp_path))
    m = n.known_pulsar_match(PSR_NAME, PSR_C2ROW, ev)
    assert m is not None and m["name"] == "B1933+16"
    line = n._metadata_line(PSR_NAME, PSR_C2ROW, ev, known_pulsar=m)
    assert line == (f"{PSR_HEAD} | {PSR_LABEL} | "
                    f"<{URL.format(name=PSR_NAME)}|Open in dashboard>")
    assert not any(ord(ch) > 0x2100 for ch in line)
    # without a match passed in, the line is exactly the old one
    assert n._metadata_line(PSR_NAME, PSR_C2ROW, ev) == _old_line(
        PSR_NAME, "37.6", "159.7", "2026-12-13 21:55:48 UTC")


def test_unmatched_card_is_byte_identical(tmp_path: Path) -> None:
    ev = _event_dir(tmp_path, SKY_NAME, SKY_C2ROW, SKY_DET_DM)
    n = SlackNotifier(_cfg(tmp_path))
    m = n.known_pulsar_match(SKY_NAME, SKY_C2ROW, ev)
    assert m is None
    expected = _old_line(SKY_NAME, "13.3", "264.0", "2026-12-14 17:54:57 UTC")
    assert n._metadata_line(SKY_NAME, SKY_C2ROW, ev, known_pulsar=m) == expected
    assert n._metadata_line(SKY_NAME, SKY_C2ROW, ev) == expected


def test_label_uses_detection_dm_not_dm_median(tmp_path: Path) -> None:
    # cluster median at the pulsar's DM, but the peak detection is far off
    c2 = dict(PSR_C2ROW, dm_median=158.5)
    ev = _event_dir(tmp_path, PSR_NAME, c2, 300.0)
    assert SlackNotifier(_cfg(tmp_path)).known_pulsar_match(PSR_NAME, c2, ev) is None


def test_no_detection_dm_no_label(tmp_path: Path) -> None:
    # no C1_window CSV: the card falls back to dm_median for its DM text, but
    # the label needs the detection DM -> unlabelled, old text
    ev = _event_dir(tmp_path, PSR_NAME, PSR_C2ROW, None)
    n = SlackNotifier(_cfg(tmp_path))
    assert n.known_pulsar_match(PSR_NAME, PSR_C2ROW, ev) is None
    assert n.known_pulsar_match(PSR_NAME, PSR_C2ROW, None) is None


def test_no_position_no_label(tmp_path: Path) -> None:
    c2 = {k: v for k, v in PSR_C2ROW.items() if k != "pointing_dec_deg"}
    ev = _event_dir(tmp_path, PSR_NAME, c2, PSR_DET_DM)
    assert SlackNotifier(_cfg(tmp_path)).known_pulsar_match(PSR_NAME, c2, ev) is None


def test_match_failure_inside_notifier_never_raises(tmp_path: Path, monkeypatch) -> None:
    ev = _event_dir(tmp_path, PSR_NAME, PSR_C2ROW, PSR_DET_DM)

    def _boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr("dsart.services.candidate_card._compute_position", _boom)
    assert SlackNotifier(_cfg(tmp_path)).known_pulsar_match(PSR_NAME, PSR_C2ROW, ev) is None


def test_empty_emoji_omits_it_cleanly(tmp_path: Path) -> None:
    ev = _event_dir(tmp_path, PSR_NAME, PSR_C2ROW, PSR_DET_DM)
    n = SlackNotifier(_cfg(tmp_path, known_pulsar=KnownPulsarLabelConfig(emoji="")))
    line = n._metadata_line(PSR_NAME, PSR_C2ROW, ev,
                            known_pulsar=n.known_pulsar_match(PSR_NAME, PSR_C2ROW, ev))
    assert line == (f"{PSR_HEAD} | likely a pulsar: B1933+16 (2.1′ away, catalogue DM 158.5) | "
                    f"<{URL.format(name=PSR_NAME)}|Open in dashboard>")


def test_custom_emoji(tmp_path: Path) -> None:
    ev = _event_dir(tmp_path, PSR_NAME, PSR_C2ROW, PSR_DET_DM)
    n = SlackNotifier(_cfg(tmp_path, known_pulsar=KnownPulsarLabelConfig(emoji=":star2:")))
    line = n._metadata_line(PSR_NAME, PSR_C2ROW, ev,
                            known_pulsar=n.known_pulsar_match(PSR_NAME, PSR_C2ROW, ev))
    assert "| :star2: likely a pulsar: B1933+16 (" in line


def test_feature_disabled_card_unchanged(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SLACK_TOKEN_DSA", "xoxb-fake")
    ev = _event_dir(tmp_path, PSR_NAME, PSR_C2ROW, PSR_DET_DM)
    sent = _capture_post_message(monkeypatch)
    n = SlackNotifier(_cfg(tmp_path, known_pulsar=KnownPulsarLabelConfig(enabled=False)))
    assert n.known_pulsar_match(PSR_NAME, PSR_C2ROW, ev) is None
    status = n.post_keep_card(PSR_NAME, PSR_C2ROW, ev_dir=ev)
    assert status["ok"] is True and "known_pulsar" not in status
    assert sent[0]["text"] == _old_line(PSR_NAME, "37.6", "159.7", "2026-12-13 21:55:48 UTC")


def test_custom_radius_from_config_is_used(tmp_path: Path) -> None:
    ev = _event_dir(tmp_path, PSR_NAME, PSR_C2ROW, PSR_DET_DM)
    n = SlackNotifier(_cfg(tmp_path, known_pulsar=KnownPulsarLabelConfig(radius_arcmin=1.0)))
    assert n.known_pulsar_match(PSR_NAME, PSR_C2ROW, ev) is None


def test_post_keep_card_fallback_text_is_labelled(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SLACK_TOKEN_DSA", "xoxb-fake")
    ev = _event_dir(tmp_path, PSR_NAME, PSR_C2ROW, PSR_DET_DM)
    sent = _capture_post_message(monkeypatch)
    status = SlackNotifier(_cfg(tmp_path)).post_keep_card(PSR_NAME, PSR_C2ROW, ev_dir=ev)
    assert status["ok"] is True
    assert status["known_pulsar"]["name"] == "B1933+16"
    assert len(sent) == 1
    assert sent[0]["text"] == (f"{PSR_HEAD} | {PSR_LABEL} | "
                               f"<{URL.format(name=PSR_NAME)}|Open in dashboard>")


def test_post_keep_card_upload_comment_is_labelled_match_computed_once(
    tmp_path: Path, monkeypatch,
) -> None:
    """Card-as-file path: the upload's initial_comment carries the label,
    and a failed upload's text fallback reuses the SAME match (one call)."""
    monkeypatch.setenv("SLACK_TOKEN_DSA", "xoxb-fake")
    ev = _event_dir(tmp_path, PSR_NAME, PSR_C2ROW, PSR_DET_DM)

    def _fake_render(ev_dir, name, c2row, out_path, keep_report, mode="cubes"):
        Path(out_path).write_bytes(b"PNG")
        return {"ok": True, "path": str(out_path), "error": None, "panels": []}

    monkeypatch.setattr("dsart.services.candidate_card.render_card", _fake_render)
    posted: Dict[str, Any] = {}

    def _post(url, headers=None, json=None, files=None, timeout=None, **kw):
        if files is not None:
            return _FakeResp({})
        if url.endswith("files.completeUploadExternal"):
            posted["complete"] = json
            return _FakeResp({"ok": False, "error": "boom"})       # upload fails
        assert url.endswith("chat.postMessage"), url
        posted["fallback"] = json
        return _FakeResp({"ok": True, "ts": "9.9"})

    def _get(url, headers=None, params=None, timeout=None, **kw):
        assert url.endswith("files.getUploadURLExternal"), url
        return _FakeResp({"ok": True, "upload_url": "https://x/up", "file_id": "F1"})

    monkeypatch.setattr("requests.post", _post)
    monkeypatch.setattr("requests.get", _get)

    n = SlackNotifier(_cfg(tmp_path, card=True))
    calls: List[str] = []
    real = n.known_pulsar_match

    def _spy(*a, **k):
        calls.append("match")
        return real(*a, **k)

    monkeypatch.setattr(n, "known_pulsar_match", _spy)
    status = n.post_keep_card(PSR_NAME, PSR_C2ROW, ev_dir=ev)
    want = f"{PSR_HEAD} | {PSR_LABEL} | <{URL.format(name=PSR_NAME)}|Open in dashboard>"
    assert posted["complete"]["initial_comment"] == want
    assert posted["fallback"]["text"] == want
    assert calls == ["match"]
    assert status["ok"] is True and status["known_pulsar"]["name"] == "B1933+16"
    assert not any(ord(ch) > 0x2100 for ch in want)


# ---------------------------------------------------------------------------
# C3: audit record + injection path
# ---------------------------------------------------------------------------


class _KeepDecision:
    action = "KEEP"
    keep = True
    rules_fired: tuple = ()
    notes = "stub"


class _Metrics:
    ok = True


class _MonStore:
    def get_dict(self, key):
        return None

    def put_dict(self, key, value):
        pass


def _c3(tmp_path: Path, monkeypatch, *, is_inj: bool, **slack_kw: Any):
    from dsart.services import c3 as c3mod
    cfg = c3mod.C3Config(
        archive_root=tmp_path / "candidates",
        rejected_root=tmp_path / "candidates_rejected",
        state_path=tmp_path / "state.json",
        fired_injection_log=None,
        corr_nodes={},
        flag_only=True,
        slack=_cfg(tmp_path, **slack_kw),
    )
    monkeypatch.setattr(c3mod, "event_is_injection", lambda *a, **k: is_inj)
    monkeypatch.setattr(c3mod, "compute_metrics", lambda *a, **k: _Metrics())
    monkeypatch.setattr(c3mod, "decide", lambda *a, **k: _KeepDecision())
    return c3mod.C3Service(cfg, mon_store=_MonStore()), cfg


def test_c3_decision_records_known_pulsar(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SLACK_TOKEN_DSA", "xoxb-fake")
    svc, cfg = _c3(tmp_path, monkeypatch, is_inj=False)
    ev = _event_dir(cfg.archive_root, PSR_NAME, PSR_C2ROW, PSR_DET_DM)
    sent = _capture_post_message(monkeypatch)

    rec = svc.process_event(PSR_NAME)
    assert rec["action"] == "KEEP"
    kpr = rec["known_pulsar"]
    assert kpr["name"] == "B1933+16" and kpr["jname"] == "J1935+1616"
    assert kpr["sep_arcmin"] == pytest.approx(2.12, abs=0.02)
    assert kpr["dm_catalogue"] == 158.52
    assert kpr["dm_detection"] == pytest.approx(159.713, abs=1e-3)
    assert (kpr["radius_arcmin"], kpr["dm_tol_abs"], kpr["dm_tol_frac"]) == (5.0, 15.0, 0.05)
    # alongside the slack block, not inside it; slack block unchanged in shape
    assert "known_pulsar" not in rec["slack"]["card"]
    assert rec["slack"]["card"]["ok"] is True
    on_disk = json.loads((ev / "C3_decision.json").read_text())
    assert on_disk["known_pulsar"] == kpr
    assert PSR_LABEL in sent[0]["text"]


def test_c3_decision_unmatched_has_no_known_pulsar_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SLACK_TOKEN_DSA", "xoxb-fake")
    svc, cfg = _c3(tmp_path, monkeypatch, is_inj=False)
    ev = _event_dir(cfg.archive_root, SKY_NAME, SKY_C2ROW, SKY_DET_DM)
    sent = _capture_post_message(monkeypatch)
    rec = svc.process_event(SKY_NAME)
    assert "known_pulsar" not in rec
    assert "known_pulsar" not in json.loads((ev / "C3_decision.json").read_text())
    assert sent[0]["text"] == _old_line(SKY_NAME, "13.3", "264.0", "2026-12-14 17:54:57 UTC")


def test_c3_injection_at_pulsar_makes_zero_slack_calls_and_no_match(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.setenv("SLACK_TOKEN_DSA", "xoxb-fake")
    svc, cfg = _c3(tmp_path, monkeypatch, is_inj=True)
    _event_dir(cfg.archive_root, PSR_NAME, PSR_C2ROW, PSR_DET_DM)
    calls: List[str] = []
    monkeypatch.setattr("requests.post", lambda *a, **k: calls.append("post") or _FakeResp({}))
    monkeypatch.setattr("requests.get", lambda *a, **k: calls.append("get") or _FakeResp({}))
    matched: List[str] = []
    monkeypatch.setattr(svc._slack, "known_pulsar_match",
                        lambda *a, **k: matched.append("x"))
    rec = svc.process_event(PSR_NAME)
    assert rec["action"] == "KEEP" and rec["is_injection"] is True
    assert calls == [] and matched == []
    assert "known_pulsar" not in rec
    assert rec["slack"]["card"] == {"ok": False, "error": "injection"}
    assert rec["slack"]["followup"]["error"] == "injection"


def test_c3_slack_disabled_no_match_no_key(tmp_path: Path, monkeypatch) -> None:
    svc, cfg = _c3(tmp_path, monkeypatch, is_inj=False, enabled=False)
    _event_dir(cfg.archive_root, PSR_NAME, PSR_C2ROW, PSR_DET_DM)
    calls: List[str] = []
    monkeypatch.setattr("requests.post", lambda *a, **k: calls.append("post") or _FakeResp({}))
    rec = svc.process_event(PSR_NAME)
    assert calls == [] and "known_pulsar" not in rec
    assert rec["slack"]["card"] == {"ok": False, "error": "disabled"}
