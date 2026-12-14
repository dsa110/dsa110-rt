"""Unit tests for the hourly injection bot.

All collaborators are faked (etcd store, dashboard HTTP, Slack
notifier) — no network, no observatory env. Covers: health-gated
skips, K freshness (age, missing, dec-change) recalibration triggers,
target-SNR bounds, the fire path and per-injection Slack messages,
loss-stage attribution (search/C1 vs C2 vs C3), the guard-rejected
classification, summary stats, the once-per-day summary gate, and a
render smoke test for the summary PNG. A final drift check pins the
constants mirrored from the dashboard's inject_calibration module.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, ".."))
DSART_SRC = os.path.join(REPO_ROOT, "src")
if DSART_SRC not in sys.path:
    sys.path.insert(0, DSART_SRC)

from dsart.inject import bot as isent  # noqa: E402
from dsart.inject.bot import (  # noqa: E402
    InjectBot,
    Outcome,
    InjectBotConfig,
    bucket_key,
    search_samples,
    _parse_width_choices,
    CALIBRATION_WIDTH_SAMPLES,
    DEFAULT_WIDTH_CHOICES,
    MAX_C1C2_WIDTH_SEARCH_SAMPLES,
    NATIVE_PER_SEARCH_SAMPLE,
)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeStore:
    def __init__(self, docs=None):
        self.docs = dict(docs or {})
        self.put_calls = []

    def get_dict(self, key):
        return self.docs.get(key)

    def put_dict(self, key, value):
        self.put_calls.append((key, dict(value)))
        self.docs[key] = dict(value)


class FakeNotifier:
    def __init__(self):
        self.texts = []
        self.updates = []
        self.files = []
        self._ts = 0

    def post_text(self, text, thread_ts=None, reply_broadcast=False,
                  attachments=None):
        self._ts += 1
        self.texts.append({
            "text": text, "thread_ts": thread_ts,
            "attachments": attachments,
        })
        return {"ok": True, "ts": f"ts{self._ts}"}

    def update_text(self, ts, text, attachments=None):
        self.updates.append({
            "ts": ts, "text": text, "attachments": attachments,
        })
        return {"ok": True, "ts": ts}

    def post_file(self, path, title=None, initial_comment=None,
                  thread_ts=None):
        self.files.append({
            "path": str(path), "title": title,
            "initial_comment": initial_comment, "thread_ts": thread_ts,
        })
        return {"ok": True, "ts": "fts1"}


def healthy_docs(now):
    docs = {}
    for cg in range(16):
        docs[f"/mon/corr_rt/{cg}/corr_fast"] = {"ts_wall_unix": now}
    for sid, g in isent.SEARCH_HALVES:
        docs[f"/mon/search_rt/{sid}/compute/{g}"] = {
            "ts_wall_unix": now, "c1_metering_active": 0,
        }
    docs["/mon/array/dec"] = {"dec_deg": 71.63}
    return docs


def make_config(tmp_path, **over):
    base = dict(
        enabled=True,
        channel="CTEST",
        results_path=str(tmp_path / "results.jsonl"),
        state_path=str(tmp_path / "state.json"),
        summary_dir=str(tmp_path / "plots"),
        candidates_root=str(tmp_path / "candidates"),
        recovery_timeout_s=2.0,
        recovery_poll_s=0.01,
        post_calibration_settle_s=0.0,
        weights_applied_dir=str(tmp_path / "weights_applied"),
        # Pre-existing tests were written against a single width; the
        # multi-width round-robin is exercised explicitly by the tests
        # that pass their own width_choices.
        width_choices=[CALIBRATION_WIDTH_SAMPLES],
    )
    base.update(over)
    return InjectBotConfig.from_dict(base)


class FakeDash:
    """Fake dashboard: GET /control/inject_calibrations + POSTs."""

    def __init__(self, now, k_entries=None):
        self.now = now
        self.k_entries = k_entries if k_entries is not None else {}
        self.calibrate_calls = []
        self.inject_calls = []
        self.inject_response = None  # None -> default ok
        self.calibrate_k = 170000.0  # K a recal probe reports

    def get(self, url):
        assert url.endswith("/control/inject_calibrations")
        return 200, {"ok": True, "entries": list(self.k_entries.values())}

    def post(self, url, fields):
        if url.endswith("/control/inject_calibrate"):
            self.calibrate_calls.append(dict(fields))
            dm = float(fields["dm_pc_cm3"])
            # Mirror the real probe: it writes the (DM, width) bucket,
            # never a DM-only one (inject_calibration.bucket_key).
            bucket = bucket_key(
                dm,
                int(fields.get("width_samples", CALIBRATION_WIDTH_SAMPLES)),
            )
            self.k_entries[bucket] = {
                "bucket": bucket, "K": self.calibrate_k,
                "last_calibrated_at_unix": self.now,
            }
            return 200, {"ok": True, "K": self.calibrate_k, "bucket": bucket}
        if url.endswith("/control/inject"):
            self.inject_calls.append(dict(fields))
            if self.inject_response is not None:
                return self.inject_response
            return 200, {
                "ok": True,
                "val": {"fluence_jy_ms": 2.5e-4,
                        "inj_id": fields["inj_id"]},
            }
        raise AssertionError(f"unexpected POST {url}")


def fresh_entry(now, dm, k=170000.0, age_s=0.0,
                width=CALIBRATION_WIDTH_SAMPLES):
    b = bucket_key(dm, width)
    return b, {
        "bucket": b, "K": k, "last_calibrated_at_unix": now - age_s,
    }


def make_bot(cfg, store, dash, notifier=None, now=None, dm=1000.0):
    rng = random.Random(42)
    t0 = now if now is not None else time.time()
    clock = {"t": t0}

    def time_fn():
        clock["t"] += 0.05
        return clock["t"]

    s = InjectBot(
        cfg,
        store=store,
        notifier=notifier or FakeNotifier(),
        http_post_form=dash.post,
        http_get=dash.get,
        rng=rng,
        time_fn=time_fn,
    )
    # Never read the real host's C2 journal from tests: with wall-clock
    # timestamps a genuine trigger can land in the holdoff window and
    # flip the missed_c2 wording.
    s._c2_trigger_reader = lambda t0, t1: []
    s._c2_discard_reader = lambda t0, t1: []
    return s, clock


def add_match_doc(store, inj_id, *, snr=19.0, dm=1000.0, l=0.011, m=-0.004):
    store.docs[isent.MATCH_EVENT_PREFIX + inj_id] = {
        "inj_id": inj_id,
        "best": {
            "observed_snr": snr,
            "observed_dm_pc_cm3": dm + 3.0,
            "observed_l_rad": l + 1e-4,
            "observed_m_rad": m,
            "observed_search_node_id": 9,
            "observed_gpu_half": 1,
        },
        "n_matches": 4,
        "active": {
            "dm_pc_cm3": dm, "l_rad": l, "m_rad": m, "target_snr": 20.0,
        },
    }


def add_event(tmp_path, cfg, name, inj_id, *, keep=True, ncubes=8,
              c3_written=True):
    ev = tmp_path / "candidates" / name
    (ev / "Level3").mkdir(parents=True)
    (ev / "Level3" / f"{name}.json").write_text(json.dumps({
        "injection": {"is_injection": True, "inj_ids": [inj_id]},
    }))
    cubes = ev / "cubes"
    cubes.mkdir()
    for i in range(ncubes):
        (cubes / f"cube_s1_g0_{i}.npz").write_bytes(b"x")
    if c3_written:
        (ev / "C3_decision.json").write_text(json.dumps({"keep": keep}))
    return ev


# ---------------------------------------------------------------------------
# Health gate
# ---------------------------------------------------------------------------


def test_unhealthy_fleet_alerts_only_after_streak(tmp_path):
    now = time.time()
    docs = healthy_docs(now)
    # Two stale chgroups: one alone is now a supported degraded mode
    # (min_healthy_chgroups=15) and fires a scoped shot instead.
    docs["/mon/corr_rt/7/corr_fast"] = {"ts_wall_unix": now - 3600}
    docs["/mon/corr_rt/8/corr_fast"] = {"ts_wall_unix": now - 3600}
    cfg = make_config(tmp_path, unhealthy_alert_streak=5)
    dash = FakeDash(now)
    notifier = FakeNotifier()
    s, _ = make_bot(cfg, FakeStore(docs), dash, notifier, now=now)

    rec = s.run_cycle()
    assert rec["outcome"] == Outcome.NOT_SEARCHING
    assert "chgroups=7" in rec["reason"]
    assert dash.inject_calls == []
    assert notifier.texts == []  # single skip: silent

    for _ in range(3):
        s.run_cycle()
    assert notifier.texts == []  # four skips: still below streak

    s.run_cycle()  # fifth consecutive skip: ONE attention message
    assert len(notifier.texts) == 1
    assert "ATTENTION" in notifier.texts[0]["text"]
    assert "not searching" in notifier.texts[0]["text"]
    assert "chgroups=7" in notifier.texts[0]["text"]

    s.run_cycle()  # sixth skip: no repeat yet
    assert len(notifier.texts) == 1

    for _ in range(4):
        s.run_cycle()  # tenth consecutive skip: re-alert with new count
    assert len(notifier.texts) == 2
    assert "10" in notifier.texts[1]["text"]

    # All attempts landed in the JSONL.
    assert len(s.load_results_since(0)) == 10


def test_metering_active_counts_as_unhealthy(tmp_path):
    now = time.time()
    docs = healthy_docs(now)
    docs["/mon/search_rt/1/compute/0"] = {
        "ts_wall_unix": now, "c1_metering_active": 1,
    }
    cfg = make_config(tmp_path)
    s, _ = make_bot(cfg, FakeStore(docs), FakeDash(now), now=now)
    ok, reason, _live = s.check_health()
    assert not ok and "s1g0" in reason


def test_c2_mute_blocks_injections_until_it_expires(tmp_path):
    # elevation calibration mutes C2 while it slews the dishes (2026-12-03)
    now = time.time()
    docs = healthy_docs(now)
    docs["/cmd/c2/mute"] = {"until_unix": now + 600, "reason": "elevation cal"}
    cfg = make_config(tmp_path)
    s, _ = make_bot(cfg, FakeStore(docs), FakeDash(now), now=now)
    ok, reason, _live = s.check_health()
    assert not ok and reason.startswith("c2_muted")
    docs["/cmd/c2/mute"] = {"until_unix": now - 1}
    s, _ = make_bot(cfg, FakeStore(docs), FakeDash(now), now=now)
    ok, reason, _live = s.check_health()
    assert ok, reason


# ---------------------------------------------------------------------------
# K freshness
# ---------------------------------------------------------------------------


def test_missing_k_triggers_recalibration(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    dash = FakeDash(now)  # no entries
    s, _ = make_bot(cfg, FakeStore(healthy_docs(now)), dash, now=now)
    usable, info = s.ensure_k_fresh(1000.0)
    assert usable
    assert info["recalibrated"]
    assert "no_k" in info["recal_reasons"]
    assert len(dash.calibrate_calls) == 1
    assert float(dash.calibrate_calls[0]["dm_pc_cm3"]) == 1000.0


def test_stale_k_triggers_recalibration(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    b, entry = fresh_entry(now, 500.0, age_s=90000.0)  # > 24 h
    dash = FakeDash(now, {b: entry})
    s, _ = make_bot(cfg, FakeStore(healthy_docs(now)), dash, now=now)
    usable, info = s.ensure_k_fresh(500.0)
    assert usable
    assert info["recalibrated"]
    assert any(r.startswith("stale") for r in info["recal_reasons"])


def test_weights_newer_than_k_triggers_recalibration(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    wdir = tmp_path / "weights_applied"
    wdir.mkdir()
    wfile = wdir / "beamformer_weights_sb00.dat"
    wfile.write_bytes(b"x")
    b, entry = fresh_entry(now, 1000.0, age_s=600.0)  # fresh by age
    os.utime(wfile, (now - 60, now - 60))  # weights applied after the cal
    dash = FakeDash(now, {b: entry})
    s, _ = make_bot(cfg, FakeStore(healthy_docs(now)), dash, now=now)
    usable, info = s.ensure_k_fresh(1000.0)
    assert usable
    assert info["recalibrated"]
    assert "weights_newer_than_k" in info["recal_reasons"]

    # Recal stamped the entry at now: a second cycle must NOT re-probe.
    usable, info = s.ensure_k_fresh(1000.0)
    assert usable and not info["recalibrated"]


def test_weights_older_than_k_do_not_trigger_recalibration(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    wdir = tmp_path / "weights_applied"
    wdir.mkdir()
    wfile = wdir / "beamformer_weights_sb00.dat"
    wfile.write_bytes(b"x")
    os.utime(wfile, (now - 7200, now - 7200))
    b, entry = fresh_entry(now, 1000.0, age_s=600.0)  # cal after weights
    dash = FakeDash(now, {b: entry})
    s, _ = make_bot(cfg, FakeStore(healthy_docs(now)), dash, now=now)
    usable, info = s.ensure_k_fresh(1000.0)
    assert usable and not info["recalibrated"]


def test_fresh_k_is_not_recalibrated_and_dec_baseline_adopted(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    b, entry = fresh_entry(now, 1500.0, age_s=600.0)
    dash = FakeDash(now, {b: entry})
    s, _ = make_bot(cfg, FakeStore(healthy_docs(now)), dash, now=now)
    usable, info = s.ensure_k_fresh(1500.0)
    assert usable and not info["recalibrated"]
    assert dash.calibrate_calls == []
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["k_calibration_dec"][b] == pytest.approx(71.63)


def test_dec_change_triggers_recalibration(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    b, entry = fresh_entry(now, 2000.0, age_s=600.0)
    dash = FakeDash(now, {b: entry})
    # K was measured at dec 16.27 per the bot's own provenance.
    (tmp_path / "state.json").write_text(json.dumps({
        "k_calibration_dec": {b: 16.27},
    }))
    s, _ = make_bot(cfg, FakeStore(healthy_docs(now)), dash, now=now)
    usable, info = s.ensure_k_fresh(2000.0)
    assert usable and info["recalibrated"]
    assert any(r.startswith("dec_changed") for r in info["recal_reasons"])
    # Provenance updated to the current dec.
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["k_calibration_dec"][b] == pytest.approx(71.63)


def test_recal_failure_yields_fire_failed_cycle(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)

    class DeadDash(FakeDash):
        def post(self, url, fields):
            if url.endswith("/control/inject_calibrate"):
                self.calibrate_calls.append(dict(fields))
                return 500, {"ok": False, "error": "boom"}
            return super().post(url, fields)

    dash = DeadDash(now)
    s, _ = make_bot(cfg, FakeStore(healthy_docs(now)), dash, now=now)
    rec = s.run_cycle()
    assert rec["outcome"] == Outcome.FIRE_FAILED
    assert dash.inject_calls == []


# ---------------------------------------------------------------------------
# Parameter picking
# ---------------------------------------------------------------------------


def test_picked_params_respect_bounds(tmp_path):
    cfg = make_config(tmp_path)
    s = InjectBot(cfg, store=FakeStore(), notifier=FakeNotifier(),
                       http_post_form=lambda *a: (200, {"ok": True}),
                       http_get=lambda *a: (200, {"ok": True, "entries": []}),
                       rng=random.Random(7))
    for _ in range(200):
        p = s._pick_params()
        assert p["dm_pc_cm3"] in cfg.dm_choices
        assert cfg.target_snr_min <= p["target_snr"] <= cfg.target_snr_max
        assert abs(p["l_rad"]) <= cfg.lm_max_rad
        assert abs(p["m_rad"]) <= cfg.lm_max_rad
        assert p["width_samples"] in cfg.width_choices
        assert p["width_search_samples"] == pytest.approx(
            search_samples(p["width_samples"]), rel=1e-6)



def test_euclidean_target_snr_distribution(tmp_path):
    # 2026-12-04: N(>S) ~ S^-1.5 from 8.5 to 25 (user request)
    cfg = make_config(tmp_path, target_snr_min=8.5, target_snr_max=25.0,
                      target_snr_distribution="euclidean")
    assert cfg.target_snr_distribution == "euclidean"
    rng = random.Random(3)
    draws = [isent.sample_target_snr(rng, 8.5, 25.0, "euclidean")
             for _ in range(40000)]
    assert min(draws) >= 8.5 and max(draws) <= 25.0
    a = (25.0 / 8.5) ** -1.5

    def frac_above(x):          # truncated Euclidean survival function
        return ((x / 8.5) ** -1.5 - a) / (1.0 - a)

    for x in (9.5, 12.0, 15.0, 20.0):
        got = sum(1 for d in draws if d > x) / len(draws)
        assert got == pytest.approx(frac_above(x), abs=0.01)
    draws.sort()
    assert draws[len(draws) // 2] == pytest.approx(11.96, abs=0.1)
    # the bot's own picks follow it and stay inside the window
    s = InjectBot(cfg, store=FakeStore(), notifier=FakeNotifier(),
                  http_post_form=lambda *a: (200, {"ok": True}),
                  http_get=lambda *a: (200, {"ok": True, "entries": []}),
                  rng=random.Random(5))
    picks = [s._pick_params()["target_snr"] for _ in range(400)]
    assert all(8.5 <= p <= 25.0 for p in picks)
    assert 0.35 < sum(1 for p in picks if p < 11) / len(picks) < 0.55
    with pytest.raises(ValueError):
        make_config(tmp_path, target_snr_distribution="lognormal")
    # default stays uniform
    assert make_config(tmp_path).target_snr_distribution == "uniform"


def test_faint_misses_do_not_touch_the_miss_streak(tmp_path):
    cfg = make_config(tmp_path, miss_alert_streak=2, miss_streak_snr_min=15.0)
    s = InjectBot(cfg, store=FakeStore(), notifier=FakeNotifier(),
                  http_post_form=lambda *a: (200, {"ok": True}),
                  http_get=lambda *a: (200, {"ok": True, "entries": []}),
                  rng=random.Random(5))
    miss = Outcome.MISSED_SEARCH_OR_C1
    s._update_streaks_and_escalate({"outcome": miss, "target_snr": 18.0,
                                    "inj_id": "a"})
    assert s._load_state()["miss_streak"] == 1
    for i in range(5):          # faint misses: streak frozen, no alert
        s._update_streaks_and_escalate({"outcome": miss, "target_snr": 9.0,
                                        "inj_id": f"f{i}"})
    assert s._load_state()["miss_streak"] == 1
    assert not [t for t in s._notifier.texts if "ATTENTION" in t["text"]]
    s._update_streaks_and_escalate({"outcome": Outcome.MISSED_C2,
                                    "target_snr": 22.0, "inj_id": "b"})
    att = [t for t in s._notifier.texts if "ATTENTION" in t["text"]]
    assert len(att) == 1 and "`a`, `b`" in att[0]["text"]


def test_summary_reports_completeness_by_target_snr(tmp_path):
    cfg = make_config(tmp_path)
    s = InjectBot(cfg, store=FakeStore(), notifier=FakeNotifier(),
                  http_post_form=lambda *a: (200, {"ok": True}),
                  http_get=lambda *a: (200, {"ok": True, "entries": []}),
                  rng=random.Random(5))
    rows = [{"outcome": Outcome.RECOVERED, "target_snr": 16.0},
            {"outcome": Outcome.MISSED_C2, "target_snr": 16.5},
            {"outcome": Outcome.MISSED_SEARCH_OR_C1, "target_snr": 9.0},
            {"outcome": Outcome.RECOVERED, "target_snr": 10.2},
            {"outcome": Outcome.NOT_SEARCHING, "target_snr": 12.5}]
    st = s.compute_summary_stats(rows)
    assert st["by_target_snr"] == {"15-20": {"injected": 2, "recovered": 1},
                                   "<9.5": {"injected": 1, "recovered": 0},
                                   "9.5-11": {"injected": 1, "recovered": 1}}
    assert "per target S/N: <9.5: 0/1 | 9.5-11: 1/1 | 15-20: 1/2" in s._summary_text(st)

# ---------------------------------------------------------------------------
# Full cycles: recovery + attribution
# ---------------------------------------------------------------------------


def _run_recovered_cycle(tmp_path, *, keep=True, c3_written=True, ncubes=8):
    now = time.time()
    cfg = make_config(tmp_path)
    dash = FakeDash(now)
    for dm in cfg.dm_choices:
        bb, ee = fresh_entry(now, dm, age_s=100.0)
        dash.k_entries[bb] = ee
    store = FakeStore(healthy_docs(now))
    notifier = FakeNotifier()
    s, clock = make_bot(cfg, store, dash, notifier, now=now)

    fired = {}
    orig_post = dash.post

    def post_and_land(url, fields):
        status, doc = orig_post(url, fields)
        if url.endswith("/control/inject") and doc.get("ok"):
            inj_id = fields["inj_id"]
            dm = float(fields["dm_pc_cm3"])
            add_match_doc(store, inj_id, dm=dm,
                          l=float(fields["l_rad"]),
                          m=float(fields["m_rad"]))
            add_event(tmp_path, cfg, "260807test", inj_id,
                      keep=keep, c3_written=c3_written, ncubes=ncubes)
            # Event dir mtime must be >= fired_at - 60 (it is: just made).
            fired["inj_id"] = inj_id
        return status, doc

    s._http_post_form = post_and_land
    rec = s.run_cycle()
    return rec, notifier, dash, fired


def test_recovered_cycle_end_to_end(tmp_path):
    rec, notifier, dash, fired = _run_recovered_cycle(tmp_path)
    assert rec["outcome"] == Outcome.RECOVERED
    assert rec["event"] == "260807test"
    assert rec["cubes"] == 8
    assert rec["c3_decision"] == "KEEP"
    assert rec["inj_id"] == fired["inj_id"]
    assert rec["inj_id"].startswith("inj_")
    assert len(rec["inj_id"]) == 15  # inj_DDMMYY_HHMM
    assert rec["inj_id"][8:10] == "26"  # two-digit year present
    assert rec["snr_ratio"] == pytest.approx(19.0 / 20.0)
    assert rec["offset_arcsec"] == pytest.approx(
        1e-4 * 180 / math.pi * 3600, rel=1e-6)
    # allow_bright must never be sent.
    assert all("allow_bright" not in c for c in dash.inject_calls)
    # One Slack text (the sent message), then an in-place edit of it.
    assert len(notifier.texts) == 1
    assert "injection sent" in notifier.texts[0]["text"]
    assert "awaiting recovery" in notifier.texts[0]["text"]
    assert "(l,m)" in notifier.texts[0]["text"]
    assert len(notifier.updates) == 1
    up = notifier.updates[0]
    assert up["ts"] == "ts1"
    assert "awaiting recovery" not in up["text"]
    att = up["attachments"][0]
    assert att["color"] == "#2E7D32"  # green bar for recovered
    body = att["text"]
    # Outcome line links the event to its dashboard burst page, and
    # holds SNR/DM/offset. No emojis, no C3, no found-by; cube count
    # absent when complete (8/8).
    assert "/bursts/260807test|260807test>" in body
    assert "recovered ->" in body and "SNR" in body and "DM" in body
    assert "offset" in body and "arcsec" in body
    assert "cubes" not in body
    assert "C3" not in body and "found by" not in body


def test_incomplete_cubes_surface_in_outcome_line(tmp_path):
    rec, notifier, _, _ = _run_recovered_cycle(tmp_path, ncubes=6)
    assert rec["outcome"] == Outcome.RECOVERED
    assert "cubes 6/8" in notifier.updates[0]["attachments"][0]["text"]


def test_c3_reject_is_missed_c3(tmp_path):
    rec, notifier, _, _ = _run_recovered_cycle(tmp_path, keep=False)
    assert rec["outcome"] == Outcome.MISSED_C3
    # Edit shows the red outcome; no per-miss alert.
    assert "ANOMALY" in notifier.updates[0]["attachments"][0]["text"]
    assert notifier.updates[0]["attachments"][0]["color"] == "#C62828"
    assert len(notifier.texts) == 1


def test_c3_pending_still_counts_recovered(tmp_path):
    # C3 decision not yet written: still a recovery (C3 always keeps
    # injections; its verdict is deliberately absent from the line).
    rec, notifier, _, _ = _run_recovered_cycle(tmp_path, c3_written=False)
    assert rec["outcome"] == Outcome.RECOVERED
    body = notifier.updates[0]["attachments"][0]["text"]
    assert "recovered ->" in body and "260807test" in body


def test_no_match_doc_is_missed_search_or_c1(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path, miss_alert_streak=5)
    dash = FakeDash(now)
    for dm in cfg.dm_choices:
        b, e = fresh_entry(now, dm, age_s=100.0)
        dash.k_entries[b] = e
    notifier = FakeNotifier()
    s, _ = make_bot(
        cfg, FakeStore(healthy_docs(now)), dash, notifier, now=now)
    rec = s.run_cycle()
    assert rec["outcome"] == Outcome.MISSED_SEARCH_OR_C1
    # Edit carries the red outcome line; a single miss posts NO alert
    # (misses must never be double-countable in the channel).
    up = notifier.updates[0]
    assert "NOT recovered" in up["attachments"][0]["text"]
    assert up["attachments"][0]["color"] == "#C62828"
    assert len(notifier.texts) == 1  # only the sent message

    # Five consecutive misses -> exactly ONE attention message.
    for _ in range(4):
        s.run_cycle()
    attention = [t for t in notifier.texts if "ATTENTION" in t["text"]]
    assert len(attention) == 1
    assert "5 consecutive test injections missed" in attention[0]["text"]
    assert "inj_" in attention[0]["text"]

    # Streak continues: no repeat until the next threshold multiple.
    s.run_cycle()
    attention = [t for t in notifier.texts if "ATTENTION" in t["text"]]
    assert len(attention) == 1

    for _ in range(4):
        s.run_cycle()  # 10 consecutive misses: re-alert
    attention = [t for t in notifier.texts if "ATTENTION" in t["text"]]
    assert len(attention) == 2
    assert "10 consecutive test injections missed" in attention[1]["text"]


def test_match_without_event_is_missed_c2(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    dash = FakeDash(now)
    for dm in cfg.dm_choices:
        b, e = fresh_entry(now, dm, age_s=100.0)
        dash.k_entries[b] = e
    store = FakeStore(healthy_docs(now))
    notifier = FakeNotifier()
    s, _ = make_bot(cfg, store, dash, notifier, now=now)

    orig_post = dash.post

    def post_and_match_only(url, fields):
        status, doc = orig_post(url, fields)
        if url.endswith("/control/inject") and doc.get("ok"):
            add_match_doc(store, fields["inj_id"],
                          dm=float(fields["dm_pc_cm3"]))
        return status, doc

    s._http_post_form = post_and_match_only
    rec = s.run_cycle()
    assert rec["outcome"] == Outcome.MISSED_C2
    assert rec["observed_snr"] == pytest.approx(19.0)
    assert "lost at C2" in notifier.updates[0]["attachments"][0]["text"]
    assert len(notifier.texts) == 1  # no per-miss alert


def test_guard_rejection_is_classified(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    dash = FakeDash(now)
    for dm in cfg.dm_choices:
        b, e = fresh_entry(now, dm, age_s=100.0)
        dash.k_entries[b] = e
    dash.inject_response = (400, {
        "ok": False,
        "error": "predicted SNR 41 above the imager-safe ceiling",
    })
    s, _ = make_bot(cfg, FakeStore(healthy_docs(now)), dash, now=now)
    rec = s.run_cycle()
    assert rec["outcome"] == Outcome.GUARD_REJECTED


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _rows_for_summary(now):
    return [
        {"ts_unix": now - 1000 * i, "outcome": o, "dm_pc_cm3": dm,
         "target_snr": 20.0, "observed_snr": 19.0, "snr_ratio": 0.95,
         "offset_arcsec": 15.0, "delta_dm_pc_cm3": 2.0}
        for i, (o, dm) in enumerate([
            (Outcome.RECOVERED, 500.0),
            (Outcome.RECOVERED, 1000.0),
            (Outcome.MISSED_SEARCH_OR_C1, 1500.0),
            (Outcome.MISSED_C2, 2000.0),
            (Outcome.NOT_SEARCHING, None),
        ])
    ]


def test_summary_stats_counts_and_attribution(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    s = InjectBot(cfg, store=FakeStore(), notifier=FakeNotifier(),
                       http_post_form=lambda *a: (200, {}),
                       http_get=lambda *a: (200, {}))
    stats = s.compute_summary_stats(_rows_for_summary(now))
    assert stats["injected"] == 4
    assert stats["recovered"] == 2
    assert stats["by_outcome"][Outcome.MISSED_C2] == 1
    assert stats["by_dm"]["500"] == {"injected": 1, "recovered": 1}
    assert stats["by_dm"]["1500"] == {"injected": 1, "recovered": 0}
    # Ratios are a true median over RECOVERED shots only.
    assert stats["snr_ratio_median"] == pytest.approx(0.95)
    text = s._summary_text(stats)
    assert "4 injected, 2 recovered" in text
    assert "missed_search_or_c1" in text.replace(" ", "_") or "missed" in text


def test_summary_plots_render_as_separate_figures(tmp_path):
    pytest.importorskip("matplotlib")
    now = time.time()
    cfg = make_config(tmp_path)
    s = InjectBot(cfg, store=FakeStore(), notifier=FakeNotifier(),
                       http_post_form=lambda *a: (200, {}),
                       http_get=lambda *a: (200, {}))
    out_dir = tmp_path / "plots"
    figures = s.render_summary_plots(_rows_for_summary(now), out_dir)
    names = sorted(p.name for p, _ in figures)
    assert names == ["accuracy.png", "outcomes.png", "snr_recovery.png"]
    for p, title in figures:
        assert p.stat().st_size > 10_000
        assert "UTC" in title  # date range in every figure title


def test_daily_summary_once_per_day_gate(tmp_path):
    pytest.importorskip("matplotlib")
    now = time.time()
    cfg = make_config(tmp_path, summary_hour_utc=0)  # always past the hour
    notifier = FakeNotifier()
    s, _ = make_bot(
        cfg, FakeStore(healthy_docs(now)), FakeDash(now), notifier, now=now)
    for r in _rows_for_summary(now):
        s._append_result(r)
    assert s.summary_due()
    result = s.post_daily_summary()
    assert result["ok"]
    assert result["n_uploaded"] == 3
    # Stats text posted top-level; every figure threaded under it.
    assert "injected" in notifier.texts[-1]["text"]
    assert len(notifier.files) == 3
    summary_ts = f"ts{len(notifier.texts)}"
    assert all(f["thread_ts"] == summary_ts for f in notifier.files)
    assert not s.summary_due()  # stamped for today


# ---------------------------------------------------------------------------
# Drift checks against the dashboard module (source-level, no import).
# ---------------------------------------------------------------------------


def test_mirrored_constants_match_dashboard_source():
    src = open(os.path.join(
        REPO_ROOT, "tools", "dashboard", "dsa_monitor",
        "inject_calibration.py")).read()
    assert f'MATCH_EVENT_PREFIX: str = "{isent.MATCH_EVENT_PREFIX}"' in src
    assert f"DM_BUCKET_PC_CC: float = {isent.DM_BUCKET_PC_CC:.1f}" in src
    assert (
        f"DEFAULT_CALIBRATION_WIDTH: int = "
        f"{isent.CALIBRATION_WIDTH_SAMPLES}" in src
    )
    assert f"DEFAULT_CORR_FAST_MAX_AGE_S" in src
    # The bot's ceiling assumptions: guard constant present and the
    # config default target range sits below it.
    assert "IMAGER_SAFE_OBSERVED_SNR: float = 30.0" in src
    assert InjectBotConfig().target_snr_max < 30.0


def test_bucket_key_matches_dashboard_examples():
    assert bucket_key(500.0) == "dm0500"
    assert bucket_key(1000.0) == "dm1000"
    assert bucket_key(1500.0) == "dm1500"
    assert bucket_key(2000.0) == "dm2000"
    assert bucket_key(1024.0) == "dm1000"


def test_bucket_key_is_width_aware_without_legacy_collision():
    # Reference width keeps the bare key: the live store (all w=4)
    # needs no migration and a wide-width probe can never overwrite it.
    assert bucket_key(500.0, CALIBRATION_WIDTH_SAMPLES) == "dm0500"
    assert bucket_key(500.0) == bucket_key(500.0, 4)
    # Other widths get their own bucket...
    assert bucket_key(500.0, 32) == "dm0500@w0032"
    assert bucket_key(1500.0, 512) == "dm1500@w0512"
    # ...and must NOT use the legacy "_w" infix, whose entries the
    # dashboard's is_legacy_bucket() hides from lookup.
    assert "_w" not in bucket_key(500.0, 32)
    for w in DEFAULT_WIDTH_CHOICES:
        assert "_w" not in bucket_key(500.0, w)
    with pytest.raises(ValueError):
        bucket_key(500.0, 0)


def test_search_samples_conversion():
    assert search_samples(NATIVE_PER_SEARCH_SAMPLE) == 1.0
    assert search_samples(512) == 16.0
    # The default grid spans the shippable boxcar octaves and nothing
    # above the C1->C2 cap.
    for w in DEFAULT_WIDTH_CHOICES:
        assert search_samples(w) <= MAX_C1C2_WIDTH_SEARCH_SAMPLES


def test_parse_width_choices_backcompat_and_cap():
    # No width keys at all -> the multi-width default.
    assert _parse_width_choices({}) == DEFAULT_WIDTH_CHOICES
    # Legacy config with only the scalar -> single width, unchanged.
    assert _parse_width_choices({"width_samples": 4}) == (4,)
    # Sorted + de-duplicated.
    assert _parse_width_choices(
        {"width_choices": [128, 32, 32]}) == (32, 128)
    # Above the C1->C2 cap is dropped: C2 never receives those
    # candidates, so injecting there only manufactures misses.
    over = (MAX_C1C2_WIDTH_SEARCH_SAMPLES + 1) * NATIVE_PER_SEARCH_SAMPLE
    assert _parse_width_choices(
        {"width_choices": [32, over]}) == (32,)
    with pytest.raises(ValueError):
        _parse_width_choices({"width_choices": [over]})
    with pytest.raises(ValueError):
        _parse_width_choices({"width_choices": [0]})


def test_round_robin_visits_every_dm_width_pair(tmp_path):
    cfg = make_config(
        tmp_path, dm_choices=[500.0, 1000.0], width_choices=[32, 128])
    s = InjectBot(cfg, store=FakeStore(), notifier=FakeNotifier(),
                  http_post_form=lambda *a: (200, {"ok": True}),
                  http_get=lambda *a: (200, {"ok": True, "entries": []}),
                  rng=random.Random(7))
    grid = {(dm, w) for dm in cfg.dm_choices for w in cfg.width_choices}
    seen = []
    for _ in range(len(grid)):
        p = s._pick_params()
        seen.append((p["dm_pc_cm3"], p["width_samples"]))
    # One full pass covers the grid exactly once -- uniform random
    # sampling would leave pairs unvisited (and their K stale).
    assert set(seen) == grid
    assert len(set(seen)) == len(seen)
    # ...and it wraps.
    p = s._pick_params()
    assert (p["dm_pc_cm3"], p["width_samples"]) == seen[0]


def test_summary_includes_width_breakdown(tmp_path):
    cfg = make_config(tmp_path)
    s = InjectBot(cfg, store=FakeStore(), notifier=FakeNotifier(),
                  http_post_form=lambda *a: (200, {"ok": True}),
                  http_get=lambda *a: (200, {"ok": True, "entries": []}))
    rows = [
        {"outcome": Outcome.RECOVERED, "dm_pc_cm3": 500.0,
         "width_samples": 32, "snr_ratio": 1.02},
        {"outcome": Outcome.RECOVERED, "dm_pc_cm3": 500.0,
         "width_samples": 32, "snr_ratio": 0.98},
        {"outcome": Outcome.MISSED_SEARCH_OR_C1, "dm_pc_cm3": 1000.0,
         "width_samples": 512},
        {"outcome": Outcome.RECOVERED, "dm_pc_cm3": 1000.0,
         "width_samples": 512, "snr_ratio": 0.71},
    ]
    stats = s.compute_summary_stats(rows)
    assert stats["by_width"]["32"] == {"injected": 2, "recovered": 2}
    assert stats["by_width"]["512"] == {"injected": 2, "recovered": 1}
    assert stats["snr_ratio_median_by_width"]["512"] == 0.71
    assert stats["missed_widths"][Outcome.MISSED_SEARCH_OR_C1] == ["512"]
    text = s._summary_text(stats)
    assert "per width (native, boxcar)" in text
    assert "w32 (~1 sa): 2/2" in text
    assert "w512 (~16 sa): 1/2" in text
    # The per-width observed/target line is the calibration health
    # check: a width sitting away from 1.0 has a bad bucket.
    assert "observed/target by width:" in text
    assert "w512: 0.71" in text
    # A miss names its width, not just its DM.
    assert "DM 1000/w512" in text


def test_missed_c2_names_holdoff_suspect(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    dash = FakeDash(now)
    for dm in cfg.dm_choices:
        b, e = fresh_entry(now, dm, age_s=100.0)
        dash.k_entries[b] = e
    store = FakeStore(healthy_docs(now))
    notifier = FakeNotifier()
    s, _ = make_bot(cfg, store, dash, notifier, now=now)
    # A trigger fired 5 s before our shot: the classic holdoff swallow.
    s._c2_trigger_reader = lambda t0, t1: [(now - 5.0, "260809twnm")]

    orig_post = dash.post

    def post_and_match_only(url, fields):
        status, doc = orig_post(url, fields)
        if url.endswith("/control/inject") and doc.get("ok"):
            add_match_doc(store, fields["inj_id"],
                          dm=float(fields["dm_pc_cm3"]))
        return status, doc

    s._http_post_form = post_and_match_only
    rec = s.run_cycle()
    assert rec["outcome"] == Outcome.MISSED_C2
    assert rec["holdoff_suspect"] == "260809twnm"
    body = notifier.updates[0]["attachments"][0]["text"]
    assert "30 s post-trigger holdoff after `260809twnm`" in body
    assert "19.0 sigma" in body  # fake matcher's observed_snr


def test_post_calibration_settle_before_shot(tmp_path):
    # A recalibration must be followed by the settle sleep (the probe's
    # trigger holdoff would otherwise demote the shot to log_only).
    now = time.time()
    # Pin to ONE (DM, width) bucket so the second cycle revisits it:
    # the round-robin would otherwise move to a different bucket, whose
    # missing K legitimately triggers another recal.
    cfg = make_config(
        tmp_path, post_calibration_settle_s=90.0,
        dm_choices=[1000.0], width_choices=[32])
    dash = FakeDash(now)  # no K entries -> recal fires
    s, _ = make_bot(cfg, FakeStore(healthy_docs(now)), dash, now=now)
    sleeps = []
    s._sleep = lambda sec: sleeps.append(sec)
    s.run_cycle()
    assert len(dash.calibrate_calls) == 1
    assert 90.0 in sleeps
    # Fresh K -> no recal -> no settle sleep.
    sleeps.clear()
    s.run_cycle()
    assert not dash.calibrate_calls[1:]
    assert 90.0 not in sleeps


# ---------------------------------------------------------------------------
# Startup crash-loop guard
# ---------------------------------------------------------------------------


def test_last_attempt_unix_reads_jsonl_tail(tmp_path):
    cfg = make_config(tmp_path)
    s = InjectBot(cfg, store=FakeStore(), notifier=FakeNotifier(),
                  http_post_form=lambda *a: (200, {}),
                  http_get=lambda *a: (200, {}))
    assert s._last_attempt_unix() is None  # no file yet
    now = time.time()
    s._append_result({"ts_unix": now - 100, "outcome": Outcome.RECOVERED})
    s._append_result({"ts_unix": now - 5, "outcome": Outcome.MISSED_C2})
    assert s._last_attempt_unix() == pytest.approx(now - 5)


# ---------------------------------------------------------------------------
# Recalibration sanity guard — a railed probe must not poison K
# ---------------------------------------------------------------------------


def test_recal_guard_rejects_anomalous_probe(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    b, entry = fresh_entry(now, 2000.0, k=76282.0, age_s=90000.0)  # stale
    dash = FakeDash(now, {b: entry})
    dash.calibrate_k = 645815.0        # railed probe: x8.5 jump
    store = FakeStore(healthy_docs(now))
    s, _ = make_bot(cfg, store, dash, now=now)
    usable, info = s.ensure_k_fresh(2000.0)
    assert usable
    assert info["recal_anomalous"] is True
    assert info["rejected_K"] == 645815.0
    assert info["K"] == 76282.0        # shot proceeds on the previous K
    # The poisoned etcd entry was overwritten with the restored one.
    key, restored = store.put_calls[-1]
    assert key.endswith("/dm2000")
    assert restored["K"] == 76282.0
    assert restored["actor"] == "inject_bot_recal_guard"
    # Stamped fresh: the next cycle must not immediately re-probe.
    assert restored["last_calibrated_at_unix"] >= now


def _reject_then_restore(tmp_path, now, first_k):
    """First recal of a stale dm2000 K=76282 bucket reports ``first_k``; the guard rejects it.
    Returns (bot, dash, store, bucket) with the restored entry back in the fake dashboard and
    aged stale again, as etcd would serve it at the next recal."""
    cfg = make_config(tmp_path)
    b, entry = fresh_entry(now, 2000.0, k=76282.0, age_s=90000.0)
    dash = FakeDash(now, {b: entry})
    dash.calibrate_k = first_k
    store = FakeStore(healthy_docs(now))
    s, _ = make_bot(cfg, store, dash, now=now)
    usable, info = s.ensure_k_fresh(2000.0)
    assert usable and info["recal_anomalous"] is True
    restored = store.put_calls[-1][1]
    assert restored["K"] == 76282.0 and restored["rejected_K"] == first_k
    dash.k_entries[b] = dict(restored, last_calibrated_at_unix=now - 90000.0)
    return s, dash, store, b


def test_recal_guard_accepts_a_repeat_of_the_rejected_k(tmp_path):
    """2026-12-04 dm0500@w0064: the guard kept a poisoned K (178k) and rejected the correct one
    (783k) on every recal. A repeat probe that reproduces the rejected K must be accepted."""
    now = time.time()
    s, dash, store, b = _reject_then_restore(tmp_path, now, 645815.0)
    n_puts = len(store.put_calls)
    dash.calibrate_k = 700000.0        # within 25 % of the rejected 645815
    usable, info = s.ensure_k_fresh(2000.0)
    assert usable
    assert info.get("recal_confirmed_repeat") is True
    assert "recal_anomalous" not in info
    assert info["K"] == 700000.0       # the probe's own entry stands
    assert len(store.put_calls) == n_puts   # nothing restored over it
    assert "rejected_K" not in dash.k_entries[b]


def test_recal_guard_rejects_a_second_unrelated_jump(tmp_path):
    now = time.time()
    s, dash, store, b = _reject_then_restore(tmp_path, now, 645815.0)
    dash.calibrate_k = 2000000.0       # neither near 76282 nor near 645815
    usable, info = s.ensure_k_fresh(2000.0)
    assert usable
    assert info["recal_anomalous"] is True
    assert info["K"] == 76282.0
    restored = store.put_calls[-1][1]
    assert restored["K"] == 76282.0
    assert restored["rejected_K"] == 2000000.0   # the newest rejection is remembered


def test_recal_guard_accepts_normal_shift(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    b, entry = fresh_entry(now, 1000.0, k=140000.0, age_s=90000.0)
    dash = FakeDash(now, {b: entry})
    dash.calibrate_k = 168000.0        # +20%: normal probe scatter
    store = FakeStore(healthy_docs(now))
    s, _ = make_bot(cfg, store, dash, now=now)
    usable, info = s.ensure_k_fresh(1000.0)
    assert usable
    assert "recal_anomalous" not in info
    assert info["K"] == 168000.0
    assert store.put_calls == []


# ---------------------------------------------------------------------------
# missed_c2 diagnosis: cube-dump DISCARD vs holdoff
# ---------------------------------------------------------------------------


def _match_only_dash(s, dash, store):
    orig_post = dash.post

    def post_and_match_only(url, fields):
        status, doc = orig_post(url, fields)
        if url.endswith("/control/inject") and doc.get("ok"):
            add_match_doc(store, fields["inj_id"],
                          dm=float(fields["dm_pc_cm3"]))
        return status, doc

    s._http_post_form = post_and_match_only


def test_missed_c2_names_cube_discard(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    dash = FakeDash(now)
    for dm in cfg.dm_choices:
        b, e = fresh_entry(now, dm, age_s=100.0)
        dash.k_entries[b] = e
    store = FakeStore(healthy_docs(now))
    notifier = FakeNotifier()
    s, _ = make_bot(cfg, store, dash, notifier, now=now)
    # C2 triggered on the shot itself (same DM as fired), then
    # discarded the archive when only 1/8 cube dumps arrived.
    fired_dm = {}
    s._c2_trigger_reader = (
        lambda t0, t1: [(now + 5.0, "260812abcd",
                         fired_dm.get("dm", -1.0) + 3.0)])
    s._c2_discard_reader = (
        lambda t0, t1: [(now + 365.0, "260812abcd", "1/8")])
    _match_only_dash(s, dash, store)
    orig = s._http_post_form

    def capture_dm(url, fields):
        if url.endswith("/control/inject"):
            fired_dm["dm"] = float(fields["dm_pc_cm3"])
        return orig(url, fields)

    s._http_post_form = capture_dm
    rec = s.run_cycle()
    assert rec["outcome"] == Outcome.MISSED_C2
    assert rec["discarded_event"] == "260812abcd"
    assert rec["discarded_cubes"] == "1/8"
    assert "holdoff_suspect" not in rec
    body = notifier.updates[0]["attachments"][0]["text"]
    assert "discarded when only 1/8 cube dumps arrived" in body
    assert "cube-dump delivery failure" in body


def test_missed_c2_own_trigger_is_not_a_holdoff_suspect(tmp_path):
    # The shot's own trigger (same DM, after fire) must never be blamed
    # as the holdoff suspect (2026-08-09 22:49 misdiagnosis).
    now = time.time()
    cfg = make_config(tmp_path)
    dash = FakeDash(now)
    for dm in cfg.dm_choices:
        b, e = fresh_entry(now, dm, age_s=100.0)
        dash.k_entries[b] = e
    store = FakeStore(healthy_docs(now))
    notifier = FakeNotifier()
    s, _ = make_bot(cfg, store, dash, notifier, now=now)
    fired_dm = {}

    def reader(t0, t1):
        return [(now + 5.0, "260812self", fired_dm.get("dm", -1.0))]

    s._c2_trigger_reader = reader
    s._c2_discard_reader = lambda t0, t1: []   # no DISCARD logged

    orig_post = dash.post

    def post_and_match_only(url, fields):
        status, doc = orig_post(url, fields)
        if url.endswith("/control/inject") and doc.get("ok"):
            fired_dm["dm"] = float(fields["dm_pc_cm3"])
            add_match_doc(store, fields["inj_id"],
                          dm=float(fields["dm_pc_cm3"]))
        return status, doc

    s._http_post_form = post_and_match_only
    rec = s.run_cycle()
    assert rec["outcome"] == Outcome.MISSED_C2
    assert "holdoff_suspect" not in rec
    assert "discarded_event" not in rec
    body = notifier.updates[0]["attachments"][0]["text"]
    assert "holdoff" not in body


# ---------------------------------------------------------------------------
# Daily janitor: prune the bot's own old injection cubes
# ---------------------------------------------------------------------------


def _mk_event_dir(root, name, inj_ids, *, is_injection=True, age_s=0.0,
                  cube_bytes=1000, ncubes=8):
    ev = root / name
    (ev / "Level3").mkdir(parents=True)
    (ev / "Level3" / f"{name}.json").write_text(json.dumps({
        "injection": {"is_injection": is_injection, "inj_ids": inj_ids},
    }))
    cubes = ev / "cubes"
    cubes.mkdir()
    for i in range(ncubes):
        (cubes / f"cube_s1_g0_{i}.npz").write_bytes(b"x" * cube_bytes)
    old = time.time() - age_s
    os.utime(ev, (old, old))
    return ev


def test_janitor_prunes_only_owned_old_injections(tmp_path):
    cfg = make_config(tmp_path)
    root = tmp_path / "candidates"
    old_bot = _mk_event_dir(root, "260810aaaa", ["inj_100826_0101"],
                            age_s=3 * 86400)
    old_probe = _mk_event_dir(root, "260810bbbb", ["cal_probe_dm500_w4_t1"],
                              age_s=3 * 86400)
    young_bot = _mk_event_dir(root, "260812cccc", ["inj_120826_0101"],
                              age_s=3600)
    campaign = _mk_event_dir(root, "260810dddd", ["campcal_dm0250_w04_x"],
                             age_s=3 * 86400)
    real = _mk_event_dir(root, "260810eeee", [], is_injection=False,
                         age_s=3 * 86400)
    mixed = _mk_event_dir(root, "260810ffff",
                          ["inj_100826_0202", "campcal_dm0250_w04_y"],
                          age_s=3 * 86400)
    s, _ = make_bot(cfg, FakeStore(healthy_docs(time.time())),
                    FakeDash(time.time()))
    out = s.cleanup_old_injection_cubes()
    assert out["removed"] == 2
    assert out["freed_bytes"] == 2 * 8 * 1000
    assert not (old_bot / "cubes").exists()
    assert not (old_probe / "cubes").exists()
    # JSON records survive for the pruned events.
    assert (old_bot / "Level3" / "260810aaaa.json").is_file()
    # Everything not owned-and-old keeps its cubes.
    for ev in (young_bot, campaign, real, mixed):
        assert (ev / "cubes").is_dir()


def test_janitor_respects_disable_and_cap(tmp_path):
    root = tmp_path / "candidates"
    for i in range(3):
        _mk_event_dir(root, f"26081{i}gggg", [f"inj_10082{i}_0101"],
                      age_s=3 * 86400)
    cfg = make_config(tmp_path, cleanup_enabled=False)
    s, _ = make_bot(cfg, FakeStore(healthy_docs(time.time())),
                    FakeDash(time.time()))
    assert s.cleanup_old_injection_cubes() == {"removed": 0,
                                               "freed_bytes": 0}
    cfg = make_config(tmp_path, cleanup_max_per_run=2)
    s, _ = make_bot(cfg, FakeStore(healthy_docs(time.time())),
                    FakeDash(time.time()))
    out = s.cleanup_old_injection_cubes()
    assert out["removed"] == 2


# ---------------------------------------------------------------------------
# K doctor: automatic restore of the last proven K
# ---------------------------------------------------------------------------


def _bot_for_doctor(tmp_path, dash, store):
    cfg = make_config(tmp_path)
    for dm in cfg.dm_choices:
        b, e = fresh_entry(now := time.time(), dm, age_s=100.0)
        dash.k_entries[b] = e
    s, _ = make_bot(cfg, store, dash, FakeNotifier(), now=time.time())
    return s


def test_k_doctor_records_proven_k_and_restores_after_blind_miss(tmp_path):
    now = time.time()
    dash = FakeDash(now)
    store = FakeStore(healthy_docs(now))
    s = _bot_for_doctor(tmp_path, dash, store)
    # A recovered shot at sane ratio proves the bucket's K.
    rec = {
        "outcome": Outcome.RECOVERED, "snr_ratio": 0.95,
        "dm_pc_cm3": 2000.0,
        "k_info": {"bucket": "dm2000", "K": 76282.0},
    }
    s._k_doctor(rec)
    assert s._load_state()["k_last_good"]["dm2000"] == 76282.0

    # Later the etcd K is poisoned (x8.8) and a shot vanishes.
    dash.k_entries["dm2000"]["K"] = 669405.0
    rec2 = {
        "outcome": Outcome.MISSED_SEARCH_OR_C1,
        "dm_pc_cm3": 2000.0,
        "k_info": {"bucket": "dm2000", "K": 669405.0},
    }
    s._k_doctor(rec2)
    assert rec2["k_doctor"] == "restored_last_good"
    key, restored = store.put_calls[-1]
    assert key.endswith("/dm2000")
    assert restored["K"] == 76282.0
    assert restored["actor"] == "inject_bot_k_doctor"


def test_k_doctor_leaves_consistent_k_alone(tmp_path):
    now = time.time()
    dash = FakeDash(now)
    store = FakeStore(healthy_docs(now))
    s = _bot_for_doctor(tmp_path, dash, store)
    s._k_doctor({
        "outcome": Outcome.RECOVERED, "snr_ratio": 1.1,
        "dm_pc_cm3": 1000.0,
        "k_info": {"bucket": "dm1000", "K": 140000.0},
    })
    # A miss with the etcd K within 3x of the proven value: not a K
    # problem — no write.
    dash.k_entries["dm1000"]["K"] = 168000.0
    rec = {
        "outcome": Outcome.MISSED_SEARCH_OR_C1,
        "dm_pc_cm3": 1000.0,
        "k_info": {"bucket": "dm1000", "K": 168000.0},
    }
    s._k_doctor(rec)
    assert rec["k_doctor"] == "k_consistent"
    assert store.put_calls == []


def test_k_doctor_inflated_ratio_triggers_restore(tmp_path):
    now = time.time()
    dash = FakeDash(now)
    store = FakeStore(healthy_docs(now))
    s = _bot_for_doctor(tmp_path, dash, store)
    s._k_doctor({
        "outcome": Outcome.RECOVERED, "snr_ratio": 1.0,
        "dm_pc_cm3": 500.0,
        "k_info": {"bucket": "dm0500", "K": 141000.0},
    })
    dash.k_entries["dm0500"]["K"] = 15000.0    # poisoned LOW (x9.4 faint)
    rec = {
        "outcome": Outcome.RECOVERED, "snr_ratio": 9.5,  # absurd recovery
        "dm_pc_cm3": 500.0,
        "k_info": {"bucket": "dm0500", "K": 15000.0},
    }
    s._k_doctor(rec)
    assert rec["k_doctor"] == "restored_last_good"
    assert store.put_calls[-1][1]["K"] == 141000.0
    # And the absurd-ratio shot must NOT overwrite the proven K.
    assert s._load_state()["k_last_good"]["dm0500"] == 141000.0


def test_k_doctor_no_proven_value_no_action(tmp_path):
    now = time.time()
    dash = FakeDash(now)
    store = FakeStore(healthy_docs(now))
    s = _bot_for_doctor(tmp_path, dash, store)
    rec = {
        "outcome": Outcome.MISSED_SEARCH_OR_C1,
        "dm_pc_cm3": 1500.0,
        "k_info": {"bucket": "dm1500", "K": 999999.0},
    }
    s._k_doctor(rec)
    assert "k_doctor" not in rec
    assert store.put_calls == []


# ---------------------------------------------------------------------------
# Degraded-fleet operation: one corr node down must not stop monitoring
# ---------------------------------------------------------------------------


def _fire_once(tmp_path, docs, **cfg_over):
    """Run one cycle far enough to reach (or refuse) the inject POST."""
    now = time.time()
    cfg = make_config(tmp_path, **cfg_over)
    dash = FakeDash(now)
    for dm in cfg.dm_choices:
        bb, ee = fresh_entry(now, dm, age_s=100.0)
        dash.k_entries[bb] = ee
    notifier = FakeNotifier()
    s, _ = make_bot(cfg, FakeStore(docs), dash, notifier, now=now)
    return s.run_cycle(), dash, notifier


def _docs_with_stale(now, *chgroups, age_s=49282.0):
    docs = healthy_docs(now)
    for cg in chgroups:
        docs[f"/mon/corr_rt/{cg}/corr_fast"] = {"ts_wall_unix": now - age_s}
    return docs


def test_one_stale_chgroup_is_degraded_not_unhealthy(tmp_path):
    # chgroup 0 == cn 3 == n03, the node whose DIMM took it down.
    now = time.time()
    s, _ = make_bot(
        make_config(tmp_path), FakeStore(_docs_with_stale(now, 0)),
        FakeDash(now), now=now,
    )
    ok, reason, live = s.check_health()
    assert ok
    assert "degraded" in reason and "chgroups=0" in reason
    assert live == tuple(range(1, 16))


def test_stale_chgroup_scopes_the_inject_post(tmp_path):
    now = time.time()
    rec, dash, notifier = _fire_once(tmp_path, _docs_with_stale(now, 0))
    assert rec["outcome"] != Outcome.NOT_SEARCHING
    assert len(dash.inject_calls) == 1
    assert dash.inject_calls[0]["chgroups"] == ",".join(
        str(c) for c in range(1, 16))
    assert rec["skipped_chgroups"] == [0]
    assert rec["chgroups"] == list(range(1, 16))
    assert "degraded fleet" in notifier.texts[0]["text"]
    assert "15/16" in notifier.texts[0]["text"]


def test_healthy_fleet_omits_the_chgroups_field(tmp_path):
    now = time.time()
    rec, dash, notifier = _fire_once(tmp_path, healthy_docs(now))
    assert len(dash.inject_calls) == 1
    assert "chgroups" not in dash.inject_calls[0]
    assert "skipped_chgroups" not in rec
    assert "degraded fleet" not in notifier.texts[0]["text"]


def test_two_stale_chgroups_still_skip_the_cycle(tmp_path):
    now = time.time()
    rec, dash, _ = _fire_once(tmp_path, _docs_with_stale(now, 0, 5))
    assert rec["outcome"] == Outcome.NOT_SEARCHING
    assert "14/16 live < 15" in rec["reason"]
    assert dash.inject_calls == []


def test_min_healthy_chgroups_16_restores_the_strict_gate(tmp_path):
    now = time.time()
    rec, dash, _ = _fire_once(
        tmp_path, _docs_with_stale(now, 0), min_healthy_chgroups=16)
    assert rec["outcome"] == Outcome.NOT_SEARCHING
    assert "15/16 live < 16" in rec["reason"]
    assert dash.inject_calls == []


def test_stale_chgroup_also_scopes_the_recal_probe(tmp_path):
    # The dashboard's /control/inject_calibrate runs its own precheck, so
    # the recal probe must carry the live chgroups too or it fails with
    # health_check_failed and the cycle dies as no_k.
    now = time.time()
    cfg = make_config(tmp_path)
    dash = FakeDash(now)  # no K entries -> forces a recal
    s, _ = make_bot(
        cfg, FakeStore(_docs_with_stale(now, 0)), dash, now=now)
    usable, info = s.ensure_k_fresh(2000.0, live_chgroups=tuple(range(1, 16)))
    assert usable
    assert len(dash.calibrate_calls) == 1
    assert dash.calibrate_calls[0]["chgroups"] == ",".join(
        str(c) for c in range(1, 16))


def test_healthy_fleet_omits_chgroups_on_the_recal_probe(tmp_path):
    now = time.time()
    cfg = make_config(tmp_path)
    dash = FakeDash(now)
    s, _ = make_bot(cfg, FakeStore(healthy_docs(now)), dash, now=now)
    usable, _ = s.ensure_k_fresh(2000.0, live_chgroups=tuple(range(16)))
    assert usable
    assert "chgroups" not in dash.calibrate_calls[0]


# ---------------------------------------------------------------------------
# gridkern R6/R8: annulus shots
# ---------------------------------------------------------------------------


def test_annulus_shots_land_outside_the_box_inside_the_disc(tmp_path):
    from dsart.inject.bot import sample_annulus_lm

    r = random.Random(3)
    for _ in range(500):
        l, m = sample_annulus_lm(r, 0.0279, 0.045)
        assert max(abs(l), abs(m)) > 0.0279 and l * l + m * m <= 0.045 ** 2
    with pytest.raises(ValueError):
        sample_annulus_lm(r, 0.05, 0.045)
    cfg = make_config(tmp_path, annulus_frac=0.5)
    s = InjectBot(cfg, store=FakeStore(), notifier=FakeNotifier(),
                  http_post_form=lambda *a: (200, {"ok": True}),
                  http_get=lambda *a: (200, {"ok": True, "entries": []}),
                  rng=random.Random(7))
    picks = [s._pick_params() for _ in range(400)]
    ann = [p for p in picks if p.get("annulus")]
    assert 120 < len(ann) < 280
    for p in ann:
        assert max(abs(p["l_rad"]), abs(p["m_rad"])) > cfg.annulus_lm_min_rad
        assert abs(p["l_rad"]) <= 0.052 and abs(p["m_rad"]) <= 0.052
    for p in picks:
        if not p.get("annulus"):
            assert abs(p["l_rad"]) <= cfg.lm_max_rad and abs(p["m_rad"]) <= cfg.lm_max_rad


def test_annulus_shot_posts_the_dashboard_annulus_flag(tmp_path):
    now = time.time()
    rec, dash, _ = _fire_once(tmp_path, healthy_docs(now), annulus_frac=1.0)
    assert rec.get("annulus") is True
    assert dash.inject_calls[0]["annulus"] == "1"
    rec, dash, _ = _fire_once(tmp_path / "b", healthy_docs(now))
    assert "annulus" not in dash.inject_calls[0] and "annulus" not in rec


def test_config_rejects_an_empty_target_snr_range(tmp_path):
    with pytest.raises(ValueError, match="target_snr_min"):
        make_config(tmp_path, target_snr_min=25.0, target_snr_max=14.0)
    with pytest.raises(ValueError, match="target_snr_min"):
        make_config(tmp_path, target_snr_min=20.0, target_snr_max=20.0)


def test_cutout_events_do_not_print_zero_cubes(tmp_path):
    rec, notifier, _, _ = _run_recovered_cycle(tmp_path, ncubes=0)
    assert rec["outcome"] == Outcome.RECOVERED
    assert "cubes" not in notifier.updates[0]["attachments"][0]["text"]
