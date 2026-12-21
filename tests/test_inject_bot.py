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
from dsart.inject import daily_summary  # noqa: E402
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
    s._c2_suppression_reader = lambda t0, t1: []
    s._c2_cluster_reader = lambda t0, t1: []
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
            "observed_width_samples": 4,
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


def test_annulus_misses_do_not_touch_the_miss_streak(tmp_path):
    """Ring shots read ~0.71 x their box target: a ring miss is completeness data (no
    streak, no alert, no K-doctor suspicion); a ring recovery still clears the streak."""
    cfg = make_config(tmp_path, miss_alert_streak=2, miss_streak_snr_min=14.0)
    s = InjectBot(cfg, store=FakeStore(), notifier=FakeNotifier(),
                  http_post_form=lambda *a: (200, {"ok": True}),
                  http_get=lambda *a: (200, {"ok": True, "entries": []}),
                  rng=random.Random(5))
    miss = Outcome.MISSED_SEARCH_OR_C1
    s._update_streaks_and_escalate({"outcome": miss, "target_snr": 18.0, "inj_id": "a"})
    for i in range(5):
        rec = {"outcome": miss, "target_snr": 20.0, "inj_id": f"r{i}", "annulus": True}
        assert not s._miss_counts(rec)
        s._update_streaks_and_escalate(rec)
    assert s._load_state()["miss_streak"] == 1
    assert not [t for t in s._notifier.texts if "ATTENTION" in t["text"]]
    s._update_streaks_and_escalate({"outcome": Outcome.RECOVERED, "target_snr": 20.0,
                                    "inj_id": "r9", "annulus": True})
    assert s._load_state()["miss_streak"] == 0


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
    text = s.build_summary(_rows_for_summary(now), now + 1.0).text
    assert "2 of 4 recovered." in text
    assert "1 cycle not fired: pipeline was not searching" in text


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
    # The text goes out first with its verdict colour bar; the figures
    # follow as TOP-LEVEL messages (no thread), in a fixed order, each
    # with a short comment.
    posted = notifier.texts[-1]
    assert posted["text"].startswith("*Injection check · 24 h to ")
    assert posted["thread_ts"] is None
    (bar,) = posted["attachments"]
    assert bar["color"] in daily_summary.VERDICT_COLORS.values()
    assert bar["text"] == result["verdict_line"]
    assert bar["text"].startswith(result["verdict"] + " — ")
    assert len(notifier.files) == 3
    assert all(f["thread_ts"] is None for f in notifier.files)
    assert [os.path.basename(f["path"]) for f in notifier.files] == [
        "snr_recovery.png", "outcomes.png", "accuracy.png"]
    assert all(f["initial_comment"] for f in notifier.files)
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
    # The daily text reports widths in ms; the 0.71 setting is flagged.
    end = 1797264000.0
    for i, r in enumerate(rows):
        r["ts_unix"] = end - 3600.0 * (i + 1)
        r["target_snr"] = 20.0
    text = s.build_summary(rows, end).text
    assert "By width:  1.05 ms 2/2 · 16.8 ms 1/2" in text
    # A miss names its width in ms, not native samples.
    assert "DM 1000, 16.8 ms, injected S/N 20.0" in text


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


# ---------------------------------------------------------------------------
# Daily injection check (dsart.inject.daily_summary; layout approved by the
# operator 2026-12-14)
# ---------------------------------------------------------------------------

#: 2026-12-14 16:00 UTC, the window end of these tests.
SUMMARY_END = 1797264000.0
CRIT_2X = os.path.join(
    REPO_ROOT, "configs", "opoints", "2x", "c2_trigger_criteria.yaml")
SEARCH_2X = os.path.join(
    REPO_ROOT, "configs", "opoints", "2x", "dsart_search_rt.yaml")
#: 2x op-point: 16 native samples per C1 sample.
CRIT = daily_summary.load_c2_criteria(
    CRIT_2X, sample_ms=16 * daily_summary.NATIVE_SAMPLE_MS)


def _summary_cfg(tmp_path, **over):
    base = dict(
        target_snr_min=14.0, target_snr_max=25.0,
        target_snr_distribution="euclidean", miss_streak_snr_min=14.0,
        miss_alert_streak=5, c1_snr_min=9.55, native_per_search_sample=16,
        dm_choices=[150.0, 500.0, 1000.0, 1500.0],
        width_choices=[4, 32, 128, 256, 512])
    base.update(over)
    return make_config(tmp_path, **base)


def _shot(hhmm, outcome=Outcome.RECOVERED, *, dm=500.0, w=32, target=18.0,
          measured="auto", day_offset=0, **extra):
    """One JSONL record at ``hhmm`` UTC on 2026-12-14 (before 16:00) or,
    for hhmm >= 16:00, on 12-13; ``day_offset`` days earlier still."""
    h, m = (int(x) for x in hhmm.split(":"))
    ts = SUMMARY_END + (h - 16) * 3600.0 + m * 60.0 - 86400.0 * day_offset
    if h >= 16:                 # the window opens at 16:00 the day before
        ts -= 86400.0
    row = {"ts_unix": ts, "outcome": outcome, "dm_pc_cm3": dm,
           "width_samples": w, "target_snr": target}
    if measured == "auto":
        measured = target * 1.0 if outcome == Outcome.RECOVERED else None
    if measured is not None:
        row["observed_snr"] = measured
        row["snr_ratio"] = measured / target
    if outcome in (Outcome.NOT_SEARCHING, Outcome.FIRE_FAILED,
                   Outcome.GUARD_REJECTED):
        for k in ("dm_pc_cm3", "width_samples", "target_snr"):
            row.pop(k, None)
    row.update(extra)
    return row


def _build(tmp_path, rows, *, criteria=CRIT, diagnose=None, **cfg_over):
    return daily_summary.build_daily_summary(
        rows, _summary_cfg(tmp_path, **cfg_over), SUMMARY_END,
        criteria=criteria, diagnose=diagnose)


def test_summary_shot_helper_times():
    r = _shot("07:40")
    assert time.strftime("%Y-%m-%d %H:%M", time.gmtime(r["ts_unix"])) \
        == "2026-12-14 07:40"
    r = _shot("16:35")
    assert time.strftime("%Y-%m-%d %H:%M", time.gmtime(r["ts_unix"])) \
        == "2026-12-13 16:35"
    assert time.strftime("%Y-%m-%d", time.gmtime(
        _shot("09:00", day_offset=3)["ts_unix"])) == "2026-12-11"


def test_summary_outcome_names_mirror_the_bot():
    assert daily_summary.RECOVERED == Outcome.RECOVERED
    assert daily_summary.MISSES == Outcome.MISSES
    assert {daily_summary.NOT_SEARCHING, daily_summary.FIRE_FAILED,
            daily_summary.GUARD_REJECTED} == {
        Outcome.NOT_SEARCHING, Outcome.FIRE_FAILED, Outcome.GUARD_REJECTED}


def test_c2_criteria_parsed_from_the_real_2x_yaml():
    assert CRIT.error == ""
    assert CRIT.bands == ((0.0, 8.3, 11.0), (8.3, 16.8, 14.0))
    assert CRIT.galactic_snr == 35.0 and CRIT.galactic_fraction == 0.75
    assert CRIT.holdoff_s == 30.0
    assert CRIT.floor(0.13) == 11.0 and CRIT.floor(4.19) == 11.0
    assert CRIT.floor(8.39) == 14.0 and CRIT.floor(16.78) == 14.0
    assert CRIT.floor(None) == 11.0


def test_summary_config_lines_come_from_the_live_config(tmp_path):
    from dsart.x2.opoint_runtime import ActiveOpPoint
    cfg = InjectBotConfig.from_yaml(
        SEARCH_2X, active=ActiveOpPoint("2x-gridded-ns2-cint4", "cli"))
    assert cfg.c1_snr_min == 9.55
    assert cfg.c2_trigger_criteria_path.endswith(
        "configs/opoints/2x/c2_trigger_criteria.yaml")
    assert cfg.c2_cluster_csv_dir == "/dataz/dsa110/operations/C2/cluster_output"
    assert cfg.c1_reliable_snr == isent.C1_RELIABLE_SNR == 12.3
    # the legacy (no op-point) path reads the same blocks
    assert InjectBotConfig.from_yaml(SEARCH_2X).c1_snr_min == 9.55
    text = daily_summary.build_daily_summary(
        [_shot("10:00")], cfg, SUMMARY_END, criteria=CRIT).text
    assert "Injected S/N range:   14–25 (Euclidean)" in text
    assert ("C2 trigger criteria:  S/N ≥ 11 for width ≤ 8.3 ms  ·  "
            "S/N ≥ 14 for width 8.3–16.8 ms") in text
    assert "C1 search threshold:  S/N ≥ 9.55" in text


def test_summary_survives_an_unreadable_criteria_file(tmp_path):
    bad = daily_summary.load_c2_criteria(
        str(tmp_path / "missing.yaml"), sample_ms=0.524)
    assert bad.error and bad.bands == daily_summary.DEFAULT_C2_CRITERIA.bands
    s = _build(tmp_path, [_shot("10:00")], criteria=bad)
    assert "C2 trigger criteria:  could not read" in s.text
    assert "misses judged against S/N ≥ 11" in s.text
    junk = tmp_path / "junk.yaml"
    junk.write_text("trigger_classes: [1, 2]\n")
    assert daily_summary.load_c2_criteria(str(junk), sample_ms=0.5).error


def test_summary_all_recovered_day_is_healthy(tmp_path):
    rows = [_shot("17:30", dm=150.0, w=4), _shot("02:10", dm=500.0, w=256),
            _shot("09:45", dm=1000.0, w=512, target=21.0, measured=20.0)]
    s = _build(tmp_path, rows)
    assert s.verdict == "HEALTHY" and s.color == "#2E7D32"
    assert s.verdict_line == "HEALTHY — 3 of 3 recovered."
    assert s.text.splitlines()[0] == \
        "*Injection check · 24 h to 16:00 UTC, Dec 14*"
    for absent in ("Needs a look", "Expected misses", "not fired",
                   "calibration warning"):
        assert absent not in s.text
    assert "By DM:     150: 1/1 · 500: 1/1 · 1000: 1/1" in s.text
    assert "By width:  0.13 ms 1/1 · 8.4 ms 1/1 · 16.8 ms 1/1" in s.text
    assert "Recovered when above C2:   3 of 3 today (100%)  ·  7-day n/a" \
        in s.text


def test_summary_expected_misses_keep_the_day_healthy(tmp_path):
    rows = [
        _shot("17:30"), _shot("18:30"),
        # measured under the wide (8.4 ms) C2 criterion of 14
        _shot("06:34", Outcome.MISSED_C2, dm=500.0, w=256, target=14.2,
              measured=13.5),
        # never seen by C1, injected below 12.3
        _shot("08:37", Outcome.MISSED_SEARCH_OR_C1, dm=1000.0, w=4,
              target=11.0),
    ]
    s = _build(tmp_path, rows)
    assert s.verdict == "HEALTHY", s.stats
    assert s.verdict_line == (
        "HEALTHY — 2 of 4 recovered. All 2 misses were expected "
        "(1 below the C2 trigger criteria, 1 too faint for the search).")
    assert "*Expected misses (2)*" in s.text
    assert "• 1 passed C1 but measured below C2" in s.text
    assert ("06:34  DM 500, 8.4 ms, injected S/N 14.2 — measured 13.5, "
            "under C2 (needs S/N ≥ 14 at this width)") in s.text
    assert "• 1 never seen by C1, injected below S/N 12.3" in s.text
    assert "Needs a look" not in s.text
    # only C2-type expected misses: the plain clause
    s = _build(tmp_path, rows[:3])
    assert s.verdict_line.endswith(
        "The miss was below the C2 trigger criteria.")
    s = _build(tmp_path, rows + [_shot("07:40", Outcome.MISSED_SEARCH_OR_C1,
                                       target=19.0)])
    assert s.verdict_line == (
        "CHECK — 2 of 5 recovered. 2 of the 3 misses were expected "
        "(1 below the C2 trigger criteria, 1 too faint for the search).")


def test_summary_observed_width_sets_the_c2_criterion(tmp_path):
    # injected 4.2 ms but C1 measured it 16 C1 samples (8.4 ms) wide: the
    # wide criterion (14) applies, so 12.5 is an expected miss
    row = _shot("06:34", Outcome.MISSED_C2, w=128, target=15.0,
                measured=12.5, observed_width_samples=16)
    s = _build(tmp_path, [row])
    assert ("measured 12.5 at 8.4 ms width, under C2 (needs S/N ≥ 14 at "
            "this width)") in s.text
    # without the observed width it is judged at 4.2 ms (11): a miss to look at
    row.pop("observed_width_samples")
    s = _build(tmp_path, [row])
    assert "enough for C2 (needs S/N ≥ 11 at this width)" in s.text
    assert s.verdict == "CHECK"


def test_summary_unexplained_miss_needs_a_look(tmp_path):
    rows = [_shot("17:30"), _shot("07:40", Outcome.MISSED_SEARCH_OR_C1,
                                  dm=500.0, w=512, target=19.07)]
    s = _build(tmp_path, rows)
    assert s.verdict == "CHECK" and s.color == "#F9A825"
    assert "*Needs a look (1)*" in s.text
    assert ("• 07:40  DM 500, 16.8 ms, injected S/N 19.1 — never seen by the "
            "search (C1), no cause found") in s.text


def test_summary_miss_causes(tmp_path):
    above = dict(dm=1000.0, w=32, target=16.0, measured=15.0)
    rows = [
        _shot("17:30"),
        _shot("18:00", Outcome.MISSED_C2, holdoff_suspect="261213abcd", **above),
        _shot("19:00", Outcome.MISSED_C2, discarded_event="261213efgh",
              discarded_cubes="1/8", **above),
        _shot("20:00", Outcome.MISSED_C2, **above),
        _shot("21:00", Outcome.MISSED_C2, **above),
        _shot("22:00", Outcome.MISSED_C3, event="261213ijkl", **above),
    ]
    found = {rows[3]["ts_unix"]: ("rate_limited",
                                  "C2 rate limiter was tripped (RFI flood)")}

    def diagnose(r):
        if r["ts_unix"] == rows[4]["ts_unix"]:
            raise RuntimeError("journal unreadable")
        return found.get(r["ts_unix"])

    s = _build(tmp_path, rows, diagnose=diagnose)
    head = ("DM 1000, 1.05 ms, injected S/N 16.0 — measured 15.0, enough for "
            "C2 (needs S/N ≥ 11 at this width) but not saved: ")
    assert f"18:00  {head}blocked by the 30 s cool-down after event 261213abcd" \
        in s.text
    assert f"19:00  {head}event discarded: only 1/8 cube dumps arrived" in s.text
    assert f"20:00  {head}C2 rate limiter was tripped (RFI flood)" in s.text
    assert f"21:00  {head}no cause found" in s.text
    assert "22:00  DM 1000, 1.05 ms, injected S/N 16.0 — measured 15.0, saved " \
        "as 261213ijkl but C3 did not keep it, no cause found" in s.text
    assert s.verdict in ("CHECK", "PROBLEM")


def test_summary_cooldown_and_galactic_misses_alone_stay_healthy(tmp_path):
    rows = [_shot(f"{h:02d}:10") for h in range(0, 12)] + [
        _shot("13:00", Outcome.MISSED_C2, dm=150.0, w=32, target=20.0,
              measured=19.0, holdoff_suspect="261214zzzz"),
        _shot("14:00", Outcome.MISSED_C2, dm=150.0, w=32, target=20.0,
              measured=19.0)]
    gal = ("galactic", "Galactic DM rule: needs S/N ≥ 35 at this time")
    s = _build(tmp_path, rows,
               diagnose=lambda r: gal if r["ts_unix"] == rows[-1]["ts_unix"]
               else None)
    assert "Galactic DM rule: needs S/N ≥ 35 at this time" in s.text
    assert "cool-down" in s.text
    assert s.verdict == "HEALTHY", s.stats


def test_summary_low_recovery_above_c2_is_a_problem(tmp_path):
    # 5 of 10 measured above C2 recovered: p = P(X <= 5 | 10, 0.88) ~ 0.003,
    # PROBLEM even though every miss has a non-downgrading cause
    rows = [_shot(f"0{h}:00") for h in range(5)] + [
        _shot(f"1{h}:00", Outcome.MISSED_C2, target=18.0, measured=17.0,
              holdoff_suspect="261214cool") for h in range(5)]
    s = _build(tmp_path, rows, miss_alert_streak=0)
    assert s.stats["above_c2_today"] == [5, 10]
    assert s.stats["binomial_p"] == pytest.approx(
        daily_summary.binomial_cdf(5, 10, 0.88))
    assert s.stats["binomial_p"] < 0.01
    assert s.verdict == "PROBLEM" and s.color == "#C62828"
    assert daily_summary.binomial_cdf(10, 10, 0.88) == pytest.approx(1.0)
    assert daily_summary.binomial_cdf(0, 2, 0.5) == pytest.approx(0.25)


def test_summary_miss_streak_is_a_problem(tmp_path):
    rows = [_shot("17:00")] + [
        _shot(f"0{h}:00", Outcome.MISSED_SEARCH_OR_C1, target=19.0)
        for h in range(5)]
    s = _build(tmp_path, rows)
    assert s.verdict == "PROBLEM"
    assert "miss streak" in s.stats["problems"]
    # faint misses neither extend nor reset the streak (miss_streak_snr_min)
    faint = [dict(r, target_snr=13.0) for r in rows[1:]]
    s = _build(tmp_path, [rows[0]] + faint)
    assert "miss streak" not in s.stats["problems"]


def test_summary_not_fired_cycles(tmp_path):
    rows = [_shot("12:00"), _shot("13:00")] + [
        _shot(t, Outcome.NOT_SEARCHING,
              reason="corr_fast_stale: chgroups=0,1")
        for t in ("16:35", "17:32", "18:37", "19:34")] + [
        _shot("20:34"), _shot("21:39"), _shot("22:33"), _shot("23:37"),
        _shot("15:35", Outcome.NOT_SEARCHING)]
    s = _build(tmp_path, rows)
    lines = s.text.splitlines()
    assert lines[2] == "CHECK — 6 of 6 recovered."
    assert lines[3] == ("5 cycles not fired: pipeline was not searching "
                        "(16:35–19:34, 15:35)")
    assert s.verdict == "CHECK"
    # a failed fire is listed separately
    rows.append(_shot("03:12", Outcome.FIRE_FAILED, reason="no usable K"))
    s = _build(tmp_path, rows)
    assert ("6 cycles not fired: pipeline was not searching (5: 16:35–19:34, "
            "15:35); the injection could not be fired (1: 03:12)") in s.text
    # more than half the cycles not searching -> PROBLEM
    s = _build(tmp_path, [_shot("10:00")] + [
        _shot(f"0{h}:00", Outcome.NOT_SEARCHING) for h in range(3)])
    assert s.verdict == "PROBLEM"
    assert "1 of 1 recovered" in s.verdict_line


def test_summary_calibration_warning(tmp_path):
    rows = [
        _shot("00:34", dm=500.0, w=4, target=22.14, measured=68.47,
              k_info={"recal_anomalous": True, "K": 139175.9,
                      "rejected_K": 438363.7}),
        _shot("13:32", dm=1000.0, w=128, target=15.5, measured=25.4),
        _shot("05:00", dm=150.0, w=32, target=20.0, measured=10.0),
        _shot("06:00", dm=150.0, w=64, target=20.0, measured=21.0),
    ]
    s = _build(tmp_path, rows)
    assert "*Injection S/N calibration warning*" in s.text
    assert ("• DM 150 at 1.05 ms came out 2.0× too faint; DM 500 at 0.13 ms "
            "came out 3.1× too bright; DM 1000 at 4.2 ms came out 1.6× too "
            "bright") in s.text
    assert ("• K recalibration rejected for DM 500 at 0.13 ms (00:34): the "
            "probe measured 3.1× higher than the stored K, which was kept") \
        in s.text
    assert s.verdict == "CHECK"
    # the 7-day comparison: true median over recovered shots only
    assert "median 1.34 today" in s.text


def test_summary_compares_with_the_previous_seven_days(tmp_path):
    rows = [_shot("10:00", target=20.0, measured=21.0)]
    base = [_shot("10:00", day_offset=d, target=20.0, measured=20.0)
            for d in range(1, 8)]
    base.append(_shot("11:00", Outcome.MISSED_C2, day_offset=2, target=20.0,
                      measured=19.0))
    base.append(_shot("11:00", day_offset=9))    # older than 7 days: ignored
    s = _build(tmp_path, rows + base)
    assert ("• Recovered when above C2:   1 of 1 today (100%)  ·  "
            "7-day 88%") in s.text
    assert "• Measured / injected S/N:   median 1.05 today  ·  7-day 1.00" \
        in s.text
    assert s.stats["above_c2_baseline"] == [7, 8]


def test_summary_no_cycles_at_all(tmp_path):
    s = _build(tmp_path, [])
    assert s.verdict == "CHECK"
    assert s.verdict_line == "CHECK — no injection cycles ran in this window."
    assert "By DM:     no shots fired" in s.text


def test_summary_terminology(tmp_path):
    import re
    rows = [
        _shot("17:00", dm=500.0, w=4, target=22.0, measured=68.0,
              k_info={"recal_anomalous": True, "K": 1.0, "rejected_K": 3.0}),
        _shot("18:00", Outcome.MISSED_C2, w=256, target=14.5, measured=13.0),
        _shot("19:00", Outcome.MISSED_C2, w=4, target=16.0, measured=15.0,
              holdoff_suspect="261213abcd"),
        _shot("20:00", Outcome.MISSED_SEARCH_OR_C1, w=512, target=19.0),
        _shot("21:00", Outcome.MISSED_SEARCH_OR_C1, w=8, target=10.0),
        _shot("22:00", Outcome.MISSED_C3, w=16, event="261213efgh"),
        _shot("23:00", Outcome.NOT_SEARCHING), _shot("01:00", Outcome.FIRE_FAILED),
        _shot("02:00", Outcome.GUARD_REJECTED),
    ]
    text = _build(tmp_path, rows).text
    low = text.lower()
    for word in ("trigger bar", "narrow", "wide", "missed_c2",
                 "missed_search_or_c1", "not_searching", "fire_failed",
                 "native"):
        assert word not in low, word
    assert not re.search(r"\bw\d+\b", text)
    assert not re.search(r"\bsa\b", low)
    # every width is in ms
    for w in re.findall(r"(\d+(?:\.\d+)?) ms", text):
        assert float(w) in (0.13, 0.26, 0.52, 1.05, 2.1, 4.2, 8.3, 8.4,
                            16.8), w


def test_config_rejects_an_empty_target_snr_range(tmp_path):
    with pytest.raises(ValueError, match="target_snr_min"):
        make_config(tmp_path, target_snr_min=25.0, target_snr_max=14.0)
    with pytest.raises(ValueError, match="target_snr_min"):
        make_config(tmp_path, target_snr_min=20.0, target_snr_max=20.0)


# ----- the bot side: lookups, posting, figures -------------------------------


def test_c2_suppression_journal_lines_are_parsed(monkeypatch):
    import subprocess

    journal = "\n".join([
        "1797183244.456097 lxd110h23 dsart_c2[24182]: 2026-12-13 17:34:04,456 "
        "WARNING dsart.services.coincidencer: DUMP DM-COMB-VETOED "
        "class=bright_frb_extragalactic name=261213hzvl n=1 snr_max=12.68 "
        "dm_med=252.71 l=0.0198531 m=-0.000654498 -- broadband comb",
        "1797183250.1 lxd110h23 dsart_c2[1]: x WARNING y: DUMP RATE-LIMITED "
        "class=faint_frb_extragalactic name=261213aaaa n=3 snr_max=11.50 "
        "dm_med=1001.20 (cluster rate 900 >= 800 / 60s) -- skipping broadcast",
        "1797183251.2 h dsart_c2[1]: x INFO y: WOULD-FIRE class=bright_frb_"
        "extragalactic action=dump_all_gpus n=2 snr_max=20.00 dm_med=500.00 "
        "suppressed=muted (elevation cal)",
        "1797183252.3 h dsart_c2[1]: x INFO y: DUMP DEDUP-SUPPRESSED class=b "
        "n=2 snr_max=17.62 dm_med=147.05 -- cluster already dumped",
        "1797183253.4 h dsart_c2[1]: x INFO y: DUMP class=b name=261213bbbb "
        "n=2 snr_max=17.62 dm_med=147.05 broadcast=8/8",
    ])

    class R:
        stdout = journal

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    got = InjectBot._read_c2_suppressions(0.0, 1.0)
    assert got == [(1797183244.456097, "DM-COMB-VETOED", 252.71),
                   (1797183250.1, "RATE-LIMITED", 1001.2),
                   (1797183251.2, "muted", 500.0)]


def test_c2_miss_diagnosis_from_journal_and_cluster_csv(tmp_path):
    csv_dir = tmp_path / "c2csv"
    csv_dir.mkdir()
    cfg = make_config(tmp_path, c2_cluster_csv_dir=str(csv_dir))
    s, _ = make_bot(cfg, FakeStore(), FakeDash(time.time()))
    fired = SUMMARY_END - 3600.0
    rec = {"fired_at_unix": fired, "ts_unix": fired - 1.0,
           "dm_pc_cm3": 1000.0, "observed_dm_pc_cm3": 1003.0}
    s._c2_suppression_reader = lambda t0, t1: [
        (fired + 10.0, "RATE-LIMITED", 600.0),      # another DM: ignored
        (fired + 12.0, "RATE-LIMITED", 1004.0)]
    assert s._diagnose_c2_miss(rec, CRIT) == (
        "rate_limited", "C2 rate limiter was tripped (RFI flood)")
    # Galactic rule from the real CSV reader: row in the hour's file
    s._c2_suppression_reader = lambda t0, t1: []
    s._c2_cluster_reader = s._read_c2_cluster_rows
    hour = time.strftime("%Y%m%d_%H", time.gmtime(fired))
    mjd = 40587.0 + (fired + 8.0) / 86400.0
    (csv_dir / f"c2_{hour}.csv").write_text(
        "mjd_peak,snr_max,dm_median,dm_galactic_fraction,trigger_class,trigger\n"
        f"{mjd:.11f},18.0,1001.0,0.62,log_only,\n"
        f"{mjd:.11f},9.0,250.0,0.1,log_only,\n")
    assert s._diagnose_c2_miss(rec, CRIT) == (
        "galactic", "Galactic DM rule: needs S/N ≥ 35 at this time")
    # extragalactic cluster: no cause from C2's records
    (csv_dir / f"c2_{hour}.csv").write_text(
        "mjd_peak,snr_max,dm_median,dm_galactic_fraction,trigger_class,trigger\n"
        f"{mjd:.11f},18.0,1001.0,3.1,log_only,\n")
    assert s._diagnose_c2_miss(rec, CRIT) is None
    # no CSV dir configured: no lookup at all
    s2, _ = make_bot(make_config(tmp_path), FakeStore(), FakeDash(time.time()))
    s2._c2_suppression_reader = lambda t0, t1: []
    s2._c2_cluster_reader = s2._read_c2_cluster_rows
    assert s2._diagnose_c2_miss(rec, CRIT) is None


def test_failed_summary_text_holds_the_figures_back(tmp_path):
    pytest.importorskip("matplotlib")
    now = time.time()
    cfg = make_config(tmp_path, summary_hour_utc=0)

    class DownNotifier(FakeNotifier):
        def post_text(self, text, **kw):
            super().post_text(text, **kw)
            return {"ok": False, "error": "slack down"}

    notifier = DownNotifier()
    s, _ = make_bot(cfg, FakeStore(healthy_docs(now)), FakeDash(now),
                    notifier, now=now)
    for r in _rows_for_summary(now):
        s._append_result(r)
    result = s.post_daily_summary()
    assert not result["ok"]
    assert notifier.files == []            # nothing posted top-level
    assert s.summary_due()                 # retried next cycle


def test_one_failed_figure_does_not_block_the_others(tmp_path):
    pytest.importorskip("matplotlib")
    now = time.time()
    cfg = make_config(tmp_path, summary_hour_utc=0)

    class FlakyFiles(FakeNotifier):
        def post_file(self, path, **kw):
            if str(path).endswith("snr_recovery.png"):
                raise RuntimeError("upload exploded")
            return super().post_file(path, **kw)

    notifier = FlakyFiles()
    s, _ = make_bot(cfg, FakeStore(healthy_docs(now)), FakeDash(now),
                    notifier, now=now)
    for r in _rows_for_summary(now):
        s._append_result(r)
    result = s.post_daily_summary()
    assert result["ok"] and result["n_uploaded"] == 2
    assert [os.path.basename(f["path"]) for f in notifier.files] == [
        "outcomes.png", "accuracy.png"]
    assert not s.summary_due()


def test_summary_figure_styles_cover_the_configured_dms(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.lines import Line2D
    dms = [150.0, 500.0, 1000.0, 1500.0, 1700.0, 2300.0, 2900.0]
    cfg = make_config(tmp_path, dm_choices=dms)
    s = InjectBot(cfg, store=FakeStore(), notifier=FakeNotifier(),
                  http_post_form=lambda *a: (200, {}),
                  http_get=lambda *a: (200, {}))
    styles = s._dm_styles()
    assert sorted(styles) == dms
    assert len({st[0] for st in styles.values()}) == len(dms)
    labels = [h.get_label() for h in s._dm_legend_handles(Line2D, False)]
    assert labels == [f"DM {d:.0f}" for d in dms]       # no DM 2000
    rows = [
        {"outcome": Outcome.RECOVERED, "dm_pc_cm3": 500.0, "target_snr": 22.0,
         "observed_snr": 68.0, "width_samples": 4},          # off-scale
        {"outcome": Outcome.MISSED_C2, "dm_pc_cm3": 2900.0, "target_snr": 15.0,
         "observed_snr": 12.0, "width_samples": 512},
        {"outcome": Outcome.MISSED_SEARCH_OR_C1, "dm_pc_cm3": 150.0,
         "target_snr": 18.0, "width_samples": 32},
    ]
    figs = s.render_summary_plots(rows, tmp_path / "p", window_end_unix=SUMMARY_END)
    assert [p.name for p, _ in figs] == [
        "snr_recovery.png", "outcomes.png", "accuracy.png"]


def test_recovery_records_the_matched_width(tmp_path):
    rec, _, _, _ = _run_recovered_cycle(tmp_path)
    assert rec["observed_width_samples"] == 4.0


def test_cutout_events_do_not_print_zero_cubes(tmp_path):
    rec, notifier, _, _ = _run_recovered_cycle(tmp_path, ncubes=0)
    assert rec["outcome"] == Outcome.RECOVERED
    assert "cubes" not in notifier.updates[0]["attachments"][0]["text"]


def test_summary_false_match(tmp_path):
    # 2026-12-11 04:41 / 2026-11-26 08:50: the matcher's best row was an
    # unrelated candidate ~1-2 deg away, so its S/N is not the shot's
    faint = _shot("04:41", Outcome.MISSED_C2, dm=150.0, w=8, target=8.69,
                  measured=12.33, offset_arcsec=6251.1,
                  holdoff_suspect="261211eqdn")
    s = _build(tmp_path, [_shot("10:00"), faint])
    assert s.verdict == "HEALTHY", s.stats
    assert ("◦ 04:41  DM 150, 0.26 ms, injected S/N 8.7 — matched only an "
            "unrelated candidate 1.7° away") in s.text
    bright = _shot("08:50", Outcome.MISSED_C2, dm=500.0, w=32, target=16.93,
                   measured=34.44, offset_arcsec=1910.0)
    s = _build(tmp_path, [_shot("10:00"), bright])
    assert s.verdict == "CHECK"
    assert ("• 08:50  DM 500, 1.05 ms, injected S/N 16.9 — the search's only "
            "match was an unrelated candidate 0.5° away (S/N 34.4), no cause "
            "found") in s.text
    assert s.stats["above_c2_today"] == [1, 1]     # the false match is out


def test_summary_survives_malformed_miss_records(tmp_path):
    # a false match without a measured S/N, and junk in every numeric field:
    # each reads as a miss to look at, and the summary still builds
    no_snr = _shot("08:50", Outcome.MISSED_C2, target=16.9, measured=None,
                   offset_arcsec=1910.0)
    junk = _shot("09:10", Outcome.MISSED_C2, dm="?", w="wide", target="x",
                 observed_snr="nan", observed_width_samples=[1],
                 offset_arcsec={})
    s = _build(tmp_path, [_shot("10:00"), no_snr, junk])
    assert s.verdict == "CHECK"
    assert "0.5° away, no cause found" in s.text
    assert s.text.count("• 0") == 2 and "1 of 3 recovered" in s.text


def test_live_2x_config_ring_injection_band():
    """2026-12-21 (user): 10% ring shots, inner edge 0.033 rad (clear of the box-alias band), outer 0.045."""
    import yaml
    from pathlib import Path
    import random
    from dsart.inject.bot import InjectBotConfig, sample_annulus_lm
    p = Path(__file__).resolve().parents[1] / "configs" / "opoints" / "2x" / "dsart_search_rt.yaml"
    cfg = InjectBotConfig.from_dict(yaml.safe_load(p.read_text())["inject_bot"])
    assert cfg.annulus_frac == 0.1
    assert cfg.annulus_lm_min_rad == 0.033 and cfg.annulus_lm_max_rad == 0.045
    r = random.Random(1)
    for _ in range(2000):
        l, m = sample_annulus_lm(r, cfg.annulus_lm_min_rad, cfg.annulus_lm_max_rad)
        assert max(abs(l), abs(m)) > 0.033 and l * l + m * m <= 0.045 ** 2
