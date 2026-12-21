"""Slow-transient feeder (h23) + calibration selection.

Run with the casa38 python on h23 (h5py, astropy, casacore, etcd3):

    MKL_INTERFACE_LAYER=GNU,LP64 PYTHONPATH=src DSART_SLOWTRANS_CONFIG=configs/slowtrans.yaml \
        /home/ubuntu/anaconda3/envs/casa38/bin/python -m pytest -s tests/test_slowtrans_feeder.py

The real-calibration-dir test prints which bcal tables of the last 4 days pass / fail and why.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
pytest.importorskip("astropy")

from dsart.slowtrans import common, db, feeder, template  # noqa: E402
from dsart.slowtrans.feeder import CHUNK_S, Feeder  # noqa: E402

UTC = _dt.timezone.utc
REPO = Path(__file__).resolve().parents[1]
CAL_DIR = "/dataz/dsa110/operations/calibration"
DEC = 71.625          # far from the ecliptic: the Sun is never within 15 deg of the meridian here


# ----------------------------------------------------------------------------------------------- fakes
def _iso(t: float) -> str:
    return _dt.datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%M:%S")


def fake_h5(path, dec_deg, t0_unix, ntimes=24, tint=12.885, nbl=3):
    jd0 = t0_unix / 86400.0 + 2440587.5
    with h5py.File(path, "w") as h:
        H = h.create_group("Header")
        ek = H.create_group("extra_keywords")
        ek["phase_center_dec"] = math.radians(dec_deg)
        t = jd0 + (np.arange(ntimes) + 0.5) * tint / 86400.0
        H["time_array"] = np.repeat(t, nbl)
        H["Ntimes"] = ntimes
        H["integration_time"] = np.full(ntimes * nbl, tint)


def make_chunk(corr_dir, t0_unix, dec=DEC, sbs=range(16), age_s=120.0, jitter=True):
    """16 (or fewer) sub-band files whose stamps differ by ~1 s, as the correlator writes them."""
    paths = []
    for sb in sbs:
        st = _iso(t0_unix + (1 if (jitter and sb % 3 == 1) else 0))
        p = os.path.join(corr_dir, f"{st}_sb{sb:02d}.hdf5")
        fake_h5(p, dec, t0_unix)
        mt = time.time() - age_s
        os.utime(p, (mt, mt))
        paths.append(p)
    return _iso(t0_unix), paths


SIGD = dict(ants=list(range(96)), nbl_cross=4560, ntimes=24, nchan=768, f_khz_min=1311387, f_khz_max=1498643)


class FakeH20:
    def __init__(self, mirror):
        self.mirror = str(mirror)          # local dir standing in for h20:/dataz/slowtrans
        self.host = "fakeh20"
        self.p = {k: f"/h20root/{k}" for k in ("incoming", "out", "templates", "cal", "state")}
        self.p["root"] = "/h20root"
        self.snap = dict(ok=True, root=True, incoming={}, done={}, templates={"sigA"}, cal=set(), workers=None)
        self.rsyncs, self.sshs = [], []

    def remote(self, path):
        return f"{self.host}:{path}"

    def ensure_dirs(self):
        pass

    def snapshot(self):
        s = dict(self.snap)
        s["incoming"] = dict(s["incoming"]); s["done"] = dict(s["done"]); s["templates"] = set(s["templates"])
        return s

    def rsync(self, srcs, dest, timeout=0):
        self.rsyncs.append((list(srcs), dest))
        srcs = list(srcs)
        if srcs and srcs[0].startswith(self.host + ":"):          # pull: mirror -> dest
            _copytree(srcs[0].split(":", 1)[1].replace("/h20root", self.mirror), dest)

    def ssh(self, script, input=None, timeout=0, check=True):
        self.sshs.append((script, input))
        return SimpleNamespace(stdout="OK\n", stderr="", returncode=0)


def _copytree(src, dst):
    os.makedirs(dst, exist_ok=True)
    for n in os.listdir(src):
        shutil.copy2(os.path.join(src, n), os.path.join(dst, n))


@pytest.fixture
def env(tmp_path, monkeypatch):
    corr = tmp_path / "correlator"; corr.mkdir()
    root = tmp_path / "slowtrans"; (root / "templates" / "sigA").mkdir(parents=True)
    json.dump(dict(SIGD, sig="sigA"), open(root / "templates" / "sigA" / "signature.json", "w"))
    cfg = common.load_config(str(REPO / "configs" / "slowtrans.yaml"))
    cfg["h23"] = dict(cfg["h23"], corr_dir=str(corr), root=str(root), db=str(root / "st.sqlite"),
                      products=str(root / "products"), templates=str(root / "templates"), cal_dir=str(tmp_path / "cal"))
    cfg["injection"] = dict(cfg["injection"], enabled=True, every_n_chunks=3)
    cfg["injection"].pop("campaign", None)          # the live campaign window would inject into every chunk
    cfg["stokes_v"] = dict(cfg.get("stokes_v") or {}, enabled=False)     # V tests switch it on themselves
    con = db.connect(cfg["h23"]["db"])
    fd = Feeder(cfg, con)
    fake = FakeH20(tmp_path / "h20")
    fd.h20 = fake
    fd.calsel.choose = lambda dec, now=None: dict(name="2026-12-06_2253+161_2253+161_bcal", path="/x/bcal",
                                                  cal_dec_deg=16.148, age_h=5.0, fallback=False)
    monkeypatch.setattr(template, "signature", lambda files: ("sigA", dict(SIGD)))
    etcd = dict(ok=True, dec_deg=DEC + 0.02, time_mjd=feeder.unix_to_mjd(time.time() - 86400), skips=[])

    def _read_etcd():
        fd.etcd_state = dict(etcd)
        return fd.etcd_state
    fd.read_etcd = _read_etcd
    return SimpleNamespace(fd=fd, con=con, corr=str(corr), cfg=cfg, fake=fake, etcd=etcd, tmp=tmp_path)


def _status(con, stamp):
    r = db.get_chunk(con, stamp)
    return r and r["status"]


# ----------------------------------------------------------------------------------------------- discovery
def test_list_chunks_groups_jittered_stamps_and_ignores_rsync_temporaries(tmp_path):
    t0 = time.time() - 3600
    s1, _ = make_chunk(str(tmp_path), t0)
    s2, _ = make_chunk(str(tmp_path), t0 + CHUNK_S, sbs=range(14))
    (tmp_path / f".{_iso(t0 + 2 * CHUNK_S)}_sb00.hdf5.AbC123").write_bytes(b"")      # rsync temporary
    ch = common.list_chunks(str(tmp_path))
    assert sorted(ch) == [s1, s2]
    assert len(ch[s1]) == 16 and len(ch[s2]) == 14


def test_chunk_complete_rules():
    f = dict(min_file_age_s=60, complete_wait_s=240, min_subbands=12)
    assert feeder.chunk_complete(16, 10, 10, f)[0] == "wait"            # newest file too young
    assert feeder.chunk_complete(16, 100, 0, f)[0] == "ok"
    assert feeder.chunk_complete(14, 100, 100, f)[0] == "wait"          # waiting for the rest
    st, det = feeder.chunk_complete(14, 100, 300, f)
    assert st == "ok" and "14/16" in det
    assert feeder.chunk_complete(10, 100, 300, f)[0] == "incomplete"
    assert feeder.chunk_complete(10, 100, 10, f, force=True)[0] == "incomplete"


def test_read_header(tmp_path):
    t0 = 1796600000.0
    p = str(tmp_path / "x_sb00.hdf5")
    fake_h5(p, 16.25, t0)
    h = feeder.read_header(p)
    assert abs(h["dec_deg"] - 16.25) < 1e-9 and h["ntimes"] == 24
    assert abs(feeder.mjd_to_unix(h["mjd_start"]) - t0) < 0.01
    assert abs(feeder.mjd_to_unix(h["mjd_end"]) - (t0 + CHUNK_S)) < 0.01


def test_template_compatible():
    t = dict(SIGD)
    assert feeder.template_compatible(t, dict(SIGD))
    part = dict(SIGD, nchan=720, f_khz_min=1311387 + 48 * 244)
    assert feeder.template_compatible(t, part)
    assert not feeder.template_compatible(t, dict(SIGD, ants=list(range(95))))
    assert not feeder.template_compatible(t, dict(SIGD, ntimes=23))
    assert not feeder.template_compatible(t, dict(SIGD, f_khz_max=1500000))


# ----------------------------------------------------------------------------------------------- Sun
def test_sun_sep_and_meridian():
    from astropy.coordinates import get_sun
    from astropy.time import Time
    mjd = 61381.5
    s = get_sun(Time(mjd, format="mjd"))          # GCRS direction; as a far-field direction it is within ~20"
    assert common.sun_sep_deg(s.ra.deg, s.dec.deg, mjd) < 0.1
    assert common.sun_sep_deg((s.ra.deg + 180) % 360, -s.dec.deg, mjd) > 179.8
    # OVRO local solar noon on 2026-12-07 ~19:45 UTC: the meridian at the Sun's Dec is within a few degrees
    t = _dt.datetime(2026, 12, 7, 19, 45, tzinfo=UTC).timestamp()
    m = feeder.unix_to_mjd(t)
    ra, dec = common.meridian_radec(m, -22.6)
    assert common.sun_sep_deg(ra, dec, m) < 5.0
    ra, dec = common.meridian_radec(m, 71.6)
    assert common.sun_sep_deg(ra, dec, m) > 80.0


def test_assess_skips_sun(env):
    t0 = _dt.datetime(2026, 12, 7, 19, 43, tzinfo=UTC).timestamp()
    s, _ = make_chunk(env.corr, t0, dec=-22.75)
    ch = common.list_chunks(env.corr)
    d = env.fd.assess(s, ch[s], max(t0 + CHUNK_S + 200, time.time()), ch, {}, force=True)
    assert d["status"] == "skipped_sun" and d["sun_sep_deg"] < 15


# ----------------------------------------------------------------------------------------------- the poll loop
def _start(env, minutes_ago=5.0):
    db.set_pipeline_state(env.con, "running", by="test")
    if minutes_ago:
        v = db.pipeline_state(env.con)
        v["since"] = _iso(time.time() - 60 * minutes_ago)
        db.set_control(env.con, "pipeline", v)


def test_stopped_sends_nothing(env):
    make_chunk(env.corr, time.time() - CHUNK_S - 120)
    env.fd.poll()
    assert env.fake.rsyncs == [] and db.rows(env.con, "SELECT * FROM chunk") == []
    hb = db.get_control(env.con, "feeder")
    assert hb["state"] == "stopped" and hb["version"].startswith("feeder")


def test_running_sends_in_order_with_prev_stamp_and_injection(env):
    now = time.time()
    stamps = [make_chunk(env.corr, now - CHUNK_S * k - 90)[0] for k in (3, 2, 1)]
    old, _ = make_chunk(env.corr, now - 40 * 60)                # before Start - backfill: ignored
    _start(env)
    env.fd.poll()
    rows = {r["stamp"]: r for r in db.rows(env.con, "SELECT * FROM chunk")}
    assert old not in rows
    assert [rows[s]["status"] for s in stamps] == ["sent"] * 3
    jobs = [json.loads(inp) for scr, inp in env.fake.sshs if inp]
    assert [j["stamp"] for j in jobs] == stamps
    for j in jobs:
        assert set(feeder.JOB_KEYS) <= set(j)
        assert j["n_subbands"] == 16 and len(j["files"]) == 16 and all("/" not in f for f in j["files"])
        assert j["template_sig"] == "sigA" and j["bcal"].endswith("_bcal") and abs(j["dec_pointing_deg"] - DEC) < 1e-3
        json.dumps(j)
    assert jobs[0]["prev_stamp"] is None and jobs[1]["prev_stamp"] == stamps[0] and jobs[2]["prev_stamp"] == stamps[1]
    inj = [j["injection"] for j in jobs]
    assert inj[0] is None and inj[1] is None and inj[2] is not None          # every_n_chunks = 3
    i = inj[2]
    assert i["id"] == "inj_" + jobs[2]["key"] and 0 <= i["t0"] and i["t0"] + i["nint"] <= 24
    assert 20 <= i["s_true_mjy"] <= 100 and i["r_deg"] <= 2.5
    # files go to incoming/<key>.partial/, then mv -T + job.json via temp name
    srcs, dest = env.fake.rsyncs[-1]
    assert dest.endswith(f"/incoming/{jobs[2]['key']}.partial/") and len(srcs) == 16
    assert "mv -T" in env.fake.sshs[-1][0] and ".job.json.tmp" in env.fake.sshs[-1][0]
    # idempotent: a second poll sends nothing new
    n = len(env.fake.rsyncs)
    env.fd.poll()
    assert len(env.fake.rsyncs) == n


def test_partial_chunk_uses_compatible_template_and_incomplete(env, monkeypatch):
    now = time.time()
    s_part, _ = make_chunk(env.corr, now - CHUNK_S - 90, sbs=range(14), age_s=400)
    s_bad, _ = make_chunk(env.corr, now - 2 * CHUNK_S - 90, sbs=range(8), age_s=400)
    # make the partial chunk's channels a subset: drop the top sub-bands
    monkeypatch.setattr(template, "signature",
                        lambda files: ("sigP", dict(SIGD, nchan=48 * len(files),
                                                    f_khz_max=SIGD["f_khz_min"] + 48 * len(files) * 244)))
    _start(env)
    env.fd.poll()
    assert _status(env.con, s_bad) == "incomplete"
    assert _status(env.con, s_part) == "sent"
    j = json.loads(env.fake.sshs[-1][1])
    assert j["n_subbands"] == 14 and j["template_sig"] == "sigA"


def test_slew_checks(env):
    now = time.time()
    a, _ = make_chunk(env.corr, now - 3 * CHUNK_S - 90)
    b, _ = make_chunk(env.corr, now - 2 * CHUNK_S - 90, dec=DEC - 1.0)       # Dec changed vs the previous chunk
    c, _ = make_chunk(env.corr, now - CHUNK_S - 90, dec=DEC - 1.0)
    env.etcd["dec_deg"] = DEC - 1.0
    env.etcd["time_mjd"] = feeder.unix_to_mjd(now - 2 * CHUNK_S - 30)       # array moved during chunk b
    _start(env)
    env.fd.poll()
    assert _status(env.con, b) == "skipped_slew"
    assert _status(env.con, c) == "skipped_slew"           # etcd change within 10 min before c's start
    # chunk a predates the etcd change: its header Dec is not compared with the current etcd Dec
    assert _status(env.con, a) == "sent"


def test_cal_skip_window_and_etcd_dec_mismatch(env):
    now = time.time()
    a, _ = make_chunk(env.corr, now - 2 * CHUNK_S - 90)
    b, _ = make_chunk(env.corr, now - CHUNK_S - 90)
    env.etcd["skips"] = [dict(calname="x", from_unix=now - 2 * CHUNK_S - 60, until_unix=now - 2 * CHUNK_S,
                              reason="elevation calibration test")]
    _start(env)
    env.fd.poll()
    assert _status(env.con, a) == "skipped_slew" and "skip" in db.get_chunk(env.con, a)["detail"]
    assert _status(env.con, b) == "sent"


def test_etcd_dec_mismatch(env):
    now = time.time()
    a, _ = make_chunk(env.corr, now - CHUNK_S - 90)
    env.etcd["dec_deg"] = DEC + 2.0
    _start(env)
    env.fd.poll()
    assert _status(env.con, a) == "skipped_slew" and "etcd" in db.get_chunk(env.con, a)["detail"]


def test_back_pressure_drops_oldest(env):
    now = time.time()
    stamps = [make_chunk(env.corr, now - CHUNK_S * k - 90)[0] for k in (3, 2, 1)]
    for k in range(5):        # 5 jobs on h20 not yet done
        env.fake.snap["incoming"][common.stamp_key(_iso(now - 600 - 60 * k))] = "claimed" if k < 2 else "job"
    env.fake.snap["incoming"]["2026-01-01T000000"] = "claimed"             # stale claim: not counted
    _start(env)
    env.fd.poll()
    st = [_status(env.con, s) for s in stamps]
    assert st == ["skipped_lag", "skipped_lag", "sent"], st


def test_template_wait_and_stop(env, monkeypatch):
    now = time.time()
    s, _ = make_chunk(env.corr, now - CHUNK_S - 90)
    monkeypatch.setattr(template, "signature", lambda files: ("sigNEW", dict(SIGD, ntimes=25)))
    started = []
    monkeypatch.setattr(feeder.subprocess, "Popen", lambda *a, **k: started.append(a[0]) or SimpleNamespace(poll=lambda: None))
    _start(env)
    env.fd.poll()
    r = db.get_chunk(env.con, s)
    assert r["status"] == "queued" and "sigNEW" in r["detail"]
    env.fd.poll()                                       # build is started by the next templates tick
    assert started and started[0][-1].endswith("/templates/sigNEW") and "dsart.slowtrans.template" in started[0]
    db.set_pipeline_state(env.con, "stopped", by="test")
    env.fd.poll()
    assert _status(env.con, s) == "stopped"


def test_pull_back_ingests_once(env):
    key, stamp, date = "2026-12-07T060152", "2026-12-07T06:01:52", "2026-12-07"
    b = Path(env.fake.mirror) / "out" / date / key
    b.mkdir(parents=True)
    json.dump({"stamp": stamp, "key": key, "status": "done", "n_subbands": 16, "sigma_mjy": {"1": 1.2, "2": 0.8, "4": 0.6},
               "pointing": {"dec_deg": 16.25, "ra0_deg": 91.2, "dec0_deg": 16.21}, "timings": {"total": 270}},
              open(b / "chunk.json", "w"))
    json.dump([{"event_id": key + "_0", "stamp": stamp, "name": "ST261207_060412_J0603+1615",
                "utc_peak": "2026-12-07T06:04:12", "utc_start": "2026-12-07T06:03:50", "utc_end": "2026-12-07T06:04:40",
                "ra": 90.9, "dec": 16.26, "snr": 14.2, "windows_fired": [25.8], "vetoes": []}], open(b / "events.json", "w"))
    (b / "DONE").write_text("")
    env.fake.snap["done"] = {key: date}
    env.fd.poll()
    assert db.get_chunk(env.con, stamp) is None             # not sent by the feeder: not ingested
    db.upsert_chunk(env.con, stamp, status="sent")
    env.fd.ingested.clear()
    env.fd.poll()
    r = db.get_chunk(env.con, stamp)
    assert r["status"] == "done" and abs(r["sigma13"] - 1.2) < 1e-9
    assert len(db.rows(env.con, "SELECT * FROM event")) == 1
    local = Path(env.cfg["h23"]["products"]) / date / key
    assert (local / ".ingested").exists()
    n = len(env.fake.rsyncs)
    env.fd.poll()
    assert len(env.fake.rsyncs) == n                    # not pulled again
    fd2 = Feeder(env.cfg, env.con)                      # restart: the marker prevents re-ingest
    fd2.h20 = env.fake
    fd2.read_etcd = env.fd.read_etcd
    fd2.calsel.choose = env.fd.calsel.choose
    fd2.snap = env.fake.snapshot()
    assert fd2.pull_back() == []


def test_h20_queue():
    now = time.time()
    k1 = common.stamp_key(_iso(now - 600)); k2 = common.stamp_key(_iso(now - 1200)); k3 = common.stamp_key(_iso(now - 900))
    snap = dict(incoming={k1: "job", k2: "claimed", k3: "claimed", k1 + ".partial": "-", "2026-01-01T000000": "job"},
                done={k3: "x"})
    assert feeder.h20_queue(snap, now, 2.0) == sorted([k1, k2])


def test_build_job_schema():
    d = dict(stamp="2026-12-07T06:01:52", key="2026-12-07T060152", files=[f"/c/2026-12-07T06:01:52_sb{i:02d}.hdf5" for i in range(16)],
             bcal="2026-12-06_2253+161_2253+161_bcal", bcal_dec=16.148, template_sig="08437d81da", dec_pointing=16.25,
             sun_sep_deg=92.1)
    j = feeder.build_job(d, {"_hash": "abc"}, None, None)
    assert set(feeder.JOB_KEYS) <= set(j)
    assert j["files"][0] == "2026-12-07T06:01:52_sb00.hdf5" and j["n_subbands"] == 16 and j["config_hash"] == "abc"
    assert json.loads(json.dumps(j)) == j


def test_make_injection_bounds():
    rng = np.random.default_rng(1)
    for _ in range(50):
        i = feeder.make_injection("k", 90.0, 16.2, 24, dict(s_true_mjy=[20, 100], nint=[1, 12], r_max_deg=2.5), rng)
        assert common.ang_sep_deg(90.0, 16.2, i["ra"], i["dec"]) <= 2.5 + 1e-6
        assert 1 <= i["nint"] <= 12 and 0 <= i["t0"] <= 24 - i["nint"] and 20 <= i["s_true_mjy"] <= 100


CAMP = dict(s_true_mjy=[20, 100], nint=[1, 12], r_max_deg=2.5,
            campaign=dict(name="c48", start_utc="2026-12-09T05:00:00", until_utc="2026-12-11T05:00:00",
                          every_n_chunks=1, nint=[1, 2, 4, 8], s_pb_mjy=[10, 300], r_max_deg=2.5))


def test_make_injection_campaign_window_and_draws():
    rng = np.random.default_rng(2)
    assert feeder.active_campaign(CAMP, "2026-12-09T04:59:59") is None
    assert feeder.active_campaign(CAMP, "2026-12-09T050000")["name"] == "c48"
    assert feeder.active_campaign(CAMP, "2026-12-11T05:00:00") is None
    assert feeder.active_campaign(dict(CAMP, campaign=dict(CAMP["campaign"], enabled=False)), "2026-12-10T00:00:00") is None
    seen = set()
    for _ in range(300):
        i = feeder.make_injection("2026-12-10T010101", 90.0, 16.2, 24, CAMP, rng)
        assert i["campaign"] == "c48" and i["nint"] in (1, 2, 4, 8) and 0 <= i["t0"] <= 24 - i["nint"]
        assert 10 <= i["s_pb_mjy"] <= 300 and i["s_true_mjy"] == pytest.approx(i["s_pb_mjy"] / i["pb"], rel=1e-3)
        assert i["pb"] == pytest.approx(float(common.pb_gauss(i["r_deg"], 1.405e9, 3.4)), abs=5e-4)
        assert common.ang_sep_deg(90.0, 16.2, i["ra"], i["dec"]) <= 2.5 + 1e-6
        seen.add(i["nint"])
    assert seen == {1, 2, 4, 8}
    i = feeder.make_injection("2026-12-12T010101", 90.0, 16.2, 24, CAMP, rng)     # after the campaign: as before
    assert "campaign" not in i and 20 <= i["s_true_mjy"] <= 100


def test_make_injection_campaign_s_true_min():
    """s_true_min_mjy (2026-12-09): every injection clear of the min_true floor, s_pb still log-uniform down to
    s_true_min x pb(r_max) (~8.9 mJy at 40 mJy, 2.5 deg), faint ones at the radii where that is possible."""
    rng = np.random.default_rng(5)
    C = dict(CAMP, campaign=dict(CAMP["campaign"], s_pb_mjy=[5, 300], s_true_min_mjy=40.0))
    lo = 40.0 * float(common.pb_gauss(2.5, 1.405e9, 3.4))
    S = []
    for _ in range(2000):
        i = feeder.make_injection("2026-12-10T010101", 90.0, 16.2, 24, C, rng)
        assert i["s_true_mjy"] >= 40.0 * (1 - 1e-3) and lo * 0.999 <= i["s_pb_mjy"] <= 300
        assert i["r_deg"] <= 2.5 + 1e-6 and common.ang_sep_deg(90.0, 16.2, i["ra"], i["dec"]) <= 2.5 + 1e-6
        S.append((i["s_pb_mjy"], i["r_deg"]))
    s = np.log([x for x, _ in S])
    h, _ = np.histogram(s, bins=4, range=(math.log(lo), math.log(300)))
    assert h.min() > 0.8 * h.mean()                                     # log-uniform in s_pb, faint end kept
    bright_r = np.array([r for x, r in S if x > 40.0])
    assert abs(np.mean(bright_r ** 2) / 2.5 ** 2 - 0.5) < 0.05          # bright ones: uniform in area


# ----------------------------------------------------------------------------------------------- real calibration dir
@pytest.mark.skipif(not os.path.isdir(CAL_DIR), reason="h23 calibration dir not present")
def test_calsel_real_calibration_dir():
    pytest.importorskip("casacore")
    from dsart.slowtrans import calsel
    cfg = common.load_config(str(REPO / "configs" / "slowtrans.yaml"))
    sel = calsel.CalSelector(cfg)
    rows = sel.report(days=4)
    print("\n" + calsel.format_report(rows))
    assert rows, "no bcal tables in the last 4 days"
    for r in rows:
        assert r.get("reasons") is not None
        if r.get("cal") == "0020+156" and r.get("gp_snr_med") is not None:
            assert not r["ok"]                                   # low SNR, heavily flagged
        if r["name"] == "2026-12-04_2253+161_2253+161_bcal":
            assert not r["ok"] and any("SNR" in x for x in r["reasons"])
    s = sel.preferred_set(16.25)
    assert {"2253+161", "0020+156", "0204+152", "0318+164", "0521+166"} <= set(s)
    c = sel.choose(16.25)
    print("choice at +16.25:", c and (c["name"], c["cal_dec_deg"], round(c["age_h"], 1), c["fallback"]))
    assert c is not None and c["ok"] and c["cal"] in s and not c["fallback"]
    # cache: a second evaluation does not re-read the tables
    t0 = time.time()
    sel.evaluate(c["name"])
    assert time.time() - t0 < 0.5


def test_stale_chunk_is_skipped_lag(env):
    now = time.time()
    old, _ = make_chunk(env.corr, now - 45 * 60)
    new, _ = make_chunk(env.corr, now - CHUNK_S - 90)
    _start(env, minutes_ago=60)                       # Start 60 min ago, feeder was not running
    env.fd.poll()
    assert _status(env.con, old) == "skipped_lag" and _status(env.con, new) == "sent"


# ----------------------------------------------------------------------------------------------- Stokes V (2026-12-12)
def _vjobs(env):
    """(index, script, job dict) of the job_v.json writes, in order."""
    return [(i, scr, json.loads(inp)) for i, (scr, inp) in enumerate(env.fake.sshs) if inp and "job_v.json" in scr]


def _ijobs(env):
    return [(i, scr, json.loads(inp)) for i, (scr, inp) in enumerate(env.fake.sshs) if inp and "job_v.json" not in scr]


def test_v_disabled_sends_no_v_job(env):
    now = time.time()
    stamps = [make_chunk(env.corr, now - CHUNK_S * k - 90)[0] for k in (2, 1)]
    _start(env)
    env.fd.poll()
    assert [_status(env.con, s) for s in stamps] == ["sent", "sent"]
    assert not any("job_v" in scr for scr, _ in env.fake.sshs)
    assert db.rows(env.con, "SELECT * FROM vchunk") == []
    hb = db.get_control(env.con, "feeder")
    assert hb["stokes_v"] is False


def test_v_job_written_after_job_json(env):
    env.cfg["stokes_v"]["enabled"] = True
    now = time.time()
    stamps = [make_chunk(env.corr, now - CHUNK_S * k - 90)[0] for k in (3, 2, 1)]
    _start(env)
    env.fd.poll()
    ij, vj = _ijobs(env), _vjobs(env)
    assert [j["stamp"] for _, _, j in ij] == stamps and [j["stamp"] for _, _, j in vj] == stamps
    for (ii, iscr, i), (vi, vscr, v) in zip(ij, vj):
        assert vi > ii                                               # job_v.json strictly after job.json
        assert v == dict(i, stokes="V") and "stokes" not in i        # the job content + "stokes": "V"
        assert f"/incoming/{i['key']}" in vscr and ".job_v.json.tmp" in vscr and "mv .job_v.json.tmp job_v.json" in vscr
        assert "job_v.claimed" in vscr                               # never re-queued once claimed
    for s in stamps:
        r = db.get_vchunk(env.con, s)
        assert r["status"] == "sent" and r["sent_utc"] and _status(env.con, s) == "sent"
    assert db.get_control(env.con, "feeder")["stokes_v"] is True
    n = len(env.fake.sshs)
    env.fd.poll()                                                    # idempotent
    assert len(env.fake.sshs) == n


def test_v_job_not_sent_for_skipped_chunk(env):
    env.cfg["stokes_v"]["enabled"] = True
    now = time.time()
    a, _ = make_chunk(env.corr, now - CHUNK_S - 90)
    env.etcd["dec_deg"] = DEC + 2.0                                  # -> skipped_slew (like A-team / Sun skips)
    _start(env)
    env.fd.poll()
    assert _status(env.con, a) == "skipped_slew"
    assert env.fake.sshs == [] and db.get_vchunk(env.con, a) is None


def test_v_job_failure_never_fails_the_i_send(env):
    env.cfg["stokes_v"]["enabled"] = True
    real = env.fake.ssh

    def ssh(script, input=None, timeout=0, check=True):
        if "job_v.json" in script:
            raise RuntimeError("ssh fakeh20 rc=255: boom")
        return real(script, input=input, timeout=timeout, check=check)
    env.fake.ssh = ssh
    s, _ = make_chunk(env.corr, time.time() - CHUNK_S - 90)
    _start(env)
    env.fd.poll()
    assert _status(env.con, s) == "sent"
    r = db.get_vchunk(env.con, s)
    assert r["status"] == "failed_send" and "boom" in r["detail"]
    assert "send V job" in db.get_control(env.con, "feeder")["last_error"]


def _mk_bundle(mirror, date, key, stamp, events, stokes=None, status="done"):
    b = Path(mirror) / "out" / date / key
    b.mkdir(parents=True)
    cj = {"stamp": stamp, "key": key.split("_")[0], "status": status, "n_subbands": 16,
          "sigma_mjy": {"1": 1.2, "2": 0.8, "4": 0.6}, "timings": {"total": 270},
          "pointing": {"dec_deg": 16.25, "ra0_deg": 91.2, "dec0_deg": 16.21}, "n_detections": 3, "n_events": len(events)}
    if stokes == "V":
        cj.update(stokes="V", xyphase={"applied": True, "file": "xyphase_2026-12-06.json"},
                  sigma_mjy={"1": 1.5, "2": 1.1, "4": 0.8, "8": 0.6})
    json.dump(cj, open(b / "chunk.json", "w"))
    json.dump(events, open(b / "events.json", "w"))
    (b / "DONE").write_text("")
    return b


def _ev(key, stamp, k, ra=90.9, dec=16.26, snr=14.2, **kw):
    e = {"event_id": f"{key}_{k}", "stamp": stamp, "name": "ST261207_060412_J0603+1615",
         "utc_peak": "2026-12-07T06:04:12", "utc_start": "2026-12-07T06:03:50", "utc_end": "2026-12-07T06:04:40",
         "ra": ra, "dec": dec, "snr": snr, "windows_fired": [25.8], "vetoes": []}
    e.update(kw)
    return e


def test_pull_back_v_bundle_before_and_after_the_i_bundle(env):
    """A V bundle <key>_V is ingested on its own vchunk row, before or after the I bundle; its events never collide
    with the I events of the same chunk (same index k) and never join I candidates."""
    key, stamp, date = "2026-12-07T060152", "2026-12-07T06:01:52", "2026-12-07"
    db.upsert_chunk(env.con, stamp, status="sent")
    # V bundle first; the V worker reuses the I-style id '<key>_0' (namespaced on ingest), sign -1, snr = |S/N|
    _mk_bundle(env.fake.mirror, date, key + "_V", stamp,
               [_ev(key, stamp, 0, snr=9.5, stokes="V", sign=-1, windows_fired=[103.1])], stokes="V")
    env.fake.snap["done"] = {key + "_V": date}
    env.fd.poll()
    assert db.get_vchunk(env.con, stamp) is None and db.rows(env.con, "SELECT * FROM event") == []   # not sent: skipped
    db.upsert_vchunk(env.con, stamp, status="sent")
    env.fd.ingested.clear()
    env.fd.poll()
    v = db.get_vchunk(env.con, stamp)
    assert v["status"] == "done" and abs(v["sigma103"] - 0.6) < 1e-9 and v["xyphase_applied"] == 1
    assert v["bundle_dir"].endswith(f"/{date}/{key}_V") and json.loads(v["chunk_json"])["stokes"] == "V"
    assert _status(env.con, stamp) == "sent"                         # the I chunk row is untouched
    evs = db.rows(env.con, "SELECT * FROM event")
    assert [(e["event_id"], e["stokes"], e["sign"]) for e in evs] == [(f"{key}_V_0", "V", -1)]
    assert json.loads(evs[0]["event_json"])["worker_event_id"] == f"{key}_0"
    assert (Path(env.cfg["h23"]["products"]) / date / (key + "_V") / ".ingested").exists()
    # then the I bundle with an event at the same position, time and index
    _mk_bundle(env.fake.mirror, date, key, stamp, [_ev(key, stamp, 0, snr=14.2)])
    env.fake.snap["done"] = {key: date, key + "_V": date}
    env.fd.poll()
    assert _status(env.con, stamp) == "done" and db.get_vchunk(env.con, stamp)["status"] == "done"
    cands = {c["stokes"]: c for c in db.rows(env.con, "SELECT * FROM candidate")}
    assert set(cands) == {"I", "V"}
    assert cands["I"]["name"] == "ST261207_060412_J0603+1615" and cands["V"]["name"] == "SV261207_060412_J0603+1615"
    assert cands["V"]["sign"] == -1 and cands["I"]["sign"] is None and cands["V"]["w103"] == 1
    assert cands["I"]["n_events"] == 1 and cands["V"]["n_events"] == 1
    n = len(env.fake.rsyncs)
    env.fd.poll()
    assert len(env.fake.rsyncs) == n                                 # neither pulled again


def test_ingest_v_grouping_and_names(tmp_path):
    con = db.connect(str(tmp_path / "x.sqlite"))
    key, stamp = "2026-12-07T060152", "2026-12-07T06:01:52"
    bi, bv = tmp_path / key, tmp_path / (key + "_V")
    for b in (bi, bv):
        b.mkdir()
        (b / "events.json").write_text("[]")
    json.dump({"stamp": stamp, "status": "done"}, open(bi / "chunk.json", "w"))
    json.dump({"stamp": stamp, "status": "done", "stokes": "V"}, open(bv / "chunk.json", "w"))
    db.ingest_bundle(con, str(bi))
    db.ingest_bundle(con, str(bv))
    assert db.get_chunk(con, stamp)["status"] == "done" and db.get_vchunk(con, stamp)["status"] == "done"
    # same position and time: I and V never merge; two V events of opposite sign group into one V candidate
    ci = db.ingest_event(con, _ev(key, stamp, 0), str(bi))
    cv = db.ingest_event(con, _ev(key, stamp, 0, snr=8.0, sign=1), str(bv), stokes="V")
    cv2 = db.ingest_event(con, _ev(key, stamp, "V_1", snr=-11.0, sign="-", ra=90.905), str(bv), stokes="V")
    assert ci != cv and cv == cv2
    c = db.get_candidate(con, cv)
    assert c["stokes"] == "V" and c["n_events"] == 2 and c["snr"] == 11.0 and c["sign"] == -1
    assert c["name"].startswith("SV") and db.get_candidate(con, ci)["name"].startswith("ST")
    assert {e["event_id"] for e in db.events_of(con, cv)} == {f"{key}_V_0", f"{key}_V_1"}
    # idempotent (namespaced id), and also_seen / search stay within one Stokes
    assert db.ingest_event(con, _ev(key, stamp, 0, snr=8.0, sign=1), str(bv), stokes="V") == cv
    assert [x["id"] for x in db.also_seen(con, db.get_candidate(con, ci))] == []
    assert {x["id"] for x in db.search_candidates(con, stokes="V")} == {cv}
    assert {x["id"] for x in db.search_candidates(con, stokes="I")} == {ci}
    assert {x["id"] for x in db.search_candidates(con)} == {ci, cv}
    a = db.stokes_associations(con, [db.get_candidate(con, ci), db.get_candidate(con, cv)], 2.0)
    assert [h["id"] for h in a[ci]] == [cv] and a[ci][0]["overlap"] and [h["id"] for h in a[cv]] == [ci]
    # a <key>_V bundle claiming Stokes I is refused (it must never overwrite the I chunk row); unknown Stokes too
    json.dump({"stamp": stamp, "status": "done", "stokes": "I"}, open(bv / "chunk.json", "w"))
    with pytest.raises(ValueError):
        db.ingest_bundle(con, str(bv))
    with pytest.raises(ValueError):
        db.norm_stokes("Q")
    assert db.v_event_id(f"{key}_3") == f"{key}_V_3" and db.v_event_id(f"{key}_V_3") == f"{key}_V_3"


# the schema as deployed before 2026-12-12 (no stokes / sign / w103, no vchunk)
OLD_SCHEMA = """
CREATE TABLE chunk (stamp TEXT PRIMARY KEY, status TEXT NOT NULL, detail TEXT, n_subbands INTEGER, dec_pointing REAL,
    ra0 REAL, dec0 REAL, sun_sep_deg REAL, bcal TEXT, bcal_dec REAL, fluxscale REAL, sigma13 REAL, sigma26 REAL,
    sigma52 REAL, flag_frac REAL, n_det INTEGER, n_events INTEGER, n_vetoed INTEGER, t_proc_s REAL, injection TEXT,
    inj_recovered INTEGER, bundle_dir TEXT, chunk_json TEXT, updated_utc TEXT);
CREATE TABLE candidate (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, best_event TEXT, utc_peak TEXT,
    utc_first TEXT, utc_last TEXT, ra REAL, dec REAL, snr REAL, s_true_mjy REAL, s_app_mjy REAL, duration_s REAL,
    window_s REAL, w13 INTEGER DEFAULT 0, w26 INTEGER DEFAULT 0, w52 INTEGER DEFAULT 0, n_events INTEGER DEFAULT 0,
    stamps TEXT, vetoed INTEGER DEFAULT 0, vetoes TEXT, injection INTEGER DEFAULT 0, label TEXT DEFAULT 'unreviewed',
    note TEXT DEFAULT '', label_utc TEXT, note_utc TEXT, created_utc TEXT, updated_utc TEXT);
CREATE INDEX cand_peak ON candidate(utc_peak);
CREATE INDEX cand_dec ON candidate(dec);
CREATE TABLE event (event_id TEXT PRIMARY KEY, cand_id INTEGER REFERENCES candidate(id), stamp TEXT, name TEXT,
    utc_peak TEXT, utc_start TEXT, utc_end TEXT, ra REAL, dec REAL, r_deg REAL, pb REAL, snr REAL, s_app_mjy REAL,
    s_true_mjy REAL, duration_s REAL, window_s REAL, stat TEXT, windows TEXT, vetoes TEXT, injection INTEGER DEFAULT 0,
    bundle_dir TEXT, event_json TEXT);
CREATE INDEX ev_cand ON event(cand_id);
CREATE TABLE label_log (id INTEGER PRIMARY KEY AUTOINCREMENT, cand_id INTEGER, utc TEXT, field TEXT, value TEXT, remote TEXT);
CREATE TABLE save (id INTEGER PRIMARY KEY AUTOINCREMENT, cand_id INTEGER, name TEXT, requested_utc TEXT, status TEXT,
    stamps TEXT, n_files INTEGER, bytes INTEGER, target_dir TEXT, error TEXT, unsaved_utc TEXT);
CREATE TABLE control (key TEXT PRIMARY KEY, value TEXT, utc TEXT);
"""


def _old_db(path):
    import sqlite3
    c = sqlite3.connect(path)
    c.execute("PRAGMA journal_mode=WAL")
    c.executescript(OLD_SCHEMA)
    with c:
        c.execute("INSERT INTO candidate(name, utc_peak, utc_first, utc_last, ra, dec, snr, stamps, label) "
                  "VALUES('ST261207_060412_J0603+1615', '2026-12-07T06:04:12', '2026-12-07T06:03:50', "
                  "'2026-12-07T06:04:40', 90.9, 16.26, 14.2, '[\"2026-12-07T06:01:52\"]', 'real')")
        c.execute("INSERT INTO event(event_id, cand_id, stamp, utc_peak, utc_start, utc_end, ra, dec, snr, windows, "
                  "vetoes) VALUES('2026-12-07T060152_0', 1, '2026-12-07T06:01:52', '2026-12-07T06:04:12', "
                  "'2026-12-07T06:03:50', '2026-12-07T06:04:40', 90.9, 16.26, 14.2, '[25.8]', '[]')")
        c.execute("INSERT INTO chunk(stamp, status) VALUES('2026-12-07T06:01:52', 'done')")
    c.close()


def test_migration_of_a_pre_stokes_db(tmp_path):
    p = str(tmp_path / "old.sqlite")
    _old_db(p)
    con = db.connect(p)                                              # migrates
    assert {"stokes", "sign", "w103"} <= db._cols(con, "candidate") and {"stokes", "sign"} <= db._cols(con, "event")
    assert db.migrate(con) == []                                     # idempotent
    c = db.rows(con, "SELECT * FROM candidate")
    e = db.rows(con, "SELECT * FROM event")
    assert len(c) == 1 and c[0]["stokes"] == "I" and c[0]["sign"] is None and c[0]["w103"] == 0 and c[0]["label"] == "real"
    assert len(e) == 1 and e[0]["stokes"] == "I"
    assert db.rows(con, "SELECT * FROM vchunk") == [] and db.get_chunk(con, "2026-12-07T06:01:52")["status"] == "done"
    # a new I event at the same place joins the old (now Stokes I) candidate; a V one does not
    key, stamp = "2026-12-07T060152", "2026-12-07T06:01:52"
    assert db.ingest_event(con, _ev(key, stamp, 1, snr=9.0), str(tmp_path)) == 1
    assert db.ingest_event(con, _ev(key, stamp, 1, snr=9.0, sign=1), str(tmp_path), stokes="V") != 1
    # pre-migration writers keep working on the migrated DB: an insert that does not name the new columns gets 'I'
    with con:
        con.execute("INSERT INTO candidate(name, created_utc) VALUES('ST_old_writer', 'x')")
    assert db.rows(con, "SELECT stokes FROM candidate WHERE name='ST_old_writer'")[0]["stokes"] == "I"


def test_migration_concurrent_connects(tmp_path):
    """Feeder and both web units may open the not-yet-migrated DB at the same moment: exactly one adds the columns."""
    import threading
    p = str(tmp_path / "old.sqlite")
    _old_db(p)
    bar, errs = threading.Barrier(6), []

    def go():
        try:
            bar.wait()
            db.connect(p).close()
        except Exception as e:  # noqa: BLE001
            errs.append(e)
    th = [threading.Thread(target=go) for _ in range(6)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert errs == []
    con = db.connect(p)
    assert db.migrate(con) == [] and db.rows(con, "SELECT stokes FROM candidate")[0]["stokes"] == "I"


def test_snapshot_reports_v_jobs_and_bundles(tmp_path, monkeypatch):
    """The real snapshot shell script (run locally in bash instead of over ssh) reports job_v.json / its claim and
    <key>_V DONE bundles, without changing the I job states."""
    import subprocess
    root = tmp_path / "h20"
    cfg = {"h20": {"host": "local", **{k: str(root / k) for k in ("incoming", "out", "templates", "cal", "state")},
                   "root": str(root)}}
    now = time.time()
    k1, k2, k3 = (common.stamp_key(_iso(now - x)) for x in (900, 600, 300))
    for k, files in ((k1, ["job.claimed.lxd110h20.123", "job_v.claimed.lxd110h20.456"]), (k2, ["job.json", "job_v.json"]),
                     (k3, ["job.claimed.lxd110h20.123"])):
        (root / "incoming" / k).mkdir(parents=True)
        for f in files:
            (root / "incoming" / k / f).write_text("{}")
    date = k1[:10]
    for b in (k1, k1 + "_V"):
        (root / "out" / date / b).mkdir(parents=True)
        (root / "out" / date / b / "DONE").write_text("")
    for d in ("templates", "cal", "state"):
        (root / d).mkdir()
    h = feeder.H20(cfg)
    monkeypatch.setattr(h, "ssh", lambda script, input=None, timeout=0, check=True: subprocess.run(
        ["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True))
    snap = h.snapshot()
    assert snap["incoming"] == {k1: "claimed", k2: "job", k3: "claimed"}
    assert snap["vincoming"] == {k1: "vclaimed", k2: "vjob", k3: "-"}
    assert snap["done"] == {k1: date, k1 + "_V": date}
    assert feeder.h20_queue(snap, now, 2.0) == sorted([k2, k3])      # I queue unchanged by the V files
    assert feeder.h20_vqueue(snap, now, 2.0) == [k2]                 # k1's V bundle is DONE, k3 has no V job


def test_prune_v_products_rolling_window(env):
    """Stokes V bundles older than retention.h23_v_product_days go; I bundles, fresh V, V still listed on h20 stay."""
    fd = env.fd
    root = Path(fd.h23["products"])
    now = _dt.datetime(2026, 12, 21, 12, 0, 0, tzinfo=_dt.timezone.utc).timestamp()

    def bundle(key):
        date = f"{key[:10]}"
        p = root / date / key
        p.mkdir(parents=True, exist_ok=True)
        (p / "chunk.json").write_text("{}")
        (p / ".ingested").write_text("x\n")
        return p

    old_v = bundle("2026-12-12T073000_V")
    old_i = bundle("2026-12-12T073000")
    on_h20 = bundle("2026-12-13T010000_V")
    new_v = bundle("2026-12-20T000332_V")
    (root / "2026-12-12" / "notastamp_V").mkdir()
    fd.cfg["retention"] = dict(fd.cfg.get("retention") or {}, h23_v_product_days=7)
    fd.snap = {"done": {"2026-12-13T010000_V": "2026-12-13"}}
    res = fd.prune_v_products(now)
    assert res["n_deleted"] == 1 and res["kept_on_h20"] == 1 and res["bytes"] > 0
    assert not old_v.exists() and old_i.exists() and on_h20.exists() and new_v.exists()
    assert (root / "2026-12-12" / "notastamp_V").exists()
    # no h20 snapshot -> nothing deleted; retention 0 -> nothing deleted
    fd.snap = None
    assert fd.prune_v_products(now)["n_deleted"] == 0 and on_h20.exists()
    fd.snap = {"done": {}}
    fd.cfg["retention"]["h23_v_product_days"] = 0
    assert fd.prune_v_products(now)["n_deleted"] == 0 and on_h20.exists()
    fd.cfg["retention"]["h23_v_product_days"] = 7
    assert fd.prune_v_products(now)["n_deleted"] == 1 and not on_h20.exists()


def test_live_config_sets_v_retention():
    cfg = common.load_config(str(REPO / "configs" / "slowtrans.yaml"))
    assert float(cfg["retention"]["h23_v_product_days"]) == 7.0
