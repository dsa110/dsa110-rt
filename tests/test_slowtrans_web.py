"""Slow transients web tab (tools/dashboard/dsa_monitor/slowtrans_pages.py + slowtrans_app.py) and the raw-data
save module (src/dsart/slowtrans/saving.py).

Flask test client against a temp DB built through db.ingest_bundle from fake bundles, plus a temp "corr_dir" of
fake sub-band hdf5 files on the same filesystem as the temp "saved" root (tmp_path), so hard links really happen.

Covers: page rendering (cards, status bar, toggles), search filters (time, S/N, timescales, cone in sexagesimal and
degrees, labels, test injections), NVSS / bright-source annotations (no auto-vetoes), label + note persistence
and escaping, Start / Stop control, save / unsave
(inodes, st_dev refusal, corr_dir untouched, deadline), file serving path-traversal refusal.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import sys

import pytest
import yaml

pytest.importorskip("flask")

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.normpath(os.path.join(HERE, "..", "src"))
DSA_MONITOR_DIR = os.path.normpath(os.path.join(HERE, "..", "tools", "dashboard", "dsa_monitor"))
for _p in (DSA_MONITOR_DIR, SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dsart.slowtrans import common, db, saving  # noqa: E402
import slowtrans_app  # noqa: E402
import slowtrans_pages  # noqa: E402

UTC = _dt.timezone.utc
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
BCAL = "2026-12-06_0238+166_0238+166_bcal"
JSONH = {"Content-Type": "application/json"}


def iso(t: _dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S")


# ----------------------------------------------------------------------------------------------- fixtures
class Env:
    pass


def _write_corr_chunk(corr: str, t: _dt.datetime, mtime: float, n_sb: int = 16) -> list:
    out = []
    for sb in range(n_sb):
        p = os.path.join(corr, f"{iso(t + _dt.timedelta(seconds=sb % 2))}_sb{sb:02d}.hdf5")
        with open(p, "wb") as f:
            f.write(b"h5" * 50)
        os.utime(p, (mtime, mtime))
        out.append(p)
    return out


def _bundle(env, stamp: _dt.datetime, events: list, status: str = "done", injection=None, bcal=BCAL,
            bcal_dec=16.6, sigma=(1.2, 0.8, 0.6), stokes: str = "I") -> str:
    """A fake h20 bundle, ingested. stokes='V': the V worker's <key>_V bundle (chunk.json + every event "stokes": "V",
    "sign" from the event spec, default +1; event ids '<key>_<k>' as an I bundle's, namespaced by the ingest)."""
    st = iso(stamp)
    key = common.stamp_key(st)
    bd = os.path.join(env.products, st[:10], key + ("_V" if stokes == "V" else ""))
    os.makedirs(bd, exist_ok=True)
    evs = []
    for k, e in enumerate(events):
        eid = f"{key}_{k}"
        tp = stamp + _dt.timedelta(seconds=e.get("t_s", 120.0))
        dur = e.get("dur", 25.8)
        files = {"panels": f"{eid}_panels.png", "lc": f"{eid}_lc.png"}
        files.update(sblc=f"{eid}_sblc.png", spec=f"{eid}_spec.png")
        for f in files.values():
            open(os.path.join(bd, f), "wb").write(PNG)
        files["outriggers"] = True
        files.update(e.get("files_extra", {}))
        evs.append({"event_id": eid, "stamp": st, "name": common.cand_name(tp, e["ra"], e["dec"]),
                    "utc_peak": iso(tp), "utc_start": iso(tp - _dt.timedelta(seconds=dur / 2)),
                    "utc_end": iso(tp + _dt.timedelta(seconds=dur / 2)), "ra": e["ra"], "dec": e["dec"],
                    "r_deg": 0.8, "pb": 0.85, "snr": e["snr"], "s_app_mjy": 13.1, "s_true_mjy": e.get("s_true", 40.0),
                    "duration_s": dur, "window_s": e.get("windows", [25.8])[-1], "stat": "sym",
                    "windows_fired": e.get("windows", [25.8]), "n_det": 2,
                    "members": [{"w": 2, "stat": "sym", "t": 9, "utc": iso(tp), "snr": e["snr"], "mjy": 13.1},
                                {"w": 1, "stat": "step", "t": 9, "utc": iso(tp), "snr": e["snr"] - 2, "mjy": 12.0}],
                    "nvss": {"name": "NVSS J000000+000000", "sep_arcmin": 12.0, "flux_mjy": 45.0},
                    "near_bright": e.get("near_bright"),
                    "vetoes": [], "injection": e.get("injection", False), "files": files})
        if stokes == "V":
            evs[-1].update(stokes="V", sign=e.get("sign", 1))
    cj = {"stamp": st, "key": key, "status": status, "error": None, "n_subbands": 16,
          "pointing": {"dec_deg": 16.25, "ra0_deg": 90.0, "dec0_deg": 16.2}, "bcal": bcal, "bcal_dec_deg": bcal_dec,
          "sun_sep_deg": 90.0, "flag_frac": 0.04, "fluxscale": {"value": 0.46},
          "sigma_mjy": {"1": sigma[0], "2": sigma[1], "4": sigma[2]},
          "sigma_true_centre_mjy": {"1": 2.5, "2": 1.8, "4": 1.35}, "n_detections": 2 * len(evs),
          "n_events": len(evs), "n_vetoed": 0, "injection": injection,
          "timings": {"total": 270.0}}
    if stokes == "V":
        cj.update(stokes="V", xyphase={"applied": True}, sigma_mjy={"1": 1.5, "2": 1.1, "4": 0.8, "8": 0.6})
    json.dump(cj, open(os.path.join(bd, "chunk.json"), "w"))
    json.dump(evs, open(os.path.join(bd, "events.json"), "w"))
    open(os.path.join(bd, "DONE"), "w").close()
    with db.connect(env.db) as con:
        db.ingest_bundle(con, bd)
    return bd


@pytest.fixture
def env(tmp_path, monkeypatch):
    e = Env()
    e.root = str(tmp_path / "slowtrans")
    e.corr = str(tmp_path / "correlator")
    e.products = os.path.join(e.root, "products")
    e.saved = os.path.join(e.root, "saved")
    e.cal = str(tmp_path / "calibration")
    e.db = os.path.join(e.root, "slowtrans.sqlite")
    for d in (e.corr, e.products, e.saved, e.cal):
        os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(e.cal, BCAL, "ANTENNA"))
    open(os.path.join(e.cal, BCAL, "table.dat"), "wb").write(b"c" * 100)
    open(os.path.join(e.cal, BCAL, "ANTENNA", "table.dat"), "wb").write(b"a" * 10)
    cfg = yaml.safe_load(open(os.path.join(HERE, "..", "configs", "slowtrans.yaml")))
    cfg["h23"].update(corr_dir=e.corr, root=e.root, db=e.db, products=e.products, saved=e.saved, cal_dir=e.cal)
    cfg.setdefault("stokes_v", {})["enabled"] = False      # the tests' baseline, whatever the live repo config says
    e.cfg_path = str(tmp_path / "slowtrans.yaml")
    yaml.safe_dump(cfg, open(e.cfg_path, "w"))
    monkeypatch.setenv("DSART_SLOWTRANS_CONFIG", e.cfg_path)
    slowtrans_pages._CFG.clear()

    # 6 contiguous correlator chunks ending ~20 min ago; mtime = stamp + 5.2 min (not near any deadline)
    now = _dt.datetime.now(UTC).replace(microsecond=0)
    e.t0 = now - _dt.timedelta(minutes=50)
    e.stamps = [e.t0 + _dt.timedelta(seconds=i * common.CHUNK_S) for i in range(6)]
    for t in e.stamps:
        _write_corr_chunk(e.corr, t, (t + _dt.timedelta(minutes=5.2)).timestamp())
    # candidate A: two events in chunks 2 and 3, same position, contiguous -> one candidate spanning 2 chunks
    _bundle(e, e.stamps[2], [dict(ra=90.9, dec=16.26, snr=14.2, t_s=290.0, dur=51.5, windows=[12.9, 25.8, 51.5])])
    _bundle(e, e.stamps[3], [dict(ra=90.91, dec=16.262, snr=9.0, t_s=10.0, windows=[25.8])])
    # candidate B (13-s only), C (52 s, next to a bright source: annotated, NOT vetoed), D injection, all in chunk 4
    _bundle(e, e.stamps[4], [dict(ra=120.0, dec=-5.5, snr=8.0, windows=[12.9], t_s=60.0),
                             dict(ra=200.0, dec=40.0, snr=30.0, windows=[51.5], t_s=80.0,
                                  near_bright={"name": "3C286", "sep_arcmin": 4.2, "app_jy": 9.8}),
                             dict(ra=10.0, dec=16.0, snr=11.0, windows=[25.8], injection=True, t_s=100.0)],
            injection={"id": "inj", "recovered": True})
    with db.connect(e.db) as con:
        e.ids = {r["name"][:21]: r["id"] for r in db.rows(con, "SELECT id, name FROM candidate")}
        e.cand = {c["ra"]: c for c in db.rows(con, "SELECT * FROM candidate")}
    e.A, e.B, e.C, e.D = (e.cand[x]["id"] for x in (90.9, 120.0, 200.0, 10.0))
    e.client = slowtrans_app.create_app().test_client()
    return e


def _corr_snapshot(corr: str) -> dict:
    out = {}
    for n in sorted(os.listdir(corr)):
        s = os.lstat(os.path.join(corr, n))
        out[n] = (s.st_ino, s.st_size, s.st_mtime, s.st_mode)
    return out


# ----------------------------------------------------------------------------------------------- pages
def test_grouping_premise(env):
    assert len(env.cand) == 4
    a = env.cand[90.9]
    assert a["n_events"] == 2 and len(json.loads(a["stamps"])) == 2
    assert all(c["vetoed"] == 0 for c in env.cand.values()) and env.cand[10.0]["injection"] == 1


def test_index_cards_and_toggles(env):
    r = env.client.get("/slowtrans")
    assert r.status_code == 200
    h = r.get_data(as_text=True)
    a, b, c, d = (env.cand[x]["name"] for x in (90.9, 120.0, 200.0, 10.0))
    assert a in h and b in h and c in h and d not in h          # only test injections are hidden
    assert "STOPPED" in h and "no heartbeat yet" in h
    assert "Save raw data (4 chunks" in h                       # 2 candidate chunks + one either side
    assert f"/slowtrans/ev/{common.stamp_key(iso(env.stamps[2]))}_0/sblc" in h
    assert "auto-vetoed" not in h and "include test injections" in h
    assert "near NVSS J000000+000000 (12.0′, 45 mJy)" in h
    assert "near bright 3C286 (4.2′, 9.8 Jy apparent)" in h
    h2 = env.client.get("/slowtrans?inj=1").get_data(as_text=True)
    assert c in h2 and d in h2
    # nav tab present and active
    assert 'href="/slowtrans">Slow transients' in h and "tab active" in h


def test_status_bar_feeder_and_cal_warning(env):
    now = _dt.datetime.now(UTC)
    with db.connect(env.db) as con:
        db.set_control(con, "feeder", {"utc": iso(now - _dt.timedelta(seconds=20)), "h20_queue": 3,
                                       "workers": [{"id": "h20/0", "step": "deep"}], "last_error": "rsync timeout",
                                       "bcal": "2026-12-06_2253+161_2253+161_bcal", "bcal_dec": 19.0,
                                       "bcal_age_h": 12.5, "pointing_dec": 16.25})
    h = env.client.get("/slowtrans").get_data(as_text=True)
    assert "h20 queue 3" in h and "rsync timeout" in h and "2026-12-06_2253+161_2253+161_bcal" in h
    assert "12.5 h" in h and "calibrator Dec is 2.75" in h
    n_today = sum(1 for t in env.stamps[2:5] if t.date() == now.date())    # ingested chunks today (UTC)
    assert (f"done {n_today}" in h) if n_today else ("done " not in h)
    assert "1 of 1 injected chunks recovered" in h


def test_search_filters(env):
    def names(qs):
        r = env.client.get("/slowtrans/search" + qs)
        assert r.status_code == 200
        h = r.get_data(as_text=True)
        return {cid for cid in (env.A, env.B, env.C, env.D) if f'data-cand="{cid}"' in h}, h

    assert names("")[0] == {env.A, env.B, env.C}
    assert names("?inj=1")[0] == {env.A, env.B, env.C, env.D}
    assert names("?vetoed=0")[0] == {env.A, env.B, env.C}          # a stale vetoed= parameter hides nothing
    # timescales: B fired only at 13 s, A at 13/26/52
    assert names("?w=13")[0] == {env.A, env.B}
    assert names("?w=52")[0] == {env.A, env.C}
    assert names("?w=26&inj=1")[0] == {env.A, env.D}
    # S/N range
    assert names("?snr_min=10")[0] == {env.A, env.C}
    assert names("?snr_max=9")[0] == {env.B}
    # cone: sexagesimal and degrees, radius in arcmin
    got, h = names("?ra=06:03:36&dec=%2B16:15:36&radius=2")
    assert got == {env.A} and "sep" in h
    assert names("?ra=120.0&dec=-5.5&radius=1")[0] == {env.B}
    assert names("?ra=08:00:00&dec=-05:30:00&radius=1")[0] == {env.B}
    assert names("?ra=120.5&dec=-5.5&radius=1")[0] == set()          # 30' away
    # time range
    t_b = env.cand[120.0]["utc_peak"]
    assert names(f"?from={t_b}")[0] == {env.B, env.C}
    assert names(f"?to={iso(env.stamps[3])}")[0] == {env.A}
    assert names(f"?to={t_b[:10]}")[0] == {env.A, env.B, env.C}         # bare date = whole day
    # label
    env.client.post(f"/slowtrans/cand/{env.A}/label", json={"label": "real"})
    assert names("?label=real")[0] == {env.A}
    assert names("?label=unreviewed&label=rfi")[0] == {env.B, env.C}
    # bad input -> error banner, not a 500
    _, h = names("?ra=xx&dec=1")
    assert "cone search needs" in h
    _, h = names("?from=yesterday")
    assert "cannot parse from" in h


def test_label_note_persistence_and_escaping(env):
    c = env.client
    r = c.post(f"/slowtrans/cand/{env.A}/label", json={"label": "rfi"})
    assert r.status_code == 200 and r.get_json()["label"] == "rfi"
    assert c.post(f"/slowtrans/cand/{env.A}/label", json={"label": "bogus"}).status_code == 400
    assert c.post(f"/slowtrans/cand/{env.A}/label", data={"label": "real"}).status_code == 415   # JSON only
    assert c.post("/slowtrans/cand/99999/label", json={"label": "real"}).status_code == 404
    note = '<script>alert("x")</script> & bright'
    r = c.post(f"/slowtrans/cand/{env.A}/note", json={"note": note})
    j = r.get_json()
    assert r.status_code == 200 and j["note"] == note and j["saved"].endswith("UTC")
    with db.connect(env.db) as con:
        cand = db.get_candidate(con, env.A)
        log = db.rows(con, "SELECT field, value FROM label_log WHERE cand_id=? ORDER BY id", (env.A,))
    assert cand["label"] == "rfi" and cand["note"] == note
    assert [(x["field"], x["value"]) for x in log] == [("label", "rfi"), ("note", note)]
    for url in ("/slowtrans", f"/slowtrans/cand/{env.A}"):
        h = c.get(url).get_data(as_text=True)
        assert "<script>alert(" not in h
        assert "&lt;script&gt;alert(" in h
        assert f"saved {j['saved']}" in h
    h = c.get(f"/slowtrans/cand/{env.A}").get_data(as_text=True)
    assert "Label / note history" in h and "127.0.0.1" in h


def test_control_start_stop(env):
    c = env.client
    assert c.post("/slowtrans/control", json={"state": "bogus"}).status_code == 400
    assert c.post("/slowtrans/control", data={"state": "running"}).status_code == 415
    r = c.post("/slowtrans/control", json={"state": "running"})
    assert r.status_code == 200 and r.get_json()["state"] == "running"
    with db.connect(env.db) as con:
        assert db.pipeline_state(con)["state"] == "running"
    h = c.get("/slowtrans").get_data(as_text=True)
    assert "RUNNING" in h and 'data-state="stopped"' in h
    c.post("/slowtrans/control", json={"state": "stopped"})
    with db.connect(env.db) as con:
        assert db.pipeline_state(con)["state"] == "stopped"


def _row(h: str, cid: int) -> str:
    a = h.index(f'<tr data-cand="{cid}"')
    return h[a:h.index("</tr>", a)]


def test_list_review_buttons_earlier_and_nav(env):
    """User request 2026-12-10: label buttons on every list row, earlier candidates within 2' listed per row, and
    previous / next through the list on the candidate page (keeping the list's filters)."""
    from urllib.parse import quote
    c = env.client
    _bundle(env, env.t0 + _dt.timedelta(days=1), [dict(ra=90.9, dec=16.2605, snr=8.0, windows=[12.9])])  # repeat of A
    with db.connect(env.db) as con:
        E = [r["id"] for r in db.rows(con, "SELECT id FROM candidate ORDER BY utc_peak DESC")][0]
    h = c.get("/slowtrans/search").get_data(as_text=True)
    # review buttons on every row, posting to the candidate's own label URL (the card JS)
    for cid in (env.A, env.B, env.C, E):
        r = _row(h, cid)
        assert f'data-url="/slowtrans/cand/{cid}"' in r and r.count('data-st-action="label"') == 6
    assert 'post(base + "/label"' in h
    # earlier within 2': E lists A; A (earlier) lists nothing; a tiny radius lists nothing
    assert f'href="/slowtrans/cand/{env.A}"' in _row(h, E) and f"#{env.A} " in _row(h, E)
    assert "#" not in _row(h, env.A).split('class="st-earlier"')[1].split("</td>")[0]
    h2 = c.get("/slowtrans/search?prev_r=0.001").get_data(as_text=True)
    assert f"#{env.A} " not in _row(h2, E)
    # a row label button works in place (same endpoint as the cards)
    assert c.post(f"/slowtrans/cand/{env.B}/label", json={"label": "rfi"}).get_json()["label"] == "rfi"
    assert 'class="on">RFI' in _row(c.get("/slowtrans/search").get_data(as_text=True), env.B)
    # navigation, default list = newest first: E, C, B, A
    h = c.get(f"/slowtrans/cand/{env.C}").get_data(as_text=True)
    assert "2 of 4 in" in h and f'href="/slowtrans/cand/{E}"' in h and f'href="/slowtrans/cand/{env.B}"' in h
    assert 'data-st-nav="next"' in h and "ArrowRight" in h
    h = c.get(f"/slowtrans/cand/{E}").get_data(as_text=True)
    assert "1 of 4 in" in h and 'class="dis" data-st-nav="prev"' in h
    # a filtered list keeps its filter through the links: 13-s only = B, E, A (newest first)
    h = c.get("/slowtrans/search?w=13").get_data(as_text=True)
    q = quote("w=13", safe="")
    assert f'href="/slowtrans/cand/{env.B}?q={q}"' in h
    h = c.get(f"/slowtrans/cand/{env.B}?q={q}").get_data(as_text=True)
    assert "2 of 3 in" in h and "this search" in h
    assert f'href="/slowtrans/cand/{env.A}?q={q}"' in h and f'href="/slowtrans/cand/{E}?q={q}"' in h
    # a candidate outside the list (the injection, hidden by default) gets no navigation
    assert 'data-st-nav="next"' not in c.get(f"/slowtrans/cand/{env.D}").get_data(as_text=True)


def test_cand_chunk_pages(env):
    c = env.client
    assert c.get(f"/slowtrans/cand/{env.A}").status_code == 200
    assert c.get(f"/slowtrans/cand/{env.cand[90.9]['name']}").status_code == 200
    assert c.get("/slowtrans/cand/424242").status_code == 404
    assert c.get("/slowtrans/cand/NOPE").status_code == 404
    # a repeat at A's position a day later shows up under "also seen"
    _bundle(env, env.t0 + _dt.timedelta(days=1), [dict(ra=90.9, dec=16.26, snr=8.0)])
    h = c.get(f"/slowtrans/cand/{env.A}").get_data(as_text=True)
    assert "Also seen at this position" in h and "no other candidate within" not in h
    h = c.get("/slowtrans/chunks").get_data(as_text=True)
    assert iso(env.stamps[2]).replace("T", " ") in h
    assert c.get(f"/slowtrans/chunk/{common.stamp_key(iso(env.stamps[2]))}").status_code == 200
    assert c.get("/slowtrans/chunk/2020-01-01T000000").status_code == 404
    assert c.get("/slowtrans/chunks?status=done").status_code == 200


# ----------------------------------------------------------------------------------------------- save / unsave
def test_save_and_unsave(env):
    c = env.client
    before = _corr_snapshot(env.corr)
    r = c.post(f"/slowtrans/cand/{env.A}/save", json={})
    j = r.get_json()
    assert r.status_code == 200 and j["ok"], j
    name = env.cand[90.9]["name"]
    target = os.path.join(env.saved, name)
    assert j["target_dir"] == target and j["n_files"] == 64          # chunks 1..4 = 2 + one either side
    raw = os.path.join(target, "raw")
    names = sorted(os.listdir(raw))
    assert len(names) == 64
    for n in names:
        s_src, s_dst = os.stat(os.path.join(env.corr, n)), os.stat(os.path.join(raw, n))
        assert (s_src.st_ino, s_src.st_dev) == (s_dst.st_ino, s_dst.st_dev) and s_dst.st_nlink == 2
    chunk_keys = {n[:19] for n in names}
    assert iso(env.stamps[0]) not in chunk_keys and iso(env.stamps[5]) not in chunk_keys
    m = json.load(open(os.path.join(target, "manifest.json")))
    assert m["stamps"] == [iso(env.stamps[2]), iso(env.stamps[3])]
    assert m["chunk_before"] == iso(env.stamps[1]) and m["chunk_after"] == iso(env.stamps[4])
    assert {f["role"] for f in m["files"]} == {"before", "candidate", "after"}
    assert all(f["inode"] == os.stat(f["src"]).st_ino for f in m["files"])
    assert m["candidate"]["id"] == env.A and m["requested_utc"]
    assert os.path.isfile(os.path.join(target, "cal", BCAL, "ANTENNA", "table.dat"))
    assert os.path.isdir(os.path.join(target, "bundles", common.stamp_key(iso(env.stamps[2]))))
    with db.connect(env.db) as con:
        sv = saving.save_row(con, env.A)
    assert sv["status"] == "done" and sv["n_files"] == 64 and sv["target_dir"] == target
    h = c.get("/slowtrans").get_data(as_text=True)
    assert "saved (64 files" in h and "unsave" in h
    # idempotent re-save
    assert c.post(f"/slowtrans/cand/{env.A}/save", json={}).get_json()["n_files"] == 64
    # corr_dir untouched (same names, inodes, sizes, mtimes, modes)
    assert _corr_snapshot(env.corr) == before

    r = c.post(f"/slowtrans/cand/{env.A}/unsave", json={})
    assert r.status_code == 200 and r.get_json()["ok"]
    assert not os.path.exists(target) and os.path.isdir(env.saved)
    assert _corr_snapshot(env.corr) == before
    assert all(os.stat(os.path.join(env.corr, n)).st_nlink == 1 for n in names)
    with db.connect(env.db) as con:
        assert saving.save_row(con, env.A) is None
        assert db.rows(con, "SELECT status FROM save WHERE cand_id=?", (env.A,))[0]["status"] == "unsaved"
    assert c.post(f"/slowtrans/cand/{env.A}/unsave", json={}).status_code == 409    # nothing to unsave
    assert c.post(f"/slowtrans/cand/{env.A}/save", data={}).status_code == 415      # JSON only


def test_save_refuses_other_filesystem(env, monkeypatch):
    real = saving._dev
    monkeypatch.setattr(saving, "_dev", lambda p: real(p) + (1 if os.path.realpath(p) == os.path.realpath(env.saved) else 0))
    r = env.client.post(f"/slowtrans/cand/{env.A}/save", json={})
    assert r.status_code == 409 and "same filesystem" in r.get_json()["error"]
    assert os.listdir(env.saved) == []
    with db.connect(env.db) as con:
        rows = db.rows(con, "SELECT status, error FROM save WHERE cand_id=?", (env.A,))
    assert rows[0]["status"] == "failed" and "st_dev" in rows[0]["error"]
    assert "failed" in env.client.get("/slowtrans").get_data(as_text=True)


def test_save_disabled_after_deadline_or_deletion(env):
    # files of A's chunks 5 days old -> past the 04:00 UTC cleanup deadline
    old = (_dt.datetime.now(UTC) - _dt.timedelta(days=5)).timestamp()
    for n in os.listdir(env.corr):
        if n[:19] in (iso(env.stamps[2]), iso(env.stamps[3])) or n[:19] in {
                iso(env.stamps[2] + _dt.timedelta(seconds=1)), iso(env.stamps[3] + _dt.timedelta(seconds=1))}:
            os.utime(os.path.join(env.corr, n), (old, old))
    h = env.client.get("/slowtrans").get_data(as_text=True)
    assert "raw data deleted</button>" in h
    r = env.client.post(f"/slowtrans/cand/{env.A}/save", json={})
    assert r.status_code == 409 and "deleted" in r.get_json()["error"]
    assert os.listdir(env.saved) == []
    # B's files gone entirely
    for n in os.listdir(env.corr):
        if n[:19] in (iso(env.stamps[4]), iso(env.stamps[4] + _dt.timedelta(seconds=1))):
            os.unlink(os.path.join(env.corr, n))
    with db.connect(env.db) as con:
        cand = db.get_candidate(con, env.B)
    p = saving.plan(cand, saving.CorrIndex.for_candidates(env.corr, [cand]))
    assert p["gone"] and saving.deadline_view(p)["can_save"] is False


def test_deadline_and_neighbours(env):
    with db.connect(env.db) as con:
        a = db.get_candidate(con, env.A)
    p = saving.plan(a, saving.CorrIndex.for_candidates(env.corr, [a]))
    mt = min(os.stat(path).st_mtime for k, sb, path, st in p["files"] if k in (iso(env.stamps[2]), iso(env.stamps[3])))
    assert p["deadline"] == common.deletion_time(iso(env.stamps[2]), mtime=mt)
    assert p["deadline"].hour == 4 and p["deadline"].minute == 0
    dv = saving.deadline_view(p)
    assert dv["can_save"] and " d " in dv["left"]
    # a neighbour more than ~1.6 chunks away is not contiguous: not saved
    for n in os.listdir(env.corr):
        if n[:19] in (iso(env.stamps[1]), iso(env.stamps[1] + _dt.timedelta(seconds=1))):
            os.unlink(os.path.join(env.corr, n))
    p = saving.plan(a, saving.CorrIndex.for_candidates(env.corr, [a]))
    assert p["before"] is None and p["after"] == iso(env.stamps[4]) and p["n_chunks"] == 3


def test_unsave_refuses_outside_saved_root(env, tmp_path):
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("x")
    with db.connect(env.db) as con:
        with con:
            con.execute("INSERT INTO save(cand_id, name, status, target_dir) VALUES(?,?,?,?)",
                        (env.B, "x", "done", str(victim)))
            con.execute("INSERT INTO save(cand_id, name, status, target_dir) VALUES(?,?,?,?)",
                        (env.C, "y", "done", env.corr))
    for cid in (env.B, env.C):
        r = env.client.post(f"/slowtrans/cand/{cid}/unsave", json={})
        assert r.status_code == 409 and "refusing" in r.get_json()["error"]
    assert (victim / "keep.txt").exists() and len(os.listdir(env.corr)) == 96


# ----------------------------------------------------------------------------------------------- file serving
def test_file_serving_and_traversal(env, tmp_path):
    c = env.client
    key = common.stamp_key(iso(env.stamps[2]))
    rel = f"{iso(env.stamps[2])[:10]}/{key}/{key}_0_lc.png"
    r = c.get(f"/slowtrans/file/products/{rel}")
    assert r.status_code == 200 and r.data == PNG and r.mimetype == "image/png"
    assert c.get(f"/slowtrans/ev/{key}_0/panels").status_code == 200
    assert c.get(f"/slowtrans/ev/{key}_0/nope").status_code == 404
    assert c.get("/slowtrans/ev/no_such_event/lc").status_code == 404
    secret = tmp_path / "secret.png"
    secret.write_bytes(PNG)
    os.symlink(str(secret), os.path.join(env.products, "link.png"))
    for url in ("/slowtrans/file/products/../../secret.png", "/slowtrans/file/products/%2e%2e/%2e%2e/secret.png",
                "/slowtrans/file/products/..%2f..%2fsecret.png", f"/slowtrans/file/products/{secret}",
                "/slowtrans/file/products//etc/passwd", "/slowtrans/file/products/link.png",
                "/slowtrans/file/etc/passwd", "/slowtrans/file/corr_dir/x.png",
                f"/slowtrans/file/products/{iso(env.stamps[2])[:10]}/{key}/chunk.json/../../../../../slowtrans.yaml",
                "/slowtrans/file/products/"):
        assert c.get(url, follow_redirects=True).status_code == 404, url
    # a raw hard link in saved/ is never served (extension not allowed)
    c.post(f"/slowtrans/cand/{env.A}/save", json={})
    name = env.cand[90.9]["name"]
    rawname = sorted(os.listdir(os.path.join(env.saved, name, "raw")))[0]
    assert c.get(f"/slowtrans/file/saved/{name}/raw/{rawname}").status_code == 404
    assert c.get(f"/slowtrans/file/saved/{name}/manifest.json").status_code == 200
    # an events.json 'files' entry with a path component is refused
    with db.connect(env.db) as con:
        ev = json.loads(con.execute("SELECT event_json FROM event WHERE event_id=?", (f"{key}_0",)).fetchone()[0])
        ev["files"]["lc"] = "../../../secret.png"
        with con:
            con.execute("UPDATE event SET event_json=? WHERE event_id=?", (json.dumps(ev), f"{key}_0"))
    assert c.get(f"/slowtrans/ev/{key}_0/lc").status_code == 404


def test_standalone_app_redirects_other_tabs(env):
    r = env.client.get("/pulsars")
    assert r.status_code == 302 and ":5778/pulsars" in r.headers["Location"]
    assert env.client.get("/").headers["Location"].endswith("/slowtrans")
    assert env.client.post("/nope", json={}).status_code == 404


# ----------------------------------------------------------------------------------------------- Stokes V (2026-12-12)
def _add_v(env):
    """VA: V at A's position overlapping A in time (chunk 3, sign -1); VF: V at A's position a day later (+1);
    VX: V 6' from B (outside the 2' association radius)."""
    _bundle(env, env.stamps[3], [dict(ra=90.905, dec=16.261, snr=10.0, t_s=10.0, sign=-1),
                                 dict(ra=120.1, dec=-5.5, snr=7.5, t_s=200.0)], stokes="V")
    _bundle(env, env.t0 + _dt.timedelta(days=1), [dict(ra=90.9, dec=16.2602, snr=12.0, sign=1)], stokes="V")
    with db.connect(env.db) as con:
        v = {c["ra"]: c for c in db.rows(con, "SELECT * FROM candidate WHERE stokes='V'")}
    return v[90.905]["id"], v[90.9]["id"], v[120.1]["id"], v


def test_stokes_v_ingest_beside_i(env):
    VA, VF, VX, v = _add_v(env)
    with db.connect(env.db) as con:
        a = db.get_candidate(con, env.A)
        key3 = common.stamp_key(iso(env.stamps[3]))
        ids = {r["event_id"]: r["stokes"] for r in db.rows(con, "SELECT event_id, stokes FROM event WHERE stamp=?",
                                                             (iso(env.stamps[3]),))}
        vrow = db.get_vchunk(con, iso(env.stamps[3]))
        crow = db.get_chunk(con, iso(env.stamps[3]))
    assert a["n_events"] == 2 and a["stokes"] == "I"                  # the V event at A did not join A
    assert ids == {f"{key3}_0": "I", f"{key3}_V_0": "V", f"{key3}_V_1": "V"}
    assert all(c["name"].startswith("SV") for c in v.values()) and v[90.905]["sign"] == -1 and v[90.9]["sign"] == 1
    assert vrow["status"] == "done" and crow["status"] == "done" and crow["n_events"] == 1


def test_stokes_v_list_filter_badges_and_associations(env):
    VA, VF, VX, v = _add_v(env)
    c = env.client

    def ids(qs):
        h = c.get("/slowtrans/search" + qs).get_data(as_text=True)
        return {cid for cid in (env.A, env.B, env.C, env.D, VA, VF, VX) if f'data-cand="{cid}"' in h}, h

    got, h = ids("")
    assert got == {env.A, env.B, env.C, VA, VF, VX}                  # default: I and V
    assert ids("?stokes=all")[0] == got
    assert ids("?stokes=I")[0] == {env.A, env.B, env.C}
    assert ids("?stokes=V")[0] == {VA, VF, VX}
    assert ids("?stokes=v&w=26")[0] == {VA, VF, VX}                  # case-insensitive, combines with other filters
    assert ids("?stokes=V&w=13")[0] == set()
    assert ids("?stokes=V&snr_min=11")[0] == {VF}
    # the V badge with the sign of V; I rows have none
    assert 'class="st-lab stokesV"' in _row(h, VA) and ">V−<" in _row(h, VA) and ">V+<" in _row(h, VF)
    assert "stokesV" not in _row(h, env.A).split("</td>")[1]
    assert "other Stokes &le; 2&prime;" in h
    # associations: A lists VA (same time) and VF (a day later); VA lists A; B has none (VX is 6' away)
    ra = _row(h, env.A).split('class="st-earlier st-assoc"')[1]
    assert f'href="/slowtrans/cand/{VA}"' in ra and f'href="/slowtrans/cand/{VF}"' in ra
    assert ra.index(f"/cand/{VA}") < ra.index(f"/cand/{VF}")          # overlapping first
    assert f"V− #{VA} same time" in ra and f"V+ #{VF} same time" not in ra and "st-sim" in ra
    rva = _row(h, VA).split('class="st-earlier st-assoc"')[1]
    assert f"I #{env.A} same time" in rva and f"#{VF}" not in rva     # the other Stokes only
    assert "#" not in _row(h, env.B).split('class="st-earlier st-assoc"')[1].split("</td>")[0]
    # "earlier within" stays within one Stokes: VF lists VA, not A
    re_ = _row(h, VF).split('class="st-earlier"')[1].split("</td>")[0]
    assert f"#{VA} " in re_ and f"#{env.A} " not in re_
    # the filter form keeps the choice
    assert '<option value="V" selected' in c.get("/slowtrans/search?stokes=V").get_data(as_text=True)


def test_stokes_v_cand_page_review_nav_and_chunks(env):
    from urllib.parse import quote
    VA, VF, VX, v = _add_v(env)
    c = env.client
    h = c.get(f"/slowtrans/cand/{VA}").get_data(as_text=True)
    assert v[90.905]["name"] in h and "V−" in h and "Stokes I candidates within 2&prime;" in h
    assert f'href="/slowtrans/cand/{env.A}"' in h and "<b>overlapping</b>" in h
    assert "Also seen at this position (Stokes V" in h
    h = c.get(f"/slowtrans/cand/{env.A}").get_data(as_text=True)
    assert "Stokes V candidates within 2&prime;" in h and f'href="/slowtrans/cand/{VA}"' in h
    assert f'href="/slowtrans/cand/{VF}"' in h
    assert c.get(f"/slowtrans/cand/{v[90.905]['name']}").status_code == 200        # by SV name
    # review buttons work for V candidates
    r = c.post(f"/slowtrans/cand/{VA}/label", json={"label": "rfi"})
    assert r.status_code == 200 and r.get_json()["label"] == "rfi"
    assert 'class="on">RFI' in _row(c.get("/slowtrans/search?stokes=V").get_data(as_text=True), VA)
    # previous / next through the V list (newest first: VF, VX, VA), keeping the filter
    q = quote("stokes=V", safe="")
    h = c.get(f"/slowtrans/cand/{VX}?q={q}").get_data(as_text=True)
    assert "2 of 3 in" in h and f'href="/slowtrans/cand/{VF}?q={q}"' in h and f'href="/slowtrans/cand/{VA}?q={q}"' in h
    # products of a V event (namespaced id) are served from its V bundle
    key3 = common.stamp_key(iso(env.stamps[3]))
    assert c.get(f"/slowtrans/ev/{key3}_V_0/panels").status_code == 200
    # chunk page: I and V events, the vchunk row, the V bundle; <key>_V is the same page
    h = c.get(f"/slowtrans/chunk/{key3}").get_data(as_text=True)
    assert "Stokes V (vchunk row)" in h and "Stokes V chunk.json" in h and f"{key3}_V_0" in h and "V done" in h
    assert c.get(f"/slowtrans/chunk/{key3}_V").status_code == 200
    h = c.get("/slowtrans/chunks").get_data(as_text=True)
    assert "Stokes V</th>" in h and "V done" in h
    # index cards: V badge and the I association in the meta table
    h = c.get("/slowtrans").get_data(as_text=True)
    assert 'class="st-lab stokesV"' in h and "Stokes I within 2&prime;" in h
    day0 = _dt.datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    n_v = sum(1 for t in (env.stamps[3], env.t0 + _dt.timedelta(days=1)) if t >= day0)     # V chunks "today" (UTC)
    tile = h.split("Chunks today (UTC)")[1].split('<div class="st-tile">')[0]
    assert "Stokes V (disabled):" in tile and f'<span class="st-chip done">done {n_v}</span>' in tile


def test_no_v_column_without_v(env):
    h = env.client.get("/slowtrans/search").get_data(as_text=True)
    assert "other Stokes" not in h and "stokesV" not in h.split("<tbody>")[1]
    h = env.client.get("/slowtrans/chunks").get_data(as_text=True)
    assert "Stokes V</th>" not in h
