"""psrfold WEB: the dashboard's Pulsars tab against a temp psrfold tree.

Boots the real dsa_monitor app (RFI poller stubbed, as in
tests/test_dsa_monitor_sefd_routes.py) and points the tab at a synthetic
tree via DSA_PSRFOLD_ROOT / DSA_PSRFOLD_DB. Needs the dashboard's env
(flask + matplotlib + numpy): on h23

    PYTHONPATH=src /home/ubuntu/anaconda3/envs/dsart_h23/bin/python -m pytest tests/x2/test_psrfold_dashboard.py
"""

from __future__ import annotations

import os
import re
import sqlite3
import sys
from pathlib import Path
from unittest import mock
from urllib.parse import quote

import pytest

pytest.importorskip("flask")
pytest.importorskip("matplotlib")

REPO = Path(__file__).resolve().parents[2]
DASH = REPO / "tools" / "dashboard" / "dsa_monitor"
for p in (str(REPO / "src"), str(DASH)):
    if p not in sys.path:
        sys.path.insert(0, p)

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def app_module():
    with mock.patch("rfi_store.RFIPoller.start", return_value=None):
        import app  # noqa: F401
        yield app


@pytest.fixture()
def client(app_module):
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    import psrfold_synth

    root = tmp_path_factory.mktemp("psrfold")
    rows = psrfold_synth.make_tree(str(root), n_days=3)
    return root, rows


@pytest.fixture()
def env_tree(tree, monkeypatch):
    root, rows = tree
    monkeypatch.setenv("DSA_PSRFOLD_ROOT", str(root))
    monkeypatch.delenv("DSA_PSRFOLD_DB", raising=False)
    return root, rows


def test_tab_registered_and_in_nav(app_module, client, env_tree):
    rules = {r.rule for r in app_module.app.url_map.iter_rules()}
    assert {"/pulsars", "/pulsars/<job_id>", "/pulsars/img/<job_id>.png",
            "/pulsars/history/<psr>"} <= rules
    # the per-pulsar S/N-vs-date plot was removed (user, 2026-12-06)
    assert "/pulsars/history/<psr>/plot.png" not in rules
    html = client.get("/pulsars").get_data(as_text=True)
    assert 'class="tab active" href="/pulsars"' in html
    # Other tabs carry the (inactive) link too.
    assert 'href="/pulsars">Pulsars</a>' in client.get("/sefds").get_data(as_text=True)


def test_missing_db(client, tmp_path, monkeypatch):
    monkeypatch.setenv("DSA_PSRFOLD_ROOT", str(tmp_path))
    r = client.get("/pulsars")
    assert r.status_code == 200
    assert "no psrfold database yet" in r.get_data(as_text=True)
    assert client.get("/pulsars/whatever").status_code == 404
    assert client.get("/pulsars/img/whatever.png").status_code == 404
    assert client.get("/pulsars/history/B1933+16/plot.png").status_code == 404
    assert client.get("/pulsars/history/B1933+16").status_code == 200


def test_empty_db_and_db_without_table(client, tmp_path, monkeypatch):
    import psrfold_synth

    db = tmp_path / "psrfold.sqlite"
    con = sqlite3.connect(db)
    con.execute(psrfold_synth.SCHEMA)
    con.commit()
    con.close()
    monkeypatch.setenv("DSA_PSRFOLD_ROOT", str(tmp_path))
    r = client.get("/pulsars")
    assert r.status_code == 200 and "No pulsars observed" in r.get_data(as_text=True)
    other = tmp_path / "other.sqlite"
    sqlite3.connect(other).close()
    monkeypatch.setenv("DSA_PSRFOLD_DB", str(other))
    r = client.get("/pulsars")
    assert r.status_code == 200 and "no such table" in r.get_data(as_text=True)


def _observed_rows(html):
    """[(psr, n_obs)] of the main page's one-row-per-pulsar table, in page order."""
    return [(p, int(n)) for p, n in re.findall(r'<tr data-psr="([^"]+)" data-n-obs="(\d+)">', html)]


def test_index_lists_unfinished_jobs_and_one_row_per_pulsar(client, env_tree):
    root, rows = env_tree
    html = client.get("/pulsars").get_data(as_text=True)
    # no table of past transits: only jobs that are not finished get a details link
    for r in rows:
        q = quote(r["job_id"], safe="")
        if r["state"] in ("scheduled", "recording", "collected"):
            assert f'href="/pulsars/{q}"' in html, r["job_id"]
        else:
            assert q not in html and r["job_id"] not in html, r["job_id"]
    assert "Planned and active transits" in html
    assert '<span class="psr-state scheduled">scheduled</span>' in html
    # one row per observed pulsar (folded / failed / missing; not scheduled), latest first
    observed = [r for r in rows if r["state"] in ("folded", "failed", "missing")]
    latest = {}
    for r in observed:
        latest[r["psr"]] = max(latest.get(r["psr"], -1.0), r["mjd_transit"])
    want = [(p, sum(1 for r in observed if r["psr"] == p))
            for p in sorted(latest, key=lambda p: -latest[p])]
    assert _observed_rows(html) == want
    assert ("B1933+16", 3) in want and all(p != "B1842+14" for p, _ in want)
    assert 'href="/pulsars/history/B1933%2B16"' in html
    snrs = [r["snr"] for r in rows if r["psr"] == "B1933+16" and r["snr"] is not None]
    assert f"{max(snrs):.1f}" in html                                    # best S/N
    assert "(1 not folded)" in html                                      # the failed B1916+14
    assert f"{len(observed)} observation(s)" in html
    # ?psr= narrows both tables
    html = client.get("/pulsars?psr=B1933%2B16").get_data(as_text=True)
    assert _observed_rows(html) == [("B1933+16", 3)] and "J1922+1733" not in html


def test_detail_and_image(client, env_tree):
    root, rows = env_tree
    folded = next(r for r in rows if r["psr"] == "B1933+16")
    jid = folded["job_id"]
    r = client.get("/pulsars/" + quote(jid, safe=""))
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert f'/pulsars/img/{quote(jid, safe="")}.png' in html
    assert "snr_expected" in html and "result.json" in html
    # raw '+' in the path works too
    assert client.get("/pulsars/" + jid).status_code == 200
    img = client.get(f"/pulsars/img/{quote(jid, safe='')}.png")
    assert img.status_code == 200 and img.mimetype == "image/png"
    assert img.data.startswith(PNG)
    assert client.get("/pulsars/nope_20261204T000000").status_code == 404
    sched = next(r for r in rows if r["state"] == "scheduled")
    html = client.get("/pulsars/" + quote(sched["job_id"], safe="")).get_data(as_text=True)
    assert "No plot yet" in html
    assert client.get(f"/pulsars/img/{quote(sched['job_id'], safe='')}.png").status_code == 404


def test_par_file_and_ppdot_figure(client, env_tree):
    root, rows = env_tree
    folded = next(r for r in rows if r["psr"] == "B1933+16")
    q = quote(folded["job_id"], safe="")
    html = client.get("/pulsars/" + q).get_data(as_text=True)
    assert f"/pulsars/ppdot/{q}.png" in html
    # the ephemeris is displayed (not offered as a download)
    assert "Ephemeris (psr.par)" in html and "PSRJ B1933+16" in html
    assert "/pulsars/par/" not in html
    assert client.get(f"/pulsars/par/{q}.par").status_code == 404
    assert "/pulsars/par/" not in client.get("/pulsars").get_data(as_text=True)
    img = client.get(f"/pulsars/ppdot/{q}.png")
    assert img.status_code == 200 and img.data.startswith(PNG)
    # the history page shows the latest fold's ephemeris and links that fold
    newest = max((r for r in rows if r["psr"] == "B1933+16"), key=lambda r: r["mjd_transit"])
    hist = client.get("/pulsars/history/B1933%2B16").get_data(as_text=True)
    assert "Ephemeris (psr.par)" in hist and "PSRJ B1933+16" in hist
    assert "used by the latest fold" in hist and quote(newest["job_id"], safe="") in hist
    # a scheduled transit has neither; a pulsar never folded says so
    sched = next(r for r in rows if r["state"] == "scheduled")
    sq = quote(sched["job_id"], safe="")
    assert client.get(f"/pulsars/ppdot/{sq}.png").status_code == 404
    assert "no psr.par" in client.get("/pulsars/" + sq).get_data(as_text=True)
    assert "no psr.par" in client.get(
        "/pulsars/history/" + quote(sched["psr"], safe="")).get_data(as_text=True)


def test_snr_time_figure_route_and_cache(client, env_tree, monkeypatch):
    import psrfold_pages
    from dsart.x2.psr import snr_time as ST

    root, rows = env_tree
    folded = next(r for r in rows if r["psr"] == "B1933+16")
    q = quote(folded["job_id"], safe="")
    html = client.get("/pulsars/" + q).get_data(as_text=True)
    assert f'src="/pulsars/snr_time/{q}.png"' in html
    calls = []
    real = ST.compute
    monkeypatch.setattr(ST, "compute", lambda *a, **k: calls.append(a) or real(*a, **k))
    psrfold_pages._SNR_TIME_CACHE.clear()
    for _ in range(2):
        r = client.get(f"/pulsars/snr_time/{q}.png")
        assert r.status_code == 200 and r.mimetype == "image/png" and r.data.startswith(PNG)
    assert len(calls) == 1                                  # second request: from the cache
    # no fold.npz (scheduled), unknown job: 404 and no figure on the page
    sched = next(r for r in rows if r["state"] == "scheduled")
    sq = quote(sched["job_id"], safe="")
    assert client.get(f"/pulsars/snr_time/{sq}.png").status_code == 404
    assert "/pulsars/snr_time/" not in client.get("/pulsars/" + sq).get_data(as_text=True)
    assert client.get("/pulsars/snr_time/nope.png").status_code == 404


def test_snr_time_uses_the_job_track(client, tmp_path, monkeypatch):
    import json

    import psrfold_pages
    import psrfold_synth
    from dsart.x2.psr import plot as P
    from dsart.x2.psr import snr_time as ST

    arrays, meta = P.synthetic_fold(psr="J1935+1616", job_id="J1935+1616_t", nsub=20,
                                    tobs_s=600.0, snr_expected=55.0, seed=2)
    jdir = tmp_path / "20261205" / "J1935+1616_t"
    P.write_fold_npz(str(jdir / "fold.npz"), arrays, meta)
    mt = meta["mjd_transit"]
    spec = {"track": [[mt - 0.004, -0.015, 0.002], [mt, 0.0, 0.002], [mt + 0.004, 0.015, 0.002]]}
    con = sqlite3.connect(tmp_path / "psrfold.sqlite")
    con.execute(psrfold_synth.SCHEMA)
    con.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, spec_json TEXT)")
    con.execute("INSERT INTO transits (job_id, psr, state, result_path) VALUES (?,?,?,?)",
                ("J1935+1616_t", "J1935+1616", "folded", str(jdir / "result.json")))
    con.execute("INSERT INTO jobs VALUES (?, ?)", ("J1935+1616_t", json.dumps(spec)))
    con.commit()
    con.close()
    monkeypatch.setenv("DSA_PSRFOLD_ROOT", str(tmp_path))
    monkeypatch.delenv("DSA_PSRFOLD_DB", raising=False)
    seen = []
    real = ST.render_png
    monkeypatch.setattr(ST, "render_png", lambda d, **k: seen.append(d) or real(d, **k))
    psrfold_pages._SNR_TIME_CACHE.clear()
    r = client.get("/pulsars/snr_time/J1935%2B1616_t.png")
    assert r.status_code == 200 and r.data.startswith(PNG)
    d = seen[-1]
    assert d["track_source"] == "job track" and d["exp_cum"][-1] == pytest.approx(55.0)
    assert d["nsub"] == 20 and d["exp_sub"][10] > d["exp_sub"][0]   # the beam peaks mid-track


def test_index_has_no_tagline(client, env_tree):
    html = client.get("/pulsars").get_data(as_text=True)
    assert "folded from the 2x search" not in html


def test_image_path_must_be_under_root(client, tmp_path, monkeypatch):
    import psrfold_synth

    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG + b"x" * 64)
    (root / "inside.png").write_bytes(PNG + b"y" * 64)
    link = root / "link.png"
    link.symlink_to(outside)
    con = sqlite3.connect(root / "psrfold.sqlite")
    con.execute(psrfold_synth.SCHEMA)
    for jid, plot in (("abs_out", str(outside)), ("rel_out", "../outside.png"),
                      ("sym_out", str(link)), ("etc", "/etc/passwd"),
                      ("ok_rel", "inside.png"), ("ok_abs", str(root / "inside.png"))):
        con.execute("INSERT INTO transits (job_id, psr, state, plot_path) "
                    "VALUES (?, 'B0000+00', 'folded', ?)", (jid, plot))
    con.commit()
    con.close()
    monkeypatch.setenv("DSA_PSRFOLD_ROOT", str(root))
    for jid in ("abs_out", "rel_out", "sym_out", "etc"):
        assert client.get(f"/pulsars/img/{jid}.png").status_code == 404, jid
    for jid in ("ok_rel", "ok_abs"):
        r = client.get(f"/pulsars/img/{jid}.png")
        assert r.status_code == 200 and r.data.startswith(PNG), jid
    # A detail page with a hostile result_path does not read it.
    html = client.get("/pulsars/abs_out").get_data(as_text=True)
    assert "no result.json" in html


def test_history_table_first_and_no_plot(client, env_tree):
    root, rows = env_tree
    r = client.get("/pulsars/history/B1933+16")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert "J1922+1733" not in html
    # the S/N-per-transit plot is gone
    assert "plot.png" not in html and "<img" not in html and 'class="plot-card"' not in html
    assert client.get("/pulsars/history/B1933%2B16/plot.png").status_code == 404
    # the observation table comes first, ahead of the ephemeris
    body = html[html.index("PSR B1933+16 — history"):]
    assert body.index('<table class="psr"') < body.index("Ephemeris (psr.par)")
    # ... and every transit of the pulsar links its detail page
    mine = [x for x in rows if x["psr"] == "B1933+16"]
    for x in mine:
        assert f'href="/pulsars/{quote(x["job_id"], safe="")}"' in html
    assert f"{len(mine)} transit(s)" in html
    html = client.get("/pulsars/history/J0000+0000").get_data(as_text=True)
    assert "No transits of J0000+0000 recorded yet." in html


def test_db_opened_read_only(env_tree, monkeypatch):
    import psrfold_pages

    root, _ = env_tree
    db = root / "psrfold.sqlite"
    before = (db.stat().st_mtime_ns, db.stat().st_size)
    con = psrfold_pages._connect()
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM transits")
    con.close()
    assert (db.stat().st_mtime_ns, db.stat().st_size) == before


# ---------------------------------------------------------------------------
# Planned transits (plan.json from dsart_psrfold)
# ---------------------------------------------------------------------------


def _mjd(t_unix: float) -> float:
    return t_unix / 86400.0 + 40587.0


def _planned(psr, name, t_transit, *, half_s=375.0, lead_s=1800.0, snr=21.3, **kw):
    d = dict(psr=psr, psr_name=name, mjd_transit=_mjd(t_transit),
             mjd_start=_mjd(t_transit - half_s), mjd_stop=_mjd(t_transit + half_s),
             mjd_post=_mjd(t_transit - half_s - lead_s), duration_s=2 * half_s,
             dm=41.49, p0_s=0.375463, s1400_mjy=1.8, w50_ms=None, binary=False,
             low_dm=False, coarse_d=0, fine_dm=50.0, gain_peak=0.61, min_sep_deg=0.4,
             snr_expected=snr)
    d.update(kw)
    return d


def _plan_tree(tmp_path, monkeypatch, *, age_s=20.0, posting=True, db_rows=()):
    import json
    import time as _t

    import psrfold_synth

    now = _t.time()
    plan = dict(version=1, generated_unix=now - age_s, posting=posting, dec_planned=16.2734,
                pointing=dict(ok=posting, known=True, dec_deg=16.2734, dec_el_deg=16.338,
                              n_fresh=97, reasons=[] if posting else ["12 dishes driving"],
                              stable_dec=16.2734 if posting else None),
                lookahead_h=4.0, post_lead_min=30.0, s1400_min_mjy=0.5, dec_half_width_deg=1.6,
                stable_min_s=120.0, n_catalog=10,
                transits=[
                    _planned("J1844+1454", "B1842+14", now - 7200.0),          # ended: hidden
                    _planned("J1915+1606", "B1913+16", now + 120.0, snr=8.8),  # in progress
                    _planned("J1935+1616", "B1933+16", now + 1500.0, snr=1648.1),  # posted
                    _planned("J1926+1648", "B1924+16", now + 3000.0, snr=26.2, low_dm=True),
                ])
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    con = sqlite3.connect(str(tmp_path / "psrfold.sqlite"))
    con.execute(psrfold_synth.SCHEMA)
    for r in db_rows:
        con.execute("INSERT INTO transits (job_id, psr, mjd_transit, state, snr_expected, "
                    "updated_unix) VALUES (?,?,?,?,?,?)", r)
    con.commit()
    con.close()
    monkeypatch.setenv("DSA_PSRFOLD_ROOT", str(tmp_path))
    monkeypatch.delenv("DSA_PSRFOLD_DB", raising=False)
    monkeypatch.delenv("DSA_PSRFOLD_PLAN", raising=False)
    return now


def test_plan_table_states_and_join(client, tmp_path, monkeypatch):
    import time as _t
    now = _t.time()
    rows = [("J1935+1616_old", "J1935+1616", _mjd(now + 1500.0), "cancelled", 1600.0, now - 300),
            ("J1935+1616_new", "J1935+1616", _mjd(now + 1500.0), "scheduled", 1648.1, now - 60)]
    _plan_tree(tmp_path, monkeypatch, db_rows=rows)
    html = client.get("/pulsars").get_data(as_text=True)
    assert "Planned and active transits" in html and "10 catalogue pulsars" in html
    assert "B1842+14" not in html                          # window over: only in the DB table
    assert html.index("B1913+16") < html.index("B1933+16") < html.index("B1924+16")
    # B1913+16: in progress, not in the DB yet -> "posting"; B1933+16 joined to the live row
    assert 'class="psr-now"' in html and "left</td>" in html
    assert '<span class="psr-state posting">posting</span>' in html
    assert '<span class="psr-state scheduled">scheduled</span>' in html
    assert 'href="/pulsars/J1935%2B1616_new"' in html and "J1935+1616_old" not in html
    assert '<span class="psr-state planned">planned</span>' in html and "job posts in" in html
    assert "1648.1" in html and "(low DM)" in html
    assert "Plan is" not in html and "Pointing not stable" not in html
    # ?psr= narrows the plan too
    html = client.get("/pulsars?psr=B1924%2B16").get_data(as_text=True)
    assert "B1924+16" in html and "B1913+16" not in html and "B1933+16" not in html


def test_active_rows_and_observed_pulsars_with_plan(client, tmp_path, monkeypatch):
    import time as _t
    now = _t.time()
    sd = 86164.0
    rows = [  # (job_id, psr, mjd_transit, state, snr_expected, updated_unix)
        ("J1844+1454_c", "J1844+1454", _mjd(now - 7200.0), "collected", 25.0, now - 60),
        ("J2000+0000_r", "J2000+0000", _mjd(now - 900.0), "recording", 5.0, now - 30),
        ("J1915+1606_f", "J1915+1606", _mjd(now - sd), "folded", 8.8, now - sd),
        ("J1915+1606_x", "J1915+1606", _mjd(now - 2 * sd), "cancelled", 8.8, now - 2 * sd),
        ("J1915+1606_m", "J1915+1606", _mjd(now - 3 * sd), "missing", 8.8, now - 3 * sd),
    ]
    _plan_tree(tmp_path, monkeypatch, db_rows=rows)
    html = client.get("/pulsars").get_data(as_text=True)
    # an ended plan transit stays while its job is still in progress; a DB-only
    # in-progress job (not in the plan) is listed ahead of the plan's rows
    assert html.index("J2000+0000") < html.index("B1842+14") < html.index("B1913+16")
    assert "transit 15m ago" in html and '<span class="psr-state recording">recording</span>' in html
    assert "ended 1h" in html and "beam pulled, fold pending" in html
    for jid in ("J1844+1454_c", "J2000+0000_r"):
        assert f'href="/pulsars/{quote(jid, safe="")}"' in html
    # finished jobs are not listed; the pulsar table counts folded + missing, not cancelled
    for jid in ("J1915+1606_f", "J1915+1606_x", "J1915+1606_m"):
        assert quote(jid, safe="") not in html
    assert _observed_rows(html) == [("J1915+1606", 2)]
    assert "(1 not folded)" in html
    # with no plan.json the in-progress DB rows are still listed
    (tmp_path / "plan.json").unlink()
    html = client.get("/pulsars").get_data(as_text=True)
    assert "no plan yet" in html
    assert html.index("J1844+1454") < html.index("J2000+0000")          # oldest first
    assert html.count("beam pulled, fold pending") == 1                 # listed once


def test_plan_stale_and_unstable_banners(client, tmp_path, monkeypatch):
    _plan_tree(tmp_path, monkeypatch, age_s=1800.0, posting=False)
    html = client.get("/pulsars").get_data(as_text=True)
    assert "Plan is 30m old" in html
    assert "Pointing not stable: 12 dishes driving" in html
    assert '<span class="psr-state waiting">waiting</span>' in html
    assert "posts once the pointing is stable" in html


def test_plan_missing_or_bad(client, tmp_path, monkeypatch):
    monkeypatch.setenv("DSA_PSRFOLD_ROOT", str(tmp_path))
    monkeypatch.delenv("DSA_PSRFOLD_PLAN", raising=False)
    html = client.get("/pulsars").get_data(as_text=True)
    assert "no plan yet" in html and "is dsart_psrfold running?" in html
    (tmp_path / "plan.json").write_text("{not json")
    r = client.get("/pulsars")
    assert r.status_code == 200 and "plan unreadable" in r.get_data(as_text=True)


def test_fmt_span():
    import psrfold_pages as P
    assert P.fmt_span(40.2) == "40s" and P.fmt_span(720) == "12m"
    assert P.fmt_span(3900) == "1h 05m" and P.fmt_span(-5) == "0s"


# ---------------------------------------------------------------------------
# Beam kind (box / ring fan-beam / mixed)
# ---------------------------------------------------------------------------


def _beam_tree(tmp_path, monkeypatch):
    """A DB with a jobs table: ring (schema 2 kind), mixed (segments only), box
    (schema 1 spec), a ring fold known only from its notes, and a box fold with
    neither. The ring and box folds have a result.json with segments_s."""
    import json
    import time as _t

    import psrfold_synth

    now = _t.time()
    day = 86164.0
    res = tmp_path / "20261206" / "J0659+1414_r" / "result.json"
    res.parent.mkdir(parents=True)
    res.write_text(json.dumps({
        "kind": "ring", "response_map": "baselines:ring", "response_map_ring": "baselines:ring",
        "segments_s": [[0.0, 347.7, "ring"], [347.7, 361.0, "gap"], [361.0, 920.1, "ring"]]}))
    box_res = tmp_path / "20261206" / "J1136+1551_b" / "result.json"
    box_res.parent.mkdir(parents=True)
    box_res.write_text(json.dumps({
        "kind": "box", "response_map": "baselines:kb1.75x1.75b2.69,3.06",
        "segments_s": [[0.0, 169.3, "box"], [169.3, 181.8, "gap"], [181.8, 750.3, "box"]]}))
    rows = [  # job_id, psr, mjd_transit, state, notes, result_path
        ("J0659+1414_r", "J0659+1414", _mjd(now - 3600), "folded",
         "RING job (fan-beam tap): ring 920 s; S/N_exp ring 10.5", str(res)),
        ("J0659+1414_n", "J0659+1414", _mjd(now - 3600 - day), "folded",
         "RING job (fan-beam tap): ring 920 s", None),
        ("J0659+1414_m", "J0659+1414", _mjd(now - 3600 - 2 * day), "folded", "", None),
        ("J1136+1551_b", "J1136+1551", _mjd(now - 1800), "folded", "", str(box_res)),
        ("J1136+1551_o", "J1136+1551", _mjd(now - 1800 - day), "folded", None, None),
    ]
    specs = {
        "J0659+1414_r": {"schema": 2, "kind": "ring", "segments": [[1.0, 2.0, "ring"]]},
        "J0659+1414_m": {"schema": 2, "segments": [[1.0, 1.5, "ring"], [1.5, 2.0, "box"]]},
        "J1136+1551_b": {"schema": 1, "track": []},
    }
    con = sqlite3.connect(str(tmp_path / "psrfold.sqlite"))
    con.execute(psrfold_synth.SCHEMA)
    con.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, spec_json TEXT)")
    for jid, psr, mt, st, notes, rp in rows:
        con.execute("INSERT INTO transits (job_id, psr, mjd_transit, state, snr, notes, "
                    "result_path, updated_unix) VALUES (?,?,?,?,?,?,?,?)",
                    (jid, psr, mt, st, 12.0, notes, rp, now))
    for jid, s in specs.items():
        con.execute("INSERT INTO jobs VALUES (?, ?)", (jid, json.dumps(s)))
    con.commit()
    con.close()
    monkeypatch.setenv("DSA_PSRFOLD_ROOT", str(tmp_path))
    monkeypatch.delenv("DSA_PSRFOLD_DB", raising=False)
    monkeypatch.delenv("DSA_PSRFOLD_PLAN", raising=False)
    return now


def test_beam_kind_from_spec_segments_notes(tmp_path, monkeypatch):
    import psrfold_pages as P
    _beam_tree(tmp_path, monkeypatch)
    kinds = {r["job_id"]: r["kind"] for r in P.fetch_observed()}
    assert kinds == {"J0659+1414_r": "ring", "J0659+1414_n": "ring", "J0659+1414_m": "mixed",
                     "J1136+1551_b": "box", "J1136+1551_o": "box"}
    assert P._spec_kind("{not json") is None and P._spec_kind('{"schema": 1}') == "box"
    assert P._kind_of_segments([[0, 1, "gap"]]) is None
    assert P._notes_kind("MIXED job (box + fan-beam taps)") == "mixed"


def test_beam_kind_without_jobs_table_is_box(client, env_tree):
    import psrfold_pages as P
    assert {r["kind"] for r in P.fetch_observed()} == {"box"}
    html = client.get("/pulsars/history/B1933+16").get_data(as_text=True)
    assert '<span class="psr-beam box">box</span>' in html


def test_beam_column_history_observed_and_detail(client, tmp_path, monkeypatch):
    _beam_tree(tmp_path, monkeypatch)
    html = client.get("/pulsars/history/J0659+1414").get_data(as_text=True)
    assert html.count('<span class="psr-beam ring">ring</span>') == 2
    assert html.count('<span class="psr-beam mixed">mixed</span>') == 1
    html = client.get("/pulsars").get_data(as_text=True)
    assert '<span class="psr-beam ring">ring 2</span>' in html
    assert '<span class="psr-beam mixed">mixed 1</span>' in html
    assert '<span class="psr-beam box">box 2</span>' in html
    # ring detail: seconds per beam from segments_s, the ring response map, no box note
    html = client.get("/pulsars/J0659%2B1414_r").get_data(as_text=True)
    assert 'id="psr-beam-kind">ring beam<' in html
    assert re.search(r'ring \(s\)</div><div class="v">907<', html)
    assert re.search(r'box \(s\)</div><div class="v">0<', html)
    assert re.search(r'tap gaps \(s\)</div><div class="v">13<', html)
    assert "map baselines:ring" in html and "box only:" not in html
    # box detail explains why no ring was recorded
    html = client.get("/pulsars/J1136%2B1551_b").get_data(as_text=True)
    assert 'id="psr-beam-kind">box beam<' in html and "box only: the window ends" in html
    assert re.search(r'box \(s\)</div><div class="v">738<', html)
    # a pre-ring fold: kind only, no seconds, no note
    html = client.get("/pulsars/J1136%2B1551_o").get_data(as_text=True)
    assert 'id="psr-beam-kind">box beam<' in html
    assert "ring (s)" not in html and "box only:" not in html


def test_plan_beam_column_and_ring_planning(client, tmp_path, monkeypatch):
    import json
    _plan_tree(tmp_path, monkeypatch)
    p = tmp_path / "plan.json"
    plan = json.loads(p.read_text())
    html = client.get("/pulsars").get_data(as_text=True)
    assert "psr-ring-planning" not in html                      # a pre-ring plan: no header
    assert html.count('<span class="psr-beam box">box</span>') == 3   # no kind -> box
    plan["ring"] = {"enabled": True, "capable": True, "reason": "", "n_halves": 8}
    plan["transits"][2].update(kind="ring", snr_by_src={"ring": 7.0})
    plan["transits"][3].update(segments=[[0, 1, "ring"], [1, 2, "box"], [2, 3, "ring"]],
                               snr_by_src={"box": 20.1, "ring": 3.2})
    p.write_text(json.dumps(plan))
    html = client.get("/pulsars").get_data(as_text=True)
    assert "ring (fan-beam) planning on (8 search halves ring-capable)" in html
    assert '<span class="psr-beam ring">ring</span>' in html
    assert '<span class="psr-beam mixed">mixed</span>' in html and "(box 20.1, ring 3.2)" in html
    assert 'title="by beam: ring 7.0"' in html
    plan["ring"] = {"enabled": True, "capable": False, "reason": "s3g1 not ring-capable"}
    p.write_text(json.dumps(plan))
    html = client.get("/pulsars").get_data(as_text=True)
    assert "ring planning on but not usable (s3g1 not ring-capable): box jobs only" in html
    plan["ring"] = {"enabled": False}
    p.write_text(json.dumps(plan))
    assert "ring (fan-beam) planning off" in client.get("/pulsars").get_data(as_text=True)
    # a bright box transit with ring wings
    plan["transits"][2].update(kind="mixed", main_window=[1.0, 2.0], snr_wings=98.4,
                               snr_by_src={"box": 450.2}, segments=None)
    p.write_text(json.dumps(plan))
    html = client.get("/pulsars").get_data(as_text=True)
    assert '<span class="psr-beam wings">wings</span>' in html and "(box 450.2, wings 98.4)" in html


def test_non_detections_show_upper_limits(client, tmp_path, monkeypatch):
    """A fold below DETECT_SNR_MIN (6) is a non-detection: 'n.d.' and the efficiency as an
    upper limit (6 / expected) in every table and on the detail page, judged from the DB
    S/N (so folds from before the verdict are classified); detections are unchanged."""
    import time as _t

    import psrfold_pages as P
    import psrfold_synth

    assert P.DETECT_SNR_MIN == 6.0
    v = P.view_row(dict(state="folded", snr=4.6, snr_expected=7.0, efficiency=0.657))
    assert v["nd"] and v["efficiency"] == "< 0.86" and "not detected" in v["nd_title"]
    v = P.view_row(dict(state="folded", snr=15.9, snr_expected=10.5, efficiency=1.514))
    assert not v["nd"] and v["efficiency"] == "1.51"
    assert not P.view_row(dict(state="failed", snr=None))["nd"]
    now = _t.time()
    con = sqlite3.connect(str(tmp_path / "psrfold.sqlite"))
    con.execute(psrfold_synth.SCHEMA)
    for jid, psr, mt, snr, exp, eff in (
            ("J0611+1436_r", "J0611+1436", _mjd(now - 7200), 4.6, 7.0, 0.657),
            ("J0659+1414_r", "J0659+1414", _mjd(now - 3600), 15.9, 10.5, 1.514)):
        con.execute("INSERT INTO transits (job_id, psr, mjd_transit, state, snr, snr_expected, "
                    "efficiency, updated_unix) VALUES (?,?,?,?,?,?,?,?)",
                    (jid, psr, mt, "folded", snr, exp, eff, now))
    con.commit()
    con.close()
    monkeypatch.setenv("DSA_PSRFOLD_ROOT", str(tmp_path))
    monkeypatch.delenv("DSA_PSRFOLD_DB", raising=False)
    monkeypatch.delenv("DSA_PSRFOLD_PLAN", raising=False)
    html = client.get("/pulsars").get_data(as_text=True)
    assert "0/1 detected" in html and "1/1 detected" in html
    assert html.count('class="psr-nd"') == 1 and "&lt; 0.86" in html and "1.51" in html
    html = client.get("/pulsars/history/J0611+1436").get_data(as_text=True)
    assert 'class="psr-nd"' in html and "&lt; 0.86" in html
    html = client.get("/pulsars/J0611%2B1436_r").get_data(as_text=True)
    assert 'id="psr-nd"' in html and "efficiency (upper limit)" in html and "&lt; 0.86" in html
    html = client.get("/pulsars/J0659%2B1414_r").get_data(as_text=True)
    assert 'id="psr-nd"' not in html and re.search(r'efficiency</div><div class="v">1.51<', html)
    # ring wings: a wing non-detection gives the upper limits; a main non-detection no ratio
    w = dict(snr=4.1, snr_expected_eqw=16.5, efficiency_eqw=0.25, main_efficiency_eqw=0.8,
             ring_over_box=0.31, detect_snr_min=6.0, efficiency_eqw_upper=6.0 / 16.5,
             duration_s=640.0)
    b = P.beam_view(dict(snr=60.0, snr_expected=65.0), dict(wings=w, main_window=[1, 2]))
    assert b["wings"]["nd"] and b["wings"]["efficiency"] == "< 0.36"
    assert b["wings"]["ring_over_box"] == "< 0.45"
    b = P.beam_view(dict(snr=60.0, snr_expected=65.0),
                    dict(wings=dict(w, snr=20.0, efficiency_eqw=1.21), main_window=[1, 2]))
    assert not b["wings"]["nd"] and b["wings"]["ring_over_box"] == "0.31"
    b = P.beam_view(dict(snr=4.0, snr_expected=65.0), dict(wings=w, main_window=[1, 2]))
    assert b["wings"]["ring_over_box"] == P.DASH


def test_wings_job_kind_detail_and_plot(client, tmp_path, monkeypatch):
    import json
    import time as _t

    import psrfold_synth

    now = _t.time()
    d = tmp_path / "20261206" / "J1136+1551_w"
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps({
        "kind": "box", "main_window": [61380.6, 61380.61],
        "response_map": "baselines:kb1.75x1.75b2.69,3.06",
        "segments_s": [[0.0, 750.3, "box"]],
        "wings": {"snr": 23.4, "snr_expected": 110.0, "snr_expected_eqw": 101.2, "efficiency": 0.21,
                  "efficiency_eqw": 0.2312, "main_efficiency_eqw": 0.2257, "ring_over_box": 1.0244,
                  "duration_s": 641.6}}))
    con = sqlite3.connect(str(tmp_path / "psrfold.sqlite"))
    con.execute(psrfold_synth.SCHEMA)
    con.execute("CREATE TABLE jobs (job_id TEXT PRIMARY KEY, spec_json TEXT)")
    con.execute("INSERT INTO transits (job_id, psr, mjd_transit, state, snr, notes, result_path, "
                "updated_unix) VALUES (?,?,?,?,?,?,?,?)",
                ("J1136+1551_w", "J1136+1551", _mjd(now - 600), "folded", 99.7,
                 "WINGS job (box window + ring wings, folded apart): ...", str(d / "result.json"), now))
    con.execute("INSERT INTO jobs VALUES (?, ?)", ("J1136+1551_w", json.dumps(
        {"schema": 2, "kind": "mixed", "main_window": [61380.6, 61380.61],
         "segments": [[1, 2, "ring"], [2, 3, "box"], [3, 4, "ring"]]})))
    con.commit()
    con.close()
    monkeypatch.setenv("DSA_PSRFOLD_ROOT", str(tmp_path))
    monkeypatch.delenv("DSA_PSRFOLD_DB", raising=False)
    html = client.get("/pulsars/history/J1136+1551").get_data(as_text=True)
    assert '<span class="psr-beam wings">wings</span>' in html
    html = client.get("/pulsars/J1136%2B1551_w").get_data(as_text=True)
    assert 'id="psr-beam-kind">wings beam<' in html and 'id="psr-wings"' in html
    assert "main (box) window only" in html and "box only:" not in html
    assert re.search(r'ring / box</div><div class="v">1.02<', html)
    assert re.search(r'wing S/N</div><div class="v">23.4<', html)
    assert re.search(r'expected</div><div class="v">101.2<', html)
    assert "/pulsars/wings/" not in html                      # no wing plot yet
    assert client.get("/pulsars/wings/J1136%2B1551_w.png").status_code == 404
    (d / "wings").mkdir()
    (d / "wings" / "plot.png").write_bytes(PNG + b"\0" * 64)
    html = client.get("/pulsars/J1136%2B1551_w").get_data(as_text=True)
    assert 'src="/pulsars/wings/J1136%2B1551_w.png"' in html
    r = client.get("/pulsars/wings/J1136%2B1551_w.png")
    assert r.status_code == 200 and r.data.startswith(PNG)
    # a failed wing fold says so
    rj = json.loads((d / "result.json").read_text())
    rj["wings"] = {"error": "keep_mjd selects only 0 samples"}
    (d / "result.json").write_text(json.dumps(rj))
    html = client.get("/pulsars/J1136%2B1551_w").get_data(as_text=True)
    assert "wing fold failed: keep_mjd selects only 0 samples" in html


def test_wings_job_box_and_ring_on_the_same_figures(client, tmp_path, monkeypatch):
    """A wings job with both fold.npz: the joined fold page and the whole-transit S/N vs
    time replace the box-only figures; the separate folds stay one click away."""
    import json

    import psrfold_pages
    import psrfold_synth
    from dsart.x2.psr import plot as P
    from dsart.x2.psr import snr_time as ST

    mt = 61380.9356
    d = tmp_path / "20261206" / "J1935+1616_w"
    main, mm = P.synthetic_fold(psr="J1935+1616", job_id="J1935+1616_w", mjd_transit=mt,
                                nsub=10, tobs_s=300.0, snr_expected=80.0, seed=3)
    wing, wm = P.synthetic_fold(psr="J1935+1616", job_id="J1935+1616_w", mjd_transit=mt,
                                nsub=20, tobs_s=600.0, snr=20.0, snr_expected=30.0, seed=4)
    mm.update(tstart_mjd=mt - 150.0 / 86400.0, kind="box")
    wm.update(tstart_mjd=mt - 300.0 / 86400.0, kind="ring")
    P.write_fold_npz(str(d / "fold.npz"), main, mm)
    P.write_fold_npz(str(d / "wings" / "fold.npz"), wing, wm)
    for name in ("plot.png", "wings/plot.png"):
        (d / name).write_bytes(PNG + b"\0" * 64)
    (d / "result.json").write_text(json.dumps({
        "kind": "box", "main_window": [mt - 150.0 / 86400.0, mt + 150.0 / 86400.0],
        "wings": {"snr": 20.0, "snr_expected": 30.0, "efficiency_eqw": 0.7,
                  "main_efficiency_eqw": 0.6, "ring_over_box": 1.17, "duration_s": 300.0}}))
    con = sqlite3.connect(str(tmp_path / "psrfold.sqlite"))
    con.execute(psrfold_synth.SCHEMA)
    con.execute("INSERT INTO transits (job_id, psr, mjd_transit, state, snr, plot_path, "
                "result_path) VALUES (?,?,?,?,?,?,?)",
                ("J1935+1616_w", "J1935+1616", mt, "folded", 45.0, str(d / "plot.png"),
                 str(d / "result.json")))
    con.commit()
    con.close()
    monkeypatch.setenv("DSA_PSRFOLD_ROOT", str(tmp_path))
    monkeypatch.delenv("DSA_PSRFOLD_DB", raising=False)
    q = "J1935%2B1616_w"
    html = client.get("/pulsars/" + q).get_data(as_text=True)
    assert f'src="/pulsars/combined/{q}.png"' in html and 'id="psr-combined"' in html
    assert f'src="/pulsars/snr_time/{q}.png"' in html
    assert 'id="psr-separate-folds"' in html                  # both separate folds, collapsed
    assert f'src="/pulsars/img/{q}.png"' in html and f'src="/pulsars/wings/{q}.png"' in html
    assert "on the same axes" in html
    psrfold_pages._COMBINED_CACHE.clear()
    r = client.get(f"/pulsars/combined/{q}.png")
    assert r.status_code == 200 and r.mimetype == "image/png" and r.data.startswith(PNG)
    seen = []
    real = ST.render_png
    monkeypatch.setattr(ST, "render_png", lambda dd, **k: seen.append(dd) or real(dd, **k))
    psrfold_pages._SNR_TIME_CACHE.clear()
    r = client.get(f"/pulsars/snr_time/{q}.png")
    assert r.status_code == 200 and r.data.startswith(PNG)
    assert seen[-1].get("combined") and seen[-1]["n_box"] == 10 and seen[-1]["n_ring"] == 10
    # without the wing fold: box-only page, no joined figure
    (d / "wings" / "fold.npz").unlink()
    html = client.get("/pulsars/" + q).get_data(as_text=True)
    assert "/pulsars/combined/" not in html and 'id="psr-separate-folds"' not in html
    assert f'src="/pulsars/img/{q}.png"' in html
    assert client.get(f"/pulsars/combined/{q}.png").status_code == 404
