"""psrfold WEB: the dashboard's Pulsars tab against a temp psrfold tree.

Boots the real dsa_monitor app (RFI poller stubbed, as in
tests/test_dsa_monitor_sefd_routes.py) and points the tab at a synthetic
tree via DSA_PSRFOLD_ROOT / DSA_PSRFOLD_DB. Needs the dashboard's env
(flask + matplotlib + numpy): on h23

    PYTHONPATH=src /home/ubuntu/anaconda3/envs/dsart_h23/bin/python -m pytest tests/x2/test_psrfold_dashboard.py
"""

from __future__ import annotations

import os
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
            "/pulsars/history/<psr>", "/pulsars/history/<psr>/plot.png"} <= rules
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
    r = client.get("/pulsars/history/B1933+16/plot.png")
    assert r.status_code == 200 and r.data.startswith(PNG)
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
    assert r.status_code == 200 and "No transits recorded" in r.get_data(as_text=True)
    other = tmp_path / "other.sqlite"
    sqlite3.connect(other).close()
    monkeypatch.setenv("DSA_PSRFOLD_DB", str(other))
    r = client.get("/pulsars")
    assert r.status_code == 200 and "no such table" in r.get_data(as_text=True)


def test_table_newest_first_and_filter(client, env_tree):
    root, rows = env_tree
    html = client.get("/pulsars").get_data(as_text=True)
    for r in rows:
        assert r["job_id"] in html or quote(r["job_id"], safe="") in html
    by_mjd = sorted(rows, key=lambda r: -r["mjd_transit"])
    pos = [html.index(quote(r["job_id"], safe="")) for r in by_mjd]
    assert pos == sorted(pos)
    for s in ("folded", "failed", "scheduled"):
        assert f'psr-state {s}' in html
    html = client.get("/pulsars?psr=B1933%2B16").get_data(as_text=True)
    assert "B1933+16" in html and "J1922+1733" not in html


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


def test_history(client, env_tree):
    html = client.get("/pulsars/history/B1933+16").get_data(as_text=True)
    assert "/pulsars/history/B1933%2B16/plot.png" in html
    assert "J1922+1733" not in html
    r = client.get("/pulsars/history/B1933%2B16/plot.png")
    assert r.status_code == 200 and r.data.startswith(PNG)
    assert "no-store" in r.headers.get("Cache-Control", "")
    r = client.get("/pulsars/history/J0000+0000/plot.png")
    assert r.status_code == 200 and r.data.startswith(PNG)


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
