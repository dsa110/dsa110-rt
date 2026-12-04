"""psrfold scheduler: transit geometry, job schema, pointing stability, cancel + re-plan.

Synthetic only (no psrcat, no etcd, no /dataz): fake etcd store, temp SQLite DB,
fake node I/O. Needs astropy (the C1 astrometry); skips cleanly without it.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("astropy")

from dsart.x2.psr import expected as E                                   # noqa: E402
from dsart.x2.psr import schedule as S                                   # noqa: E402
from dsart.x2.psr.catalog import Pulsar, parse_psrcat_csv                # noqa: E402
from dsart.x2.psr.db import PsrDb                                        # noqa: E402
from dsart.services import psrfold as SV                                 # noqa: E402

DEC0 = 16.2734
LAT = 37.2339
NOW = 1796420000.0          # 2026-12-04 ~22:13 UTC
LIM = 0.48 * 256 * 2.1817e-4


def _plan():
    """Small fake TieredDmPlan: fine DMs 50..3000, 8 fines per coarse."""
    fine = np.linspace(50.0, 3000.0, 400)
    return SimpleNamespace(fine_dm=fine, fine_to_coarse=(np.arange(400) // 50).astype(np.int32))


def _psr_transiting_at(t_unix: float, dec: float = DEC0, name: str = "J0000+0000", **kw) -> Pulsar:
    from dsart.x2.psr.astrometry import lst_apparent_deg
    ra_app = float(lst_apparent_deg(S.unix_to_mjd(t_unix)))
    d = dict(name=name, jname=name, raj="", decj="", ra_deg=ra_app, dec_deg=dec, p0_s=0.5, dm=150.0,
             s1400_mjy=5.0, w50_ms=10.0, binary="")
    d.update(kw)
    return Pulsar(**d)


# ----------------------------------------------------------------------------- geometry
def test_transit_window_track_and_limits():
    psr = _psr_transiting_at(NOW + 1800.0, dec=DEC0 + 0.3)
    tp = S.plan_transit(psr, DEC0, S.unix_to_mjd(NOW), plan=_plan())
    assert tp is not None
    # transit close to the requested time (precession moves the apparent RA ~1-2 min)
    assert abs(S.mjd_to_unix(tp.mjd_transit) - (NOW + 1800.0)) < 300.0
    assert tp.mjd_start < tp.mjd_transit < tp.mjd_stop
    # l-limited window: |l| <= 0.48 N cell -> ~2 x 6.4 min at dec 16
    assert 600.0 < tp.duration_s < 900.0
    tr = np.asarray(tp.track)
    assert tr.shape[1] == 3 and tr.shape[0] >= 2
    assert np.all(np.diff(tr[:, 0]) > 0)
    assert np.max(np.diff(tr[:, 0])) * 86400.0 <= 10.0 + 1e-6
    assert tr[0, 0] == pytest.approx(tp.mjd_start) and tr[-1, 0] == pytest.approx(tp.mjd_stop)
    assert np.all(np.abs(tr[:, 1]) <= LIM + 1e-9) and np.all(np.abs(tr[:, 2]) <= LIM + 1e-9)
    # l decreases through transit (east -> west), m ~ constant (dec offset 0.3 deg)
    assert tr[0, 1] > 0 > tr[-1, 1]
    assert np.all(np.diff(tr[:, 1]) < 0)
    assert np.allclose(tr[:, 2], np.radians(0.3), atol=0.003)
    assert min(tp.gain) >= 0.25
    assert tp.snr_expected > 0


def test_out_of_field_and_gain_limit():
    psr = _psr_transiting_at(NOW + 1800.0, dec=DEC0 + 2.0)        # |m| > limit
    assert S.plan_transit(psr, DEC0, S.unix_to_mjd(NOW), plan=_plan()) is None
    # gain-limited case: tighten gain_min so the beam, not the field, sets the window
    psr = _psr_transiting_at(NOW + 1800.0, dec=DEC0)
    wide = S.plan_transit(psr, DEC0, S.unix_to_mjd(NOW), plan=_plan())
    narrow = S.plan_transit(psr, DEC0, S.unix_to_mjd(NOW), plan=_plan(), gain_min=0.9)
    assert narrow.duration_s < wide.duration_s
    assert min(narrow.gain) >= 0.9


def test_dm_indices_and_low_dm():
    p = _plan()
    cd, fg, low = S.dm_indices(20.0, p.fine_dm, p.fine_to_coarse)
    assert (fg, cd, low) == (0, 0, True)
    cd, fg, low = S.dm_indices(158.52, p.fine_dm, p.fine_to_coarse)
    assert not low and abs(p.fine_dm[fg] - 158.52) <= np.diff(p.fine_dm).max()
    assert cd == p.fine_to_coarse[fg]


def test_dm_indices_live_plan():
    path = Path(S.DM_PLAN_PATH)
    if not path.exists():
        pytest.skip("live DM plan not on this host")
    plan = S.load_plan(str(path))
    cd, fg, low = S.dm_indices(158.52, plan.fine_dm, plan.fine_to_coarse)
    assert not low and plan.fine_to_coarse[fg] == cd
    assert abs(plan.fine_dm[fg] - 158.52) < 3.0
    assert S.dm_indices(41.49, plan.fine_dm, plan.fine_to_coarse)[2] is True


def test_job_spec_schema():
    psr = _psr_transiting_at(NOW + 1800.0)
    tp = S.plan_transit(psr, DEC0, S.unix_to_mjd(NOW), plan=_plan())
    spec = S.job_spec(tp, tp.job_tag, created_unix=NOW)
    S.validate_job_spec(spec)
    js = json.loads(json.dumps(spec))
    for k in ("schema", "job_id", "psr", "dm", "coarse_d", "fine_global", "priority",
              "mjd_start", "mjd_stop", "track", "created_unix"):
        assert k in js
    assert js["job_id"].startswith("J0000+0000_") and len(js["job_id"].split("_")[1]) == 15
    assert isinstance(js["coarse_d"], int) and isinstance(js["fine_global"], int)
    bad = dict(spec, track=spec["track"][::3])
    with pytest.raises(ValueError):
        S.validate_job_spec(bad)


def test_expected_snr_radiometer():
    # 1 mJy, SEFD 110 Jy, 2 pol x 187.5 MHz x 100 s at unit gain, P 1 s, W 50 ms
    snr = E.expected_snr(s1400_mjy=1.0, p0_s=1.0, w50_ms=50.0, gain=np.ones(10), dt_s=10.0)
    ref = 1e-3 / 110.0 * math.sqrt(2 * 187.5e6 * 100.0) * math.sqrt(0.95 / 0.05)
    assert snr == pytest.approx(ref, rel=1e-9)
    assert E.beam_gain(E.fwhm_rad() / 2) == pytest.approx(0.5)
    assert E.duty_factor(1.0, float("nan")) == pytest.approx(math.sqrt(0.95 / 0.05))


def test_gridding_taper():
    # nearest-cell (pillbox) gridding: sinc(l / FoV) sinc(m / FoV), FoV = 256 cells
    fov = E.N_GRID * E.CELL_RAD
    assert E.gridding_taper(0.0, 0.0) == pytest.approx(1.0)
    assert E.gridding_taper(0.25 * fov, 0.0) == pytest.approx(math.sin(math.pi / 4) / (math.pi / 4))   # 0.900
    assert E.gridding_taper(0.0, -0.5 * fov) == pytest.approx(2.0 / math.pi)                          # 0.637
    assert E.gridding_taper(0.5 * fov, 0.5 * fov) == pytest.approx((2.0 / math.pi) ** 2)
    g = np.array([1.0, 0.5])
    assert E.taper_factor(g, np.array([1.0, 1.0]), 10.0) == pytest.approx(1.0)
    assert E.taper_factor(g, np.array([0.5, 0.5]), 10.0) == pytest.approx(0.5)
    # the expected S/N scales with the taper (gain * taper inside the integral)
    a = E.expected_snr(s1400_mjy=1.0, p0_s=1.0, w50_ms=50.0, gain=np.ones(10), dt_s=10.0)
    b = E.expected_snr(s1400_mjy=1.0, p0_s=1.0, w50_ms=50.0, gain=0.8 * np.ones(10), dt_s=10.0)
    assert b == pytest.approx(0.8 * a)


def test_parse_psrcat_csv():
    txt = ("B1933+16;J1935+1616;19:35:47.8;+16:16:39.9;0.358738;158.52;57.80;6.000;*;\n"
           "J1935+1726;J1935+1726;19:35:03.9;+17:26:28.4;0.004200;61.60;0.68;*;ELL1;\n")
    a, b = parse_psrcat_csv(txt)
    assert a.name == "B1933+16" and a.jname == "J1935+1616" and a.binary == ""
    assert a.ra_deg == pytest.approx(293.949166, abs=1e-5) and a.dec_deg == pytest.approx(16.27775, abs=1e-5)
    assert math.isnan(b.w50_ms) and b.binary == "ELL1"


# ----------------------------------------------------------------------------- pointing
def _ants(dec: float, t_unix: float, *, n: int = 97, moving: int = 0, el_err: float = 0.0):
    el = dec + 90.0 - LAT
    out = []
    for i in range(n):
        out.append(dict(ant_num=i + 1, time=S.unix_to_mjd(t_unix), ant_el=el + el_err,
                        ant_cmd_el=el, drv_act=1 if i < moving else 0, drv_state=2, brake_on=True))
    return out


def _arr(dec: float, set_unix: float):
    return {"time": S.unix_to_mjd(set_unix), "dec_deg": dec}


def test_evaluate_pointing_rules():
    t = NOW
    ok = S.evaluate_pointing(_arr(DEC0, t - 3600), _ants(DEC0, t), {"state": "idle"}, t)
    assert ok.ok and ok.dec_el_deg == pytest.approx(DEC0, abs=1e-6)
    assert not S.evaluate_pointing(_arr(DEC0, t - 3600), _ants(DEC0, t, moving=15), None, t).ok
    assert not S.evaluate_pointing(_arr(DEC0, t - 3600), _ants(DEC0, t, el_err=0.3), None, t).ok
    assert not S.evaluate_pointing(_arr(DEC0, t - 3600), _ants(DEC0 + 0.2, t), None, t).ok
    assert not S.evaluate_pointing(_arr(DEC0, t - 3600), _ants(DEC0, t - 600), None, t).ok   # stale
    run = S.evaluate_pointing(_arr(DEC0, t - 3600), _ants(DEC0, t), {"state": "measuring"}, t)
    assert not run.ok and any("elcal" in r for r in run.reasons)
    assert S.evaluate_pointing(_arr(DEC0, t - 3600), _ants(DEC0, t), {"state": "done"}, t).ok
    assert S.dec_from_el(69.04) == pytest.approx(16.2739, abs=1e-4)


def test_pointing_monitor_needs_two_minutes_but_restart_trusts_old_pointing():
    m = S.PointingMonitor(stable_min_s=120.0)
    t = NOW
    # fresh slew: array dec set just now -> 2 minutes of stability needed
    c = S.evaluate_pointing(_arr(DEC0, t - 10), _ants(DEC0, t), None, t)
    assert m.update(c, t) is None
    c = S.evaluate_pointing(_arr(DEC0, t - 10), _ants(DEC0, t + 60), None, t + 60)
    assert m.update(c, t + 60) is None
    c = S.evaluate_pointing(_arr(DEC0, t - 10), _ants(DEC0, t + 125), None, t + 125)
    assert m.update(c, t + 125) == pytest.approx(DEC0)
    # restart with a pointing set an hour ago: immediately stable
    m2 = S.PointingMonitor(stable_min_s=120.0)
    c = S.evaluate_pointing(_arr(DEC0, t - 3600), _ants(DEC0, t), None, t)
    assert m2.update(c, t) == pytest.approx(DEC0)
    # unreadable etcd holds state; a bad check resets it
    assert m2.update(S.PointingCheck(ok=False, known=False, dec_deg=None, dec_el_deg=None), t + 30) \
        == pytest.approx(DEC0)
    assert m2.unstable_for(t + 30) == 0.0
    c = S.evaluate_pointing(_arr(DEC0, t - 3600), _ants(DEC0, t + 60, moving=50), None, t + 60)
    assert m2.update(c, t + 60) is None and m2.unstable_for(t + 100) == pytest.approx(40.0)


# ----------------------------------------------------------------------------- service
class FakeStore:
    def __init__(self):
        self.kv = {}
        self.deleted = []

    def get_dict(self, key):
        v = self.kv.get(key)
        return None if v is None else json.loads(v)

    def put_dict(self, key, value):
        self.kv[key] = json.dumps(value)

    def delete(self, key):
        self.deleted.append(key)
        self.kv.pop(key, None)

    def get_etcd(self):
        return self

    def get_prefix(self, prefix):
        for k in sorted(self.kv):
            if k.startswith(prefix):
                yield self.kv[k].encode(), SimpleNamespace(key=k.encode())

    # helpers
    def point(self, dec, t, *, set_unix=None, moving=0):
        self.put_dict("/mon/array/dec", _arr(dec, t - 3600 if set_unix is None else set_unix))
        for a in _ants(dec, t, moving=moving):
            self.put_dict(f"/mon/ant/{a['ant_num']}", a)


class FakeNode:
    def __init__(self):
        self.pulled, self.removed = [], []

    def pull(self, host, path, dest, timeout):
        self.pulled.append((host, path, str(dest)))
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "DONE").touch()
        return True, ""

    def remove(self, host, path):
        self.removed.append((host, path))
        return True, ""


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def _service(tmp_path, store, clock, psrs, **kw):
    cfg = SV.load_config(None)
    cfg["products"]["root"] = str(tmp_path / "products")
    cfg["products"]["db"] = str(tmp_path / "products" / "psrfold.sqlite")

    def cat(dec):
        return [p for p in psrs if abs(p.dec_deg - dec) <= cfg["catalog"]["dec_half_width_deg"]]
    db = PsrDb(cfg["products"]["db"])
    node = FakeNode()
    svc = SV.PsrFoldService(cfg, etcd=SV.EtcdIO(store), db=db, node=node, catalog_fn=cat,
                            plan=_plan(), now_fn=clock, start_worker=False, **kw)
    return svc, db, node


def _jobs_in_etcd(store):
    return sorted(k for k in store.kv if k.startswith("/cmd/psrtrack/"))


def test_service_posts_once_watches_and_cancels_on_dec_change(tmp_path):
    clock = Clock(NOW)
    store = FakeStore()
    store.point(DEC0, clock.t)
    a = _psr_transiting_at(NOW + 1500.0, dec=DEC0 + 0.2, name="J0001+1630")
    b = _psr_transiting_at(NOW + 2400.0, dec=18.4, name="J0002+1824")       # only at the new dec
    svc, db, node = _service(tmp_path, store, clock, [a, b])
    info = svc.step()
    assert info["stable_dec"] == pytest.approx(DEC0)
    assert len(info["posted"]) == 1 and _jobs_in_etcd(store) == ["/cmd/psrtrack/" + info["posted"][0]]
    jid = info["posted"][0]
    spec = store.get_dict("/cmd/psrtrack/" + jid)
    S.validate_job_spec(spec)
    row = db.get_transit(jid)
    assert row["state"] == "scheduled" and row["dec_pointing"] == pytest.approx(DEC0)
    # restart-safe: a second step (and a fresh service on the same DB) never double-posts
    clock.t += 30
    assert svc.step()["posted"] == []
    svc2, _, _ = _service(tmp_path, store, clock, [a, b])
    assert svc2.step()["posted"] == [] and len(_jobs_in_etcd(store)) == 1

    # window starts; the tap reports recording
    clock.t = S.mjd_to_unix(spec["mjd_start"]) + 60
    store.point(DEC0, clock.t)
    store.put_dict(f"/mon/psrtrack/{jid}/s13g0", dict(state="recording", host="n13",
                                                     path=f"/home/ubuntu/data/psrtrack/{jid}"))
    svc.step()
    assert db.get_transit(jid)["state"] == "recording"

    # the array slews mid-window to dec 18.3: dishes driving -> unstable
    clock.t += 30
    store.point(18.3, clock.t, set_unix=clock.t, moving=60)
    info = svc.step()
    assert info["cancelled"] == []                       # grace (25 s) not over yet
    clock.t += 30
    store.point(18.3, clock.t, set_unix=clock.t - 30, moving=60)
    info = svc.step()
    assert info["cancelled"] == [jid]
    assert db.get_transit(jid)["state"] == "cancelled"
    assert "pointing changed" in db.get_transit(jid)["notes"]
    assert _jobs_in_etcd(store) == []
    # the tap closes the cancelled job -> its node directory is removed
    store.put_dict(f"/mon/psrtrack/{jid}/s13g0", dict(state="cancelled", host="n13",
                                                     path=f"/home/ubuntu/data/psrtrack/{jid}"))
    clock.t += 30
    store.point(18.3, clock.t, set_unix=clock.t - 60)
    svc.step()
    assert node.removed == [("n13.pro.pvt", f"/home/ubuntu/data/psrtrack/{jid}")]
    assert node.pulled == []                              # never collected / folded
    # settled at the new dec: nothing for 2 minutes, then pulsar b is planned
    assert svc.step()["posted"] == []
    clock.t += 130
    store.point(18.3, clock.t, set_unix=clock.t - 190)
    info = svc.step()
    assert info["stable_dec"] == pytest.approx(18.3)
    assert len(info["posted"]) == 1 and info["posted"][0].startswith("J0002+1824_")
    assert db.get_transit(info["posted"][0])["dec_pointing"] == pytest.approx(18.3)
    assert db.get_transit(jid)["state"] == "cancelled"


def test_service_cancels_scheduled_job_when_elcal_runs_and_replans_after(tmp_path):
    clock = Clock(NOW)
    store = FakeStore()
    store.point(DEC0, clock.t)
    a = _psr_transiting_at(NOW + 1500.0, dec=DEC0, name="J0003+1616")
    svc, db, node = _service(tmp_path, store, clock, [a])
    jid = svc.step()["posted"][0]
    store.put_dict("/mon/elcal", {"state": "slewing"})
    for _ in range(3):
        clock.t += 30
        store.point(DEC0, clock.t)
        svc.step()
    assert db.get_transit(jid)["state"] == "cancelled" and _jobs_in_etcd(store) == []
    assert node.removed == []                             # never started: nothing on the nodes
    # elcal finished; stable again for 2 min -> re-planned under a NEW job id
    store.put_dict("/mon/elcal", {"state": "done", "last": {"finished_unix": clock.t}})
    clock.t += 30
    store.point(DEC0, clock.t)
    assert svc.step()["posted"] == []
    clock.t += 125
    store.point(DEC0, clock.t)
    posted = svc.step()["posted"]
    assert len(posted) == 1 and posted[0] != jid and posted[0].startswith("J0003+1616_")


def test_service_writes_plan_snapshot_for_the_dashboard(tmp_path):
    clock = Clock(NOW)
    store = FakeStore()
    store.point(DEC0, clock.t)
    soon = _psr_transiting_at(NOW + 1500.0, dec=DEC0 + 0.2, name="J0001+1630")   # posts now
    later = _psr_transiting_at(NOW + 9000.0, dec=DEC0, name="J0004+1616", w50_ms=float("nan"))
    svc, db, _ = _service(tmp_path, store, clock, [soon, later])
    info = svc.step()
    path = tmp_path / "products" / "plan.json"
    assert svc.plan_path() == path
    txt = path.read_text()
    assert "NaN" not in txt                                 # strict JSON for the browser side
    snap = json.loads(txt)
    assert snap["posting"] is True and snap["dec_planned"] == pytest.approx(DEC0)
    assert snap["n_catalog"] == 2 and snap["generated_unix"] == pytest.approx(NOW)
    assert [t["psr"] for t in snap["transits"]] == ["J0001+1630", "J0004+1616"]
    t0, t1 = snap["transits"]
    assert t0["job_tag"] == info["posted"][0]
    row = db.get_transit(info["posted"][0])
    assert t0["snr_expected"] == pytest.approx(row["snr_expected"])
    assert t0["mjd_post"] == pytest.approx(t0["mjd_start"] - 30.0 / 1440.0)
    assert t0["mjd_start"] < t0["mjd_transit"] < t0["mjd_stop"]
    assert t1["w50_ms"] is None and t1["snr_expected"] > 0
    assert not (tmp_path / "products" / "plan.json.tmp").exists()
    # pointing unsettled (dishes driving): still planned at the current dec, posting False
    clock.t += 30
    store.point(18.3, clock.t, set_unix=clock.t, moving=60)
    svc.step()
    snap = json.loads(path.read_text())
    assert snap["posting"] is False and snap["pointing"]["reasons"]
    assert snap["generated_unix"] == pytest.approx(clock.t)
    # dry-run never writes
    path.unlink()
    svc_dry, _, _ = _service(tmp_path, store, clock, [soon, later], dry_run=True)
    svc_dry.step()
    assert not path.exists()


def test_service_collects_done_job_and_times_out_missing(tmp_path):
    clock = Clock(NOW)
    store = FakeStore()
    store.point(DEC0, clock.t)
    a = _psr_transiting_at(NOW + 1500.0, dec=DEC0, name="J0004+1616")
    b = _psr_transiting_at(NOW + 1600.0, dec=DEC0 - 0.5, name="J0005+1546")
    folded = []

    def fake_fold(fil, par, **kw):
        folded.append(str(fil))
        return dict(snr=12.0, snr_expected=10.0, efficiency=1.2, best_dm=150.0, best_p=0.5,
                    tobs_s=700.0, valid_frac=1.0, archive=None)
    svc, db, node = _service(tmp_path, store, clock, [a, b], fold_fn=fake_fold,
                             par_fn=lambda n: "PSRJ X\nF0 2\n")
    svc.cfg["fold"]["plot"] = False
    posted = svc.step()["posted"]
    assert len(posted) == 2
    ja, jb = sorted(posted)
    sa = store.get_dict("/cmd/psrtrack/" + ja)
    clock.t = S.mjd_to_unix(max(sa["mjd_stop"], store.get_dict("/cmd/psrtrack/" + jb)["mjd_stop"])) + 90
    store.point(DEC0, clock.t)
    store.put_dict(f"/mon/psrtrack/{ja}/s2g1", dict(state="done", host="n02", n_samples=10,
                                                   path=f"/home/ubuntu/data/psrtrack/{ja}"))
    svc.step()
    assert svc._queued == {ja}
    svc.collect_and_fold(svc._q.get_nowait())
    row = db.get_transit(ja)
    assert row["state"] == "folded" and row["snr"] == 12.0
    assert node.pulled[0][0] == "n02.pro.pvt" and node.removed == [("n02.pro.pvt",
                                                                     f"/home/ubuntu/data/psrtrack/{ja}")]
    assert "/cmd/psrtrack/" + ja not in store.kv
    assert Path(row["result_path"]).parent.name == ja
    # b: no status ever -> missing after the timeout, key deleted
    clock.t += 11 * 60
    store.point(DEC0, clock.t)
    info = svc.step()
    assert jb in info["finalised"] and db.get_transit(jb)["state"] == "missing"
    assert _jobs_in_etcd(store) == []


def test_service_folds_partial_data_of_a_dropped_half(tmp_path):
    # 2026-12-04: B1933+16's half was dropped mid-transit and psrfold deleted its
    # 832,896 samples (transit peak included); a dropped half's closed partial
    # beam.fil is now folded when it covers >= collect.min_partial_s
    clock = Clock(NOW)
    store = FakeStore()
    store.point(DEC0, clock.t)
    a = _psr_transiting_at(NOW + 1500.0, dec=DEC0, name="J0004+1616")
    b = _psr_transiting_at(NOW + 1600.0, dec=DEC0 - 0.5, name="J0005+1546")
    folded = []

    def fake_fold(fil, par, **kw):
        folded.append(str(fil))
        return dict(snr=40.0, snr_expected=50.0, efficiency=0.8, best_dm=158.5, best_p=0.36,
                    tobs_s=430.0, valid_frac=1.0, archive=None)
    svc, db, node = _service(tmp_path, store, clock, [a, b], fold_fn=fake_fold,
                             par_fn=lambda n: "PSRJ X\nF0 2\n")
    svc.cfg["fold"]["plot"] = False
    posted = svc.step()["posted"]
    ja, jb = sorted(posted)
    sa, sb = (store.get_dict("/cmd/psrtrack/" + j) for j in (ja, jb))
    clock.t = S.mjd_to_unix(max(sa["mjd_stop"], sb["mjd_stop"])) + 90
    store.point(DEC0, clock.t)
    store.put_dict(f"/mon/psrtrack/{ja}/s1g1", dict(
        state="dropped", host="n01", n_samples=832896, mjd_first=sa["mjd_start"],
        mjd_last=sa["mjd_start"] + 430.0 / 86400.0, path=f"/home/ubuntu/data/psrtrack/{ja}",
        error="tap over budget (103.63 ms > 3.0 ms for 3 cycles)"))
    # b: dropped after 20 s (< min_partial_s): failed as before, nothing folded
    store.put_dict(f"/mon/psrtrack/{jb}/s1g0", dict(
        state="dropped", host="n01", n_samples=38000, mjd_first=sb["mjd_start"],
        mjd_last=sb["mjd_start"] + 20.0 / 86400.0, path=f"/home/ubuntu/data/psrtrack/{jb}",
        error="tap over budget (101.24 ms > 3.0 ms for 3 cycles)"))
    info = svc.step()
    assert svc._queued == {ja}
    assert jb in info["finalised"] and db.get_transit(jb)["state"] == "failed"
    svc.collect_and_fold(svc._q.get_nowait())
    row = db.get_transit(ja)
    assert row["state"] == "folded" and row["snr"] == 40.0 and len(folded) == 1
    assert row["notes"].startswith("PARTIAL 430 s: s1g1 dropped (tap over budget")
    assert node.pulled[0][:2] == ("n01.pro.pvt", f"/home/ubuntu/data/psrtrack/{ja}")
    assert ("n01.pro.pvt", f"/home/ubuntu/data/psrtrack/{ja}") in node.removed
    assert "/cmd/psrtrack/" + ja not in store.kv


def test_node_host_mapping():
    assert SV.node_ssh_host("n13") == "n13.pro.pvt"
    assert SV.node_ssh_host("lxd110h01") == "n01.pro.pvt"
    assert SV.node_ssh_host("n9.pro.pvt") == "n09.pro.pvt"
    assert SV.node_ssh_host("", "s2g1") == "n02.pro.pvt"
    assert SV._safe_node_path("/home/ubuntu/data/psrtrack/J1_20261204T000000", "J1_20261204T000000",
                              "/home/ubuntu/data/psrtrack")
    assert not SV._safe_node_path("/home/ubuntu/data", "data", "/home/ubuntu/data/psrtrack")
    assert not SV._safe_node_path("/home/ubuntu/data/psrtrack/../x", "x", "/home/ubuntu/data/psrtrack")
