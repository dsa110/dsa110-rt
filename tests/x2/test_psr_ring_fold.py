"""psrfold ring / mixed jobs and the effective pulse width (x2/fu-psr), h23 side.

numpy + matplotlib (Agg) + astropy (the schedule's C1 astrometry); no torch, no etcd, no
/dataz.

* effective width: the quadrature model, the measured-width switch, the fold's
  ``snr_expected_fn(..., w_eff_ms=)`` protocol (old 3-argument callers unchanged);
* the ring response map: installed, = expected_ratio at the centre, point-symmetric;
  the box default is untouched by it;
* planning: without ring a box job is exactly the old schema-1 spec; outside the box a
  transit is a ring job, across the box's dec edge a mixed one (switch at the box edge);
  schema-2 specs validate and parse exactly as the tap parses them; the service posts
  ring jobs only while every search half's mon psrtrack says ``ring``;
* fold: segment-aware normalisation blocks (a box-only product normalises as before);
  a mixed synthetic product end to end -> ``sub_source`` / ``seg_t`` / ``seg_src``,
  per-source S/N and expected S/N, ``kind``;
* plot: the mixed fold renders with the source strip, labelled boundary lines and a
  legend, told apart in greyscale; a box fold renders as before plus a "box beam" tag.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("astropy")
pytest.importorskip("matplotlib")

from dsart.x2.psr import expected as E                                   # noqa: E402
from dsart.x2.psr import fold as F                                       # noqa: E402
from dsart.x2.psr import plot as P                                       # noqa: E402
from dsart.x2.psr import schedule as S                                   # noqa: E402
from dsart.x2.psr.catalog import Pulsar                                  # noqa: E402
from dsart.x2.psr.db import PsrDb                                        # noqa: E402
from dsart.x2.psr.jobs import TrackJob                                   # noqa: E402
from dsart.services import psrfold as SV                                 # noqa: E402

DEC0 = 16.2734
NOW = 1796420000.0
CELL = 2.1817e-4
LIM = 0.48 * 256 * CELL
KB175 = "kb1.75x1.75b2.69,3.06"
RING = dict(enabled=True)
OLD_SPEC_KEYS = {"schema", "job_id", "psr", "dm", "coarse_d", "fine_global", "priority",
                 "mjd_start", "mjd_stop", "track", "created_unix", "psr_name", "p0",
                 "mjd_transit", "dec_pointing"}


def _plan():
    fine = np.linspace(50.0, 3000.0, 400)
    return SimpleNamespace(fine_dm=fine, fine_to_coarse=(np.arange(400) // 50).astype(np.int32))


def _psr(t_unix, dec, name="J0000+0000", **kw):
    from dsart.x2.psr.astrometry import lst_apparent_deg
    ra = float(lst_apparent_deg(S.unix_to_mjd(t_unix)))
    d = dict(name=name, jname=name, raj="", decj="", ra_deg=ra, dec_deg=dec, p0_s=0.5, dm=150.0,
             s1400_mjy=5.0, w50_ms=10.0, binary="")
    d.update(kw)
    return Pulsar(**d)


def _plan_tp(dec, ring=None, **kw):
    return S.plan_transit(_psr(NOW + 1800.0, dec, **kw), DEC0, S.unix_to_mjd(NOW), plan=_plan(),
                          owner_kernel=KB175, ring=ring)


def _mixed_tp():
    """A transit just inside the box's dec edge at transit: its track curves out of the
    box in m, so box in the middle and ring at the ends (a narrow band of dec offsets
    around m = 0.48 N cell, ~1.62 deg here; scanned)."""
    for off in np.arange(1.55, 1.66, 0.0025):
        tp = _plan_tp(DEC0 + float(off), ring=RING)
        if tp is not None and tp.kind == "mixed" and \
                sum((b - a) * 86400.0 for a, b, s in tp.segments if s == "ring") > 60.0:
            return tp
    raise AssertionError("no mixed transit near the box's dec edge")


# ---------------------------------------------------------------------------- width
def test_width_model_quadrature_and_the_measured_switch():
    base = E.width_model_ms(6.0, 1.0, tsamp_s=0.5e-3, nbin=256, dm=150.0, dm_coarse=150.0)
    assert base == pytest.approx(math.sqrt(36.0 + 0.25 + (1000.0 / 256) ** 2))
    smear = E.width_model_ms(6.0, 1.0, tsamp_s=0.5e-3, nbin=256, dm=150.0, dm_coarse=160.0)
    t1 = 4.148808e6 * 10.0 * ((1405.0 - 187.5 / 128) ** -2 - (1405.0 + 187.5 / 128) ** -2)
    assert 0.08 < t1 < 0.1 and smear == pytest.approx(math.hypot(base, t1))
    assert E.width_model_ms(None, 1.0, tsamp_s=0.0) == pytest.approx(50.0)     # 5 % of P
    assert E.width_model_ms(float("nan"), 1.0, tsamp_s=0.0) == pytest.approx(50.0)
    assert E.effective_width_ms(7.6, 27.8, 117.3) == (27.8, "measured")
    assert E.effective_width_ms(7.6, 27.8, 14.9) == (7.6, "model")
    for bad in (None, float("nan"), 0.0, -1.0):
        assert E.effective_width_ms(7.6, bad, 100.0) == (7.6, "model")
    assert E.effective_width_ms(7.6, 27.8, 20.0, snr_min=25.0)[1] == "model"
    # B1133+16 on 2026-12-05: the measured width (6 bins of 256) halves the expectation
    r = E.duty_factor(1.1878, 1e3 * 6 * 1.1878 / 256) / E.duty_factor(1.1878, 5.9)
    assert 0.44 < r < 0.47


# ---------------------------------------------------------------------------- ring map
def test_ring_response_map_installed_and_box_default_untouched(tmp_path):
    rm = E.ring_response_map()
    assert rm is not None and rm.owner_kernel == E.RING_KERNEL
    c = rm.p_px.size // 2
    assert rm.p_px[c] == 0.0
    assert rm.rho[c, c] == pytest.approx(rm.meta["expected_ratio"], abs=1e-3)
    assert 0.70 < rm.rho[c, c] < 0.72 and rm.rho.min() > 0.65
    np.testing.assert_allclose(rm.rho, rm.rho[::-1, ::-1], atol=1e-4)      # cos: even
    s, key = E.ring_taper(0.0, 0.0)
    assert key == "baselines:ring" and float(s) == pytest.approx(rm.rho[c, c], abs=1e-6)
    s0, k0 = E.ring_taper(np.zeros(3), 0.0, directory=tmp_path)            # no map installed
    assert k0 == "ring~const" and np.allclose(s0, E.RING_RESPONSE_FALLBACK) and s0.shape == (3,)
    assert E.response_map().key == "gridded:nearest"                       # box default
    assert E.response_map(KB175).key == "baselines:" + KB175
    s2, keys = E.segment_response(np.zeros(3), np.zeros(3), ["box", "ring", "box"],
                                  owner_kernel=KB175)
    assert set(keys) == {"box", "ring"}
    assert s2[1] == pytest.approx(rm.rho[c, c], abs=1e-6)
    assert s2[0] == s2[2] == pytest.approx(float(E.response_map(KB175).at(0.0, 0.0)))


# ---------------------------------------------------------------------------- planning
def test_box_jobs_are_unchanged_without_ring():
    tp = _plan_tp(DEC0 + 0.3)
    assert tp.kind == "box" and tp.segments == [[tp.mjd_start, tp.mjd_stop, "box"]]
    spec = S.job_spec(tp, "J0000+0000_X", created_unix=NOW)
    assert spec["schema"] == 1 and set(spec) == OLD_SPEC_KEYS
    S.validate_job_spec(spec)
    assert TrackJob.from_dict(spec).kind == "box"
    assert _plan_tp(DEC0 + 0.3, ring=dict(enabled=False)).segments == tp.segments
    # ring on: a central transit stays a schema-1 box job (window to the exact box edge)
    tr = _plan_tp(DEC0 + 0.3, ring=RING)
    assert tr.kind == "box" and S.job_spec(tr, "x", created_unix=NOW)["schema"] == 1
    assert abs(tr.duration_s - tp.duration_s) <= 2 * 10.0
    # the expected S/N now uses the effective width; the W50-only number is kept
    assert tp.w_model_ms > 10.0 and tp.snr_expected < tp.snr_expected_w50


def test_ring_and_mixed_transits():
    assert _plan_tp(DEC0 + 2.0) is None                                    # outside the box
    tp = _plan_tp(DEC0 + 2.0, ring=RING)
    assert tp.kind == "ring" and [s[2] for s in tp.segments] == ["ring"]
    assert tp.segments[0][0] == tp.mjd_start and tp.segments[0][1] == tp.mjd_stop
    assert set(tp.snr_by_src) == {"ring"} and tp.snr_by_src["ring"] == pytest.approx(tp.snr_expected)
    # expected S/N = radiometer with the RING response along the track
    tr = np.asarray(tp.track)
    p = _psr(NOW + 1800.0, DEC0 + 2.0)
    ls, ms = S._radec_to_c1_lm(p.ra_deg, p.dec_deg, tr[:, 0], DEC0, instrument=False, correct=False)
    g, dt = E.track_gain_dt(np.column_stack([tr[:, 0], ls, ms]))
    s, _ = E.ring_taper(tr[:, 1], tr[:, 2], cell_rad=CELL)
    want = E.expected_snr(s1400_mjy=5.0, p0_s=0.5, w50_ms=tp.w_model_ms, gain=g * s, dt_s=dt)
    assert tp.snr_expected == pytest.approx(want, rel=1e-9)
    assert 0.67 < float(np.min(s)) and float(np.max(s)) < 0.72
    spec = S.job_spec(tp, "J0000+0000_R", created_unix=NOW)
    assert spec["schema"] == 2 and spec["kind"] == "ring" and set(spec) == OLD_SPEC_KEYS | {"kind",
                                                                                          "segments"}
    S.validate_job_spec(spec)
    job = TrackJob.from_dict(json.loads(json.dumps(spec)))                 # what the tap reads
    assert job.kind == "ring" and job.src_at(0.5 * (tp.mjd_start + tp.mjd_stop)) == "ring"
    # a faint pulsar there is not worth a ring job; far outside R10 nothing
    assert _plan_tp(DEC0 + 2.0, ring=RING, s1400_mjy=0.05) is None
    assert _plan_tp(DEC0 + 3.2, ring=RING) is None
    # across the box's dec edge (the track curves in m): box in the middle, ring outside
    mx = _mixed_tp()
    assert mx.kind == "mixed" and set(mx.snr_by_src) == {"box", "ring"}
    srcs = [s_[2] for s_ in mx.segments]
    assert "box" in srcs and "ring" in srcs
    assert all(a[1] == pytest.approx(b[0], abs=1e-12) for a, b in zip(mx.segments, mx.segments[1:]))
    tr = np.asarray(mx.track)
    for a, b, _src in mx.segments[1:]:                    # each switch sits on the box edge
        l_ = np.interp(a, tr[:, 0], tr[:, 1])
        m_ = np.interp(a, tr[:, 0], tr[:, 2])
        assert max(abs(l_), abs(m_)) == pytest.approx(LIM, rel=2e-3)
    assert mx.snr_expected == pytest.approx(math.sqrt(sum(v * v for v in mx.snr_by_src.values())),
                                            rel=0.02)
    ms_ = S.job_spec(mx, "J0000+0000_M", created_unix=NOW)
    S.validate_job_spec(ms_)
    jm = TrackJob.from_dict(ms_)
    assert jm.kind == "mixed" and [jm.src_at(0.5 * (a + b)) for a, b, _ in mx.segments] == srcs


def test_validate_rejects_bad_schema_2():
    tp = _mixed_tp()
    good = S.job_spec(tp, "J0000+0000_M", created_unix=NOW)
    S.validate_job_spec(good)
    segs = good["segments"]
    for bad in (dict(good, schema=3),
                dict(good, kind="ring"),                                    # != segments
                dict(good, segments=[[segs[0][0] + 1e-3, segs[0][1], segs[0][2]]] + segs[1:]),
                dict(good, segments=[segs[0], [segs[1][0] + 1e-4, segs[1][1], segs[1][2]]]
                     + segs[2:]),                                           # gap
                dict(good, segments=[[s_[0], s_[1], "beam"] for s_ in segs]),
                dict(good, schema=1)):                                      # ring needs 2
        with pytest.raises(ValueError):
            S.validate_job_spec(bad)


class _Store:
    def __init__(self, kv=None):
        self.kv = {k: json.dumps(v) for k, v in (kv or {}).items()}

    def get_dict(self, key):
        v = self.kv.get(key)
        return None if v is None else json.loads(v)

    def put_dict(self, key, value):
        self.kv[key] = json.dumps(value)

    def delete(self, key):
        self.kv.pop(key, None)

    def get_etcd(self):
        return self

    def get_prefix(self, prefix):
        for k in sorted(self.kv):
            if k.startswith(prefix):
                yield self.kv[k].encode(), SimpleNamespace(key=k.encode())


def _point(store, dec, t):
    store.put_dict("/mon/array/dec", dict(time=S.unix_to_mjd(t - 3600.0), dec_deg=dec))
    el = dec + 90.0 - 37.2339
    for n in range(1, 21):
        store.put_dict(f"/mon/ant/{n}", dict(ant_num=n, time=S.unix_to_mjd(t), ant_el=el,
                                             ant_cmd_el=el, drv_act=0))


def _half(ring, err=""):
    return dict(owner_kernel=KB175, opoint="2x-baselines-ns4-cint4",
                psrtrack=dict(enabled=True, ring=ring, ring_error=err, schemas=[1, 2]))


def test_service_posts_ring_jobs_only_when_every_half_has_the_ring_tap(tmp_path):
    t = [NOW]
    store = _Store()
    _point(store, DEC0, NOW)
    ring_psr = _psr(NOW + 1900.0, DEC0 + 2.0, name="J0001+1816")
    cfg = SV.load_config(None)
    cfg["products"]["root"] = str(tmp_path / "products")
    cfg["products"]["db"] = str(tmp_path / "products" / "psrfold.sqlite")
    seen_hw = []

    def cat(dec):
        seen_hw.append(svc.dec_half_width())
        return [ring_psr]
    svc = SV.PsrFoldService(cfg, etcd=SV.EtcdIO(store), db=PsrDb(cfg["products"]["db"]),
                            catalog_fn=cat, plan=_plan(), now_fn=lambda: t[0], start_worker=False)
    # disabled (the DEFAULTS): box-only, no etcd read needed
    assert svc.ring_status()["enabled"] is False and svc._plan_kw()["ring"] is None
    assert svc.dec_half_width() == pytest.approx(1.6)
    cfg["schedule"]["ring"]["enabled"] = True
    # enabled, but no half publishes a tap / one half lacks the ring geometry
    assert svc.ring_status()["capable"] is False and "no search half" in svc.ring_status()["reason"]
    svc._ring_cache = None
    store.put_dict("/mon/search_rt/1/compute/0", _half(True))
    store.put_dict("/mon/search_rt/1/compute/1", _half(False, "no annulus inputs"))
    st = svc.ring_status()
    assert st["capable"] is False and "1/2" in st["reason"] and "no annulus" in st["reason"]
    assert svc.step()["posted"] == []                       # the ring transit is not planned
    # every half has it: ring jobs on, the catalogue widens to the ring's reach
    svc._ring_cache = None
    store.put_dict("/mon/search_rt/1/compute/1", _half(True))
    assert svc.ring_status()["capable"] is True and svc.dec_half_width() == pytest.approx(2.9)
    assert svc._plan_kw()["ring"]["gain_min"] == pytest.approx(0.10)
    info = svc.step()
    assert len(info["posted"]) == 1
    jid = info["posted"][0]
    spec = store.get_dict("/cmd/psrtrack/" + jid)
    assert spec["schema"] == 2 and spec["kind"] == "ring" and spec["segments"]
    S.validate_job_spec(spec)
    row = svc.db.get_transit(jid)
    assert row["notes"].startswith("RING job") and row["snr_expected"] > 5.0
    snap = json.loads((tmp_path / "products" / "plan.json").read_text())
    assert snap["ring"]["capable"] is True and snap["dec_half_width_deg"] == pytest.approx(2.9)
    assert snap["transits"][0]["kind"] == "ring" and snap["transits"][0]["segments"]
    assert max(seen_hw) == pytest.approx(2.9)


# ---------------------------------------------------------------------------- fold
NS, TS, NCH, P0, DM = 160_000, 0.000524288, 64, 0.3587, 60.0
B_END, G_END = 70_000, 76_000                    # box rows, gap rows, then ring rows


def test_block_starts_and_sample_sources():
    bl = 1000
    np.testing.assert_array_equal(F.block_starts(5500, bl), np.r_[np.arange(0, 5500, bl), 5500])
    st = F.block_starts(5500, bl, [2500])
    assert 2500 in st and st[0] == 0 and st[-1] == 5500 and np.all(np.diff(st) <= bl)
    code, edges, runs = F.sample_sources(None, 10)
    assert edges is None and runs == [[0, 10, "box"]] and not code.any()
    code, edges, runs = F.sample_sources([[0, 4, "box"], [4, 2, "gap"], [6, 4, "box"]], 10)
    assert edges is None and [r[2] for r in runs] == ["box", "gap", "box"]   # box-only: no split
    code, edges, runs = F.sample_sources([[0, 4, "box"], [4, 2, "gap"], [6, 3, "ring"]], 10)
    assert edges == [6] and runs[-1] == [9, 1, "gap"]                        # unnamed rows = gap
    lab, frac = F.sub_sources(code, 2, 1.0)
    assert lab.tolist() == ["box", "ring"] and frac.shape == (2, 3)


def _mixed_product(d: Path):
    """Box rows at one scale, a gap, ring rows at another scale and offset (the two taps'
    units differ) with the same per-sample S/N."""
    hdr = F.synth_fil(d / "beam.fil", p0_s=P0, dm=DM, nsamp=NS, tsamp=TS, nchan=NCH, amp=0.06,
                      duty=0.02, seed=7)
    _h, data = F.read_fil(d / "beam.fil")
    data = data.copy()
    data[B_END:G_END] = 0.0
    data[G_END:] = (data[G_END:] - 10.0) * 0.02 + 0.4
    F.write_fil(d / "beam.fil", hdr, data)
    F.synth_par(d / "psr.par", p0_s=P0, dm=DM)
    return [[0, B_END, "box"], [B_END, G_END - B_END, "gap"], [G_END, NS - G_END, "ring"]]


@pytest.fixture(scope="module")
def mixed_fold(tmp_path_factory):
    d = tmp_path_factory.mktemp("mixed")
    segs = _mixed_product(d)
    calls = []

    def snr_fn(gain, dt, valid, w_eff_ms=None):
        calls.append(w_eff_ms)
        return 30.0 * math.sqrt(float(np.sum(gain * gain * valid * dt)) / 84.0) * (
            2.0 if w_eff_ms is not None else 1.0)
    meta = dict(psr="J0000+0000", job_id="J0000+0000_20261205T120000", mjd_transit=61379.5,
                dm_cat=DM, p0_cat=P0, s1400_mjy=1.0, w50_ms=5.0, kind="mixed",
                coarse_dm=DM + 5.0)
    tr = np.array([[61378.9, 1.0], [61378.9 + 200.0 / 86400.0, 1.0]])
    res = F.fold_file(d / "beam.fil", d / "psr.par", dm=DM, out_dir=d, meta=meta,
                      phase_model="topo-const", write_archive=False, sub_s=4.0, block_s=10.0,
                      gain_track=tr, snr_expected_fn=snr_fn, segments=segs)
    return d, res, calls


def test_mixed_fold_arrays_and_per_source_numbers(mixed_fold):
    d, res, calls = mixed_fold
    z = np.load(d / "fold.npz", allow_pickle=False)
    nsub = res["nsub"]
    assert z["sub_source"].shape == (nsub,) and z["sub_frac"].shape == (nsub, 3)
    lab = z["sub_source"].tolist()
    assert lab[0] == "box" and lab[-1] == "ring" and set(lab) <= {"box", "ring", "gap", "mixed"}
    k_box = max(i for i, s in enumerate(lab) if s == "box")
    k_ring = min(i for i, s in enumerate(lab) if s == "ring")
    assert k_box < k_ring and all(s in ("gap", "mixed", "box", "ring") for s in lab[k_box:k_ring])
    np.testing.assert_allclose(z["sub_frac"].sum(axis=1), 1.0, atol=1e-6)
    assert z["seg_src"].tolist() == ["box", "gap", "ring"]
    np.testing.assert_allclose(z["seg_t"], [[0, B_END * TS], [B_END * TS, G_END * TS],
                                            [G_END * TS, NS * TS]])
    meta = json.loads(str(z["meta"]))
    assert meta["kind"] == res["kind"] == "mixed"
    src = res["sources"]
    assert set(src) == {"box", "ring"}
    assert src["box"]["n_samples"] == B_END and src["ring"]["n_samples"] == NS - G_END
    assert src["box"]["duration_s"] == pytest.approx(B_END * TS)
    # equal per-sample S/N: per-source S/N ~ sqrt(rows); quadrature sum ~ the total
    rb, rr = src["box"]["snr"], src["ring"]["snr"]
    assert rb > 8 and rr > 8
    assert 0.65 < (rb / rr) / math.sqrt(B_END / (NS - G_END)) < 1.5
    assert math.hypot(rb, rr) == pytest.approx(res["snr"], rel=0.25)
    # expected S/N per source (blocks never straddle the switch): quadrature-additive here
    eb, er = src["box"]["snr_expected"], src["ring"]["snr_expected"]
    assert math.hypot(eb, er) == pytest.approx(res["snr_expected"], rel=1e-9)
    assert src["box"]["efficiency"] == pytest.approx(rb / eb)
    # width protocol: the effective width was passed, then None for the W50 number
    assert res["snr_expected"] == pytest.approx(2.0 * res["snr_expected_w50"])
    assert None in calls and res["w_eff_ms"] in calls
    assert res["width_source"] in ("measured", "model")
    assert res["w_meas_ms"] == pytest.approx(1e3 * res["on_pulse"][1] * res["p_topo_ephem"]
                                             / res["nbin"])
    assert res["w_model_ms"] > 5.0                              # W50 (+) bin (+) tsamp (+) smear
    assert res["segments_s"][-1][2] == "ring"


def test_box_only_segments_fold_exactly_as_before(tmp_path):
    F.synth_fil(tmp_path / "beam.fil", p0_s=P0, dm=DM, nsamp=60_000, tsamp=TS, nchan=NCH,
                amp=0.06, duty=0.02, seed=2, zero_frac=0.001)
    F.synth_par(tmp_path / "psr.par", p0_s=P0, dm=DM)
    out = {}
    for name, segs in (("none", None), ("box", [[0, 30_000, "box"], [30_000, 1000, "gap"],
                                                [31_000, 29_000, "box"]])):
        od = tmp_path / name
        out[name] = F.fold_file(tmp_path / "beam.fil", tmp_path / "psr.par", dm=DM, out_dir=od,
                                meta=dict(w50_ms=5.0), phase_model="topo-const",
                                write_archive=False, segments=segs,
                                gain_track=np.array([[61378.9, 1.0], [61379.0, 1.0]]),
                                snr_expected_fn=lambda g, dt, v: float(np.sum(g * g * v * dt)))
    a, b = (np.load(tmp_path / n / "fold.npz") for n in ("none", "box"))
    for k in ("profile", "phase_time", "phase_freq", "dm_snr", "p_snr"):
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    assert out["none"]["snr"] == out["box"]["snr"]
    # a 3-argument (pre-x2/fu-psr) expected-S/N callable: used as is
    assert out["none"]["width_source"] == "caller"
    assert out["none"]["snr_expected_w50"] == out["none"]["snr_expected"]
    assert a["sub_source"].tolist() == ["box"] * out["none"]["nsub"]
    assert out["none"]["kind"] == "box"


# ---------------------------------------------------------------------------- plot
def _texts(fig, gid=None):
    from matplotlib.text import Text
    return [t.get_text() for t in fig.findobj(Text)
            if t.get_text() and (gid is None or t.get_gid() == gid)]


def test_plot_marks_box_and_ring_subints(mixed_fold, tmp_path):
    from matplotlib.lines import Line2D

    d, res, _ = mixed_fold
    arrays, meta = P.load_fold(str(d / "fold.npz"))
    fig = P.figure_fold(arrays, meta)
    strip = _texts(fig, "src-strip-label")
    assert "box" in strip and "ring" in strip
    assert sorted(_texts(fig, "src-boundary-label")) == ["box ↓", "ring ↑"]
    lines = [ln for ln in fig.findobj(Line2D) if ln.get_gid() == "src-boundary"]
    assert len(lines) == 2                                   # one switch: panel + strip
    # the line sits at the switch time (minutes from transit on the y axis)
    y_sw = (meta["tstart_mjd"] + G_END * TS / 86400.0 - meta["mjd_transit"]) * 1440.0
    assert float(lines[0].get_ydata()[0]) == pytest.approx(y_sw, abs=1e-6)
    legend = [lg for lg in fig.findobj(lambda o: getattr(o, "get_gid", None) and
                                       o.get_gid() == "src-legend")]
    assert len(legend) == 1
    labels = [t.get_text() for t in legend[0].get_texts()]
    assert "box" in labels and "ring (fan)" in labels and "switch" in labels
    assert _texts(fig, "src-time-label") == ["t box / ring"]          # time per source
    hdr = " ".join(_texts(fig))
    assert "box + ring" in hdr                               # header flag
    assert "box S/N" in _texts(fig, "src-snr-label") and "ring S/N" in _texts(fig, "src-snr-label")
    assert "W50 / W_eff" in _texts(fig)                      # W_eff beside the catalogue W50
    assert not _texts(fig, "src-tag")
    out = P.render(str(d / "fold.npz"), str(tmp_path / "mixed.png"))
    assert Path(out).stat().st_size > 10_000


def test_source_styles_read_in_greyscale():
    from matplotlib.colors import to_rgb

    def lum(c):
        r, g, b = to_rgb(c)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    st = P.SRC_STYLE
    ls = sorted(lum(st[k]["face"]) for k in ("box", "ring", "mixed"))
    assert min(np.diff(ls)) > 0.15                          # distinct lightness
    assert len({st[k]["hatch"] for k in st}) == len(st)     # and distinct patterns


def test_plot_header_says_not_detected_with_the_upper_limit():
    arrays, meta = P.synthetic_fold()
    fig = P.figure_fold(arrays, dict(meta, snr=4.6, snr_expected=7.0, efficiency=0.657,
                                     detected=False, detect_snr_min=6.0,
                                     efficiency_upper=6.0 / 7.0))
    assert _texts(fig, "snr-label") == ["S/N  ·  not detected (< 6)"]
    assert _texts(fig, "eff-value") == ["< 0.86"]
    fig = P.figure_fold(arrays, dict(meta, snr=15.9, snr_expected=10.5, efficiency=None,
                                     detected=True))
    assert _texts(fig, "snr-label") == ["S/N"] and _texts(fig, "eff-value") == ["1.51"]


def test_box_fold_renders_as_before_plus_a_tag(tmp_path):
    arrays, meta = P.synthetic_fold()                       # a pre-x2/fu-psr fold.npz
    fig = P.figure_fold(arrays, meta)
    assert _texts(fig, "src-tag") == ["box beam"]
    assert not _texts(fig, "src-strip-label") and not _texts(fig, "src-boundary-label")
    arrays["sub_source"] = np.array(["box"] * arrays["phase_time"].shape[0])
    fig = P.figure_fold(arrays, dict(meta, kind="box"))
    assert _texts(fig, "src-tag") == ["box beam"] and "box + ring" not in " ".join(_texts(fig))
    assert P.render_fold(arrays, meta, str(tmp_path / "box.png"))


# ---------------------------------------------------------------------------- ring wings
def test_bright_box_transits_record_ring_wings():
    base = _plan_tp(DEC0 + 0.3, ring=RING)
    assert base.kind == "box" and base.main_window is None and base.snr_wings is None
    # below the threshold, or a ring transit: exactly as without wings
    faint = _plan_tp(DEC0 + 0.3, ring=dict(RING, wings_snr_min=2.0 * base.snr_expected))
    assert faint.main_window is None and faint.segments == base.segments
    rt = _plan_tp(DEC0 + 2.0, ring=dict(RING, wings_snr_min=0.1))
    assert rt.kind == "ring" and rt.main_window is None
    tp = _plan_tp(DEC0 + 0.3, ring=dict(RING, wings_snr_min=0.5 * base.snr_expected))
    # the main window, its expected S/N and the priority are the box job's
    assert tp.main_window == [base.mjd_start, base.mjd_stop]
    assert tp.snr_expected == pytest.approx(base.snr_expected, rel=1e-12)
    assert tp.snr_by_src == pytest.approx(base.snr_by_src, rel=1e-12)
    # ring wings on both sides, out to the ring's gain_min reach (g = 0.10)
    assert tp.kind == "mixed" and [s[2] for s in tp.segments] == ["ring", "box", "ring"]
    assert tp.segments[0][1] == tp.main_window[0] and tp.segments[-1][0] == tp.main_window[1]
    assert tp.mjd_start < base.mjd_start and tp.mjd_stop > base.mjd_stop
    assert 0.09 < tp.gain[0] < 0.13 and 0.09 < tp.gain[-1] < 0.13
    for wing_s in ((base.mjd_start - tp.mjd_start) * 86400.0, (tp.mjd_stop - base.mjd_stop) * 86400.0):
        assert 200.0 < wing_s < 420.0
    assert np.max(np.diff(np.asarray(tp.track)[:, 0])) * 86400.0 <= 10.0 + 1e-6
    # the wings' own expected S/N: ~0.24 x the box (matched weight, ring map)
    assert 0.12 < tp.snr_wings / tp.snr_expected < 0.4
    spec = S.job_spec(tp, "J0000+0000_W", created_unix=NOW)
    assert spec["schema"] == 2 and spec["kind"] == "mixed"
    assert spec["main_window"] == tp.main_window and spec["snr_expected_wings"] > 0
    assert spec["priority"] == pytest.approx(round(base.snr_expected, 3))
    S.validate_job_spec(spec)
    job = TrackJob.from_dict(json.loads(json.dumps(spec)))                 # what the tap reads
    assert job.kind == "mixed" and job.spec["main_window"] == tp.main_window   # -> beam.json
    assert job.src_at(tp.mjd_start + 1e-5) == "ring" and job.src_at(tp.mjd_transit) == "box"


def test_clip_segments():
    segs = [[1.0, 2.0, "ring"], [2.0, 5.0, "box"], [5.0, 6.0, "ring"]]
    assert S.clip_segments(segs, [[2.0, 5.0]]) == [[2.0, 5.0, "box"]]
    assert S.clip_segments(segs, [[None, 2.0], [5.0, None]]) == [[1.0, 2.0, "ring"], [5.0, 6.0, "ring"]]
    assert S.clip_segments(segs, [[1.5, 2.5]]) == [[1.5, 2.0, "ring"], [2.0, 2.5, "box"]]
    assert S.clip_segments(None, [[0, 1]]) == []


def _fold(d, out, **kw):
    return F.fold_file(d / "beam.fil", d / "psr.par", dm=DM, out_dir=out,
                       meta=dict(w50_ms=5.0, **kw.pop("meta", {})), phase_model="topo-const",
                       write_archive=False, sub_s=4.0, **kw)


def test_keep_one_range_folds_like_a_product_recorded_over_it(tmp_path):
    hdr = F.synth_fil(tmp_path / "beam.fil", p0_s=P0, dm=DM, nsamp=90_000, tsamp=TS, nchan=NCH,
                      amp=0.06, duty=0.02, seed=4)
    F.synth_par(tmp_path / "psr.par", p0_s=P0, dm=DM)
    a, b = 20_000, 70_000
    _h, data = F.read_fil(tmp_path / "beam.fil")
    cut = tmp_path / "cut"
    cut.mkdir()
    F.write_fil(cut / "beam.fil", dict(hdr, tstart=hdr["tstart"] + a * TS / 86400.0), data[a:b].copy())
    F.synth_par(cut / "psr.par", p0_s=P0, dm=DM)
    t0 = hdr["tstart"]
    keep = [[t0 + a * TS / 86400.0, t0 + b * TS / 86400.0]]
    gt = np.array([[t0, 1.0], [t0 + 90_000 * TS / 86400.0, 1.0]])

    def fn(g, dt, v):
        return float(np.sum(g * g * v * dt))
    want = _fold(cut, tmp_path / "o_cut", gain_track=gt, snr_expected_fn=fn)
    got = _fold(tmp_path, tmp_path / "o_keep", keep_mjd=keep, gain_track=gt, snr_expected_fn=fn)
    za, zb = np.load(tmp_path / "o_cut" / "fold.npz"), np.load(tmp_path / "o_keep" / "fold.npz")
    for k in ("profile", "phase_time", "phase_freq", "dm_snr", "p_snr", "sub_mjd"):
        np.testing.assert_array_equal(za[k], zb[k], err_msg=k)
    for k in ("snr", "snr_expected", "tobs_s", "tstart_mjd", "valid_frac", "best_dm"):
        assert got[k] == want[k], k
    assert got["tobs_s"] == pytest.approx((b - a) * TS) and got["keep_mjd"] == keep
    assert got["eqw_factor"] == pytest.approx(1.0) and got["efficiency_eqw"] == pytest.approx(
        got["efficiency"])                                    # constant gain: no equal-weight loss
    with pytest.raises(ValueError, match="selects only"):
        _fold(tmp_path, tmp_path / "o_none", keep_mjd=[[t0 - 1.0, t0 - 0.5]])


def test_wing_fold_drops_the_main_window(tmp_path):
    F.synth_fil(tmp_path / "beam.fil", p0_s=P0, dm=DM, nsamp=120_000, tsamp=TS, nchan=NCH,
                amp=0.06, duty=0.02, seed=5)
    F.synth_par(tmp_path / "psr.par", p0_s=P0, dm=DM)
    t0 = F.read_fil_header(tmp_path / "beam.fil")[0]["tstart"]
    a, b = 30_000, 100_000                    # main window: 70 % of the file (> the zap limit)
    ma, mb = t0 + a * TS / 86400.0, t0 + b * TS / 86400.0
    segs = [[0, a, "ring"], [a, b - a, "box"], [b, 120_000 - b, "ring"]]
    gt = np.array([[t0, 0.2], [t0 + 120_000 * TS / 86400.0, 1.0]])           # rising gain

    def fn(g, dt, v, w_eff_ms=None):
        return float(np.sqrt(np.sum(g * g * v * dt)))
    r = _fold(tmp_path, tmp_path / "wings", keep_mjd=[[None, ma], [mb, None]], segments=segs,
              gain_track=gt, snr_expected_fn=fn, fixed_w_eff_ms=3.25, meta=dict(kind="ring"))
    assert r["kind"] == "ring" and set(r["sources"]) == {"ring"}
    assert r["sources"]["ring"]["n_samples"] == 120_000 - (b - a)
    assert [s[2] for s in r["segments_s"]] == ["ring", "gap", "ring"]
    assert r["segments_s"][1][0] == pytest.approx(a * TS) and r["segments_s"][1][1] == pytest.approx(b * TS)
    # zapping and the valid fraction see the wings only (the main window is 58 % of the rows)
    assert r["n_zapped"] < NCH // 4 and r["valid_frac"] > 0.95
    assert r["snr"] > 8.0
    assert r["w_eff_ms"] == 3.25 and r["width_source"] == "fixed"
    # a rising gain: the equal-weight expectation is below the matched-weight one
    assert 0.8 < r["eqw_factor"] < 1.0
    assert r["snr_expected_eqw"] == pytest.approx(r["snr_expected"] * r["eqw_factor"])
    # the expectation counts the wings' blocks only
    full = _fold(tmp_path, tmp_path / "all", segments=segs, gain_track=gt, snr_expected_fn=fn)
    assert r["snr_expected"] < 0.9 * full["snr_expected"]


def test_detection_verdict_and_upper_limits():
    d = F.detection(4.6, 7.0, 6.4, 6.0)                       # J0611+1436 on 12-06
    assert d["detected"] is False and d["detect_snr_min"] == 6.0
    assert d["efficiency_upper"] == pytest.approx(6.0 / 7.0)
    assert d["efficiency_eqw_upper"] == pytest.approx(6.0 / 6.4)
    d = F.detection(15.9, 10.5, 10.0, 6.0)                    # B0656+14 on 12-06
    assert d["detected"] is True and d["efficiency_upper"] is None
    assert F.detection(4.0, 7.0, None, None)["detected"] is None          # no threshold
    assert F.detection(float("nan"), 7.0, None, 6.0)["detected"] is None
    assert F.detection(5.0, None, None, 6.0) == dict(
        detect_snr_min=6.0, detected=False, efficiency_upper=None, efficiency_eqw_upper=None)


def test_fold_reports_the_verdict(tmp_path):
    """fold_file carries meta's detect_snr_min into result.json: pure noise is a
    non-detection with an efficiency upper limit, a pulsar a detection."""
    gt = None

    def fn(g, dt, v):
        return 7.0
    for amp, seed, det in ((0.0, 7, False), (0.06, 4, True)):
        d = tmp_path / f"a{amp}"
        d.mkdir()
        hdr = F.synth_fil(d / "beam.fil", p0_s=P0, dm=DM, nsamp=60_000, tsamp=TS, nchan=NCH,
                          amp=amp, duty=0.02, seed=seed)
        F.synth_par(d / "psr.par", p0_s=P0, dm=DM)
        gt = np.array([[hdr["tstart"], 1.0], [hdr["tstart"] + 60_000 * TS / 86400.0, 1.0]])
        r = _fold(d, d / "out", gain_track=gt, snr_expected_fn=fn,
                  meta=dict(detect_snr_min=6.0))
        assert r["detected"] is det and r["detect_snr_min"] == 6.0
        rj = json.loads((d / "out" / "result.json").read_text())
        assert rj["detected"] is det
        if det:
            assert r["snr"] >= 6.0 and r["efficiency_upper"] is None
        else:
            assert r["snr"] < 6.0 and r["efficiency_upper"] == pytest.approx(6.0 / r["snr_expected"])
            assert r["efficiency"] == pytest.approx(r["snr"] / r["snr_expected"])   # raw kept


def test_nd_and_wing_notes_and_wing_upper_limit(tmp_path):
    nd = SV.PsrFoldService._nd_note(dict(detected=False, snr=4.6, detect_snr_min=6.0,
                                         efficiency_upper=6.0 / 7.0))
    assert nd == "NOT DETECTED: S/N 4.6 < 6 (efficiency < 0.86); "
    assert SV.PsrFoldService._nd_note(dict(detected=True, snr=15.9)) == ""
    assert SV.PsrFoldService._nd_note(dict(snr=4.0)) == ""            # no verdict (old fold)
    cfg = SV.load_config(None)
    assert cfg["expected"]["detect_snr_min"] == 6.0
    cfg["fold"]["plot"] = False
    svc = SV.PsrFoldService(cfg, etcd=None, db=None, catalog_fn=lambda d: [], plan=_plan(),
                            start_worker=False)
    wing = dict(snr=4.1, snr_expected=18.0, snr_expected_eqw=16.5, efficiency=0.23,
                efficiency_eqw=0.25, detected=False, detect_snr_min=6.0,
                efficiency_eqw_upper=6.0 / 16.5, sources={"ring": {"duration_s": 640.0}})
    svc._fold_fn = lambda *a, **k: dict(wing)
    main = dict(efficiency_eqw=0.8, detected=True, w_eff_ms=3.0)
    w = svc._fold_wings(tmp_path, tmp_path / "psr.par", {}, {}, [1.0, 2.0], None, main, "J_W")
    assert w["ring_over_box"] is None and w["detected"] is False
    assert w["ring_over_box_upper"] == pytest.approx((6.0 / 16.5) / 0.8)
    note = svc._wing_note(w)
    assert note.startswith("WINGS: ring NOT DETECTED, S/N 4.1 < 6") and "ring/box < 0.45" in note
    # a main window that is itself a non-detection: no ratio either way
    w = svc._fold_wings(tmp_path, tmp_path / "psr.par", {}, {}, [1.0, 2.0], None,
                        dict(main, detected=False), "J_W")
    assert w["ring_over_box"] is None and w["ring_over_box_upper"] is None


def test_fold_product_folds_the_main_window_and_the_wings_apart(tmp_path):
    cfg = SV.load_config(None)
    cfg["products"]["root"] = str(tmp_path / "products")
    cfg["products"]["db"] = str(tmp_path / "products" / "psrfold.sqlite")
    cfg["fold"].update(phase_model="topo-const", write_archive=False, sub_s=4.0, plot=True)
    cfg["expected"]["owner_kernel"] = KB175
    svc = SV.PsrFoldService(cfg, etcd=None, db=PsrDb(cfg["products"]["db"]),
                            catalog_fn=lambda d: [], plan=_plan(), start_worker=False)
    d = tmp_path / "products" / "20261206" / "J0000+0000_W"
    d.mkdir(parents=True)
    ns, a, b = 120_000, 30_000, 100_000
    hdr = F.synth_fil(d / "beam.fil", p0_s=P0, dm=DM, nsamp=ns, tsamp=TS, nchan=NCH, amp=0.06,
                      duty=0.02, seed=6)
    F.synth_par(d / "psr.par", p0_s=P0, dm=DM)
    t0 = hdr["tstart"]
    mjd = lambda i: t0 + i * TS / 86400.0                                 # noqa: E731
    segs_mjd = [[mjd(0), mjd(a), "ring"], [mjd(a), mjd(b), "box"], [mjd(b), mjd(ns), "ring"]]
    track = [[mjd(i), 1e-4 * (i / ns - 0.5), 0.0] for i in range(0, ns + 1, 10_000)]
    spec = dict(schema=2, job_id=d.name, psr="J0000+0000", dm=DM, coarse_d=0, fine_global=0,
                priority=50.0, mjd_start=mjd(0), mjd_stop=mjd(ns), track=track, created_unix=NOW,
                kind="mixed", segments=segs_mjd, main_window=[mjd(a), mjd(b)],
                snr_expected_wings=10.0)
    S.validate_job_spec(spec)
    (d / "beam.json").write_text(json.dumps(dict(
        job=dict(job_id=d.name, psr="J0000+0000", dm=DM),
        segments=[[0, a, "ring"], [a, b - a, "box"], [b, ns - b, "ring"]])))
    svc.db.upsert_job(d.name, psr="J0000+0000", spec_json=spec)
    svc.db.upsert_transit(d.name, psr="J0000+0000", mjd_transit=mjd(ns // 2), dm_cat=DM, p0_cat=P0,
                          s1400_mjy=5.0, w50_ms=5.0, low_dm=0, state="collected",
                          notes="WINGS job (box window + ring wings, folded apart): ...; ")
    res = svc.fold_product(d, job_id=d.name)
    # main fold: the box window only, as a box job
    assert res["kind"] == "box" and res["main_window"] == spec["main_window"]
    assert res["tobs_s"] == pytest.approx((b - a) * TS)
    assert [s[2] for s in res["segments_s"]] == ["box"]
    # wing fold apart, summarised in the main result.json and the DB notes
    w = res["wings"]
    assert w.get("error") is None and w["snr"] > 5.0 and w["duration_s"] == pytest.approx((ns - b + a) * TS)
    assert w["ring_over_box"] == pytest.approx(w["efficiency_eqw"] / w["main_efficiency_eqw"])
    rj = json.loads((d / "result.json").read_text())
    assert rj["wings"]["snr"] == pytest.approx(w["snr"])
    rw = json.loads((d / "wings" / "result.json").read_text())
    assert rw["kind"] == "ring" and rw["wing_of"] == d.name and rw["width_source"] == "fixed"
    assert rw["w_eff_ms"] == pytest.approx(res["w_eff_ms"])
    assert rw["response_map_ring"] == "baselines:ring"
    assert (d / "wings" / "plot.png").stat().st_size > 10_000 and (d / "plot.png").exists()
    row = svc.db.get_transit(d.name)
    assert row["state"] == "folded" and row["tobs_s"] == pytest.approx((b - a) * TS)
    assert row["notes"].startswith("WINGS job") and "WINGS: ring S/N" in row["notes"]
    assert "ring/box" in row["notes"]
