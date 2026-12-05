"""psrfold expected S/N with the exact gridding response map (gridkern PLAN.md K8); torch-free.

* the installed maps (configs/x2/gridkern_response) are what the generator computes
  from the study code, and reproduce the README's production numbers;
* map selection: exact (format, kernel), same KB support, production fallback, none
  installed -> the sinc x sinc model;
* psrfold resolves the active kernel (config > beam.json > the half's mon payload >
  any half's > production) and folds with that map.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from dsart.x2.psr import expected as E

REPO = Path(__file__).resolve().parents[2]
CELL = E.CELL_RAD
KB15 = "kb1.5x1.5b2.35,2.35"
KB175 = "kb1.75x1.75b2.69,3.06"


def test_installed_maps_and_production_numbers():
    maps = E.load_response_maps()
    assert set(maps) >= {("gridded", "nearest"), ("baselines", "nearest"), ("baselines", KB15),
                         ("baselines", KB175)}
    g = E.response_map()                                  # production default
    assert g.key == "gridded:nearest" and g.exact
    e = 124 * CELL
    assert float(g.at(0.0, 0.0)) == pytest.approx(1.0, abs=1e-6)
    assert float(g.at(e, 0.0)) == pytest.approx(0.715, abs=2e-3)      # README: edge l
    assert float(g.at(0.0, e)) == pytest.approx(0.764, abs=2e-3)      # edge m
    assert float(g.at(e, e)) == pytest.approx(0.538, abs=2e-3)        # corner
    assert float(g.at(-e, -e)) == pytest.approx(float(g.at(e, e)), abs=1e-6)   # joint symmetry
    # better than the old sinc x sinc model everywhere off-centre on the axes
    for x in (0.25, 0.4):
        assert float(g.at(x * 256 * CELL, 0.0)) > float(E.gridding_taper(x * 256 * CELL, 0.0))
    for lab in (KB15, KB175):
        k = E.response_map(lab)
        # fixed-shape KB weights (study9): unequal visibility weights cost 1.4-1.8 % at the centre
        assert k.fmt == "baselines" and k.exact and 0.975 < float(k.at(0.0, 0.0)) < 0.99
        # KB recovers response towards the edges
        assert float(k.at(e, e)) > float(g.at(e, e)) + 0.05
        assert float(k.at(e, 0.0)) > float(g.at(e, 0.0)) + 0.03


def test_interpolation_is_exact_at_nodes_and_bilinear_between():
    k = E.response_map(KB175)
    p = k.p_px
    i, j = 70, 41
    assert float(k.at(p[i] * CELL, p[j] * CELL)) == pytest.approx(k.rho[i, j], abs=1e-12)
    mid = float(k.at(0.5 * (p[i] + p[i + 1]) * CELL, p[j] * CELL))
    assert mid == pytest.approx(0.5 * (k.rho[i, j] + k.rho[i + 1, j]), abs=1e-12)
    # array in, array out; clipped outside the map
    v = k.at(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
    assert v.shape == (2,) and np.isfinite(v).all()


def test_map_selection_and_fallbacks(tmp_path):
    assert E.opoint_format("2x-baselines-ns4-cint4") == "baselines"
    assert E.opoint_format("2x-gridded-ns4-cint4") == "gridded"
    assert E.opoint_format(None) is None
    # nearest on the baselines op-point: its own map
    assert E.response_map("nearest", "2x-baselines-ns4-cint4").key == "baselines:nearest"
    # a KB support with other betas: the same support's map, not exact
    r = E.response_map("kb1.75x1.75b2.5,2.9")
    assert r.key == "baselines:" + KB175 and not r.exact
    # unknown kernels: production gridded nearest, flagged
    for lab in ("kb2x2b3,3", "kb?", "weird"):
        r = E.response_map(lab)
        assert r.key == "gridded:nearest" and not r.exact
    s, key = E.response_taper(0.01, -0.005, owner_kernel=KB15)
    assert key == "baselines:" + KB15 and 0.8 < float(s) < 1.0
    s, key = E.response_taper(0.01, -0.005, owner_kernel="kb2x2")
    assert key == "~gridded:nearest"
    # nothing installed: the sinc x sinc model
    s, key = E.response_taper(0.01, -0.005, directory=tmp_path)
    assert key == "sinc" and float(s) == pytest.approx(float(E.gridding_taper(0.01, -0.005)))


def test_installed_maps_match_the_generator():
    sys.path.insert(0, str(REPO / "tools" / "x2"))
    try:
        import gen_gridkern_response as G
    finally:
        sys.path.pop(0)
    from dsart.x2.search.owner_kernel import NEAREST, OwnerKernel
    for fmt, kern in (("gridded", NEAREST), ("baselines", OwnerKernel("kb", 1.75, 1.75))):
        want = E.load_response_maps()[(fmt, kern.label())]
        got = G.rho(fmt, kern)
        np.testing.assert_allclose(want.rho, got, atol=1e-6)
        assert np.array_equal(want.p_px, G.P_PX)


# ------------------------------------------------------------------ psrfold
def _svc(tmp_path, store=None, **cfg_over):
    from dsart.services import psrfold as SV
    from dsart.x2.psr.db import PsrDb

    cfg = SV.load_config(None)
    cfg["products"]["root"] = str(tmp_path / "products")
    cfg["products"]["db"] = str(tmp_path / "products" / "psrfold.sqlite")
    cfg["fold"]["plot"] = False
    cfg["expected"].update(cfg_over)
    seen = {}

    def fake_fold(fil, par, **kw):
        seen.update(kw)
        return dict(snr=10.0, snr_expected=10.0, efficiency=1.0, best_dm=10.0, best_p=0.5,
                    tobs_s=100.0, valid_frac=1.0, archive=None)

    class _Plan:
        fine_dm = np.array([100.0, 1500.0])
    etcd = SV.EtcdIO(store) if store is not None else None
    svc = SV.PsrFoldService(cfg, etcd=etcd, db=PsrDb(cfg["products"]["db"]), catalog_fn=lambda d: [],
                            plan=_Plan(), start_worker=False, fold_fn=fake_fold,
                            par_fn=lambda n: "PSRJ X\nF0 2\n")
    return svc, seen


def _product(tmp_path, **bj):
    d = tmp_path / "prod" / "J1_X"
    d.mkdir(parents=True)
    pos = [[61379.0 + i / 86400.0, 128.0 + 0.5 * i, 128.0 + 90.0 - 1.0 * i] for i in range(60)]
    meta = dict(job=dict(job_id="J1_X", psr="J1", dm=10.0), positions=pos, cell_rad=CELL,
                search_node_id=13, gpu_half=1)
    meta.update(bj)
    (d / "beam.json").write_text(json.dumps(meta))
    (d / "beam.fil").write_bytes(b"")
    return d, np.asarray(pos)


class _Store:
    """DsaStore-shaped fake (get_dict / get_etcd().get_prefix)."""

    def __init__(self, kv):
        self.kv = {k: json.dumps(v) for k, v in kv.items()}

    def get_dict(self, key):
        v = self.kv.get(key)
        return None if v is None else json.loads(v)

    def get_etcd(self):
        return self

    def get_prefix(self, prefix):
        from types import SimpleNamespace
        for k in sorted(self.kv):
            if k.startswith(prefix):
                yield self.kv[k].encode(), SimpleNamespace(key=k.encode())


def _expected_factor(pos, lab, op=None):
    l = CELL * (pos[:, 2] - 128)
    m = CELL * (pos[:, 1] - 128)
    s, _ = E.response_taper(l, m, owner_kernel=lab, opoint=op)
    g = E.gain_from_lm(l, m)
    return round(E.taper_factor(g, s, 1.0), 4), s * g


def test_psrfold_uses_the_kernel_in_beam_json(tmp_path):
    svc, seen = _svc(tmp_path)
    d, pos = _product(tmp_path, owner_kernel=KB175, opoint="2x-baselines-ns4-cint4")
    svc.fold_product(d)
    meta = seen["meta"]
    assert meta["response_map"] == "baselines:" + KB175 and meta["owner_kernel_source"] == "beam.json"
    want, gs = _expected_factor(pos, KB175)
    assert meta["gridding_taper"] == pytest.approx(want)
    np.testing.assert_allclose(seen["gain_track"][:, 1], gs, rtol=1e-12)
    # the old sinc model would have said less
    l = CELL * (pos[:, 2] - 128)
    m = CELL * (pos[:, 1] - 128)
    assert meta["gridding_taper"] > E.taper_factor(E.gain_from_lm(l, m), E.gridding_taper(l, m), 1.0)


def test_psrfold_kernel_from_the_half_mon_payload_then_default(tmp_path):
    store = _Store({"/mon/search_rt/13/compute/1": dict(owner_kernel=KB15,
                                                         opoint="2x-baselines-ns4-cint4")})
    svc, seen = _svc(tmp_path, store)
    d, pos = _product(tmp_path, owner_kernel="kb?")          # the tap could not name it
    svc.fold_product(d)
    assert seen["meta"]["response_map"] == "baselines:" + KB15
    assert seen["meta"]["owner_kernel_source"] == "half mon"
    assert seen["meta"]["gridding_taper"] == pytest.approx(_expected_factor(pos, KB15)[0])
    # no kernel anywhere: production gridded nearest
    svc2, seen2 = _svc(tmp_path / "b", _Store({}))
    d2, pos2 = _product(tmp_path / "b")
    svc2.fold_product(d2)
    assert seen2["meta"]["response_map"] == "gridded:nearest"
    assert seen2["meta"]["owner_kernel_source"] == "production default"
    assert seen2["meta"]["gridding_taper"] == pytest.approx(_expected_factor(pos2, None)[0])


def test_active_kernel_order_and_planning(tmp_path):
    store = _Store({"/mon/search_rt/1/compute/0": dict(owner_kernel=KB175, opoint="2x-baselines-x"),
                    "/mon/search_rt/2/compute/1": dict(owner_kernel=KB175, opoint="2x-baselines-x"),
                    "/mon/search_rt/2/dm/7": dict(d=7)})
    svc, _ = _svc(tmp_path, store)
    assert svc.active_kernel() == (KB175, "2x-baselines-x", "halves mon")
    assert svc._plan_kw()["owner_kernel"] == KB175
    assert svc.active_kernel(dict(owner_kernel="nearest", opoint="2x-gridded-y"))[:2] == \
        ("nearest", "2x-gridded-y")
    svc.cfg["expected"]["owner_kernel"] = KB15
    assert svc.active_kernel(dict(owner_kernel="nearest"))[0] == KB15
    # the schedule's expected S/N follows the kernel (more response at the same track)
    from dsart.x2.psr import schedule as S
    from dsart.x2.psr.catalog import Pulsar
    from dsart.x2.psr.astrometry import lst_apparent_deg
    now = 1796000000.0
    ra = float(lst_apparent_deg(S.unix_to_mjd(now + 1800.0)))
    psr = Pulsar(name="J0", jname="J0", raj="", decj="", ra_deg=ra, dec_deg=16.27 + 0.6,
                 p0_s=0.5, dm=150.0, s1400_mjy=5.0, w50_ms=10.0, binary="")

    class _Plan:
        fine_dm = np.array([100.0, 1500.0])
        fine_to_coarse = np.array([0, 0])
    a = S.plan_transit(psr, 16.27, S.unix_to_mjd(now), plan=_Plan())
    b = S.plan_transit(psr, 16.27, S.unix_to_mjd(now), plan=_Plan(), owner_kernel=KB175)
    assert a is not None and b is not None and b.snr_expected > a.snr_expected
