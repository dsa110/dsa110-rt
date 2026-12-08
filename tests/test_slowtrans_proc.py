"""Unit tests for the h20 processing worker's pure functions (no MS, no wsclean).

Run on h23 with the casa38 python (numpy, astropy):
    PYTHONPATH=src /home/ubuntu/anaconda3/envs/casa38/bin/python -m pytest tests/test_slowtrans_proc.py -q
"""
import json
import time
import os

import numpy as np
import pytest

from dsart.slowtrans import carry, imaging, inject, msprep, peel, worker
from dsart.slowtrans.common import TINT_S


# ----------------------------------------------------------------------------------------------- writer
def test_uvcut_mask_projected():
    uvw = np.array([[[40.0, 40.0, 500.0], [30.0, 30.0, 0.0]], [[0.0, 49.9, 1e4], [0.0, 50.0, 0.0]]])
    m = msprep.uvcut_mask(uvw, 50.0)
    assert m.tolist() == [[False, True], [True, False]]      # 56.6 kept, 42.4 cut; w is ignored


def test_channel_index_partial_chunk():
    tf = 1.3e9 + np.arange(768) * 244140.625
    sb = [tf[48 * k:48 * (k + 1)][::-1] for k in range(16)]            # descending within a sub-band, like uvh5
    present = [k for k in range(16) if k not in (3, 7)]                 # two sub-band files dropped
    covered = np.zeros(768, bool)
    for k in present:
        idx = msprep.channel_index(sb[k], tf)
        assert np.array_equal(np.sort(idx), np.arange(48 * k, 48 * (k + 1)))
        assert np.allclose(tf[idx], sb[k])
        covered[idx] = True
    assert covered.sum() == 14 * 48 and not covered[3 * 48:4 * 48].any() and not covered[7 * 48:8 * 48].any()


def test_channel_index_off_grid_raises():
    tf = 1.3e9 + np.arange(96) * 244140.625
    with pytest.raises(ValueError):
        msprep.channel_index(tf[:48] + 50e3, tf)


def test_baseline_index_and_mismatch():
    a1 = np.array([0, 0, 1, 2]); a2 = np.array([1, 2, 2, 3])
    idx = msprep.baseline_index(a1, a2, np.array([1, 0]), np.array([2, 1]))
    assert idx.tolist() == [2, 0]
    with pytest.raises(ValueError, match="mismatch"):
        msprep.baseline_index(a1, a2, np.array([0, 5]), np.array([1, 6]))


def test_dead_antennas():
    g = np.ones((6, 4, 2)); g[2] *= 0.1; g[4] *= 0.5
    f = np.zeros(g.shape, bool); f[5] = True
    d = msprep.dead_antennas(g, f, 0.2)
    assert d.tolist() == [False, False, True, False, False, False]


# ----------------------------------------------------------------------------------------------- carry
def _hdr(ra, dec=16.25, n=200, scale=20.0):
    h = imaging.image_header(ra, dec, n, scale)
    return {k: v for k, v in h.items()}


def test_pixel_map_identity():
    h = _hdr(100.0)
    yp, xp = carry.pixel_map(h, h)
    yy, xx = np.mgrid[:200, :200]
    assert np.allclose(yp, yy, atol=1e-6) and np.allclose(xp, xx, atol=1e-6)


def test_pixel_map_ra_shift_direction():
    # the previous chunk is centred 0.5 deg EARLIER in RA: a sky position appears at a LARGER x (RA decreases with x)
    # in the previous grid... i.e. this chunk's centre pixel maps to x_prev = cx - 0.5 cos(dec) / pix
    h1, h0 = _hdr(100.5), _hdr(100.0)
    yp, xp = carry.pixel_map(h1, h0)
    cx = cy = 100
    expect = cx - 0.5 * np.cos(np.radians(16.25)) / (20 / 3600)
    assert abs(xp[cy, cx] - expect) < 0.5 and abs(yp[cy, cx] - cy) < 1.0


def test_reproject_shift_and_nan_outside():
    rng = np.random.default_rng(1)
    planes = rng.normal(size=(3, 50, 60)).astype(np.float32)
    yy, xx = np.mgrid[:50, :60].astype(float)
    out = carry.reproject(planes, yy, xx + 5)               # integer shift: exact copy, NaN in the last 5 columns
    assert np.allclose(out[:, :, :55], planes[:, :, 5:])
    assert np.isnan(out[:, :, 56:]).all()
    half = carry.reproject(planes, yy, xx + 0.5)            # bilinear midpoint
    assert np.allclose(half[1, 10, 10], 0.5 * (planes[1, 10, 10] + planes[1, 10, 11]), atol=1e-6)
    p2 = planes.copy(); p2[0, 20, 20] = np.nan
    o2 = carry.reproject(p2, yy, xx + 0.5)
    assert np.isnan(o2[0, 20, 19]) and np.isnan(o2[0, 20, 20]) and np.isfinite(o2[0, 20, 18])


def test_assemble_and_window_rule():
    this = np.zeros((24, 4, 4), np.float32); mjd = 61381.0 + np.arange(24) * TINT_S / 86400
    tidx = carry.carry_indices(24, 11)
    assert tidx == list(range(13, 24))
    car = np.ones((11, 4, 4), np.float32); cmjd = list(mjd[0] - (11 - np.arange(11)) * TINT_S / 86400)
    cube, m, src, nc = carry.assemble(this, mjd, car, cmjd, tidx)
    assert cube.shape == (35, 4, 4) and nc == 11 and cube[:11].all() and not cube[11:].any()
    assert src[0] == ("prev", 13) and src[10] == ("prev", 23) and src[11] == ("this", 0) and src[-1] == ("this", 23)
    assert np.all(np.diff(m) > 0)
    # every [a, b) window of width L that touches new data is tested exactly once across two chunks
    L = 12                                                   # 3 x w for w = 4
    tested = [(a, a + L) for a in range(0, 35 - L + 1) if carry.window_tested(a, a + L, nc)]
    assert tested[0] == (0, 12) and len(tested) == 35 - L + 1
    assert not carry.window_tested(0, 11, 11) and carry.window_tested(0, 12, 11) and not carry.window_tested(-1, 12, 11)
    c0, m0, s0, n0 = carry.assemble(this, mjd)
    assert n0 == 0 and len(s0) == 24 and s0[0] == ("this", 0)


def _hdr32(n=32, ra0=40.0):
    return {"NAXIS": 2, "NAXIS1": n, "NAXIS2": n, "CTYPE1": "RA---SIN", "CTYPE2": "DEC--SIN", "CRPIX1": n / 2 + 1,
            "CRPIX2": n / 2 + 1, "CRVAL1": ra0, "CRVAL2": 16.0, "CDELT1": -20 / 3600, "CDELT2": 20 / 3600,
            "CUNIT1": "deg", "CUNIT2": "deg"}


def test_load_prev_raw_all_planes_and_saved_detrended(tmp_path):
    """search.detrend joint: a raw previous cube comes back whole (all_planes) for the cross-boundary fit; one saved
    detrended (by 'linear') gives only the carry; legacy 'linear' detrends a raw previous cube itself."""
    from dsart.slowtrans import detect
    cfg = dict(h20=dict(cubes=str(tmp_path / "cubes"), out=str(tmp_path / "out"), incoming=str(tmp_path / "inc")),
               search=dict(carry_ints=11, detrend="joint"))
    os.makedirs(cfg["h20"]["cubes"])
    rng = np.random.default_rng(3)
    prev = (rng.normal(size=(24, 32, 32)) + np.linspace(0, 5, 24)[:, None, None]).astype(np.float32)
    pmjd = 61381.0 + np.arange(24) * TINT_S / 86400
    key = "2026-12-07T120000"

    def save(detrended):
        meta = dict(key=key, header=_hdr32(), mjd=list(pmjd), pointing_dec_deg=16.25)
        if detrended:
            meta["detrended"] = detrended
        np.save(os.path.join(cfg["h20"]["cubes"], key + ".npy"), prev)
        json.dump(meta, open(os.path.join(cfg["h20"]["cubes"], key + ".json"), "w"))

    job = dict(prev_stamp="2026-12-07T12:00:00")
    this_mjd = pmjd[-1] + (1 + np.arange(24)) * TINT_S / 86400
    q = lambda *a, **k: None
    save(None)
    car, cm, ct, info = carry.load_prev(cfg, job, _hdr32(), this_mjd, 16.25, log=q, all_planes=True)
    assert car.shape[0] == 24 and info["raw"] and ct == list(range(24))
    inn = (slice(None), slice(1, -1), slice(1, -1))            # the identity WCS round trip can land a hair off-grid at the border
    assert np.allclose(car[inn], prev[inn], atol=1e-5)
    assert np.allclose(cm, pmjd)
    car, cm, ct, info = carry.load_prev(cfg, job, _hdr32(), this_mjd, 16.25, log=q)       # not asked: the carry only
    assert car.shape[0] == 11 and info["raw"] and ct == list(range(13, 24))
    save("linear")                                                                     # written by 'linear'
    car, cm, ct, info = carry.load_prev(cfg, job, _hdr32(), this_mjd, 16.25, log=q, all_planes=True)
    assert car.shape[0] == 11 and not info["raw"] and "detrended_here" not in info
    cfg["search"]["detrend"] = "linear"
    save(None)                                                                         # legacy mode, raw cube
    car, cm, ct, info = carry.load_prev(cfg, job, _hdr32(), this_mjd, 16.25, log=q, all_planes=True)
    assert car.shape[0] == 11 and not info["raw"] and info["detrended_here"]
    assert np.allclose(car[inn], detect.detrend_cube(prev)[-11:][inn], atol=1e-5)


def test_detrend_for_search_joint_and_fallbacks():
    from dsart.slowtrans import detect
    rng = np.random.default_rng(2)
    t = (np.arange(24) - 11.5)[:, None, None]
    prev = (rng.normal(0, 5, (8, 8)) + 0.3 * (t - 24) + rng.normal(0, 1, (24, 8, 8))).astype(np.float32)
    this = (rng.normal(0, 5, (8, 8)) + 0.3 * t + rng.normal(0, 1, (24, 8, 8))).astype(np.float32)
    pm = list(61381.0 + (np.arange(24) - 24) * TINT_S / 86400)
    pt = list(range(24))
    kw = dict(nclip=1, k=3.0)
    q = lambda *a, **k: None
    info = dict(raw=True, n_ints=24)
    tr, cr, cm, ct, how = carry.detrend_for_search(this, prev, pm, pt, info, 11, kw, log=q)
    jp, jt = detect.detrend_joint(prev, this, **kw)
    assert how == "joint" and info["detrend"] == "joint" and info["n_fit_prev"] == 24 and info["n_ints"] == 11
    assert np.array_equal(tr, jt) and np.array_equal(cr, jp[-11:]) and cm == pm[-11:] and ct == list(range(13, 24))
    # previous cube saved detrended (by 'linear'): this chunk alone, carry untouched
    info = dict(raw=False)
    tr, cr, cm, ct, how = carry.detrend_for_search(this, prev[-11:], pm[-11:], pt[-11:], info, 11, kw, log=q)
    assert how == "linear" and info["detrend_fallback"] == "previous cube saved detrended"
    assert np.array_equal(tr, detect.detrend_cube(this, **kw)) and np.array_equal(cr, prev[-11:])
    # no previous chunk
    info = dict(reason="previous chunk not on h20")
    tr, cr, cm, ct, how = carry.detrend_for_search(this, None, [], [], info, 11, kw, log=q)
    assert how == "linear" and cr is None and info["detrend_fallback"] == "no carry"


def test_detrend_mode():
    assert carry.detrend_mode(dict(search=dict(detrend="joint"))) == "joint"
    assert carry.detrend_mode(dict(search=dict(detrend="Linear"))) == "linear"
    assert carry.detrend_mode(dict(search=dict(detrend=None))) is None
    assert carry.detrend_mode(dict(search={})) is None


# ----------------------------------------------------------------------------------------------- injection / peel
CFG = dict(imaging=dict(pb_fwhm_deg_at_1405=3.4, fluxscale_default=0.46, peel_min_app_jy=0.3, peel_k=8,
                        peel_pos_terms_above_jy=2.0, selfcal_above_app_jy=5.0, sidelobe_level=0.007,
                        ateam=[dict(name="TauA", ra=83.63308, dec=22.0145, jy=700)]))


def test_injection_apparent_flux_drifts():
    mid = 61381.25
    s0 = inject.apparent_flux(dict(ra=100.0, dec=16.25, s_true_mjy=60.0), 100.0, 16.25, mid, mid, 1.405e9, CFG)
    assert abs(float(s0) - 0.060 * 0.46) < 1e-9
    # 2.5 min later the beam centre has moved ~0.627 deg east: the source (fixed RA) is now off-centre
    s1 = inject.apparent_flux(dict(ra=100.0, dec=16.25, s_true_mjy=60.0), 100.0, 16.25, mid + 150 / 86400, mid,
                              np.array([1.31e9, 1.5e9]), CFG)
    assert s1[0] > s1[1] and s1[0] < 0.060 * 0.46
    assert abs(inject.beam_centre_ra(359.9, mid + 1 / 1440, mid) - (359.9 + 0.25068) % 360) < 1e-3


def test_ateam_response_and_list_sidelobe():
    r = peel.ateam_response(np.array([0.0, 4.0, 5.0, 6.9, 7.5]), CFG)
    assert r[0] == 1.0 and 0 < r[1] < 0.05 and r[2] == 0.007 and r[3] == 0.007 and r[4] < 1e-4


def test_phasors_recurrence_matches_exp():
    rng = np.random.default_rng(2)
    ph = rng.normal(scale=300.0, size=(50, 3))
    f = 1.3114e9 + np.arange(768) * 244140.625
    P = peel._phasors(ph, f)
    D = np.exp(2j * np.pi * ph[:, None, :] * (f[None, :, None] / peel.C))
    assert P.shape == (50, 768, 3) and np.abs(P - D).max() < 2e-4


def test_image_header_grid_and_lm():
    h = imaging.image_header(-17.0, 16.1, 1200, 20.0)
    assert h["CRPIX1"] == 601 and h["CRVAL1"] == 343.0 and h["CDELT1"] < 0
    l, m, r = imaging.lm_of([343.0, 343.0], [16.1, 17.1], 343.0, 16.1)
    assert abs(l[0]) < 1e-12 and abs(np.degrees(m[1]) - 1.0) < 1e-3 and abs(r[1] - 1.0) < 1e-9


# ----------------------------------------------------------------------------------------------- worker safety
def test_safe_rm_guards(tmp_path, monkeypatch):
    parent = tmp_path / "slowtrans"
    for s in worker.SAFE_SUBDIRS:
        (parent / s).mkdir(parents=True)
    other = tmp_path / "elsewhere"; other.mkdir(); (other / "keep").write_text("x")
    monkeypatch.setattr(worker, "SAFE_PARENT", str(parent))
    cfg = {"h20": {s: str(parent / s) for s in worker.SAFE_SUBDIRS}}
    roots = worker.safe_roots(cfg)
    assert len(roots) == 4
    d = parent / "work" / "2026-12-07T060152"; d.mkdir(); (d / "f").write_text("x")
    assert worker.safe_rm(str(d), roots, log=lambda m: None) and not d.exists()
    for bad in ("", None, str(parent / "work"), str(parent), str(other), str(parent / "work" / ".." / ".." / "elsewhere")):
        assert not worker.safe_rm(bad, roots, log=lambda m: None)
    assert (other / "keep").exists() and (parent / "work").exists()
    link = parent / "work" / "2026-12-07T000000"; link.symlink_to(other)
    assert worker.safe_rm(str(link), roots, log=lambda m: None)
    assert not link.exists() and (other / "keep").exists()        # the link goes, its target stays
    # roots that are not SAFE_PARENT/<sub> are never used
    assert worker.safe_roots({"h20": {s: str(tmp_path / s) for s in worker.SAFE_SUBDIRS}}) == []


def test_retention_deletes_done_chunks_claimed_by_live_supervisor(tmp_path, monkeypatch):
    """2026-12-07 bug: claims are named after the (always alive) supervisor pid, so every finished chunk looked
    live and h20 incoming/ + work/ grew ~400 GB. Finished (DONE > 2 h) -> deleted; running / unfinished -> kept."""
    parent = tmp_path / "slowtrans"
    for s_ in worker.SAFE_SUBDIRS:
        (parent / s_).mkdir(parents=True)
    monkeypatch.setattr(worker, "SAFE_PARENT", str(parent))
    cfg = {"h20": {s_: str(parent / s_) for s_ in worker.SAFE_SUBDIRS},
           "retention": {"h20_raw_hours": 2, "h20_cube_hours": 48, "h20_bundle_days": 7}}
    me = os.getpid()                                          # stands in for the live supervisor
    monkeypatch.setattr(worker, "_pid_is_worker", lambda pid: pid == me)
    old = time.time() - 3 * 3600
    keys = {"done_old": "2026-12-07T084648", "done_new": "2026-12-07T155435", "running": "2026-12-07T160000",
            "unfinished": "2026-12-07T160500"}
    for name, k in keys.items():
        for sub in ("incoming", "work"):
            d = parent / sub / k; d.mkdir(); (d / "x.hdf5").write_text("x")
        (parent / "incoming" / k / f"job.claimed.{worker.HOST}.{me}").write_text("{}")
        if name.startswith("done"):
            dn = parent / "out" / k[:10] / k; dn.mkdir(parents=True); (dn / "DONE").write_text("")
            if name == "done_old":
                os.utime(dn / "DONE", (old, old))
    n = worker.retention(cfg, lambda m: None, running={keys["running"]})
    assert n["raw"] == 1 and n["work"] == 1
    assert not (parent / "incoming" / keys["done_old"]).exists() and not (parent / "work" / keys["done_old"]).exists()
    for name in ("done_new", "running", "unfinished"):
        assert (parent / "incoming" / keys[name]).exists() and (parent / "work" / keys[name]).exists(), name
    assert (parent / "out" / "2026-12-07" / keys["done_old"] / "DONE").exists()     # bundles keep 7 days


def test_queued_jobs_oldest_first(tmp_path, monkeypatch):
    inc = tmp_path / "incoming"
    for k in ("2026-12-07T061211", "2026-12-07T060152", "junk"):
        (inc / k).mkdir(parents=True)
        (inc / k / "job.json").write_text(json.dumps(dict(key=k, queued_utc="2026-12-07T06:20:00")))
    jobs = worker.queued_jobs({"h20": {"incoming": str(inc)}})
    assert [j[0] for j in jobs] == ["2026-12-07T060152", "2026-12-07T061211"]
    c = worker.claim(jobs[0][1])
    assert c and os.path.exists(c) and not os.path.exists(jobs[0][1]) and worker.claim(jobs[0][1]) is None


# ----------------------------------------------------------------------------------------------- drifting model
def test_drift_gains_ramp_and_normalisation():
    mid = 61381.25
    mjd = mid + (np.arange(24) - 11.5) * TINT_S / 86400
    ra0, dec0 = 42.0, 16.1
    ra = np.array([42.0, 43.5, 40.5, 42.0, 47.5]); dec = np.array([16.1, 16.1, 16.1, 18.1, 16.1])
    g = imaging.drift_gains(ra, dec, mjd, mid, ra0, dec0)
    assert g.shape == (24, 5)
    assert np.allclose(g.mean(axis=0), 1.0, atol=1e-5)                    # time-mean of g is 1 by construction
    assert abs(g[0, 0] - g[-1, 0]) < 1e-3 and g[11, 0] > g[0, 0]           # centre: symmetric, peaks mid-chunk
    assert g[-1, 1] > 1.3 * g[0, 1] and np.all(np.diff(g[:, 1]) > 0)      # east source brightens as the beam drifts east
    assert g[-1, 2] < g[0, 2] / 1.3                                         # west source fades
    assert np.all(g[:, 4] == 1.0)                                           # beyond 4.5 deg: no correction


def test_drift_beam_params_default_to_the_gaussian():
    from dsart.slowtrans.common import drift_beam_params, pb_drift, pb_gauss
    im = {"pb_fwhm_deg_at_1405": 3.4}
    assert drift_beam_params(im) == dict(fwhm_deg_at_1405=3.4, quartic_per_deg4=0.0, offset_ra_deg=0.0, offset_dec_deg=0.0)
    assert drift_beam_params(dict(im, drift_beam=dict(fwhm_deg_at_1405=None, quartic_per_deg4=0.002)))["fwhm_deg_at_1405"] == 3.4
    r = np.linspace(0, 4, 9)
    for f in (1.31e9, 1.405e9, 1.5e9):
        assert np.allclose(pb_drift(r, f, 3.4, 0.0), pb_gauss(r, f, 3.4))
    # the quartic term steepens the wings only, and the profile scales as 1/f
    assert pb_drift(3.0, 1.405e9, 3.4, 0.002) < pb_gauss(3.0) and abs(pb_drift(0.3, 1.405e9, 3.4, 0.002) - pb_gauss(0.3)) < 1e-4
    assert np.isclose(pb_drift(2.0, 1.5e9, 3.5, 0.002), pb_drift(2.0 * 1.5 / 1.405, 1.405e9, 3.5, 0.002))


def test_drift_gains_fitted_beam_and_offset():
    mid = 61381.25
    mjd = mid + (np.arange(24) - 11.5) * TINT_S / 86400
    ra0, dec0 = 42.0, 16.1
    ra = np.array([42.0, 44.5, 39.5]); dec = np.full(3, 16.1)
    gauss = imaging.drift_gains(ra, dec, mjd, mid, ra0, dec0)
    same = imaging.drift_gains(ra, dec, mjd, mid, ra0, dec0, beam=dict(
        fwhm_deg_at_1405=3.4, quartic_per_deg4=0.0, offset_ra_deg=0.0, offset_dec_deg=0.0))
    assert np.allclose(gauss, same, atol=1e-6)
    # a beam centre east of the phase centre (+RA): the centre source peaks EARLIER (the drifting beam reaches it sooner)
    east = imaging.drift_gains(ra, dec, mjd, mid, ra0, dec0, beam=dict(
        fwhm_deg_at_1405=3.4, quartic_per_deg4=0.0, offset_ra_deg=0.3, offset_dec_deg=0.0))
    assert np.argmax(east[:, 0]) < np.argmax(gauss[:, 0]) and np.allclose(east.mean(axis=0), 1.0, atol=1e-5)
    # the fitted quartic changes the within-chunk shape at 2.5 deg (what the drifting model removes), not just a scale
    q = imaging.drift_gains(ra, dec, mjd, mid, ra0, dec0, beam=dict(
        fwhm_deg_at_1405=3.484, quartic_per_deg4=0.0022, offset_ra_deg=0.0, offset_dec_deg=0.0))
    assert np.max(np.abs(q[:, 1] - gauss[:, 1])) > 0.005 and np.allclose(q.mean(axis=0), 1.0, atol=1e-5)


def test_drift_models_follow_the_configured_beam(tmp_path):
    from astropy.io import fits
    from astropy.wcs import WCS
    w = WCS(naxis=2); w.wcs.ctype = ["RA---SIN", "DEC--SIN"]; w.wcs.crval = [42.0, 16.1]
    w.wcs.crpix = [51, 51]; w.wcs.cdelt = [-0.05, 0.05]
    img = np.zeros((100, 100), np.float32); img[50, 10] = 1.0                       # one component ~2 deg east
    path = str(tmp_path / "deep-model.fits"); fits.writeto(path, img, w.to_header())
    mid = 61381.25
    mjd = mid + (np.arange(24) - 11.5) * TINT_S / 86400
    ra, de = w.pixel_to_world_values(10.0, 50.0)
    out = {}
    for name, db in (("g", None), ("f", dict(fwhm_deg_at_1405=3.484, quartic_per_deg4=0.0022, offset_ra_deg=-0.059))):
        cfg = {"imaging": {"pb_fwhm_deg_at_1405": 3.4, "drift_beam": db}}
        info = imaging.write_drift_models(path, str(tmp_path / name), mjd, mid, 42.0, 16.1, cfg)
        out[name] = np.array([fits.getdata(str(tmp_path / f"{name}-t{t:04d}-model.fits"))[50, 10] for t in range(24)])
        b = None if db is None else dict(imaging.drift_beam_params(cfg["imaging"]))
        assert np.allclose(out[name], imaging.drift_gains(ra, de, mjd, mid, 42.0, 16.1, beam=b), atol=1e-5)
        assert info["beam"]["fwhm_deg_at_1405"] == (3.4 if db is None else 3.484)
    assert np.max(np.abs(out["f"] - out["g"])) > 1e-3


def test_plane_time_check_fails_loudly_on_shift():
    from astropy.time import Time
    mjd_i = 61381.2345
    ok = {"DATE-OBS": Time(mjd_i + 0.05 / 86400, format="mjd").isot}
    assert abs(imaging.check_plane_time(ok, mjd_i, 3)) < 0.1
    shifted = {"DATE-OBS": Time(mjd_i - TINT_S / 86400, format="mjd").isot}      # plane k holding integration k-1
    with pytest.raises(RuntimeError, match="mapping is off"):
        imaging.check_plane_time(shifted, mjd_i, 3)
    with pytest.raises(RuntimeError):
        imaging.check_plane_time({}, mjd_i, 0)


def test_antenna_solve_recovers_baseline_errors():
    rng = np.random.default_rng(3)
    nant = 20
    a1, a2 = np.triu_indices(nant, 1)
    nb, nch = a1.size, 48
    P = np.exp(2j * np.pi * rng.uniform(size=(nb, 1)) + 1j * np.linspace(0, 3, nch)[None] * rng.normal(size=(nb, 1)))
    x = 0.05 * (rng.normal(size=nant) + 1j * rng.normal(size=nant))
    model = (x[a1] + np.conj(x[a2]))[:, None] * P
    R = model + 0.01 * (rng.normal(size=P.shape) + 1j * rng.normal(size=P.shape))
    W = np.ones(P.shape)
    xs = peel.antenna_solve(R, W, P, a1, a2, nant, n_iter=60)
    fit = (xs[a1] + np.conj(xs[a2]))[:, None] * P
    assert np.linalg.norm(fit - model) / np.linalg.norm(model) < 0.05      # baseline model recovered (phase-ref free)


def test_cut_model_zeroes_only_the_source_disc(tmp_path):
    from astropy.io import fits
    cfg = {"imaging": {"mask_radius_arcmin": [1.5, 3.0]}}
    h = fits.Header(imaging.image_header(343.0, 16.0, 200, 20.0))
    d = np.zeros((1, 1, 200, 200), np.float32)
    d[0, 0, 100, 100] = 3.0                      # source at the phase centre (CRPIX 101 -> index 100)
    d[0, 0, 104, 100] = 0.1                      # 4 px = 1.33' -> inside the 3' disc of a >= 1 Jy source
    d[0, 0, 110, 100] = 0.2                      # 10 px = 3.3' -> outside
    src, out = tmp_path / "m.fits", tmp_path / "c.fits"
    fits.writeto(src, d, h)
    info = imaging.cut_model(str(src), str(out), [dict(name="S", ra=343.0, dec=16.0, nvss_mjy=12000.0)], cfg)
    c = fits.getdata(out)
    assert c.shape == d.shape and info["sources"] == ["S"] and abs(info["removed_jy"] - 3.1) < 1e-5
    assert c[0, 0, 100, 100] == 0 and c[0, 0, 104, 100] == 0 and c[0, 0, 110, 100] == np.float32(0.2)
    info = imaging.cut_model(str(src), str(out), [dict(name="W", ra=343.0, dec=16.0, nvss_mjy=500.0)], cfg)
    assert abs(info["removed_jy"] - 3.1) < 1e-5     # 1.33' is inside the 1.5' disc of a < 1 Jy source too


def test_model_check_flags_divergence(tmp_path):
    from astropy.io import fits
    d = np.zeros((1, 1, 50, 50), np.float32); d[0, 0, 25, 25] = 8.0; d[0, 0, 10, 10] = -0.1
    fits.writeto(tmp_path / "ok.fits", d)
    assert imaging.model_check(str(tmp_path / "ok.fits"))["ok"]
    d[0, 0, 30, 30] = -4e13
    fits.writeto(tmp_path / "bad.fits", d)
    c = imaging.model_check(str(tmp_path / "bad.fits"))
    assert not c["ok"] and c["max_abs_jy"] > 1e13
    d[0, 0, 30, 30] = np.nan
    fits.writeto(tmp_path / "nan.fits", d)
    assert not imaging.model_check(str(tmp_path / "nan.fits"))["ok"]


def test_freq_mask_gps_band():
    """imaging.flag_freq_mhz: every channel overlapping [1379, 1389] MHz is masked (2026-12-07 GPS decision)."""
    import numpy as np
    from dsart.slowtrans.msprep import freq_mask
    df = 0.244140625e6
    f = 1498.75e6 - df * np.arange(768)           # DSA-110 descending channel order
    m = freq_mask(f, [[1379.0, 1389.0]])
    fm = f[m] / 1e6
    assert fm.min() - df / 2e6 < 1379.0 + 1e-9 and fm.max() + df / 2e6 > 1389.0 - 1e-9
    assert np.all((fm + df / 2e6 > 1379.0) & (fm - df / 2e6 < 1389.0))
    assert 40 <= m.sum() <= 43
    assert not freq_mask(f, None).any() and not freq_mask(f, []).any()


# ----------------------------------------------------------------------------------------------- overlapping windows
def _win_cfg(tmp_path):
    return {"h20": {"incoming": str(tmp_path / "incoming"), "cubes": str(tmp_path / "cubes")}}


def test_window_source_uses_previous_job_or_claim(tmp_path):
    cfg = _win_cfg(tmp_path)
    job = dict(stamp="2026-12-07T204312", prev_stamp="2026-12-07T203803", template_sig="abc", injection=None)
    assert msprep.window_source(cfg, dict(job, prev_stamp=None), 15)[0] is None
    win, why = msprep.window_source(cfg, job, 15)
    assert win is None and "no job file" in why
    pdir = tmp_path / "incoming" / "2026-12-07T203803"; pdir.mkdir(parents=True)
    (pdir / "a.hdf5").write_text("x")
    pj = dict(files=["a.hdf5", "b.hdf5"], template_sig="abc", injection={"id": "i1"})
    (pdir / "job.claimed.h20.1").write_text(json.dumps(pj))
    win, why = msprep.window_source(cfg, job, 15)
    assert win is None and "not all on this host" in why
    (pdir / "b.hdf5").write_text("x")
    win, why = msprep.window_source(cfg, job, 15)
    assert why == "" and win["n_carry"] == 15 and win["prev_injection"] == {"id": "i1"}
    assert [os.path.basename(f) for f in win["prev_files"]] == ["a.hdf5", "b.hdf5"]
    win, why = msprep.window_source(cfg, dict(job, template_sig="other"), 15)
    assert win is None and "another template" in why


def test_read_window_joins_and_refuses_gaps(monkeypatch):
    dt = TINT_S / 86400.0
    nbl, nch = 3, 2

    def fake(mjd0, dec=0.28):
        def f(files, tl, log=print, last=None):
            assert tl["ntimes"] == 24
            n0 = 24 - last if last else 0; n = 24 - n0
            m = mjd0 + np.arange(n0, 24) * dt
            return dict(vis=np.full((n, nbl, nch, 2), mjd0, np.complex64), flag=np.zeros((n, nbl, nch, 2), bool),
                        mjd=m, a1=np.arange(nbl), a2=np.arange(nbl) + 1, pt_dec=dec,
                        covered=np.array([True, mjd0 > 0]), sb_chan=None)
        return f
    calls = {}

    def reader(files, tl, log=print, last=None):
        assert (files == "p") == (last == 15)          # the carry: only its last 15 integrations are read
        return calls[files](files, tl, log, last)
    monkeypatch.setattr(msprep, "read_uvh5", reader)
    calls["p"] = fake(0.0); calls["t"] = fake(24 * dt)
    d = msprep.read_window("p", "t", {"ntimes": 39}, 15)
    assert d["vis"].shape[0] == 39 and np.allclose(d["mjd"], np.arange(9, 48) * dt)
    assert np.all(d["vis"][:15] == 0) and np.all(d["vis"][15:] == 24 * dt)
    assert list(d["covered"]) == [True, False]
    calls["t"] = fake(30 * dt)
    with pytest.raises(ValueError, match="not contiguous"):
        msprep.read_window("p", "t", {"ntimes": 39}, 15)
    calls["t"] = fake(24 * dt, dec=0.29)
    with pytest.raises(ValueError, match="Dec changed"):
        msprep.read_window("p", "t", {"ntimes": 39}, 15)


def test_prev_window_from_saved_cube_meta(tmp_path):
    cfg = _win_cfg(tmp_path); (tmp_path / "cubes").mkdir()
    job = dict(prev_stamp="2026-12-07T203803")
    assert worker.prev_window(cfg, dict(job, prev_stamp=None)) is False
    assert worker.prev_window(cfg, job) is None
    (tmp_path / "cubes" / "2026-12-07T203803.json").write_text(json.dumps({"mjd": []}))
    assert worker.prev_window(cfg, job) is False
    (tmp_path / "cubes" / "2026-12-07T203803.json").write_text(json.dumps({"window_n_carry": 15}))
    assert worker.prev_window(cfg, job) is True
