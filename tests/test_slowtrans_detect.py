"""Unit tests for the slow-transient detection / grouping / products modules (pure functions + a synthetic-cube
run of products.run with a carried region). No MS, no NVSS files needed."""
import json
import math
import os

import numpy as np
import pytest

from dsart.slowtrans import detect as DT
from dsart.slowtrans import group as G
from dsart.slowtrans import products as P
from dsart.slowtrans import spectra as SP
from dsart.slowtrans.common import pb_gauss

PIX = 20.0 / 3600.0
TINT = 12.885


def header(n=256, ra0=43.0, dec0=16.0):
    return {"NAXIS": 2, "NAXIS1": n, "NAXIS2": n, "CTYPE1": "RA---SIN", "CTYPE2": "DEC--SIN", "CRPIX1": n / 2 + 1,
            "CRPIX2": n / 2 + 1, "CRVAL1": ra0, "CRVAL2": dec0, "CDELT1": -PIX, "CDELT2": PIX, "CUNIT1": "deg",
            "CUNIT2": "deg"}


def mjds(T, n_carry, mjd0=61381.25):
    """Plane mid-times: carried planes are the previous chunk's last n_carry integrations."""
    return mjd0 + (np.arange(T) - n_carry) * TINT / 86400.0


def blob(n, x, y, amp, s=2.0):
    yy, xx = np.mgrid[:n, :n]
    return (amp * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / s ** 2)).astype(np.float32)


# ----------------------------------------------------------------------------------------------- detect
def test_test_list_exactly_once_across_chunks():
    """Every window position of a continuous stream is tested exactly once when chunks carry 11 planes."""
    nch, carry, windows = 4, 11, (1, 2, 4)
    seen = {}
    for c in range(nch):
        n_carry = 0 if c == 0 else carry
        g0 = c * 24 - n_carry                           # global index of plane 0 of this cube
        for w, st, t, a, b in DT.test_list(24 + n_carry, n_carry, windows):
            k = (w, st, g0 + t)
            seen[k] = seen.get(k, 0) + 1
    full = {(w, st, t) for w, st, t, a, b in DT.test_list(24 * nch, 0, windows)}
    assert set(seen) == full
    assert all(v == 1 for v in seen.values())


def test_test_list_requires_new_data():
    for w, st, t, a, b in DT.test_list(35, 11):
        assert a >= 0 and b <= 35 and b - 1 >= 11
        assert (b - a) == (3 * w if st == "sym" else 2 * w)


def _window_stream(modes, L=24, carry=11, edge=4, windows=(1, 2, 4)):
    """Global (w, stat, t) tests evaluated by a chunk sequence; modes[c] in {"plain", "window"}; chunk 0 is plain
    without carry. Returns {global test: times evaluated}."""
    from dsart.slowtrans import worker as W
    seen = {}
    for c, m in enumerate(modes):
        win = m == "window" and c > 0
        n_carry = 0 if c == 0 else (carry + edge if win else carry)
        T = L + n_carry
        prev_def = c > 1 and modes[c - 1] == "window"
        kw = W.window_tests(T, n_carry, edge, win, prev_def) if c > 0 else {}
        g0 = c * L - n_carry
        for w, st, t, a, b in DT.test_list(T, n_carry, windows, **kw):
            k = (w, st, g0 + t)
            seen[k] = seen.get(k, 0) + 1
    return seen


def test_window_tests_partition_exactly_once_off_the_edges():
    """Overlapping windows (C = 11 + 4): every test of the stream is evaluated exactly once, none on a window's first
    4 planes, and on its last 4 only the 12-plane sym w=4 tests that fit in no window's interior."""
    from dsart.slowtrans import worker as W
    L, edge, nch, windows = 24, 4, 6, (1, 2, 4)
    full = {(w, st, t) for w, st, t, a, b in DT.test_list(L * nch, 0, windows)}
    for modes in (["plain"] + ["window"] * (nch - 1),
                  ["plain", "window", "plain", "window", "window", "plain"],      # fallbacks both ways
                  ["plain", "plain", "window", "window", "plain", "plain"]):
        seen = _window_stream(modes, L=L, edge=edge, windows=windows)
        lost = set(full) - set(seen)
        assert all(v == 1 for v in seen.values()), modes
        assert set(seen) <= full
        # only the last window's deferred tests are lost (no next chunk), and none if the stream ends plain
        if modes[-1] == "plain":
            assert not lost, (modes, sorted(lost)[:5])
        else:
            assert lost and all(t + {"sym": 2, "step": 1}[st] * w > L * nch - edge for w, st, t in lost)
    # edge planes inside a window
    C = 15; T = L + C
    kw = W.window_tests(T, C, edge, True, True)
    tl = DT.test_list(T, C, windows, **kw)
    assert min(a for *_, a, b in tl) >= edge
    tail = [(w, st) for w, st, t, a, b in tl if b > T - edge]
    assert tail and set(tail) == {(4, "sym")}


def test_window_tests_off_without_edges():
    from dsart.slowtrans import worker as W
    assert W.window_tests(39, 15, 0, True, True) == {}
    assert W.window_tests(35, 11, 4, False, False) == {}
    assert W.window_tests(35, 11, 4, False, True) == {"lead": 7}


def test_detrend_fit_planes_ignores_window_edges():
    """An excursion in the first 4 planes biases a full-window line; fitted without them it stays out of the
    interior and is left whole in the edge planes."""
    T, n = 39, 8
    t = np.arange(T, dtype=np.float32)
    cube = (0.3 + 0.01 * t)[:, None, None] * np.ones((T, n, n), np.float32)
    cube[:4] += np.array([-13, -9, -6, -2], np.float32)[:, None, None]
    full = DT.detrend_cube(cube, nclip=0)
    fitp = np.zeros(T, bool); fitp[4:T - 4] = True
    edge = DT.detrend_cube(cube, nclip=0, fit_planes=fitp)
    assert np.max(np.abs(edge[4:])) < 1e-4
    assert np.max(np.abs(full[4:])) > 0.1
    assert edge[0, 0, 0] == pytest.approx(-13, abs=1e-3)


def test_geometry_phase_mid_overrides_this_chunk_mid():
    hdr = header()
    mjd = 61381.0 + np.arange(39) * TINT / 86400
    g0 = DT.Geometry(hdr, mjd, 15)
    g1 = DT.Geometry(hdr, mjd, 15, phase_mjd_mid=float(np.mean(mjd)))
    assert g0.mjd_mid == pytest.approx(0.5 * (mjd[15] + mjd[-1]))
    assert g1.mjd_mid == pytest.approx(float(np.mean(mjd)))


def test_window_means_nan_propagates():
    c = np.ones((5, 4, 4), np.float32)
    c[2, 1, 1] = np.nan
    S = DT.window_means(c, 2)
    assert S.shape == (4, 4, 4)
    assert np.isnan(S[1, 1, 1]) and np.isnan(S[2, 1, 1]) and np.isfinite(S[0, 1, 1]) and S[0, 0, 0] == 1


def test_upsample_and_block_sigma():
    s = np.full((5, 5), 2.0)
    up = DT.upsample_blocks(s, 40, (200, 200))
    assert up.shape == (200, 200) and np.allclose(up, 2.0)
    ramp = np.arange(5.0)[None, :].repeat(3, 0)
    up = DT.upsample_blocks(ramp, 40, (120, 200))
    assert up[0, 19] == pytest.approx(0.0) and up[0, 59] == pytest.approx(1.0, abs=0.02) and up[0, 39] == pytest.approx(0.5, abs=0.02)
    rng = np.random.default_rng(1)
    D = rng.normal(0, 3.0, (400, 400)).astype(np.float32)
    bs = DT.block_sigma(D, 40)
    assert bs.shape == (10, 10) and abs(np.median(bs) - 3.0) < 0.15
    D[:40, :40] = np.nan
    bs = DT.block_sigma(D, 40)
    assert np.isnan(bs[0, 0]) and np.isfinite(bs[1, 1])
    sig, blk, floor = DT.local_sigma(D)
    assert np.isfinite(sig).all() and abs(floor - 3.0) < 0.2


def test_local_peaks():
    D = np.zeros((50, 50), np.float32)
    D[10, 10] = 5
    D[12, 12] = 4            # within 9x9 of a brighter pixel -> not a peak
    D[30, 30] = 6
    D[30, 31] = np.nan
    ys, xs = DT.local_peaks(D, np.full(D.shape, 1.0))
    assert sorted(zip(ys.tolist(), xs.tolist())) == [(10, 10), (30, 30)]


# ----------------------------------------------------------------------------------------------- group
def test_event_span_fixes_step_halving():
    lc = np.zeros(30)
    lc[8:20] = 10.0                       # 12-int box: a w=4 step at t=8 sees S/2 in sym, full in step
    a0, b0, pk, base = G.event_span(lc, 8, 4)
    assert (a0, b0) == (8, 20) and pk == 10.0 and base == 0.0
    lc2 = lc + 3.0                        # constant residual offset: baseline removed (enough off planes)
    a0, b0, pk, base = G.event_span(lc2, 10, 2)
    assert (a0, b0) == (8, 20) and base == pytest.approx(3.0)
    lc3 = lc.copy()
    lc3[14] = np.nan                      # NaN breaks contiguity
    a0, b0, _, _ = G.event_span(lc3, 8, 4)
    assert (a0, b0) == (8, 14)


def test_sidelobe_merge_and_same_position():
    base = dict(w=1, stat="sym", t_test=5, t=5, a=4, b=7, mjd=0.0)
    dets = [dict(base, x=100, y=100, val=10.0, snr=20, ra=10.0, dec=0.0),
            dict(base, x=110, y=100, val=3.0, snr=6, ra=10.06, dec=0.0),          # 10 px = 3.3' -> merged
            dict(base, x=200, y=100, val=8.0, snr=16, ra=10.6, dec=0.0),          # 100 px = 33' -> kept
            dict(base, stat="step_off", x=105, y=100, val=4.0, snr=8, ra=10.03, dec=0.0)]   # other test image
    kept = G.sidelobe_merge(dets, 1 / 3.0, 20.0)
    assert sorted((d["x"], d["stat"]) for d in kept) == [(100, "sym"), (105, "step_off"), (200, "sym")]
    # both signs of a step test share one image: a switch-on's negative sidelobe is merged into it
    st = [dict(base, stat="step", x=100, y=100, val=10.0, snr=20, ra=10.0, dec=0.0),
          dict(base, stat="step_off", x=104, y=100, val=3.0, snr=6, ra=10.02, dec=0.0)]
    assert [d["stat"] for d in G.sidelobe_merge(st, 1 / 3.0, 20.0)] == ["step"]
    # same position at another time / width -> one group
    other = dict(base, w=4, t=9, t_test=9, x=101, y=100, val=5.0, snr=12, ra=10.005, dec=0.0)
    groups = G.same_position_groups(kept + [other], 3.0)      # x=105 step_off (1.8') and x=101 join x=100
    assert len(groups) == 2
    g100 = [g for g in groups if g[0]["x"] == 100][0]
    assert g100[0]["snr"] == 20 and sorted(d["x"] for d in g100) == [100, 101, 105]


def test_psf_sidelobe_annotation_is_not_a_filter():
    base = dict(w=1, stat="sym", t_test=5, t=5, a=4, b=7, mjd=0.0)
    bright = dict(base, x=100, y=100, val=10.0, snr=20)
    far = dict(base, x=200, y=100, val=5.0, snr=10)
    psf_img = np.zeros((401, 401))
    psf_img[200, 200] = 1.0
    psf_img[200, 300] = 0.6               # sidelobe 100 px east
    evs = [dict(event_id="e0", _members=[bright]), dict(event_id="e1", _members=[far])]
    G.psf_sidelobe_of(evs, G.PSF(psf_img))
    assert evs[0]["psf_sidelobe_of"] is None
    assert evs[1]["psf_sidelobe_of"] == dict(event_id="e0", psf_frac=0.6)
    far["val"] = 9.5                      # brighter than 1.5 x 0.6 x 10: not a sidelobe
    G.psf_sidelobe_of(evs, G.PSF(psf_img))
    assert evs[1]["psf_sidelobe_of"] is None


def test_axis_ratio():
    n = 41
    yy, xx = np.mgrid[:n, :n]
    round_ = np.exp(-0.5 * ((xx - 20) ** 2 + (yy - 20) ** 2) / 3.0 ** 2)
    assert G.axis_ratio(round_, 20, 20) == pytest.approx(1.0, abs=0.05)
    ell = np.exp(-0.5 * ((xx - 20) ** 2 / 2.0 ** 2 + (yy - 20) ** 2 / 6.0 ** 2))
    assert G.axis_ratio(ell, 20, 20, half=12) > 2.3


def test_nvss_and_bright_annotations():
    nv = dict(name=np.array(["A", "B", "C"]), ra_deg=np.array([10.0, 11.0, 12.0]), dec_deg=np.array([0.0, 0.0, 0.0]),
              flux_mjy=np.array([50.0, 2000.0, 30.0]))
    near = G.nearest_nvss(nv, 10.0 + 2.5 / 60, 0.0)
    assert near["name"] == "A" and near["sep_arcmin"] == pytest.approx(2.5, abs=0.01) and near["flux_mjy"] == 50.0
    assert G.nearest_nvss(nv, 50.0, 0.0) is None
    bright = [dict(name="X", ra=20.0, dec=0.0, app_jy=4.0), dict(name="Y", ra=20.1, dec=0.0, app_jy=9.0)]
    nb = G.near_bright(20.0 + 10 / 60, 0.0, bright)
    assert nb["name"] == "Y" and nb["app_jy"] == 9.0         # brightest within 15'
    assert G.near_bright(20.0 + 30 / 60, 0.0, bright) is None


def test_match_injection():
    evs = [dict(ra=10.0, dec=0.0, snr=9.0, _a0=14, _b0=16, _members=[dict(t=14, w=2)]),
           dict(ra=10.0, dec=0.0, snr=8.0, _a0=2, _b0=3, _members=[dict(t=2, w=1)]),
           dict(ra=11.0, dec=0.0, snr=30.0, _a0=14, _b0=16, _members=[dict(t=14, w=2)])]
    ok, k = G.match_injection(evs, dict(ra=10.01, dec=0.0, t0=3, nint=2), n_carry=11)
    assert ok and k == 0 and evs[0]["injection"] and not evs[1]["injection"] and not evs[2]["injection"]
    ok, k = G.match_injection(evs, None, 11)
    assert ok is None and k is None


def test_match_injection_flags_previous_chunks_injection():
    """2026-12-09: the previous chunk's injection in the carried / window planes (t0 < 0) is FLAGGED, never an
    ordinary event, and match_prev_injection reports its recovery; this chunk's own recovery is unaffected."""
    evs = [dict(ra=10.0, dec=0.0, snr=9.0, _a0=14, _b0=16, _members=[dict(t=14, w=2)]),
           dict(ra=12.0, dec=0.0, snr=8.0, _a0=8, _b0=10, _members=[dict(t=8, w=2)]),
           dict(ra=12.0, dec=0.0, snr=7.5, _a0=12, _b0=13, _members=[dict(t=12, w=1)])]
    pinj = dict(id="inj_prev", ra=12.0, dec=0.0, t0=-4, nint=3)          # planes 7..9 of an 11-plane carry
    ok, k = G.match_injection(evs, dict(ra=10.0, dec=0.0, t0=3, nint=2), 11, extra=[pinj])
    assert ok and k == 0 and [e["injection"] for e in evs] == [True, True, False]
    assert G.match_prev_injection(evs, pinj, 11) == (True, 1)
    ok, k = G.match_injection(evs, None, 11, extra=[pinj])
    assert ok is None and k is None and [e["injection"] for e in evs] == [False, True, False]
    assert G.match_prev_injection(evs, None, 11) == (None, None)
    assert G.match_prev_injection(evs[2:], pinj, 11) == (False, None)


def test_prev_injection_in_cube():
    from dsart.slowtrans.worker import prev_injection_in_cube as F
    pinj = dict(id="inj_p", ra=1.0, dec=2.0, t0=20, nint=3)
    # overlapping window: 15 leading planes = previous integrations 9..23
    r = F(pinj, [9 + p for p in range(15)])
    assert r == dict(id="inj_p", ra=1.0, dec=2.0, t0=11 - 15, nint=3, prev_t0=20, prev_nint=3)
    # partly before the window (previous 7..10 -> planes 0..1 only)
    r = F(dict(pinj, t0=7, nint=4), [9 + p for p in range(15)])
    assert (r["t0"], r["nint"]) == (-15, 2)
    assert F(dict(pinj, t0=2, nint=4), [9 + p for p in range(15)]) is None          # entirely before it
    # joint carry: plane -> previous index (None = not a previous plane)
    r = F(pinj, [13 + p for p in range(11)])
    assert (r["t0"], r["nint"]) == (7 - 11, 3)
    assert F(None, [1, 2]) is None and F(dict(pinj, ra=None), [20, 21]) is None


# ----------------------------------------------------------------------------------------------- spectra
def test_rotate_sum_recovers_injected_flux():
    """A source added with the inject_corr.py convention exp(+2 pi i (ul+vm+w(n-1))/lambda) is recovered at its
    position with PHASE_SIGN and NOT with the opposite sign."""
    rng = np.random.default_rng(3)
    nbl, nch = 500, 64
    freq = np.linspace(1.31e9, 1.5e9, nch)
    uvw = rng.normal(0, 300, (nbl, 3))
    uvw[:, 2] *= 0.1
    l, m = np.radians(0.8), np.radians(-0.5)
    n = math.sqrt(1 - l * l - m * m)
    S = 0.02 * (freq / 1.4e9) ** -0.7
    lam = 299792458.0 / freq
    V = S[None] * np.exp(2j * np.pi * (uvw[:, 0] * l + uvw[:, 1] * m + uvw[:, 2] * (n - 1))[:, None] / lam[None])
    W = np.ones((nbl, nch))
    s = SP.rotate_sum(V.astype(np.complex64), uvw, freq, [l], [m], [n])[0] / W.sum(0)
    assert np.allclose(s, S, rtol=1e-4)
    bad = SP.rotate_sum(V.astype(np.complex64), uvw, freq, [l], [m], [n], sign=-SP.PHASE_SIGN)[0] / W.sum(0)
    assert np.abs(bad).mean() < 0.2 * S.mean()


def test_lmn_matches_sin_projection():
    l, m, n = SP.lmn(np.array([43.0, 44.0]), np.array([16.0, 16.5]), math.radians(43.0), math.radians(16.0))
    assert abs(l[0]) < 1e-12 and abs(m[0]) < 1e-12 and n[0] == pytest.approx(1.0)
    assert l[1] > 0 and m[1] > 0                           # east of centre -> l > 0, north -> m > 0


def test_summarise_flat_spectrum():
    T, nch = 20, 768
    freq = np.linspace(1.311e9, 1.4986e9, nch)
    rng = np.random.default_rng(5)
    f = rng.normal(0, 5.0, (T, nch))
    f[8:12] += 30.0
    w = np.ones((T, nch))
    sm = SP.summarise(f, w, freq, (8, 12), list(range(4, 8)) + list(range(12, 16)))
    assert sm["sb"].shape == (16, T) and sm["on"].shape == (96,)
    assert sm["on_mjy"] == pytest.approx(30.0, abs=1.0) and abs(sm["off_mjy"]) < 1.0
    assert abs(sm["alpha"]) < 0.3
    assert np.nanmedian(sm["on_err"]) == pytest.approx(5.0 / math.sqrt(8) / 2, rel=0.35)


def test_spectral_index_robust():
    f = np.linspace(1.31e9, 1.5e9, 96)
    rng = np.random.default_rng(2)
    for a in (-0.7, 0.0, 2.0):
        y = 40 * (f / 1.405e9) ** a + rng.normal(0, 4, f.size)
        y[60] = -300.0                                       # one RFI bin
        assert SP.spectral_index(f, y, np.full(f.size, 4.0)) == pytest.approx(a, abs=0.6)


def test_vis_image_lag():
    T, nch = 30, 32
    lc = np.zeros(T)
    lc[10:14] = 50.0
    f = np.zeros((T, nch)) + np.random.default_rng(1).normal(0, 2, (T, nch))
    f[9:13] += 50.0                       # visibilities one integration EARLY vs the image planes
    assert P.vis_image_lag(f, np.ones((T, nch)), lc)[0] == 1
    f2 = np.zeros((T, nch))
    f2[10:14] = 50.0
    assert P.vis_image_lag(f2, np.ones((T, nch)), lc)[0] == 0


def test_bin_channels_weights():
    v = np.array([1.0, 3.0, np.nan, 5.0])
    w = np.array([1.0, 1.0, 1.0, 0.0])
    b, ws = SP.bin_channels(v, w, 2)
    assert b[0] == pytest.approx(2.0) and np.isnan(b[1])


# ----------------------------------------------------------------------------------------------- auto-reject tests
FREQ = 1311.38733e6 + np.arange(768) * 244140.625


def _vis(T=35, noise_mjy=3.0, seed=0):
    """(T, 768) true-mJy visibility spectra whose band average has noise_mjy per plane."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, noise_mjy * np.sqrt(768), (T, 768)), np.ones((T, 768))


def _chk(f, w, lc, span=(11, 14), have=None):
    a0, b0 = span
    return SP.event_checks(f, w, lc, span, (max(a0 - 4, 0), a0), (b0, min(b0 + 4, len(lc))), FREQ, have, 16,
                           SP.reject_cfg(None))


def test_reject_keeps_broadband_event():
    f, w = _vis()
    f[11:14] += 30.0
    lc = np.zeros(35); lc[11:14] = 30.0
    c = _chk(f, w, lc)
    assert c["tested"] and c["reasons"] == []
    assert c["flux_ratio"] == pytest.approx(1.0, abs=0.25) and c["vis_snr"] > 8 and c["nb_ratio"] < 1.0


def test_reject_keeps_weak_broadband_event():
    """Conservative: a real event only ~4 sigma in the visibilities (noisier than any seen) is still kept."""
    for seed in range(20):
        f, w = _vis(noise_mjy=10.0, seed=seed)
        f[11:14] += 30.0
        lc = np.zeros(35); lc[11:14] = 30.0
        assert _chk(f, w, lc)["reasons"] == [], seed


def test_reject_narrowband():
    f, w = _vis()
    f[11:14, :48] += 30.0 * 16                    # all of a 30 mJy band-average step in sub-band 0 (11.7 MHz)
    lc = np.zeros(35); lc[11:14] = 30.0
    c = _chk(f, w, lc)
    assert c["reasons"] == ["narrowband"] and c["nb_ratio"] > 3 and c["nb_subbands"][0] == 0
    assert c["nb_band_mhz"][0] == pytest.approx(1311.3, abs=0.1)


def test_reject_narrowband_is_conservative():
    """Signal spread over 6 sub-bands (70 MHz) is not rejected."""
    f, w = _vis()
    f[11:14, 240:528] += 30.0 * 16 / 6
    lc = np.zeros(35); lc[11:14] = 30.0
    assert _chk(f, w, lc)["reasons"] == []


def test_reject_weak_narrowband_relaxed_2026_12_08():
    """Relaxed thresholds (ratio >= 1.8, >= 7 sigma in the window; was 2.0 / 10): a narrow-band step ~8-9 sigma in
    its sub-band window (like cands 402, 471, 332) is now rejected."""
    n_mid = 0
    for seed in range(30):
        f, w = _vis(noise_mjy=3.0, seed=seed)
        f[11:14, 96:144] += 3.0 * 16 * 1.5         # sub-band 2 only
        lc = np.zeros(35); lc[11:14] = 4.5
        c = _chk(f, w, lc)
        if 7.0 <= c["nb_snr_win"] < 10.0 and c["nb_ratio"] >= 1.8:   # passed the old 10-sigma floor
            n_mid += 1
            assert "narrowband" in c["reasons"], c
    assert n_mid >= 5


def test_reject_relaxed_narrowband_never_hits_flat_spectra():
    """Flat-spectrum events from ~3 to ~30 sigma (band average): the relaxed narrow-band test never fires."""
    for seed in range(120):
        amp = 3.0 * (1.5 + 9.0 * (seed % 12) / 11.0)
        f, w = _vis(noise_mjy=3.0 * 1.7, seed=1000 + seed)
        f[11:14] += amp
        lc = np.zeros(35); lc[11:14] = amp
        c = _chk(f, w, lc)
        assert "narrowband" not in c["reasons"], (seed, amp, c.get("nb_ratio"), c.get("nb_snr_win"))


def test_reject_not_in_vis_detrend_boundary_step():
    """A smooth sidelobe wave in the visibilities that the per-chunk detrend turned into an image jump at plane 11."""
    f, w = _vis()
    t = np.arange(35)
    f += (200.0 * ((t - 17) / 17.0) ** 2 - 100.0)[:, None]
    lc = np.zeros(35); lc[11:14] = 40.0
    c = _chk(f, w, lc)
    assert c["reasons"] == ["not_in_vis"] and c["flux_ratio"] < 0.4 and c["vis_snr"] < 3


def test_reject_untested_without_visibilities():
    f, w = _vis()
    lc = np.zeros(35); lc[11:14] = 40.0
    c = _chk(f, w, lc, have=np.zeros(35, bool))
    assert not c["tested"] and c["reasons"] == []
    c = _chk(np.full_like(f, np.nan), w, lc)
    assert not c["tested"] and c["reasons"] == []


# ----------------------------------------------------------------------------------------------- end to end
@pytest.fixture
def no_nvss(monkeypatch):
    for m in (40, 100):
        G._NV_CACHE[m] = dict(name=np.array(["FAR"]), ra_deg=np.array([200.0]), dec_deg=np.array([-30.0]),
                              flux_mjy=np.array([150.0]))
    yield
    for m in (40, 100):
        G._NV_CACHE.pop(m, None)


def _ctx(tmp_path, cube, n_carry, inj=None):
    T = cube.shape[0]
    cfg = {"search": {"tint_s": TINT, "windows": [1, 2, 4], "statistics": ["sym", "step"], "nsig": 7.0,
                      "min_true_mjy": 0.0, "sidelobe_merge_arcmin": 20, "same_pos_arcmin": 3},
           "imaging": {"search_radius_deg": 3.1, "pb_fwhm_deg_at_1405": 3.4},
           "products": {"outriggers": True, "spectra_bin_ch": 8, "n_subbands": 16}, "h20": {"threads_per_worker": 4}}
    return dict(cfg=cfg, job={}, stamp="2026-12-07T06:01:52", key="2026-12-07T060152", outdir=str(tmp_path),
                cube=cube, n_carry=n_carry, mjd=mjds(T, n_carry), header=header(cube.shape[1]),
                plane_src=[("prev", 13 + i) if i < n_carry else ("this", i - n_carry) for i in range(T)],
                ms={"this": None, "prev": None}, data_column="DATA", fluxscale=0.46, bright_sources=[],
                psf_fits=None, make_all_ms=None, injection=inj)


def test_run_synthetic_carry_straddle(tmp_path, no_nvss):
    """n_carry=11; a transient on planes [9, 14) straddles the chunk boundary (plane 11 = first new plane)."""
    n, n_carry, T = 256, 11, 35
    rng = np.random.default_rng(7)
    cube = rng.normal(0, 1e-3, (T, n, n)).astype(np.float32)
    cube[:n_carry, :, :40] = np.nan                                      # carried footprint gap
    x, y = 150, 90
    for i in range(9, 14):
        cube[i] += blob(n, x, y, 0.012)
    # static source with a NaN edge region in the carry: no detection inside NaN
    ctx = _ctx(tmp_path, cube, n_carry, inj=dict(id="inj_x", ra=None, dec=None, t0=-2, nint=5))
    geom = DT.Geometry(ctx["header"], ctx["mjd"], n_carry)
    ra, dec = geom.pix2world(x, y)
    ctx["injection"].update(ra=float(ra), dec=float(dec), s_true_mjy=None)
    res = P.run(ctx)
    evs = json.load(open(tmp_path / "events.json"))
    assert res["n_events"] == len(evs) >= 1
    e = evs[0]
    assert e["injection"] and res["injection_recovered"] and res["injection_event"] == e["event_id"]
    assert G.ang_sep_deg(e["ra"], e["dec"], ra, dec) * 60 < 0.5
    assert e["duration_s"] == pytest.approx(5 * TINT, abs=0.5)
    pbm = pb_gauss(geom.r_beam(ra, dec, ctx["mjd"][9:14]))
    assert e["s_true_mjy"] == pytest.approx(float(np.mean(12.0 / 0.46 / pbm)), rel=0.1)
    assert e["utc_start"] == G.mjd2iso(ctx["mjd"][9] - TINT / 2 / 86400)
    assert all(m["t"] >= -11 for m in e["members"])
    assert e["name"].startswith("ST261207_")
    assert os.path.exists(tmp_path / e["files"]["panels"]) and os.path.exists(tmp_path / e["files"]["lc"])
    assert os.path.exists(tmp_path / e["files"]["npz"])
    # no false positives from the noise (7 sigma, ~100 tests x 65k px); no vetoes, annotations present
    assert sum(1 for v in evs if not v["injection"]) == 0
    assert e["vetoes"] == [] and res["n_vetoed"] == 0 and "near_bright" in e and "nvss" in e
    assert set(res["sigma_mjy"]) == {"1", "2", "4"} and res["sigma_mjy"]["1"] > 0


def test_run_previous_chunks_injection_is_flagged_and_recovered(tmp_path, no_nvss):
    """The previous chunk's injection lying in this chunk's carried planes: its event is an injection (hidden in the
    DB, never an ordinary candidate) and chunk.json prev_injection records the recovery (2026-12-08 19:44 leak)."""
    n, n_carry, T = 256, 11, 35
    rng = np.random.default_rng(17)
    cube = rng.normal(0, 1e-3, (T, n, n)).astype(np.float32)
    x, y = 150, 90
    for i in range(7, 10):                                              # carried planes only
        cube[i] += blob(n, x, y, 0.012)
    ctx = _ctx(tmp_path, cube, n_carry)
    geom = DT.Geometry(ctx["header"], ctx["mjd"], n_carry)
    ra, dec = geom.pix2world(x, y)
    ctx["prev_injection"] = dict(id="inj_prev", ra=float(ra), dec=float(dec), t0=7 - n_carry, nint=3)
    res = P.run(ctx)
    evs = json.load(open(tmp_path / "events.json"))
    assert len(evs) >= 1 and all(e["injection"] for e in evs)
    assert res["injection_recovered"] is None and res["injection_event"] is None
    pr = res["prev_injection"]
    assert pr["id"] == "inj_prev" and pr["recovered"] is True and pr["event_id"] == evs[0]["event_id"]
    assert pr["rejected_match"] is False and pr["snr"] >= 7
    # without the previous injection the same transient is an ordinary event
    tmp2 = tmp_path / "plain"; tmp2.mkdir()
    ctx2 = _ctx(tmp2, cube, n_carry)
    res2 = P.run(ctx2)
    assert res2.get("prev_injection") is None
    assert any(not e["injection"] for e in json.load(open(tmp2 / "events.json")))


def test_run_no_detection_in_nan_region(tmp_path, no_nvss):
    n, n_carry, T = 256, 11, 35
    rng = np.random.default_rng(8)
    cube = rng.normal(0, 1e-3, (T, n, n)).astype(np.float32)
    cube[:, :, :60] = np.nan
    cube[12:14] += blob(n, 30, 128, 0.05)                    # inside NaN columns: never detected
    res = P.run(_ctx(tmp_path, cube, n_carry))
    assert res["n_events"] == 0 and res["injection_recovered"] is None


def test_bright_arm_annotation():
    """Events on the N-S / E-W PSF arms of a bright source are annotated (informational); off-arm ones are not."""
    from dsart.slowtrans.group import bright_arm
    br = [dict(name="3C454.3", ra=343.4906, dec=16.1482, app_jy=5.2), dict(name="faint", ra=343.49, dec=16.6, app_jy=3.1)]
    ns = bright_arm(343.511, 16.611, br)                       # 28' north, 1.2' off the N-S arm (h20 013352_0)
    assert ns["name"] == "3C454.3" and ns["axis"] == "ns" and ns["perp_arcmin"] < 1.5
    assert bright_arm(343.511, 17.5, br)["name"] == "3C454.3"   # brightest arm wins
    ew = bright_arm(337.992, 16.113, br)                       # 5.3 deg west on the E-W arm (h20 013352_22)
    assert ew["name"] == "3C454.3" and ew["axis"] == "ew" and ew["along_deg"] < -5
    assert bright_arm(342.5, 15.5, br) is None                 # off both arms
    assert bright_arm(330.0, 16.15, br) is None                # beyond max_along_deg


# ----------------------------------------------------------------------------------------------- detrend
def _chunk(rng, off, slope, T=24, n=48, sig=1.0):
    t = (np.arange(T) - 0.5 * (T - 1))[:, None, None]
    return (off[None] + slope[None] * t + rng.normal(0, sig, (T, n, n))).astype(np.float32)


def test_detrend_removes_chunk_boundary_jumps():
    """Two chunks with different per-pixel offsets/slopes (independent CLEAN models): the step across the boundary
    is ~0 after each chunk is detrended on its own (live 2026-12-07: 35/36 events were such jumps)."""
    rng = np.random.default_rng(1)
    n = 48
    prev = _chunk(rng, rng.normal(0, 20, (n, n)), rng.normal(0, 0.5, (n, n)))
    this = _chunk(rng, rng.normal(0, 20, (n, n)), rng.normal(0, 0.5, (n, n)))
    raw_jump = this[:4].mean(0) - prev[-4:].mean(0)
    dp, dt = DT.detrend_cube(prev), DT.detrend_cube(this)
    jump = dt[:4].mean(0) - dp[-4:].mean(0)
    assert np.std(raw_jump) > 10
    # pure noise: 4-plane means of unit noise differ by sqrt(2/4) ~ 0.71; endpoint-fit noise adds a little
    assert np.std(jump) < 1.0


def test_detrend_keeps_short_transient():
    """A 4-integration (52 s) box keeps >= 95 % of its step amplitude; a 1-integration spike all of its sym value."""
    rng = np.random.default_rng(2)
    n = 32
    cube = _chunk(rng, rng.normal(0, 20, (n, n)), rng.normal(0, 0.5, (n, n)), n=n, sig=1.0)
    clean = cube.copy()
    cube[9:13, 10, 10] += 12.0                      # 4-plane box, 12 sigma per plane
    cube[17, 20, 20] += 15.0                        # 1-plane spike
    d = DT.detrend_cube(cube)
    dc = DT.detrend_cube(clean)
    step = (d[9:13, 10, 10].mean() - d[5:9, 10, 10].mean()) - (dc[9:13, 10, 10].mean() - dc[5:9, 10, 10].mean())
    assert step > 0.95 * 12.0
    sym = (d[17, 20, 20] - 0.5 * (d[16, 20, 20] + d[18, 20, 20])) - \
        (dc[17, 20, 20] - 0.5 * (dc[16, 20, 20] + dc[18, 20, 20]))
    assert sym > 0.95 * 15.0


def test_detrend_nan_planes_and_pixels():
    rng = np.random.default_rng(3)
    cube = _chunk(rng, np.full((16, 16), 5.0), np.full((16, 16), 0.2), n=16)
    cube[3] = np.nan                                 # a missing plane
    cube[:, 0, 0] = np.nan                           # a pixel outside the footprint
    cube[:22, 1, 1] = np.nan                         # a pixel with 2 finite samples
    d = DT.detrend_cube(cube)
    assert np.isnan(d[3]).all() and np.isnan(d[:, 0, 0]).all()
    assert np.isfinite(d[22:, 1, 1]).all()
    assert abs(np.nanmean(d[:, 5:, 5:])) < 0.1


def _two_chunks(rng, n=40, sig=1.0):
    """Previous + this chunk: independent per-pixel offsets (each chunk's own CLEAN model) and a shared drift."""
    t = (np.arange(24) - 11.5)[:, None, None]
    slope = rng.normal(0, 0.5, (n, n))
    prev = rng.normal(0, 20, (n, n)) + slope * (t - 24) + rng.normal(0, sig, (24, n, n))
    this = rng.normal(0, 20, (n, n)) + slope * t + rng.normal(0, sig, (24, n, n))
    return prev.astype(np.float32), this.astype(np.float32)


def test_detrend_joint_removes_boundary_jump():
    rng = np.random.default_rng(5)
    prev, this = _two_chunks(rng)
    jp, jt = DT.detrend_joint(prev, this)
    assert jp.shape == prev.shape and jt.shape == this.shape
    raw_jump = this[:4].mean(0) - prev[-4:].mean(0)
    jump = jt[:4].mean(0) - jp[-4:].mean(0)
    assert np.std(raw_jump) > 10 and np.std(jump) < 0.8      # 4-plane means of unit noise differ by ~0.71
    assert abs(float(np.mean(jt))) < 0.05


def test_detrend_joint_keeps_edge_transients_better_than_linear():
    """A 6-sigma box over the last 9 integrations (the live 13:09 injection: t0 15, nint 9) or the first 4/6/9: the
    4-integration step at its inner edge keeps >= 0.85 of its amplitude with the joint fit and clearly more than with
    the per-chunk line (~0.77-0.86), whose free slope tilts against an edge transient."""
    rng = np.random.default_rng(4)
    prev, this = _two_chunks(rng)
    A = 6.0
    jt0 = DT.detrend_joint(prev, this)[1]
    lt0 = DT.detrend_cube(this)
    cases = [(slice(15, 24), lambda r: r[15:19].mean(0) - r[11:15].mean(0))]
    cases += [(slice(0, L), (lambda L: lambda r: r[L - 4:L].mean(0) - r[L:L + 4].mean(0))(L)) for L in (4, 6, 9)]
    for sl, step in cases:
        inj = this.copy()
        inj[sl] += A
        kj = float((step(DT.detrend_joint(prev, inj)[1]) - step(jt0)).mean()) / A
        kl = float((step(DT.detrend_cube(inj)) - step(lt0)).mean()) / A
        assert kj >= 0.85 and kj > kl + 0.05, (sl, kj, kl)


def test_detrend_joint_outside_previous_footprint_is_per_chunk_line():
    rng = np.random.default_rng(6)
    prev, this = _two_chunks(rng, n=16)
    prev[:, :, :5] = np.nan                  # outside the previous footprint
    prev[:-1, 0, 8] = np.nan                 # a single finite previous sample: no step term either
    this[3, 2, 2] = np.nan
    jp, jt = DT.detrend_joint(prev, this)
    dc = DT.detrend_cube(this)
    assert np.allclose(jt[:, :, :5], dc[:, :, :5], atol=1e-4, equal_nan=True)
    assert np.allclose(jt[:, 0, 8], dc[:, 0, 8], atol=1e-4)
    assert np.isnan(jp[:, :, :5]).all() and np.isnan(jt[3, 2, 2]) and np.isfinite(jt[:, 5:, 5:]).all()


def test_find_tracks_satellite_and_ghost():
    """A 0.55 deg/min satellite + a parallel ghost 1.3 deg south (live 2026-12-07T092802) are two tracks; stationary
    and scattered events are not on any track."""
    rng = np.random.default_rng(4)
    evs, k = [], 0
    v = np.array([0.30, 0.46]) / 60.0                       # deg / s on the sky (east, north)
    for dd in (0.0, -1.3):
        for i in range(6, 20, 2):
            t = i * TINT
            evs.append(dict(id=k, t_s=t, ra=98.0 + v[0] * t / math.cos(math.radians(14.0)), dec=14.0 + dd + v[1] * t,
                            snr=8 + rng.random())); k += 1
    for i in range(5):                                       # same source at several times: not moving
        evs.append(dict(id=k, t_s=i * 3 * TINT, ra=93.27, dec=17.98, snr=9.0)); k += 1
    for i in range(6):                                       # scattered
        evs.append(dict(id=k, t_s=rng.integers(0, 24) * TINT, ra=95 + 4 * rng.random(), dec=13 + 5 * rng.random(),
                        snr=7.5)); k += 1
    tr = G.find_tracks(evs)
    assert set(tr) == set(range(14))
    assert len({tr[i]["track"] for i in range(14)}) == 2
    assert all(abs(t["v_deg_min"] - 0.549) < 0.02 and 25 < t["pa_deg"] < 40 for t in tr.values())
    assert G.find_tracks(evs[14:]) == {}


def test_moving_events_previous_chunk_support():
    """A track with 3 events in each chunk: this chunk alone is below min_n = 4; with the previous chunk's events as
    support all 3 of this chunk's are on the track; the previous chunk's are never returned; stationary ones never."""
    v = np.array([0.30, 0.46]) / 60.0                       # deg / s (east, north): a GNSS-like 0.55 deg/min
    track = [dict(t_s=i * 2 * TINT, ra=98.0 + v[0] * i * 2 * TINT / math.cos(math.radians(14.0)),
                  dec=14.0 + v[1] * i * 2 * TINT, snr=9.0) for i in range(6)]
    still = [dict(t_s=i * 3 * TINT, ra=95.0, dec=17.0, snr=8.0) for i in range(4)]
    this = track[3:] + still
    assert G.moving_events(this) == {}
    mv = G.moving_events(this, prev=track[:3])
    assert set(mv) == {0, 1, 2} and all(abs(t["v_deg_min"] - 0.549) < 0.02 for t in mv.values())


def test_run_drops_moving_and_keeps_brightest_two(tmp_path, no_nvss, monkeypatch):
    """User decisions 2026-12-07: events on a moving track are dropped (even without visibility spectra), and only the
    brightest products.max_events_per_chunk = 2 events are kept - plus the test injection; the rest go to
    rejected.json with reason 'rank'."""
    def no_spectra(*a, **k):
        raise RuntimeError("no MS in the test")
    monkeypatch.setattr(P.SP, "cube_spectra", no_spectra)
    n, n_carry, T = 256, 11, 35
    cube = np.random.default_rng(11).normal(0, 1e-3, (T, n, n)).astype(np.float32)
    step_px = 0.15 / 60 * 2 * TINT * 3600 / 20.0           # 0.15 deg/min, one blob every 2 integrations
    for k, plane in enumerate(range(13, 25, 2)):           # 6 single-integration blobs on a line: a satellite
        cube[plane] += blob(n, 30 + k * step_px, 128, 0.02)
    boxes = [((60, 225), 0.012, (14, 18)), ((200, 225), 0.010, (16, 20)), ((200, 50), 0.008, (20, 24)),
             ((120, 30), 0.007, (26, 30))]
    for (x, y), amp, (a, b) in boxes:
        cube[a:b] += blob(n, x, y, amp)
    ctx = _ctx(tmp_path, cube, n_carry, inj=dict(id="inj_c", ra=None, dec=None, t0=20 - n_carry, nint=4))
    ctx["cfg"]["products"]["max_events_per_chunk"] = 2
    geom = DT.Geometry(ctx["header"], ctx["mjd"], n_carry)
    ra, dec = geom.pix2world(200, 50)
    ctx["injection"].update(ra=float(ra), dec=float(dec), s_true_mjy=None)
    res = P.run(ctx)
    evs = json.load(open(tmp_path / "events.json"))
    rj = json.load(open(tmp_path / "rejected.json"))["events"]
    kept = sorted((float(geom.world2pix(e["ra"], e["dec"])[0]), float(geom.world2pix(e["ra"], e["dec"])[1]),
                   e["injection"]) for e in evs)
    want = [(60, 225, False), (200, 50, True), (200, 225, False)]
    assert len(kept) == 3 and all(abs(k[0] - w[0]) <= 3 and abs(k[1] - w[1]) <= 3 and k[2] == w[2]
                                  for k, w in zip(kept, want)), kept
    assert res["injection_recovered"] is True
    reasons = [r["checks"]["reasons"] for r in rj]
    assert sum(1 for r in reasons if r == ["moving"]) >= 5 and sum(1 for r in reasons if r == ["rank"]) == 1
    assert res["rejected"]["moving"] >= 5 and res["rejected"]["rank"] == 1
    assert all(r["checks"]["track"]["v_deg_min"] == pytest.approx(0.15, abs=0.02) for r in rj if r["checks"]["reasons"] == ["moving"])


def _fake_spectra(with_event: bool, x_amp=0.012, planes=(9, 14)):
    def fake(plane_src, ms, col, radec, n_threads=12, briggs=None):
        T = len(plane_src)
        rng = np.random.default_rng(3)
        fl = rng.normal(0.0, 1e-3 * np.sqrt(768), (len(radec), T, 768))
        if with_event:
            fl[:, planes[0]:planes[1]] += x_amp
        return dict(flux=fl, wsum=np.ones((T, 768)), freq=FREQ, mjd=np.zeros(T), have=np.ones(T, bool),
                    timing_s=0.0, info={})
    return fake


def _straddle_cube(seed=7):
    n, n_carry, T = 256, 11, 35
    cube = np.random.default_rng(seed).normal(0, 1e-3, (T, n, n)).astype(np.float32)
    for i in range(9, 14):
        cube[i] += blob(n, 150, 90, 0.012)
    return cube, n_carry


def test_run_keeps_event_seen_in_visibilities(tmp_path, no_nvss, monkeypatch):
    monkeypatch.setattr(P.SP, "cube_spectra", _fake_spectra(True))
    cube, n_carry = _straddle_cube()
    res = P.run(_ctx(tmp_path, cube, n_carry))
    evs = json.load(open(tmp_path / "events.json"))
    assert len(evs) == 1 and res["n_vetoed"] == 0 and evs[0]["checks"]["reasons"] == []
    assert evs[0]["files"]["spec"] and os.path.exists(tmp_path / evs[0]["files"]["spec"])
    assert json.load(open(tmp_path / "rejected.json"))["events"] == []


def test_run_drops_event_missing_in_visibilities(tmp_path, no_nvss, monkeypatch):
    """User decision 2026-12-07: a rejected event never reaches events.json (so never the DB); rejected.json has it."""
    monkeypatch.setattr(P.SP, "cube_spectra", _fake_spectra(False))
    cube, n_carry = _straddle_cube()
    ctx = _ctx(tmp_path, cube, n_carry, inj=dict(id="inj_x", ra=None, dec=None, t0=-2, nint=5))
    geom = DT.Geometry(ctx["header"], ctx["mjd"], n_carry)
    ra, dec = geom.pix2world(150, 90)
    ctx["injection"].update(ra=float(ra), dec=float(dec), s_true_mjy=None)
    res = P.run(ctx)
    assert json.load(open(tmp_path / "events.json")) == []
    rj = json.load(open(tmp_path / "rejected.json"))
    assert len(rj["events"]) == 1 and rj["events"][0]["checks"]["reasons"] == ["not_in_vis"]
    assert rj["events"][0]["injection"] and res["injection_recovered"] is False
    assert res["n_vetoed"] == 1 and res["rejected"] == dict(n=1, narrowband=0, not_in_vis=1, elongated=0, moving=0, not_in_outriggers=0, structured_field=0, rank=0) and res["n_events"] == 0
    assert rj["events"][0]["checks"].get("exempt") is None


def test_planet_near_jupiter_cand281():
    """2026-12-07 cand ST261207_124740_J0956+1325 is Jupiter (CASA measures: 3"; astropy builtin GCRS: ~12")."""
    from dsart.slowtrans.common import planet_positions
    mjd = 61381.0 + (12 * 3600 + 47 * 60 + 40) / 86400.0          # 2026-12-07T12:47:40
    p = G.planet_near(149.11026, 13.42864, mjd)
    assert p is not None and p["name"] == "Jupiter" and p["sep_arcmin"] < 0.5
    assert G.planet_near(149.11026 + 1.0, 13.42864, mjd) is None
    names = {q["name"] for q in planet_positions(mjd)}
    assert {"Moon", "Jupiter", "Saturn"} <= names


def test_run_keeps_planet_event_failing_reject(tmp_path, no_nvss, monkeypatch):
    """User decision 2026-12-07: planets are kept (labelled), even when they fail an auto-reject test."""
    monkeypatch.setattr(P.SP, "cube_spectra", _fake_spectra(False))
    monkeypatch.setattr(G, "planet_near", lambda ra, dec, mjd, r=5.0: dict(name="Jupiter", sep_arcmin=0.2))
    cube, n_carry = _straddle_cube()
    res = P.run(_ctx(tmp_path, cube, n_carry))
    evs = json.load(open(tmp_path / "events.json"))
    assert len(evs) == 1 and evs[0]["planet"]["name"] == "Jupiter"
    assert evs[0]["checks"]["reasons"] == ["not_in_vis"] and evs[0]["checks"]["exempt"] == "planet"
    assert res["n_vetoed"] == 0 and json.load(open(tmp_path / "rejected.json"))["events"] == []


# ---- not_in_outriggers (user request 2026-12-08)
OC = SP.reject_cfg(None)["not_in_outriggers"]


def _cut(n, amp, rng, sigma, dx=0, dy=0):
    im = rng.normal(0, sigma, (n, n))
    if amp:
        im += blob(n, n // 2 + dx, n // 2 + dy, amp, s=1.5)
    return im


def _core(rng, amp=0.020, sigma=0.002):
    return dict(diff=_cut(96, amp, rng, sigma))


def test_outrigger_check_keeps_a_point_source_seen_off_centre():
    rng = np.random.default_rng(1)
    outr = dict(before=_cut(160, 0, rng, 0.002), after=_cut(160, 0, rng, 0.002), diff=_cut(160, 0.020, rng, 0.002, 4, -3))
    r = SP.outrigger_check(_core(rng), outr, OC)
    assert r["tested"] and not r["fail"] and 0.8 < r["ratio"] < 1.4 and r["depth"] >= 4


def test_outrigger_check_rejects_an_event_absent_from_deep_outrigger_images():
    rng = np.random.default_rng(2)
    outr = dict(before=_cut(160, 0, rng, 0.002), after=_cut(160, 0, rng, 0.002), diff=_cut(160, 0, rng, 0.002))
    r = SP.outrigger_check(_core(rng), outr, OC)
    assert r["tested"] and r["fail"] and r["ratio"] < 0.4 and r["margin_sigma"] > OC["k"]


def test_outrigger_check_never_rejects_on_shallow_images():
    """An outrigger image only ~2 sigma deep at the core flux says nothing: kept."""
    rng = np.random.default_rng(3)
    outr = dict(before=None, after=None, diff=_cut(160, 0, rng, 0.010))
    r = SP.outrigger_check(_core(rng), outr, OC)
    assert r["tested"] and not r["fail"] and r["depth"] < OC["min_depth"]


def test_outrigger_check_protects_a_flare_of_a_bright_steady_source():
    """The all-antenna MS is unpeeled: a 1 Jy steady source at the position may leave a negative diff residual."""
    rng = np.random.default_rng(4)
    steady = _cut(160, 1.0, rng, 0.002)
    outr = dict(before=steady, after=steady, diff=_cut(160, -0.05, rng, 0.002))
    r = SP.outrigger_check(_core(rng, amp=0.060), outr, OC)
    assert r["tested"] and not r["fail"] and r["steady_mjy"] > 900


def test_outrigger_check_untestable_inputs():
    rng = np.random.default_rng(5)
    assert SP.outrigger_check(_core(rng), None, OC) == dict(tested=False)
    assert SP.outrigger_check(_core(rng), dict(diff=None), OC) == dict(tested=False)
    assert SP.outrigger_check(_core(rng, amp=-0.02), dict(diff=_cut(160, 0, rng, 0.002)), OC) == dict(tested=False)


def test_run_drops_event_absent_from_outriggers_and_promotes_the_next(tmp_path, no_nvss, monkeypatch):
    """The brightest event is absent from the (deep) outrigger images: it goes to rejected.json with reason
    not_in_outriggers (keeping its files), and the third-brightest takes the freed slot."""
    def no_spectra(*a, **k):
        raise RuntimeError("no MS in the test")
    monkeypatch.setattr(P.SP, "cube_spectra", no_spectra)
    n, n_carry, T = 256, 11, 35
    cube = np.random.default_rng(12).normal(0, 1e-3, (T, n, n)).astype(np.float32)
    boxes = [((60, 225), 0.014, (14, 18)), ((200, 225), 0.011, (16, 20)), ((200, 50), 0.009, (20, 24)),
             ((120, 30), 0.0075, (26, 30))]
    for (x, y), amp, (a, b) in boxes:
        cube[a:b] += blob(n, x, y, amp)
    ctx = _ctx(tmp_path, cube, n_carry)
    ctx["cfg"]["products"].update(max_events_per_chunk=2, max_outrigger_events=2)
    geom = DT.Geometry(ctx["header"], ctx["mjd"], n_carry)
    absent = geom.pix2world(60, 225)
    calls = []

    def fake_outriggers(c, e, plane_src, before, during, after, cache, n_threads):
        rng = np.random.default_rng(len(calls))
        calls.append(e["event_id"])
        gone = G.ang_sep_deg(e["ra"], e["dec"], float(absent[0]), float(absent[1])) * 60 < 3
        amp = 0.0 if gone else 0.02
        return dict(before=_cut(160, 0, rng, 1e-3), during=None, after=_cut(160, 0, rng, 1e-3),
                    diff=_cut(160, amp, rng, 1e-3), _errors=None, _timing_s=0.0)
    monkeypatch.setattr(P, "_outriggers", fake_outriggers)
    ctx["make_all_ms"] = lambda which: "all.ms"
    res = P.run(ctx)
    evs = json.load(open(tmp_path / "events.json"))
    rj = json.load(open(tmp_path / "rejected.json"))["events"]
    kept = sorted((round(float(geom.world2pix(e["ra"], e["dec"])[0])), round(float(geom.world2pix(e["ra"], e["dec"])[1])))
                  for e in evs)
    assert len(kept) == 2 and all(abs(k[0] - w[0]) <= 3 and abs(k[1] - w[1]) <= 3
                                  for k, w in zip(kept, [(200, 50), (200, 225)])), kept
    assert all(e["files"]["outriggers"] and e["checks"]["outriggers"]["tested"] for e in evs)
    assert len(calls) == 3
    out = [r for r in rj if "not_in_outriggers" in r["checks"]["reasons"]]
    assert len(out) == 1 and out[0]["files"]["panels"] and os.path.exists(tmp_path / out[0]["files"]["panels"])
    assert out[0]["checks"]["outriggers"]["fail"] is True
    assert [r["checks"]["reasons"] for r in rj if r not in out] == [["rank"]]
    assert res["rejected"]["not_in_outriggers"] == 1 and res["rejected"]["rank"] == 1 and res["n_events"] == 2


def test_outrigger_measured_when_the_test_is_disabled(tmp_path, no_nvss, monkeypatch):
    """The noise / usefulness line (user request 2026-12-08) is measured whenever there are outrigger images; with
    reject.not_in_outriggers.enabled false an event absent from them is still kept."""
    def no_spectra(*a, **k):
        raise RuntimeError("no MS in the test")
    monkeypatch.setattr(P.SP, "cube_spectra", no_spectra)
    n, n_carry, T = 256, 11, 35
    cube = np.random.default_rng(12).normal(0, 1e-3, (T, n, n)).astype(np.float32)
    cube[14:18] += blob(n, 60, 225, 0.014)
    ctx = _ctx(tmp_path, cube, n_carry)
    ctx["cfg"]["reject"] = {"not_in_outriggers": {"enabled": False}}

    def fake_outriggers(c, e, plane_src, before, during, after, cache, n_threads):
        rng = np.random.default_rng(0)
        return dict(before=_cut(160, 0, rng, 1e-3), during=None, after=_cut(160, 0, rng, 1e-3),
                    diff=_cut(160, 0.0, rng, 1e-3), _errors=None, _timing_s=0.0)
    monkeypatch.setattr(P, "_outriggers", fake_outriggers)
    ctx["make_all_ms"] = lambda which: "all.ms"
    res = P.run(ctx)
    evs = json.load(open(tmp_path / "events.json"))
    assert len(evs) == 1 and res["rejected"]["not_in_outriggers"] == 0
    o = evs[0]["checks"]["outriggers"]
    assert o["tested"] and o["verdict"] == "useful" and o["expect_snr"] > 4
    assert "not_in_outriggers" not in evs[0]["checks"]["reasons"]


def test_outrigger_verdict_and_noise_text():
    assert SP.outrigger_verdict(5.0) == "useful" and SP.outrigger_verdict(4.0) == "useful"
    assert SP.outrigger_verdict(3.0) == "marginal" and SP.outrigger_verdict(1.0) == "not useful"
    assert SP.outrigger_verdict(None) is None and SP.outrigger_verdict(float("nan")) is None
    assert SP.outrigger_noise_text(dict(tested=False)) is None and SP.outrigger_noise_text(None) is None
    rng = np.random.default_rng(1)
    outr = dict(before=_cut(160, 0, rng, 0.002), after=_cut(160, 0, rng, 0.002), diff=_cut(160, 0.020, rng, 0.002))
    r = SP.outrigger_check(_core(rng), outr, OC)
    t = SP.outrigger_noise_text(r)
    assert r["verdict"] == "useful" and t.endswith("→ useful") and t.startswith("core σ 2.0") and "core+outr. σ " in t
    old = {k: v for k, v in r.items() if k not in ("verdict", "expect_snr")}     # an event processed before 12-08 22h
    assert SP.outrigger_noise_text(old) == t
    assert "–" in SP.outrigger_noise_text(dict(r, ratio=None))


def test_pulsar_near_b1133_and_exempt_reason():
    """PSR B1133+16 was detected 2026-12-08 14:17-14:30 (cands 442-444, ~0.3' from the ATNF position)."""
    p = G.pulsar_near(174.0167, 15.8540)
    assert p is not None and p["name"] == "B1133+16" and p["jname"] == "J1136+1551" and p["sep_arcmin"] < 0.5
    assert p["s1400_mjy"] > 5 and 4 < p["dm"] < 5
    assert G.pulsar_near(174.0167 + 0.2, 15.8540) is None
    assert G.exempt_reason(dict(planet=dict(name="Jupiter"), pulsar=p)) == "planet"
    assert G.exempt_reason(dict(planet=None, pulsar=p)) == "pulsar"
    assert G.exempt_reason(dict(planet=None, pulsar=None)) is None


def test_run_keeps_pulsar_event_failing_reject(tmp_path, no_nvss, monkeypatch):
    """User request 2026-12-08: known pulsars are labelled and kept like planets."""
    monkeypatch.setattr(P.SP, "cube_spectra", _fake_spectra(False))
    monkeypatch.setattr(G, "pulsar_near", lambda ra, dec, r=3.0: dict(name="B1133+16", jname="J1136+1551",
                                                                       sep_arcmin=0.3, s1400_mjy=20.0, dm=4.8))
    cube, n_carry = _straddle_cube()
    res = P.run(_ctx(tmp_path, cube, n_carry))
    evs = json.load(open(tmp_path / "events.json"))
    assert len(evs) == 1 and evs[0]["pulsar"]["name"] == "B1133+16"
    assert evs[0]["checks"]["reasons"] == ["not_in_vis"] and evs[0]["checks"]["exempt"] == "pulsar"
    assert res["n_vetoed"] == 0 and json.load(open(tmp_path / "rejected.json"))["events"] == []


# ---- structured_field (user decision 2026-12-08: hard auto-reject)
SF = SP.reject_cfg(None)["structured_field"]


def _ew_band(rng, amp, sigma=0.002, n=160, rows=10):
    im = rng.normal(0, sigma, (n, n))
    im[n // 2 - rows // 2:n // 2 + rows // 2] += amp
    return im


def test_structure_check_rejects_an_unconfirmed_event_on_an_ew_band():
    rng = np.random.default_rng(21)
    core = _core(rng)
    outr = dict(before=_ew_band(rng, 0.03), after=_ew_band(rng, 0.03), diff=_cut(160, 0, rng, 0.010))
    o = SP.outrigger_check(core, outr, OC)
    r = SP.structure_check(core, outr, o, SF)
    assert r["tested"] and r["structured"] and "stripe" in r["why"] and r["stripe_axis"] == "EW"
    assert not r["confirmed"] and r["fail"]


def test_structure_check_keeps_a_structured_event_the_outriggers_confirm():
    rng = np.random.default_rng(22)
    core = _core(rng)
    outr = dict(before=_ew_band(rng, 0.03), after=_ew_band(rng, 0.03), diff=_cut(160, 0.020, rng, 0.002))
    o = SP.outrigger_check(core, outr, OC)
    r = SP.structure_check(core, outr, o, SF)
    assert r["structured"] and r["confirmed"] and not r["fail"], (o, r)


def test_structure_check_clean_field_and_untestable():
    rng = np.random.default_rng(23)
    core = _core(rng)
    outr = dict(before=_cut(160, 0, rng, 0.002), after=_cut(160, 0, rng, 0.002), diff=_cut(160, 0, rng, 0.010))
    o = SP.outrigger_check(core, outr, OC)
    r = SP.structure_check(core, outr, o, SF)
    assert r["tested"] and not r["structured"] and not r["fail"] and r["c2m"] < 1 and r["stripe"] < 0.1
    assert SP.structure_check(core, outr, dict(tested=False), SF) == dict(tested=False)
    assert SP.structure_check(core, dict(before=None, after=None, diff=outr["diff"]), o, SF) == dict(tested=False)
    assert SP.structure_check(core, None, o, SF) == dict(tested=False)


def test_structure_check_bright_source_near_the_position():
    """A bright steady (resolved) source 1' away in the outriggers, the event not confirmed: c2m."""
    rng = np.random.default_rng(24)
    core = _core(rng)
    steady = _cut(160, 0.0, rng, 0.002) + blob(160, 80 + 20, 80, 0.08, s=4)
    outr = dict(before=steady, after=steady + rng.normal(0, 0.002, steady.shape), diff=_cut(160, 0, rng, 0.010))
    o = SP.outrigger_check(core, outr, OC)
    r = SP.structure_check(core, outr, o, SF)
    assert r["why"] == ["c2m"] and r["c2m"] > 3 and r["fail"]


def test_run_drops_a_structured_unconfirmed_event(tmp_path, no_nvss, monkeypatch):
    """The brightest event sits on an EW band in the (shallow) outrigger images: dropped with reason
    structured_field (the not_in_outriggers test cannot judge it), its slot promoted to the third."""
    def no_spectra(*a, **k):
        raise RuntimeError("no MS in the test")
    monkeypatch.setattr(P.SP, "cube_spectra", no_spectra)
    n, n_carry, T = 256, 11, 35
    cube = np.random.default_rng(12).normal(0, 1e-3, (T, n, n)).astype(np.float32)
    boxes = [((60, 225), 0.014, (14, 18)), ((200, 225), 0.011, (16, 20)), ((200, 50), 0.009, (20, 24))]
    for (x, y), amp, (a, b) in boxes:
        cube[a:b] += blob(n, x, y, amp)
    ctx = _ctx(tmp_path, cube, n_carry)
    ctx["cfg"]["products"].update(max_events_per_chunk=2, max_outrigger_events=2)
    geom = DT.Geometry(ctx["header"], ctx["mjd"], n_carry)
    band = geom.pix2world(60, 225)

    def fake_outriggers(c, e, plane_src, before, during, after, cache, n_threads):
        rng = np.random.default_rng(int(e["snr"] * 100))
        on_band = G.ang_sep_deg(e["ra"], e["dec"], float(band[0]), float(band[1])) * 60 < 3
        if on_band:
            return dict(before=_ew_band(rng, 0.03, 1e-3), during=None, after=_ew_band(rng, 0.03, 1e-3),
                        diff=_cut(160, 0, rng, 6e-3), _errors=None, _timing_s=0.0)
        return dict(before=_cut(160, 0, rng, 1e-3), during=None, after=_cut(160, 0, rng, 1e-3),
                    diff=_cut(160, 0.02, rng, 1e-3), _errors=None, _timing_s=0.0)
    monkeypatch.setattr(P, "_outriggers", fake_outriggers)
    ctx["make_all_ms"] = lambda which: "all.ms"
    res = P.run(ctx)
    evs = json.load(open(tmp_path / "events.json"))
    rj = json.load(open(tmp_path / "rejected.json"))["events"]
    assert res["rejected"]["structured_field"] == 1 and res["rejected"]["not_in_outriggers"] == 0 and res["n_events"] == 2
    out = [r for r in rj if "structured_field" in r["checks"]["reasons"]]
    assert len(out) == 1 and out[0]["checks"]["structure"]["fail"] and out[0]["checks"]["structure"]["stripe_axis"] == "EW"
    assert all(e["checks"]["structure"]["tested"] and not e["checks"]["structure"]["fail"] for e in evs)
    assert all("field_gain" in e for e in evs)


def test_run_structured_field_disabled_keeps_it(tmp_path, no_nvss, monkeypatch):
    def no_spectra(*a, **k):
        raise RuntimeError("no MS in the test")
    monkeypatch.setattr(P.SP, "cube_spectra", no_spectra)
    n, n_carry, T = 256, 11, 35
    cube = np.random.default_rng(12).normal(0, 1e-3, (T, n, n)).astype(np.float32)
    cube[14:18] += blob(n, 60, 225, 0.014)
    ctx = _ctx(tmp_path, cube, n_carry)
    ctx["cfg"]["reject"] = {"structured_field": {"enabled": False}}

    def fake_outriggers(c, e, plane_src, before, during, after, cache, n_threads):
        rng = np.random.default_rng(0)
        return dict(before=_ew_band(rng, 0.03, 1e-3), during=None, after=_ew_band(rng, 0.03, 1e-3),
                    diff=_cut(160, 0, rng, 6e-3), _errors=None, _timing_s=0.0)
    monkeypatch.setattr(P, "_outriggers", fake_outriggers)
    ctx["make_all_ms"] = lambda which: "all.ms"
    res = P.run(ctx)
    evs = json.load(open(tmp_path / "events.json"))
    assert len(evs) == 1 and res["rejected"]["structured_field"] == 0 and evs[0]["checks"]["structure"]["fail"]


# ---- field-wide gain label (user request 2026-12-08: label only)
FG = SP.field_gain_cfg(None)


def _gain_lcs(rng, frac, n_src=12, T=24, on=(10, 13), sigma=0.002, ev_extra=0.0, app_ev=0.10):
    app = np.linspace(0.04, 0.2, n_src)
    gain = np.ones(T)
    gain[on[0]:on[1]] += frac
    lc_src = (gain[None, :] - 1) * app[:, None] + rng.normal(0, sigma, (n_src, T))
    lc_ev = (gain - 1) * app_ev + rng.normal(0, sigma, T)
    lc_ev[on[0]:on[1]] += ev_extra
    lc_rand = rng.normal(0, sigma, (300, T))
    return lc_src, app, lc_ev, lc_rand


def test_field_gain_labels_a_field_wide_excursion():
    rng = np.random.default_rng(31)
    lc_src, app, lc_ev, lc_rand = _gain_lcs(rng, 0.3)
    r = SP.field_gain_check(lc_src, app, lc_ev, 0.10, lc_rand, (10, 13), (6, 10), (13, 17), FG)
    assert r["tested"] and r["glitch"] and abs(r["frac"] - 0.3) < 0.03 and r["frac_snr"] > 10 and 0.8 < r["explain"] < 1.2


def test_field_gain_does_not_label_a_transient_on_a_quiet_field():
    rng = np.random.default_rng(32)
    lc_src, app, lc_ev, lc_rand = _gain_lcs(rng, 0.0, ev_extra=0.03)
    r = SP.field_gain_check(lc_src, app, lc_ev, 0.10, lc_rand, (10, 13), (6, 10), (13, 17), FG)
    assert r["tested"] and not r["glitch"] and abs(r["frac_snr"]) < 4


def test_field_gain_needs_a_source_at_the_event_and_enough_field_sources():
    rng = np.random.default_rng(33)
    lc_src, app, lc_ev, lc_rand = _gain_lcs(rng, 0.3, app_ev=0.0, ev_extra=0.03)
    r = SP.field_gain_check(lc_src, app, lc_ev, 0.0, lc_rand, (10, 13), (6, 10), (13, 17), FG)
    assert r["tested"] and r["frac_snr"] > 10 and not r["glitch"] and r["pred_mjy"] == 0
    r = SP.field_gain_check(lc_src[:2], app[:2], lc_ev, 0.1, lc_rand, (10, 13), (6, 10), (13, 17), FG)
    assert not r["tested"] and r["n_src"] == 2
    lc_src, app, lc_ev, lc_rand = _gain_lcs(rng, 0.3, ev_extra=0.2)       # the gain explains only ~13 %
    r = SP.field_gain_check(lc_src, app, lc_ev, 0.10, lc_rand, (10, 13), (6, 10), (13, 17), FG)
    assert r["tested"] and r["explain"] < 0.5 and not r["glitch"]



def test_elongation_reject():
    """'elongated' (user decision 2026-12-12): a sidelobe-like stripe is flagged, an unresolved blob is not; checks
    are created for events without spectra; disabled / max None flags nothing."""
    ec = SP.reject_cfg(None)["elongated"]
    assert ec == dict(enabled=True, max=2.5)
    assert SP.reject_cfg({"reject": {"elongated": {"max": 3.0}}})["elongated"] == dict(enabled=True, max=3.0)
    n, T = 64, 6
    cube = np.zeros((T, n, n), np.float32)
    yy, xx = np.mgrid[:n, :n]
    cube[2] += np.exp(-((xx - 30) ** 2 + (yy - 30) ** 2) / (2 * 1.5 ** 2))
    cube[4] += np.exp(-((xx - 30) - 0.5 * (yy - 30)) ** 2 / (2 * 1.2 ** 2)) * np.exp(-((yy - 30) / 7.0) ** 2)
    blob = dict(_y=30, _x=30, _w=1, _stat="sym", _t=2, checks=dict(tested=True, reasons=[], vis_snr=9.0))
    spoke = dict(_y=30, _x=30, _w=1, _stat="sym", _t=4)
    assert P.elongation_reject([blob, spoke], cube, None, ec) == 1
    assert blob["checks"]["reasons"] == [] and blob["checks"]["elongation"] < 1.3 and blob["checks"]["tested"]
    assert spoke["checks"]["reasons"] == ["elongated"] and spoke["checks"]["elongation"] > 2.5
    s2 = dict(_y=30, _x=30, _w=1, _stat="sym", _t=4)
    assert P.elongation_reject([s2], cube, None, dict(enabled=False, max=2.5)) == 0 and "checks" not in s2
    assert P.elongation_reject([s2], cube, None, dict(enabled=True, max=None)) == 0


# cand 973 (SV261212_175429_J1526+1607): a GNSS-speed satellite pass, chunk 2026-12-12T17:53:24 (time, ra, dec, snr)
_SAT_V = [("17:54:29", 231.6562, 16.1235, 7.1), ("17:55:33", 231.8942, 16.4842, 8.4), ("17:56:25", 232.1389, 16.8669, 8.0),
          ("17:55:21", 231.8942, 16.4842, 7.8), ("17:53:12", 231.2174, 15.4846, 7.4), ("17:56:38", 232.2674, 17.0275, 7.1),
          ("17:56:12", 232.1389, 16.8669, 7.0), ("17:55:08", 231.8361, 16.3954, 7.0)]
_SAT_I = [("17:56:06", 232.0165, 16.6895, 7.2), ("17:54:29", 231.6504, 16.1179, 11.1), ("17:56:12", 232.1447, 16.8446, 11.0),
          ("17:52:59", 231.2231, 15.4846, 10.5), ("17:55:21", 231.8942, 16.4842, 10.3), ("17:55:08", 231.836, 16.3899, 10.2),
          ("17:56:38", 232.2674, 17.0275, 9.9), ("17:57:04", 232.3904, 17.2048, 9.9), ("17:52:46", 231.1598, 15.3956, 9.8),
          ("17:53:37", 231.3441, 15.6903, 9.7), ("17:55:59", 232.0805, 16.7559, 9.6), ("17:55:33", 231.9581, 16.5729, 9.1),
          ("17:54:16", 231.5231, 15.9625, 9.0), ("17:53:50", 231.4711, 15.8514, 8.9), ("17:53:37", 231.4076, 15.7569, 8.9),
          ("17:56:19", 232.2031, 16.9333, 8.8), ("17:57:04", 232.326, 17.1384, 8.3), ("17:54:35", 231.7142, 16.2123, 8.1),
          ("17:54:55", 231.7722, 16.3011, 8.0), ("17:53:25", 231.2749, 15.5958, 7.7), ("17:57:29", 232.4461, 15.6545, 7.3),
          ("17:57:16", 232.4549, 17.299, 7.0)]


def _sat_pts(rows):
    from dsart.slowtrans.common import parse_utc
    return [dict(t_s=parse_utc("2026-12-12T" + t).timestamp(), ra=ra, dec=dec, snr=s) for t, ra, dec, s in rows]


def test_moving_iterated_union_catches_cand973():
    """User decision 2026-12-13: the single refit missed the V event at 17:54:29 (4.3' from the final 7-event line,
    outside 6' of the first membership's); the union with the iterated refit catches it and keeps every original flag."""
    v = _sat_pts(_SAT_V)
    one = G.moving_events(v, None, iterate=False)
    both = G.moving_events(v, None)
    assert sorted(one) == [1, 2, 3, 4, 5, 6, 7] and 0 not in one
    assert set(one) <= set(both) and 0 in both and both[0]["refit"] == "iterated" and both[0]["track"] >= 1000
    assert all(both[k] == one[k] for k in one)                 # the original tracks' info is kept
    assert SP.reject_cfg(None)["moving"]["iterate"] is True


def test_moving_stokes_i_support_catches_cand973():
    """User decision 2026-12-13: the same chunk's Stokes I events (20 on the pass) as support catch the V event
    even with the single refit; support events are never returned."""
    v, i = _sat_pts(_SAT_V), _sat_pts(_SAT_I)
    tr = G.moving_events(v, i, iterate=False)
    assert 0 in tr and set(tr) <= set(range(len(v)))
    assert all(k in tr for k in range(len(v)))
