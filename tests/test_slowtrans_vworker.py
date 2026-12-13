"""Unit tests for the Stokes V worker (dsart.slowtrans.vms / vproducts / vworker): cross-hand file matching, the
4-pol MS writer's calibration conventions (on a tiny synthetic MS), V injection, signed detection, the bundle format
and the V supervisor's claim / re-queue / retention rules (never an I path).

    PYTHONPATH=src /home/ubuntu/anaconda3/envs/casa38/bin/python -m pytest tests/test_slowtrans_vworker.py -q
"""
import json
import os
import time

import numpy as np
import pytest

from dsart.slowtrans import detect as DT
from dsart.slowtrans import group as G
from dsart.slowtrans import msprep, vms, vproducts, vworker, worker, xyphase
from dsart.slowtrans.common import TINT_S

JD0 = 2461381.75                                    # 2026-12-12T06:00 UTC
PT_DEC = np.radians(16.27)


# ----------------------------------------------------------------------------------------------- synthetic files
def _write_uvh5(path, a1, a2, jd, freq, pols, data, flags=None, pt_dec=PT_DEC):
    """Minimal uvh5 in the production layout (Header + Data/visdata (Nblts, 1, Nfreqs, Npols))."""
    import h5py
    nt, nbl, nf, npol = data.shape
    with h5py.File(path, "w") as h:
        H = h.create_group("Header")
        H["Nbls"] = nbl
        H["Ntimes"] = nt
        H["ant_1_array"] = np.tile(a1, nt)
        H["ant_2_array"] = np.tile(a2, nt)
        H["time_array"] = np.repeat(jd, nbl)
        H["freq_array"] = np.asarray(freq, float)[None, :]
        H["polarization_array"] = np.asarray(pols)
        H.create_group("extra_keywords")["phase_center_dec"] = float(pt_dec)
        D = h.create_group("Data")
        D["visdata"] = data.reshape(nt * nbl, 1, nf, npol).astype(np.complex64)
        D["flags"] = (np.zeros(data.shape, bool) if flags is None else flags).reshape(nt * nbl, 1, nf, npol)
    return str(path)


def _tiny_ms(path, a1, a2, nt, freq):
    """A 2-pol (XX, YY) template MS: rows time-major, fixed baseline order, as the production core.ms."""
    from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table
    nch = freq.size
    desc = maketabdesc([makearrcoldesc("DATA", 0j, shape=[nch, 2], valuetype="complex"),
                        makearrcoldesc("FLAG", False, shape=[nch, 2], valuetype="boolean"),
                        makearrcoldesc("WEIGHT", 0.0, shape=[2], valuetype="float"),
                        makearrcoldesc("SIGMA", 0.0, shape=[2], valuetype="float")])
    t = default_ms(str(path), desc)
    nbl = a1.size; nrow = nt * nbl
    t.addrows(nrow)
    t.putcol("ANTENNA1", np.tile(a1, nt)); t.putcol("ANTENNA2", np.tile(a2, nt))
    tm = np.repeat((JD0 - msprep.JD_MJD) * 86400.0 + np.arange(nt) * TINT_S, nbl)
    t.putcol("TIME", tm); t.putcol("TIME_CENTROID", tm)
    t.putcol("DATA", np.zeros((nrow, nch, 2), np.complex64)); t.putcol("FLAG", np.zeros((nrow, nch, 2), bool))
    t.putcol("WEIGHT", np.ones((nrow, 2), np.float32)); t.putcol("SIGMA", np.ones((nrow, 2), np.float32))
    t.putcol("UVW", np.zeros((nrow, 3))); t.putcol("FLAG_ROW", np.zeros(nrow, bool))
    t.close()
    sp = table(str(path) + "/SPECTRAL_WINDOW", readonly=False, ack=False)
    sp.addrows(1)
    sp.putcell("CHAN_FREQ", 0, freq); sp.putcell("NUM_CHAN", 0, nch)
    for c in ("CHAN_WIDTH", "EFFECTIVE_BW", "RESOLUTION"):
        sp.putcell(c, 0, np.full(nch, freq[1] - freq[0]))
    sp.putcell("REF_FREQUENCY", 0, float(freq[0])); sp.close()
    p = table(str(path) + "/POLARIZATION", readonly=False, ack=False)
    p.addrows(1)
    p.putcell("NUM_CORR", 0, 2); p.putcell("CORR_TYPE", 0, np.array([9, 12], np.int32))
    p.putcell("CORR_PRODUCT", 0, np.array([[0, 0], [1, 1]], np.int32)); p.close()
    f = table(str(path) + "/FIELD", readonly=False, ack=False)
    f.addrows(1)
    for c in ("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR"):
        f.putcell(c, 0, np.zeros((1, 2)))
    f.close()
    return str(path)


def _array(nant=5, nt=3):
    a1, a2 = np.array([(i, j) for i in range(nant) for j in range(i + 1, nant)]).T
    rng = np.random.default_rng(3)
    ovro = np.array([-2409150.402, -4478573.118, 3838617.339])
    antpos = ovro + rng.uniform(-400, 400, (nant, 3)) * np.array([1, 1, 0.3])
    jd = JD0 + np.arange(nt) * TINT_S / 86400.0
    return a1, a2, antpos, jd


# ----------------------------------------------------------------------------------------------- matching
def test_match_xpol_by_data_time_not_name(tmp_path):
    a1, a2, _, jd = _array(3, 2)
    fr = np.linspace(1.40e9, 1.41e9, 4)
    d = np.zeros((2, a1.size, 4, 2), np.complex64)
    inc = tmp_path / "inc"; inc.mkdir()
    xd = tmp_path / "xpol" / "2026-12-12"; xd.mkdir(parents=True)
    i3 = _write_uvh5(inc / "2026-12-12T05:53:00_sb03.hdf5", a1, a2, jd, fr, [-5, -6], d)
    i4 = _write_uvh5(inc / "2026-12-12T05:53:00_sb04.hdf5", a1, a2, jd, fr + 2e7, [-5, -6], d)
    _write_uvh5(xd / "2026-12-12T05:53:01_sb03_xy.hdf5", a1, a2, jd + 0.4 / 86400, fr, [-7, -8], d)   # the match
    _write_uvh5(xd / "2026-12-12T05:52:58_sb03_xy.hdf5", a1, a2, jd - 309.2 / 86400, fr, [-7, -8], d)  # previous chunk
    _write_uvh5(xd / "2026-12-12T05:53:00_sb04_xy.hdf5", a1, a2, jd + 5.0 / 86400, fr + 2e7, [-7, -8], d)  # 5 s off
    dirs = [(str(tmp_path / "none"), False), (str(tmp_path / "xpol"), True)]
    m = vms.match_xpol([i3, i4], dirs, tol_s=2.0)
    assert set(m["matched"]) == {3} and m["matched"][3].endswith("05:53:01_sb03_xy.hdf5")
    assert m["missing"] == [4] and m["dt_s"][3] == pytest.approx(0.4, abs=0.01)
    assert vms.xpol_ready([i3, i4], dirs) == 2                    # by name: both have candidates
    assert vms.xpol_ready([i3], [(str(tmp_path / "none"), False)]) == 0


# ----------------------------------------------------------------------------------------------- 4-pol writer
@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """5 antennas, 3 integrations, 2 sub-bands x 4 channels; a constant polarised sky (I, Q, U, V) observed through
    TRUE gains = bcal gains re-referenced to R with an X-Y phase phi(nu) on R, the bcal itself referenced elsewhere."""
    nant, nt = 5, 3
    a1, a2, antpos, jd = _array(nant, nt)
    freq = 1.40e9 + np.arange(8) * 0.25e6
    tmpl = _tiny_ms(tmp_path / "core.ms", a1, a2, nt, freq)
    rng = np.random.default_rng(11)
    Gb = (rng.uniform(0.5, 1.5, (nant, 8, 2)) * np.exp(1j * rng.uniform(-np.pi, np.pi, (nant, 8, 2)))).astype(np.complex64)
    R = 3
    Grr = xyphase.rereference(Gb, R)
    phi = 0.4 + 0.15 * np.arange(8)                                    # arg g_x,R - arg g_y,R (xyphase convention)
    Gt = Grr.copy(); Gt[:, :, 0] *= np.exp(1j * phi)[None, :]
    S = dict(I=1.0, Q=0.1, U=0.05, V=0.2)
    M = dict(XX=S["I"] + S["Q"], YY=S["I"] - S["Q"], XY=S["U"] + 1j * S["V"], YX=S["U"] - 1j * S["V"])
    p = dict(X=0, Y=1)

    def uvh5(pq):            # V_uvh5 = conj(V_ms), V_ms = g_p1 conj(g_q2) M
        gp, gq = Gt[a1][:, :, p[pq[0]]], Gt[a2][:, :, p[pq[1]]]
        return np.broadcast_to(np.conj(gp * np.conj(gq) * M[pq]), (nt, a1.size, 8)).astype(np.complex64)
    files, xyf, xyf_sw = {}, {}, {}
    for sb in (0, 1):
        c = slice(4 * sb, 4 * sb + 4)
        fr = freq[c]
        par = np.stack([uvh5("XX")[..., c], uvh5("YY")[..., c]], -1)
        # the correlator's labels: file "XY" (-7) = <x_2 y_1*> = uvh5 YX, file "YX" (-8) = <y_2 x_1*> = uvh5 XY
        crs = np.stack([uvh5("YX")[..., c], uvh5("XY")[..., c]], -1)
        files[sb] = _write_uvh5(tmp_path / f"2026-12-12T06:00:00_sb{sb:02d}.hdf5", a1, a2, jd, fr, [-5, -6], par)
        xyf[sb] = _write_uvh5(tmp_path / f"2026-12-12T06:00:01_sb{sb:02d}_xy.hdf5", a1, a2, jd, fr, [-7, -8], crs)
        sw = tmp_path / "sw"; sw.mkdir(exist_ok=True)
        xyf_sw[sb] = _write_uvh5(sw / f"2026-12-12T06:00:01_sb{sb:02d}_xy.hdf5", a1, a2, jd, fr, [-7, -8], crs[..., ::-1])
    monkeypatch.setattr(msprep, "load_bcal", lambda path, f, n, *a, **k: (Gb, np.zeros(Gb.shape, bool), []))
    return dict(tmp=tmp_path, tmpl=tmpl, files=files, xyf=xyf, xyf_sw=xyf_sw, antpos=antpos, Gb=Gb, R=R, phi=phi, S=S,
                a1=a1, a2=a2, nt=nt)


def _read(ms):
    from casacore.tables import table
    t = table(ms, ack=False)
    try:
        return t.getcol("DATA"), t.getcol("FLAG"), t.getcol("UVW")
    finally:
        t.close()


def test_template4_polarization(tiny):
    t4 = vms.build_template4(tiny["tmpl"], str(tiny["tmp"] / "core4.ms"), log=lambda m: None)
    assert vms.check_pol4(t4) == [9, 10, 11, 12] and os.path.exists(t4 + ".ok")
    from casacore.tables import table
    p = table(t4 + "/POLARIZATION", ack=False)
    assert p.getcell("NUM_CORR", 0) == 4 and p.getcell("CORR_PRODUCT", 0).tolist() == [[0, 0], [0, 1], [1, 0], [1, 1]]
    p.close()
    D, F, _ = _read(t4)
    assert D.shape[1:] == (8, 4) and F.all()
    assert vms.build_template4(tiny["tmpl"], t4, log=lambda m: 1 / 0) == t4      # built once (.ok marker)
    assert vms.corr_index(t4) == dict(XX=0, XY=1, YX=2, YY=3)
    # wsclean / AOFlagger need FLAG_CATEGORY (dry run 2026-12-12): a template without it is rebuilt by template4
    t = table(t4, readonly=False, ack=False); t.removecols(["FLAG_CATEGORY"]); t.close()
    with pytest.raises(ValueError):
        vms.check_pol4(t4)
    assert vms.template4(str(tiny["tmp"]), 0, log=lambda m: None) == t4 and vms.check_pol4(t4)
    w = vms.template4(str(tiny["tmp"]), 2, log=lambda m: None)
    assert w.endswith("core4_w5.ms") and msprep.template_layout(w)["ntimes"] == 5 and vms.check_pol4(w)


def test_write_ms4_calibration_conventions(tiny):
    """Recovers I, Q, U, V of the synthetic sky exactly: per-pol bcal, re-referencing to R, the X-Y phase sign, the
    correlator's swapped cross-hand labels (cross_mapping 'expected'), and XX/YY identical to msprep.write_ms."""
    tmp = tiny["tmp"]
    t4 = vms.build_template4(tiny["tmpl"], str(tmp / "core4.ms"), log=lambda m: None)
    i2 = msprep.write_ms(list(tiny["files"].values()), tiny["tmpl"], str(tmp / "out2.ms"), "bcal", tiny["antpos"],
                         minuv_m=0.0, log=lambda m: None)
    info = vms.write_ms4(tiny["files"], tiny["xyf"], t4, str(tmp / "out4.ms"), "bcal", tiny["antpos"], minuv_m=0.0,
                         refant=tiny["R"], phi=tiny["phi"], block=2, log=lambda m: None)
    D2, F2, U2 = _read(str(tmp / "out2.ms")); D4, F4, U4 = _read(str(tmp / "out4.ms"))
    assert info["xyphase_applied"] and info["refant"] == tiny["R"] and info["n_xy_files"] == 2
    assert info["cross_mapping"] == "expected" and info["mjd"] == pytest.approx(i2["mjd"])
    np.testing.assert_allclose(U4, U2, atol=1e-6)
    np.testing.assert_allclose(D4[..., 0], D2[..., 0], rtol=2e-4, atol=1e-6)
    np.testing.assert_allclose(D4[..., 3], D2[..., 1], rtol=2e-4, atol=1e-6)
    assert not F4.any()
    I, Q, U, V = xyphase.stokes_linear(D4[..., 0], D4[..., 1], D4[..., 2], D4[..., 3])
    S = tiny["S"]
    for name, X in (("Q", Q), ("U", U), ("V", V)):
        np.testing.assert_allclose(X / I, S[name] / S["I"], atol=2e-4, err_msg=name)
    # MSReader(stokes='V') forms the same V
    from dsart.slowtrans.spectra import MSReader
    r = MSReader(str(tmp / "out4.ms"), stokes="V")
    Rv, Wv, _ = r.read(1)
    r.close()
    nbl = tiny["a1"].size
    np.testing.assert_allclose(Rv / Wv, V[nbl:2 * nbl], rtol=1e-4, atol=1e-7)

    # without phi: V leaks into U by the X-Y phase (V(phi=0) = cos(phi) V + sin(phi) U ...); the table is needed
    vms.write_ms4(tiny["files"], tiny["xyf"], t4, str(tmp / "nophi.ms"), "bcal", tiny["antpos"], minuv_m=0.0,
                  refant=tiny["R"], phi=None, log=lambda m: None)
    Dn, _, _ = _read(str(tmp / "nophi.ms"))
    In, _, Un, Vn = xyphase.stokes_linear(Dn[..., 0], Dn[..., 1], Dn[..., 2], Dn[..., 3])
    assert not np.allclose(Vn / In, S["V"], atol=1e-2)
    np.testing.assert_allclose(xyphase.v_of_phi(Vn / In, Un / In, tiny["phi"][None, :]), S["V"], atol=2e-4)

    # a file whose cross-hand labels are the other way round + cross_mapping 'swapped' -> the same MS
    vms.write_ms4(tiny["files"], tiny["xyf_sw"], t4, str(tmp / "sw.ms"), "bcal", tiny["antpos"], minuv_m=0.0,
                  refant=tiny["R"], phi=tiny["phi"], cross_mapping="swapped", log=lambda m: None)
    Ds, _, _ = _read(str(tmp / "sw.ms"))
    np.testing.assert_allclose(Ds, D4, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        vms.write_ms4(tiny["files"], tiny["xyf"], t4, str(tmp / "bad.ms"), "bcal", tiny["antpos"], cross_mapping="x")


def test_write_ms4_flags_all_pols_and_missing_crosshand(tiny):
    """A flag in one hand flags all four; a sub-band without its cross-hand file is flagged in every pol; an
    unusable refant leaves the gains alone and does NOT apply phi."""
    import h5py
    tmp = tiny["tmp"]
    t4 = vms.build_template4(tiny["tmpl"], str(tmp / "core4.ms"), log=lambda m: None)
    with h5py.File(tiny["xyf"][0], "r+") as h:
        fl = h["Data/flags"][()]; fl[1, 0, 2, 0] = True; h["Data/flags"][...] = fl     # row 1 = (t0, bl 1), chan 2, file "XY"
    info = vms.write_ms4(tiny["files"], {0: tiny["xyf"][0]}, t4, str(tmp / "o.ms"), "bcal", tiny["antpos"],
                         minuv_m=0.0, refant=99, phi=tiny["phi"], log=lambda m: None)
    D, F, _ = _read(str(tmp / "o.ms"))
    assert F[1, 2].all() and (D[1, 2] == 0).all() and not F[1, 3].any()
    assert F[:, 4:, :].all() and (D[:, 4:, :] == 0).all()                       # sub-band 1: no cross hands
    assert info["xy_missing_sb"] == [1] and info["missing_chan_frac"] == pytest.approx(0.5)
    assert info["refant"] is None and not info["xyphase_applied"] and "NOT applied" in info["refant_note"]
    # an AOFlagger that REPLACES the flags (2.13 on h23): restore_zero_flags brings the writer's flags back
    from casacore.tables import table
    t = table(str(tmp / "o.ms"), readonly=False, ack=False); F0 = t.getcol("FLAG"); t.putcol("FLAG", np.zeros_like(F0)); t.close()
    frac = vms.restore_zero_flags(str(tmp / "o.ms"), block_rows=4)
    _, F1, _ = _read(str(tmp / "o.ms"))
    assert np.array_equal(F1, F0) and frac == pytest.approx(F0.any(-1).mean())


def test_inject_v_ms_is_pure_stokes_v(tiny):
    tmp = tiny["tmp"]
    t4 = vms.build_template4(tiny["tmpl"], str(tmp / "core4.ms"), log=lambda m: None)
    ms = str(tmp / "inj.ms")
    info = vms.write_ms4(tiny["files"], tiny["xyf"], t4, ms, None, tiny["antpos"], minuv_m=0.0, log=lambda m: None)
    from casacore.tables import table
    t = table(ms, readonly=False, ack=False); t.putcol("DATA", np.zeros_like(t.getcol("DATA"))); t.close()
    cfg = {"imaging": {"pb_fwhm_deg_at_1405": 3.4, "fluxscale_default": 0.5}}
    inj = dict(id="vinj_x", ra=info["ra0_deg"], dec=info["dec0_deg"], s_true_mjy=100.0, t0=1, nint=1, sign=-1)
    r = vms.inject_v_ms(ms, inj, cfg, log=lambda m: None)
    assert [d["t"] for d in r["ints"]] == [1]
    D, _, _ = _read(ms)
    nbl = tiny["a1"].size
    I, Q, U, V = xyphase.stokes_linear(*(D[..., k] for k in range(4)))
    assert np.abs(I).max() == 0 and np.abs(Q).max() == 0 and np.abs(U).max() < 1e-7
    Vt = V[nbl:2 * nbl]                                          # integration 1 only
    assert np.abs(V[:nbl]).max() == 0 and np.abs(V[2 * nbl:]).max() == 0
    # at the phase centre K ~ 1 (beam centre drifts by < 1 integration): V = sign x S_app, S_app <= 50 mJy
    assert np.all(Vt.real < 0) and np.abs(Vt.real).max() <= 0.0501 and np.abs(Vt.real).min() > 0.045


# ----------------------------------------------------------------------------------------------- signed detection
PIX = 20.0 / 3600.0
TINT = 12.885


def _hdr(n=200, ra0=43.0, dec0=16.0):
    return {"NAXIS": 2, "NAXIS1": n, "NAXIS2": n, "CTYPE1": "RA---SIN", "CTYPE2": "DEC--SIN", "CRPIX1": n / 2 + 1,
            "CRPIX2": n / 2 + 1, "CRVAL1": ra0, "CRVAL2": dec0, "CDELT1": -PIX, "CDELT2": PIX, "CUNIT1": "deg",
            "CUNIT2": "deg"}


def _blob(n, x, y, amp, s=2.0):
    yy, xx = np.mgrid[:n, :n]
    return (amp * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / s ** 2)).astype(np.float32)


@pytest.fixture
def no_nvss(monkeypatch):
    for m in (40, 100):
        G._NV_CACHE[m] = dict(name=np.array(["FAR"]), ra_deg=np.array([200.0]), dec_deg=np.array([-30.0]),
                              flux_mjy=np.array([150.0]))
    yield
    for m in (40, 100):
        G._NV_CACHE.pop(m, None)


def _vctx(tmp_path, cube, n_carry, inj=None):
    T = cube.shape[0]
    cfg = {"search": {"tint_s": TINT, "windows": [1, 2, 4], "statistics": ["sym", "step"], "nsig": 7.0,
                      "min_true_mjy": 0.0, "sidelobe_merge_arcmin": 20, "same_pos_arcmin": 3},
           "imaging": {"search_radius_deg": 3.1, "pb_fwhm_deg_at_1405": 3.4},
           "products": {"spectra_bin_ch": 8, "n_subbands": 16}, "h20": {"threads_per_worker": 4},
           "stokes_v": {"nsig": 7.0, "widths": [1, 2, 4, 8], "max_events_per_chunk": 4, "threads_per_worker": 4},
           "reject": {"enabled": True, "moving": {"enabled": False}}}
    mjd = 61386.25 + (np.arange(T) - n_carry) * TINT / 86400.0           # 2026-12-12T06:00
    return dict(cfg=cfg, job={}, stamp="2026-12-12T06:00:00", key="2026-12-12T060000", outdir=str(tmp_path),
                cube=cube, n_carry=n_carry, mjd=mjd, header=_hdr(cube.shape[1]),
                plane_src=[("prev", 13 + i) if i < n_carry else ("this", i - n_carry) for i in range(T)],
                ms={"this": None, "prev": None}, fluxscale=0.46, psf_fits=None, injection=inj, i_cubes=None)


def test_vproducts_run_two_signs_and_bundle_format(tmp_path, no_nvss):
    """A +V and a -V transient: one event each with the right sign / position, |S/N| as snr, the feeder's fields."""
    n, n_carry, T = 200, 11, 35
    rng = np.random.default_rng(5)
    cube = rng.normal(0, 1e-3, (T, n, n)).astype(np.float32)
    (xp, yp), (xm, ym) = (140, 60), (50, 150)
    for i in range(16, 19):
        cube[i] += _blob(n, xp, yp, 0.015)
    for i in range(20, 22):
        cube[i] -= _blob(n, xm, ym, 0.015)
    ctx = _vctx(tmp_path, cube, n_carry)
    geom = DT.Geometry(ctx["header"], ctx["mjd"], n_carry)
    rap, decp = geom.pix2world(xp, yp); ram, decm = geom.pix2world(xm, ym)
    calls = []
    ctx["i_cubes"] = lambda: calls.append(1)                     # lazy loader -> None (no I cube)
    res = vproducts.run(ctx)
    evs = json.load(open(tmp_path / "events.json"))
    assert res["n_events"] == len(evs) == 2 and res["n_events_plus"] == 1 and res["n_events_minus"] == 1
    assert calls == [1]
    by = {e["sign"]: e for e in evs}
    assert G.ang_sep_deg(by[1]["ra"], by[1]["dec"], rap, decp) * 60 < 0.5
    assert G.ang_sep_deg(by[-1]["ra"], by[-1]["dec"], ram, decm) * 60 < 0.5
    for e in evs:
        assert e["stokes"] == "V" and e["snr"] > 7 and e["stamp"] == "2026-12-12T06:00:00"
        assert e["event_id"].startswith("2026-12-12T060000_V_") and e["name"].startswith("SV261212_")
        assert all(w in (12.9, 25.8, 51.5, 103.1) for w in e["windows_fired"])
        assert e["v_true_mjy"] * e["sign"] > 0 and e["i_true_mjy"] is None
        for k in ("utc_peak", "utc_start", "utc_end", "vetoes", "injection", "files"):
            assert k in e
        for k in ("panels", "lc"):
            assert e["files"][k] and "/" not in e["files"][k] and os.path.exists(tmp_path / e["files"][k])
    assert set(res["sigma_mjy"]) == {"1", "2", "4", "8"}
    assert by[-1]["duration_s"] == pytest.approx(2 * TINT, abs=0.5)


def test_resolve_steps_orientation():
    """A step image detection takes the sign of its bright-window contrast."""
    lc = np.zeros(30); lc[12:16] = -5.0
    assert vproducts.bright_contrast(lc, 12, 4) < 0
    lc2 = np.zeros(30); lc2[12:16] = 5.0
    assert vproducts.bright_contrast(lc2, 12, 4) > 0


def test_match_injection_signed():
    ev = dict(ra=10.0, dec=16.0, _members=[dict(t=3, w=2)], _a0=3, _b0=5)
    e1, e2, e3 = dict(ev, sign=1, snr=9.0), dict(ev, sign=-1, snr=12.0), dict(ev, sign=-1, snr=8.0, ra=11.0)
    inj = dict(ra=10.0, dec=16.0, t0=3, nint=2, sign=-1)
    rec, k = vproducts.match_injection_signed([e1, e2, e3], inj, 0)
    assert rec and k == 1 and e2["injection"] and not e1["injection"] and not e3["injection"]
    rec, k = vproducts.match_injection_signed([e1], inj, 0)                  # the other sign never recovers it
    assert not rec and k is None and not e1["injection"]
    assert vproducts.unsigned_hit([e1, e3], inj, 0) == [0]


def test_sign_twins():
    """The opposite-sign sym twin beside a transient is flagged; a comparable opposite-sign event is not."""
    main = dict(sign=1, snr=18.0, ra=10.0, dec=16.0, _a0=16, _b0=19)
    twin = dict(sign=-1, snr=9.0, ra=10.01, dec=16.0, _a0=19, _b0=21)
    far = dict(sign=-1, snr=9.0, ra=11.0, dec=16.0, _a0=19, _b0=21)
    strong = dict(sign=-1, snr=15.0, ra=10.0, dec=16.0, _a0=20, _b0=22)
    assert vproducts.sign_twins([main, twin, far], 3.0, 0.7, 16) == {1: 0}
    assert vproducts.sign_twins([main, strong], 3.0, 0.7, 16) == {}
    late = dict(twin, _a0=40, _b0=42)
    assert vproducts.sign_twins([main, late], 3.0, 0.7, 16) == {}


def test_v_extra_reasons():
    """elongated / weak_in_vis (user decision 2026-12-12); None thresholds disable; not double-counted with not_in_vis."""
    vrej = vproducts.vcfg({})["reject"]
    assert vrej == dict(elongation_max=2.5, weak_in_vis_snr_max=3.0)
    ok = dict(_elongation=1.4, checks=dict(tested=True, reasons=[], vis_snr=8.0))
    assert vproducts.v_extra_reasons(ok, vrej) == []
    spoke = dict(_elongation=3.4, checks=dict(tested=True, reasons=[], vis_snr=8.0))
    assert vproducts.v_extra_reasons(spoke, vrej) == ["elongated"]
    faint = dict(_elongation=1.8, checks=dict(tested=True, reasons=[], vis_snr=2.1))
    assert vproducts.v_extra_reasons(faint, vrej) == ["weak_in_vis"]
    niv = dict(_elongation=None, checks=dict(tested=True, reasons=["not_in_vis"], vis_snr=0.5))
    assert vproducts.v_extra_reasons(niv, vrej) == []
    untested = dict(_elongation=None, checks=dict(tested=False, reasons=[]))     # no spectra -> never rejects
    assert vproducts.v_extra_reasons(untested, vrej) == []
    off = vproducts.vcfg({"stokes_v": {"reject": {"elongation_max": None, "weak_in_vis_snr_max": None}}})["reject"]
    assert vproducts.v_extra_reasons(dict(spoke, checks=faint["checks"]), off) == []


def test_event_elongation_blob_vs_spoke():
    """A PSF-like blob is ~1; a sidelobe-like stripe through the peak is >> 2.5."""
    n, T = 64, 6
    cube = np.zeros((T, n, n), np.float32)
    yy, xx = np.mgrid[:n, :n]
    cube[2] += np.exp(-((xx - 30) ** 2 + (yy - 30) ** 2) / (2 * 1.5 ** 2))
    stripe = np.exp(-((xx - 30) - 0.5 * (yy - 30)) ** 2 / (2 * 1.2 ** 2)) * np.exp(-((yy - 30) / 7.0) ** 2)
    cube[4] += stripe
    e = dict(_y=30, _x=30, _w=1, _stat="sym", _t=2)
    assert G.event_elongation(e, cube, None) < 1.3
    assert G.event_elongation(dict(e, _t=4), cube, None) > 2.5


# ----------------------------------------------------------------------------------------------- V injections
def test_v_injection_deterministic_fraction(monkeypatch):
    monkeypatch.setattr(msprep, "meridian_j2000", lambda dec, mjd: (np.radians(30.0), dec))
    cfg = {"stokes_v": {"injection": dict(enabled=True, every_n_chunks=12, s_true_mjy=[20, 100], nint=[1, 2, 4, 8],
                                          r_max_deg=2.5)}}
    stamps = [f"2026-12-12T{h:02d}:{m:02d}:00" for h in range(24) for m in range(0, 60, 5)]
    a = [vworker.v_injection_for(cfg, s, 16.27) for s in stamps]
    b = [vworker.v_injection_for(cfg, s, 16.27) for s in stamps]
    assert a == b
    sel = [x for x in a if x]
    assert 0.03 < len(sel) / len(stamps) < 0.16
    for x in sel:
        assert x["sign"] in (1, -1) and 20 <= x["s_true_mjy"] <= 100 and x["nint"] in (1, 2, 4, 8)
        assert 0 <= x["t0"] <= 24 - x["nint"] and x["r_deg"] <= 2.5 and x["stokes"] == "V"
    assert vworker.v_injection_for({"stokes_v": {}}, stamps[0], 16.27) is None


# ----------------------------------------------------------------------------------------------- supervisor
@pytest.fixture
def h20(tmp_path, monkeypatch):
    parent = tmp_path / "slowtrans"
    for s in worker.SAFE_SUBDIRS + ("state",):
        (parent / s).mkdir(parents=True)
    monkeypatch.setattr(worker, "SAFE_PARENT", str(parent))
    cfg = {"h20": {s: str(parent / s) for s in worker.SAFE_SUBDIRS + ("state",)},
           "retention": {"h20_raw_hours": 2, "h20_cube_hours": 48, "h20_bundle_days": 7},
           "stokes_v": {"xpol_dir": str(parent / "xpol")}, "_hash": "test"}
    return parent, cfg


def _job(parent, key, files=("2026-12-12T06:00:00_sb00.hdf5", "2026-12-12T06:00:00_sb01.hdf5")):
    inc = parent / "incoming" / key; inc.mkdir(parents=True, exist_ok=True)
    for f in files:
        (inc / f).write_text("x")
    j = dict(key=key, stamp=key[:13] + ":" + key[13:15] + ":" + key[15:], files=list(files), stokes="V",
             queued_utc="2026-12-12T06:06:00", template_sig="t")
    (inc / "job.json").write_text(json.dumps(dict(j, stokes=None)))
    (inc / "job_v.json").write_text(json.dumps(j))
    return inc


def test_claim_links_inputs_and_never_touches_the_i_job(h20):
    parent, cfg = h20
    key = "2026-12-12T060000"
    inc = _job(parent, key)
    q = vworker.queued_vjobs(cfg)
    assert [x[0] for x in q] == [key]
    c = vworker.claim_v(cfg, key, q[0][1], "1")
    assert c == os.path.join(cfg["h20"]["work"], key + "_V", "claim.json")
    assert (inc / f"job_v.claimed.{vworker.HOST}.{os.getpid()}").exists() and not (inc / "job_v.json").exists()
    assert (inc / "job.json").exists()                                         # the I job is untouched
    raw = parent / "work" / (key + "_V") / "raw"
    assert sorted(os.listdir(raw)) == sorted(json.load(open(c))["files"])
    assert os.stat(raw / "2026-12-12T06:00:00_sb00.hdf5").st_ino == os.stat(inc / "2026-12-12T06:00:00_sb00.hdf5").st_ino
    assert vworker.claim_v(cfg, key, q[0][1], "2") is None                    # already claimed
    assert vworker.queued_vjobs(cfg) == []
    # the I retention deletes incoming/<key>: the V inputs survive as hard links
    import shutil
    shutil.rmtree(inc)
    assert vworker.i_files_of(cfg, key, json.load(open(c)))[0].startswith(str(raw))


def test_recover_stale_requeues_to_incoming_or_work(h20, monkeypatch):
    parent, cfg = h20
    monkeypatch.setattr(vworker, "_pid_is_vworker", lambda pid: False)       # the old supervisor is gone
    k1, k2 = "2026-12-12T060000", "2026-12-12T060510"
    for k in (k1, k2):
        _job(parent, k)
        vworker.claim_v(cfg, k, str(parent / "incoming" / k / "job_v.json"), "1")
    import shutil
    shutil.rmtree(parent / "incoming" / k2)                                     # I retention already ran
    monkeypatch.setattr(os, "getpid", lambda: 999999)                           # a new supervisor
    vworker.recover_stale(cfg, lambda m: None)
    assert (parent / "incoming" / k1 / "job_v.json").exists()
    assert json.load(open(parent / "incoming" / k1 / "job_v.json"))["attempts"] == 1
    assert (parent / "work" / (k2 + "_V") / "job_v.json").exists()
    assert not glob_any(parent / "incoming" / k1, "job_v.claimed.*")
    q = vworker.queued_vjobs(cfg)
    assert [x[0] for x in q] == [k1, k2]


def glob_any(d, pat):
    import glob
    return glob.glob(os.path.join(str(d), pat))


def test_write_result_bundle_done_last(h20):
    parent, cfg = h20
    job = dict(key="2026-12-12T060000", stamp="2026-12-12T06:00:00", files=["a", "b"], bcal="x", template_sig="t")
    c = vworker.base_chunk(cfg, job, "h/v1", "no_xpol", "3 cross-hand files")
    vworker.write_result(cfg, c)
    od = parent / "out" / "2026-12-12" / "2026-12-12T060000_V"
    js = json.load(open(od / "chunk.json"))
    assert js["stamp"] == "2026-12-12T06:00:00" and js["stokes"] == "V" and js["status"] == "no_xpol"
    assert js["xyphase_applied"] is False and json.load(open(od / "events.json")) == []
    assert os.path.getmtime(od / "DONE") >= os.path.getmtime(od / "chunk.json")
    assert vworker.vdone_path(cfg, "2026-12-12T060000") == str(od / "DONE")


def test_v_retention_only_touches_v_paths(h20, monkeypatch):
    parent, cfg = h20
    monkeypatch.setattr(vworker, "_pid_is_vworker", lambda pid: False)
    old = time.time() - 9 * 86400
    k = "2026-12-03T060000"
    paths = {}
    for name, p in dict(i_work=parent / "work" / k, v_work=parent / "work" / (k + "_V"),
                        i_out=parent / "out" / k[:10] / k, v_out=parent / "out" / k[:10] / (k + "_V")).items():
        p.mkdir(parents=True); (p / "DONE").write_text(""); os.utime(p / "DONE", (old, old)); paths[name] = p
    for f in (k + ".npy", k + ".json", k + "_V.npy", k + "_V.json"):
        (parent / "cubes" / f).write_text("x"); os.utime(parent / "cubes" / f, (old, old))
    n = vworker.retention(cfg, lambda m: None)
    assert n == dict(work=1, cubes=2, bundles=1)
    assert paths["i_work"].exists() and paths["i_out"].exists()
    assert not paths["v_work"].exists() and not paths["v_out"].exists()
    assert (parent / "cubes" / (k + ".npy")).exists() and not (parent / "cubes" / (k + "_V.npy")).exists()
    # the I worker's retention never matches the V names
    assert not worker.KEY_RE.match(k + "_V") and vworker.KEYV_RE.match(k + "_V")


def test_moving_support_uses_i_events(tmp_path):
    """The V moving test's support: previous V bundle + (stokes_v.moving_use_i) the I events callable; a failing
    callable never fails the chunk."""
    sv = vproducts.vcfg({})
    assert sv["moving_use_i"] is True and sv["i_bundle_wait_s"] == 600
    pv = tmp_path / "prevV"; pv.mkdir()
    json.dump([dict(utc_peak="2026-12-12T17:50:00", ra=1.0, dec=2.0, snr=7.5)], open(pv / "events.json", "w"))
    ie = [dict(t_s=1.0, ra=3.0, dec=4.0, snr=9.0)]
    mv = dict(use_prev_chunk=True)
    out = vproducts.moving_support(dict(prev_outdir=str(pv), i_events=lambda: ie), mv, sv)
    assert len(out) == 2 and out[1] == ie[0]
    assert len(vproducts.moving_support(dict(prev_outdir=str(pv), i_events=lambda: ie), mv, dict(sv, moving_use_i=False))) == 1

    def boom():
        raise OSError("no I bundle")
    assert len(vproducts.moving_support(dict(prev_outdir=str(pv), i_events=boom), mv, sv)) == 1
    assert vproducts.moving_support(dict(prev_outdir=None, i_events=None), dict(use_prev_chunk=False), sv) == []
