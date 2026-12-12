"""dsart.slowtrans.xyphase_solve on synthetic visibilities (pure numpy + h5py; no casatools, no catalogue).

The simulator builds MS-convention correlations V_ij = J_i B J_j^H (J = diag(g_x, g_y) [[1, d_x], [d_y, 1]]) for
point sources (I, Q, U, V) with antenna gains whose refant has the X-Y phase phi(nu) = phi0 + 2 pi nu tau, D-terms
that are real ("U-like" leakage) or imaginary ("V-like"), and noise. The "bcal" handed to the solver is the true
gains times an arbitrary per-pol phase (what a parallel-hand bandpass solution knows)."""
import math

import h5py
import numpy as np
import pytest

from dsart.slowtrans import xyphase as xp
from dsart.slowtrans import xyphase_solve as xs

C = 299792458.0
FREQ = xs.grid_freq()
PHI0, TAU = 0.9, 4.2e-9


def _quiet(*a, **k):
    pass


def phi_true(f, phi0=PHI0, tau=TAU):
    return phi0 + 2 * np.pi * np.asarray(f) * tau


def make_instrument(seed=0, nant=20, freq=FREQ, dterm="U", d_amp=0.01, phi0=PHI0, tau=TAU, refant=3):
    rng = np.random.default_rng(seed)
    nf = freq.size
    amp = rng.uniform(0.6, 1.4, (nant, 2))
    th = rng.uniform(-np.pi, np.pi, (nant, 2))
    tp = rng.uniform(-20e-9, 20e-9, (nant, 2))
    g = amp[:, None, :] * np.exp(1j * (th[:, None, :] + 2 * np.pi * freq[None, :, None] * tp[:, None, :]))
    g[refant, :, 1] = np.abs(g[refant, :, 1]) * np.exp(1j * (np.angle(g[refant, :, 0]) - phi_true(freq, phi0, tau)))
    if dterm == "U":          # real D-terms (dipole orientation / non-orthogonality): I leaks into U
        dx = d_amp * (1 + 0.3 * rng.standard_normal(nant)) + 0.1j * d_amp * rng.standard_normal(nant)
        dy = d_amp * (1 + 0.3 * rng.standard_normal(nant)) + 0.1j * d_amp * rng.standard_normal(nant)
    elif dterm == "V":        # imaginary, opposite (ellipticity): I leaks into V
        dx = 1j * d_amp * (1 + 0.3 * rng.standard_normal(nant)) + 0.1 * d_amp * rng.standard_normal(nant)
        dy = -1j * d_amp * (1 + 0.3 * rng.standard_normal(nant)) + 0.1 * d_amp * rng.standard_normal(nant)
    else:
        dx = dy = np.zeros(nant)
    J = np.zeros((nant, nf, 2, 2), complex)
    J[..., 0, 0] = g[..., 0]
    J[..., 0, 1] = g[..., 0] * dx[:, None]
    J[..., 1, 0] = g[..., 1] * dy[:, None]
    J[..., 1, 1] = g[..., 1]
    gam = rng.uniform(-np.pi, np.pi, 2)[None, :] + 2 * np.pi * freq[:, None] * rng.uniform(-5e-9, 5e-9, 2)[None, :]
    Gb = (g * np.exp(-1j * gam)[None]).astype(np.complex64)     # parallel-hand bcal: arbitrary per-pol phase
    a1, a2 = np.triu_indices(nant, 1)
    pos = rng.uniform(-600, 600, (nant, 2))
    return dict(J=J, Gb=Gb, GF=np.zeros(Gb.shape, bool), a1=a1, a2=a2, pos=pos, refant=refant, freq=freq,
                nant=nant, dx=dx, dy=dy)


def observe(inst, sources, nt=6, noise=1.0, seed=1, freq=None):
    """sources: list of (l, m, I, Q, U, V). Returns MS-convention xx, yy, xy, yx (nt, nbl, nf), dw, uvlen."""
    rng = np.random.default_rng(seed)
    freq = inst["freq"] if freq is None else freq
    a1, a2, J = inst["a1"], inst["a2"], inst["J"]
    bl = inst["pos"][a2] - inst["pos"][a1]
    ang = 0.004 * np.arange(nt)
    u = bl[None, :, 0] * np.cos(ang)[:, None] + bl[None, :, 1] * np.sin(ang)[:, None]
    v = -bl[None, :, 0] * np.sin(ang)[:, None] + bl[None, :, 1] * np.cos(ang)[:, None]
    nbl, nf = a1.size, freq.size
    M = np.zeros((nt, nbl, nf, 2, 2), complex)
    dws = []
    for (l, m, I, Q, U, V) in sources:
        B = np.array([[I + Q, U + 1j * V], [U - 1j * V, I - Q]])
        K = J[a1] @ B @ np.conj(np.swapaxes(J[a2], -1, -2))       # (nbl, nf, 2, 2)
        dw = u * l + v * m
        dws.append(dw)
        M += np.exp(-2j * np.pi * dw[..., None] * freq / C)[..., None, None] * K[None]
    M += noise * (rng.standard_normal(M.shape) + 1j * rng.standard_normal(M.shape))
    M = M.astype(np.complex64)
    return dict(xx=M[..., 0, 0], xy=M[..., 0, 1], yx=M[..., 1, 0], yy=M[..., 1, 1], dw=np.array(dws),
                uvlen=np.hypot(bl[:, 0], bl[:, 1]), flag=np.zeros((nt, nbl, nf), bool))


FIELD = [(0.010, -0.004, 3.0, 0, 0, 0), (-0.020, 0.012, 2.0, 0, 0, 0), (0.025, 0.018, 1.5, 0, 0, 0),
         (-0.008, -0.026, 1.2, 0, 0, 0), (0.030, -0.020, 1.0, 0, 0, 0), (-0.033, -0.005, 0.8, 0, 0, 0)]


def _srcdicts(srcs, prefix="S"):
    return [dict(name=f"{prefix}{k}", ra_deg=0.0, dec_deg=0.0, nvss_mjy=1e3 * s[2], pb=1.0, app_jy=s[2], r_deg=0.0)
            for k, s in enumerate(srcs)]


def measure_sim(inst, obs, srcs, kind="field"):
    b = xs.measure_block(obs["xx"], obs["yy"], obs["xy"], obs["yx"], obs["flag"], inst["a1"], inst["a2"],
                         inst["freq"], obs["dw"], obs["uvlen"], inst["Gb"], inst["GF"], inst["refant"], minuv_m=0.0)
    return xs.measurement_from_block(b, inst["freq"], inst["refant"], _srcdicts(srcs), kind=kind)


def dphase_deg(a, b, period=np.pi):
    """|a - b| folded into [0, period/2] (deg)."""
    return abs(math.degrees((a - b + period / 2) % period - period / 2))


# ---------------------------------------------------------------------------------------------------------------
def test_closed_form_matches_brute_force():
    rng = np.random.default_rng(5)
    P = rng.normal(size=7) + 1j * rng.normal(size=7)
    w = rng.uniform(0.5, 2.0, 7)
    z, T = np.sum(w * P ** 2), np.sum(w * np.abs(P) ** 2)
    phi_min, ratio = xs.vpower_min(z, T)
    ph = np.linspace(0, np.pi, 20001)
    pw = np.array([np.sum(w * xp.v_of_phi(P.imag, P.real, p) ** 2) for p in ph])
    assert dphase_deg(ph[np.argmin(pw)], phi_min) < 0.02
    assert ratio == pytest.approx(pw.min() / pw.max(), rel=1e-6)


def test_field_u_like_leakage_recovers_tau_and_phi0():
    """Real D-terms (+ true linear pol on two sources, which is 'U' at the correct phi as well) -> phi_true."""
    inst = make_instrument(seed=1, dterm="U")
    srcs = list(FIELD)
    srcs[1] = (*srcs[1][:3], 0.05, 0.06, 0)
    srcs[4] = (*srcs[4][:3], -0.03, 0.04, 0)
    m = measure_sim(inst, observe(inst, srcs, noise=1.0, seed=2), srcs)
    mc = m["mapping_check"]
    assert mc["z_expected"] > 10 and mc["z_swapped"] < 4 and xs._pick_mapping(mc) == "expected"
    tab, diag = xs.solve([m], log=_quiet)
    f = tab["fit"]
    assert abs(f["tau_ns"] - TAU * 1e9) < 0.3
    assert dphase_deg(f["phi_ref_rad"], phi_true(xs.NU_REF_HZ)) < 4.0
    assert dphase_deg(f["phi0_rad"], PHI0) < 30.0          # phi0 is the extrapolation to nu = 0 (tau error x 2 pi nu)
    ph = np.asarray(tab["phi_rad"])
    assert np.median([dphase_deg(a, b) for a, b in zip(ph, phi_true(FREQ))]) < 4.0
    assert f["tau_err_ns"] is not None and f["tau_err_ns"] < 0.3
    assert f["vpower_ratio_total_debiased"] < 0.2       # the field agrees on one leakage direction
    assert f["reliable"]


def test_no_leakage_is_flagged_unreliable():
    inst = make_instrument(seed=51, dterm="none")
    m = measure_sim(inst, observe(inst, FIELD, noise=1.0, seed=52), FIELD)
    tab, _ = xs.solve([m], log=_quiet)
    assert not tab["fit"]["reliable"] and tab["fit"]["snr_total"] < xs.MIN_SNR_TOTAL
    assert xs._pick_mapping(m["mapping_check"]) is None


def test_field_v_like_leakage_gives_phi_plus_90():
    inst = make_instrument(seed=3, dterm="V")
    m = measure_sim(inst, observe(inst, FIELD, noise=1.0, seed=4), FIELD)
    tab, _ = xs.solve([m], log=_quiet)
    f = tab["fit"]
    assert abs(f["tau_ns"] - TAU * 1e9) < 0.3              # the delay is right either way
    assert dphase_deg(f["phi_ref_rad"], phi_true(xs.NU_REF_HZ) + np.pi / 2) < 4.0
    assert dphase_deg(f["phi_ref_rad"], phi_true(xs.NU_REF_HZ)) > 80.0


def _cal_obs(inst, seed):
    src = [(0.0005, 0.0010, 8.0, 0.5, 0.30, 0.0)]                  # 3C138-like: I 8 Jy, instrumental U 3.8 %
    o = observe(inst, src, noise=1.0, seed=seed)
    b = xs.measure_block(o["xx"], o["yy"], o["xy"], o["yx"], o["flag"], inst["a1"], inst["a2"], inst["freq"],
                         o["dw"], o["uvlen"], inst["Gb"], inst["GF"], inst["refant"], minuv_m=0.0)
    s = [dict(name="3C138", ra_deg=80.29, dec_deg=16.64, nvss_mjy=None, pb=1.0, app_jy=None, r_deg=0.0)]
    return xs.measurement_from_block(b, inst["freq"], inst["refant"], s, kind="calibrator")


@pytest.mark.parametrize("dterm,verdict", [("V", "shift_90"), ("U", "confirmed")])
def test_calibrator_picks_the_branch(dterm, verdict):
    inst = make_instrument(seed=7, dterm=dterm, d_amp=0.01)
    tab, _ = xs.solve([measure_sim(inst, observe(inst, FIELD, noise=1.0, seed=8), FIELD)], log=_quiet)
    chk = xs.calibrator_check(_cal_obs(inst, 9), tab)
    assert chk["verdict"] == verdict
    t2 = xs.apply_branch(tab, chk)
    assert t2["branch"]["resolved"]
    assert dphase_deg(t2["fit"]["phi_ref_rad"], phi_true(xs.NU_REF_HZ)) < 5.0
    assert np.median([dphase_deg(a, b) for a, b in zip(t2["phi_rad"], phi_true(FREQ))]) < 5.0
    # at the final phi, 3C138's polarised flux is in U and V ~ 0
    c = xs.calibrator_check(_cal_obs(inst, 10), t2)["corrected"]
    assert abs(c["V_over_I"]) < 0.005 and abs(c["U_over_I"]) > 0.03


def test_combine_two_chunks_and_table_roundtrip(tmp_path):
    inst = make_instrument(seed=11, dterm="U")
    m1 = measure_sim(inst, observe(inst, FIELD[:3], noise=1.0, seed=12), FIELD[:3])
    m2 = measure_sim(inst, observe(inst, FIELD[3:], noise=1.0, seed=13), FIELD[3:])
    p1, p2 = xs.save_meas(str(tmp_path / "a.meas.npz"), m1), xs.save_meas(str(tmp_path / "b.meas.npz"), m2)
    l1 = xs.load_meas(p1)
    assert np.allclose(l1["SU"], m1["SU"], equal_nan=True) and l1["refant"] == m1["refant"]
    tab, _ = xs.solve([xs.load_meas(p1), xs.load_meas(p2)], log=_quiet)
    assert abs(tab["fit"]["tau_ns"] - TAU * 1e9) < 0.3
    assert dphase_deg(tab["fit"]["phi_ref_rad"], phi_true(xs.NU_REF_HZ)) < 4.0
    assert tab["fit"]["n_sources"] == 6
    out = xs.write_table(str(tmp_path / "xyphase_test_refant4.json"), tab)
    t = xp.load_table(out)
    assert t["refant"] == inst["refant"] and t["refant_name"] == str(inst["refant"] + 1)
    assert np.allclose(xp.phi_on_grid(t, FREQ), tab["phi_rad"])
    assert len(t["groups"]) == t["fit"]["n_groups"] and "ratio_debiased" in t["groups"][0]
    # the CLI combine mode on the same files (+ the plot)
    png = str(tmp_path / "d.png")
    assert xs.main(["--combine", p1, p2, "--out", str(tmp_path / "c.json"), "--png", png]) == 0
    assert (tmp_path / "c.json").exists() and (tmp_path / "d.png").stat().st_size > 1000


def test_rfi_channels_are_clipped():
    inst = make_instrument(seed=21, dterm="U")
    obs = observe(inst, FIELD, noise=1.0, seed=22)
    rfi = (FREQ > 1.420e9) & (FREQ < 1.4225e9)
    rng = np.random.default_rng(23)
    for k in ("xy", "yx"):
        obs[k][:, :, rfi] += (8.0 * (rng.standard_normal(obs[k][:, :, rfi].shape)
                                     + 1j * rng.standard_normal(obs[k][:, :, rfi].shape))).astype(np.complex64)
    m = measure_sim(inst, obs, FIELD)
    assert not m["chan_ok"][rfi].any()
    gps = (FREQ > 1.375e9) & (FREQ < 1.388e9)
    assert not m["chan_ok"][gps].any()
    tab, _ = xs.solve([m], log=_quiet)
    assert abs(tab["fit"]["tau_ns"] - TAU * 1e9) < 0.3
    assert dphase_deg(tab["fit"]["phi_ref_rad"], phi_true(xs.NU_REF_HZ)) < 4.0


def test_mapping_check_detects_reversed_cross_hand_labels():
    inst = make_instrument(seed=31, dterm="U")
    obs = observe(inst, FIELD, noise=1.0, seed=32)
    obs["xy"], obs["yx"] = obs["yx"].copy(), obs["xy"].copy()      # as if the file labels were reversed
    m = measure_sim(inst, obs, FIELD)
    assert xs._pick_mapping(m["mapping_check"]) == "swapped"


# ---------------------------------------------------------------------------------------------------- file path
def _write_uvh5(path, vis2, flag2, a1, a2, mjd, freq, pols, pt_dec, antpos_rel):
    nt, nbl, nf, _ = vis2.shape
    with h5py.File(path, "w") as h:
        H = h.create_group("Header")
        H["Nbls"] = nbl
        H["Ntimes"] = nt
        H["ant_1_array"] = np.tile(a1, nt)
        H["ant_2_array"] = np.tile(a2, nt)
        H["time_array"] = np.repeat(np.asarray(mjd) + 2400000.5, nbl)
        H["polarization_array"] = np.array(pols)
        H["freq_array"] = freq[None, :]
        H["latitude"], H["longitude"], H["altitude"] = 37.2334051, -118.283, 1188.0519
        H["antenna_positions"] = antpos_rel
        H.create_group("extra_keywords")["phase_center_dec"] = pt_dec
        D = h.create_group("Data")
        D["visdata"] = vis2.reshape(nt * nbl, 1, nf, 2)
        D["flags"] = flag2.reshape(nt * nbl, 1, nf, 2)


def test_files_read_with_conj_and_swap_and_time_matching(tmp_path):
    """Production + cross-hand uvh5 (file convention, slow_corr_kernel definitions; the cross-hand file starts one
    integration later) -> measure_chunk == measure_block on the MS-convention arrays with integration 0 flagged."""
    nt = 5
    inst = make_instrument(seed=41, dterm="U", nant=12)
    srcs = FIELD[:3]
    obs = observe(inst, srcs, nt=nt + 1, noise=0.5, seed=42)
    mjd = 61386.3 + np.arange(nt + 1) * 12.885 / 86400.0
    antrel = np.c_[inst["pos"], np.zeros(inst["nant"])]
    files, xfiles = [], []
    for sb, sl in ((3, slice(48 * 12, 48 * 13)), (7, slice(48 * 8, 48 * 9))):      # two sub-bands, 48 channels
        fr = FREQ[sl][::-1]                                                        # descending, as the corr writes
        pick = lambda a: a[..., sl][..., ::-1]                                     # noqa: E731
        par = np.stack([np.conj(pick(obs["xx"])), np.conj(pick(obs["yy"]))], -1)  # file XX = conj(MS XX)
        crs = np.stack([np.conj(pick(obs["yx"])), np.conj(pick(obs["xy"]))], -1)  # file "XY" = conj(MS YX)
        fl = np.zeros(par.shape, bool)
        f = tmp_path / f"2026-12-12T07:40:0{sb % 10}_sb{sb:02d}.hdf5"
        x = tmp_path / f"2026-12-12T07:40:1{sb % 10}_sb{sb:02d}_xy.hdf5"
        _write_uvh5(f, par[:nt], fl[:nt], inst["a1"], inst["a2"], mjd[:nt], fr, [-5, -6], 0.2836, antrel)
        _write_uvh5(x, crs[1:], fl[1:], inst["a1"], inst["a2"], mjd[1:] + 0.6 / 86400, fr, [-7, -8], 0.2836, antrel)
        files.append(str(f))
        xfiles.append(str(x))

    def geo(antpos, a1, a2, mjd_, pt_dec, ra, dec):
        assert len(mjd_) == nt
        return obs["dw"][:, :nt], obs["uvlen"]

    m = xs.measure_chunk(files, xfiles, None, inst["refant"], sources=_srcdicts(srcs),
                         gains=(inst["Gb"], inst["GF"]), geometry_fn=geo, minuv_m=0.0, log=_quiet)
    assert m["n_matched"] == {3: nt - 1, 7: nt - 1}
    flag = np.zeros((nt, inst["a1"].size, FREQ.size), bool)
    flag[0] = True
    for c0 in (48 * 8, 48 * 12):                                   # per-baseline weights are per sub-band
        sl = slice(c0, c0 + 48)
        b = xs.measure_block(obs["xx"][:nt, :, sl], obs["yy"][:nt, :, sl], obs["xy"][:nt, :, sl],
                             obs["yx"][:nt, :, sl], flag[..., sl], inst["a1"], inst["a2"], FREQ[sl],
                             obs["dw"][:, :nt], obs["uvlen"], inst["Gb"][:, sl], inst["GF"][:, sl], inst["refant"],
                             minuv_m=0.0)
        for k in ("SI", "SU", "SV"):
            assert np.allclose(m[k][:, sl], b[k], rtol=1e-4, atol=1e-5), k
    assert np.isnan(m["SU"][:, :48]).all()                         # sub-bands not given stay empty
    assert m["mapping_check"]["z_expected"] > m["mapping_check"]["z_swapped"]


def test_refant_name_and_default():
    assert xs.refant_index(xs.DEFAULT_REFANT_NAME) == 27
    assert xs.grid_freq().size == 768 and xs.grid_freq()[0] == pytest.approx(1311.3869384765625e6)
