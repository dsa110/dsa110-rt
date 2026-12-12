"""Conventions of dsart.slowtrans.xyphase (pure numpy)."""
import numpy as np

from dsart.slowtrans import xyphase as xp


def _gains(rng, nant=6, nchan=5):
    return (rng.uniform(0.5, 2, (nant, nchan, 2)) * np.exp(1j * rng.uniform(-np.pi, np.pi, (nant, nchan, 2))))


def test_rereference_sets_refant_phase_zero_and_keeps_baseline_products():
    rng = np.random.default_rng(1)
    G = _gains(rng)
    Gr = xp.rereference(G, 2)
    assert np.allclose(np.angle(Gr[2]), 0, atol=1e-12)
    assert np.allclose(np.abs(Gr), np.abs(G))
    # parallel-hand baseline products are invariant under a per-pol common phase
    for p in (0, 1):
        assert np.allclose(Gr[0, :, p] * np.conj(Gr[3, :, p]), G[0, :, p] * np.conj(G[3, :, p]))


def test_xy_phase_recovers_true_stokes():
    """Simulate a polarised source through gains; re-referenced calibration + the true phi gives back I,Q,U,V."""
    rng = np.random.default_rng(2)
    nant, nchan = 7, 4
    G = _gains(rng, nant, nchan)
    I, Q, U, V = 2.0, 0.1, 0.3, -0.2
    XX, YY, XY, YX = I + Q, I - Q, U + 1j * V, U - 1j * V
    a1, a2 = np.triu_indices(nant, 1)
    raw = {}
    for name, val, pa, pb in (("xx", XX, 0, 0), ("yy", YY, 1, 1), ("xy", XY, 0, 1), ("yx", YX, 1, 0)):
        raw[name] = val * G[a1, :, pa] * np.conj(G[a2, :, pb])
    R = 3
    Gr = xp.rereference(G, R)
    phi_true = np.angle(G[R, :, 0]) - np.angle(G[R, :, 1])
    gxy, gyx = xp.cross_gain_divisors(Gr, a1, a2)
    xy, yx = xp.apply_xy_phase(raw["xy"] / gxy, raw["yx"] / gyx, phi_true)
    xx = raw["xx"] / (Gr[a1, :, 0] * np.conj(Gr[a2, :, 0]))
    yy = raw["yy"] / (Gr[a1, :, 1] * np.conj(Gr[a2, :, 1]))
    i, q, u, v = xp.stokes_linear(xx, xy, yx, yy)
    for got, want in ((i, I), (q, Q), (u, U), (v, V)):
        assert np.allclose(got, want)


def test_v_of_phi_matches_explicit_rotation():
    rng = np.random.default_rng(3)
    xy = rng.normal(size=10) + 1j * rng.normal(size=10)
    yx = rng.normal(size=10) + 1j * rng.normal(size=10)
    _, _, u0, v0 = xp.stokes_linear(0, xy, yx, 0)
    for phi in (0.0, 0.4, -1.3, np.pi / 2):
        a, b = xp.apply_xy_phase(xy, yx, phi)
        _, _, _, v = xp.stokes_linear(0, a, b, 0)
        assert np.allclose(v, xp.v_of_phi(v0, u0, phi))


def test_table_roundtrip_and_grid(tmp_path):
    f = np.linspace(1.31e9, 1.50e9, 16)
    phi = 0.5 + 2 * np.pi * f * 3e-9
    p = xp.save_table(str(tmp_path / "xyphase_test.json"), dict(refant=5, freq_hz=f, phi_rad=np.angle(np.exp(1j * phi))))
    tab = xp.load_table(str(tmp_path))
    assert tab["_path"] == p and tab["refant"] == 5
    g = xp.phi_on_grid(tab, f)
    assert np.allclose(np.exp(1j * g), np.exp(1j * phi))
    assert xp.load_table(str(tmp_path / "missing")) is None
