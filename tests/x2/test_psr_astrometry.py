"""dsart.x2.psr.astrometry: C1 (l, m) convention + catalogue -> image prediction.

Pure-numpy parts always run; the astropy parts skip cleanly where astropy is
missing (search nodes). The B1933+16 numbers are real C2 detections (Level3
JSONs, 2026-11-27..12-03, pointing dec +16.2734) -- the same data the
correction constants were measured from (docs/x2/psrfold/P0.md section 1).
"""
from __future__ import annotations

import numpy as np
import pytest

from dsart.x2.psr import astrometry as A


# ---------------------------------------------------------------------------
# pixel convention (pure numpy)
# ---------------------------------------------------------------------------


def test_rowcol_matches_c1_rows_convention():
    """``c1_rows_for_cycle``: l from the image COLUMN, m from the ROW, both
    ``cell * centred_pix_offset(pix, N)``; ``lm_to_rowcol`` inverts it."""
    from dsart.cluster.features import centred_pix_offset

    N, cell = 256, A.CELL_RAD
    rng = np.random.default_rng(1)
    for _ in range(50):
        row, col = (int(x) for x in rng.integers(0, N, 2))
        l = cell * centred_pix_offset(float(col), N)
        m = cell * centred_pix_offset(float(row), N)
        r2, c2 = A.lm_to_rowcol(l, m, cell, N)
        assert r2 == pytest.approx(row, abs=1e-9)
        assert c2 == pytest.approx(col, abs=1e-9)
        l2, m2 = A.rowcol_to_lm(row, col, cell, N)
        assert (l2, m2) == (pytest.approx(l, abs=1e-15), pytest.approx(m, abs=1e-15))


def test_rowcol_vectorised_and_fractional():
    l = np.array([0.0, A.CELL_RAD * 1.25, -A.CELL_RAD * 3.5])
    m = np.array([0.0, -A.CELL_RAD * 0.5, A.CELL_RAD * 10.0])
    r, c = A.lm_to_rowcol(l, m)
    np.testing.assert_allclose(r, [128.0, 127.5, 138.0])
    np.testing.assert_allclose(c, [128.0, 129.25, 124.5])
    l2, m2 = A.rowcol_to_lm(r, c)
    np.testing.assert_allclose(l2, l, atol=1e-15)
    np.testing.assert_allclose(m2, m, atol=1e-15)


def test_c1_rows_for_cycle_roundtrip():
    """The production row builder and lm_to_rowcol agree (the tap's inverse)."""
    from types import SimpleNamespace

    from dsart.x2.search.service import c1_geometry, c1_rows_for_cycle

    geom = c1_geometry(1.0 / (256 * A.CELL_RAD), 256)
    assert geom["cell_l_rad"] == pytest.approx(A.CELL_RAD, rel=1e-12)
    c = SimpleNamespace(snr=10.0, l=131, m=174, dm=158.5, fine_global=39, fdm_local=3,
                        event_specnum=0, width_ext=8, filt="q8", flags=0)
    row = c1_rows_for_cycle([c], geom=geom)[0]
    r, cc = A.lm_to_rowcol(row.l_rad, row.m_rad, geom["cell_l_rad"], 256)
    assert (r, cc) == (pytest.approx(131.0), pytest.approx(174.0))


def test_sin_projection_axes():
    # at the phase centre
    l, m = A.sin_project(120.0, 30.0, 120.0, 30.0)
    assert abs(l) < 1e-15 and abs(m) < 1e-15
    # +l east = increasing RA; +m north
    l, m = A.sin_project(120.5, 30.0, 120.0, 30.0)
    assert l > 0
    l, m = A.sin_project(120.0, 30.5, 120.0, 30.0)
    assert m > 0 and abs(l) < 1e-15
    assert m == pytest.approx(np.sin(np.deg2rad(0.5)), rel=1e-12)


def test_instrument_frame_matches_dashboard_formula():
    l = np.linspace(-0.027, 0.027, 7)
    m = np.linspace(-0.01, 0.02, 7)
    g = np.deg2rad(A.OVRO_LAT_DEG - 16.27)
    l2, m2 = A.sky_to_instrument_lm(l, m, 16.27)
    np.testing.assert_allclose(l2, l)
    np.testing.assert_allclose(m2, m * np.cos(g) + np.sin(g) * (l * l + m * m) / 2)


def test_correction_constants_consistent():
    assert A.L_CORR_RAD == pytest.approx(A.L_CORR_PX * A.CELL_RAD)
    assert A.M_CORR_RAD == pytest.approx(A.M_CORR_PX * A.CELL_RAD)
    assert abs(A.L_CORR_PX) < 3 and abs(A.M_CORR_PX) < 3


# ---------------------------------------------------------------------------
# astropy parts
# ---------------------------------------------------------------------------

B1933_RA = (19 + 35 / 60 + 47.8259 / 3600) * 15.0
B1933_DEC = 16 + 16 / 60 + 39.986 / 3600
PDEC = 16.273406015527343
#: (event, t_peak_mjd, l_median, m_median) -- real C2 detections of B1933+16.
#: (event, t_peak_mjd, l_median / cell, m_median / cell) -- a real C2 detection
#: of B1933+16 (l_median 0.0100356432, m_median 0.0006544984695 rad).
B1933_DETS = [
    ("261127ofby", 61371.9584698098, 46.0, 3.0),
]


def _astropy():
    return pytest.importorskip("astropy")


def test_b1933_detection_reproduced():
    _astropy()
    ev, mjd, lpx, mpx = B1933_DETS[0]
    l, m = A.radec_to_c1_lm(B1933_RA, B1933_DEC, mjd, PDEC)
    assert l / A.CELL_RAD == pytest.approx(lpx, abs=1.0)
    assert m / A.CELL_RAD == pytest.approx(mpx, abs=1.0)
    # without the empirical correction the miss is ~1.2 px (l) and ~2.1 px (m)
    l0, m0 = A.radec_to_c1_lm(B1933_RA, B1933_DEC, mjd, PDEC, correct=False)
    assert (lpx - l0 / A.CELL_RAD) == pytest.approx(A.L_CORR_PX, abs=0.6)
    assert (mpx - m0 / A.CELL_RAD) == pytest.approx(A.M_CORR_PX, abs=0.6)


def test_vectorised_equals_scalar_and_track_direction():
    _astropy()
    mjd0 = 61378.9403                       # B1933+16 transit 2026-12-04 ~22:34 UTC
    mjd = mjd0 + np.arange(-6, 7) * 60.0 / 86400.0
    l, m = A.radec_to_c1_lm(B1933_RA, B1933_DEC, mjd, PDEC)
    for k in (0, 5, 12):
        ls, ms = A.radec_to_c1_lm(B1933_RA, B1933_DEC, float(mjd[k]), PDEC)
        assert float(ls) == pytest.approx(float(l[k]), abs=1e-12)
        assert float(ms) == pytest.approx(float(m[k]), abs=1e-12)
    # a source drifts west: l decreases with time at ~ cos(dec) * sidereal rate
    dl = np.diff(l) / 60.0
    rate = np.cos(np.deg2rad(B1933_DEC)) * 7.292115855e-5
    np.testing.assert_allclose(dl, -rate, rtol=0.02)
    # m stays within a pixel or two over +-6 min
    assert np.ptp(m) / A.CELL_RAD < 2.0


def test_transit_near_lcorr():
    """At apparent HA = 0 the model l is the correction constant alone."""
    _astropy()
    mjd = 61378.9375 + np.linspace(-0.01, 0.01, 2001)
    ha = A.hour_angle_deg(B1933_RA, B1933_DEC, mjd)
    l, _ = A.radec_to_c1_lm(B1933_RA, B1933_DEC, mjd, PDEC)
    assert ha[0] < 0 < ha[-1]
    l_transit = float(np.interp(0.0, ha, l))
    assert l_transit == pytest.approx(A.L_CORR_RAD, abs=0.05 * A.CELL_RAD)


def test_broadcast_many_sources():
    _astropy()
    ra = np.array([B1933_RA, 280.0, 300.0])
    dec = np.array([B1933_DEC, 16.0, 17.0])
    l, m = A.radec_to_c1_lm(ra[:, None], dec[:, None], 61378.9375 + np.zeros((1, 4)), PDEC)
    assert l.shape == (3, 4) and m.shape == (3, 4)
