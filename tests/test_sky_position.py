"""C1 (l, m) -> ICRS for box and fan-beam annulus candidates (dsart.coinc.sky_position;
x2/fu-annulus item 5): exact inverse of psr.astrometry.radec_to_c1_lm out to the annulus
edge, the dashboard burst-page core and the Slack card on the same math, and the size of
the old small-angle error."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("astropy")

from dsart.coinc import sky_position as SP          # noqa: E402
from dsart.x2.psr import astrometry as A           # noqa: E402

MJD = 61379.21                                      # 2026-12-05
DSA_MONITOR = Path(__file__).resolve().parents[1] / "tools" / "dashboard" / "dsa_monitor"


def _sep_arcsec(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(np.deg2rad, (ra1, dec1, ra2, dec2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return np.rad2deg(np.arccos(np.clip(c, -1, 1))) * 3600.0


def _field(pdec, r_deg):
    """Sky positions on a ring of radius r_deg about the meridian at MJD (ICRS)."""
    lst = float(A.lst_apparent_deg(MJD))
    ang = np.deg2rad(np.arange(0, 360, 30))
    l = np.sin(np.deg2rad(r_deg)) * np.cos(ang)
    m = np.sin(np.deg2rad(r_deg)) * np.sin(ang)
    ra_app, dec_app = SP.sin_deproject(l, m, lst, pdec)
    return SP.apparent_to_icrs(ra_app, dec_app, MJD)


def test_instrument_inverse_is_exact():
    for d0 in (16.27, 71.63, -10.0):
        l = np.linspace(-0.05, 0.05, 11)[:, None]
        m = np.linspace(-0.05, 0.05, 11)[None, :]
        li, mi = A.sky_to_instrument_lm(l, m, d0)
        l2, m2 = SP.instrument_to_sky_lm(li, mi, d0)
        assert np.max(np.abs(l2 - l)) == 0.0 and np.max(np.abs(m2 - m)) < 1e-15


@pytest.mark.parametrize("pdec", [16.2734, 71.63])
@pytest.mark.parametrize("r_deg", [0.5, 1.6, 2.9])
@pytest.mark.parametrize("correct", [False, True])
def test_round_trip_with_the_forward_model(pdec, r_deg, correct):
    """radec -> C1 (l, m) [psr forward model] -> radec [this inverse] closes to < 0.05"
    at the box edge (1.6 deg) and the annulus edge (2.9 deg)."""
    ra, dec = _field(pdec, r_deg)
    l, m = A.radec_to_c1_lm(ra, dec, MJD, pdec, instrument=True, correct=correct)
    assert np.max(np.hypot(l, m)) > 0.9 * math.sin(math.radians(r_deg))
    ra2, dec2 = SP.c1_lm_to_icrs(l, m, MJD, pdec, instrument=True, correct=correct)
    assert np.max(_sep_arcsec(ra, dec, ra2, dec2)) < 0.05


def test_old_small_angle_recipe_error_size():
    """What the replaced recipe (dec0 + deg(m), LST + deg(l)/cos dec) got wrong at
    dec0 = +16.27: arcminutes at the box edge, ~10' at the annulus edge (the reason for
    item 5). Pinned so the docstrings' numbers stay true."""
    pdec = 16.2734
    lst = float(A.lst_apparent_deg(MJD))
    worst = {}
    for r_deg in (1.6, 2.9):
        ra, dec = _field(pdec, r_deg)
        l, m = A.radec_to_c1_lm(ra, dec, MJD, pdec, instrument=True, correct=False)
        dec_app = pdec + np.degrees(m)
        ra_app = lst + np.degrees(l) / np.cos(np.radians(dec_app))
        ra_o, dec_o = SP.apparent_to_icrs(ra_app, dec_app, MJD)
        worst[r_deg] = float(np.max(_sep_arcsec(ra, dec, ra_o, dec_o))) / 60.0
    assert 3.0 < worst[1.6] < 7.0, worst
    assert 8.0 < worst[2.9] < 16.0, worst


def _dashboard():
    sys.path.insert(0, str(DSA_MONITOR))
    try:
        import event_astrometry as ea
    finally:
        sys.path.pop(0)
    return ea


HELD = pytest.mark.skip(reason="call sites held for the user's decision (gridkern RESULTS 10.7): the "
                        "Slack card and the dashboard keep the small-angle recipe until approved")


@HELD
def test_dashboard_core_equals_sky_position():
    ea = _dashboard()
    l = np.array([0.0, 0.02, -0.035, 0.045, 0.0])
    m = np.array([0.0, -0.01, 0.035, -0.031, 0.05])
    pdec = np.array([16.2734, 16.2734, 16.2734, 71.63, 45.0])
    mjd = np.full(5, MJD)
    lst = np.asarray(A.lst_apparent_deg(mjd))
    ra_d, dec_d = ea._apparent_to_icrs(lst, l, m, pdec, mjd)
    ra_s, dec_s = SP.c1_lm_to_icrs(l, m, mjd, pdec)
    assert np.max(_sep_arcsec(ra_d, dec_d, ra_s, dec_s)) < 0.5      # OVRO lat 37.2334 vs same
    # and the scalar reference path agrees with the vector one
    ra1, dec1 = ea.compute_icrs_scalar(MJD, 0.045, -0.031, 71.63)
    assert _sep_arcsec(ra1, dec1, ra_d[3], dec_d[3]) < 1e-3


@HELD
def test_candidate_card_uses_the_exact_inverse():
    from dsart.services.candidate_card import _compute_position
    for l, m, pdec in ((0.045, -0.031, 16.2734), (-0.02, 0.048, 16.2734), (0.0, 0.0, 71.63)):
        pos = _compute_position(dict(t_peak_mjd=MJD, l_median=l, m_median=m,
                                     pointing_dec_deg=pdec))
        assert pos is not None
        ra, dec = SP.c1_lm_to_icrs(l, m, MJD, pdec)
        # the card's site latitude is dsart's 37.234 (vs 37.2334): < 1" here
        assert _sep_arcsec(pos.ra_deg, pos.dec_deg, float(ra), float(dec)) < 1.0
