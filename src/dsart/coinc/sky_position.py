"""C1 / C2 image-plane ``(l, m)`` -> ICRS ``(RA, Dec)``: the exact inverse of
:func:`dsart.x2.psr.astrometry.radec_to_c1_lm`.

C1 rows / C2 clusters carry ``l_rad = cell * (col - N/2)`` (+l east) and ``m_rad = cell *
(row - N/2)`` (+m north) -- for box AND fan-beam annulus candidates alike (annulus pixels
are the same linear pixel space, out to ~230 px = 2.9 deg). These are direction cosines
in the INSTRUMENT frame: the search grids raw (dE, dN) baselines, so a source at true SIN
``(l, m)`` about the drift-scan phase centre ``(LST, dec0)`` lands at::

    l_img = l,   m_img = m cos(lat - dec0) + sin(lat - dec0) (l^2 + m^2) / 2

(``sky_astrometry.sky_to_instrument_lm``; ``psr.astrometry`` step 4). The recipe the Slack
card and the dashboard burst pages used, ``dec = dec0 + deg(m)``, ``ra = LST + deg(l) /
cos(dec)``, ignores both the m compression (cos(lat - dec0) = 0.934 at dec0 = +16.3) and
the SIN curvature: at dec0 = +16.27 it is off by ~4' at the box edge (1.6 deg) and ~11'
at the annulus edge (2.9 deg) in Dec (tests/test_sky_position.py pins the numbers).

Here: (optional empirical correction) -> instrument -> true SIN (exact root of the
quadratic) -> exact SIN deprojection about ``(LST_apparent, dec0)`` (apparent, TETE) ->
ICRS. ``correct=True`` first subtracts the B1933+16-measured constant offset
(``psr.astrometry.L_CORR_RAD`` / ``M_CORR_RAD``: -1.22 / -2.15 px, i.e. 55" / 97") that
``radec_to_c1_lm(correct=True)`` adds; it is OFF by default (a measured, pointing- and
calibration-dependent constant, not geometry).

numpy-only at import; astropy is imported lazily (h23's C2 / dashboard envs have it).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from ..x2.psr.astrometry import (
    L_CORR_RAD,
    M_CORR_RAD,
    OVRO_LAT_DEG,
    lst_apparent_deg,
)

__all__ = [
    "instrument_to_sky_lm",
    "sin_deproject",
    "c1_lm_to_apparent",
    "apparent_to_icrs",
    "c1_lm_to_icrs",
]


def _iers_offline() -> None:
    """Never fetch IERS tables (stale predictive UT1-UTC is < 13", as the dashboard)."""
    from astropy.utils import iers
    iers.conf.auto_download = False
    iers.conf.auto_max_age = None


def instrument_to_sky_lm(l_img, m_img, dec0_deg, lat_deg: float = OVRO_LAT_DEG):
    """Exact inverse of ``sky_to_instrument_lm``: ``l = l_img`` and ``m`` the root near
    ``m_img / cos g`` of ``(sin g / 2) m^2 + cos g m + (sin g / 2) l^2 - m_img = 0``
    (``g = lat - dec0``), in the cancellation-free form ``m = -2c / (b + sqrt(b^2 -
    4ac))``. Broadcasts over all inputs."""
    l = np.asarray(l_img, dtype=np.float64)
    mi = np.asarray(m_img, dtype=np.float64)
    g = np.deg2rad(float(lat_deg) - np.asarray(dec0_deg, dtype=np.float64))
    a = np.sin(g) / 2.0
    b = np.cos(g)
    c = a * l * l - mi
    disc = np.sqrt(np.maximum(b * b - 4.0 * a * c, 0.0))
    return l + 0.0 * mi, -2.0 * c / (b + disc)


def sin_deproject(l, m, ra0_deg, dec0_deg) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse SIN projection about ``(ra0, dec0)`` (+l east, +m north) -> ``(ra, dec)``
    deg, ra in [0, 360). Exact (no small-angle step); broadcasts."""
    l = np.asarray(l, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    ra0 = np.deg2rad(np.asarray(ra0_deg, dtype=np.float64))
    d0 = np.deg2rad(np.asarray(dec0_deg, dtype=np.float64))
    n = np.sqrt(np.clip(1.0 - l * l - m * m, 0.0, None))
    dec = np.arcsin(np.clip(m * np.cos(d0) + n * np.sin(d0), -1.0, 1.0))
    ra = ra0 + np.arctan2(l, n * np.cos(d0) - m * np.sin(d0))
    return np.rad2deg(ra) % 360.0, np.rad2deg(dec)


def c1_lm_to_apparent(l_rad, m_rad, mjd, pointing_dec_deg, *, instrument: bool = True,
                      correct: bool = False, lst_deg=None) -> Tuple[np.ndarray, np.ndarray]:
    """C1 ``(l, m)`` at UTC MJD(s) -> apparent (TETE, of date) ``(ra, dec)`` deg.
    ``pointing_dec_deg``: the array's apparent meridian dec. ``lst_deg``: precomputed
    apparent LST (deg) to skip the astropy call."""
    l = np.asarray(l_rad, dtype=np.float64)
    m = np.asarray(m_rad, dtype=np.float64)
    if correct:
        l = l - L_CORR_RAD
        m = m - M_CORR_RAD
    if instrument:
        l, m = instrument_to_sky_lm(l, m, pointing_dec_deg)
    lst = lst_apparent_deg(mjd) if lst_deg is None else np.asarray(lst_deg, dtype=np.float64)
    return sin_deproject(l, m, lst, pointing_dec_deg)


def apparent_to_icrs(ra_app_deg, dec_app_deg, mjd) -> Tuple[np.ndarray, np.ndarray]:
    """Apparent TETE ``(ra, dec)`` deg of date -> ICRS (J2000) deg (broadcast)."""
    from astropy.coordinates import SkyCoord, TETE
    from astropy.time import Time
    import astropy.units as u

    _iers_offline()
    ra, dec, mjd = np.broadcast_arrays(np.asarray(ra_app_deg, np.float64),
                                       np.asarray(dec_app_deg, np.float64),
                                       np.asarray(mjd, np.float64))
    t = Time(mjd, format="mjd", scale="utc")
    c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame=TETE(obstime=t)).icrs
    return np.asarray(c.ra.deg, np.float64) % 360.0, np.asarray(c.dec.deg, np.float64)


def c1_lm_to_icrs(l_rad, m_rad, mjd, pointing_dec_deg, *, instrument: bool = True,
                  correct: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """C1 ``(l, m)`` rad at UTC MJD(s) -> ICRS ``(ra, dec)`` deg (broadcast): the inverse
    of ``psr.astrometry.radec_to_c1_lm(..., instrument=instrument, correct=correct)``."""
    ra_app, dec_app = c1_lm_to_apparent(l_rad, m_rad, mjd, pointing_dec_deg,
                                        instrument=instrument, correct=correct)
    return apparent_to_icrs(ra_app, dec_app, mjd)
