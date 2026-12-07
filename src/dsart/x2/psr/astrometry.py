"""Catalogue (RA, Dec) -> 2x C1 image-plane (l, m) for pulsar transit folding.

Convention (docs/x2/psrfold/CONTRACT.md "Positions"): the 2x search image is
``img[row, col]`` (flat ``row * N + col``, N = 256) and its C1 rows / C2
clusters carry::

    l_rad = cell * (col - N // 2)        (+l = EAST, increasing RA)
    m_rad = cell * (row - N // 2)        (+m = NORTH)
    cell  = 1 / (N * cell_lambda)        (2.181661564992912e-4 rad at 2x)

(``search/service.py::c1_rows_for_cycle``: l from the image COLUMN, m from
the ROW; ``services.c1_emit.centred_pix_offset``.)

Recipe (built from the validated dashboard code,
``tools/dashboard/dsa_monitor/sky_astrometry.py`` and the inverse used for
candidates, ``event_astrometry._apparent_to_icrs``):

1. the catalogue ICRS (J2000) position is moved to the TRUE equator/equinox
   of date (astropy ``TETE``, obstime = t): precession + nutation + annual
   aberration -- ~0.3 deg in 26 yr, NOT optional;
2. the drift-scan phase centre is ``(LST_apparent(t), pointing_dec)`` in that
   same frame (OVRO site as in ``sky_astrometry``; the pointing dec is the
   apparent-frame dec the array is set to, ``/mon/array/dec``);
3. SIN projection about it (``sky_astrometry.radec_to_lm``):
   ``l = cos d sin(a - a0)``, ``m = sin d cos d0 - cos d sin d0 cos(a - a0)``;
4. the gridder's raw (dE, dN) baselines put true (l, m) at the instrument
   frame ``m_img = m cos(lat - d0) + sin(lat - d0) (l^2 + m^2) / 2``
   (``sky_astrometry.sky_to_instrument_lm``) -- ``instrument=True``;
5. the empirical constant correction ``L_CORR_RAD`` / ``M_CORR_RAD``
   (measured on B1933+16 single pulses, docs/x2/psrfold/P0.md section 1).

Everything is vectorised over (ra, dec, mjd, pointing_dec) with numpy
broadcasting; one astropy frame transform per call. astropy is imported
lazily (h23 / the psrfold service have it; search nodes need only
:func:`lm_to_rowcol` / :func:`rowcol_to_lm`, which are pure numpy).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = [
    "OVRO_LON_DEG", "OVRO_LAT_DEG", "OVRO_HEIGHT_M", "N_GRID", "CELL_RAD",
    "L_CORR_RAD", "M_CORR_RAD", "L_CORR_PX", "M_CORR_PX",
    "lst_apparent_deg", "icrs_to_apparent", "sin_project",
    "sky_to_instrument_lm", "radec_to_c1_lm", "lm_to_rowcol", "rowcol_to_lm",
    "hour_angle_deg",
]

#: OVRO site (casacore OVRO_MMA, as dsacalib / the dashboard astrometry).
OVRO_LON_DEG: float = -118.283
OVRO_LAT_DEG: float = 37.2334
OVRO_HEIGHT_M: float = 1222.0

#: 2x image size and pixel (``c1_geometry(cell_lambda, 256)``; the cutouts'
#: ``cell_l_rad`` == ``cell_m_rad`` == this value).
N_GRID: int = 256
CELL_RAD: float = 2.181661564992912e-4

#: Empirical constant offsets ADDED to the model (l, m) (instrument frame),
#: measured on B1933+16 single-pulse C2 detections at pointing dec +16.2734
#: (docs/x2/psrfold/P0.md section 1).
#:
#: * 2026-12-04 (2343 detections 11-27..12-04, op-point ``2x-gridded-ns4-cint4``):
#:   -1.22 px in l (std 0.31 px, flat in hour angle / across the field, stable
#:   day to day to 0.1 px) and -2.15 px in m (sub-pixel fit to the row 131 -> 132
#:   transition of the curved track; nearest-pixel median -2.04).
#: * 2026-12-07 (current): the 12-05 KB + ring deploy (op-point
#:   ``2x-baselines-ns4-cint4``: per-baseline values gridded on the search node)
#:   moved the image of B1933+16 by +0.24 px in m and +0.04 px in l. Sub-pixel
#:   maximum-likelihood fit of 2180 integer C2 positions against the model
#:   track: m +0.245 (12-05) / +0.240 (12-06) vs +0.005 on 12-02/03 with the
#:   old constants; l +0.045 / +0.040 vs -0.005. Confirmed directly by a
#:   position-grid fold of a 12-06 raw window with the live KB 1.75 value map:
#:   beam peak (+0.32, +0.02) px (row, col) from the old model, S/N there 0.80
#:   of the peak. Hence -1.18 / -1.91 (residual hour-angle tilt +-0.07 px in m).
#:
#: The l offset is equivalent to ~3.7 s of time, so it may be a label-time
#: offset rather than astrometry -- the tap uses the same MjdClock labels as
#: C1, so the correction applies to it unchanged either way. Re-measure after
#: a re-pointing, a new calibration or an imaging / op-point change (these are
#: not geometric constants). The tap beam is ~1.5 px FWHM in m: a 0.25 px error
#: costs ~8 % S/N.
L_CORR_PX: float = -1.18
M_CORR_PX: float = -1.91
L_CORR_RAD: float = L_CORR_PX * CELL_RAD
M_CORR_RAD: float = M_CORR_PX * CELL_RAD


def _iers_offline() -> None:
    """Never fetch IERS tables; accept stale predictive UT1-UTC (|UT1-UTC| < 0.9 s
    = 13 arcsec, ~0.3 px) -- as the dashboard astrometry does."""
    from astropy.utils import iers
    iers.conf.auto_download = False
    iers.conf.auto_max_age = None
    try:
        iers.conf.iers_degraded_accuracy = "warn"
    except Exception:                                          # noqa: BLE001
        pass


def _site():
    from astropy.coordinates import EarthLocation
    import astropy.units as u
    return EarthLocation(lat=OVRO_LAT_DEG * u.deg, lon=OVRO_LON_DEG * u.deg,
                         height=OVRO_HEIGHT_M * u.m)


def lst_apparent_deg(mjd) -> np.ndarray:
    """Apparent local sidereal time at OVRO (deg, [0, 360)) at UTC MJD(s)."""
    from astropy.time import Time
    import astropy.units as u
    _iers_offline()
    mjd = np.asarray(mjd, dtype=np.float64)
    t = Time(mjd, format="mjd", scale="utc", location=_site())
    return np.asarray(t.sidereal_time("apparent").to_value(u.deg), dtype=np.float64) % 360.0


def icrs_to_apparent(ra_deg, dec_deg, mjd) -> Tuple[np.ndarray, np.ndarray]:
    """ICRS (J2000 catalogue) -> apparent TETE (ra, dec) deg of date (broadcast)."""
    from astropy.coordinates import SkyCoord, TETE
    from astropy.time import Time
    import astropy.units as u
    _iers_offline()
    ra, dec, mjd = np.broadcast_arrays(np.asarray(ra_deg, np.float64),
                                       np.asarray(dec_deg, np.float64),
                                       np.asarray(mjd, np.float64))
    t = Time(mjd, format="mjd", scale="utc")
    c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs").transform_to(TETE(obstime=t))
    return (np.asarray(c.ra.deg, np.float64) % 360.0, np.asarray(c.dec.deg, np.float64))


def sin_project(ra_deg, dec_deg, ra0_deg, dec0_deg) -> Tuple[np.ndarray, np.ndarray]:
    """SIN projection about (ra0, dec0): +l east (increasing RA), +m north (rad)."""
    ra = np.deg2rad(np.asarray(ra_deg, np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, np.float64))
    ra0 = np.deg2rad(np.asarray(ra0_deg, np.float64))
    dec0 = np.deg2rad(np.asarray(dec0_deg, np.float64))
    dra = ra - ra0
    l = np.cos(dec) * np.sin(dra)
    m = np.sin(dec) * np.cos(dec0) - np.cos(dec) * np.sin(dec0) * np.cos(dra)
    return l, m


def sky_to_instrument_lm(l, m, dec0_deg, lat_deg: float = OVRO_LAT_DEG):
    """True SIN (l, m) -> the search image frame (raw dE/dN gridding):
    ``m_img = m cos(lat - d0) + sin(lat - d0) (l^2 + m^2) / 2``, ``l_img = l``
    (same as ``sky_astrometry.sky_to_instrument_lm``)."""
    l = np.asarray(l, np.float64)
    m = np.asarray(m, np.float64)
    g = np.deg2rad(float(lat_deg) - np.asarray(dec0_deg, np.float64))
    return l, m * np.cos(g) + np.sin(g) * (l * l + m * m) / 2.0


def hour_angle_deg(ra_deg, dec_deg, mjd) -> np.ndarray:
    """Apparent hour angle (deg, (-180, 180]) of an ICRS position at MJD(s);
    negative = east of the meridian (before transit)."""
    ra_app, _ = icrs_to_apparent(ra_deg, dec_deg, mjd)
    ha = lst_apparent_deg(mjd) - ra_app
    return (ha + 180.0) % 360.0 - 180.0


def radec_to_c1_lm(ra_deg, dec_deg, mjd, pointing_dec_deg, *, instrument: bool = True,
                   correct: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Catalogue ICRS (RA, Dec) deg at UTC MJD(s) -> C1 (l_rad, m_rad).

    All inputs broadcast. ``pointing_dec_deg`` is the array's (apparent)
    meridian dec (``c2.pointing_dec_deg`` / ``/mon/array/dec``).
    ``instrument``: apply the raw-baseline m compression (step 4);
    ``correct``: add the empirical ``L_CORR_RAD`` / ``M_CORR_RAD``.
    """
    ra, dec, mjd, pdec = np.broadcast_arrays(np.asarray(ra_deg, np.float64),
                                             np.asarray(dec_deg, np.float64),
                                             np.asarray(mjd, np.float64),
                                             np.asarray(pointing_dec_deg, np.float64))
    ra_app, dec_app = icrs_to_apparent(ra, dec, mjd)
    lst = lst_apparent_deg(mjd)
    l, m = sin_project(ra_app, dec_app, lst, pdec)
    if instrument:
        l, m = sky_to_instrument_lm(l, m, pdec)
    if correct:
        l = l + L_CORR_RAD
        m = m + M_CORR_RAD
    return l, m


def lm_to_rowcol(l_rad, m_rad, cell: float = CELL_RAD, N: int = N_GRID):
    """C1 (l, m) rad -> fractional image (row, col): the inverse of
    ``l = cell * centred_pix_offset(col, N)``, ``m = cell * centred_pix_offset(row, N)``
    (``row = m / cell + N // 2``, ``col = l / cell + N // 2``)."""
    c = float(cell)
    h = float(int(N) // 2)
    return (np.asarray(m_rad, np.float64) / c + h, np.asarray(l_rad, np.float64) / c + h)


def rowcol_to_lm(row, col, cell: float = CELL_RAD, N: int = N_GRID):
    """Fractional image (row, col) -> C1 (l_rad, m_rad) (``c1_rows_for_cycle``)."""
    c = float(cell)
    h = float(int(N) // 2)
    return (c * (np.asarray(col, np.float64) - h), c * (np.asarray(row, np.float64) - h))
