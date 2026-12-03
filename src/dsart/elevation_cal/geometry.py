"""Source and array geometry for the elevation calibration.

Conventions (match the antennas and the correlator UVH5):

* Dish elevation is measured from the SOUTH horizon, 0..180 deg; a source
  of (apparent, topocentric) declination ``dec`` transits at
  ``90 + dec - lat`` whichever side of zenith it is on (the array points
  at ``90 + pt_dec - lat``; ``/cmd/ant/0`` 69.04 = 90 + 16.2734 - 37.2334).
* The correlator UVH5 is fringe-stopped to the MERIDIAN (HA = 0) at the
  pointing dec (``phase_type drift``, ``phase_center_dec``), so phasing to
  a calibrator only needs the delay difference between the source and
  that Earth-fixed direction.
* Antenna positions are the UVH5 ``antenna_positions``: ECEF offsets from
  the telescope location (pyuvdata convention).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

#: OVRO / DSA-110, as written in the correlator UVH5 headers.
LAT_DEG = 37.2334051
LON_DEG = -118.283
HEIGHT_M = 1188.0519
SIDEREAL_DEG_PER_DAY = 360.98564736629


def _location(lat_deg: float = LAT_DEG, lon_deg: float = LON_DEG,
              height_m: float = HEIGHT_M):
    from astropy.coordinates import EarthLocation
    import astropy.units as u
    return EarthLocation(lat=lat_deg * u.deg, lon=lon_deg * u.deg, height=height_m * u.m)


def source_hadec(ra_deg: float, dec_deg: float, mjd: Sequence[float], *,
                 lat_deg: float = LAT_DEG, lon_deg: float = LON_DEG,
                 height_m: float = HEIGHT_M) -> Tuple[np.ndarray, np.ndarray]:
    """Topocentric apparent (HA, dec) in deg of an ICRS (J2000) source at
    the given UTC MJDs; HA wrapped to [-180, 180). No refraction (radio,
    and < 0.03 deg above 30 deg elevation)."""
    from astropy.coordinates import HADec, SkyCoord
    from astropy.time import Time
    import astropy.units as u
    t = Time(np.atleast_1d(np.asarray(mjd, dtype=float)), format="mjd", scale="utc")
    frame = HADec(location=_location(lat_deg, lon_deg, height_m), obstime=t)
    c = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs").transform_to(frame)
    ha = (c.ha.to_value(u.deg) + 180.0) % 360.0 - 180.0
    return ha, c.dec.to_value(u.deg)


def next_transit(ra_deg: float, dec_deg: float, after_mjd: float, **kw) -> float:
    """UTC MJD of the first meridian transit (HA = 0) at or after ``after_mjd``."""
    ha, _ = source_hadec(ra_deg, dec_deg, [after_mjd], **kw)
    # HA increases at the sidereal rate; time until HA next reaches 0.
    t = after_mjd + ((-ha[0]) % 360.0) / SIDEREAL_DEG_PER_DAY
    for _ in range(4):                                   # Newton on HA(t) = 0
        ha, _ = source_hadec(ra_deg, dec_deg, [t], **kw)
        t -= ha[0] / SIDEREAL_DEG_PER_DAY
    return float(t)


def transit_elevation(ra_deg: float, dec_deg: float, transit_mjd: float, *,
                      lat_deg: float = LAT_DEG, **kw) -> float:
    """Actual elevation (from the south horizon, deg) of the source at its
    transit: ``90 + dec_apparent - lat``."""
    _, dec_app = source_hadec(ra_deg, dec_deg, [transit_mjd], lat_deg=lat_deg, **kw)
    return float(90.0 + dec_app[0] - lat_deg)


def pointing_elevation(pt_dec_deg: float, lat_deg: float = LAT_DEG) -> float:
    """Commanded elevation for a pointing dec (the array's convention)."""
    return float(90.0 + pt_dec_deg - lat_deg)


def ecef_to_hadec_frame(xyz: np.ndarray, lon_deg: float = LON_DEG) -> np.ndarray:
    """Rotate ECEF vectors into the local equatorial frame: X toward
    (HA=0, dec=0), Y toward HA=-6h (east), Z toward the north pole."""
    c, s = np.cos(np.radians(lon_deg)), np.sin(np.radians(lon_deg))
    x, y, z = np.asarray(xyz, dtype=float).T
    return np.stack([c * x + s * y, -s * x + c * y, z], axis=-1)


def hadec_unit(ha_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Unit vector(s) toward (HA, dec) in the :func:`ecef_to_hadec_frame` frame."""
    h, d = np.radians(np.asarray(ha_deg, float)), np.radians(np.asarray(dec_deg, float))
    cd = np.cos(d)
    return np.stack(np.broadcast_arrays(cd * np.cos(h), -cd * np.sin(h), np.sin(d)), axis=-1)


def ecef_to_enu(xyz: np.ndarray, lat_deg: float = LAT_DEG, lon_deg: float = LON_DEG) -> np.ndarray:
    """ECEF offsets -> local east/north/up (m)."""
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    x, y, z = np.asarray(xyz, dtype=float).T
    e = -np.sin(lo) * x + np.cos(lo) * y
    n = -np.sin(la) * np.cos(lo) * x - np.sin(la) * np.sin(lo) * y + np.cos(la) * z
    u = np.cos(la) * np.cos(lo) * x + np.cos(la) * np.sin(lo) * y + np.sin(la) * z
    return np.stack([e, n, u], axis=-1)


def physical_neighbours(positions_enu: Dict[int, np.ndarray], ant: int,
                        candidates: Iterable[int], k: int = 4,
                        max_dist_m: Optional[float] = None) -> List[int]:
    """The ``k`` antennas of ``candidates`` nearest to ``ant`` on the ground
    (east/north distance), optionally within ``max_dist_m``."""
    if ant not in positions_enu:
        return []
    p = np.asarray(positions_enu[ant])[:2]
    dist = []
    for c in candidates:
        if c == ant or c not in positions_enu:
            continue
        d = float(np.hypot(*(np.asarray(positions_enu[c])[:2] - p)))
        if max_dist_m is None or d <= max_dist_m:
            dist.append((d, int(c)))
    return [c for _, c in sorted(dist)[:k]]
