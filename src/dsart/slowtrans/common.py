"""Shared helpers for the slow-transient search (h23 feeder/web and h20 worker). Keep this module light:
numpy + stdlib at import time; astropy only inside functions.

Contracts are in docs/slowtrans/DESIGN.md.
"""
from __future__ import annotations

import datetime as _dt
import functools
import glob
import hashlib
import math
import os
import re
from pathlib import Path

import numpy as np

UTC = _dt.timezone.utc
TINT_S = 12.885
CHUNK_S = 24 * TINT_S                    # 309.24 s
_FILE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})_sb(\d{2})\.hdf5$")


# ----------------------------------------------------------------------------------------------- config
def config_path() -> str:
    env = os.environ.get("DSART_SLOWTRANS_CONFIG")
    if env:
        return env
    here = Path(__file__).resolve()
    for p in (here.parents[3] / "configs" / "slowtrans.yaml", here.parents[2] / "configs" / "slowtrans.yaml"):
        if p.exists():
            return str(p)
    raise FileNotFoundError("configs/slowtrans.yaml not found; set DSART_SLOWTRANS_CONFIG")


def load_config(path: str | None = None) -> dict:
    import yaml
    path = path or config_path()
    with open(path) as f:
        cfg = yaml.safe_load(f)
    with open(path, "rb") as f:
        cfg["_hash"] = hashlib.sha1(f.read()).hexdigest()[:12]
    cfg["_path"] = path
    return cfg


# ----------------------------------------------------------------------------------------------- time / stamps
def parse_utc(s: str) -> _dt.datetime:
    """'2026-12-07T06:01:52' / '2026-12-07 06:01:52' / '2026-12-07T060152' -> aware UTC datetime."""
    s = s.strip().replace(" ", "T").rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H%M%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            return _dt.datetime.strptime(s, fmt).replace(tzinfo=UTC)
        except ValueError:
            pass
    raise ValueError(f"unparseable UTC time {s!r}")


def stamp_key(stamp: str) -> str:
    """Filesystem-safe chunk key: '2026-12-07T06:01:52' -> '2026-12-07T060152'."""
    return parse_utc(stamp).strftime("%Y-%m-%dT%H%M%S")


def stamp_iso(stamp: str) -> str:
    return parse_utc(stamp).strftime("%Y-%m-%dT%H:%M:%S")


def group_chunks(files, tol_s: float = 60.0) -> dict:
    """Group correlator file paths into chunks. Sub-band files of one chunk carry start stamps that differ
    by ~1 s. Returns {chunk_stamp_iso: {sb: path}} with the chunk stamp = earliest file stamp in the group."""
    items = []
    for f in files:
        m = _FILE_RE.match(os.path.basename(f))
        if m:
            items.append((parse_utc(m.group(1)), int(m.group(2)), f))
    items.sort()
    out, cur_t, cur = {}, None, None
    for t, sb, f in items:
        if cur_t is None or (t - cur_t).total_seconds() > tol_s:
            cur_t = t; cur = out.setdefault(t.strftime("%Y-%m-%dT%H:%M:%S"), {})
        cur[sb] = f
    return out


def list_chunks(corr_dir: str, since: _dt.datetime | None = None) -> dict:
    """{stamp_iso: {sb: path}} for correlator files in corr_dir (optionally only stamps >= since - 2 min)."""
    files = glob.glob(os.path.join(corr_dir, "*_sb??.hdf5"))
    if since is not None:
        lo = (since - _dt.timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%S")
        files = [f for f in files if os.path.basename(f)[:19] >= lo]
    return group_chunks(files)


def deletion_time(stamp: str, retention_days: float = 3.5, arrival_min: float = 5.2,
                  mtime: float | None = None) -> _dt.datetime:
    """When delete_level1_data.py (cron 04:00 UTC on h23) will unlink a chunk's correlator files: the first
    04:00 UTC run at which mtime is more than retention_days old. mtime defaults to stamp + arrival_min."""
    if mtime is not None:
        m = _dt.datetime.fromtimestamp(mtime, UTC)
    else:
        m = parse_utc(stamp) + _dt.timedelta(minutes=arrival_min)
    first = m + _dt.timedelta(days=retention_days)
    d = first.replace(hour=4, minute=0, second=0, microsecond=0)
    return d if d >= first else d + _dt.timedelta(days=1)


# ----------------------------------------------------------------------------------------------- naming
def cand_name(utc: _dt.datetime | str, ra_deg: float, dec_deg: float) -> str:
    """ST<YYMMDD>_<HHMMSS>_J<RA HHMM><+-><Dec DDMM>, RA and Dec truncated (IAU J-name convention)."""
    if isinstance(utc, str):
        utc = parse_utc(utc)
    ra_h = (ra_deg % 360.0) / 15.0
    rh = int(ra_h); rm = int((ra_h - rh) * 60.0 + 1e-9)
    sign = "-" if dec_deg < 0 else "+"
    ad = abs(dec_deg); dd = int(ad); dm = int((ad - dd) * 60.0 + 1e-9)
    return f"ST{utc.strftime('%y%m%d_%H%M%S')}_J{rh:02d}{rm:02d}{sign}{dd:02d}{dm:02d}"


# ----------------------------------------------------------------------------------------------- sky geometry
def ang_sep_deg(ra1, dec1, ra2, dec2):
    """Great-circle separation (deg), vectorised, inputs in deg."""
    r1, d1, r2, d2 = (np.radians(np.asarray(x, float)) for x in (ra1, dec1, ra2, dec2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def pb_gauss(r_deg, freq_hz=1.405e9, fwhm_at_1405=3.4):
    """Measured DSA-110 primary beam, Gaussian, FWHM 3.4 deg at 1405 MHz scaling as 1/f."""
    fwhm = fwhm_at_1405 * (1.405e9 / np.asarray(freq_hz, float))
    return np.exp(-4.0 * math.log(2.0) * (np.asarray(r_deg, float) / fwhm) ** 2)


def pb_drift(r_deg, freq_hz=1.405e9, fwhm_at_1405=3.4, quartic_per_deg4=0.0):
    """Beam profile of the drifting model: exp(-4 ln2 (x/FWHM)^2 - b x^4) with x = r f / 1405 MHz (the whole profile
    scales as 1/f). b = 0 is pb_gauss. Fitted 2026-12-07 to the within-chunk curvature of 6624 light curves of
    isolated NVSS sources (imaging.drift_beam in configs/slowtrans.yaml)."""
    x = np.asarray(r_deg, float) * (np.asarray(freq_hz, float) / 1.405e9)
    return np.exp(-4.0 * math.log(2.0) * (x / float(fwhm_at_1405)) ** 2 - float(quartic_per_deg4) * x ** 4)


def drift_beam_params(im: dict) -> dict:
    """imaging.drift_beam (fwhm_deg_at_1405, quartic_per_deg4, offset_ra_deg, offset_dec_deg), each defaulting to
    the plain Gaussian (pb_fwhm_deg_at_1405, 0, 0, 0) when the block or a key is absent or null."""
    db = im.get("drift_beam") or {}
    def num(k, d):
        v = db.get(k)
        return float(d if v is None else v)
    return dict(fwhm_deg_at_1405=num("fwhm_deg_at_1405", im.get("pb_fwhm_deg_at_1405", 3.4)),
                quartic_per_deg4=num("quartic_per_deg4", 0.0), offset_ra_deg=num("offset_ra_deg", 0.0),
                offset_dec_deg=num("offset_dec_deg", 0.0))


def meridian_radec(mjd: float, dec_deg: float) -> tuple[float, float]:
    """J2000 (ra, dec) deg of HA=0 at the given declination and time, OVRO. Approximate (~arcmin: no
    nutation/aberration care); fine for Sun checks and bookkeeping. The h20 writer derives the exact phase centre
    with casatools measures (HADEC(0, pt_dec) at the chunk mid-time -> J2000), as dsacalib does."""
    import astropy.units as u
    from astropy.coordinates import EarthLocation, FK5, SkyCoord
    from astropy.time import Time
    ovro = EarthLocation(lat=37.2339 * u.deg, lon=-118.2825 * u.deg, height=1222 * u.m)
    t = Time(mjd, format="mjd", scale="utc", location=ovro)
    lst = t.sidereal_time("apparent").deg
    c = SkyCoord(ra=lst * u.deg, dec=dec_deg * u.deg, frame=FK5(equinox=t)).transform_to(FK5(equinox="J2000"))
    return float(c.ra.deg), float(c.dec.deg)


def sun_sep_deg(ra_deg: float, dec_deg: float, mjd: float) -> float:
    """Angle (deg) between the Sun and an ICRS/J2000 direction at time mjd.

    Pitfall (memory: astropy-get-sun-gcrs-pitfall): get_sun() is GCRS at 1 AU; comparing it with an ICRS
    SkyCoord via .separation() silently returns garbage. Transform the target INTO the Sun's GCRS frame."""
    import astropy.units as u
    from astropy.coordinates import GCRS, SkyCoord, get_sun
    from astropy.time import Time
    t = Time(mjd, format="mjd", scale="utc")
    sun = get_sun(t)
    tgt = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs").transform_to(GCRS(obstime=t))
    return float(SkyCoord(sun.ra, sun.dec, frame=GCRS(obstime=t)).separation(
        SkyCoord(tgt.ra, tgt.dec, frame=GCRS(obstime=t))).deg)


PLANETS = ("moon", "mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune")
PLANET_DISC_ARCMIN = {"moon": 16.5}          # disc radius added to the labelling radius (planets: < 0.5', ignored)


def planet_positions(mjd: float) -> list[dict]:
    """[{name, ra, dec, disc_arcmin}] of the Moon and planets seen from OVRO at mjd (cached per minute).

    Uses get_body's GCRS (topocentric) RA/Dec DIRECTLY: transforming a solar-system body to ICRS moves the origin
    to the barycentre and shifts Jupiter by ~10 deg (same family of pitfall as sun_sep_deg). GCRS axes are ICRS axes,
    so the remaining difference from J2000 event positions is aberration (< 21"). Checked 2026-12-07: Jupiter lands
    12" from cand ST261207_124740_J0956+1325 (CASA measures: 3"). Never downloads IERS tables (scoped config)."""
    return [dict(p) for p in _planet_positions_min(int(round(float(mjd) * 1440.0)))]


@functools.lru_cache(maxsize=512)
def _planet_positions_min(minute: int) -> tuple:
    import contextlib
    import warnings

    import astropy.units as u
    from astropy.coordinates import EarthLocation, get_body, solar_system_ephemeris
    from astropy.time import Time
    from astropy.utils import iers
    ovro = EarthLocation(lat=37.2339 * u.deg, lon=-118.2825 * u.deg, height=1222 * u.m)
    t = Time(minute / 1440.0, format="mjd", scale="utc")
    out = []
    with contextlib.ExitStack() as st, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st.enter_context(iers.conf.set_temp("auto_download", False))
        st.enter_context(iers.conf.set_temp("auto_max_age", None))
        if hasattr(iers.conf, "iers_degraded_accuracy"):           # astropy >= 5.1 (h23); h20 has 5.0
            st.enter_context(iers.conf.set_temp("iers_degraded_accuracy", "ignore"))
        st.enter_context(solar_system_ephemeris.set("builtin"))
        for b in PLANETS:
            c = get_body(b, t, ovro)
            out.append(dict(name=b.capitalize(), ra=float(c.ra.deg) % 360.0, dec=float(c.dec.deg),
                            disc_arcmin=PLANET_DISC_ARCMIN.get(b, 0.0)))
    return tuple(out)


def parse_ra(s) -> float:
    """'12:34:56.7' / '12h34m56.7s' / '188.7' (deg) -> deg."""
    s = str(s).strip()
    if re.search(r"[:hms ]", s):
        p = [float(x) for x in re.split(r"[:hms ]+", s) if x]
        p += [0.0] * (3 - len(p))
        return 15.0 * (p[0] + p[1] / 60 + p[2] / 3600)
    return float(s)


def parse_dec(s) -> float:
    """'+12:34:56' / '-01d02m03s' / '12.5' (deg) -> deg."""
    s = str(s).strip()
    if re.search(r"[:dms ]", s):
        neg = s.startswith("-")
        p = [float(x) for x in re.split(r"[:dms ]+", s.lstrip("+-")) if x]
        p += [0.0] * (3 - len(p))
        v = p[0] + p[1] / 60 + p[2] / 3600
        return -v if neg else v
    return float(s)


def nvss_catalog(min_mjy: int = 40):
    """NVSS (full sky, dec > -40.4) from the sky-monitor npz: dict(name, ra_deg, dec_deg, flux_mjy)."""
    d = os.environ.get("DSART_SLOWTRANS_NVSS_DIR", "/dataz/dsa110/operations/sky_monitor")   # h20: /dataz/slowtrans/nvss
    p = os.path.join(d, f"nvss_min{min_mjy}mJy_260201873_1652483594.npz")
    return dict(np.load(p))
