"""Latest HI autocorrelation spectrum from an HI-zoom HDF5 file -> JSON for the dashboard (array-sums page).

Recipe (IMPLEMENTATION_SPEC.md, h23 side): take ONE integration (default the last) of the file; autos (ant1 == ant2)
for 96 antennas x 2 pols; drop dead inputs; subtract QUANT_FLOOR_AUTO; apply the PFB correction K = B inv(A)
(4-tap Hamming, half-bin grid, replicated edges, 32 coarse channels; dsart.hizoom.pfb); normalise every input by the
median of its outer 64 fine channels on each side; report median / p10 / p25 / p75 / p90 across inputs.

Velocities: radio convention w.r.t. 1420.405752 MHz. v_lsrk = v_topo + v_corr with v_corr = astropy's barycentric
radial_velocity_correction (OVRO) + the projection of the standard solar motion (20 km/s toward FK4 B1900
RA 270 deg, Dec +30 deg) on the line of sight. The pointing is the meridian at the integration time: HA = 0, Dec =
dec_deg of the file (apparent, HADec frame) -> ICRS. Additive correction: the cross term v*v_corr/c is < 0.01 km/s.

python 3.8 compatible (h23 casa38 env: numpy + h5py + astropy 5.0).

CLI: python -m dsart.hizoom.spectrum FILE.h5 [-o out.json] [--index -1]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np

from dsart.hizoom import constants as C
from dsart.hizoom.pfb import correction_matrix

OVRO_LON_DEG = -118.2834
OVRO_LAT_DEG = 37.2339
OVRO_HEIGHT_M = 1222.0
SOLAR_MOTION_KMS = 20.0
SOLAR_APEX_B1900 = (270.0, 30.0)        # FK4 B1900 RA, Dec (deg)
N_EDGE = 64                             # outer fine channels per side used to normalise
DEAD_FLOOR_FACTOR = 2.0                 # an input whose median raw auto < 2 x quant floor carries no signal
DEAD_REL_LO, DEAD_REL_HI = 0.2, 5.0     # ... or is far from the array's median level


def _astropy():
    from astropy.utils import iers
    iers.conf.auto_download = False     # services must not reach out to the internet; UT1 error is irrelevant here
    iers.conf.auto_max_age = None
    import astropy.units as u
    from astropy.coordinates import FK4, HADec, ICRS, EarthLocation, SkyCoord
    from astropy.time import Time
    return u, FK4, HADec, ICRS, EarthLocation, SkyCoord, Time


def lsrk_correction(mjd: float, dec_deg: float) -> dict:
    """v_corr (km/s, add to a topocentric radio velocity to get LSRK) for the meridian at `mjd`, plus the pointing."""
    import warnings
    u, FK4, HADec, ICRS, EarthLocation, SkyCoord, Time = _astropy()
    loc = EarthLocation.from_geodetic(OVRO_LON_DEG * u.deg, OVRO_LAT_DEG * u.deg, OVRO_HEIGHT_M * u.m)
    t = Time(float(mjd), format="mjd", scale="utc")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hd = SkyCoord(HADec(ha=0.0 * u.hourangle, dec=float(dec_deg) * u.deg, obstime=t, location=loc))
        icrs = hd.transform_to(ICRS())
        src = SkyCoord(ra=icrs.ra, dec=icrs.dec, frame="icrs")
        v_bary = src.radial_velocity_correction(kind="barycentric", obstime=t, location=loc).to(u.km / u.s).value
        apex = SkyCoord(ra=SOLAR_APEX_B1900[0] * u.deg, dec=SOLAR_APEX_B1900[1] * u.deg,
                        frame=FK4(equinox="B1900")).transform_to(ICRS())
        cos_t = float(np.cos(src.separation(apex).rad))
        gal = src.galactic
    v_sun = SOLAR_MOTION_KMS * cos_t
    return {"v_corr_kms": float(v_bary + v_sun), "v_bary_kms": float(v_bary), "v_sun_lsr_kms": float(v_sun),
            "ra_deg": float(src.ra.deg), "dec_icrs_deg": float(src.dec.deg),
            "glon": float(gal.l.deg), "glat": float(gal.b.deg)}


def _attr(attrs, key, default=None):
    if key not in attrs:
        return default
    v = attrs[key]
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, np.generic):
        v = v.item()
    return v


def read_autos(path, index: int = -1) -> dict:
    """Autos of one integration: P (nant, nfine, npol) float64 (real part), plus the file metadata."""
    import h5py
    with h5py.File(str(path), "r") as f:
        nint = int(f["time_mjd"].shape[0])
        if nint == 0:
            raise ValueError("%s holds no integrations" % path)
        i = index % nint
        ant1 = f["ant1"][:]
        ant2 = f["ant2"][:]
        auto = np.flatnonzero(ant1 == ant2)                         # increasing (h5py needs that)
        vis = f["vis"][i, list(auto), :, :, 0].astype(np.float64)  # (nant, nfine, npol), real part
        order = np.argsort(ant1[auto], kind="stable")
        auto, vis = auto[order], vis[order]
        out = {
            "P": vis,
            "ant_idx": ant1[auto].astype(int),
            "antenna_order": f["antenna_order"][:] if "antenna_order" in f else np.zeros(0),
            "freq_hz": f["freq_hz"][:].astype(np.float64),
            "time_mjd": float(f["time_mjd"][i]),
            "seq": int(f["seq"][i]) if "seq" in f else None,
            "n_spectra": int(f["n_spectra"][i]) if "n_spectra" in f else None,
            "index": int(i),
            "nint": nint,
            "dec_deg": _attr(f.attrs, "dec_deg"),
            "quant_floor_auto": float(_attr(f.attrs, "quant_floor_auto", C.QUANT_FLOOR_AUTO)),
            "fake": bool(_attr(f.attrs, "fake", False)),
        }
    return out


def dead_inputs(P: np.ndarray, floor: float) -> np.ndarray:
    """Boolean (ninputs,) True for inputs to drop: non-finite, no signal above the 4-bit floor, or far from the
    array's median level."""
    finite = np.all(np.isfinite(P), axis=1)
    med = np.full(P.shape[0], np.nan)
    med[finite] = np.median(P[finite], axis=1)
    dead = ~finite | ~(med > DEAD_FLOOR_FACTOR * floor)
    if np.any(~dead):
        ref = np.median(med[~dead])
        dead |= (med < DEAD_REL_LO * ref) | (med > DEAD_REL_HI * ref)
    return dead


def spectrum_from_autos(P: np.ndarray, floor: float, K: np.ndarray, n_edge: int = N_EDGE) -> dict:
    """P (ninputs, nfine) raw autos -> normalised corrected spectra statistics."""
    dead = dead_inputs(P, floor)
    good = P[~dead] - floor
    corr = good @ K.T                                       # K applied to every input (stored = IF-ascending order)
    edge = np.concatenate([corr[:, :n_edge], corr[:, -n_edge:]], axis=1)
    base = np.median(edge, axis=1)
    ok = np.isfinite(base) & (base > 0)
    norm = corr[ok] / base[ok, None]
    keep = np.flatnonzero(~dead)[ok]
    dead_all = np.ones(P.shape[0], bool)
    dead_all[keep] = False
    if norm.shape[0] == 0:
        stats = {k: [None] * P.shape[1] for k in ("p10", "p25", "median", "p75", "p90")}
    else:
        q = np.nanpercentile(norm, [10, 25, 50, 75, 90], axis=0)
        stats = {k: q[i] for i, k in enumerate(("p10", "p25", "median", "p75", "p90"))}
    raw_level = float(np.median(np.median(good[:, :n_edge], axis=1))) if good.shape[0] else None
    return {"stats": stats, "dead": dead_all, "n_inputs": int(norm.shape[0]), "raw_edge_level": raw_level}


def _r(a, nd=6):
    return [None if (x is None or not np.isfinite(x)) else float(round(float(x), nd)) for x in a]


def compute_spectrum(path, index: int = -1, K=None) -> dict:
    """The latest_spectrum.json payload for integration `index` of HI-zoom file `path`."""
    d = read_autos(path, index)
    P = d["P"]                                              # (nant, nfine, npol)
    nant, nfine, npol = P.shape
    inputs = P.transpose(0, 2, 1).reshape(nant * npol, nfine)   # input = (ant, pol), ant-major
    if K is None:
        K = correction_matrix(nchan=nfine // C.M)
    res = spectrum_from_autos(inputs, d["quant_floor_auto"], K)
    ao = np.asarray(d["antenna_order"]).ravel()
    pol_names = ("X", "Y")

    def label(k):
        a, p = divmod(int(k), npol)
        ai = int(d["ant_idx"][a])
        name = str(int(ao[ai])) if ai < ao.size else "idx%d" % ai
        return name + pol_names[p]

    freq = d["freq_hz"]
    v_topo = C.radio_velocity_kms(freq)
    t_utc = (dt.datetime(1858, 11, 17) + dt.timedelta(days=d["time_mjd"])).strftime("%Y-%m-%dT%H:%M:%S")
    out = {
        "file": Path(path).name,
        "integration": d["index"],
        "nint_in_file": d["nint"],
        "seq": d["seq"],
        "n_spectra": d["n_spectra"],
        "utc": t_utc,
        "mjd": d["time_mjd"],
        "dec_deg": d["dec_deg"],
        "n_inputs": res["n_inputs"],
        "n_inputs_total": int(nant * npol),
        "dropped_inputs": [label(k) for k in np.flatnonzero(res["dead"])],
        "raw_edge_level": res["raw_edge_level"],
        "fake": d["fake"],
        "units": "ratio to baseline (1 = no line)",
        "order": "stored order = descending sky frequency = ascending velocity",
        "normalisation": "per input: (auto - quant_floor) -> K = B inv(A) -> / median of outer %d fine channels "
                         "per side" % N_EDGE,
        "velocity_convention": "radio, rest 1420.405752 MHz; v_lsrk = v_topo + v_corr (astropy barycentric "
                               "+ 20 km/s toward FK4 B1900 270,+30); pointing HA=0, dec_deg",
        "generated_utc": dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S"),
        "freq_hz": _r(freq, 1),
        "v_topo_kms": _r(v_topo, 4),
    }
    try:
        if d["dec_deg"] is None:
            raise ValueError("file has no dec_deg")
        lc = lsrk_correction(d["time_mjd"], float(d["dec_deg"]))
        out.update({k: round(v, 6) for k, v in lc.items()})
        out["v_lsrk_kms"] = _r(v_topo + lc["v_corr_kms"], 4)
    except Exception as exc:                                  # noqa: BLE001 - spectrum is still useful without it
        out.update({"v_corr_kms": None, "glon": None, "glat": None, "v_lsrk_kms": None,
                    "lsrk_error": "%s: %s" % (type(exc).__name__, exc)})
    for k in ("median", "p10", "p25", "p75", "p90"):
        out[k] = _r(res["stats"][k], 6)
    return out


def write_json_atomic(obj, path) -> None:
    path = Path(path)
    tmp = path.with_name(".%s.tmp%d" % (path.name, os.getpid()))
    with open(tmp, "w") as fh:
        json.dump(obj, fh, separators=(",", ":"))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="HI-zoom latest-spectrum JSON from one HDF5 file")
    ap.add_argument("file")
    ap.add_argument("-o", "--out", default=None, help="write here (atomic); default: print a summary")
    ap.add_argument("--index", type=int, default=-1)
    a = ap.parse_args(argv)
    s = compute_spectrum(a.file, a.index)
    if a.out:
        write_json_atomic(s, a.out)
    med = np.array([np.nan if x is None else x for x in s["median"]])
    v = s["v_lsrk_kms"] or s["v_topo_kms"]
    k = int(np.nanargmax(med)) if np.any(np.isfinite(med)) else 0
    print("%s int %d utc %s n_inputs %d/%d peak median %.4f at v=%.2f km/s (%s) v_corr=%s glon=%s glat=%s"
          % (s["file"], s["integration"], s["utc"], s["n_inputs"], s["n_inputs_total"], med[k], v[k],
             "lsrk" if s["v_lsrk_kms"] else "topo", s.get("v_corr_kms"), s.get("glon"), s.get("glat")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
