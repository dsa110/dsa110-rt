"""X-Y phase solver for the Stokes V search: minimise V in the field, confirm the branch on 3C138 (2026-12-12).

User request: "make just a few X-Y phase measurements for a given reference antenna, and then just use them ...
minimize V in the field ... confirmed by comparing with observations of a polarized calibrator".

Method (one chunk = 16 production XX/YY files + the 16 matching cross-hand XY/YX files; uncalibrated, meridian
fringe-stopped)
  1. Calibrate the four products with the bcal re-referenced to antenna R (xyphase.rereference; trial phase 0).
     Cross hands are mapped with xyphase.ms_cross_from_file (conjugate AND swap; see xyphase's docstring). Autos,
     |uv| < minuv, bcal-flagged/dead antennas, the GPS and band-bottom masks are excluded; visibilities beyond
     `clip` sigma in the cross hands, baselines with > 4x the median noise, and channels whose noise exceeds the
     band median by > 5 MAD (and 15 %) are dropped.
  2. The brightest apparent NVSS sources (catalogue flux x Gaussian PB averaged over the chunk's drift) are read
     "at the image pixel": the calibrated visibilities are phase-rotated to each source (same casatools uvw as
     msprep's rephase) and averaged with per-baseline inverse-noise weights. Per source s and channel c this gives
     I, U0, V0 (real parts = the dirty-image values) and the noise variance var_c (per real component).
  3. With P = U0 + i V0, V(phi) = Im(P exp(-i phi)) = cos(phi) V0 - sin(phi) U0 (xyphase.v_of_phi), so
         sum_s w V(phi)^2 = (T - Re[z exp(-2 i phi)]) / 2,   z = sum_s w P^2,   T = sum_s w |P|^2,   w = 1/var
     -> the V-power minimum is at phi = arg(z)/2 (mod pi), min/max = (T - |z|)/(T + |z|). Noise adds equally to
     U0^2 and V0^2, so z is unbiased; the "debiased" ratio removes the noise part of T. By default (--ncoh 48)
     P is first averaged coherently over each 48-channel sub-band after removing the trial delay (= reading
     per-sub-band V/U images), then squared: ~2.5x more tolerable noise than per-channel squares (--ncoh 1).
  4. phi(nu) = phi0 + 2 pi nu tau (mod pi): the least-V-power fit of that model maximises
     |sum_b z_b(tau) exp(-4 pi i nu_b tau)| (a fit on exp(2 i phi) weighted by the data) over |tau| < 1.02 us
     (0.5-ns grid, batched matrix products; per-channel form: zero-padded FFT) + local refinement. Per channel
     group (auto: the finest of 16/32/64/128 groups with median phase error <= 5 deg) the residual phase, its
     error, S/N, the V-power min/max ratio and the field leakage vector are reported; groups off the model by
     > max(5 sigma, 20 deg) are rejected and the fit repeated. Total S/N < 7 is flagged NOT reliable (the delay
     search over 2 us then finds a noise peak).
  5. Table (xyphase.save_table): phi on the 768-channel grid (the model; --phi-mode group adds the group
     residuals), refant (index) + refant_name, the fit, the groups, the inputs, the cross-hand mapping.

What the field method can and cannot determine (physics caveat)
  The field's cross-hand signal at the source pixels is the true linear polarisation (always "U" at the correct
  phi, since true sky V ~ 0) plus instrumental leakage of I. With D-terms d_x, d_y (I leaks into XY as
  I (d_x,1 + conj d_y,2)): real D-terms (dipole orientation / non-orthogonality) leak into U, imaginary D-terms
  (feed ellipticity) leak into V. Minimising V therefore returns phi_true if the leakage is U-like, but
  phi_true +- 90 deg if it is V-like. The field method fixes the DELAY and the phase up to that 90-deg choice
  (phi vs phi + pi is only the sign of V: harmless for a |V| search; handedness is a separate pulsar check).
  The V-power min/max ratio measures how consistent the field is with one leakage direction (0 = all sources
  agree; 1 = no preferred direction / noise).

Calibrator mode (--calibrator 3C138 on its transit chunk; 3C138 is the daily bandpass calibrator, ~7.5 %
  linearly polarised at 1.4 GHz, RM ~ 0): measures I, U0, V0 of 3C138, subtracts the field's leakage vector (per
  group, per unit I, stored in the table) and reports U and V of 3C138 at the solved phi and at phi + 90 deg and
  Delta = the extra rotation that would put 3C138's polarised flux into U. |Delta| <= 30 deg confirms the field
  branch, |Delta| >= 60 deg means phi + 90 deg (applied by --combine unless --no-apply-branch). It cannot decide
  if 3C138's instrumental U happens to be ~0 (its position angle aligned with a dipole; reported as low S/N).

Reference antenna: default name 28 (index 27): core, unflagged in all 49 good bcals 12-01..12-12, amplitude
  1.02-1.05 x the array median, X-Y phase relative to the other antennas stable to 1.85 deg rms over those
  bcals (selection notes in the report of 2026-12-12). A table is valid for any later bcal re-referenced to R.

Which chunks (--rank-fields DATE lists them, no data read): fields whose brightest apparent sources are bright,
  away from A-team/Sun. Best at Dec +16.25: the CTA 21 (0318+164, ~7.7 Jy apparent, essentially unpolarised:
  pure leakage) transit (~05:45 UTC mid-December, 4 min earlier per day), then 3C454.3 (~01:20 UTC; strongly
  linearly polarised, so as a "field" it behaves like a polarised calibrator; also usable as --calibrator), and
  3C138 (~07:46 UTC) for the branch check. Real-data injections (2026-12-12, CTA 21 chunk): leakage 0.5 % ->
  S/N 98, 0.1 % -> S/N 18 (phase +-1.6 deg); a weak field (brightest 0.17 Jy) needs ~1 % leakage (S/N 9).

CLI (casa38: casacore, casatools, h5py; h23 or h20; run with nice and <= 8 threads; ~60 s and 1.3 GB per chunk)
    # one field chunk -> measurement (.meas.npz) + single-chunk table
    python -m dsart.slowtrans.xyphase_solve --files <16 *_sbNN.hdf5> --xpol <16 *_sbNN_xy.hdf5> --bcal <bcal> \\
        [--refant 28] [--groups auto|N] --out xyphase_<date>_refant28_<stamp>.json --png diag.png
    # 3C138 transit chunk -> calibrator measurement (+ check against a table)
    python -m dsart.slowtrans.xyphase_solve --calibrator 3C138 --files ... --xpol ... --bcal ... \\
        [--table xyphase_....json] --meas cal_<stamp>.meas.npz
    # combine a few field chunks (+ the calibrator check) into THE table
    python -m dsart.slowtrans.xyphase_solve --combine a.meas.npz b.meas.npz c.meas.npz --cal-meas cal.meas.npz \\
        --out xyphase_<date>_refant28.json --png diag.png
    # sanity check without cross hands: I at the NVSS positions vs catalogue x PB
    python -m dsart.slowtrans.xyphase_solve --i-only --files ... --bcal ... [--calibrator 3C138]
"""
from __future__ import annotations

import os

if __name__ == "__main__":                       # before numpy: keep BLAS/OpenMP polite on shared hosts
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_k, "8")

import argparse
import datetime as _dt
import json
import math
import re
import sys
import time
import warnings

import numpy as np

from .xyphase import cross_gain_divisors, ms_cross_from_file, rereference, save_table

C = 299792458.0
GRID_F0_HZ = 1311.3869384765625e6          # lowest channel of the 16 x 48-channel production grid
GRID_DF_HZ = 244140.625
GRID_NCHAN = 768
NU_REF_HZ = 1.405e9
DEFAULT_REFANT_NAME = 28                    # index 27; see the module docstring
DEFAULT_MASK_MHZ = ((1370.0, 1392.0), (1300.0, 1316.0))   # GPS L3, band-bottom emitter (configs/slowtrans.yaml)
SIDEREAL_DEG_PER_DAY = 360.98564736629
METHOD = "field_vmin"
MIN_SNR_TOTAL = 7.0                         # below this the delay-search peak is not significant (look-elsewhere)
VERSION = "2026-12-12"

# 3C138 = J0521+1638 = 0521+166. Polarisation at 1.45 GHz: ~7.5 %, EVPA ~ -11 deg, RM ~ 0 (Perley & Butler 2013).
CALIBRATORS = {
    "3C138": dict(name="3C138", alias="J0521+1638 (0521+166)", ra_deg=80.291192, dec_deg=16.639459,
                  pol_frac_1400=0.075, evpa_deg=-11.0),
    # 3C454.3 = J2253+1608 (2253+161): blazar, linear polarisation variable (typically a few %), V negligible; a
    # second, independent branch check (transit ~01:20 UTC in December; NOT 6 deg from Tau A as 3C138 is)
    "3C454.3": dict(name="3C454.3", alias="J2253+1608 (2253+161)", ra_deg=343.490617, dec_deg=16.148211,
                    pol_frac_1400=None, evpa_deg=None),
}
ATEAM = (("TauA", 83.63308, 22.01450), ("CygA", 299.86815, 40.73392), ("CasA", 350.85000, 58.81500),
         ("VirA", 187.70593, 12.39112))

_SB_RE = re.compile(r"_sb(\d{2})(?:_xy)?\.hdf5$")


def grid_freq() -> np.ndarray:
    return GRID_F0_HZ + GRID_DF_HZ * np.arange(GRID_NCHAN)


def _log_default(msg: str) -> None:
    print(f"[xyphase_solve {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def refant_index(name: int | str) -> int:
    """DSA-110 antenna name (1-based, as on the dish / CASA refant) -> G row index (uvh5 antenna number)."""
    return int(name) - 1


# =============================================================================================== file reading
def _sb_of(path: str) -> int | None:
    m = _SB_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else None


def _wgs84_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    la, lo = math.radians(lat_deg), math.radians(lon_deg)
    n = a / math.sqrt(1.0 - e2 * math.sin(la) ** 2)
    return np.array([(n + alt_m) * math.cos(la) * math.cos(lo), (n + alt_m) * math.cos(la) * math.sin(lo),
                     (n * (1.0 - e2) + alt_m) * math.sin(la)])


def read_uvh5(path: str, want_pols) -> dict:
    """One production / cross-hand uvh5 file: data (nt, nbl, nf, len(want_pols)) complex64 in FILE convention,
    flags, mjd (nt), a1/a2, freq, pt_dec (rad), antpos (ITRF, = antpos_itrf.npy of the templates)."""
    import h5py
    with h5py.File(path, "r") as h:
        H = h["Header"]
        nbl = int(H["Nbls"][()])
        nt = int(H["Ntimes"][()])
        a1 = H["ant_1_array"][()]
        a2 = H["ant_2_array"][()]
        if a1.size != nt * nbl or not (np.array_equal(a1.reshape(nt, nbl), np.broadcast_to(a1[:nbl], (nt, nbl)))
                                        and np.array_equal(a2.reshape(nt, nbl), np.broadcast_to(a2[:nbl], (nt, nbl)))):
            raise ValueError(f"{os.path.basename(path)}: rows are not time-major with a fixed baseline order")
        t = H["time_array"][()].reshape(nt, nbl)[:, 0]
        pols = [int(p) for p in H["polarization_array"][()]]
        try:
            pidx = [pols.index(int(p)) for p in want_pols]
        except ValueError:
            raise ValueError(f"{os.path.basename(path)}: polarisations {pols}, need {list(want_pols)}") from None
        fr = H["freq_array"][()].ravel()
        pt_dec = float(H["extra_keywords/phase_center_dec"][()])
        antpos = H["antenna_positions"][()] + _wgs84_ecef(float(H["latitude"][()]), float(H["longitude"][()]),
                                                          float(H["altitude"][()]))
        v = h["Data/visdata"][()].reshape(nt, nbl, fr.size, -1)
        fl = h["Data/flags"][()].reshape(nt, nbl, fr.size, -1)
    return dict(vis=v[..., pidx], flag=fl[..., pidx], mjd=t - 2400000.5, a1=a1[:nbl], a2=a2[:nbl], freq=fr,
                pt_dec=pt_dec, antpos=antpos, path=path)


def pair_files(files, xpol) -> list[tuple[str, list[str]]]:
    """[(production file, [cross-hand files of the same sub-band])] sorted by sub-band; xpol may be None."""
    xp = {}
    for f in xpol or []:
        xp.setdefault(_sb_of(f), []).append(f)
    out = []
    for f in sorted(files, key=lambda p: (_sb_of(p) if _sb_of(p) is not None else 99, p)):
        out.append((f, sorted(xp.get(_sb_of(f), []))))
    return out


def read_pair(prod: str, xpol_files, mapping: str = "expected") -> dict:
    """Production XX/YY + cross-hand XY/YX of one sub-band in the MS convention of xyphase (XX = conj(file XX);
    cross hands via ms_cross_from_file). Cross-hand integrations are matched to the production ones on time_array
    (|dt| < 0.25 integration; the two writers name files by wall clock, so names may differ by ~1 s and the files
    may even be offset: pass both neighbouring cross-hand files then). Unmatched cross hands are flagged.
    xpol_files empty -> XY = YX = 0 (I-only diagnostics)."""
    P = read_uvh5(prod, (-5, -6))
    nt, nbl, nf = P["vis"].shape[:3]
    xx, yy = np.conj(P["vis"][..., 0]), np.conj(P["vis"][..., 1])
    flag = P["flag"].any(axis=-1)
    fxy = np.zeros((nt, nbl, nf), np.complex64)
    fyx = np.zeros((nt, nbl, nf), np.complex64)
    have = np.zeros(nt, bool)
    tint = float(np.median(np.diff(P["mjd"]))) * 86400.0 if nt > 1 else 12.885
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(P["a1"], P["a2"]))}
    for xf in xpol_files or []:
        X = read_uvh5(xf, (-7, -8))
        if X["freq"].size != nf or np.abs(X["freq"] - P["freq"]).max() > 1e3:
            raise ValueError(f"{os.path.basename(xf)}: channels differ from {os.path.basename(prod)}")
        bidx = np.array([key.get((int(a), int(b)), -1) for a, b in zip(X["a1"], X["a2"])])
        okb = bidx >= 0
        for jt, tx in enumerate(X["mjd"]):
            d = np.abs(P["mjd"] - tx) * 86400.0
            it = int(np.argmin(d))
            if d[it] > 0.25 * tint or have[it]:
                continue
            have[it] = True
            fxy[it, bidx[okb]] = X["vis"][jt, okb, :, 0]
            fyx[it, bidx[okb]] = X["vis"][jt, okb, :, 1]
            flag[it, bidx[okb]] |= X["flag"][jt, okb].any(axis=-1)
            miss = np.ones(nbl, bool)
            miss[bidx[okb]] = False
            flag[it, miss] = True
    if xpol_files:
        flag[~have] = True
    xy, yx = ms_cross_from_file(fxy, fyx, mapping)
    return dict(xx=xx, yy=yy, xy=xy.astype(np.complex64), yx=yx.astype(np.complex64), flag=flag, mjd=P["mjd"],
                a1=P["a1"], a2=P["a2"], freq=P["freq"], pt_dec=P["pt_dec"], antpos=P["antpos"],
                n_matched=int(have.sum()) if xpol_files else 0, nt=nt, cross=bool(xpol_files))


# =============================================================================================== geometry / sources
def geometry(antpos, a1, a2, mjd, pt_dec_rad: float, ra_deg, dec_deg):
    """dw (nsrc, nt, nbl) metres = w towards each J2000 source minus the meridian fringe-stop w (msprep's
    rephase, blen = pos[a2] - pos[a1]); uvlen (nbl,) metres in the drift frame (for the |uv| cut)."""
    from .msprep import REFMJD, uvw_matrix
    blen = np.asarray(antpos)[a2] - np.asarray(antpos)[a1]
    Mm = uvw_matrix(REFMJD, "HADEC", 0.0, float(pt_dec_rad))
    w_m = blen @ Mm[2]
    uvlen = np.hypot(blen @ Mm[0], blen @ Mm[1])
    ra = np.atleast_1d(np.asarray(ra_deg, float))
    de = np.atleast_1d(np.asarray(dec_deg, float))
    dw = np.empty((ra.size, len(mjd), blen.shape[0]))
    for s in range(ra.size):
        for it, t in enumerate(mjd):
            M = uvw_matrix(float(t), "J2000", math.radians(ra[s]), math.radians(de[s]))
            dw[s, it] = blen @ M[2] - w_m
    return dw, uvlen


def field_centre(pt_dec_rad: float, mjd_mid: float) -> tuple[float, float]:
    """J2000 (ra, dec) deg of HADEC(0, pt_dec) at mjd_mid (msprep.meridian_j2000, as the I pipeline)."""
    from .msprep import meridian_j2000
    ra, de = meridian_j2000(float(pt_dec_rad), float(mjd_mid))
    return math.degrees(ra) % 360.0, math.degrees(de)


def _sep_deg(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = (np.radians(np.asarray(x, float)) for x in (ra1, dec1, ra2, dec2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def pb_mean(ra_deg, dec_deg, ra0_deg, dec0_deg, mjd, mjd_mid, fwhm_deg=3.4):
    """Gaussian PB at 1.405 GHz averaged over the chunk (the beam centre drifts in RA at the sidereal rate)."""
    from .common import pb_gauss
    ra_c = ra0_deg + (np.asarray(mjd, float) - mjd_mid) * SIDEREAL_DEG_PER_DAY
    r = _sep_deg(np.asarray(ra_deg, float)[..., None], np.asarray(dec_deg, float)[..., None], ra_c, dec0_deg)
    return pb_gauss(r, NU_REF_HZ, fwhm_deg).mean(axis=-1)


def _nvss(min_mjy: int):
    """common.nvss_catalog, with the h20 location as a fallback when DSART_SLOWTRANS_NVSS_DIR is unset."""
    from .common import nvss_catalog
    if not os.environ.get("DSART_SLOWTRANS_NVSS_DIR") and not os.path.isdir("/dataz/dsa110/operations/sky_monitor") \
            and os.path.isdir("/dataz/slowtrans/nvss"):
        os.environ["DSART_SLOWTRANS_NVSS_DIR"] = "/dataz/slowtrans/nvss"
    return nvss_catalog(min_mjy)


def select_field_sources(ra0, dec0, mjd, nsrc=10, min_app_jy=0.1, r_max_deg=2.5, min_sep_arcmin=2.0,
                         nvss_min_mjy=100, exclude=()) -> list[dict]:
    """Brightest apparent NVSS sources (>= nvss_min_mjy catalogue): app_jy = S_NVSS x mean PB over the chunk,
    r (chunk mid) <= r_max_deg; a source within min_sep_arcmin of a brighter selected one, or within 15' of one
    > 10x brighter (its pixel is dominated by that source's sidelobes), is skipped."""
    nv = _nvss(nvss_min_mjy)
    mid = float(np.mean(mjd))
    near = np.abs(nv["dec_deg"] - dec0) < r_max_deg + 1.0
    idx = np.where(near)[0]
    r = _sep_deg(nv["ra_deg"][idx], nv["dec_deg"][idx], ra0, dec0)
    idx, r = idx[r <= r_max_deg], r[r <= r_max_deg]
    pb = pb_mean(nv["ra_deg"][idx], nv["dec_deg"][idx], ra0, dec0, mjd, mid)
    app = nv["flux_mjy"][idx] / 1e3 * pb
    out = []
    for j in np.argsort(-app):
        if app[j] < min_app_jy or len(out) >= nsrc:
            break
        ra, de = float(nv["ra_deg"][idx[j]]), float(nv["dec_deg"][idx[j]])
        if any(_sep_deg(ra, de, s["ra_deg"], s["dec_deg"]) * 60.0 < min_sep_arcmin for s in out):
            continue
        if any(_sep_deg(ra, de, s["ra_deg"], s["dec_deg"]) * 60.0 < 15.0 and s["app_jy"] > 10.0 * app[j] for s in out):
            continue
        if any(_sep_deg(ra, de, x[0], x[1]) * 60.0 < min_sep_arcmin for x in exclude):
            continue
        nm = nv["name"][idx[j]]
        nm = nm.decode() if isinstance(nm, bytes) else str(nm)
        out.append(dict(name=nm.replace("NVSS ", ""), ra_deg=ra, dec_deg=de, nvss_mjy=float(nv["flux_mjy"][idx[j]]),
                        pb=float(pb[j]), app_jy=float(app[j]), r_deg=float(r[j])))
    return out


def calibrator_source(name: str, ra0, dec0, mjd) -> dict:
    c = CALIBRATORS.get(name.upper().replace(" ", ""))
    if c is None and name.upper().startswith(("J0521", "0521")):
        c = CALIBRATORS["3C138"]
    if c is None and name.upper().startswith(("J2253", "2253")):
        c = CALIBRATORS["3C454.3"]
    if c is None:
        raise ValueError(f"unknown calibrator {name!r}; known: {sorted(CALIBRATORS)}")
    pb = float(pb_mean(c["ra_deg"], c["dec_deg"], ra0, dec0, mjd, float(np.mean(mjd))))
    return dict(name=c["name"], ra_deg=c["ra_deg"], dec_deg=c["dec_deg"], nvss_mjy=None, pb=pb, app_jy=None,
                r_deg=float(_sep_deg(c["ra_deg"], c["dec_deg"], ra0, dec0)), calibrator=True)


def field_warnings(ra0, dec0, mjd_mid) -> list[str]:
    w = []
    for name, ra, de in ATEAM:
        s = float(_sep_deg(ra, de, ra0, dec0))
        if s < 10.0:
            w.append(f"{name} {s:.1f} deg from the field centre (A-team sidelobes; prefer another chunk)")
    try:
        from .common import sun_sep_deg
        s = sun_sep_deg(ra0, dec0, mjd_mid)
        if s < 20.0:
            w.append(f"Sun {s:.1f} deg from the field centre (solar emission is strongly circular)")
    except Exception:                       # noqa: BLE001 - astropy optional for this warning
        pass
    return w


def _gmst_deg(mjd) -> np.ndarray:
    d = np.asarray(mjd, float) - 51544.5
    return (280.46061837 + 360.98564736629 * d) % 360.0


def rank_fields(date: str, dec_deg: float = 16.25, nsrc: int = 10, step_min: float = 5.0, top: int = 12,
                lon_deg: float = -118.283, min_ateam_deg: float = 10.0, min_sun_deg: float = 20.0) -> list[dict]:
    """Which chunks of a UTC date suit the field method: for every step the meridian field (RA ~ LST; precession
    ignored, ~0.4 deg) at dec_deg, figure of merit = sqrt(sum app_jy^2) of the nsrc brightest NVSS x PB sources
    (the field leakage S/N scales with it); A-team / Sun within min_*_deg are skipped. Best first."""
    from .common import pb_gauss
    nv = _nvss(100)
    near = np.abs(nv["dec_deg"] - dec_deg) < 3.5
    ra_n, de_n, s_n = nv["ra_deg"][near], nv["dec_deg"][near], nv["flux_mjy"][near] / 1e3
    nm = nv["name"][near]
    mjd0 = (_dt.datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=_dt.timezone.utc)
            - _dt.datetime(1858, 11, 17, tzinfo=_dt.timezone.utc)).total_seconds() / 86400.0
    rows = []
    for k in range(int(round(1440.0 / step_min))):
        mjd = mjd0 + k * step_min / 1440.0
        ra0 = (_gmst_deg(mjd) + lon_deg) % 360.0
        ate = min(float(_sep_deg(r, d, ra0, dec_deg)) for _, r, d in ATEAM)
        try:
            from .common import sun_sep_deg
            sun = sun_sep_deg(ra0, dec_deg, mjd)
        except Exception:                   # noqa: BLE001
            sun = 180.0
        r = _sep_deg(ra_n, de_n, ra0, dec_deg)
        app = s_n * pb_gauss(r, NU_REF_HZ)
        o = np.argsort(-app)[:nsrc]
        b = nm[o[0]]
        rows.append(dict(utc=_mjd_to_iso(mjd), lst_h=ra0 / 15.0, fom_jy=float(np.sqrt(np.sum(app[o] ** 2))),
                         brightest=(b.decode() if isinstance(b, bytes) else str(b)).replace("NVSS ", ""),
                         brightest_app_jy=float(app[o[0]]), ateam_deg=ate, sun_deg=float(sun),
                         ok=bool(ate >= min_ateam_deg and sun >= min_sun_deg)))
    good = sorted([q for q in rows if q["ok"]], key=lambda q: -q["fom_jy"])
    return good[:top]


def calibrator_transit_utc(date: str, name: str = "3C138", lon_deg: float = -118.283) -> str:
    """UTC of the calibrator's meridian transit on a date (RA ~ LST; ~1 min)."""
    c = CALIBRATORS[name.upper()] if name.upper() in CALIBRATORS else CALIBRATORS[name]
    mjd0 = (_dt.datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=_dt.timezone.utc)
            - _dt.datetime(1858, 11, 17, tzinfo=_dt.timezone.utc)).total_seconds() / 86400.0
    t = np.linspace(mjd0, mjd0 + 1, 1441)
    h = ((_gmst_deg(t) + lon_deg - c["ra_deg"] + 180.0) % 360.0) - 180.0
    return _mjd_to_iso(float(t[np.argmin(np.abs(h))]))


# =============================================================================================== measurement
def _phasor(dw_k: np.ndarray, freq: np.ndarray) -> np.ndarray:
    """exp(+2 pi i dw nu / c) (K, nf) complex64: the rephase to a source applied to MS-convention data
    (msprep multiplies the uvh5 data by exp(-2 pi i dw / lambda) before conjugating)."""
    k2 = (2.0 * np.pi / C) * np.asarray(dw_k, float)
    f = np.asarray(freq, float)
    d = np.diff(f)
    if f.size > 2 and np.allclose(d, d[0], rtol=0, atol=1e-3):
        out = np.empty((k2.size, f.size), np.complex128)
        out[:, 0] = np.exp(1j * k2 * f[0])
        step = np.exp(1j * k2 * d[0])
        for c in range(1, f.size):
            np.multiply(out[:, c - 1], step, out=out[:, c])
    else:
        out = np.exp(1j * k2[:, None] * f[None, :])
    return out.astype(np.complex64)


def _freq_mask(freq, ranges_mhz) -> np.ndarray:
    from .msprep import freq_mask
    return freq_mask(freq, [list(r) for r in (ranges_mhz or [])])


def measure_block(xx, yy, xy, yx, flag, a1, a2, freq, dw, uvlen, G, GF, refant: int, *, minuv_m=50.0,
                  mask_mhz=DEFAULT_MASK_MHZ, clip=6.0, n_alt=3, cross=True) -> dict:
    """Per-source, per-channel phase-rotated averages of one block (e.g. one sub-band).

    xx, yy, xy, yx: (nt, nbl, nf) MS-convention products (xyphase conventions; read_pair gives them), flag
    (nt, nbl, nf); G, GF: bcal gains/flags on these channels (nant, nf, 2) (NOT yet re-referenced); dw
    (nsrc, nt, nbl), uvlen (nbl,). Returns SI, SU, SV (nsrc, nf) complex (real parts = image values), var (nf)
    (variance of one real component of S), kappa (nf) (channel noise / sub-band average), wsum, nvis,
    chan_bad (nf), and SUa/SVa for the first n_alt sources with the alternative cross-hand mapping."""
    nt, nbl, nf = xx.shape
    ns = dw.shape[0]
    a1 = np.asarray(a1)
    a2 = np.asarray(a2)
    Gr = rereference(np.asarray(G), refant)
    GF = np.asarray(GF, bool)
    badant = GF.any(axis=2)                                     # (nant, nf)
    chan_bad = _freq_mask(freq, mask_mhz) | badant[refant]
    good_bl = (a1 != a2) & (np.asarray(uvlen) >= minuv_m)
    m = ~np.asarray(flag, bool)
    m &= good_bl[None, :, None]
    m &= ~(badant[a1] | badant[a2])[None]
    m &= ~chan_bad[None, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        dxx = (Gr[a1, :, 0] * np.conj(Gr[a2, :, 0]))[None]
        dyy = (Gr[a1, :, 1] * np.conj(Gr[a2, :, 1]))[None]
        gxy, gyx = cross_gain_divisors(Gr, a1, a2)
        XX = xx / dxx
        YY = yy / dyy
        I = (0.5 * (XX + YY)).astype(np.complex64)
        if cross:
            XY = xy / gxy[None]
            YX = yx / gyx[None]
            U = (0.5 * (XY + YX)).astype(np.complex64)
            V = (-0.5j * (XY - YX)).astype(np.complex64)
            XYa = yx / gxy[None]                                # alternative mapping: the two cross hands swapped
            YXa = xy / gyx[None]
            Ua = (0.5 * (XYa + YXa)).astype(np.complex64)
            Va = (-0.5j * (XYa - YXa)).astype(np.complex64)
            del XY, YX, XYa, YXa
            n1, n2 = U, V
        else:
            U = V = Ua = Va = None
            Q = (0.5 * (XX - YY)).astype(np.complex64)          # noise proxy for I-only diagnostics
            n1 = n2 = Q
        del XX, YY
    m &= np.isfinite(I) & np.isfinite(n1) & np.isfinite(n2)
    # ---- visibility clip + per-baseline noise (cross hands are noise-dominated per visibility)
    a_n = np.maximum(np.abs(n1), np.abs(n2))
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                                  # all-masked channels
        s_c = np.nanmedian(np.where(m, a_n, np.nan).reshape(-1, nf), axis=0) / 1.1774  # per-component sigma
    s_c = np.where(np.isfinite(s_c) & (s_c > 0), s_c, np.inf)
    m1 = m & (a_n < 2.0 * clip * s_c[None, None, :])
    pw = 0.25 * (np.abs(n1) ** 2 + np.abs(n2) ** 2)              # per-component variance estimate per sample
    pw = np.where(m, pw, 0.0).astype(np.float32)

    def _sb2(mask):
        cnt = mask.sum(axis=(0, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(cnt > 0, (pw * mask).sum(axis=(0, 2)) / np.maximum(cnt, 1), np.nan)

    sb2 = _sb2(m1)
    med = np.nanmedian(sb2) if np.isfinite(sb2).any() else np.nan
    bad_b = ~np.isfinite(sb2) | (sb2 > 16.0 * med)
    m2 = m & ~bad_b[None, :, None]
    m2 &= a_n < clip * np.sqrt(np.where(np.isfinite(sb2), sb2, np.inf))[None, :, None]
    sb2 = _sb2(m2)
    wb = np.where(np.isfinite(sb2) & (sb2 > 0) & ~bad_b, 1.0 / np.where(sb2 > 0, sb2, 1.0), 0.0)
    W = (m2 * wb[None, :, None]).astype(np.float32)
    wsum = W.sum(axis=(0, 1)).astype(float)
    nvis = m2.sum(axis=(0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        kappa = np.where(nvis > 0, (W * pw).sum(axis=(0, 1)) / np.maximum(nvis, 1), np.nan)
        var = np.where(wsum > 0, kappa / wsum, np.inf)
    # ---- phase-rotated weighted means
    K = nt * nbl
    prods = [I] + ([U, V] if cross else [])
    X = np.stack([np.where(m2, p, 0) * W for p in prods]).reshape(len(prods), K, nf).astype(np.complex64)
    S = np.zeros((len(prods), ns, nf), np.complex128)
    na = min(n_alt, ns) if cross else 0
    Xa = (np.stack([np.where(m2, p, 0) * W for p in (Ua, Va)]).reshape(2, K, nf).astype(np.complex64)
          if na else None)
    Sa = np.zeros((2, na, nf), np.complex128)
    for s in range(ns):
        ph = _phasor(dw[s].reshape(K), freq)
        S[:, s] = np.einsum("pkc,kc->pc", X, ph)
        if s < na:
            Sa[:, s] = np.einsum("pkc,kc->pc", Xa, ph)
    with np.errstate(invalid="ignore", divide="ignore"):
        S /= np.where(wsum > 0, wsum, np.nan)[None, None, :]
        Sa /= np.where(wsum > 0, wsum, np.nan)[None, None, :]
    zero = np.zeros((ns, nf), np.complex128)
    return dict(SI=S[0], SU=S[1] if cross else zero, SV=S[2] if cross else zero, var=var, kappa=kappa, wsum=wsum,
                nvis=nvis, chan_bad=chan_bad | (wsum <= 0), SUa=Sa[0], SVa=Sa[1], n_bad_bl=int(bad_b.sum()),
                noise_bl_med=float(np.sqrt(med)) if np.isfinite(med) else None)


def flag_channels(kappa, wsum, chan_bad, nsig=5.0, min_excess=0.15) -> np.ndarray:
    """Band-level robust clip: noise (kappa) above the median by > nsig MAD and > min_excess, or weight < half
    the median. Returns the updated bad-channel mask."""
    bad = np.asarray(chan_bad, bool) | ~np.isfinite(kappa) | ~(np.asarray(wsum) > 0)
    ok = ~bad
    if ok.sum() < 8:
        return bad
    k = kappa[ok]
    med = np.median(k)
    mad = 1.4826 * np.median(np.abs(k - med))
    bad |= np.where(np.isfinite(kappa), kappa > med + max(nsig * mad, min_excess * med), True)
    bad |= np.asarray(wsum) < 0.5 * np.median(np.asarray(wsum)[ok])
    return bad


def _coherence_z(SU, SV, ok):
    """Robust coherence of phased cross-hand averages: a source's U/V sit in the REAL parts (image values), the
    imaginary parts are noise. z = ln(median(Re SU^2 + Re SV^2) / median(Im SU^2 + Im SV^2)) / (2.04 / sqrt(n))
    (~N(0,1) for pure noise). Self-normalised, so immune to the noise amplification of a wrong mapping."""
    o = ok & np.isfinite(SU) & np.isfinite(SV)
    n = int(o.sum())
    if n < 8:
        return None, n
    re = (np.real(SU) ** 2 + np.real(SV) ** 2)[o]
    im = (np.imag(SU) ** 2 + np.imag(SV) ** 2)[o]
    mi = float(np.median(im))
    if mi <= 0:
        return None, n
    return float(np.log(np.median(re) / mi) / (2.04 / math.sqrt(n))), n


def _block_mean(S, ok, nblk):
    """Mean of S (nsrc, nf) over blocks of nblk channels (ok channels only); NaN where a block has none."""
    ns, nf = S.shape
    if nblk <= 1 or nf % nblk:
        return np.where(ok, S, np.nan)
    o = np.broadcast_to(ok, S.shape) & np.isfinite(S)
    num = np.where(o, S, 0).reshape(ns, nf // nblk, nblk).sum(axis=2)
    cnt = o.reshape(ns, nf // nblk, nblk).sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)


def mapping_check(SU, SV, SUa, SVa, ok, nblk: int = 12) -> dict:
    """Coherence (_coherence_z) of the brightest sources' cross hands for the mapping used (z_expected when the
    measurement used 'expected') and the alternative (z_swapped). The wrong mapping leaves each baseline with the
    antennas' own X-Y phases and decorrelates (coherence factor ~0.01 from a bcal). Both are returned relative to the
    measurement's mapping: z_main / z_alt."""
    na = SUa.shape[0]
    if na == 0:
        return dict(z_main=None, z_alt=None, n=0)
    okk = np.broadcast_to(ok, SU.shape)[:na]
    B = [_block_mean(x, okk, nblk) for x in (SU[:na], SV[:na], SUa, SVa)]     # ~3-MHz blocks: sqrt(12) more S/N
    ob = np.isfinite(B[0]) & np.isfinite(B[2])
    zm, n = _coherence_z(B[0], B[1], ob)
    za, _ = _coherence_z(B[2], B[3], ob)
    return dict(z_main=zm, z_alt=za, n=n, block_chan=nblk)


def _named_check(mc: dict, main: str) -> dict:
    alt = "swapped" if main == "expected" else "expected"
    return dict(mc, **{f"z_{main}": mc.get("z_main"), f"z_{alt}": mc.get("z_alt")}, main=main)


def _pick_mapping(mc: dict) -> str | None:
    """'swapped' only if clearly more coherent; 'expected' if it is significant; None if undetermined."""
    ze, zs = mc.get("z_expected"), mc.get("z_swapped")
    if ze is None or zs is None:
        return None
    if zs > 5.0 and zs > 3.0 * max(ze, 1.0):
        return "swapped"
    if ze > 5.0:
        return "expected"
    return None


def measure_chunk(files, xpol, bcal: str | None, refant: int, *, kind: str = "field", calibrator: str | None = None,
                  nsrc: int = 10, min_app_jy: float = 0.1, r_max_deg: float = 2.5, minuv_m: float = 50.0,
                  mask_mhz=DEFAULT_MASK_MHZ, mapping: str = "auto", clip: float = 6.0, sources=None,
                  gains=None, geometry_fn=None, log=_log_default) -> dict:
    """Measure one chunk. kind 'field' (NVSS sources), 'calibrator' (CALIBRATORS[calibrator]), 'i_only' (no cross
    hands). sources / gains=(G, GF) / geometry_fn(antpos, a1, a2, mjd, pt_dec, ra, dec) override the NVSS
    selection, the bcal table and the casatools geometry (tests)."""
    T0 = time.time()
    pairs = pair_files(files, None if kind == "i_only" else xpol)
    if not pairs:
        raise ValueError("no production files")
    if kind != "i_only" and not all(x for _, x in pairs):
        miss = [os.path.basename(p) for p, x in pairs if not x]
        raise ValueError(f"no cross-hand file for {miss} (sub-band numbers are matched from the names)")
    want = "expected" if mapping == "auto" else mapping
    grid = grid_freq()
    nf = grid.size
    first = read_pair(pairs[0][0], pairs[0][1], want)
    mjd, a1, a2, pt_dec = first["mjd"], first["a1"], first["a2"], first["pt_dec"]
    mid = float(np.mean(mjd))
    ra0, dec0 = field_centre(first["pt_dec"], mid) if geometry_fn is None else (0.0, math.degrees(first["pt_dec"]))
    warn = field_warnings(ra0, dec0, mid) if geometry_fn is None else []
    for w in warn:
        log(f"WARNING: {w}")
    if sources is None:
        if kind == "calibrator" or (kind == "i_only" and calibrator):
            sources = [calibrator_source(calibrator, ra0, dec0, mjd)]
        else:
            sources = select_field_sources(ra0, dec0, mjd, nsrc=nsrc, min_app_jy=min_app_jy, r_max_deg=r_max_deg)
    if not sources:
        raise ValueError(f"no field source above {min_app_jy} Jy apparent within {r_max_deg} deg")
    if sources[0].get("calibrator") and sources[0]["pb"] < 0.3:
        w = (f"{sources[0]['name']} is {sources[0]['r_deg']:.1f} deg from the beam centre (mean PB "
             f"{sources[0]['pb']:.2f}): not its transit chunk?")
        warn.append(w)
        log(f"WARNING: {w}")
    ra = np.array([s["ra_deg"] for s in sources])
    de = np.array([s["dec_deg"] for s in sources])
    geo = geometry_fn or geometry
    nant = int(max(first["antpos"].shape[0], a1.max() + 1, a2.max() + 1))
    if gains is None:
        from .msprep import load_bcal
        G, GF, dead = load_bcal(bcal, grid, nant)
    else:
        G, GF = gains
        dead = []
    if GF[refant].all():
        raise ValueError(f"refant index {refant} (antenna {refant + 1}) is flagged in every channel of the bcal")
    log(f"{kind}: {len(pairs)} sub-bands, {len(sources)} sources (brightest {sources[0]['name']}), refant "
        f"{refant + 1} (index {refant}), field centre RA {ra0:.3f} Dec {dec0:.3f}, dead {dead}")
    T1 = time.time()
    dw, uvlen = geo(first["antpos"], a1, a2, mjd, first["pt_dec"], ra, de)
    T2 = time.time()
    ns = len(sources)
    out = dict(SI=np.full((ns, nf), np.nan + 0j), SU=np.full((ns, nf), np.nan + 0j), SV=np.full((ns, nf), np.nan + 0j),
               var=np.full(nf, np.inf), kappa=np.full(nf, np.nan), wsum=np.zeros(nf), nvis=np.zeros(nf, int),
               chan_bad=np.ones(nf, bool), SUa=np.full((min(3, ns), nf), np.nan + 0j),
               SVa=np.full((min(3, ns), nf), np.nan + 0j))
    sb_noise, sb_cidx, n_matched, used = {}, {}, {}, []
    from .msprep import channel_index
    for k, (pf, xf) in enumerate(pairs):
        d = first if k == 0 else read_pair(pf, xf, want)
        if k and not (np.array_equal(d["a1"], a1) and np.array_equal(d["a2"], a2)
                      and np.abs(d["mjd"] - mjd).max() * 86400.0 < 1.0):
            log(f"{os.path.basename(pf)}: times/baselines differ from the first sub-band; own geometry")
            dwk, uvk = geo(d["antpos"], d["a1"], d["a2"], d["mjd"], d["pt_dec"], ra, de)
        else:
            dwk, uvk = dw, uvlen
        cidx = channel_index(d["freq"], grid)
        b = measure_block(d["xx"], d["yy"], d["xy"], d["yx"], d["flag"], d["a1"], d["a2"], d["freq"], dwk, uvk,
                          G[:, cidx], GF[:, cidx], refant, minuv_m=minuv_m, mask_mhz=mask_mhz, clip=clip,
                          cross=d["cross"])
        for key in ("SI", "SU", "SV", "SUa", "SVa"):
            if b[key].shape[0] == out[key].shape[0]:
                out[key][:, cidx] = b[key]
        for key in ("var", "kappa", "wsum", "nvis", "chan_bad"):
            out[key][cidx] = b[key]
        sb = _sb_of(pf)
        sb_noise[sb] = b["noise_bl_med"]
        sb_cidx[sb] = cidx
        n_matched[sb] = d["n_matched"]
        used.append(pf)
        if d["cross"] and d["n_matched"] < d["nt"]:
            log(f"WARNING {os.path.basename(pf)}: only {d['n_matched']}/{d['nt']} integrations have cross hands")
        del d, b
    first = None
    T3 = time.time()
    bad = flag_channels(out["kappa"], out["wsum"], out["chan_bad"])
    nz = np.array([v for v in sb_noise.values() if v])
    for sb, v in sb_noise.items():                         # a whole sub-band twice as noisy as the rest
        if v and nz.size >= 4 and v > 2.0 * np.median(nz):
            bad[sb_cidx[sb]] = True
            log(f"sub-band {sb}: noise {v:.3g} > 2 x median {np.median(nz):.3g}: flagged")
    chan_ok = ~bad
    meas = dict(kind=kind, freq=grid, SI=out["SI"], SU=out["SU"], SV=out["SV"], var=out["var"], kappa=out["kappa"],
                wsum=out["wsum"], nvis=out["nvis"], chan_ok=chan_ok, sources=sources, refant=int(refant),
                refant_name=str(refant + 1), bcal=bcal, files=[os.path.abspath(f) for f in used],
                xpol=[os.path.abspath(f) for _, xl in pairs for f in xl], mjd=[float(x) for x in mjd], mjd_mid=mid,
                utc_mid=_mjd_to_iso(mid), field_ra_deg=ra0, field_dec_deg=dec0, pt_dec_deg=math.degrees(pt_dec),
                dead_ants=list(dead), warnings=warn, mapping=want,
                calibrator=calibrator if kind == "calibrator" else None, minuv_m=minuv_m,
                mask_mhz=[list(map(float, r)) for r in (mask_mhz or [])], n_matched=n_matched,
                timings=dict(read_setup=round(T1 - T0, 1), geometry=round(T2 - T1, 1), measure=round(T3 - T2, 1)))
    if kind != "i_only":
        mc = _named_check(mapping_check(out["SU"], out["SV"], out["SUa"], out["SVa"], chan_ok), want)
        mc["chosen"] = _pick_mapping(mc)
        meas["mapping_check"] = mc
        log(f"cross-hand mapping check: coherence z = {_fmt(mc['z_expected'])} (expected) vs "
            f"{_fmt(mc['z_swapped'])} (swapped) -> {mc['chosen'] or 'undetermined'}")
        if mapping == "auto" and mc["chosen"] == "swapped" and want != "swapped":
            log("WARNING: the cross-hand file labels look REVERSED relative to slow_corr_kernel; re-measuring with "
                "mapping='swapped' (check the xpol writer)")
            return measure_chunk(files, xpol, bcal, refant, kind=kind, calibrator=calibrator, nsrc=nsrc,
                                 min_app_jy=min_app_jy, r_max_deg=r_max_deg, minuv_m=minuv_m, mask_mhz=mask_mhz,
                                 mapping="swapped", clip=clip, sources=sources, gains=gains, geometry_fn=geometry_fn,
                                 log=log)
    meas["timings"]["total"] = round(time.time() - T0, 1)
    log(f"measured in {meas['timings']['total']} s ({chan_ok.sum()} of {nf} channels usable)")
    return meas


def _median_or_none(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def _fmt(x, f="{:.1f}") -> str:
    return "n/a" if x is None else f.format(x)


def _mjd_to_iso(mjd: float) -> str:
    t = _dt.datetime(1858, 11, 17, tzinfo=_dt.timezone.utc) + _dt.timedelta(days=float(mjd))
    return t.strftime("%Y-%m-%dT%H:%M:%S")


def measurement_from_block(blk: dict, freq, refant: int, sources, kind="field", **meta) -> dict:
    """A measurement dict (as measure_chunk returns) from one measure_block result on the given channels."""
    chan_ok = ~flag_channels(blk["kappa"], blk["wsum"], blk["chan_bad"])
    m = dict(kind=kind, freq=np.asarray(freq, float), SI=blk["SI"], SU=blk["SU"], SV=blk["SV"], var=blk["var"],
             kappa=blk["kappa"], wsum=blk["wsum"], nvis=blk["nvis"], chan_ok=chan_ok, sources=list(sources),
             refant=int(refant), refant_name=str(refant + 1), mapping="expected")
    m["mapping_check"] = _named_check(mapping_check(blk["SU"], blk["SV"], blk["SUa"], blk["SVa"], chan_ok), "expected")
    m.update(meta)
    return m


# ----------------------------------------------------------------------------------------------- persistence
_ARR = ("freq", "SI", "SU", "SV", "var", "kappa", "wsum", "nvis", "chan_ok")


def save_meas(path: str, meas: dict) -> str:
    meta = {k: v for k, v in meas.items() if k not in _ARR}
    tmp = path + ".tmp.npz"
    np.savez(tmp, meta=json.dumps(meta, default=_json_default), **{k: np.asarray(meas[k]) for k in _ARR})
    os.replace(tmp, path)
    return path


def load_meas(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        m = json.loads(str(z["meta"]))
        for k in _ARR:
            m[k] = z[k]
    m["_path"] = path
    return m


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# =============================================================================================== solve
def _stack(meas_list):
    freq = np.asarray(meas_list[0]["freq"], float)
    refs = {int(m["refant"]) for m in meas_list}
    if len(refs) != 1:
        raise ValueError(f"measurements with different refants {sorted(refs)} cannot be combined")
    maps = {m.get("mapping", "expected") for m in meas_list}
    if len(maps) != 1:
        raise ValueError(f"measurements with different cross-hand mappings {sorted(maps)}")
    Ps, Vs, Os, Is = [], [], [], []
    for m in meas_list:
        if np.asarray(m["freq"]).shape != freq.shape or np.abs(np.asarray(m["freq"]) - freq).max() > 1e3:
            raise ValueError("measurements on different channel grids")
        P = np.real(m["SU"]) + 1j * np.real(m["SV"])
        var = np.broadcast_to(np.asarray(m["var"], float), P.shape)
        ok = np.broadcast_to(np.asarray(m["chan_ok"], bool), P.shape) & np.isfinite(P) & np.isfinite(var) & (var > 0)
        Ps.append(np.where(ok, P, 0))
        Vs.append(np.where(ok, var, 1.0))
        Os.append(ok)
        Is.append(np.where(ok, np.real(m["SI"]), 0.0))
    return freq, np.vstack(Ps), np.vstack(Vs), np.vstack(Os), np.vstack(Is), refs.pop(), maps.pop()


def quad_terms(P, var, ok):
    """Per channel: z = sum w P^2, T = sum w |P|^2, Nb = noise part of T (= 2 per source), vz = var(z)."""
    w = ok / var
    a2 = np.abs(P) ** 2
    z = np.sum(w * P ** 2, axis=0)
    T = np.sum(w * a2, axis=0)
    Nb = 2.0 * ok.sum(axis=0)
    vz = np.sum(ok * (8.0 * np.maximum(a2 - 2.0 * var, 0.0) / var + 8.0), axis=0)
    return z, T, Nb, vz


def block_terms(freq, P, var, ok, tau: float, ncoh: int) -> dict:
    """Quadratic-form terms of COHERENT block averages: per source, P is averaged (weights 1/var) over ncoh
    consecutive channels after removing the trial delay inside the block (exp(-2 pi i (nu - nu_b) tau)), i.e. the
    V/U "image" of a block of channels, and then squared: z_b = sum_s P_b^2 / var_b (phase 2 phi(nu_b)), T_b, Nb_b,
    vz_b. ncoh = 1 is the per-channel form (quad_terms). Assumes the leakage vector is constant within a block
    (D-terms are smooth over a 12-MHz sub-band)."""
    Ns, nf = P.shape
    if nf % ncoh:
        raise ValueError(f"ncoh {ncoh} does not divide {nf} channels")
    nb = nf // ncoh
    f = np.asarray(freq, float)
    fb = f.reshape(nb, ncoh).mean(axis=1)
    w = np.where(ok, 1.0 / var, 0.0)
    rot = np.exp(-2j * np.pi * (f - np.repeat(fb, ncoh)) * tau)
    sw = w.reshape(Ns, nb, ncoh).sum(axis=2)
    okb = sw > 0
    Pb = (w * P * rot[None]).reshape(Ns, nb, ncoh).sum(axis=2) / np.where(okb, sw, 1.0)
    vb = np.where(okb, 1.0 / np.where(okb, sw, 1.0), 1.0)
    a2 = np.abs(Pb) ** 2
    z = np.sum(np.where(okb, sw * Pb ** 2, 0), axis=0)
    T = np.sum(np.where(okb, sw * a2, 0.0), axis=0)
    Nb = 2.0 * okb.sum(axis=0)
    vz = np.sum(np.where(okb, 8.0 * np.maximum(a2 - 2.0 * vb, 0.0) / vb + 8.0, 0.0), axis=0)
    return dict(fb=fb, c0=np.arange(nb) * ncoh, ncoh=ncoh, z=z, T=T, Nb=Nb, vz=vz, use=okb.any(axis=0) & (vz > 0))


def vpower_min(z, T) -> tuple:
    """Closed form for one group: (phi_min (rad, mod pi), min/max ratio)."""
    return 0.5 * np.angle(z), (T - np.abs(z)) / (T + np.abs(z))


def _refine(amp, t0, step):
    tt = t0 + np.linspace(-1.5 * step, 1.5 * step, 61)
    aa = np.array([amp(t) for t in tt])
    j = int(np.clip(np.argmax(aa), 1, tt.size - 2))
    y0, y1, y2 = aa[j - 1], aa[j], aa[j + 1]
    den = y0 - 2 * y1 + y2
    return float(tt[j] + (0.5 * (y0 - y2) / den * (tt[1] - tt[0]) if den < 0 else 0.0))


def fit_delay(freq, z, max_delay_ns: float | None = None, nu_ref: float = NU_REF_HZ, pad: int = 16) -> dict:
    """Per-channel form: maximise |sum_c z_c exp(-4 pi i nu_c tau)| (the least-V-power fit of phi = phi0 + 2 pi nu
    tau, mod pi), zero-padded FFT + refinement."""
    f = np.asarray(freq, float)
    df = float(np.median(np.diff(np.sort(f))))
    n = np.rint((f - f.min()) / df).astype(int)
    N = int(n.max()) + 1
    zz = np.zeros(N, complex)
    np.add.at(zz, n, z)
    M = pad * (1 << int(math.ceil(math.log2(N))))
    F = np.fft.fft(zz, M)
    k = np.arange(M)
    tau = (np.where(k < M // 2, k, k - M) / M) / (2.0 * df)
    A = np.abs(F)
    if max_delay_ns:
        A = np.where(np.abs(tau) <= max_delay_ns * 1e-9, A, 0.0)

    def amp(t):
        return np.abs(np.sum(z * np.exp(-4j * np.pi * (f - nu_ref) * t)))

    t_best = _refine(amp, tau[int(np.argmax(A))], 1.0 / (2.0 * df * M))
    s = np.sum(z * np.exp(-4j * np.pi * (f - nu_ref) * t_best))
    phi_ref = 0.5 * float(np.angle(s))
    o = np.argsort(tau)
    return dict(tau_s=t_best, phi_ref=phi_ref, nu_ref=nu_ref,
                phi0=float(np.angle(np.exp(2j * (phi_ref - 2 * np.pi * nu_ref * t_best)))) / 2.0,
                peak=float(np.abs(s)), spec_tau_s=tau[o], spec_amp=np.abs(F)[o], tau_range_s=float(1.0 / (4.0 * df)))


def fit_delay_coherent(freq, P, var, ok, ncoh: int, max_delay_ns: float | None = None, nu_ref: float = NU_REF_HZ,
                       step_ns: float = 0.5) -> dict:
    """Block-coherent form: maximise |F(tau)|, F = sum_b z_b(tau) exp(-4 pi i (nu_b - nu_ref) tau) with z_b from
    block_terms, = exp(4 pi i nu_ref tau) sum_{s,b} (sum_{c in b} w P exp(-2 pi i nu_c tau))^2 / sw_{s,b}
    (one batched matrix product per tau chunk) on a step_ns grid over |tau| < 1/(4 df), then refined."""
    f = np.asarray(freq, float)
    Ns, nf = P.shape
    nb = nf // ncoh
    df = float(np.median(np.diff(np.sort(f))))
    tmax = 1.0 / (4.0 * df)
    if max_delay_ns:
        tmax = min(tmax, max_delay_ns * 1e-9)
    taus = np.arange(-tmax, tmax, step_ns * 1e-9)
    w = np.where(ok, 1.0 / var, 0.0)
    X = (w * P).reshape(Ns, nb, ncoh).transpose(1, 0, 2)                  # (nb, Ns, ncoh)
    sw = w.reshape(Ns, nb, ncoh).sum(axis=2).T                             # (nb, Ns)
    isw = np.where(sw > 0, 1.0 / np.where(sw > 0, sw, 1.0), 0.0)[..., None]
    fr = f.reshape(nb, ncoh)
    F = np.empty(taus.size, complex)
    for i in range(0, taus.size, 512):
        t = taus[i:i + 512]
        E = np.exp(-2j * np.pi * fr[:, :, None] * t[None, None, :])        # (nb, ncoh, nt)
        Y = np.matmul(X, E)                                                # (nb, Ns, nt)
        F[i:i + 512] = np.sum(Y ** 2 * isw, axis=(0, 1)) * np.exp(4j * np.pi * nu_ref * t)

    def val(tt):
        Y = np.einsum("bsc,bc->bs", X, np.exp(-2j * np.pi * fr * tt))
        return np.sum(Y ** 2 * isw[..., 0]) * np.exp(4j * np.pi * nu_ref * tt)

    t_best = _refine(lambda tt: abs(val(tt)), taus[int(np.argmax(np.abs(F)))], step_ns * 1e-9)
    s = val(t_best)
    phi_ref = 0.5 * float(np.angle(s))
    return dict(tau_s=t_best, phi_ref=phi_ref, nu_ref=nu_ref,
                phi0=float(np.angle(np.exp(2j * (phi_ref - 2 * np.pi * nu_ref * t_best)))) / 2.0,
                peak=float(abs(s)), spec_tau_s=taus, spec_amp=np.abs(F), tau_range_s=float(1.0 / (4.0 * df)))


def model_phi(freq, fit: dict) -> np.ndarray:
    """Continuous phi(nu) = phi_ref + 2 pi (nu - nu_ref) tau (a representative of the mod-pi class)."""
    return fit["phi_ref"] + 2.0 * np.pi * (np.asarray(freq, float) - fit["nu_ref"]) * fit["tau_s"]


def group_edges(nchan: int, ngroups: int) -> list[tuple[int, int]]:
    e = np.linspace(0, nchan, ngroups + 1).round().astype(int)
    return [(int(e[i]), int(e[i + 1])) for i in range(ngroups)]


def group_stats(freq, bt: dict, fit: dict, ngroups: int) -> list[dict]:
    """Per channel group (blocks of bt inside it): residual of the V-power minimum about the model, its error,
    S/N, and the V-power min/max ratio (raw and noise-debiased)."""
    out = []
    phim = model_phi(bt["fb"], fit)
    for g, (c0, c1) in enumerate(group_edges(freq.size, ngroups)):
        sel = (bt["c0"] >= c0) & (bt["c0"] < c1) & bt["use"]
        d = dict(group=g, c0=c0, c1=c1, f_lo_hz=float(freq[c0]), f_hi_hz=float(freq[c1 - 1]),
                 n_chan=int(sel.sum()) * int(bt["ncoh"]))
        if not sel.any() or bt["vz"][sel].sum() <= 0:
            d.update(f_mid_hz=float(freq[c0:c1].mean()), phi_rad=None, phi_err_rad=None, resid_rad=None, snr=0.0,
                     ratio=None, ratio_debiased=None, used=False, reason="no data")
            out.append(d)
            continue
        zg = np.sum(bt["z"][sel] * np.exp(-2j * phim[sel]))
        Tg, Nbg, vzg = float(bt["T"][sel].sum()), float(bt["Nb"][sel].sum()), float(bt["vz"][sel].sum())
        wf = np.abs(bt["z"][sel]) + 1e-30
        fmid = float(np.sum(bt["fb"][sel] * wf) / np.sum(wf))
        dphi = 0.5 * float(np.angle(zg))
        snr = float(np.abs(zg) / math.sqrt(vzg / 2.0))
        sig = float(min(0.5 / max(snr, 1e-9), math.pi / math.sqrt(12.0)))
        ratio = float((Tg - abs(zg)) / (Tg + abs(zg))) if Tg > 0 else None
        Td = Tg - Nbg
        ratio_d = float(max(Td - abs(zg), 0.0) / (Td + abs(zg))) if Td + abs(zg) > 0 else None
        d.update(f_mid_hz=fmid, phi_rad=float(model_phi(fmid, fit)) + dphi, phi_err_rad=sig, resid_rad=dphi, snr=snr,
                 ratio=ratio, ratio_debiased=ratio_d, used=True, reason="")
        out.append(d)
    return out


def _wls_line(groups, nu_ref):
    """Weighted fit resid = a + 2 pi b (f - nu_ref) over used groups -> (a, b, sig_a, sig_b, chi2_red, n)."""
    g = [x for x in groups if x["used"] and x["snr"] >= 3.0]
    if len(g) < 3:
        return None
    x = np.array([q["f_mid_hz"] - nu_ref for q in g])
    y = np.array([q["resid_rad"] for q in g])
    w = 1.0 / np.array([q["phi_err_rad"] for q in g]) ** 2
    A = np.vstack([np.ones_like(x), 2 * np.pi * x]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    p = cov @ (A.T @ (w * y))
    chi2 = float(np.sum(w * (y - A @ p) ** 2))
    dof = max(len(g) - 2, 1)
    return dict(a=float(p[0]), b=float(p[1]), sig_a=float(math.sqrt(cov[0, 0])), sig_b=float(math.sqrt(cov[1, 1])),
                chi2_red=chi2 / dof, n=len(g),
                resid_rms=float(math.sqrt(np.sum(w * y ** 2) / np.sum(w))))


def _ncoh_for(nf: int, ngroups: int, ncoh: int) -> int:
    gsz = nf // ngroups
    return math.gcd(gsz, max(1, min(int(ncoh), gsz)))


def solve(meas_list, groups="auto", phi_mode: str = "model", max_delay_ns: float | None = None, reject: bool = True,
          ncoh: int = 48, log=_log_default) -> tuple[dict, dict]:
    """Field minimisation over all sources of all measurements -> (table dict, diagnostics dict).
    ncoh: channels averaged coherently (after the trial delay) before squaring: 48 = per-sub-band V/U images
    (default; ~sqrt(48) more S/N per source than per-channel squares when the field is weak), 1 = per channel."""
    freq, P, var, ok, Iv, refant, mapping = _stack(meas_list)
    nf = freq.size
    if any(m.get("kind") == "calibrator" for m in meas_list):
        log("WARNING: a calibrator measurement is included in the field solve (its own linear polarisation then "
            "drives phi); pass it as --cal-meas for the branch check instead")
    ok = ok.copy()
    if ok.any(axis=0).sum() < 16:
        raise ValueError(f"only {int(ok.any(axis=0).sum())} usable channels")
    rejected = []
    cand = [16, 32, 64, 128] if groups == "auto" else [int(groups)]
    ncoh = math.gcd(nf, max(1, int(ncoh)))
    for it in range(4):
        if ncoh == 1:
            z, T, Nb, vz = quad_terms(P, var, ok)
            fit = fit_delay(freq, np.where(ok.any(axis=0), z, 0), max_delay_ns)
        else:
            fit = fit_delay_coherent(freq, P, var, ok, ncoh, max_delay_ns)
        best = None
        for ng in cand:
            bt = block_terms(freq, P, var, ok, fit["tau_s"], _ncoh_for(nf, ng, ncoh))
            gs = group_stats(freq, bt, fit, ng)
            errs = [q["phi_err_rad"] for q in gs if q["used"]]
            med = float(np.median(errs)) if errs else np.inf
            if best is None or med <= math.radians(5.0):
                best = (ng, gs, med, bt)
        ngroups, gs, _, bt = best
        if not reject or it == 3:
            break
        bad = [q for q in gs if q["used"] and q["snr"] >= 3.0
               and abs(q["resid_rad"]) > max(5.0 * q["phi_err_rad"], math.radians(20.0))]
        if not bad:
            break
        for q in bad:
            ok[:, q["c0"]:q["c1"]] = False
            rejected.append(dict(f_lo_hz=q["f_lo_hz"], f_hi_hz=q["f_hi_hz"], resid_deg=math.degrees(q["resid_rad"]),
                                 snr=q["snr"]))
        log(f"rejected {len(bad)} group(s) off the model: " +
            ", ".join(f"{q['f_lo_hz'] / 1e6:.1f}-{q['f_hi_hz'] / 1e6:.1f} MHz ({math.degrees(q['resid_rad']):+.0f} deg)"
                      for q in bad))
    use = ok.any(axis=0)
    btot = block_terms(freq, P, var, ok, fit["tau_s"], ncoh)
    z, T, Nb, vz = btot["z"], btot["T"], btot["Nb"], btot["vz"]
    phim_b = model_phi(btot["fb"], fit)
    # group leakage vectors (phi = 0 frame, per unit apparent I) for the calibrator check
    w = ok / var
    for q in gs:
        sl = slice(q["c0"], q["c1"])
        num = np.sum((w * P * Iv)[:, sl][:, use[sl]])
        den = np.sum((w * Iv ** 2)[:, sl][:, use[sl]])
        L = num / den if den > 0 else 0j
        q["leak_re"], q["leak_im"] = float(np.real(L)), float(np.imag(L))
        with np.errstate(invalid="ignore", divide="ignore"):
            fr = np.abs(P[:, sl]) / np.where(Iv[:, sl] > 0, Iv[:, sl], np.nan)
        fr = fr[ok[:, sl] & use[sl][None, :]]
        q["leak_frac_median"] = float(np.nanmedian(fr)) if fr.size else None
        if q["phi_rad"] is not None:
            Lr = L * np.exp(-1j * q["phi_rad"])
            q["leak_u"], q["leak_v"] = float(np.real(Lr)), float(np.imag(Lr))
    line = _wls_line(gs, fit["nu_ref"])
    tau_err = (line["sig_b"] * max(1.0, math.sqrt(line["chi2_red"]))) if line else None
    phi_err = (line["sig_a"] * max(1.0, math.sqrt(line["chi2_red"]))) if line else None
    phi = model_phi(freq, fit)
    if phi_mode == "group":
        gu = [q for q in gs if q["used"] and q["snr"] >= 3.0]
        if gu:
            phi = phi + np.interp(freq, [q["f_mid_hz"] for q in gu], [q["resid_rad"] for q in gu])
    elif phi_mode != "model":
        raise ValueError(f"phi_mode {phi_mode!r} (model|group)")
    ub = btot["use"]
    ztot = np.sum(np.where(ub, z * np.exp(-2j * phim_b), 0))
    Ttot = float(np.sum(np.where(ub, T, 0)))
    Nbtot = float(np.sum(np.where(ub, Nb, 0)))
    snr_tot = float(abs(ztot) / math.sqrt(max(np.sum(np.where(ub, vz, 0)), 1e-30) / 2.0))
    fitd = dict(tau_ns=fit["tau_s"] * 1e9, tau_err_ns=None if tau_err is None else tau_err * 1e9,
                phi0_rad=fit["phi0"], phi0_deg=math.degrees(fit["phi0"]), phi0_note="phi at nu = 0, mod pi",
                phi_ref_rad=fit["phi_ref"], phi_ref_deg=math.degrees(fit["phi_ref"]),
                phi_ref_err_deg=None if phi_err is None else math.degrees(phi_err), nu_ref_hz=fit["nu_ref"],
                chi2_red=None if line is None else line["chi2_red"],
                resid_rms_deg=None if line is None else math.degrees(line["resid_rms"]),
                n_groups=ngroups, n_groups_used=sum(1 for q in gs if q["used"]), n_channels_used=int(use.sum()),
                ncoh=int(ncoh),
                n_sources=int(ok.any(axis=1).sum()), snr_total=snr_tot,
                vpower_ratio_total=float((Ttot - abs(ztot)) / (Ttot + abs(ztot))) if Ttot > 0 else None,
                vpower_ratio_total_debiased=float(max(Ttot - Nbtot - abs(ztot), 0) / (Ttot - Nbtot + abs(ztot)))
                if Ttot - Nbtot + abs(ztot) > 0 else None,
                delay_search_ns=[-fit["tau_range_s"] * 1e9, fit["tau_range_s"] * 1e9], rejected_groups=rejected,
                reliable=bool(snr_tot >= MIN_SNR_TOTAL),
                leak_frac_field=_median_or_none([math.hypot(q["leak_re"], q["leak_im"]) for q in gs if q["used"]]),
                reliable_note=f"total S/N >= {MIN_SNR_TOTAL:g} (synthetic tests: S/N 6-9 -> phase 2-4 deg, delay "
                              "< 0.1 ns; S/N ~3 is noise and the delay search locks on a noise peak)")
    inputs = [{k: m.get(k) for k in ("kind", "utc_mid", "mjd_mid", "files", "xpol", "bcal", "field_ra_deg",
                                     "field_dec_deg", "dead_ants", "warnings", "mapping_check", "calibrator",
                                     "_path", "sources")} for m in meas_list]
    tab = dict(refant=int(refant), refant_name=str(refant + 1), freq_hz=freq, phi_rad=phi, method=METHOD,
               phi_mode=phi_mode, phi_mod="pi: phi and phi + pi differ only in the sign of V (handedness not fixed)",
               cross_mapping=mapping,
               convention="xyphase (MS = conj(uvh5); cross hands via xyphase.ms_cross_from_file(cross_mapping)); "
                          "XY_cal = XY / (g_x1 conj g_y2) exp(-i phi), YX_cal = YX / (g_y1 conj g_x2) exp(+i phi), "
                          "gains re-referenced to refant (xyphase.rereference)",
               valid_for="any bcal re-referenced to refant",
               created_utc=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               fit=fitd, groups=gs, inputs=inputs,
               branch=dict(resolved=False, shift_deg=0.0,
                           note="field minimisation: phi_true if the field leakage is U-like (real D-terms), "
                                "phi_true +- 90 deg if V-like (imaginary D-terms); confirm with --calibrator 3C138"),
               code=dict(module="dsart.slowtrans.xyphase_solve", version=VERSION))
    diag = dict(freq=freq, blocks=btot, use=use, fit=fit, P=P, var=var, ok=ok, I=Iv)
    log(f"fit: tau = {fitd['tau_ns']:.3f}" + (f" +- {fitd['tau_err_ns']:.3f}" if tau_err else "") +
        f" ns, phi(1405 MHz) = {fitd['phi_ref_deg']:.1f}" + (f" +- {fitd['phi_ref_err_deg']:.1f}" if phi_err else "") +
        f" deg (mod 180), {ngroups} groups, resid rms " +
        (f"{fitd['resid_rms_deg']:.1f} deg, chi2_red {fitd['chi2_red']:.2f}" if line else "n/a") +
        f", total S/N {snr_tot:.0f}, V-power min/max {fitd['vpower_ratio_total']:.3f}, field leakage |P|/I "
        f"{_fmt(fitd['leak_frac_field'] and 100 * fitd['leak_frac_field'], '{:.2f}')} %")
    if not fitd["reliable"]:
        log(f"WARNING: total S/N {snr_tot:.1f} < {MIN_SNR_TOTAL:g}: NOT a measurement (too little field leakage "
            "signal). Use brighter fields (--rank-fields) and/or --combine several chunks")
    return tab, diag


# =============================================================================================== calibrator check
def _phi_grid(tab: dict, freq) -> np.ndarray:
    from .xyphase import phi_on_grid
    return phi_on_grid(tab, freq)


def _leak_on_grid(tab: dict, freq) -> np.ndarray:
    L = np.zeros(np.asarray(freq).size, complex)
    for q in tab.get("groups") or []:
        if q.get("leak_re") is None:
            continue
        sel = (freq >= q["f_lo_hz"] - 1.0) & (freq <= q["f_hi_hz"] + 1.0)
        L[sel] = q["leak_re"] + 1j * q["leak_im"]
    return L


def calibrator_check(cal: dict, tab: dict, src: int = 0, leak_correct: bool = True) -> dict:
    """U and V of the calibrator at the table's phi and at phi + 90 deg, per group and band-averaged, and Delta =
    the extra rotation that puts its (leakage-corrected) polarised flux into U. Verdict: |Delta| <= 30 deg
    'confirmed', >= 60 deg 'shift_90', else 'inconclusive'; S/N < 5 -> 'inconclusive (low S/N)'."""
    freq = np.asarray(cal["freq"], float)
    if np.abs(freq - np.asarray(tab["freq_hz"], float)).max() > 1e3:
        raise ValueError("calibrator measurement and table on different grids")
    if int(cal["refant"]) != int(tab["refant"]):
        raise ValueError(f"calibrator refant {cal['refant']} != table refant {tab['refant']}")
    if cal.get("mapping", "expected") != tab.get("cross_mapping", "expected"):
        raise ValueError("calibrator measurement and table use different cross-hand mappings")
    P = np.real(cal["SU"][src]) + 1j * np.real(cal["SV"][src])
    I = np.real(cal["SI"][src])
    var = np.asarray(cal["var"], float)
    ok = np.asarray(cal["chan_ok"], bool) & np.isfinite(P) & np.isfinite(var) & (var > 0) & np.isfinite(I)
    P, I, var = np.where(ok, P, 0), np.where(ok, I, 0.0), np.where(ok, var, 1.0)
    phi = _phi_grid(tab, freq)
    L = _leak_on_grid(tab, freq) if leak_correct else np.zeros(freq.size, complex)
    out = dict(source=(cal.get("sources") or [{}])[src].get("name"), leak_corrected=bool(leak_correct))
    for tag, Pc in (("raw", P), ("corrected", P - L * I)):
        R = Pc * np.exp(-1j * phi)
        w = np.where(ok, 1.0 / np.where(ok, var, 1.0), 0.0)
        zc = np.sum(w * R ** 2)
        vz = np.sum(ok * (8.0 * np.maximum(np.abs(R) ** 2 - 2 * var, 0) / np.where(ok, var, 1.0) + 8.0))
        snr = float(abs(zc) / math.sqrt(vz / 2.0)) if vz > 0 else 0.0
        sw = w.sum()
        Ub, Vb, Ib = (float(np.sum(w * x) / sw) if sw > 0 else float("nan") for x in (R.real, R.imag, I))
        out[tag] = dict(delta_deg=math.degrees(0.5 * float(np.angle(zc))), snr=snr, I=Ib, U=Ub, V=Vb,
                        U_over_I=Ub / Ib if Ib else None, V_over_I=Vb / Ib if Ib else None,
                        P_over_I=float(math.hypot(Ub, Vb) / Ib) if Ib else None,
                        at_phi_plus_90=dict(U=Vb, V=-Ub))
    groups = []
    for q in tab.get("groups") or []:
        sel = ok & (freq >= q["f_lo_hz"] - 1.0) & (freq <= q["f_hi_hz"] + 1.0)
        if not sel.any():
            continue
        w = 1.0 / var[sel]
        Pc = (P - L * I)[sel] if leak_correct else P[sel]
        R = Pc * np.exp(-1j * phi[sel])
        Ig = float(np.sum(w * I[sel]) / w.sum())
        Ug, Vg = float(np.sum(w * R.real) / w.sum()), float(np.sum(w * R.imag) / w.sum())
        Rr = P[sel] * np.exp(-1j * phi[sel])
        groups.append(dict(f_mid_hz=float(freq[sel].mean()), I=Ig, U=Ug, V=Vg, U_raw=float(np.sum(w * Rr.real) / w.sum()),
                           V_raw=float(np.sum(w * Rr.imag) / w.sum()), err=float(1.0 / math.sqrt(w.sum())),
                           delta_deg=math.degrees(0.5 * float(np.angle(np.sum(w * R ** 2))))))
    out["groups"] = groups
    c = out["corrected" if leak_correct else "raw"]
    d = abs(c["delta_deg"])
    if c["snr"] < 5.0:
        verdict = "inconclusive (low S/N)"
    elif d <= 30.0:
        verdict = "confirmed"
    elif d >= 60.0:
        verdict = "shift_90"
    else:
        verdict = "inconclusive"
    out["verdict"] = verdict
    info = CALIBRATORS.get(str(out["source"]).upper())
    if info:
        out["expected_linear_pol_frac"] = info["pol_frac_1400"]
        pol = (f"~{100 * info['pol_frac_1400']:.1f} % linear at 1.4 GHz (EVPA ~ {info['evpa_deg']:.0f} deg)"
               if info["pol_frac_1400"] else "variable linear polarisation")
        out["note"] = (f"{info['name']}: {pol}; only its instrumental-U part (depends on the dipole angle) enters "
                       "the cross hands, so P/I below the catalogue fraction is expected")
    return out


def apply_branch(tab: dict, check: dict, apply: bool = True) -> dict:
    tab = dict(tab)
    tab["calibrator_check"] = check
    shift = 0.0
    if check["verdict"] == "shift_90" and apply:
        shift = math.copysign(90.0, check["corrected" if check["leak_corrected"] else "raw"]["delta_deg"])
        tab["phi_rad"] = np.asarray(tab["phi_rad"], float) + math.radians(shift)
        f = dict(tab["fit"])
        f["phi_ref_rad"] += math.radians(shift)
        f["phi_ref_deg"] += shift
        f["phi0_rad"] = float(np.angle(np.exp(2j * (f["phi0_rad"] + math.radians(shift))))) / 2
        f["phi0_deg"] = math.degrees(f["phi0_rad"])
        tab["fit"] = f
        tab["groups"] = [dict(q, phi_rad=None if q.get("phi_rad") is None else q["phi_rad"] + math.radians(shift))
                         for q in tab["groups"]]
        tab["method"] = METHOD + "+calibrator_branch"
    tab["branch"] = dict(resolved=check["verdict"] in ("confirmed", "shift_90"), shift_deg=shift,
                         verdict=check["verdict"], applied=bool(apply and shift != 0.0),
                         note=f"calibrator {check.get('source')}: {check['verdict']}")
    return tab


# =============================================================================================== output
def write_table(path: str, tab: dict) -> str:
    t = json.loads(json.dumps({k: v for k, v in tab.items() if k not in ("freq_hz", "phi_rad")}, default=_json_default))
    t["freq_hz"] = tab["freq_hz"]
    t["phi_rad"] = tab["phi_rad"]
    return save_table(path, t)


def plot_solution(path: str, tab: dict, diag: dict | None = None, check: dict | None = None) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid, c1, c2 = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
    plt.rcParams.update({"axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                         "text.color": ink, "font.size": 9, "axes.grid": True, "grid.color": grid,
                         "axes.spines.top": False, "axes.spines.right": False})
    nrow = 3 if check else 2
    fig, ax = plt.subplots(nrow, 2, figsize=(11, 3.2 * nrow))
    f = np.asarray(tab["freq_hz"]) / 1e6
    phim = np.asarray(tab["phi_rad"], float)
    gs = [q for q in tab["groups"] if q.get("phi_rad") is not None]
    gu = [q for q in gs if q["used"]]
    fit = tab["fit"]

    def wrap_near(p, ref):                                  # mod pi, into ref +- 90 deg
        return ref + (np.asarray(p) - ref + np.pi / 2) % np.pi - np.pi / 2

    a = ax[0, 0]
    a.plot(f, np.degrees(phim), color=c1, lw=2, label=f"model: tau {fit['tau_ns']:.2f} ns")
    if gu:
        fm = np.array([q["f_mid_hz"] for q in gu]) / 1e6
        pg = wrap_near(np.array([q["phi_rad"] for q in gu]), np.interp(fm, f, phim))
        a.errorbar(fm, np.degrees(pg), yerr=np.degrees([q["phi_err_rad"] for q in gu]), fmt="o", ms=4,
                   color=c2, ecolor=c2, lw=1, label="group V-power minimum")
    a.set(xlabel="frequency (MHz)", ylabel="X-Y phase (deg, mod 180)",
          title=f"refant {tab['refant_name']}: phi(1405 MHz) = {fit['phi_ref_deg']:.1f} deg, S/N {fit['snr_total']:.0f}"
          + ("" if fit.get("reliable", True) else "  NOT RELIABLE"))
    a.legend(frameon=False, fontsize=8)
    a = ax[0, 1]
    if gu:
        a.errorbar(fm, [math.degrees(q["resid_rad"]) for q in gu], yerr=np.degrees([q["phi_err_rad"] for q in gu]),
                   fmt="o", ms=4, color=c2, ecolor=c2, lw=1)
    a.axhline(0, color=ink2, lw=1)
    a.set(xlabel="frequency (MHz)", ylabel="residual (deg)",
          title=f"residual rms {fit['resid_rms_deg'] or float('nan'):.1f} deg, chi2_red "
                f"{fit['chi2_red'] or float('nan'):.2f}")
    a = ax[1, 0]
    if gu:
        a.bar(fm, [q["ratio_debiased"] or 0 for q in gu], width=0.8 * (gu[0]["f_hi_hz"] - gu[0]["f_lo_hz"]) / 1e6,
              color=c1)
    a.set(xlabel="frequency (MHz)", ylabel="V power min / max (debiased)", ylim=(0, 1),
          title="0 = one leakage direction in the field; 1 = none")
    a = ax[1, 1]
    if diag is not None:
        t = diag["fit"]["spec_tau_s"] * 1e9
        A = diag["fit"]["spec_amp"]
        lim = max(50.0, 3 * abs(fit["tau_ns"]))
        s = np.abs(t) <= lim
        a.plot(t[s], A[s] / A.max(), color=c1, lw=2)
        a.axvline(fit["tau_ns"], color=ink2, lw=1, ls="--")
        a.set(xlabel="delay tau (ns)", ylabel="|sum z exp(-4 pi i nu tau)| (norm.)", title="delay search")
    else:
        a.axis("off")
    if check:
        gc = check["groups"]
        fc = np.array([q["f_mid_hz"] for q in gc]) / 1e6
        for col, key, ttl in ((0, "", "leakage-corrected"), (1, "_raw", "raw")):
            a = ax[2, col]
            I = np.array([q["I"] for q in gc])
            a.errorbar(fc, 100 * np.array([q["U" + key] for q in gc]) / I, yerr=100 * np.array([q["err"] for q in gc]) / I,
                       fmt="o", ms=4, color=c1, ecolor=c1, lw=1, label="U / I at phi")
            a.errorbar(fc, 100 * np.array([q["V" + key] for q in gc]) / I, yerr=100 * np.array([q["err"] for q in gc]) / I,
                       fmt="s", ms=4, color=c2, ecolor=c2, lw=1, label="V / I at phi")
            a.axhline(0, color=ink2, lw=1)
            a.set(xlabel="frequency (MHz)", ylabel="% of I",
                  title=f"{check['source']} {ttl}: verdict {check['verdict']}" if col == 0 else f"{check['source']} {ttl}")
            a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def i_only_report(meas: dict) -> list[dict]:
    """Band-averaged I at each source vs catalogue x PB (fluxscale check of the phasing/calibration)."""
    w = np.where(meas["chan_ok"], 1.0 / np.where(np.isfinite(meas["var"]) & (meas["var"] > 0), meas["var"], np.inf), 0)
    rows = []
    for s, src in enumerate(meas["sources"]):
        I = np.real(meas["SI"][s])
        o = np.isfinite(I) & (w > 0)
        Ib = float(np.sum((w * I)[o]) / np.sum(w[o])) if o.any() else float("nan")
        Im = float(np.sum((w * np.imag(meas["SI"][s]))[o]) / np.sum(w[o])) if o.any() else float("nan")
        ref = (src.get("nvss_mjy") or float("nan")) / 1e3 * src["pb"]
        rows.append(dict(name=src["name"], r_deg=src["r_deg"], pb=src["pb"], cat_x_pb_jy=ref, I_jy=Ib, imag_jy=Im,
                         ratio=Ib / ref if ref == ref and ref else None))
    return rows


# =============================================================================================== CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", help="production *_sbNN.hdf5 of one chunk (XX/YY)")
    ap.add_argument("--xpol", nargs="+", help="cross-hand *_sbNN_xy.hdf5 of the same chunk (XY/YX)")
    ap.add_argument("--bcal", help="dsacalib bcal table (applied alone, re-referenced to --refant)")
    ap.add_argument("--refant", type=int, default=DEFAULT_REFANT_NAME,
                    help=f"reference antenna NAME (DSA-110 number, 1-based; default {DEFAULT_REFANT_NAME})")
    ap.add_argument("--groups", default="auto", help="channel groups: auto (16/32/64/128 by S/N) or a number")
    ap.add_argument("--nsrc", type=int, default=10)
    ap.add_argument("--min-app-jy", type=float, default=0.1, help="minimum NVSS x PB flux of a field source")
    ap.add_argument("--rmax", type=float, default=2.5, help="maximum distance of a field source from the centre (deg)")
    ap.add_argument("--minuv", type=float, default=50.0)
    ap.add_argument("--mapping", default="auto", choices=("auto", "expected", "swapped"),
                    help="cross-hand file -> MS mapping (auto: the coherent one; see xyphase)")
    ap.add_argument("--phi-mode", default="model", choices=("model", "group"))
    ap.add_argument("--max-delay-ns", type=float, default=None)
    ap.add_argument("--ncoh", type=int, default=48, help="channels averaged coherently (after the trial delay) before "
                    "squaring: 48 = per-sub-band V/U images (default), 1 = per channel")
    ap.add_argument("--calibrator", help="measure this calibrator (3C138) instead of the field")
    ap.add_argument("--table", help="calibrator mode: table to check")
    ap.add_argument("--combine", nargs="+", help="field .meas.npz files to combine into one table")
    ap.add_argument("--cal-meas", help="combine mode: calibrator .meas.npz for the branch check")
    ap.add_argument("--no-apply-branch", action="store_true", help="report the calibrator verdict but keep phi")
    ap.add_argument("--i-only", action="store_true", help="no cross hands: I at the sources vs catalogue x PB")
    ap.add_argument("--meas", help="where to write the measurement (.meas.npz; default next to --out)")
    ap.add_argument("--out", help="table json (xyphase_<date>_refant<R>.json)")
    ap.add_argument("--png", help="diagnostic plot")
    ap.add_argument("--rank-fields", metavar="YYYY-MM-DD", help="list the best field chunks of a UTC date (no data "
                    "read) and the 3C138 transit time")
    ap.add_argument("--dec", type=float, default=16.25, help="--rank-fields: pointing declination (deg)")
    a = ap.parse_args(argv)
    log = _log_default
    R = refant_index(a.refant)

    if a.rank_fields:
        print(f"best field chunks on {a.rank_fields} at Dec {a.dec:+.2f} (fom = sqrt(sum app^2) of the {a.nsrc} "
              f"brightest NVSS x PB; A-team >= 10 deg, Sun >= 20 deg)")
        print(f"{'UTC':<20} {'LST_h':>6} {'fom_Jy':>7} {'brightest':<18} {'app_Jy':>6} {'Ateam':>6} {'Sun':>6}")
        for q in rank_fields(a.rank_fields, a.dec, nsrc=a.nsrc):
            print(f"{q['utc']:<20} {q['lst_h']:6.2f} {q['fom_jy']:7.2f} {q['brightest']:<18} "
                  f"{q['brightest_app_jy']:6.2f} {q['ateam_deg']:6.1f} {q['sun_deg']:6.1f}")
        for c in CALIBRATORS:
            print(f"{c} transit: {calibrator_transit_utc(a.rank_fields, c)} UTC (use the chunk containing it)")
        return 0

    if a.combine:
        ms = [load_meas(p) for p in a.combine]
        cal = load_meas(a.cal_meas) if a.cal_meas else None
        tab, diag = solve(ms, groups=a.groups, phi_mode=a.phi_mode, max_delay_ns=a.max_delay_ns, ncoh=a.ncoh,
                          log=log)
        check = None
        if cal is not None:
            check = calibrator_check(cal, tab)
            _print_check(check, log)
            tab = apply_branch(tab, check, apply=not a.no_apply_branch)
        if a.out:
            write_table(a.out, tab)
            log(f"table -> {a.out}")
        if a.png:
            plot_solution(a.png, tab, diag, check)
        return 0

    if not a.files:
        ap.error("--files (or --combine) required")
    if a.i_only:
        m = measure_chunk(a.files, None, a.bcal, R, kind="i_only", calibrator=a.calibrator, nsrc=a.nsrc,
                          min_app_jy=a.min_app_jy, r_max_deg=a.rmax, minuv_m=a.minuv, log=log)
        print(f"{'source':<22} {'r_deg':>6} {'pb':>5} {'cat*pb':>8} {'I':>8} {'Im':>8} {'I/cat*pb':>8}")
        for r in i_only_report(m):
            print(f"{r['name']:<22} {r['r_deg']:6.2f} {r['pb']:5.2f} {r['cat_x_pb_jy']:8.3f} {r['I_jy']:8.3f} "
                  f"{r['imag_jy']:8.3f} {r['ratio'] if r['ratio'] is not None else float('nan'):8.3f}")
        if a.meas:
            save_meas(a.meas, m)
        return 0
    if not a.xpol or not a.bcal:
        ap.error("--xpol and --bcal required")
    kind = "calibrator" if a.calibrator else "field"
    m = measure_chunk(a.files, a.xpol, a.bcal, R, kind=kind, calibrator=a.calibrator, nsrc=a.nsrc,
                      min_app_jy=a.min_app_jy, r_max_deg=a.rmax, minuv_m=a.minuv, mapping=a.mapping, log=log)
    mp = a.meas or (os.path.splitext(a.out)[0] + ".meas.npz" if a.out else None)
    if mp:
        save_meas(mp, m)
        log(f"measurement -> {mp}")
    for r in i_only_report(m)[:5]:
        log(f"  {r['name']}: I {r['I_jy']:.3f} Jy vs cat x PB {r['cat_x_pb_jy']:.3f} (ratio "
            f"{r['ratio'] if r['ratio'] is not None else float('nan'):.2f})")
    if kind == "field":
        tab, diag = solve([m], groups=a.groups, phi_mode=a.phi_mode, max_delay_ns=a.max_delay_ns, ncoh=a.ncoh,
                          log=log)
        if a.out:
            write_table(a.out, tab)
            log(f"table -> {a.out}")
        if a.png:
            plot_solution(a.png, tab, diag)
        return 0
    # calibrator
    if a.table:
        from .xyphase import load_table
        tab = load_table(a.table)
        check = calibrator_check(m, tab)
        _print_check(check, log)
        if a.out:
            write_table(a.out, apply_branch({k: v for k, v in tab.items() if k != "_path"}, check,
                                            apply=not a.no_apply_branch))
            log(f"table (with calibrator check) -> {a.out}")
        if a.png:
            plot_solution(a.png, tab, None, check)
    return 0


def _print_check(check: dict, log) -> None:
    for tag in ("raw", "corrected"):
        c = check[tag]
        log(f"{check['source']} {tag}: I {c['I']:.3f}  U/I {100 * (c['U_over_I'] or 0):+.2f} %  V/I "
            f"{100 * (c['V_over_I'] or 0):+.2f} %  (at phi+90: U/I {100 * c['at_phi_plus_90']['U'] / c['I']:+.2f} %, "
            f"V/I {100 * c['at_phi_plus_90']['V'] / c['I']:+.2f} %)  Delta {c['delta_deg']:+.1f} deg  S/N {c['snr']:.0f}")
    log(f"calibrator verdict: {check['verdict']}")


if __name__ == "__main__":
    sys.exit(main())
