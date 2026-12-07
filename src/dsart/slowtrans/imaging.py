"""Imaging steps of the h20 slow-transient worker: AOFlagger, NVSS clean mask, deep CLEAN, flux-scale bootstrap,
per-integration residual images and the residual cube.

Command lines are those of scratch/slowtrans/run_chunk.sh / masktest.sh (wsclean 2.5 from apt on h20) with the
NVSS FITS mask instead of -auto-mask (auto-mask absorbs long transients into the static model).
"""
from __future__ import annotations

import glob
import json
import math
import os
import subprocess
import time

import numpy as np

from .common import drift_beam_params, nvss_catalog, pb_drift, pb_gauss

WSCLEAN = "/usr/bin/wsclean"
AOFLAGGER = "/usr/bin/aoflagger"


# ----------------------------------------------------------------------------------------------- subprocess
def run_cmd(cmd: list, log_path: str, cwd: str | None = None, timeout: float = 1800, env: dict | None = None) -> float:
    """Run an external tool with stdout/stderr to log_path. Raises RuntimeError (with the log tail) on failure."""
    t0 = time.time()
    with open(log_path, "w") as lf:
        lf.write("$ " + " ".join(cmd) + "\n"); lf.flush()
        p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=cwd, timeout=timeout, env=env)
    if p.returncode != 0:
        tail = open(log_path, errors="replace").read()[-1500:]
        raise RuntimeError(f"{os.path.basename(cmd[0])} exited {p.returncode}; log {log_path}:\n{tail}")
    return time.time() - t0


def aoflagger(ms: str, threads: int, column: str = "DATA", log_path: str | None = None) -> float:
    log_path = log_path or ms.rstrip("/") + ".aoflagger.log"
    return run_cmd([AOFLAGGER, "-j", str(int(threads)), "-column", column, ms], log_path)


# ----------------------------------------------------------------------------------------------- image grid
def image_header(ra0_deg: float, dec0_deg: float, size: int, scale_asec: float, freq_hz: float = 1.405e9):
    """FITS header of the wsclean grid for a phase centre (SIN, RA axis decreasing, CRPIX = N/2 + 1 as wsclean)."""
    from astropy.io import fits
    h = fits.Header()
    h["NAXIS"] = 4
    h["NAXIS1"] = size; h["NAXIS2"] = size; h["NAXIS3"] = 1; h["NAXIS4"] = 1
    h["CTYPE1"] = "RA---SIN"; h["CRPIX1"] = size // 2 + 1; h["CRVAL1"] = float(ra0_deg) % 360.0
    h["CDELT1"] = -scale_asec / 3600.0; h["CUNIT1"] = "deg"
    h["CTYPE2"] = "DEC--SIN"; h["CRPIX2"] = size // 2 + 1; h["CRVAL2"] = float(dec0_deg)
    h["CDELT2"] = scale_asec / 3600.0; h["CUNIT2"] = "deg"
    h["CTYPE3"] = "FREQ"; h["CRPIX3"] = 1; h["CRVAL3"] = float(freq_hz); h["CDELT3"] = 1.875e8; h["CUNIT3"] = "Hz"
    h["CTYPE4"] = "STOKES"; h["CRPIX4"] = 1; h["CRVAL4"] = 1; h["CDELT4"] = 1; h["CUNIT4"] = ""
    h["EQUINOX"] = 2000.0; h["RADESYS"] = "FK5"
    return h


def lm_of(ra_deg, dec_deg, ra0_deg, dec0_deg):
    """Direction cosines (l, m) and separation (deg) of positions relative to a phase centre (SIN)."""
    ra, de = np.radians(np.asarray(ra_deg, float)), np.radians(np.asarray(dec_deg, float))
    ra0, de0 = math.radians(ra0_deg), math.radians(dec0_deg)
    l = np.cos(de) * np.sin(ra - ra0)
    m = np.sin(de) * np.cos(de0) - np.cos(de) * np.sin(de0) * np.cos(ra - ra0)
    c = np.sin(de) * np.sin(de0) + np.cos(de) * np.cos(de0) * np.cos(ra - ra0)
    return l, m, np.degrees(np.arccos(np.clip(c, -1, 1)))


def nvss_mask(path: str, ra0_deg: float, dec0_deg: float, cfg: dict) -> dict:
    """FITS clean mask on the wsclean grid: discs at NVSS (>= 40 mJy) positions whose apparent image-unit flux
    S_NVSS x pb(r) x fluxscale_default >= imaging.mask_smin_app_jy; radius mask_radius_arcmin[0] (< 1 Jy) or [1]."""
    from astropy.io import fits
    from astropy.wcs import WCS
    im = cfg["imaging"]; n = int(im["size"]); pix = float(im["scale_asec"]) / 3600.0
    h = image_header(ra0_deg, dec0_deg, n, float(im["scale_asec"]))
    w = WCS(h).celestial
    nv = nvss_catalog(40)
    _, _, r = lm_of(nv["ra_deg"], nv["dec_deg"], ra0_deg, dec0_deg)
    near = r < (n * pix * 0.75 + 0.5)
    ra, de, s, r = nv["ra_deg"][near], nv["dec_deg"][near], nv["flux_mjy"][near], r[near]
    app = s / 1e3 * pb_gauss(r, 1.405e9, float(im["pb_fwhm_deg_at_1405"])) * float(im["fluxscale_default"])
    x, y = w.world_to_pixel_values(ra, de)
    m = np.zeros((n, n), np.float32); cnt = 0
    r_small, r_big = (float(v) * 60.0 / (pix * 3600.0) for v in im["mask_radius_arcmin"])
    for xi, yi, a, si in zip(x, y, app, s):
        if a < float(im["mask_smin_app_jy"]) or not (-20 < xi < n + 20 and -20 < yi < n + 20):
            continue
        rad = r_small if si < 1000 else r_big
        x0, x1 = max(0, int(xi - rad) - 1), min(n, int(xi + rad) + 2)
        y0, y1 = max(0, int(yi - rad) - 1), min(n, int(yi + rad) + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        m[y0:y1, x0:x1][np.hypot(xx - xi, yy - yi) < rad] = 1.0
        cnt += 1
    fits.writeto(path, m[None, None], h, overwrite=True)
    return dict(n_src=cnt, frac=float(m.mean()))


# ----------------------------------------------------------------------------------------------- wsclean
def _wsclean_common(cfg: dict, threads: int, column: str) -> list:
    im = cfg["imaging"]
    return ["-size", str(im["size"]), str(im["size"]), "-scale", f"{im['scale_asec']}asec",
            "-weight", *str(im["weight"]).split(), "-pol", "I", "-data-column", column, "-j", str(int(threads))]


def deep_clean(ms: str, imgdir: str, column: str, mask: str, cfg: dict, threads: int, name: str = "deep",
               update_model: bool = True, safe: bool = False) -> float:
    """NVSS-masked deep CLEAN; writes <imgdir>/<name>-{image,model,psf,...}.fits and (update_model) MODEL_DATA with the
    static model. With the drifting model the caller predicts MODEL_DATA itself (update_model=False saves a pass)."""
    im = cfg["imaging"]
    os.makedirs(imgdir, exist_ok=True)
    for f in glob.glob(os.path.join(imgdir, f"{name}-*.fits")):
        os.remove(f)
    cmd = [WSCLEAN, "-name", os.path.join(imgdir, name), *_wsclean_common(cfg, threads, column),
           "-niter", str(int(im["deep_niter"])), "-auto-threshold", str(im["deep_auto_threshold"]),
           "-fits-mask", mask, "-mgain", str(im["deep_mgain"])]
    if safe:            # retry after a divergence: smaller minor-loop steps, more major (exact residual) cycles
        cmd[cmd.index("-mgain") + 1] = "0.5"
        cmd += ["-gain", "0.05"]
    if not update_model:
        cmd.append("-no-update-model-required")
    cmd.append(ms)
    return run_cmd(cmd, os.path.join(imgdir, f"{name}.log"), cwd=imgdir)


# wsclean 2.5 miscounts the timesteps of these MSs ("Counting number of scans... DONE (23)" for 24): with
# -intervals-out alone, interval k then holds integration k-1 and the last integration is dropped. An explicit
# -interval 0 N fixes the range, so interval k == MS integration k (verified with an injected source, 2026-12-07).
def model_check(model_fits: str, max_comp_jy: float = 100.0, max_sum_jy: float = 300.0) -> dict:
    """Sanity of a deep CLEAN model: wsclean 2.5's Clark minor loop can diverge in the final major iteration
    (seen 2026-12-07 on 3C454.3 with briggs 0.5: 99455 iterations, peak 7e8 kJy, model -4e13 Jy)."""
    from astropy.io import fits
    d = np.asarray(fits.getdata(model_fits), dtype=np.float64)
    fin = bool(np.isfinite(d).all())
    dd = np.where(np.isfinite(d), d, 0.0)
    mx, sa = float(np.abs(dd).max()), float(np.abs(dd).sum())
    return dict(ok=fin and mx <= max_comp_jy and sa <= max_sum_jy, finite=fin, max_abs_jy=round(mx, 4),
                sum_abs_jy=round(sa, 4), sum_jy=round(float(dd.sum()), 4), n_comp=int(np.count_nonzero(dd)))


def residual_images(ms: str, imgdir: str, column: str, cfg: dict, threads: int, ntimes: int, name: str = "res") -> float:
    """Per-integration residual images (DATA|CORRECTED_DATA - MODEL_DATA), one interval per integration."""
    os.makedirs(imgdir, exist_ok=True)
    for f in glob.glob(os.path.join(imgdir, f"{name}-t*.fits")):
        os.remove(f)
    cmd = [WSCLEAN, "-name", os.path.join(imgdir, name), *_wsclean_common(cfg, threads, column),
           "-subtract-model", "-niter", "0", "-intervals-out", str(int(ntimes)), "-interval", "0", str(int(ntimes)),
           "-no-update-model-required", ms]
    return run_cmd(cmd, os.path.join(imgdir, f"{name}.log"), cwd=imgdir)


def residual_files(imgdir: str, name: str = "res") -> list:
    fl = sorted(glob.glob(os.path.join(imgdir, f"{name}-t[0-9][0-9][0-9][0-9]-image.fits")))
    if not fl:
        fl = sorted(glob.glob(os.path.join(imgdir, f"{name}-t[0-9][0-9][0-9][0-9]-dirty.fits")))
    return fl


def header_dict(h) -> dict:
    out = {}
    for k, v in h.items():
        if k in ("COMMENT", "HISTORY", "") or k in out:
            continue
        if isinstance(v, (bool, int, float, str)):
            out[k] = v
        else:
            out[k] = str(v)
    return out


def check_plane_time(h, mjd_i: float, i: int, tol_s: float = 1.0) -> float:
    """wsclean writes DATE-OBS = the interval's integration mid-time (0.1 s precision). Raise if plane i is not MS
    integration i (e.g. the wsclean 2.5 timestep miscount shifts planes by one integration = 12.9 s)."""
    from astropy.time import Time
    if "DATE-OBS" not in h:
        raise RuntimeError(f"residual plane {i}: no DATE-OBS, cannot verify the plane <-> integration mapping")
    dt = (Time(h["DATE-OBS"], scale="utc").mjd - mjd_i) * 86400.0
    if abs(dt) > tol_s:
        raise RuntimeError(f"residual plane {i} DATE-OBS {h['DATE-OBS']} is {dt:+.1f} s from MS integration {i}: "
                           f"wsclean interval <-> integration mapping is off; refusing to build a misaligned cube")
    return dt


def build_cube(imgdir: str, mjd, ntimes: int, name: str = "res"):
    """(ntimes, ny, nx) float32 cube from the interval images (NaN for an all-zero / missing plane) + header dict."""
    from astropy.io import fits
    fl = residual_files(imgdir, name)
    if len(fl) != ntimes:
        raise RuntimeError(f"expected {ntimes} residual images in {imgdir}, found {len(fl)}")
    hdr = fits.getheader(fl[0])
    ny, nx = int(hdr["NAXIS2"]), int(hdr["NAXIS1"])
    cube = np.empty((ntimes, ny, nx), np.float32)
    for i, f in enumerate(fl):
        if mjd is not None:          # plane i MUST be MS integration i (products trust plane_src): fail loudly
            check_plane_time(fits.getheader(f), float(mjd[i]), i)
        d = fits.getdata(f).astype(np.float32).reshape(ny, nx)
        if not np.any(d) or not np.isfinite(d).any():
            d[:] = np.nan
        cube[i] = d
    return cube, header_dict(hdr)


def save_cube(cube: np.ndarray, meta: dict, npy: str, js: str) -> None:
    """Atomic writes: the next chunk's worker polls for these files (carry)."""
    os.makedirs(os.path.dirname(npy), exist_ok=True)
    tmp = npy + f".tmp{os.getpid()}.npy"
    np.save(tmp, cube.astype(np.float32, copy=False))
    tj = js + f".tmp{os.getpid()}"
    with open(tj, "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, npy)
    os.replace(tj, js)


# ----------------------------------------------------------------------------------------------- drifting model
SIDEREAL_DEG_PER_DAY = 360.9856
DRIFT_R_MAX_DEG = 4.5          # beyond this the Gaussian beam is not a model of the response: no correction (g = 1)


def beam_track(mjd, mjd_mid: float, ra0_deg: float, dec0_deg: float, beam: dict | None = None):
    """Beam-centre (RA_t, Dec) along a chunk: (RA0 + 360.9856 deg/day (mjd_t - mjd_mid), Dec0), shifted by the
    drift beam's measured offset (offset_ra_deg is on the sky, i.e. RA x cos Dec)."""
    b = beam or {}
    dra = float(b.get("offset_ra_deg", 0.0)) / max(math.cos(math.radians(dec0_deg)), 1e-6)
    rab = (ra0_deg + dra + SIDEREAL_DEG_PER_DAY * (np.asarray(mjd, float) - mjd_mid)) % 360.0
    return rab, dec0_deg + float(b.get("offset_dec_deg", 0.0))


def _beam(r, freq_hz, fwhm_at_1405, beam):
    if beam is None:
        return pb_gauss(r, freq_hz, fwhm_at_1405)
    return pb_drift(r, freq_hz, beam["fwhm_deg_at_1405"], beam["quartic_per_deg4"])


def drift_gains(ra_deg, dec_deg, mjd, mjd_mid: float, ra0_deg: float, dec0_deg: float, freq_hz: float = 1.405e9,
                fwhm_at_1405: float = 3.4, r_max: float = DRIFT_R_MAX_DEG, beam: dict | None = None) -> np.ndarray:
    """g_t = pb(r_t) / mean_t pb(r_t) for sky positions (ra, dec) (any shape), with the beam centre drifting as
    (RA0 + 360.9856 deg/day (mjd_t - mjd_mid), Dec0): the dishes are fixed, the sky moves 1.29 deg per chunk.
    beam (common.drift_beam_params) selects the fitted profile and centre offset; None = Gaussian fwhm_at_1405.
    Returns (T,) + shape float32; g = 1 where the mid-chunk separation exceeds r_max."""
    from .common import ang_sep_deg
    ra = np.asarray(ra_deg, float); de = np.asarray(dec_deg, float)
    rab, decb = beam_track(mjd, mjd_mid, ra0_deg, dec0_deg, beam)
    pb = np.array([_beam(ang_sep_deg(ra, de, r, decb), freq_hz, fwhm_at_1405, beam) for r in rab])
    g = pb / np.maximum(pb.mean(axis=0), 1e-12)
    g[:, ang_sep_deg(ra, de, ra0_deg, dec0_deg) > r_max] = 1.0
    return g.astype(np.float32)


def cut_model(deep_model: str, out_model: str, sources: list, cfg: dict) -> dict:
    """Copy of the deep CLEAN model with the components inside the clean-mask disc of each listed source zeroed
    (radius mask_radius_arcmin[0] for NVSS < 1 Jy, [1] otherwise). Used for peeled bright sources: the deep model of
    a source drifting through the beam carries non-point CLEAN structure (+-0.1 Jy rings around 3C454.3) that a
    time-scaled model cannot match and a point-source peel cannot absorb; with it removed the peel fits the whole
    source per (integration, sub-band)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    im = cfg["imaging"]
    with fits.open(deep_model) as hl:
        hdr = hl[0].header.copy(); d = np.array(hl[0].data, dtype=np.float32)
    plane = d.reshape(d.shape[-2:])
    w = WCS(hdr).celestial
    pix_arcmin = abs(float(hdr["CDELT1"])) * 60.0
    r_small, r_big = (float(v) / pix_arcmin for v in im["mask_radius_arcmin"])
    ny, nx = plane.shape; yy, xx = np.mgrid[:ny, :nx]
    removed, names = 0.0, []
    for s in sources:
        x, y = (float(v) for v in w.world_to_pixel_values(s["ra"], s["dec"]))
        if not (-10 < x < nx + 10 and -10 < y < ny + 10):
            continue
        rad = r_small if float(s.get("nvss_mjy") or 0) < 1000 else r_big
        m = np.hypot(xx - x, yy - y) < rad
        removed += float(plane[m].sum()); plane[m] = 0.0; names.append(s["name"])
    fits.writeto(out_model, plane.reshape(d.shape), hdr, overwrite=True)
    return dict(sources=names, removed_jy=round(removed, 4))


def write_drift_models(deep_model: str, prefix: str, mjd, mjd_mid: float, ra0_deg: float, dec0_deg: float,
                       cfg: dict, group_freqs=None) -> dict:
    """<prefix>-t%04d[-%04d]-model.fits = deep CLEAN model x g_{t[,c]}, one per integration [and channel group]
    (wsclean -predict -intervals-out [-channels-out]). With channel groups g_{t,c} = pb(r_t, f_c) / mean_{t,c} pb
    (the MFS deep model ~ S x <pb>_{t,f}), which adds the 1/f primary-beam chromaticity to the time drift."""
    from astropy.io import fits
    from astropy.wcs import WCS
    hdu = fits.open(deep_model)[0]
    data = hdu.data.astype(np.float32)
    img = data.reshape(data.shape[-2:])
    yy, xx = np.nonzero(img)
    w = WCS(hdu.header).celestial
    ra, de = w.pixel_to_world_values(xx.astype(float), yy.astype(float))
    fw = float(cfg["imaging"]["pb_fwhm_deg_at_1405"])
    beam = drift_beam_params(cfg["imaging"])     # fitted profile + centre offset (imaging.drift_beam)
    freqs = list(group_freqs) if group_freqs is not None and len(group_freqs) > 1 else [1.405e9]
    from .common import ang_sep_deg
    mjd = np.asarray(mjd, float)
    rab, decb = beam_track(mjd, mjd_mid, ra0_deg, dec0_deg, beam)
    sep = np.array([ang_sep_deg(ra, de, r, decb) for r in rab])                            # (T, n)
    pb = np.array([_beam(sep, f, fw, beam) for f in freqs])                                # (C, T, n)
    g = pb / np.maximum(pb.mean(axis=(0, 1)), 1e-12)
    g[:, :, ang_sep_deg(ra, de, ra0_deg, dec0_deg) > DRIFT_R_MAX_DEG] = 1.0
    g = g.astype(np.float32)
    for t in range(len(mjd)):
        for c in range(len(freqs)):
            m = np.zeros_like(img); m[yy, xx] = img[yy, xx] * g[c, t]
            name = f"{prefix}-t{t:04d}-{c:04d}-model.fits" if len(freqs) > 1 else f"{prefix}-t{t:04d}-model.fits"
            fits.writeto(name, m.reshape(data.shape), hdu.header, overwrite=True)
    flux = np.abs(img[yy, xx])
    gw = (g.mean(axis=0) * flux).sum(axis=1) / max(flux.sum(), 1e-12)
    return dict(n_comp=int(yy.size), model_jy=float(img[yy, xx].sum()), n_chan_groups=len(freqs), beam=beam,
                g_fluxweighted_first_last=[float(gw[0]), float(gw[-1])],
                g_range=[float(g.min()), float(g.max())] if g.size else [1.0, 1.0])


def predict_drift(ms: str, imgdir: str, deep_model: str, mjd, mjd_mid: float, ra0_deg: float, dec0_deg: float,
                  cfg: dict, threads: int, name: str = "drift") -> dict:
    """MODEL_DATA(t[, f]) = predict(deep model x g_t[,c]) per integration [and channel group] (wsclean -predict
    -intervals-out N [-channels-out C]), replacing the static model, so the per-integration residuals carry no
    PB-drift ramps of modelled sources. imaging.drift_chan_groups (default 1) sets C."""
    im = cfg["imaging"]
    prefix = os.path.join(imgdir, name)
    for f in glob.glob(prefix + "-t*-model.fits"):
        os.remove(f)
    ngrp = int(im.get("drift_chan_groups", 1) or 1)
    gf = None
    if ngrp > 1:
        from casacore.tables import table
        sw = table(ms + "/SPECTRAL_WINDOW", ack=False); fr = sw.getcol("CHAN_FREQ")[0]; sw.close()
        gf = [float(np.mean(x)) for x in np.array_split(np.sort(fr), ngrp)]       # wsclean's equal channel groups
    t0 = time.time()
    info = write_drift_models(deep_model, prefix, mjd, mjd_mid, ra0_deg, dec0_deg, cfg, gf)
    t1 = time.time()
    cmd = [WSCLEAN, "-predict", "-name", prefix, "-size", str(im["size"]), str(im["size"]),
           "-scale", f"{im['scale_asec']}asec", "-pol", "I", "-intervals-out", str(len(mjd)), "-interval", "0",
           str(len(mjd))]
    if ngrp > 1:
        cmd += ["-channels-out", str(ngrp)]
    cmd += ["-j", str(int(threads)), ms]
    run_cmd(cmd, os.path.join(imgdir, f"{name}.log"), cwd=imgdir)
    for f in glob.glob(prefix + "-t*-model.fits"):
        os.remove(f)
    info.update(t_models_s=round(t1 - t0, 1), t_predict_s=round(time.time() - t1, 1))
    return info


# ----------------------------------------------------------------------------------------------- flux scale
def fluxscale(deep_image: str, cfg: dict, min_src: int = 8) -> dict:
    """Per-chunk flux-scale bootstrap (scratch fluxscale.py): isolated NVSS > 150 mJy within 2.5 deg, peak of the
    deep image (5x5 px) / pb(r) / S_NVSS; median over >= min_src sources, else imaging.fluxscale_default."""
    from astropy.io import fits
    from astropy.wcs import WCS
    im = cfg["imaging"]; dflt = float(im["fluxscale_default"])
    try:
        h = fits.open(deep_image)[0]
        img = h.data.squeeze(); w = WCS(h.header).celestial; pix = abs(h.header["CDELT1"])
        cx, cy = h.header["CRPIX1"] - 1, h.header["CRPIX2"] - 1
        ny, nx = img.shape
        nv = nvss_catalog(100)
        x, y = w.world_to_pixel_values(nv["ra_deg"], nv["dec_deg"])
        r = np.hypot(x - cx, y - cy) * pix
        ok = (r < 2.5) & (nv["flux_mjy"] > 150)
        n40 = nvss_catalog(40)
        x4, y4 = w.world_to_pixel_values(n40["ra_deg"], n40["dec_deg"])
        close4 = np.hypot(x4 - cx, y4 - cy) * pix < 3.5
        x4, y4 = x4[close4], y4[close4]
        rows = []
        for i in np.where(ok)[0]:
            dd = np.hypot(x4 - x[i], y4 - y[i]) * pix * 60
            if ((dd > 0.05) & (dd < 3)).any():
                continue
            xi, yi = int(round(x[i])), int(round(y[i]))
            if not (2 <= xi < nx - 2 and 2 <= yi < ny - 2):
                continue
            pk = float(np.nanmax(img[yi - 2:yi + 3, xi - 2:xi + 3]))
            pb = float(pb_gauss(r[i], 1.405e9, float(im["pb_fwhm_deg_at_1405"])))
            rows.append((pk / pb / (nv["flux_mjy"][i] / 1e3), r[i]))
        rat = np.array([a for a, _ in rows])
        if rat.size >= min_src and np.isfinite(np.median(rat)) and np.median(rat) > 0:
            return dict(value=float(np.median(rat)), n_src=int(rat.size), used_default=False,
                        iqr=[float(np.percentile(rat, 25)), float(np.percentile(rat, 75))])
        return dict(value=dflt, n_src=int(rat.size), used_default=True,
                    measured=float(np.median(rat)) if rat.size else None)
    except Exception as e:      # never fail a chunk on the bootstrap
        return dict(value=dflt, n_src=0, used_default=True, error=f"{type(e).__name__}: {e}")


# ----------------------------------------------------------------------------------------------- noise
def _mad(a):
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def cube_noise(cube: np.ndarray, header: dict, cfg: dict, windows=(1, 2, 4)) -> dict:
    """Robust noise summary of a residual cube inside search_radius_deg (mJy, image units): per-plane MAD, adjacent
    difference / sqrt2 MAD, and the MAD of the 'sym' statistic D = S_w(t) - (S_w(t-w) + S_w(t+w))/2 per window."""
    T, ny, nx = cube.shape
    pix = abs(float(header["CDELT1"])); cx, cy = float(header["CRPIX1"]) - 1, float(header["CRPIX2"]) - 1
    yy, xx = np.mgrid[:ny, :nx]
    inner = np.hypot(xx - cx, yy - cy) * pix < float(cfg["imaging"]["search_radius_deg"])
    sub = cube[:, inner]                                                     # (T, npix)
    out = dict(plane_mad_mjy=1e3 * float(np.nanmedian([_mad(p) for p in sub])),
               adjdiff_mjy=1e3 * float(np.nanmedian([_mad((sub[i + 1] - sub[i]) / math.sqrt(2)) for i in range(T - 1)])))
    sym = {}
    for w in windows:
        S = np.array([sub[t:t + w].mean(0) for t in range(T - w + 1)])
        D = [S[t] - 0.5 * (S[t - w] + S[t + w]) for t in range(w, len(S) - w)]
        sym[str(w)] = 1e3 * float(np.nanmedian([_mad(d) for d in D])) if D else float("nan")
    out["sym_mad_mjy"] = sym
    out["n_nan_planes"] = int(sum(not np.isfinite(p).any() for p in sub))
    return out
