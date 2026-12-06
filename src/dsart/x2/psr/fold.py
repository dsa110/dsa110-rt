"""Fold a psrtrack ``beam.fil`` with the catalogue ephemeris (docs/x2/psrfold/CONTRACT.md).

Pipeline (numpy only; scipy is not in the h23 service env):

1. read the sigproc filterbank (``nbits 32``, ``nifs 1``, 64 channels, descending
   frequency); a sample that is exactly 0.0 is invalid (the tap's convention);
2. per channel, per ``block_s`` (10 s) block: subtract the median and divide by
   1.4826 MAD of the valid samples (blocks < 50 % valid are dropped); clip
   ``|x| > clip_sigma``; optional zero-DM clip of broadband samples (only when the
   pulsar's own sweep across the band is long, so a bright low-DM pulsar is never
   clipped);
3. zap channels: valid fraction < 0.5, or a robust (across-channel) z > ``zap_z`` of
   excess kurtosis, > 5 sigma outlier fraction or block-to-block sigma variability
   (DSA-110's 1310-1385 MHz interferers land here);
4. phases: the ephemeris (``psrcat -e``) evaluated by PINT (conda env ``chr-preview``,
   subprocess; site DSA-110 lat 37.2339 lon -118.2834) on a 2 s grid of topocentric
   UTC at the TOP channel frequency, binary models included; linear interpolation
   (curvature error < 1e-4 turn even for B1913+16). Fallback when PINT fails: spin
   only (F0/F1/PEPOCH) + astropy barycentric correction (``phase_model`` in meta);
5. fold each channel at ``phi(t - d_c)``, ``d_c = K DM (f_c^-2 - f_top^-2)``
   (exact, sub-sample dedispersion at the catalogue DM) into
   ``[nsub (~30 s), nchan, nbin]``, ``nbin = min(256, max(16, round(P / (2 tsamp))))``;
6. DM trials (+-max(10, 0.1 DM)) by Fourier-rotating channel profiles, period trials
   (+-1 turn of drift over the observation) by rotating sub-integrations, and a
   prepfold-style P-Pdot grid (those periods x +-1 turn of quadratic drift at the ends;
   :func:`ppdot_search`, ``pd_trials`` / ``ppdot_snr`` in fold.npz);
7. S/N = best circular boxcar on the profile; per-bin noise = sqrt(valid samples per bin)
   (samples are unit-variance after step 2), raised to the off-pulse scatter when that
   is larger and measured on >= 32 bins (:func:`noise_sigma`);
8. (x2/fu-psr) box / ring products: beam.json ``segments`` name each row's tap source;
   the step-2 blocks restart where the source changes (the two taps' units differ),
   every sub-integration gets a ``sub_source`` label, and each source is folded on its
   own rows for its S/N at the global on-pulse window (``sources`` in the meta); the
   expected S/N uses the effective width (measured on-pulse width at S/N >= 15, else
   W50 broadened in quadrature: :mod:`dsart.x2.psr.expected`). A product without
   segments (box only) folds exactly as before.

Outputs ``fold.npz`` / ``result.json`` exactly per CONTRACT.md, and ``fold.ar``
(PSRFITS, built by psrchive python in ``chr-preview`` from the folded, ALREADY
dedispersed cube -- stored with DM 0 -- plus an astropy patch of the start-time /
frequency / site header; ``psrstat -j FT -c snr fold.ar`` works).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

K_DM_S = 4.148808e3            # s MHz^2 / (pc cm^-3)
PULSAR_PYTHON = "/home/ubuntu/anaconda3/envs/chr-preview/bin/python"
SITE_LAT_DEG = 37.2339
SITE_LON_DEG = -118.2834
SITE_HEIGHT_M = 1222.0

# ============================================================================ sigproc I/O
_INT_KEYS = {"telescope_id", "machine_id", "data_type", "barycentric", "pulsarcentric",
             "nbits", "nsamples", "nchans", "nifs", "nbeams", "ibeam"}
_DBL_KEYS = {"tstart", "tsamp", "fch1", "foff", "refdm", "az_start", "za_start", "src_raj",
             "src_dej", "period", "fchannel"}
_STR_KEYS = {"source_name", "rawdatafile"}


def _rd_str(f) -> str:
    n = int(np.frombuffer(f.read(4), dtype="<i4")[0])
    if n <= 0 or n > 4096:
        raise ValueError(f"bad sigproc string length {n}")
    return f.read(n).decode("ascii", "replace")


def read_fil_header(path) -> Tuple[Dict[str, Any], int]:
    """``(header, data_offset_bytes)``."""
    hdr: Dict[str, Any] = {}
    with open(path, "rb") as f:
        if _rd_str(f) != "HEADER_START":
            raise ValueError(f"{path}: not a sigproc filterbank")
        while True:
            key = _rd_str(f)
            if key == "HEADER_END":
                break
            if key in _INT_KEYS:
                hdr[key] = int(np.frombuffer(f.read(4), dtype="<i4")[0])
            elif key in _DBL_KEYS:
                hdr[key] = float(np.frombuffer(f.read(8), dtype="<f8")[0])
            elif key in _STR_KEYS:
                hdr[key] = _rd_str(f)
            else:
                raise ValueError(f"{path}: unknown sigproc key {key!r}")
        return hdr, f.tell()


def read_fil(path) -> Tuple[Dict[str, Any], np.ndarray]:
    """``(header, data[nsamp, nchan] float32)`` (complete rows only)."""
    hdr, off = read_fil_header(path)
    if int(hdr.get("nbits", 32)) != 32 or int(hdr.get("nifs", 1)) != 1:
        raise ValueError(f"{path}: need nbits 32, nifs 1 (got {hdr.get('nbits')}, {hdr.get('nifs')})")
    nch = int(hdr["nchans"])
    raw = np.fromfile(path, dtype="<f4", offset=off)
    ns = raw.size // nch
    return hdr, raw[: ns * nch].reshape(ns, nch)


def write_fil(path, hdr: Dict[str, Any], data: np.ndarray) -> None:
    """Minimal sigproc writer (float32; tests and synthetic files)."""
    def s(x: str) -> bytes:
        b = x.encode("ascii")
        return np.int32(len(b)).tobytes() + b
    out = bytearray(s("HEADER_START"))
    for k, v in hdr.items():
        if k in _INT_KEYS:
            out += s(k) + np.int32(int(v)).tobytes()
        elif k in _DBL_KEYS:
            out += s(k) + np.float64(float(v)).tobytes()
        elif k in _STR_KEYS:
            out += s(k) + s(str(v))
    out += s("HEADER_END")
    with open(path, "wb") as f:
        f.write(bytes(out))
        f.write(np.ascontiguousarray(data, dtype="<f4").tobytes())


def channel_freqs_mhz(hdr: Dict[str, Any]) -> np.ndarray:
    return float(hdr["fch1"]) + float(hdr["foff"]) * np.arange(int(hdr["nchans"]), dtype=np.float64)


# ============================================================================ ephemeris
def parse_par(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in text.splitlines():
        tok = line.split()
        if len(tok) >= 2 and not line.startswith("#"):
            out.setdefault(tok[0].upper(), tok[1])
    return out


def _pfloat(s: str) -> float:
    return float(s.replace("D", "E").replace("d", "e"))


_PINT_SCRIPT = r"""
import json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pint.logging
pint.logging.setup(level="ERROR")
import pint.models, pint.toa
from pint.observatory.topo_obs import TopoObs
import astropy.units as u
from astropy.coordinates import EarthLocation
from astropy.utils import iers
iers.conf.auto_download = False
iers.conf.auto_max_age = None
cfg = json.load(open(sys.argv[1]))
loc = EarthLocation(lat=cfg["lat"] * u.deg, lon=cfg["lon"] * u.deg, height=cfg["height"] * u.m)
TopoObs("dsa110", location=loc, overwrite=True, apply_gps2utc=False)
m = pint.models.get_model(cfg["par"])
mjd = np.asarray(cfg["mjd"], dtype=np.float64)
toas = pint.toa.get_TOAs_array(mjd, obs="dsa110", freqs=cfg["freq_mhz"] * u.MHz, scale="utc",
                               ephem=cfg.get("ephem", "DE440"), include_bipm=False, planets=False)
ph = m.phase(toas, abs_phase=False)
f = m.d_phase_d_toa(toas)
pi = np.asarray(ph.int.value if hasattr(ph.int, "value") else ph.int, dtype=np.float64)
pf = np.asarray(ph.frac.value if hasattr(ph.frac, "value") else ph.frac, dtype=np.float64)
rel = (pi - pi[0]) + (pf - pf[0])
np.savez(sys.argv[2], phase=rel, freq=np.asarray(f.to_value(u.Hz), dtype=np.float64),
         binary=str(getattr(m, "BINARY").value if hasattr(m, "BINARY") else ""))
"""


class PhaseModel:
    """Relative pulse phase (turns) vs seconds since ``t0_mjd`` (UTC, topocentric)."""

    def __init__(self, t_s: np.ndarray, phase: np.ndarray, freq: np.ndarray, kind: str) -> None:
        self.t_s = np.asarray(t_s, np.float64)
        self.phase_ = np.asarray(phase, np.float64)
        self.freq_ = np.asarray(freq, np.float64)
        self.kind = kind

    def phase(self, t_s: np.ndarray) -> np.ndarray:
        return np.interp(t_s, self.t_s, self.phase_)

    def freq(self, t_s: float) -> float:
        return float(np.interp(t_s, self.t_s, self.freq_))


def pint_phase_model(par_path, t0_mjd: float, tspan_s: float, freq_mhz: float, *,
                     step_s: float = 2.0, pad_s: float = 120.0, python: str = PULSAR_PYTHON,
                     timeout_s: float = 300.0) -> PhaseModel:
    t = np.arange(-pad_s, tspan_s + pad_s + step_s, step_s)
    with tempfile.TemporaryDirectory(prefix="psrfold_pint_") as td:
        cfgp, outp, scr = Path(td, "cfg.json"), Path(td, "out.npz"), Path(td, "pint_phase.py")
        scr.write_text(_PINT_SCRIPT)
        cfgp.write_text(json.dumps(dict(par=str(par_path), mjd=list(t0_mjd + t / 86400.0),
                                        freq_mhz=float(freq_mhz), lat=SITE_LAT_DEG,
                                        lon=SITE_LON_DEG, height=SITE_HEIGHT_M)))
        proc = subprocess.run([python, "-I", str(scr), str(cfgp), str(outp)], capture_output=True,
                              text=True, timeout=timeout_s, cwd=td)
        if proc.returncode != 0 or not outp.exists():
            raise RuntimeError(f"PINT failed rc={proc.returncode}: {proc.stderr.strip()[-800:]}")
        z = np.load(outp)
        return PhaseModel(t, z["phase"], z["freq"], "pint")


def spin_phase_model(par_text: str, t0_mjd: float, tspan_s: float, *, ra_deg: float,
                     dec_deg: float, step_s: float = 2.0, pad_s: float = 120.0) -> PhaseModel:
    """Fallback: F0/F1 about PEPOCH + astropy barycentric light travel time (no binary)."""
    from astropy.coordinates import EarthLocation, SkyCoord
    from astropy.time import Time
    from astropy.utils import iers
    import astropy.units as u
    iers.conf.auto_download = False
    iers.conf.auto_max_age = None
    p = parse_par(par_text)
    f0 = _pfloat(p["F0"]) if "F0" in p else 1.0 / _pfloat(p["P0"])
    f1 = _pfloat(p.get("F1", "0"))
    pep = _pfloat(p.get("PEPOCH", "55000"))
    t = np.arange(-pad_s, tspan_s + pad_s + step_s, step_s)
    loc = EarthLocation(lat=SITE_LAT_DEG * u.deg, lon=SITE_LON_DEG * u.deg, height=SITE_HEIGHT_M * u.m)
    tt = Time(t0_mjd + t / 86400.0, format="mjd", scale="utc", location=loc)
    ltt = tt.light_travel_time(SkyCoord(ra_deg * u.deg, dec_deg * u.deg), "barycentric")
    tb = (tt.tdb + ltt)
    dt0 = (tb[0].jd1 - 2400000.5 - pep + tb[0].jd2) * 86400.0
    rel = (tb - tb[0]).to_value(u.s)
    # phase relative to the first grid point: f(t) = f0 + f1 (dt0 + rel)
    phase = f0 * rel + f1 * (dt0 * rel + 0.5 * rel ** 2)
    freq = np.gradient(phase, t)
    return PhaseModel(t, phase, freq, "spin-only")


# ============================================================================ helpers
def nbin_for(p_s: float, tsamp_s: float, lo: int = 16, hi: int = 256) -> int:
    return int(min(hi, max(lo, round(float(p_s) / (2.0 * float(tsamp_s))))))


def rotate(prof: np.ndarray, shift_bins) -> np.ndarray:
    """``out[..., b] = prof[..., b + shift]`` (fractional, Fourier) along the last axis;
    ``shift_bins`` is a scalar or broadcasts against ``prof.shape[:-1]``."""
    prof = np.asarray(prof, np.float64)
    n = prof.shape[-1]
    X = np.fft.rfft(prof, axis=-1)
    k = np.arange(X.shape[-1], dtype=np.float64)
    sh = np.asarray(shift_bins, np.float64)[..., None]
    return np.fft.irfft(X * np.exp(2j * np.pi * sh * k / n), n=n, axis=-1)


def _robust(x: np.ndarray) -> Tuple[float, float]:
    """``(median, sigma)``: sigma = std after iterative 4-sigma clipping around the
    median (MAD start). For a few tens of profile bins the clipped std is ~2.7x more
    efficient than 1.4826 MAD (MAD alone scattered folded S/N by ~18 % on 40 bins)."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0, 1.0
    med = float(np.median(x))
    sig = float(np.median(np.abs(x - med))) * 1.4826
    if not sig > 0:
        sig = float(np.std(x)) or 1.0
    keep = x
    for _ in range(3):
        keep = x[np.abs(x - med) <= 4.0 * sig]
        if keep.size < 4:
            break
        med = float(np.median(keep))
        s2 = float(np.std(keep))
        if not s2 > 0:
            break
        sig = s2
    return med, sig


def boxcar_snr(prof: np.ndarray, *, max_frac: float = 0.5, iters: int = 2,
               sigma: Optional[float] = None
               ) -> Tuple[float, int, int, float, float, np.ndarray]:
    """Best circular boxcar S/N: ``(snr, start, width, offmed, offsigma, offmask)``.
    ``sigma`` fixes the per-bin noise (DM / period trials: rotations do not change it)."""
    p = np.asarray(prof, np.float64)
    n = p.size
    widths = sorted({w for w in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
                     if w <= max(1, int(max_frac * n))})
    off = np.ones(n, bool)
    best = (-np.inf, 0, 1)
    med, sig = _robust(p)
    if sigma is not None:
        sig = float(sigma)
    for _ in range(iters):
        q = p - med
        cs = np.concatenate([[0.0], np.cumsum(np.concatenate([q, q]))])
        best = (-np.inf, 0, 1)
        for w in widths:
            s = (cs[w: w + n] - cs[:n]) / (sig * math.sqrt(w))
            i = int(np.argmax(s))
            if s[i] > best[0]:
                best = (float(s[i]), i, w)
        _, i0, w = best
        pad = max(1, w // 2)
        on = (np.arange(i0 - pad, i0 + w + pad)) % n
        off = np.ones(n, bool)
        off[on] = False
        if off.sum() < max(4, n // 4):
            off = np.ones(n, bool)
            off[(np.arange(i0, i0 + w)) % n] = False
        med, s_off = _robust(p[off])
        if sigma is None:
            sig = s_off
    q = p - med
    cs = np.concatenate([[0.0], np.cumsum(np.concatenate([q, q]))])
    _, i0, w = best
    snr = float((cs[i0 + w] - cs[i0]) / (sig * math.sqrt(w)))
    return snr, int(i0), int(w), float(med), float(sig), off


MIN_OFF_EMPIRICAL = 32      # off-pulse bins needed before the empirical sigma is trusted


def noise_sigma(sig_theory: float, off_vals: np.ndarray) -> float:
    """Per-bin noise of a folded profile. Every sample is normalised to unit variance,
    so white noise gives ``sigma = sqrt(mean samples per bin)`` (``sig_theory``) exactly;
    the off-pulse scatter can only RAISE it (RFI / red noise), and is trusted only with
    >= MIN_OFF_EMPIRICAL bins (a 16-bin MSP profile has ~8: its scatter halved the noise)."""
    st = float(sig_theory) if sig_theory and sig_theory > 0 else 0.0
    v = np.asarray(off_vals, np.float64)
    v = v[np.isfinite(v)]
    if v.size >= MIN_OFF_EMPIRICAL:
        return max(st, _robust(v)[1]) if st > 0 else _robust(v)[1]
    return st if st > 0 else _robust(v)[1]


def _normalise_rows(a: np.ndarray, off: np.ndarray, sig_theory: Optional[np.ndarray] = None
                    ) -> np.ndarray:
    out = np.empty_like(a, dtype=np.float32)
    for i in range(a.shape[0]):
        r = a[i]
        if not np.all(np.isfinite(r)) or np.all(r == 0):
            out[i] = np.nan if not np.all(np.isfinite(r)) else 0.0
            continue
        med = _robust(r[off])[0]
        sig = noise_sigma(sig_theory[i] if sig_theory is not None else 0.0, r[off])
        out[i] = (r - med) / sig
    return out


# ============================================================================ cleaning
def block_starts(ns: int, bl: int, edges: Optional[Sequence[int]] = None) -> np.ndarray:
    """Normalisation block boundaries ``[b_0 = 0, ..., ns]``: every ``bl`` samples, restarted
    at each of ``edges`` (sample indices where the tap source changes: a block never
    mixes box and ring rows, whose scales differ). ``edges`` None: ``0, bl, 2 bl, ..``
    exactly as before x2/fu-psr."""
    cuts = sorted({int(e) for e in (edges or ()) if 0 < int(e) < ns})
    bounds = [0] + cuts + [int(ns)]
    st = np.concatenate([np.arange(a, b, bl) for a, b in zip(bounds[:-1], bounds[1:]) if b > a])
    return np.append(st, int(ns)).astype(np.int64)


def clean_channels(data_cn: np.ndarray, tsamp: float, *, block_s: float = 10.0,
                   clip_sigma: float = 8.0, min_block_valid: float = 0.5,
                   edges: Optional[Sequence[int]] = None
                   ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """In place per channel: block median/MAD normalisation, invalid -> 0, clip.
    Returns ``(data_cn, valid_cn[bool], stats)`` with per-channel metrics. ``edges``:
    see :func:`block_starts` (``stats["block_starts"]``)."""
    nch, ns = data_cn.shape
    bl = max(16, int(round(block_s / tsamp)))
    bst = block_starts(ns, bl, edges)
    nb = int(bst.size - 1)
    valid = data_cn != 0.0
    stats = {k: np.zeros(nch) for k in ("valid_frac", "kurt", "outfrac", "sigvar", "sigma")}
    blk_valid = np.zeros((nch, nb), np.float32)
    for c in range(nch):
        x = data_cn[c]
        v = valid[c]
        sig_b = np.full(nb, np.nan)
        for b in range(nb):
            sl = slice(int(bst[b]), int(bst[b + 1]))
            xv = x[sl][v[sl]]
            if xv.size < min_block_valid * (sl.stop - sl.start) or xv.size < 8:
                x[sl] = 0.0
                v[sl] = False
                continue
            sub = xv[:: max(1, xv.size // 4096)]
            med = float(np.median(sub))
            mad = float(np.median(np.abs(sub - med))) * 1.4826
            if not mad > 0:
                mad = float(np.std(sub)) or 1.0
            sig_b[b] = mad
            xs = (x[sl] - med) / mad
            xs[~v[sl]] = 0.0
            x[sl] = xs
            blk_valid[c, b] = v[sl].mean()
        bad = np.abs(x) > clip_sigma
        stats["outfrac"][c] = float(np.mean(np.abs(x[v]) > 5.0)) if v.any() else 1.0
        x[bad] = 0.0
        vv = x[v]
        stats["valid_frac"][c] = float(v.mean())
        if vv.size > 100:
            m2 = float(np.mean(vv ** 2))
            stats["kurt"][c] = float(np.mean(vv ** 4) / (m2 * m2) - 3.0) if m2 > 0 else 0.0
        lg = np.log(sig_b[np.isfinite(sig_b)])
        stats["sigvar"][c] = float(np.std(lg)) if lg.size > 2 else 0.0
        stats["sigma"][c] = float(np.exp(np.median(lg))) if lg.size else 0.0
    stats["blk_valid"] = blk_valid
    stats["block_len"] = np.asarray(bl)
    stats["block_starts"] = bst
    return data_cn, valid, stats


def zap_mask(stats: Dict[str, np.ndarray], *, zap_z: float = 5.0, min_valid: float = 0.5,
             extra: Sequence[int] = ()) -> np.ndarray:
    """Boolean [nchan], True = zapped."""
    nch = stats["valid_frac"].size
    zap = stats["valid_frac"] < min_valid
    for key in ("kurt", "outfrac", "sigvar"):
        m = stats[key]
        good = ~zap
        if good.sum() < 4:
            break
        med = np.median(m[good])
        mad = np.median(np.abs(m[good] - med)) * 1.4826
        floor = {"kurt": 0.05, "outfrac": 1e-5, "sigvar": 0.01}[key]
        z = (m - med) / max(mad, floor)
        zap |= z > zap_z
    for c in extra:
        if 0 <= int(c) < nch:
            zap[int(c)] = True
    return zap


# ============================================================================ fold
def fold_cube(data_cn: np.ndarray, valid_cn: np.ndarray, freqs: np.ndarray, tsamp: float,
              model: PhaseModel, dm: float, nbin: int, nsub: int, zap: np.ndarray
              ) -> Tuple[np.ndarray, np.ndarray]:
    """``(cube[nsub, nchan, nbin], counts[nsub, nchan, nbin])`` at ``dm`` (delays
    relative to the top channel; the phase model is at the top channel frequency)."""
    nch, ns = data_cn.shape
    ftop = float(np.max(freqs))
    t = np.arange(ns, dtype=np.float64) * tsamp
    tobs = ns * tsamp
    sidx = np.minimum(nsub - 1, (t * (nsub / tobs)).astype(np.int64)) * nbin
    cube = np.zeros((nsub, nch, nbin), np.float64)
    cnt = np.zeros((nsub, nch, nbin), np.float64)
    for c in range(nch):
        if zap[c]:
            continue
        d = K_DM_S * dm * (1.0 / freqs[c] ** 2 - 1.0 / ftop ** 2)
        ph = model.phase(t - d)
        b = ((ph - np.floor(ph)) * nbin).astype(np.int64)
        np.clip(b, 0, nbin - 1, out=b)
        idx = sidx + b
        cube[:, c, :] = np.bincount(idx, weights=data_cn[c], minlength=nsub * nbin).reshape(nsub, nbin)
        cnt[:, c, :] = np.bincount(idx, weights=valid_cn[c].astype(np.float64),
                                   minlength=nsub * nbin).reshape(nsub, nbin)
    return cube, cnt


def ppdot_search(sub_prof: np.ndarray, tobs: float, dfs: np.ndarray, sigma: float, *,
                 n_pd: int = 41) -> Tuple[np.ndarray, np.ndarray]:
    """prepfold-style P-Pdot grid: S/N of the profile after rotating each
    sub-integration by the extra phase ``dphi(tau) = df tau + dfd tau^2 / 2``
    (``tau`` from mid-observation) for every ``df`` in ``dfs`` (Hz) and ``dfd`` on a
    grid spanning +-1 turn of quadratic drift at the ends (``|dfd| (T/2)^2 / 2 <= 1``).
    The ``dfd = 0`` row is exactly the 1-D period search. Returns
    ``(dfds [n_pd] Hz/s, snr [n_pd, len(dfs)])``."""
    sub = np.asarray(sub_prof, np.float64)
    nsub, nbin = sub.shape
    dfs = np.asarray(dfs, np.float64)
    n_pd = max(3, int(n_pd) | 1)                               # odd: dfd = 0 on the grid
    tau = (np.arange(nsub) + 0.5) * (tobs / nsub) - 0.5 * tobs
    dfds = np.linspace(-1.0, 1.0, n_pd) * 8.0 / tobs ** 2
    X = np.fft.rfft(sub, axis=-1)                              # [nsub, nk]
    k = np.arange(X.shape[-1], dtype=np.float64)
    snr = np.zeros((n_pd, dfs.size))
    for j, dfd in enumerate(dfds):
        s = -(dfs[:, None] * tau[None, :] + 0.5 * dfd * tau[None, :] ** 2) * nbin   # [n_p, nsub]
        profs = np.fft.irfft((X[None] * np.exp(2j * np.pi * s[..., None] * k / nbin)).sum(axis=1),
                             n=nbin, axis=-1)                  # [n_p, nbin]
        for i in range(dfs.size):
            snr[j, i] = boxcar_snr(profs[i], sigma=sigma)[0]
    return dfds, snr


def dm_shift_bins(freqs: np.ndarray, d_dm: float, f_spin: float, nbin: int) -> np.ndarray:
    ftop = float(np.max(freqs))
    return f_spin * K_DM_S * d_dm * (1.0 / freqs ** 2 - 1.0 / ftop ** 2) * nbin


# ============================================================================ tap sources
#: per-row tap sources (beam.json ``segments``; dsart.x2.psr.jobs SOURCES + SRC_GAP)
SRC_NAMES = ("box", "ring", "gap")


def sample_sources(segments, ns: int) -> Tuple[np.ndarray, Optional[List[int]], List[list]]:
    """From beam.json ``segments`` (``[[first_sample, n, "box"|"ring"|"gap"], ...]``):
    ``(code[ns] int8 into SRC_NAMES, edges, runs)``. ``edges``: sample indices where
    the NON-gap source changes (a gap stays with the block before it: its rows are
    invalid anyway), None when there is at most one non-gap source -- so a box-only
    product normalises exactly as before x2/fu-psr. ``runs``: ``[[first, n, src]]``
    with neighbours of one source joined (rows no segment names count as gap). No
    segments (pre-x2/fu-psr products): all "box"."""
    code = np.zeros(int(ns), np.int8)
    if not segments:
        return code, None, [[0, int(ns), "box"]]
    code[:] = SRC_NAMES.index("gap")
    for sg in segments:
        a, n, src = int(sg[0]), int(sg[1]), str(sg[2])
        if src not in SRC_NAMES or n <= 0 or a >= ns:
            continue
        code[max(0, a):min(int(ns), a + n)] = SRC_NAMES.index(src)
    chg = np.flatnonzero(np.diff(code)) + 1
    starts = np.concatenate([[0], chg]).astype(np.int64)
    ends = np.concatenate([chg, [int(ns)]]).astype(np.int64)
    runs = [[int(a), int(b - a), SRC_NAMES[int(code[a])]] for a, b in zip(starts, ends)]
    edges: List[int] = []
    last = None
    for a, _n, src in runs:
        if src == "gap":
            continue
        if last is not None and src != last:
            edges.append(int(a))
        last = src
    return code, (edges or None), runs


def sub_sources(code: np.ndarray, nsub: int, tsamp: float) -> Tuple[np.ndarray, np.ndarray]:
    """Per sub-integration (fold_cube's sample -> sub mapping): ``(label[nsub] str,
    frac[nsub, 3] float32 of box / ring / gap rows)``. Label: "gap" without box or ring
    rows; "mixed" when the minority of box / ring exceeds 10 % of them; else the
    majority."""
    ns = int(code.size)
    t = np.arange(ns, dtype=np.float64) * tsamp
    tobs = ns * tsamp
    sidx = np.minimum(nsub - 1, (t * (nsub / tobs)).astype(np.int64))
    cnt = np.bincount(sidx * 3 + code.astype(np.int64), minlength=nsub * 3).reshape(nsub, 3)
    frac = (cnt / np.maximum(1, cnt.sum(axis=1, keepdims=True))).astype(np.float32)
    lab = []
    for nb, nr, _ng in cnt:
        tot = nb + nr
        if tot == 0:
            lab.append("gap")
        elif min(nb, nr) > 0.1 * tot:
            lab.append("mixed")
        else:
            lab.append("box" if nb >= nr else "ring")
    return np.array(lab, dtype="<U5"), frac


def detection(snr, snr_expected=None, snr_expected_eqw=None,
              detect_snr_min=None) -> Dict[str, Any]:
    """A fold's detection verdict: ``detected`` = S/N >= ``detect_snr_min`` (None when no
    threshold is set or the S/N is not finite). Below it the fold is a NON-detection: its
    S/N is the noise maximum over the DM / period / phase trials, so S/N / expected
    ("efficiency") says nothing about the pulsar; the meaningful number is the upper limit
    ``efficiency_upper = detect_snr_min / snr_expected`` (``efficiency_eqw_upper`` against
    the equal-weight expectation). The raw ``efficiency`` keys are kept unchanged."""
    out: Dict[str, Any] = dict(detect_snr_min=None, detected=None, efficiency_upper=None,
                               efficiency_eqw_upper=None)
    try:
        thr = float(detect_snr_min) if detect_snr_min is not None else None
        s = float(snr)
    except (TypeError, ValueError):
        return out
    if thr is None or not (thr > 0) or not math.isfinite(s):
        return out
    out.update(detect_snr_min=thr, detected=bool(s >= thr))
    if not out["detected"]:
        for key, e in (("efficiency_upper", snr_expected), ("efficiency_eqw_upper", snr_expected_eqw)):
            try:
                if e is not None and float(e) > 0:
                    out[key] = thr / float(e)
            except (TypeError, ValueError):
                pass
    return out


def keep_rows(keep_mjd, tstart_mjd: float, tsamp: float, ns: int) -> Optional[np.ndarray]:
    """bool[ns]: rows whose mid time lies in any ``[mjd_from, mjd_to)`` of ``keep_mjd``
    (a None bound is open); None when ``keep_mjd`` is empty (keep everything)."""
    if not keep_mjd:
        return None
    t = float(tstart_mjd) + (np.arange(int(ns), dtype=np.float64) + 0.5) * (float(tsamp) / 86400.0)
    keep = np.zeros(int(ns), bool)
    for a, b in keep_mjd:
        lo = -np.inf if a is None else float(a)
        hi = np.inf if b is None else float(b)
        keep |= (t >= lo) & (t < hi)
    return keep


def _runs_from_code(code: np.ndarray) -> List[list]:
    """``[[first, n, src]]`` runs of a per-row SRC_NAMES code array."""
    if code.size == 0:
        return []
    chg = np.flatnonzero(np.diff(code)) + 1
    starts = np.concatenate([[0], chg]).astype(np.int64)
    ends = np.concatenate([chg, [code.size]]).astype(np.int64)
    return [[int(a), int(b - a), SRC_NAMES[int(code[a])]] for a, b in zip(starts, ends)]


def _accepts_width(fn) -> bool:
    import inspect
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "w_eff_ms" in ps or any(p.kind == p.VAR_KEYWORD for p in ps.values())


def fold_file(fil_path, par_path, *, dm: float, out_dir=None, meta: Optional[Dict[str, Any]] = None,
              block_s: float = 10.0, sub_s: float = 30.0, zap_z: float = 5.0,
              clip_sigma: float = 8.0, zerodm_sigma: float = 7.0, n_dm: int = 81,
              n_p: int = 101, n_pd: int = 41, extra_zap: Sequence[int] = (),
              phase_model: str = "pint",
              ra_deg: Optional[float] = None, dec_deg: Optional[float] = None,
              gain_track: Optional[np.ndarray] = None, snr_expected_fn=None,
              python: str = PULSAR_PYTHON, write_archive: bool = True,
              segments=None, width_snr_min: Optional[float] = None,
              keep_mjd=None, fixed_w_eff_ms: Optional[float] = None,
              log=None) -> Dict[str, Any]:
    """Fold ``fil_path``; write ``fold.npz`` + ``result.json`` (+ ``fold.ar``) into
    ``out_dir`` (default: the file's directory). ``gain_track``: optional
    ``[[mjd, gain], ...]`` for the expected S/N; ``snr_expected_fn(gain, dt, valid)``
    computes it -- with a ``w_eff_ms`` keyword (x2/fu-psr) it is called with the
    effective width (:func:`dsart.x2.psr.expected.effective_width_ms`: the measured
    on-pulse width when S/N >= ``width_snr_min``, else W50 broadened in quadrature) and
    again with ``w_eff_ms=None`` for the catalogue-W50 number (``snr_expected_w50``).
    ``segments``: beam.json's per-row tap sources (:func:`sample_sources`): blocks never
    straddle a box / ring change, and ``sub_source`` / per-source S/N go into the
    outputs. ``keep_mjd``: fold only the rows inside these ``[mjd_from, mjd_to]`` ranges
    (None bound = open): the file is cut to the first..last kept row (``tstart`` moves
    with it, so one range folds exactly like a product recorded over just that range)
    and rows in between are zeroed and named "gap" (a ring-wing fold: both wings, the
    box window between them left out). ``fixed_w_eff_ms``: use this effective width for
    the expected S/N instead of measuring one (a wing fold takes its main fold's, so
    the duty factor cancels in their efficiency ratio). Every fold also reports
    ``snr_expected_eqw`` / ``efficiency_eqw``: the expected S/N of an EQUAL-weight fold
    (what the fold does) instead of the matched-weight radiometer number, by
    ``eqw_factor = sum(g v dt) / sqrt(sum(v dt) sum(g^2 v dt))`` over its blocks.
    Returns the meta dict."""
    t_start = time.time()
    fil_path = Path(fil_path)
    out_dir = Path(out_dir) if out_dir is not None else fil_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(meta or {})
    hdr, data = read_fil(fil_path)
    ns, nch = data.shape
    tsamp = float(hdr["tsamp"])
    tstart = float(hdr["tstart"])
    keep = keep_rows(keep_mjd, tstart, tsamp, ns)
    keep_bounds: List[int] = []
    if keep is not None:
        idx = np.flatnonzero(keep)
        if idx.size < 16:
            raise ValueError(f"{fil_path}: keep_mjd selects only {idx.size} samples")
        a0, a1 = int(idx[0]), int(idx[-1]) + 1
        code0, _e, _r = sample_sources(segments, ns)
        data = data[a0:a1]
        keep = keep[a0:a1]
        tstart += a0 * tsamp / 86400.0
        if segments or not keep.all():
            code0 = code0[a0:a1].copy()
            code0[~keep] = SRC_NAMES.index("gap")
            segments = _runs_from_code(code0)
        if keep.all():
            keep = None
        else:
            keep_bounds = [int(i) for i in np.flatnonzero(np.diff(keep.astype(np.int8))) + 1]
        meta["keep_mjd"] = [[None if a is None else float(a), None if b is None else float(b)]
                            for a, b in keep_mjd]
        ns = int(data.shape[0])
    if ns < 16:
        raise ValueError(f"{fil_path}: only {ns} samples")
    freqs = channel_freqs_mhz(hdr)
    ftop = float(freqs.max())
    tobs = ns * tsamp
    data_cn = np.ascontiguousarray(data.T, dtype=np.float32)
    del data
    if keep is not None:
        data_cn[:, ~keep] = 0.0
        valid_raw_frac = float(np.mean(data_cn[:, keep] != 0.0))
    else:
        valid_raw_frac = float(np.mean(data_cn != 0.0))
    src_code, src_edges, src_runs = sample_sources(segments, ns)
    blk_edges = sorted(set(src_edges or []) | set(keep_bounds)) or None
    data_cn, valid_cn, stats = clean_channels(data_cn, tsamp, block_s=block_s, clip_sigma=clip_sigma,
                                              edges=blk_edges)
    if keep is not None:              # zap on the kept rows' valid fraction, not the whole span
        stats["valid_frac"] = valid_cn[:, keep].mean(axis=1)
    zap = zap_mask(stats, zap_z=zap_z, extra=extra_zap)

    # zero-DM clip (only when the pulsar sweeps > 20 samples across the band)
    sweep = K_DM_S * dm * (1.0 / freqs.min() ** 2 - 1.0 / ftop ** 2) / tsamp
    n_zerodm = 0
    if zerodm_sigma and sweep > 20 and (~zap).sum() >= 4:
        good = ~zap
        z0 = data_cn[good].sum(axis=0) / np.sqrt(np.maximum(1, valid_cn[good].sum(axis=0)))
        med, sig = _robust(z0[:: max(1, z0.size // 200000)])
        badt = np.abs(z0 - med) > zerodm_sigma * sig
        n_zerodm = int(badt.sum())
        if n_zerodm:
            data_cn[:, badt] = 0.0
            valid_cn[:, badt] = False

    # phase model
    p_text = Path(par_path).read_text()
    model = None
    pm_err = ""
    if phase_model == "pint":
        try:
            model = pint_phase_model(par_path, tstart, tobs, ftop, python=python)
        except Exception as exc:                                   # noqa: BLE001
            pm_err = f"PINT failed ({exc}); spin-only fallback"
            if log:
                log.warning("%s", pm_err)
    if model is None and phase_model == "topo-const":          # synthetic data / tests only
        pp = parse_par(p_text)
        f0 = _pfloat(pp["F0"]) if "F0" in pp else 1.0 / _pfloat(pp["P0"])
        tg = np.arange(-120.0, tobs + 122.0, 2.0)
        model = PhaseModel(tg, f0 * tg, np.full(tg.size, f0), "topo-const")
    if model is None:
        if ra_deg is None or dec_deg is None:
            from .catalog import dms_to_deg, hms_to_deg
            pp = parse_par(p_text)
            ra_deg, dec_deg = hms_to_deg(pp["RAJ"]), dms_to_deg(pp["DECJ"])
        model = spin_phase_model(p_text, tstart, tobs, ra_deg=ra_deg, dec_deg=dec_deg)
    f_mid = model.freq(0.5 * tobs)
    p_topo = 1.0 / f_mid
    nbin = nbin_for(p_topo, tsamp)
    nsub = max(1, int(round(tobs / sub_s)))

    cube, cnt = fold_cube(data_cn, valid_cn, freqs, tsamp, model, dm, nbin, nsub, zap)
    good = ~zap
    # ---- DM trials (channel rotation of the t-scrunched cube)
    chan_prof = cube.sum(axis=0)                                   # [nch, nbin]
    # theoretical per-bin noise (unit-variance samples): sqrt(valid samples per bin)
    cnt_good = cnt[:, good, :] if good.any() else cnt
    sig_th = float(np.sqrt(max(1.0, cnt_good.sum(axis=(0, 1)).mean())))
    _r = boxcar_snr(chan_prof[good].sum(axis=0) if good.any() else np.zeros(nbin))
    sig_ref = noise_sigma(sig_th, (chan_prof[good].sum(axis=0) if good.any() else np.zeros(nbin))[_r[5]])
    half = max(10.0, 0.1 * dm)
    dm_trials = np.linspace(dm - half, dm + half, n_dm)
    dm_trials = dm_trials[dm_trials >= 0] if np.any(dm_trials >= 0) else dm_trials
    dm_snr = np.zeros(dm_trials.size)
    for i, dmt in enumerate(dm_trials):
        sh = dm_shift_bins(freqs[good], dmt - dm, f_mid, nbin)
        prof = rotate(chan_prof[good], sh).sum(axis=0) if good.any() else np.zeros(nbin)
        dm_snr[i] = boxcar_snr(prof, sigma=sig_ref)[0]
    best_dm = float(dm_trials[int(np.argmax(dm_snr))])
    # catalogue DM wins ties within the trial resolution (avoid noise-driven DM jitter)
    sh_best = dm_shift_bins(freqs, best_dm - dm, f_mid, nbin)
    cube_bd = rotate(cube, sh_best[None, :])              # [nsub, nch, nbin]
    cube_bd[:, zap, :] = 0.0
    sub_prof = cube_bd[:, good, :].sum(axis=1)                     # [nsub, nbin]
    prof = sub_prof.sum(axis=0)
    _r = boxcar_snr(prof)
    sig = noise_sigma(sig_th, prof[_r[5]])
    snr, i0, w, med, _, off = boxcar_snr(prof, sigma=sig)

    # ---- period trials (sub-integration rotation)
    t_sub = (np.arange(nsub) + 0.5) * (tobs / nsub)
    t_mid = 0.5 * tobs
    dfs = np.linspace(-1.0, 1.0, n_p) / tobs
    p_snr = np.zeros(n_p)
    for i, df in enumerate(dfs):
        s = -df * (t_sub - t_mid) * nbin
        p_snr[i] = boxcar_snr(rotate(sub_prof, s).sum(axis=0), sigma=sig)[0]
    p_trials = 1.0 / (f_mid + dfs)
    best_p = float(p_trials[int(np.argmax(p_snr))])

    # ---- P-Pdot trials (2-D; the dfd = 0 row equals p_snr). Pdot is topocentric and
    # apparent (the ephemeris' own fdot over the observation, binary motion included)
    dfds, ppdot_snr = ppdot_search(sub_prof, tobs, dfs, sig, n_pd=n_pd)
    fdot_eph = (model.freq(0.75 * tobs) - model.freq(0.25 * tobs)) / (0.5 * tobs)
    pdot_eph = float(-fdot_eph / f_mid ** 2)
    pd_trials = -(fdot_eph + dfds) / f_mid ** 2
    jb, ib = np.unravel_index(int(np.argmax(ppdot_snr)), ppdot_snr.shape)

    # ---- outputs
    profile = ((prof - med) / sig).astype(np.float32)
    phase_time = _normalise_rows(sub_prof, off,
                                 np.sqrt(np.maximum(1.0, cnt_good.sum(axis=1).mean(axis=-1))))
    chan_bd = cube_bd.sum(axis=0)
    phase_freq = _normalise_rows(chan_bd, off, np.sqrt(np.maximum(1.0, cnt.sum(axis=0).mean(axis=-1))))
    phase_freq[zap, :] = np.nan
    sub_mjd = tstart + t_sub / 86400.0

    vg = valid_cn[good] if good.any() else valid_cn
    valid_frac = valid_raw_frac
    # ---- effective width (RESULTS 9.11): the measured on-pulse width of a bright fold,
    # else W50 broadened by the fold's bin, the tap sample and stage-1 smearing
    from . import expected as _exp
    w_meas_ms = 1e3 * float(w) * p_topo / float(nbin)
    foff = abs(float(hdr.get("foff", 0.0) or 0.0))
    w_model_ms = _exp.width_model_ms(meta.get("w50_ms"), p_topo, tsamp_s=tsamp, nbin=nbin, dm=dm,
                                     dm_coarse=meta.get("coarse_dm"),
                                     stream_bw_mhz=foff or _exp.STREAM_BW_MHZ,
                                     freq_mhz=float(np.mean(freqs)))
    w_eff_ms, w_src = _exp.effective_width_ms(
        w_model_ms, w_meas_ms, snr,
        snr_min=_exp.WIDTH_SNR_MIN if width_snr_min is None else float(width_snr_min))
    if fixed_w_eff_ms is not None and math.isfinite(float(fixed_w_eff_ms)) and fixed_w_eff_ms > 0:
        w_eff_ms, w_src = float(fixed_w_eff_ms), "fixed"
    # ---- tap sources per sub-integration; per-source profile S/N at the global on-pulse
    # window (mixed jobs: each source folded on its own rows)
    sub_source, sub_frac = sub_sources(src_code, nsub, tsamp)
    present = [SRC_NAMES[c] for c in (0, 1) if np.any(src_code == c)]
    on_idx = (np.arange(i0, i0 + w)) % nbin
    src_stats: Dict[str, Dict[str, Any]] = {}
    for c, name in ((0, "box"), (1, "ring")):
        msk = src_code == c
        if not msk.any():
            continue
        st_: Dict[str, Any] = dict(n_samples=int(msk.sum()), duration_s=float(msk.sum() * tsamp),
                                   n_sub=int(np.sum(sub_source == name)))
        if len(present) == 1:
            st_["snr"] = float(snr)
        else:
            cs_, cn_ = fold_cube(data_cn * msk[None, :], valid_cn & msk[None, :], freqs, tsamp,
                                 model, dm, nbin, nsub, zap)
            cb_ = rotate(cs_, sh_best[None, :])
            cb_[:, zap, :] = 0.0
            p_ = cb_[:, good, :].sum(axis=(0, 1)) if good.any() else np.zeros(nbin)
            cg_ = cn_[:, good, :] if good.any() else cn_
            sg_ = noise_sigma(float(np.sqrt(max(1.0, cg_.sum(axis=(0, 1)).mean()))), p_[off])
            md_ = _robust(p_[off])[0]
            st_["snr"] = float((p_[on_idx] - md_).sum() / (sg_ * math.sqrt(w)))
        src_stats[name] = st_
    # expected S/N along the track (valid = non-zapped valid fraction vs time)
    snr_exp = meta.get("snr_expected")
    snr_exp_w50 = meta.get("snr_expected_w50")
    eqw = None
    if gain_track is not None and snr_expected_fn is not None and len(gain_track) >= 1:
        # per normalisation block: gain interpolated from the track, valid fraction of the
        # non-zapped channels (zapped channels count as lost band)
        gt = np.asarray(gain_track, np.float64).reshape(-1, 2)
        bst = np.asarray(stats["block_starts"], np.int64)
        nb = int(bst.size - 1)
        vb = np.array([vg[:, bst[b]: bst[b + 1]].mean() for b in range(nb)]) * good.mean()
        tb = 0.5 * (bst[:-1] + bst[1:]) * tsamp
        dtb = np.diff(bst) * tsamp
        g_at = np.interp(tstart + tb / 86400.0, gt[:, 0], gt[:, 1])
        # equal-weight fold vs the matched-weight radiometer expectation, over these blocks
        _vd = vb * dtb
        _den = math.sqrt(float(np.sum(_vd)) * float(np.sum(g_at * g_at * _vd)))
        eqw = float(np.sum(g_at * _vd)) / _den if _den > 0 else None
        with_w = _accepts_width(snr_expected_fn)

        def _exp_snr(sel=slice(None), wv=w_eff_ms):
            if with_w:
                return float(snr_expected_fn(g_at[sel], dtb[sel], vb[sel], w_eff_ms=wv))
            return float(snr_expected_fn(g_at[sel], dtb[sel], vb[sel]))
        snr_exp = _exp_snr()
        if with_w:
            snr_exp_w50 = _exp_snr(wv=None)
        else:                                          # a pre-x2/fu-psr caller: its own W
            snr_exp_w50, w_src = snr_exp, "caller"
        # per source: the blocks of that source (blocks never straddle a source change)
        blk_src = np.array([int(src_code[a]) for a in bst[:-1]], np.int64)
        for c, name in ((0, "box"), (1, "ring")):
            if name in src_stats:
                src_stats[name]["snr_expected"] = (_exp_snr(blk_src == c) if len(present) > 1
                                                   else snr_exp)
    eff = float(snr / snr_exp) if snr_exp else None
    snr_exp_eqw = float(snr_exp * eqw) if (snr_exp and eqw) else None
    for st_ in src_stats.values():
        e_ = st_.get("snr_expected")
        st_["efficiency"] = float(st_["snr"] / e_) if e_ else None
    kind = meta.get("kind") or ("box" if present in ([], ["box"])
                                else "ring" if present == ["ring"] else "mixed")
    det = detection(snr, snr_exp, snr_exp_eqw, meta.get("detect_snr_min"))

    meta.update(dict(
        best_dm=best_dm, best_p=best_p, snr=float(snr), snr_expected=snr_exp,
        efficiency=eff, nbin=int(nbin), nsub=int(nsub), nchan=int(nch), tobs_s=float(tobs),
        valid_frac=valid_frac, p_topo_ephem=float(p_topo), pdot_topo_ephem=pdot_eph,
        best_p_ppdot=float(p_trials[ib]), best_pdot=float(pd_trials[jb]),
        snr_ppdot=float(ppdot_snr[jb, ib]), phase_model=model.kind,
        phase_model_note=pm_err, n_zapped=int(zap.sum()),
        zapped_chans=[int(c) for c in np.flatnonzero(zap)],
        on_pulse=[int(i0), int(w)], n_zerodm_clipped=n_zerodm, tstart_mjd=tstart,
        tsamp_s=tsamp, fold_seconds=round(time.time() - t_start, 2),
        w_meas_ms=float(w_meas_ms), w_model_ms=float(w_model_ms), w_eff_ms=float(w_eff_ms),
        width_source=w_src, snr_expected_w50=snr_exp_w50,
        efficiency_w50=float(snr / snr_exp_w50) if snr_exp_w50 else None,
        eqw_factor=eqw, snr_expected_eqw=snr_exp_eqw,
        efficiency_eqw=float(snr / snr_exp_eqw) if snr_exp_eqw else None,
        kind=str(kind), sources=src_stats,
        segments_s=[[float(a * tsamp), float((a + n) * tsamp), str(sx)] for a, n, sx in src_runs],
        **det,
    ))
    meta.setdefault("dm_cat", float(dm))
    meta.setdefault("low_dm", False)
    try:
        from .plot import meta_json as _meta_json            # WEB's serialiser (NaN -> null)
        meta_json = _meta_json(_jsonable(meta))
    except Exception:                                          # noqa: BLE001
        meta_json = json.dumps(_jsonable(meta))
    np.savez(out_dir / "fold.npz",
             profile=profile, phase_time=phase_time.astype(np.float32),
             phase_freq=phase_freq.astype(np.float32), sub_mjd=sub_mjd.astype(np.float64),
             freqs_mhz=freqs.astype(np.float32), dm_trials=dm_trials.astype(np.float32),
             dm_snr=dm_snr.astype(np.float32), p_trials_s=p_trials.astype(np.float64),
             p_snr=p_snr.astype(np.float32), pd_trials=pd_trials.astype(np.float64),
             ppdot_snr=ppdot_snr.astype(np.float32), sub_source=sub_source,
             sub_frac=sub_frac.astype(np.float32),
             seg_t=np.array([[a * tsamp, (a + n) * tsamp] for a, n, _s in src_runs],
                            np.float64).reshape(-1, 2),
             seg_src=np.array([sx for _a, _n, sx in src_runs], dtype="<U5"),
             meta=np.array(meta_json))
    archive = None
    if write_archive:
        try:
            archive = write_psrfits(out_dir / "fold.ar", cube_bd, freqs, sub_mjd, tobs / nsub,
                                    p_topo, best_dm, meta, python=python, zap=zap)
        except Exception as exc:                                   # noqa: BLE001
            meta["archive_error"] = str(exc)[-400:]
            if log:
                log.warning("fold.ar not written: %s", exc)
    res = dict(meta)
    res.update(state="folded", plot=str(out_dir / "plot.png"),
               archive=str(archive) if archive else None, fil=str(fil_path))
    (out_dir / "result.json").write_text(json.dumps(_jsonable(res), indent=1))
    return res


def _jsonable(d):
    if isinstance(d, dict):
        return {k: _jsonable(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_jsonable(v) for v in d]
    if isinstance(d, (np.floating, float)):
        v = float(d)
        return v if math.isfinite(v) else None
    if isinstance(d, (np.integer,)):
        return int(d)
    if isinstance(d, np.bool_):
        return bool(d)
    return d


# ============================================================================ PSRFITS
_AR_SCRIPT = r"""
import json, sys
import numpy as np
import psrchive
z = np.load(sys.argv[1])
cfg = json.loads(str(z["cfg"]))
cube = z["cube"]
nsub, nchan, nbin = cube.shape
ar = psrchive.Archive_new_Archive("PSRFITS")
ar.resize(nsub, 1, nchan, nbin)
ar.set_source(cfg["source"])
ar.set_telescope(cfg.get("telescope", "OVRO"))
for fn, args in (("set_type", ("Pulsar", 1)), ("set_state", ("Intensity", 2))):
    for a in args:
        try:
            getattr(ar, fn)(a)
            break
        except Exception:
            pass
# the cube is ALREADY dedispersed (at cfg["dm"], see the psrfold result.json): store DM 0 so
# psrchive never shifts the channels again (pav -F / psrstat work directly)
ar.set_dispersion_measure(0.0)
ar.set_dedispersed(False)
ar.set_bandwidth(cfg["bw"])
ar.set_centre_frequency(cfg["cfreq"])
try:
    ar.set_coordinates(psrchive.sky_coord(cfg["ra_deg"] * np.pi / 180, cfg["dec_deg"] * np.pi / 180))
except Exception:
    pass
for i in range(nsub):
    it = ar.get_Integration(i)
    it.set_epoch(psrchive.MJD("%.12f" % float(cfg["sub_mjd"][i])))
    it.set_duration(cfg["tsub"])
    it.set_folding_period(cfg["period"])
    for c in range(nchan):
        prof = it.get_Profile(0, c)
        prof.get_amps()[:] = cube[i, c]
        it.set_centre_frequency(c, cfg["freqs"][c])
        it.set_weight(c, float(cfg["weights"][c]))
ar.unload(sys.argv[2])
"""


def write_psrfits(path, cube: np.ndarray, freqs: np.ndarray, sub_mjd: np.ndarray, tsub: float,
                  period: float, dm: float, meta: Dict[str, Any], *, python: str = PULSAR_PYTHON,
                  zap: Optional[np.ndarray] = None, timeout_s: float = 300.0) -> Path:
    """PSRFITS archive of the (dedispersed) folded cube via psrchive python (chr-preview)."""
    path = Path(path)
    nch = cube.shape[1]
    bw = float(freqs[-1] - freqs[0]) * nch / max(1, nch - 1)
    cfg = dict(source=str(meta.get("psr", "PSR")), dm=float(dm), bw=bw,
               cfreq=float(np.mean(freqs)), freqs=[float(f) for f in freqs],
               sub_mjd=[float(m) for m in sub_mjd], tsub=float(tsub), period=float(period),
               weights=[0.0 if (zap is not None and zap[c]) else 1.0 for c in range(nch)],
               ra_deg=float(meta.get("ra_deg", 0.0) or 0.0), dec_deg=float(meta.get("dec_deg", 0.0) or 0.0),
               telescope="OVRO")
    with tempfile.TemporaryDirectory(prefix="psrfold_ar_") as td:
        inp, scr = Path(td, "cube.npz"), Path(td, "mkar.py")
        np.savez(inp, cube=np.asarray(cube, np.float32), cfg=np.array(json.dumps(cfg)))
        scr.write_text(_AR_SCRIPT)
        tmp = Path(td, "fold.ar")
        prefix = str(Path(python).resolve().parent.parent)        # conda env (share/psrheader.fits)
        env = dict(os.environ, PSRCHIVE=prefix, PSRHOME=prefix)
        proc = subprocess.run([python, "-I", str(scr), str(inp), str(tmp)], capture_output=True,
                              text=True, timeout=timeout_s, cwd=td, env=env)
        if proc.returncode != 0 or not tmp.exists():
            raise RuntimeError(f"psrchive failed rc={proc.returncode}: {proc.stderr.strip()[-600:]}")
        _patch_psrfits(tmp, sub_mjd=np.asarray(sub_mjd, np.float64), tsub=float(tsub), freqs=freqs,
                       bw=bw, cfg=cfg)
        shutil.move(str(tmp), str(path))
    return path


def _patch_psrfits(path, *, sub_mjd: np.ndarray, tsub: float, freqs: np.ndarray, bw: float,
                   cfg: Dict[str, Any]) -> None:
    """psrchive python cannot set the PSRFITS start time / observation header of an
    archive built from scratch (STT_* = 0 -> OFFS_SUB ~ 5e9 s, unreadable): fill them in
    with astropy (start = first sub-integration start; site = DSA-110 ITRF)."""
    from astropy.io import fits
    from astropy.coordinates import EarthLocation, SkyCoord
    import astropy.units as u
    mjd0 = float(sub_mjd[0]) - 0.5 * tsub / 86400.0
    imjd = int(math.floor(mjd0))
    sec = (mjd0 - imjd) * 86400.0
    smjd = int(math.floor(sec))
    loc = EarthLocation(lat=SITE_LAT_DEG * u.deg, lon=SITE_LON_DEG * u.deg, height=SITE_HEIGHT_M * u.m)
    with fits.open(path, mode="update") as h:
        p = h[0].header
        p["STT_IMJD"], p["STT_SMJD"], p["STT_OFFS"] = imjd, smjd, sec - smjd
        p["OBSFREQ"], p["OBSBW"], p["OBSNCHAN"] = float(np.mean(freqs)), float(bw), int(len(freqs))
        p["ANT_X"], p["ANT_Y"], p["ANT_Z"] = (float(loc.x.to_value(u.m)), float(loc.y.to_value(u.m)),
                                              float(loc.z.to_value(u.m)))
        p["DATE-OBS"] = _mjd_iso(mjd0)
        if cfg.get("ra_deg") or cfg.get("dec_deg"):
            c = SkyCoord(cfg["ra_deg"] * u.deg, cfg["dec_deg"] * u.deg)
            p["RA"] = c.ra.to_string(unit=u.hour, sep=":", precision=3, pad=True)
            p["DEC"] = c.dec.to_string(unit=u.deg, sep=":", precision=2, alwayssign=True, pad=True)
            p["STT_CRD1"], p["STT_CRD2"] = p["RA"], p["DEC"]
        p["OBSERVER"] = "dsart.psrfold"
        sub = h["SUBINT"]
        sub.data["OFFS_SUB"][:] = (sub_mjd - mjd0) * 86400.0
        h.flush()


def _mjd_iso(mjd: float) -> str:
    import datetime as _dt
    t = _dt.datetime(1858, 11, 17) + _dt.timedelta(days=float(mjd))
    return t.strftime("%Y-%m-%dT%H:%M:%S")


# ============================================================================ synthetic data
def synth_fil(path, *, p0_s: float = 0.5, dm: float = 150.0, nsamp: int = 200_000,
              tsamp: float = 0.000524288, nchan: int = 64, fch1: float = 1498.73474121,
              foff: float = -2.9296875, tstart: float = 61378.9, amp: float = 0.05,
              duty: float = 0.03, seed: int = 1, zero_frac: float = 0.0,
              rfi_chans: Sequence[int] = (), source_name: str = "SYNTH") -> Dict[str, Any]:
    """Gaussian noise + a dispersed Gaussian-pulse train (top-channel reference,
    phase 0 at tstart, constant topocentric period); returns the header."""
    rng = np.random.default_rng(seed)
    freqs = fch1 + foff * np.arange(nchan)
    ftop = freqs.max()
    t = np.arange(nsamp) * tsamp
    data = rng.standard_normal((nsamp, nchan)).astype(np.float32) * 3.0 + 10.0
    sig_ph = duty / 2.355
    for c in range(nchan):
        d = K_DM_S * dm * (1.0 / freqs[c] ** 2 - 1.0 / ftop ** 2)
        ph = ((t - d) / p0_s) % 1.0
        dph = np.minimum(np.abs(ph - 0.5), 1 - np.abs(ph - 0.5))
        data[:, c] += (3.0 * amp * np.exp(-0.5 * (dph / sig_ph) ** 2)).astype(np.float32)
    for c in rfi_chans:
        bursts = rng.random(nsamp) < 0.002
        data[bursts, c] += 300.0
    if zero_frac:
        data[rng.random(data.shape) < zero_frac] = 0.0
    hdr = dict(telescope_id=0, machine_id=0, data_type=1, source_name=source_name,
               tstart=tstart, tsamp=tsamp, fch1=fch1, foff=foff, nchans=nchan, nbits=32,
               nifs=1, nbeams=1, ibeam=0)
    write_fil(path, hdr, data)
    return hdr


def synth_par(path, *, name: str = "J0000+0000", p0_s: float = 0.5, dm: float = 150.0,
              pepoch: float = 61378.9, ra: str = "19:35:47.8", dec: str = "+16:16:39.9") -> None:
    """Isolated-pulsar par whose topocentric period is ~p0 (spin-only; Doppler of
    ~1e-4 is far below a 15-minute fold's resolution)."""
    Path(path).write_text(
        f"PSRJ {name}\nRAJ {ra}\nDECJ {dec}\nF0 {1.0 / p0_s:.15f}\nF1 0\nPEPOCH {pepoch}\n"
        f"DM {dm}\nEPHEM DE440\nUNITS TDB\n")
