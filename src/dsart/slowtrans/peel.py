"""Peel-lite (scratch/slowtrans/peel_lite.py, productionised) and the bright-source list of a chunk.

After the static deep-CLEAN model is in MODEL_DATA, fit a complex amplitude per (integration, sub-band) for each of
the K brightest apparent NVSS sources (plus A-team sources whose sidelobe response matters) against the residual
<data_column> - MODEL_DATA and add the fit into MODEL_DATA, so the per-integration residual images (-subtract-model)
also remove their time/frequency-variable response. Linearised position terms (dl, dm) are fitted for main-beam
sources brighter than imaging.peel_pos_terms_above_jy.

'Apparent' here is S_NVSS x pb(r) (Jy, no flux-scale factor), the convention the thresholds peel_min_app_jy,
peel_pos_terms_above_jy and selfcal_above_app_jy were tuned with in the prototype.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .common import nvss_catalog, pb_gauss

C = 299792458.0
MAIN_BEAM_DEG = 4.5          # inside: Gaussian primary beam; 4.5-7 deg: imaging.sidelobe_level
SIDELOBE_MAX_DEG = 7.0
NVSS_MAX_SEP_DEG = 8.0       # as peel_lite.py
ATEAM_EXCLUDE_ARCMIN = 15.0  # NVSS components this close to a peeled A-team source are dropped (degenerate columns)


def _sep_lm(ra_deg, dec_deg, ra0_deg, dec0_deg):
    ra, de = np.radians(np.asarray(ra_deg, float)), np.radians(np.asarray(dec_deg, float))
    ra0, de0 = math.radians(ra0_deg), math.radians(dec0_deg)
    l = np.cos(de) * np.sin(ra - ra0)
    m = np.sin(de) * np.cos(de0) - np.cos(de) * np.sin(de0) * np.cos(ra - ra0)
    c = np.sin(de) * np.sin(de0) + np.cos(de) * np.cos(de0) * np.cos(ra - ra0)
    return l, m, np.degrees(np.arccos(np.clip(c, -1, 1)))


def ateam_response(r_deg, cfg: dict):
    """Fractional response of the array to a source r_deg from the beam centre: Gaussian main beam inside 4.5 deg,
    imaging.sidelobe_level from 4.5 to 7 deg, Gaussian (negligible) beyond."""
    im = cfg["imaging"]
    r = np.asarray(r_deg, float)
    g = pb_gauss(r, 1.405e9, float(im["pb_fwhm_deg_at_1405"]))
    return np.where((r >= MAIN_BEAM_DEG) & (r <= SIDELOBE_MAX_DEG), float(im["sidelobe_level"]), g)


def _track_ra0(ra0_deg: float, half_span_deg: float, n: int = 7) -> list:
    """Beam-centre RAs sampled along the chunk (the sky drifts through the fixed beam): ra0 alone when
    half_span_deg <= 0."""
    if not half_span_deg or half_span_deg <= 0:
        return [ra0_deg]
    return [ra0_deg + float(k) for k in np.linspace(-half_span_deg, half_span_deg, n)]


def source_list(ra0_deg: float, dec0_deg: float, cfg: dict, max_report: int = 20, half_span_deg: float = 0.0) -> list:
    """Bright sources of the field, brightest first: dicts name, ra, dec, r_deg, app_jy, nvss_mjy, kind
    ('nvss'|'ateam'), peel (in the peel set), pos_terms, main_beam. The peel set = the peel_k brightest NVSS
    (>= 100 mJy catalogue) with app_jy > peel_min_app_jy and r < 8 deg, plus every A-team source whose response
    exceeds peel_min_app_jy (not counted against peel_k).

    r_deg is the separation at the chunk mid. With imaging.peel_select == "chunk_max" (and half_span_deg > 0, the
    beam-centre drift from the chunk mid to either end) app_jy is the MAXIMUM apparent flux along the chunk, so a
    source entering or leaving the beam is peeled: live 2026-12-07T085157 NVSS J055118+163641 (2.0 Jy) fell from
    ~0.45 to ~0.12 Jy apparent across the chunk, was 0.19 Jy at the mid (< peel_min_app_jy) and left 6 step
    events on its N-S PSF arm."""
    im = cfg["imaging"]
    smin = float(im["peel_min_app_jy"]); K = int(im["peel_k"]); pos_thr = float(im["peel_pos_terms_above_jy"])
    fw = float(im["pb_fwhm_deg_at_1405"])
    track = _track_ra0(ra0_deg, half_span_deg if im.get("peel_select", "mid") == "chunk_max" else 0.0)
    out = []
    for a in im.get("ateam") or []:
        _, _, r = _sep_lm(a["ra"], a["dec"], ra0_deg, dec0_deg)
        app = max(float(a["jy"]) * float(ateam_response(_sep_lm(a["ra"], a["dec"], t, dec0_deg)[2], cfg))
                  for t in track)
        if app > smin:
            out.append(dict(name=a["name"], ra=float(a["ra"]), dec=float(a["dec"]), r_deg=float(r), app_jy=app,
                            nvss_mjy=None, kind="ateam", peel=True, main_beam=bool(r < MAIN_BEAM_DEG),
                            pos_terms=bool(r < MAIN_BEAM_DEG and app > pos_thr)))
    nv = nvss_catalog(100)
    _, _, sep = _sep_lm(nv["ra_deg"], nv["dec_deg"], ra0_deg, dec0_deg)
    app = nv["flux_mjy"] / 1e3 * np.max([pb_gauss(_sep_lm(nv["ra_deg"], nv["dec_deg"], t, dec0_deg)[2], 1.405e9, fw)
                                         for t in track], axis=0)
    cand = [i for i in np.argsort(-app) if app[i] > smin and sep[i] < NVSS_MAX_SEP_DEG]
    if out:   # drop NVSS components of peeled A-team sources
        keep = []
        for i in cand:
            d = min(float(_sep_lm(nv["ra_deg"][i], nv["dec_deg"][i], a["ra"], a["dec"])[2]) for a in out)
            if d * 60.0 > ATEAM_EXCLUDE_ARCMIN:
                keep.append(i)
        cand = keep
    for n, i in enumerate(cand[:max(K, max_report)]):
        nm = nv["name"][i]
        nm = nm.decode() if isinstance(nm, bytes) else str(nm)
        out.append(dict(name=nm.replace("NVSS ", ""), ra=float(nv["ra_deg"][i]), dec=float(nv["dec_deg"][i]),
                        r_deg=float(sep[i]), app_jy=float(app[i]), nvss_mjy=float(nv["flux_mjy"][i]), kind="nvss",
                        peel=n < K, main_beam=bool(sep[i] < MAIN_BEAM_DEG),
                        pos_terms=bool(n < K and app[i] > pos_thr and sep[i] < MAIN_BEAM_DEG)))
    out.sort(key=lambda s: -s["app_jy"])
    return out


def needs_selfcal(sources: list, cfg: dict) -> list:
    """Sources (main beam) above imaging.selfcal_above_app_jy apparent (null = selfcal off)."""
    thr = cfg["imaging"].get("selfcal_above_app_jy")
    if thr is None:
        return []
    thr = float(thr)
    return [s for s in sources if s["main_beam"] and s["app_jy"] >= thr]


def _phasors(ph_m: np.ndarray, freq: np.ndarray) -> np.ndarray:
    """exp(2 pi i ph f / c) for ph (bl, K) metres and freq (ch,) -> (bl, ch, K) complex64. Uses the uniform
    channel grid recurrence (complex128 cumprod) when the channels are equally spaced, else direct exp."""
    df = np.diff(freq)
    if freq.size > 2 and np.allclose(df, df[0], rtol=0, atol=1e-3):
        base = np.exp(2j * np.pi * ph_m * (freq[0] / C))              # (bl, K)
        step = np.exp(2j * np.pi * ph_m * (df[0] / C))
        P = np.empty((freq.size,) + ph_m.shape, np.complex128)
        P[0] = base; P[1:] = step
        np.cumprod(P, axis=0, out=P)
        return P.transpose(1, 0, 2).astype(np.complex64)
    return np.exp(2j * np.pi * ph_m[:, None, :] * (freq[None, :, None] / C)).astype(np.complex64)



def antenna_solve(R: np.ndarray, W: np.ndarray, P: np.ndarray, a1: np.ndarray, a2: np.ndarray, nant: int,
                  n_iter: int = 30) -> np.ndarray:
    """Linearised per-antenna gain perturbations towards one direction: minimise
    sum_b,ch W |R_b - (x_i + conj x_j) P_b|^2 (i = a1[b], j = a2[b]) by damped Jacobi iterations.
    R, W, P: (bl, ch) residual, weights, unit-flux source phasors. Returns x (nant,) complex (flux units)."""
    wsum = np.bincount(a1, W.sum(1), nant) + np.bincount(a2, W.sum(1), nant)
    wsum = np.where(wsum > 0, wsum, np.inf)
    RP = (W * R * np.conj(P)).sum(1)                       # sum_ch W R conj(P)
    cRP = (W * np.conj(R) * P).sum(1)
    Wb = W.sum(1)
    x = np.zeros(nant, complex)
    for _ in range(n_iter):
        u = RP - np.conj(x[a2]) * Wb                       # estimates of x_i from baselines where i is first
        v = cRP - np.conj(x[a1]) * Wb                      # estimates of x_j from baselines where j is second
        num = (np.bincount(a1, u.real, nant) + np.bincount(a2, v.real, nant)
               + 1j * (np.bincount(a1, u.imag, nant) + np.bincount(a2, v.imag, nant)))
        x = 0.5 * x + 0.5 * num / wsum
    return x

def peel(ms: str, sources: list, column: str = "DATA", chan_per_sb: int = 48, log=print,
         ant_above_jy: float | None = None) -> dict:
    """Peel-lite on ms: fit + add to MODEL_DATA. sources: entries of source_list() with peel=True. Returns a
    summary (per source median |amp| Jy over (t, sb), timing)."""
    from casacore.tables import table
    t0 = time.time()
    src = [s for s in sources if s.get("peel")]
    if not src:
        return dict(n=0, seconds=0.0, sources=[])
    src = sorted(src, key=lambda s: (not s["pos_terms"], -s["app_jy"]))      # position-term sources first
    NPOS = sum(s["pos_terms"] for s in src); K = len(src)
    dd = [k for k, s in enumerate(src) if ant_above_jy and s["app_jy"] >= float(ant_above_jy)]   # antenna-based
    f = table(ms + "/FIELD", ack=False); ra0, de0 = f.getcol("PHASE_DIR")[0, 0]; f.close()
    sw = table(ms + "/SPECTRAL_WINDOW", ack=False); freq = sw.getcol("CHAN_FREQ")[0]; sw.close()
    lam = C / freq; nch = freq.size; nsb = max(1, nch // chan_per_sb)
    L, M, _ = _sep_lm([s["ra"] for s in src], [s["dec"] for s in src], math.degrees(ra0), math.degrees(de0))
    N = np.sqrt(1 - L * L - M * M)
    t = table(ms, readonly=False, ack=False)
    try:
        tm = t.getcol("TIME"); ut = np.unique(tm)
        amps = np.zeros((len(ut), nsb, K + 2 * NPOS), complex)
        dd_amp = np.zeros((len(ut), nsb, max(1, len(dd))))
        for it, tt in enumerate(ut):
            rows = np.where(tm == tt)[0]; r0, nr = int(rows[0]), int(rows.size)
            if rows[-1] != r0 + nr - 1:
                raise RuntimeError("MS rows are not time-contiguous")
            uvw = t.getcol("UVW", r0, nr); D = t.getcol(column, r0, nr); Mo = t.getcol("MODEL_DATA", r0, nr)
            F = t.getcol("FLAG", r0, nr)
            w = (~F).astype(np.float32); ws = w.sum(-1)
            RI = ((D - Mo) * w).sum(-1) / np.maximum(ws, 1); WI = ws > 0                 # (bl, ch)
            if not WI.any():
                continue
            ph = uvw[:, 0, None] * L + uvw[:, 1, None] * M + uvw[:, 2, None] * (N - 1)   # (bl, K) metres
            P = _phasors(ph, freq)                                                       # (bl, ch, K)
            if NPOS:
                du = (2j * np.pi * uvw[:, 0, None] / lam[None, :])[..., None] * P[..., :NPOS]
                dv = (2j * np.pi * uvw[:, 1, None] / lam[None, :])[..., None] * P[..., :NPOS]
                P = np.concatenate([P, (du * 1e-5).astype(np.complex64), (dv * 1e-5).astype(np.complex64)], axis=-1)
            add = np.zeros_like(RI)
            for s in range(nsb):
                c = slice(chan_per_sb * s, min(nch, chan_per_sb * (s + 1)))
                ww = WI[:, c].ravel()
                if ww.sum() < 4 * P.shape[-1]:
                    continue
                A = P[:, c, :].reshape(-1, P.shape[-1])[ww]; y = RI[:, c].ravel()[ww]
                AhA = A.conj().T @ A; Ahy = A.conj().T @ y
                x = np.linalg.lstsq(AhA.astype(np.complex128), Ahy.astype(np.complex128), rcond=1e-10)[0]
                amps[it, s] = x
                add[:, c] = P[:, c, :] @ x.astype(np.complex64)
            if dd:
                b1 = t.getcol("ANTENNA1", r0, nr); b2 = t.getcol("ANTENNA2", r0, nr)
                nant = int(max(b1.max(), b2.max())) + 1
                Wf = WI.astype(np.float64)
                for k in dd:
                    for s_ in range(nsb):
                        c = slice(chan_per_sb * s_, min(nch, chan_per_sb * (s_ + 1)))
                        Rk = (RI[:, c] - add[:, c]).astype(np.complex128)
                        Pk = P[:, c, k].astype(np.complex128)
                        xa = antenna_solve(Rk, Wf[:, c], Pk, b1, b2, nant)
                        add[:, c] += ((xa[b1] + np.conj(xa[b2]))[:, None] * Pk).astype(np.complex64)
                        dd_amp[it, s_, dd.index(k)] = np.sqrt(np.mean(np.abs(xa[np.unique(np.r_[b1, b2])]) ** 2))
            t.putcol("MODEL_DATA", Mo + add[:, :, None].astype(np.complex64), r0, nr)
    finally:
        t.close()
    np.save(ms.rstrip("/") + ".peel_amps.npy", amps)
    a = np.abs(amps[..., :K])
    summ = [dict(name=s["name"], med_amp_jy=round(float(np.median(a[:, :, k])), 4)) for k, s in enumerate(src)]
    for n, k in enumerate(dd):
        summ[k]["ant_rms_jy"] = round(float(np.median(dd_amp[:, :, n])), 4)
    dt = time.time() - t0
    log(f"peel-lite K={K} ({NPOS} with position terms, {len(dd)} antenna-based) in {dt:.0f} s: "
        + ", ".join(f"{s['name']} {s['med_amp_jy']:.3f}" for s in summ))
    return dict(n=K, n_pos=NPOS, n_ant=len(dd), seconds=round(dt, 1), sources=summ)
