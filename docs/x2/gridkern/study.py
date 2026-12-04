"""Gridding-kernel / oversampling study for the 2x search (truncation to the searched box accepted).

Exact point-source S/N response of a gridded image relative to a perfect (direct-DFT) image,
from the REAL core uv coverage (82 core antennas, 3321 baselines, 16 chgroups x 192 summed
channels, cell = 1/(N_fft * 45")):

  visibility j at (u_j, v_j) in cells; kernel C (support W cells, evaluated at the EXACT offset);
  a_j(x, y) = A(fu_j, x) A(fv_j, y),  A(f, x) = sum_t C(t - f) exp(2 pi i (t - f) x)
  rho(x, y) = Re sum_j a_j / sqrt(N sum_j |a_j|^2)        (x = l / FoV_fft, y = m / FoV_fft)
  (noise made uniform by a fixed per-pixel weight, folded into the edge-mask multiply)

Rate (Euclidean) inside the searched box (pixels -124..124 of 45"): sum (g rho)^1.5 / sum g^1.5.
Occupancy: unique half-plane cells per (chgroup, sub-band) stream (n_sub 4, 48 summed channels).
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np  # noqa: I001
i0 = np.i0

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "src"))
from dsart.common import constants as C  # noqa: E402

PIX_RAD = 45.0 / 3600.0 * np.pi / 180.0
N_IMG = 256
HALF_SEARCH = 124                       # active pixels 3..252 around centre 128
FWHM = 1.2 * (299792458.0 / 1.405e9) / 4.65
CSF, N_SUB = 2, 4

# ------------------------------------------------------------------ array + visibilities
z = np.load(__import__("pathlib").Path(__file__).resolve().parent / "core_antpos.npz")
e, n = z["e"].astype(np.float64), z["n"].astype(np.float64)
core = (np.abs(n - 0.0) < 3) | (np.abs(e - 9.0) < 3)
assert core.sum() == 82
idx = np.flatnonzero(core)
a, b = np.triu_indices(len(idx), 1)
du = e[idx[a]] - e[idx[b]]
dv = n[idx[a]] - n[idx[b]]
assert len(du) == 3321
arm = np.where(np.abs(n[idx]) < 3, "EW", "NS")
cls = np.array([f"{arm[i]}-{arm[j]}" for i, j in zip(a, b)])
nu = np.array([[C.freq_GHz(g, ch) for ch in range(C.NCHAN_PER_CHGROUP)] for g in range(C.N_CHGROUP)])
nu_eff = nu.reshape(C.N_CHGROUP, -1, CSF).mean(axis=2) * 1e9            # (16, 192) Hz
lam = 299792458.0 / nu_eff


def uv_cells(sigma: float, g=None, chans=None):
    """(u, v) in uv cells for oversampling sigma (cell = 1/(sigma*256*pix))."""
    cell = 1.0 / (sigma * N_IMG * PIX_RAD)
    L = lam if g is None else lam[g:g + 1, chans]
    u = du[:, None, None] / L[None] / cell
    v = dv[:, None, None] / L[None] / cell
    return u.ravel(), v.ravel()


# ------------------------------------------------------------------ kernels
def kb(beta, W):
    def c(d):
        d = np.asarray(d, float)
        arg = 1.0 - (2.0 * d / W) ** 2
        return np.where(arg >= 0, i0(beta * np.sqrt(np.clip(arg, 0, None))), 0.0)
    return c


def A(f, x, kernel, W):
    """A(f, x) for fractional offsets f (array) and image coords x (array) -> [len(f), len(x)]."""
    f = np.asarray(f, float)[:, None]
    x = np.asarray(x, float)[None, :]
    if kernel is None:                                  # nearest cell
        d = np.where(f < 0.5, -f, 1.0 - f)              # rint(u) - u
        return np.exp(2j * np.pi * d * x)
    out = 0
    for t in range(-int(np.ceil(W / 2)) - 1, int(np.ceil(W / 2)) + 2):
        d = t - f
        w = kernel(d) * (np.abs(d) < W / 2)
        out = out + w * np.exp(2j * np.pi * d * x)
    return out


NB = 64
_hist_cache = {}


def frac_hist(sigma):
    if sigma not in _hist_cache:
        u, v = uv_cells(sigma)
        fu, fv = u - np.floor(u), v - np.floor(v)
        H, _, _ = np.histogram2d(fu, fv, bins=NB, range=[[0, 1], [0, 1]])
        _hist_cache[sigma] = H
    return _hist_cache[sigma]


FB = (np.arange(NB) + 0.5) / NB


def rho_map(sigma, kernel, W, p):
    """rho on the separable grid of pixel offsets p (x = y grid)."""
    H = frac_hist(sigma)
    N = H.sum()
    x = p / (sigma * N_IMG)
    Au = A(FB, x, kernel, W)                             # [NB, nx]
    num = np.einsum("ix,ij,jy->xy", Au, H, Au)           # sum_j A(fu,x) A(fv,y)
    den = np.einsum("ix,ij,jy->xy", np.abs(Au) ** 2, H, np.abs(Au) ** 2)
    return num.real / np.sqrt(N * den)


p = np.linspace(-HALF_SEARCH, HALF_SEARCH, 125)
P, Q = np.meshgrid(p, p, indexing="ij")
g = np.exp(-4 * np.log(2) * ((P * PIX_RAD) ** 2 + (Q * PIX_RAD) ** 2) / FWHM ** 2)
G15 = np.sum(g ** 1.5)


def rate(rho):
    return float(np.sum((g * np.clip(rho, 0, None)) ** 1.5) / G15)


# ------------------------------------------------------------------ occupancy
STREAMS = [(gg, s) for gg in (0, 5, 10, 15) for s in (0, 3)]


def occupancy(sigma, W):
    nfft = int(round(sigma * N_IMG))
    counts = []
    per = 192 // N_SUB
    for gg, s in STREAMS:
        u, v = uv_cells(sigma, gg, slice(s * per, (s + 1) * per))
        if W == 1:
            cu, cv = np.rint(u).astype(np.int64)[:, None], np.rint(v).astype(np.int64)[:, None]
        else:
            ts = np.arange(-int(np.ceil(W / 2)) - 1, int(np.ceil(W / 2)) + 2)
            fu, fv = np.floor(u), np.floor(v)
            cu_all = fu[:, None] + ts[None, :]
            cv_all = fv[:, None] + ts[None, :]
            ok_u = np.abs(cu_all - u[:, None]) < W / 2
            ok_v = np.abs(cv_all - v[:, None]) < W / 2
            cu = np.where(ok_u, cu_all, np.nan)
            cv = np.where(ok_v, cv_all, np.nan)
            cu = np.repeat(cu, len(ts), axis=1)
            cv = np.tile(cv, (1, len(ts)))
            m = ~(np.isnan(cu) | np.isnan(cv))
            cu, cv = cu[m].astype(np.int64)[:, None], cv[m].astype(np.int64)[:, None]
        cu, cv = cu.ravel(), cv.ravel()
        flip = (cu < 0) | ((cu == 0) & (cv < 0))
        cu, cv = np.where(flip, -cu, cu), np.where(flip, -cv, cv)
        key = cu * (4 * nfft) + cv
        counts.append(len(np.unique(key)))
    return float(np.mean(counts)), int(np.min(counts)), int(np.max(counts))


# ------------------------------------------------------------------ run
if __name__ == "__main__":
    t0 = time.time()
    out = {}
    # baseline: nearest cell at sigma 1 (production)
    base_rho = rho_map(1.0, None, 1, p)
    base_rate = rate(base_rho)
    base_occ = occupancy(1.0, 1)
    print(f"production nearest, sigma 1: rate {base_rate:.3f} of PB-in-box; cells/stream "
          f"{base_occ[0]:.0f} ({base_occ[1]}-{base_occ[2]})  [{time.time() - t0:.0f}s]")
    sinc = np.sinc(P / N_IMG) * np.sinc(Q / N_IMG)
    print(f"  (random-offset sinc*sinc model would give {rate(sinc):.3f})")
    i_c = len(p) // 2
    for k, (pp, qq) in {"edge l": (HALF_SEARCH, 0), "edge m": (0, HALF_SEARCH),
                        "corner": (HALF_SEARCH, HALF_SEARCH), "half l": (62, 0),
                        "half m": (0, 62)}.items():
        ii = np.argmin(np.abs(p - pp)); jj = np.argmin(np.abs(p - qq))
        print(f"  rho {k:7s} = {base_rho[ii, jj]:.3f}  (sinc model {sinc[ii, jj]:.3f})")
    # by baseline class at sigma 1, nearest
    out["base"] = dict(rate=base_rate, occ=base_occ)
    rows = []
    for sigma in (1.0, 1.25, 1.5, 2.0):
        for W in (1, 2, 3, 4, 5, 6):
            if W == 1:
                rr = rate(rho_map(sigma, None, 1, p)); beta = None
            else:
                best = (-1, None)
                for beta in np.linspace(0.5, 3.0 * W, 26):
                    r_ = rate(rho_map(sigma, kb(beta, W), W, p))
                    if r_ > best[0]:
                        best = (r_, beta)
                rr, beta = best
            occ = occupancy(sigma, W)
            rows.append(dict(sigma=sigma, W=W, beta=beta, rate=rr, gain=rr / base_rate,
                             cells=occ[0], cells_ratio=occ[0] / base_occ[0],
                             nfft=int(round(sigma * N_IMG))))
            print(f"sigma {sigma:4.2f} N_fft {int(round(sigma * N_IMG)):3d} W {W} beta "
                  f"{'-' if beta is None else f'{beta:5.2f}'}: rate {rr:.3f} (x{rr / base_rate:.3f}) "
                  f"cells/stream {occ[0]:6.0f} (x{occ[0] / base_occ[0]:.2f})  [{time.time() - t0:.0f}s]",
                  flush=True)
    out["rows"] = rows
    json.dump(out, open(str(__import__("pathlib").Path(__file__).resolve().parent / "study.json"), "w"), indent=1)
