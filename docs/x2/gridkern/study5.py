"""Recommended config details: per-position S/N (rho) for KB 1.5x1.5 vs production, beam-weighted mean
S/N gain, and occupied u-columns (FFT lines) / active cells for the fused-FFT shared-memory limit."""
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import study as S  # noqa: E402
import study3 as B  # noqa: E402

c = len(S.p) // 2
prod = B.rho_sb(1, 1, None, None)
for name, ku, kv in (("KB 1.5x1.5", (2.346, 1.5), (2.346, 1.5)), ("KB 1.75x1.75", (2.692, 1.75), (3.058, 1.75))):
    rr = B.rho_sb(1, 1, ku, kv)
    print(f"{name}: rate {S.rate(rr):.3f}")
    for lab, (i, j) in {"centre": (c, c), "half l": (c + 31, c), "half m": (c, c + 31), "edge l": (-1, c),
                        "edge m": (c, -1), "corner": (-1, -1)}.items():
        print(f"   {lab:7s} prod {prod[i, j]:.3f} -> {rr[i, j]:.3f}  (S/N x{rr[i, j] / prod[i, j]:.3f})")
    w = S.g ** 1.5
    print(f"   Euclidean-weighted mean S/N gain x{np.sum(w * rr) / np.sum(w * prod):.3f}; "
          f"beam-weighted (g) x{np.sum(S.g * rr) / np.sum(S.g * prod):.3f}")

# FFT lines: occupied half-plane u columns over all 64 streams (owner grid), nearest vs W_u 1.5
u, v = B.uv_sb(1, 1)
uu = np.where(u < 0, -u, u)
vv = np.where(u < 0, -v, v)
for W in (1, 1.5, 1.75):
    if W == 1:
        cols = np.rint(uu)
        cells = np.unique(np.rint(uu) * 1000 + np.rint(vv))
    else:
        ts = np.arange(-2, 3)
        cu = np.floor(uu)[:, None] + ts
        mu = np.abs(cu - uu[:, None]) < W / 2
        cv = np.floor(vv)[:, None] + ts
        mv = np.abs(cv - vv[:, None]) < W / 2
        cols = np.abs(cu[mu])
        CU = np.repeat(np.where(mu, cu, np.nan), 5, axis=1)
        CV = np.tile(np.where(mv, cv, np.nan), (1, 5))
        m = ~(np.isnan(CU) | np.isnan(CV))
        a, b = CU[m], CV[m]
        fl = a < 0
        cells = np.unique(np.where(fl, -a, a) * 1000 + np.where(fl, -b, b))
    print(f"W_u {W}: occupied u columns {len(np.unique(cols))} (max {int(np.max(cols))}), active half-plane cells "
          f"{len(cells)}")
