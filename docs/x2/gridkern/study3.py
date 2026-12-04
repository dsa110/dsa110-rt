"""Baselines-format variants: each (sub-band, baseline) value placed at the sub-band centre frequency
(64 sub-bands = 16 chgroups x n_sub 4; natural weighting = every core baseline counted).
Per-axis oversampling and per-axis KB kernel applied at the owner."""
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import study as S  # noqa: E402

lam_sb = S.lam.reshape(16, S.N_SUB, -1)                     # (16, 4, 48)
nu_c = (299792458.0 / lam_sb).mean(axis=2)                 # sub-band centre freq
lam_c = 299792458.0 / nu_c                                 # (16, 4)


def uv_sb(su, sv):
    cu = 1.0 / (su * S.N_IMG * S.PIX_RAD)
    cv = 1.0 / (sv * S.N_IMG * S.PIX_RAD)
    u = (S.du[:, None, None] / lam_c[None] / cu).ravel()
    v = (S.dv[:, None, None] / lam_c[None] / cv).ravel()
    return u, v


def rho_sb(su, sv, ku, kv):
    u, v = uv_sb(su, sv)
    fu, fv = u - np.floor(u), v - np.floor(v)
    H, _, _ = np.histogram2d(fu, fv, bins=S.NB, range=[[0, 1], [0, 1]])
    N = H.sum()
    xu, xv = S.p / (su * S.N_IMG), S.p / (sv * S.N_IMG)
    Au = S.A(S.FB, xu, None, 1) if ku is None else S.A(S.FB, xu, S.kb(ku[0], ku[1]), ku[1])
    Av = S.A(S.FB, xv, None, 1) if kv is None else S.A(S.FB, xv, S.kb(kv[0], kv[1]), kv[1])
    num = np.einsum("ix,ij,jy->xy", Au, H, Av)
    den = np.einsum("ix,ij,jy->xy", np.abs(Au) ** 2, H, np.abs(Av) ** 2)
    return num.real / np.sqrt(N * den)


def best(su, sv, Wu, Wv):
    """Best rate over KB betas (shared beta per axis scan, coarse)."""
    bu = [None] if Wu == 1 else [(b, Wu) for b in np.linspace(0.5, 3 * Wu, 14)]
    bv = [None] if Wv == 1 else [(b, Wv) for b in np.linspace(0.5, 3 * Wv, 14)]
    out = (-1, None, None)
    for ku in bu:
        for kv in bv:
            r = S.rate(rho_sb(su, sv, ku, kv))
            if r > out[0]:
                out = (r, ku, kv)
    return out


if __name__ == "__main__":
    base_g = S.rate(S.rho_map(1.0, None, 1, S.p))
    print(f"gridded production (per-channel placement): {base_g:.3f}")
    cases = [  # (su, sv, Wu, Wv, label)
        (1, 1, 1, 1, "baselines, nearest (as benchmarked)"),
        (1, 2, 1, 1, "sigma_v 2 (crop rows between FFT passes)"),
        (1, 1, 2, 1, "KB W2 on u"),
        (1, 2, 2, 1, "KB W2 on u + sigma_v 2"),
        (1, 2, 3, 1, "KB W3 on u + sigma_v 2"),
        (1, 1, 2, 2, "KB W2 both axes"),
        (1, 1, 3, 3, "KB W3 both axes"),
        (2, 2, 1, 1, "sigma 2 both (512x512)"),
    ]
    for su, sv, Wu, Wv, label in cases:
        r, ku, kv = best(su, sv, Wu, Wv)
        rr = rho_sb(su, sv, ku, kv)
        c = len(S.p) // 2
        print(f"{label:42s} rate {r:.3f} (x{r / base_g:.3f} vs gridded prod)  rho edge_l {rr[-1, c]:.3f} "
              f"edge_m {rr[c, -1]:.3f} corner {rr[-1, -1]:.3f}  K1 entries x{Wu * Wv}", flush=True)
