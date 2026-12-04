"""Per-axis variants: oversampling (sigma_u, sigma_v) and kernel (nearest | KB W) chosen per axis.
u <-> l (E-W, FFT axis that is halved by the rfft), v <-> m."""
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import study as S  # noqa: E402


def frac_hist2(su, sv):
    u, _ = S.uv_cells(su)
    _, v = S.uv_cells(sv)
    fu, fv = u - np.floor(u), v - np.floor(v)
    H, _, _ = np.histogram2d(fu, fv, bins=S.NB, range=[[0, 1], [0, 1]])
    return H


def rho2(su, sv, ku, kv):
    """ku/kv: None (nearest) or (beta, W)."""
    H = frac_hist2(su, sv)
    N = H.sum()
    xu = S.p / (su * S.N_IMG)
    xv = S.p / (sv * S.N_IMG)
    Au = S.A(S.FB, xu, None, 1) if ku is None else S.A(S.FB, xu, S.kb(ku[0], ku[1]), ku[1])
    Av = S.A(S.FB, xv, None, 1) if kv is None else S.A(S.FB, xv, S.kb(kv[0], kv[1]), kv[1])
    num = np.einsum("ix,ij,jy->xy", Au, H, Av)
    den = np.einsum("ix,ij,jy->xy", np.abs(Au) ** 2, H, np.abs(Av) ** 2)
    return num.real / np.sqrt(N * den)


def occ2(su, sv, Wu, Wv):
    counts = []
    per = 192 // S.N_SUB
    nf = int(round(max(su, sv) * S.N_IMG))
    for gg, s in S.STREAMS:
        u, _ = S.uv_cells(su, gg, slice(s * per, (s + 1) * per))
        _, v = S.uv_cells(sv, gg, slice(s * per, (s + 1) * per))

        def foot(x, W):
            if W == 1:
                return np.rint(x)[:, None], np.ones((len(x), 1), bool)
            ts = np.arange(-int(np.ceil(W / 2)) - 1, int(np.ceil(W / 2)) + 2)
            c = np.floor(x)[:, None] + ts[None, :]
            return c, np.abs(c - x[:, None]) < W / 2
        cu, mu = foot(u, Wu)
        cv, mv = foot(v, Wv)
        CU = np.repeat(cu, cv.shape[1], axis=1)
        MU = np.repeat(mu, cv.shape[1], axis=1)
        CV = np.tile(cv, (1, cu.shape[1]))
        MV = np.tile(mv, (1, cu.shape[1]))
        m = MU & MV
        a, b = CU[m].astype(np.int64), CV[m].astype(np.int64)
        flip = (a < 0) | ((a == 0) & (b < 0))
        a, b = np.where(flip, -a, a), np.where(flip, -b, b)
        counts.append(len(np.unique(a * (8 * nf) + b)))
    return float(np.mean(counts))


def best_kb(su, sv, W, axis):
    best = (-1, None)
    for beta in np.linspace(0.5, 3.0 * W, 26):
        k = (beta, W)
        r = S.rate(rho2(su, sv, k if axis == "u" else None, k if axis == "v" else None))
        if r > best[0]:
            best = (r, beta)
    return best


if __name__ == "__main__":
    base = S.rate(rho2(1, 1, None, None))
    occ0 = occ2(1, 1, 1, 1)
    print(f"base rate {base:.3f} cells {occ0:.0f}")
    for su, sv in ((2, 1), (1, 2), (2, 2), (1.5, 1), (1, 1.5)):
        r = S.rate(rho2(su, sv, None, None))
        o = occ2(su, sv, 1, 1)
        print(f"nearest, sigma_u {su} sigma_v {sv} (FFT {int(su * 256)}x{int(sv * 256)}): rate {r:.3f} "
              f"(x{r / base:.3f}) cells x{o / occ0:.2f}", flush=True)
    for axis in ("u", "v"):
        r, beta = best_kb(1, 1, 2, axis)
        o = occ2(1, 1, 2 if axis == "u" else 1, 2 if axis == "v" else 1)
        print(f"KB W2 on {axis} only, sigma 1: rate {r:.3f} (x{r / base:.3f}) beta {beta:.2f} cells x{o / occ0:.2f}",
              flush=True)
    # sigma_u 2 nearest + KB2 on v at sigma_v 1
    best = (-1, None)
    for beta in np.linspace(0.5, 6.0, 23):
        r = S.rate(rho2(2, 1, None, (beta, 2)))
        if r > best[0]:
            best = (r, beta)
    o = occ2(2, 1, 1, 2)
    print(f"sigma_u 2 nearest + KB W2 on v: rate {best[0]:.3f} (x{best[0] / base:.3f}) cells x{o / occ0:.2f}")
    # where the response sits: production vs sigma 2x1 vs 2x2, edge / corner values
    for name, args in (("prod", (1, 1)), ("2x1", (2, 1)), ("2x2", (2, 2))):
        rr = rho2(*args, None, None)
        c = len(S.p) // 2
        print(f"{name}: rho edge_l {rr[-1, c]:.3f} edge_m {rr[c, -1]:.3f} corner {rr[-1, -1]:.3f} "
              f"half_l {rr[c + 31, c]:.3f}")
