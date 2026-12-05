"""KB weight normalisation at the owner (study9).

Each value's per-axis KB weights w(t - f) can be used raw (the study3 numbers; a fixed
kernel shape, per-value sum varies with the fractional offset f), normalised to sum 1 per
value (PLAN v2 wording; equal visibility weights -> optimal at the image centre), or
anywhere between: w / (sum_t w)^alpha. Rate = Euclidean rate in the searched box (study.rate)
with the exact per-pixel noise (the K4 noise map), baselines format, n_sub 4.
"""
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import study as S  # noqa: E402
import study3 as S3  # noqa: E402


def A_alpha(f, x, beta, W, alpha):
    f = np.asarray(f, float)
    k = S.kb(beta, W)
    s = 0.0
    for t in range(-int(np.ceil(W / 2)) - 1, int(np.ceil(W / 2)) + 2):
        d = t - f
        s = s + k(d) * (np.abs(d) < W / 2)
    return S.A(f, x, k, W) / (s[:, None] ** alpha)


def rho(su, sv, ku, kv, alpha):
    u, v = S3.uv_sb(su, sv)
    fu, fv = u - np.floor(u), v - np.floor(v)
    H, _, _ = np.histogram2d(fu, fv, bins=S.NB, range=[[0, 1], [0, 1]])
    N = H.sum()
    xu, xv = S.p / (su * S.N_IMG), S.p / (sv * S.N_IMG)
    Au = A_alpha(S.FB, xu, ku[0], ku[1], alpha)
    Av = A_alpha(S.FB, xv, kv[0], kv[1], alpha)
    num = np.einsum("ix,ij,jy->xy", Au, H, Av)
    den = np.einsum("ix,ij,jy->xy", np.abs(Au) ** 2, H, np.abs(Av) ** 2)
    return num.real / np.sqrt(N * den)


def main():
    base = S.rate(S.rho_map(1.0, None, 1, S.p))
    print(f"gridded nearest (production) box rate {base:.4f}")
    for W, (bu, bv) in ((1.5, (2.35, 2.35)), (1.75, (2.69, 3.06))):
        print(f"KB {W}x{W}  beta {bu},{bv}")
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            r = rho(1, 1, (bu, W), (bv, W), alpha)
            c = r[len(S.p) // 2, len(S.p) // 2]
            print(f"  alpha {alpha:4.2f}: rate {S.rate(r):.4f} (x{S.rate(r) / base:.3f})  centre {c:.4f}  "
                  f"edge-l {r[0, len(S.p) // 2]:.4f}  edge-m {r[len(S.p) // 2, 0]:.4f}  corner {r[0, 0]:.4f}")
        # re-optimise beta at alpha 0 and 1 (coarse)
        for alpha in (0.0, 1.0):
            best = (-1, None)
            for b1 in np.linspace(1.5, 4.0, 11):
                for b2 in np.linspace(1.5, 4.0, 11):
                    rr = S.rate(rho(1, 1, (b1, W), (b2, W), alpha))
                    if rr > best[0]:
                        best = (rr, (round(b1, 2), round(b2, 2)))
            print(f"  alpha {alpha:.0f} best beta {best[1]}: rate {best[0]:.4f}")


if __name__ == "__main__":
    main()
