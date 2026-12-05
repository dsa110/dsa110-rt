#!/usr/bin/env python
"""Precompute psrfold's exact image-response maps per (corner-turn format, owner kernel).

gridkern PLAN.md K8: psrfold's expected S/N used the sinc x sinc model of nearest-cell
gridding (``expected.gridding_taper``). The exact point-source response of the 2x
image at image offset (l, m) -- relative to a perfect (direct-Fourier) image, with
the noise made uniform per pixel -- comes from the real core uv coverage
(docs/x2/gridkern/README.md, ``study.py``):

    rho(x, y) = Re sum_j A(fu_j, x) A(fv_j, y) / sqrt(N sum_j |A(fu_j, x) A(fv_j, y)|^2)

with ``A(f, x) = sum_t C(t - f) exp(2 pi i (t - f) x)`` for the owner kernel ``C``.
Formats: ``gridded`` = per-channel placement (``study.rho_map``, the production
value map until the K9 switch); ``baselines`` = each class value at its sub-band
centre frequency (``study3.uv_sb``). Kernels: nearest; KB ``W_u x W_v`` with the
production FIXED-SHAPE weights (the study's ``kb``; one constant per axis, which rho
does not see). ``--per-value-norm`` gives the rejected ``sum_t C(t - f) = 1`` per value
variant (``A / A(f, 0)``; box rate x0.983, docs/x2/gridkern/study9.py).

Writes ``configs/x2/gridkern_response/<fmt>__<label>.npz`` (``rho [n_l, n_m]``
float32 on the pixel-offset grid ``p_px`` for both axes -- first index l / image col,
second m / image row -- and a JSON ``meta``). Run on h23 (numpy only)::

    PYTHONPATH=src /home/ubuntu/anaconda3/envs/dsart_h23/bin/python tools/x2/gen_gridkern_response.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "docs" / "x2" / "gridkern"))

import study as S  # noqa: E402
import study3 as S3  # noqa: E402

from dsart.x2.search.owner_kernel import NEAREST, OwnerKernel  # noqa: E402

OUT_DIR = HERE / "configs" / "x2" / "gridkern_response"
P_PX = np.arange(-128.0, 128.0 + 1e-9, 2.0)            # 129 offsets, both axes

CASES = [("gridded", NEAREST), ("baselines", NEAREST),
         ("baselines", OwnerKernel("kb", 1.5, 1.5)), ("baselines", OwnerKernel("kb", 1.75, 1.75))]


def frac_hist(fmt: str) -> np.ndarray:
    if fmt == "gridded":
        return S.frac_hist(1.0)
    if fmt == "baselines":
        u, v = S3.uv_sb(1, 1)
        fu, fv = u - np.floor(u), v - np.floor(v)
        H, _, _ = np.histogram2d(fu, fv, bins=S.NB, range=[[0, 1], [0, 1]])
        return H
    raise ValueError(f"format {fmt!r}: gridded | baselines")


def axis_A(kernel, W, beta, x, *, normalise=False) -> np.ndarray:
    """``A(f, x) [NB, nx]`` on the study's fractional-offset bins (S.FB)."""
    if kernel == "nearest":
        return S.A(S.FB, x, None, 1)
    A = S.A(S.FB, x, S.kb(beta, W), W)
    if normalise:
        A = A / S.A(S.FB, np.zeros(1), S.kb(beta, W), W)          # sum_t C(t - f) per f
    return A


def rho(fmt: str, kern: OwnerKernel, p_px=P_PX, *, normalise=False) -> np.ndarray:
    H = frac_hist(fmt)
    Ntot = H.sum()
    x = np.asarray(p_px, np.float64) / S.N_IMG
    bu, bv = kern.betas()
    name = "nearest" if kern.is_nearest else "kb"
    Au = axis_A(name, kern.wu, bu, x, normalise=normalise)
    Av = axis_A(name, kern.wv, bv, x, normalise=normalise)
    num = np.einsum("ix,ij,jy->xy", Au, H, Av)
    den = np.einsum("ix,ij,jy->xy", np.abs(Au) ** 2, H, np.abs(Av) ** 2)
    return num.real / np.sqrt(Ntot * den)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--per-value-norm", action="store_true",
                    help="KB weights normalised to sum_t C(t - f) = 1 per value (rejected, study9) "
                         "instead of the production fixed shape")
    ap.add_argument("--raw", action="store_true", help="accepted for compatibility; the default")
    args = ap.parse_args(argv)
    norm = bool(args.per_value_norm)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c = len(P_PX) // 2
    for fmt, kern in CASES:
        t0 = time.time()
        r = rho(fmt, kern, normalise=norm)
        r_un = rho(fmt, kern, normalise=not norm) if not kern.is_nearest else r
        rate = S.rate(rho(fmt, kern, S.p, normalise=norm))
        lab = kern.label()
        e124 = int(np.argmin(np.abs(P_PX - 124)))
        meta = dict(fmt=fmt, owner_kernel=lab, wu=kern.wu, wv=kern.wv, betas=list(kern.betas()),
                    normalised=norm, axes="rho[i_l, i_m]: first index l (image col), second m "
                    "(image row); offsets p_px in 45\" pixels from the image centre",
                    model="docs/x2/gridkern/study.py rho (real core uv, 82 antennas, 3321 "
                          "baselines; noise flattened per pixel)",
                    rate_box=round(rate, 4), rho_centre=float(r[c, c]),
                    rho_edge_l=float(r[e124, c]), rho_edge_m=float(r[c, e124]),
                    rho_corner=float(r[e124, e124]),
                    max_abs_other_normalisation_minus_this=float(np.max(np.abs(r_un - r))),
                    generator="tools/x2/gen_gridkern_response.py", t_unix=time.time())
        fn = out / f"{fmt}__{lab}.npz"
        np.savez_compressed(fn, rho=r.astype(np.float32), p_px=P_PX, meta=np.array(json.dumps(meta)))
        print(f"{fn.name}: rate {rate:.3f}  centre {r[c, c]:.4f}  edge l {r[e124, c]:.3f}  "
              f"edge m {r[c, e124]:.3f}  corner {r[e124, e124]:.3f}  "
              f"|other norm - this| {meta['max_abs_other_normalisation_minus_this']:.1e}  "
              f"flip-m asym {float(np.max(np.abs(r - r[:, ::-1]))):.1e}  "
              f"({time.time() - t0:.1f} s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
