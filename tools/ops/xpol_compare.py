#!/usr/bin/env python
"""Compare an xpol fringe-stopper file with the production file of the same
sub-band (Stokes V search, 2026-12). numpy + h5py only; read-only.

PARALLEL-mode check (``corr_slow --xada-products parallel`` on the test
node: the cada ring then carries a copy of every bada block, and the xpol
reader writes ``<UTC>_sbNN_xypar.hdf5`` with pols [-5, -6]): after aligning
on time and baseline, the xpol data must equal the production
``<UTC>_sbNN.hdf5`` data. Reported per pol: ``max|diff| / max|value|`` and
the element-wise ``max |diff| / |value|``; exit 0 only if both are
<= ``--tol`` and the NaN masks agree.

CROSS-mode sanity (a ``_xy.hdf5`` file, pols [-7, -8]): autos must satisfy
XY = conj(YX) and |XY|^2 <= XX * YY (Cauchy-Schwarz, using the production
file's autos at the same times); the auto cross-hand coherence
|XY| / sqrt(XX YY) (instrumental leakage) is summarised.

Files: the production file is pulled to h23 ``/operations/correlator/``
(kept a few days) and deleted from the node; the xpol files stay on the
node in ``/home/ubuntu/data/xpol`` (copy them off). Several files per side
are concatenated. Example::

    python tools/ops/xpol_compare.py \\
        --prod /operations/correlator/2026-12-13T01:0*_sb00.hdf5 \\
        --xpol /tmp/xpol/2026-12-13T01:0*_sb00_xypar.hdf5
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def load(paths: list[str]) -> dict:
    import h5py

    parts = []
    for path in paths:
        with h5py.File(path, "r") as f:
            h = f["Header"]
            extra = h["extra_keywords"]
            prod = extra["dsart_xpol_products"][()] if "dsart_xpol_products" in extra else None
            parts.append({
                "t": h["time_array"][()],
                "a1": h["ant_1_array"][()].astype(np.int64),
                "a2": h["ant_2_array"][()].astype(np.int64),
                "pol": [int(x) for x in np.ravel(h["polarization_array"][()])],
                "freq": np.ravel(h["freq_array"][()]),
                "vis": f["Data/visdata"][()][:, 0],
                "products": prod.decode() if isinstance(prod, bytes) else prod,
            })
    for q in parts[1:]:
        if q["pol"] != parts[0]["pol"] or not np.array_equal(q["freq"], parts[0]["freq"]):
            raise SystemExit("files on one side disagree in pols / freqs")
    return {
        "t": np.concatenate([q["t"] for q in parts]),
        "a1": np.concatenate([q["a1"] for q in parts]),
        "a2": np.concatenate([q["a2"] for q in parts]),
        "vis": np.concatenate([q["vis"] for q in parts]),
        "pol": parts[0]["pol"], "freq": parts[0]["freq"],
        "products": parts[0]["products"], "files": list(paths),
    }


def align(a: dict, b: dict, tol_s: float):
    """Row indices (ia, ib) of the same (time, ant_1, ant_2) in a and b."""
    ta, tb = np.unique(a["t"]), np.unique(b["t"])
    j = np.clip(np.searchsorted(tb, ta), 1, max(len(tb) - 1, 1))
    cand = np.stack([tb[j - 1], tb[np.minimum(j, len(tb) - 1)]])
    best = cand[np.argmin(np.abs(cand - ta), axis=0), np.arange(len(ta))]
    ok = np.abs(best - ta) * 86400.0 <= tol_s
    tmap = dict(zip(ta[ok], best[ok]))
    bidx = {(t, x, y): i for i, (t, x, y) in enumerate(zip(b["t"], b["a1"], b["a2"]))}
    ia, ib = [], []
    for i, (t, x, y) in enumerate(zip(a["t"], a["a1"], a["a2"])):
        tt = tmap.get(t)
        if tt is None:
            continue
        k = bidx.get((tt, x, y))
        if k is not None:
            ia.append(i)
            ib.append(k)
    return np.asarray(ia, dtype=np.int64), np.asarray(ib, dtype=np.int64), len(tmap)


def compare_parallel(p: np.ndarray, x: np.ndarray) -> dict:
    out = {}
    for k, name in enumerate(("XX", "YY")):
        a, b = p[..., k], x[..., k]
        na, nb = np.isnan(a), np.isnan(b)
        good = ~(na | nb)
        d = np.abs(a[good] - b[good])
        mag = np.abs(a[good])
        nz = mag > 0
        out[name] = {
            "n": int(good.sum()),
            "nan_mismatch": int((na != nb).sum()),
            "max_abs_diff": float(d.max()) if d.size else 0.0,
            "max_diff_over_max_value": float(d.max() / mag.max()) if d.size and mag.max() > 0 else 0.0,
            "max_elementwise_rel": float((d[nz] / mag[nz]).max()) if nz.any() else 0.0,
            "exact_fraction": float((d == 0).mean()) if d.size else 1.0,
        }
    return out


def cross_sanity(p: dict, x: dict, ia: np.ndarray, ib: np.ndarray) -> dict:
    auto = p["a1"][ia] == p["a2"][ia]
    pa, xa = p["vis"][ia][auto], x["vis"][ib][auto]          # (n, nchan, 2)
    xx, yy = pa[..., 0].real, pa[..., 1].real
    xy, yx = xa[..., 0], xa[..., 1]
    good = np.isfinite(xy) & np.isfinite(yx) & (xx > 0) & (yy > 0)
    herm = np.abs(xy - np.conj(yx))[good]
    coh = (np.abs(xy) / np.sqrt(xx * yy))[good]
    return {
        "n_auto_samples": int(good.sum()),
        "auto_hermitian_max_rel": float(herm.max() / np.abs(xy[good]).max()) if herm.size else None,
        "auto_cauchy_schwarz_violations": int((coh > 1.0 + 1e-4).sum()),
        "auto_coherence_p50": float(np.median(coh)) if coh.size else None,
        "auto_coherence_p99": float(np.percentile(coh, 99)) if coh.size else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prod", nargs="+", required=True, help="production *_sbNN.hdf5 file(s)")
    ap.add_argument("--xpol", nargs="+", required=True, help="xpol *_sbNN_xy[par].hdf5 file(s)")
    ap.add_argument("--tol", type=float, default=1e-6,
                    help="parallel mode: pass if both relative metrics <= tol (expect 0)")
    ap.add_argument("--time-tol-s", type=float, default=1.0,
                    help="max |t_prod - t_xpol| for the same integration (12.885 s)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    p, x = load(args.prod), load(args.xpol)
    ia, ib, n_t = align(p, x, args.time_tol_s)
    rep: dict = {
        "prod_files": p["files"], "xpol_files": x["files"],
        "prod_pols": p["pol"], "xpol_pols": x["pol"], "xpol_products": x["products"],
        "freqs_equal": bool(np.array_equal(p["freq"], x["freq"])),
        "n_times_prod": int(len(np.unique(p["t"]))), "n_times_xpol": int(len(np.unique(x["t"]))),
        "n_times_common": int(n_t), "n_rows_common": int(len(ia)),
    }
    if len(ia):
        dt = (x["t"][ib] - p["t"][ia]) * 86400.0
        rep["time_offset_s_max"] = float(np.abs(dt).max())
    ok = rep["freqs_equal"] and len(ia) > 0
    if x["pol"] == [-5, -6]:
        rep["mode"] = "parallel"
        if len(ia):
            rep["per_pol"] = compare_parallel(p["vis"][ia], x["vis"][ib])
            for v in rep["per_pol"].values():
                ok &= (v["max_diff_over_max_value"] <= args.tol
                       and v["max_elementwise_rel"] <= args.tol and v["nan_mismatch"] == 0)
    elif x["pol"] == [-7, -8]:
        rep["mode"] = "cross"
        if len(ia):
            rep["cross_sanity"] = cross_sanity(p, x, ia, ib)
            cs = rep["cross_sanity"]
            ok &= (cs["n_auto_samples"] > 0 and cs["auto_hermitian_max_rel"] is not None
                   and cs["auto_hermitian_max_rel"] < 1e-3
                   and cs["auto_cauchy_schwarz_violations"] == 0)
    else:
        rep["mode"] = "unknown"
        ok = False
    rep["ok"] = bool(ok)
    print(json.dumps(rep, indent=1))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rep, fh, indent=1)
    if len(ia) == 0:
        print("no common (time, baseline) rows: wrong files / sub-band, or "
              "--time-tol-s too small", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
