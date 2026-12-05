#!/usr/bin/env python
"""Precompute psrfold's RING-tap response map (x2/fu-psr; the fan-beam pair of annulus.py).

The ring tap (``dsart.x2.psr.tap.RingTapGeom``) evaluates each arm's 1-D fan beam at the
pulsar's exact fractional offsets ``(i, j)`` (EW beam ``i`` = image column offset, NS
beam ``j`` = row offset) and writes ``aw EW + bw NS`` (``aw, bw = sqrt(a2), sqrt(b2)``
normalised). For a unit point source at ``(i, j)`` (pixel offsets from the phase centre)
every value ``v`` (a redundancy class of ``n_v`` baselines, exact sub-band-centre uv
``(u1_v, v1_v)`` in 1-D cells, placed at ``k_v = rint`` of its own arm's coordinate)
contributes ``n_v cos(dphi_v)`` with

    EW value: dphi = 2 pi ((k_v - u1_v) i - v1_v j) / n1
    NS value: dphi = 2 pi ((k_v - v1_v) j - u1_v i) / n1

(the 1-D cell rounding and the other axis' baseline component -- the fan beam integrates
across it; ``tests/x2/test_annulus.py::_arm_model``). Relative to the perfect full-array
image (natural weighting, peak ``sqrt(n_total)``), as the box maps
(``gen_gridkern_response.py``):

    rho_ring(i, j) = sum_{v on an arm} n_v cos(dphi_v) / (sqrt(a2 + b2) sqrt(n_total))

= ``expected_ratio`` (0.711) at the phase centre; no beam-to-beam scalloping (the tap is
AT the pulsar, not at the nearest beam centre; the annulus DETECTOR's scalloping is in
``test_annulus.py::test_scalloping_mean_matches_model``). Bandwidth smearing within a
2.9 MHz sub-band is ignored (as for the box maps).

Writes ``configs/x2/gridkern_response/baselines__ring.npz`` (``rho [n_i, n_j]`` float32
on ``p_px`` -- first index l / EW / image col, second m / NS / image row -- and a JSON
``meta``)::

    PYTHONPATH=src python tools/x2/gen_ring_response.py [--dec 16.27]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / "src"))

OUT = HERE / "configs" / "x2" / "gridkern_response" / "baselines__ring.npz"
FIX = HERE / "tests" / "fixtures" / "x2" / "dsa110_antpos.npz"
P_PX = np.arange(-240.0, 240.0 + 1e-9, 2.0)               # 241 offsets, both axes


def value_map(dec_deg: float, opid: str = "2x-baselines-ns4-cint4"):
    from dsart.grid.baseline_grid import build_value_map_for_opoint
    from dsart.grid.sparsity_pattern import core_baseline_mask_from_station_numbers
    from dsart.x2.opoint import opoint_from_id

    z = np.load(FIX)
    return build_value_map_for_opoint(
        opoint_from_id(opid), z["antpos_e"], z["antpos_n"], antpos_u=z["antpos_u"],
        is_core_baseline_mask=core_baseline_mask_from_station_numbers(z["station"]),
        dec_deg=float(dec_deg))


def ring_values(vm, n1: int = 2048, arm_split_m: float = 3.0):
    """Per arm value ``(n_v, A_v, B_v)``: ``dphi = 2 pi (A i + B j) / n1``; plus a2, b2,
    n_total."""
    from dsart.x2.search.annulus import _class_arms, _stream_lambda

    N = int(vm.n_grid)
    nh = n1 // 2
    cell1 = float(vm.cell_lambda) * N / n1
    arm_cls, _ = _class_arms(vm, arm_split_m)
    uvw = vm.classes.class_uvw_m
    out = {0: ([], [], []), 1: ([], [], [])}
    n_total = 0.0
    for s, sv in enumerate(vm.streams):
        lam = _stream_lambda(vm, s)
        cid = np.asarray(sv.class_id, np.int64)
        n = np.asarray(sv.n_contrib, np.float64)
        n_total += float(n.sum())
        u1 = -uvw[cid, 0] / lam / cell1
        v1 = -uvw[cid, 1] / lam / cell1
        for a in (0, 1):
            sel = arm_cls[cid] == a
            own = u1[sel] if a == 0 else v1[sel]
            k = np.rint(own)
            ok = np.abs(k) <= nh
            if a == 0:
                A, B = (k - u1[sel])[ok], (-v1[sel])[ok]
            else:
                A, B = (-u1[sel])[ok], (k - v1[sel])[ok]
            out[a][0].append(n[sel][ok])
            out[a][1].append(A)
            out[a][2].append(B)
    res = {a: tuple(np.concatenate(x) for x in out[a]) for a in (0, 1)}
    a2, b2 = float(res[0][0].sum()), float(res[1][0].sum())
    return res, a2, b2, n_total


def ring_rho(vm, p_px=P_PX, n1: int = 2048) -> tuple:
    vals, a2, b2, n_total = ring_values(vm, n1)
    p = np.asarray(p_px, np.float64)
    acc = np.zeros((p.size, p.size))
    for a in (0, 1):
        n, A, B = vals[a]
        Ei = np.exp(2j * np.pi * np.outer(A, p) / n1)            # [V, P_i]
        Ej = np.exp(2j * np.pi * np.outer(B, p) / n1)            # [V, P_j]
        acc += ((Ei * n[:, None]).T @ Ej).real
    rho = acc / (math.sqrt(a2 + b2) * math.sqrt(n_total))
    return rho, dict(a2=a2, b2=b2, n_total=n_total,
                     expected_ratio=math.sqrt((a2 + b2) / n_total))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dec", type=float, default=16.27)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    t = time.time()
    vm = value_map(a.dec)
    rho, info = ring_rho(vm)
    meta = dict(fmt="baselines", owner_kernel="ring", kind="ring", dec_deg=a.dec, n1=2048,
                generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                axes="rho[i, j]: i = EW offset (l / image col), j = NS offset (m / image row); "
                     "p_px in 45\" pixels from the phase centre",
                definition="sum_{arm values} n cos(dphi) / (sqrt(a2 + b2) sqrt(n_total)) at the "
                           "exact position (tools/x2/gen_ring_response.py)", **info)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, rho=rho.astype(np.float32), p_px=P_PX,
                        meta=np.array(json.dumps(meta)))
    c = P_PX.size // 2
    print(f"wrote {a.out} in {time.time() - t:.1f} s: centre {rho[c, c]:.4f} (expected_ratio "
          f"{info['expected_ratio']:.4f}); min {rho.min():.3f}; at (200, 30) px "
          f"{rho[c + 100, c + 15]:.4f}; at (0, 230) {rho[c, c + 115]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
