#!/usr/bin/env python3
"""Cutout build time with the owner kernel (docs/x2/gridkern/PLAN.md K6, Phase B).

One owner half of the production tiered plan on this GPU, the op-point's value
map, a random-code in-memory ring (instant ``wait_window``), two engine cycles
(sigma history), then ``CutoutProducer.build_arrays`` on a C2-shaped request
(n_t 512, stamps), timed per DM and in total; GPU memory peak. The owner CSR
is ``nearest`` (today's) or KB ``Wu x Wv`` built from the value map's exact uv
by the float64 reference (``search2x_ref.ref_kb_entries`` + ``ref_owner_csr``;
the K1 ent_weight kernels decide whether the weights are applied -- the entry
count, which sets the cost, is the same). ``--annulus`` times a re-centred
annulus request (three K1 passes over the same codes; recentre.py).

Never against a live ring; run with observing stopped or on a free GPU::

    python bench/timeres/cutout_reimage_bench.py --plan /home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz \\
        --kernel kb --support 1.75,1.75 --half 0 --reps 2 --out /tmp/cutout_bench.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests" / "fixtures" / "x2" / "dsa110_antpos.npz"


class PoolRing:
    """Random frame bytes per owned DM; every window is 'complete' at once."""

    def __init__(self, oplan, fmt, pool_rows: int = 8192, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.rb = int(fmt.row_bytes)
        self.pool = {s.d: rng.integers(0, 256, size=(s.n_stream, pool_rows, self.rb),
                                       dtype=np.uint8) for s in oplan.dms}

    @property
    def row_bytes(self):
        return self.rb

    def wait_window(self, d, t_first, n_rows, timeout_s=None):
        p = self.pool[d]
        idx = np.mod(np.arange(int(t_first), int(t_first) + int(n_rows)), p.shape[1])
        return np.ascontiguousarray(p[:, idx]), np.ones((p.shape[0], int(n_rows)), bool)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--opoint", default="2x-baselines-ns4-cint4")
    ap.add_argument("--plan", default="", help="tiered plan npz ('' = built for the op-point)")
    ap.add_argument("--antpos", default=str(FIXTURE))
    ap.add_argument("--dec-deg", type=float, default=16.27)
    ap.add_argument("--half", type=int, default=0)
    ap.add_argument("--kernel", default="nearest", choices=("nearest", "kb"))
    ap.add_argument("--support", default="1.75,1.75")
    ap.add_argument("--beta", default="auto")
    ap.add_argument("--annulus", action="store_true", help="re-centred annulus request")
    ap.add_argument("--n-t", type=int, default=512)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--fft-mode", default="fused")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    import torch

    from dsart.coinc.wire import default_cutout_window
    from dsart.x2 import prod_inputs as pi
    from dsart.x2.opoint import opoint_from_id
    from dsart.x2.plan import TieredDmPlan, build_tiered_plan_for_opoint
    from dsart.x2.ref import search2x_ref as R
    from dsart.x2.search.cutout_service import CutoutImages, CutoutProducer, CutoutRequest
    from dsart.x2.search.engine import EngineConfig, OwnerEngine
    from dsart.x2.search.geometry import owner_plan_from_tiered
    from dsart.x2.search.owner_kernel import parse_owner_kernel
    from dsart.x2.search.valuemap import dm_inputs_from_value_map

    t_setup = time.monotonic()
    op = opoint_from_id(a.opoint)
    vm = pi.value_map_for(op, a.antpos, a.dec_deg)
    plan = TieredDmPlan.from_npz(a.plan, verify=True) if a.plan else build_tiered_plan_for_opoint(op)
    oplan = owner_plan_from_tiered(plan, half=a.half)
    s_main = {8: 0.3534, 10: 0.1932, 12: 0.1055}[int(op.bits_main)]
    s_heavy = {2: 0.0773, 4: 0.0547}[int(op.n_sub)]
    inp = dm_inputs_from_value_map(vm, s_main=s_main, s_heavy=s_heavy, bits_main=op.bits_main)
    kern = parse_owner_kernel(a.kernel, a.support, a.beta)
    n_ent0 = inp.csr.n_entries
    if not kern.is_nearest:
        csr = R.ref_owner_csr(R.ref_kb_entries(vm, kern), n_grid=int(vm.n_grid),
                              fold=inp.csr.fold, extra_id=kern.label())
        inp = replace(inp, csr=csr)
    inputs = {s.d: inp for s in oplan.dms}
    cfg = EngineConfig(backend="gpu", fft_mode=a.fft_mode, families=("b3x",), n_grid=256,
                       wait_timeout_s=5.0, k1_impl="staged", k3b_impl="reg")
    ring = PoolRing(oplan, inp.fmt)
    eng = OwnerEngine(oplan, inputs, ring, cfg)
    for k in (8, 9):
        eng.process_cycle(k)
    torch.cuda.synchronize()
    setup_s = time.monotonic() - t_setup
    value_uv = R.value_uv_cells(vm) if a.annulus else None
    geom = dict(n_grid=256, cell_l_rad=1.0 / (256 * vm.cell_lambda),
                cell_m_rad=1.0 / (256 * vm.cell_lambda), l0_rad=0.0, m0_rad=0.0)
    prod = CutoutProducer(eng, search_node_id=1, gpu_half=a.half % 2, out_root=Path("/tmp"),
                          plan=plan, plan_id=int(plan.plan_id), geometry=geom,
                          value_uv=value_uv)
    spec0 = sorted(oplan.dms, key=lambda s: s.d)[0]
    t_peak = int(9.5 * spec0.hop * oplan.ext_factor(spec0))       # inside cycle 9
    t0, n_t = default_cutout_window(t_peak, a.n_t)
    l_pix, m_pix = (-40, 128) if a.annulus else (100, 150)
    fines = np.asarray(spec0.fine_global)
    req = CutoutRequest(flags=1, event_name="bench", request_id=1, trigger_class_id=0,
                        t_peak_ext=t_peak, t0_ext=t0, n_t=n_t, raw_pre_ext=0, raw_post_ext=0,
                        width_ext=4, stamp_half_px=16, dm_peak_pc_cc=float(spec0.fine_dm[1]),
                        snr_peak=20.0, l_rad=0.0, m_rad=0.0, fine_global_peak=int(fines[1]),
                        coarse_global_peak=int(spec0.d), l_pix=l_pix, m_pix=m_pix, n_stamp_t=64,
                        stamp_dm_halfwidth_pc_cc=150.0, mjd_peak=0.0, plan_id=0, deadline_s=1)
    runs = []
    for _rep in range(int(a.reps)):
        snaps, too_late, raw_bytes = prod.copy_rows(req)
        torch.cuda.reset_peak_memory_stats()
        # per-DM re-imaging time (the cutout's dominant cost), then the full build
        centre = prod.centre_of(req)
        src = CutoutImages(eng, t0_ext=t0, n_t=n_t, raw=snaps, pix=(l_pix, m_pix),
                           centre_pix=centre, value_uv=value_uv if centre else None)
        per_dm = {}
        for k, spec in enumerate(src.specs):
            t = time.monotonic()
            src._dm(k)
            per_dm[int(spec.d)] = round(time.monotonic() - t, 3)
        del src
        t = time.monotonic()
        arrays, status = prod.build_arrays(req, snaps)
        build_s = time.monotonic() - t
        runs.append(dict(build_s=round(build_s, 3), reimage_s_per_dm=per_dm,
                         gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
                         status=status, centre_pix=centre))
        del arrays, snaps
    out = dict(opoint=a.opoint, half=a.half, kernel=kern.label(), annulus=bool(a.annulus),
               n_t=n_t, n_dm=len(oplan.dms), n_fdm=[int(s.n_fdm) for s in oplan.dms],
               tiers=[s.tier for s in oplan.dms], n_entries=int(inp.csr.n_entries),
               n_entries_nearest=int(n_ent0), n_active=int(inp.csr.n_active),
               setup_s=round(setup_s, 1), runs=runs,
               build_s_median=float(np.median([r["build_s"] for r in runs])),
               gpu=torch.cuda.get_device_name(0))
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
