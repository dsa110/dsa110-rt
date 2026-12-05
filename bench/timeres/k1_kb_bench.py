#!/usr/bin/env python
"""K1 cost with owner-kernel entry weights (plan gridkern K2/K3/K3b), GPU.

Times the staged K1 (``--k1 staged``, the production variant; passes of <= 24
fine DMs, 64-row batches, as ``EngineConfig``) on the production 2x baselines
map (ns4-cint4, fold auto) at the production plan's tier-A and tier-B DM
shapes (the worst half's DMs: ``n_fdm``, ``shifts``), for

* ``nearest``: today's CSR (``ent_weight=None``);
* ``kb1.5`` / ``kb1.75``: the production KB CSRs (``owner_kernel.owner_csr``,
  MAP's builder, fixed-shape weights) when the tree has it;
* ``synkb1.5`` / ``synkb1.75``: SYNTHETIC KB CSRs (``csr.synthetic_kb_entries``:
  each value at its nearest cell + a uniform sub-cell offset, spread with
  separable KB weights);

and every K1 variant given (``--variants``). Each timing is checked bit for
bit against ``cpu_fast.k1_fast`` on a 2-row x 3-fine-DM subset.

    python bench/timeres/k1_kb_bench.py --plan /home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
FIXTURE = REPO / "tests" / "fixtures" / "x2" / "dsa110_antpos.npz"


def _cuda_ms(fn, reps: int = 30, warm_s: float = 0.6, trials: int = 3) -> float:
    """Median over ``trials`` of the mean of ``reps`` back-to-back calls,
    after ``warm_s`` of calls (GPU boost clocks ramp over ~100 ms: a cold
    10-call timing read up to 35 % slow)."""
    import torch
    t_end = time.time() + warm_s
    while time.time() < t_end:
        fn()
        torch.cuda.synchronize()
    out = []
    for _ in range(trials):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) / reps)
    return float(np.median(out))


def _inputs(fid: str, dec: float):
    from dsart.x2 import prod_inputs as pi
    from dsart.x2.opoint import opoint_from_id
    from dsart.x2.search.valuemap import dm_inputs_from_value_map

    op = opoint_from_id(fid)
    vm = pi.value_map_for(op, FIXTURE, dec)
    s_main = {8: 0.3534, 10: 0.1932, 12: 0.1055}.get(int(op.bits_main), 1.0)
    s_heavy = {2: 0.0773, 4: 0.0547}.get(int(op.n_sub), 0.1)
    inp = dm_inputs_from_value_map(vm, s_main=s_main, s_heavy=s_heavy, bits_main=op.bits_main)
    return op, vm, inp


def _csrs(vm, inp, kinds, seed=0, fold="auto") -> dict:
    """``nearest`` / ``kbX``: the production builders (``owner_kernel.owner_csr``:
    today's CSR and MAP's ``build_kb_csr``, fixed-shape KB weights); ``synkbX``:
    the SYNTHETIC footprints (``csr.synthetic_kb_entries``), for trees without
    the MAP builder (``kbX`` falls back to them, labelled ``synkbX``)."""
    from dsart.x2.search.csr import csr_from_entries, synthetic_kb_entries

    try:
        from dsart.x2.search.owner_kernel import NEAREST, OwnerKernel, owner_csr
    except ImportError:                                  # pre-MAP tree
        owner_csr = None
    N = inp.csr.n_grid
    cells = [np.asarray(sv.cell_row, np.int64) * N + np.asarray(sv.cell_col, np.int64)
             for sv in vm.streams]
    out = {}
    for k in kinds:
        if k == "nearest":
            out[k] = owner_csr(vm, NEAREST, fold=fold)[0] if owner_csr else inp.csr
            continue
        x = float(k.replace("syn", "")[2:])
        if k.startswith("kb") and owner_csr is not None:
            out[k] = owner_csr(vm, OwnerKernel("kb", x, x), fold=fold)[0]
            continue
        st, va, ce, wt = synthetic_kb_entries(cells, n_grid=N, support=(x, x), seed=seed)
        f = inp.csr.fold if fold == "auto" else fold
        out[f"synkb{x:g}"] = csr_from_entries(st, va, ce, wt, n_values=[len(c) for c in cells],
                                              n_grid=N, fold=f, extra_id=f"synthetic-kb{x}")
    return out


def _tier_specs(plan_path: str, op):
    from dsart.x2.plan import TieredDmPlan, build_tiered_plan_for_opoint
    from dsart.x2.search.geometry import owner_plan_from_tiered

    plan = (TieredDmPlan.from_npz(plan_path, verify=True) if plan_path
            else build_tiered_plan_for_opoint(op))
    halves = [owner_plan_from_tiered(plan, half=h) for h in range(int(plan.n_halves))]
    wh = max(range(len(halves)), key=lambda h: sum(s.n_fdm * s.hop for s in halves[h].dms))
    specs = {}
    for s in halves[wh].dms:                     # the largest DM of each tier
        cur = specs.get(s.tier)
        if cur is None or s.n_fdm * s.hop > cur.n_fdm * cur.hop:
            specs[s.tier] = s
    return wh, halves[wh], specs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", default="/home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz")
    ap.add_argument("--format", default="2x-baselines-ns4-cint4")
    ap.add_argument("--dec", type=float, default=71.63)
    ap.add_argument("--csr", default="nearest,kb1.5,kb1.75")
    ap.add_argument("--variants", default="staged")
    ap.add_argument("--fold", default="auto", help="owner CSR fold: auto | col | row")
    ap.add_argument("--fdm-per-pass", type=int, default=24)
    ap.add_argument("--n-t", type=int, default=64)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--drop-eps", default="", help="also time KB CSRs with w < eps dropped")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    import torch

    from dsart.x2.search.cpu_fast import k1_fast
    from dsart.x2.search.csr import csr_drop_small_weights
    from dsart.x2.search.k1_staged import k1_staged, staged_geometry
    from dsart.x2.search.kernels_triton import csr_tensors, k1_combine

    dev = torch.device("cuda")
    t0 = time.time()
    op, vm, inp = _inputs(a.format, a.dec)
    wh, oplan, specs = _tier_specs(a.plan, op)
    csrs = _csrs(vm, inp, [k for k in a.csr.split(",") if k], fold=a.fold)
    kb_keys = [k for k in csrs if "kb" in k]
    for eps in [float(e) for e in a.drop_eps.split(",") if e]:
        for k in kb_keys:
            if True:
                c2, info = csr_drop_small_weights(csrs[k], eps)
                csrs[f"{k}-drop{eps:g}"] = c2
                print(json.dumps(dict(drop=k, **info)))
    print(f"# inputs {time.time() - t0:.1f}s; worst half {wh}: "
          + ", ".join(f"{s.tier}{s.d} F={s.n_fdm} hop={s.hop}" for s in oplan.dms), flush=True)
    S, V = inp.c_v.shape
    rng = np.random.default_rng(0)
    R = 2400
    codes_h = rng.integers(-7, 8, size=(S, V, R, 2)).astype(np.int8)
    codes = torch.from_numpy(codes_h).to(dev)
    cv = torch.as_tensor(inp.c_v, device=dev)
    wv = torch.as_tensor(inp.weights(), device=dev)
    n_t = int(a.n_t)
    rows = []
    for ck, csr in csrs.items():
        ct = csr_tensors(csr, dev)
        summ = csr.summary()
        for tier, spec in sorted(specs.items()):
            F = int(spec.n_fdm)
            sh_all = np.ascontiguousarray(spec.shifts, dtype=np.int32)
            want = k1_fast(codes_h, c_v=inp.c_v, offset=inp.offset, csr=csr, shifts=sh_all[:3],
                           t_lo=2000, n_t=2, w_v=inp.weights())
            bnd = np.linspace(0, F, -(-F // a.fdm_per_pass) + 1).astype(int)
            uv = torch.empty((F, n_t, csr.n_active, 2), dtype=torch.float32, device=dev)
            for var in [v for v in a.variants.split(",") if v]:
                passes = []
                for f0, f1 in zip(bnd[:-1], bnd[1:]):
                    shp = np.ascontiguousarray(sh_all[int(f0):int(f1)])
                    g = staged_geometry(shp, n_t=n_t)
                    c = dict(ct)
                    c["smax"] = torch.as_tensor(g.smax, dtype=torch.int32, device=dev)
                    passes.append((int(f0), int(f1), torch.from_numpy(shp.copy()).to(dev), g, c))
                shifts_t = torch.from_numpy(sh_all.copy()).to(dev)

                if var == "triton":
                    def run():
                        k1_combine(codes, cv, ct, shifts_t, t_lo=2000, n_t=n_t,
                                   offset=inp.offset, w_v=wv, out=uv)
                else:
                    # staged: production default (KB CSR -> k1_staged_kb); staged-legacy:
                    # the nearest kernel on the same entries (ent_weight stripped: the
                    # unpacked per-entry path = "without K3b"; not bit-exact for KB);
                    # staged+mbN: k1_staged_kb with __launch_bounds__ min blocks N
                    import dsart.x2.search.k1_staged as k1s
                    var_b, *opts = var.split("+")
                    k1s.KB_DEFINES = tuple(("K1KB_MINB", int(o[2:])) for o in opts
                                           if o.startswith("mb"))
                    kw = {}
                    if var_b == "staged-legacy":
                        for p_ in passes:
                            p_[4]["ent_weight"] = None

                    def run():
                        for f0, f1, shp, g, c in passes:
                            k1_staged(codes, cv, c, shp, t_lo=2000, n_t=n_t, offset=inp.offset,
                                      w_v=wv, geom=g, out=uv[f0:f1], **kw)
                try:
                    run()
                    torch.cuda.synchronize()
                    got = uv[:3, :2].cpu().numpy()
                    exact = bool(np.array_equal(got[..., 0], want.real)
                                 and np.array_equal(got[..., 1], want.imag))
                    if var == "staged-legacy" and csr.ent_weight is not None:
                        exact = None                        # a cost reference only
                    ms = _cuda_ms(run, reps=a.reps)
                    us = 1e3 * ms / (F * n_t)
                    r = dict(csr=ck, fold=csr.fold, tier=tier, variant=var, n_fdm=F,
                             hop=int(spec.hop),
                             n_entries=summ["n_entries"], n_active=summ["n_active"],
                             max_entries=summ["max_entries"], us_per_image=round(us, 4),
                             ns_per_entry_image=round(1e3 * us / summ["n_entries"], 4),
                             bit_exact=exact)
                except Exception as e:                              # noqa: BLE001
                    r = dict(csr=ck, tier=tier, variant=var, error=repr(e)[:400])
                rows.append(r)
                print(json.dumps(r), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(dict(rows=rows, worst_half=wh), indent=1))
    return 0 if all(r.get("bit_exact") is not False and "error" not in r for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
