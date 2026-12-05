#!/usr/bin/env python3
"""Search-side host cost of a C1 candidate flood (gridkern RESULTS §6.7, §9 item 13).

Drives the per-cycle C1 path of one 2x search half on the CPU, exactly as
``OwnerEngine.process_cycle`` + ``OwnerService.step`` run it after the GPU's
top-k D2H:

1. ``decode_topk`` per owned DM (phase C, inside the cycle wall);
2. the engine's ``merge_c1_split`` + threshold (``phase_merge``, inside the wall);
3. ``C1CyclePool.filter`` (de-rate, DM floor, annulus cap, width cap + governor,
   metering; on the cycle thread, after the wall);
4. ``c1_rows_for_cycle`` + the C1 batch header (``make_c1_emit``; the sender
   thread only enqueues).

Input: per DM-cycle a synthetic GPU top-k (``n_top = 224 * hop / 192`` values,
flat indices into ``(n_ch, F, 256^2)`` and packed ``(t, k)``), drawn from a
seeded model of a satellite flood: impulsive emitters with a T-array PSF
(main lobe + row/column sidelobe stripes + scattered grating pixels) spread
over fine DMs (time shifts across trials), widths and chunks, on top of the
noise tail. ``--level`` picks the emitter rate:

* ``normal``   -- noise tail only (~0.1-0.3 candidates / cycle, the 4-36
  rows/min of a quiet half);
* ``moderate`` -- ~1 emitter / DM-cycle;
* ``flood``    -- ~4 emitters / DM-cycle (hundreds of decoded hits per DM);
* ``extreme``  -- ~12 emitters / DM-cycle (every top-k slot above threshold).

``--impl prod`` runs the code on the path; ``--impl ref`` the verbatim fb53a1d copy
(``tests/x2/c1_ref_impl.py``) -- the before/after comparison. ``--profile`` adds a
cProfile of the whole loop. CPU only, single thread::

    PYTHONPATH=src python tools/x2/c1_flood_bench.py --level flood --cycles 200 --impl ref
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

LEVELS = {
    #            emitters / DM-cycle, noise-tail exponential scale
    "normal": dict(n_src=0.0, noise_scale=0.30),
    "moderate": dict(n_src=1.0, noise_scale=0.30),
    "flood": dict(n_src=4.0, noise_scale=0.35),
    "extreme": dict(n_src=12.0, noise_scale=0.40),
    # no spatial structure: a raised noise tail (a Layer-1 sigma under-estimate) puts every
    # top-k slot above threshold at scattered cells -- the worst case of the pairwise
    # suppression in decode and merge (few hits suppress each other)
    "scatter": dict(n_src=0.0, noise_scale=1.5, noise_loc=9.0),
}


def load_ref():
    """``tests/x2/c1_ref_impl.py`` (the fb53a1d C1 path) as a module."""
    path = _REPO / "tests" / "x2" / "c1_ref_impl.py"
    spec = importlib.util.spec_from_file_location("c1_ref_impl", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def owner_plan(opoint: str = "2x-gridded-ns4-cint4", half: int = 0):
    from dsart.x2.opoint import opoint_from_id
    from dsart.x2.plan import build_tiered_plan_for_opoint
    from dsart.x2.search.geometry import owner_plan_from_tiered

    op = opoint_from_id(opoint)
    return owner_plan_from_tiered(build_tiered_plan_for_opoint(op), half=half), op


def synth_dm_topk(rng: np.random.Generator, *, n_ch: int, F: int, n_grid: int, n_top: int,
                  n_filters: int, level: str, chunk: int = 64):
    """One DM-cycle's GPU top-k ``(vals f32, flat_idx i64, tk i32, shape)``."""
    from dsart.x2.search.filters import pack_tk

    par = LEVELS[level]
    P = n_grid * n_grid
    v_l, i_l, tk_l = [], [], []
    n_src = int(rng.poisson(par["n_src"])) if par["n_src"] > 0 else 0
    for _ in range(n_src):
        snr = 9.0 * (1.0 + rng.pareto(1.5))
        l0, m0 = (int(x) for x in rng.integers(0, n_grid, 2))
        ci0 = int(rng.integers(0, n_ch))
        t0 = int(rng.integers(0, chunk))
        f0 = int(rng.integers(0, F))
        span = int(rng.integers(2, F + 1))
        k0 = int(rng.choice(n_filters, p=_k_weights(n_filters)))
        slope = float(rng.uniform(-3.0, 3.0))            # tier samples per fine trial
        # T-array PSF: main lobe, row / column stripes, scattered grating pixels
        px = [(l0 + a, m0 + b, 1.0 - 0.08 * (abs(a) + abs(b)))
              for a in range(-2, 3) for b in range(-2, 3) if abs(a) + abs(b) <= 2]
        for _s in range(int(rng.integers(8, 40))):
            px.append((l0, int(rng.integers(0, n_grid)), float(rng.uniform(0.4, 0.9))))
        for _s in range(int(rng.integers(8, 40))):
            px.append((int(rng.integers(0, n_grid)), m0, float(rng.uniform(0.4, 0.9))))
        for _s in range(int(rng.integers(0, 12))):
            px.append((int(rng.integers(0, n_grid)), int(rng.integers(0, n_grid)),
                       float(rng.uniform(0.4, 0.8))))
        pl = np.array([p[0] for p in px]) % n_grid
        pm = np.array([p[1] for p in px]) % n_grid
        pa = np.array([p[2] for p in px])
        fs = np.arange(max(0, f0 - span), min(F, f0 + span + 1))
        fall = 1.0 - 0.5 * np.abs(fs - f0) / max(1, span)
        val = snr * pa[:, None] * fall[None, :] * (1.0 + 0.05 * rng.standard_normal(
            (len(pa), len(fs))))
        tt = t0 + np.rint(slope * (fs - f0)).astype(np.int64)[None, :] + rng.integers(
            -2, 3, (len(pa), len(fs)))
        ci = ci0 + np.floor_divide(tt, chunk)
        tin = np.mod(tt, chunk)
        kk = np.clip(k0 + rng.integers(-1, 2, (len(pa), len(fs))), 0, n_filters - 1)
        ok = (ci >= 0) & (ci < n_ch)
        flat = (ci * F + fs[None, :]) * P + (pl * n_grid + pm)[:, None]
        v_l.append(val[ok])
        i_l.append(flat[ok])
        tk_l.append(pack_tk(tin[ok], kk[ok]))
    # noise tail: the chunk maxima of ~13 M (chunk, DM, pixel) cells top out near 7-8 sigma
    n_noise = 4 * n_top
    v_l.append(par.get("noise_loc", 7.0) + rng.exponential(par["noise_scale"], n_noise))
    i_l.append(rng.integers(0, n_ch * F * P, n_noise))
    tk_l.append(pack_tk(rng.integers(0, chunk, n_noise), rng.integers(0, n_filters, n_noise)))
    vals = np.concatenate(v_l).astype(np.float32)
    idx = np.concatenate(i_l).astype(np.int64)
    tk = np.concatenate(tk_l).astype(np.int32)
    # one value per (chunk, DM, pixel) cell (the chunk-max map), then the top n_top
    o = np.lexsort((idx, -vals))
    vals, idx, tk = vals[o], idx[o], tk[o]
    _u, first = np.unique(idx, return_index=True)
    first.sort()
    vals, idx, tk = vals[first][:n_top], idx[first][:n_top], tk[first][:n_top]
    perm = rng.permutation(len(vals))                     # the GPU's order is not sorted
    return vals[perm], idx[perm], tk[perm], (n_ch, F, P)


def _k_weights(n: int) -> np.ndarray:
    w = np.array([3.0, 3.0, 2.0, 2.0, 1.5, 1.0, 1.0, 1.0][:n])
    return w / w.sum()


def make_cycle_inputs(oplan, *, level: str, cycles: int, seed: int, n_grid: int = 256,
                      n_top_per_192: int = 224, chunk: int = 64, k0: int = 1000):
    """``[(k, {d: (topk, c_first, flags)})]`` for ``cycles`` consecutive cycles."""
    from dsart.x2.search.filters import FilterBank

    bank = FilterBank.b3x()
    rng = np.random.default_rng(seed)
    out = []
    for i in range(cycles):
        k = k0 + i
        per = {}
        for spec in oplan.dms:
            n_top = int(round(n_top_per_192 * spec.hop / 192.0))
            topk = synth_dm_topk(rng, n_ch=spec.hop // chunk, F=spec.n_fdm, n_grid=n_grid,
                                 n_top=n_top, n_filters=len(bank), level=level, chunk=chunk)
            c_first = k * spec.hop - 32
            flags = (1 << 7) if rng.random() < 0.3 else 0          # PARTIAL_FANIN_FLAG
            per[spec.d] = (topk, c_first, flags)
        out.append((k, per))
    return out


def engine_merge(cands: list, cfg) -> list:
    """The tail of ``OwnerEngine.process_cycle`` (C1 merge + threshold), production code."""
    from dsart.x2.search.engine import merge_c1_split

    if cfg.c1_merge and cands:
        cands = merge_c1_split(cands, lm_max_cells=cfg.c1_lm_max_cells,
                               dm_max_trials=cfg.c1_dm_max_trials, t_frac=cfg.c1_t_frac,
                               sample_period_specnum=cfg.c1_sample_period_specnum,
                               dm_index_mode=cfg.dm_index_mode)
        cands = [c for c in cands if c.snr >= cfg.threshold]
    return cands


class CyclePath:
    """The per-cycle C1 path of one half (``impl`` = ``"prod"`` or ``"ref"``)."""

    def __init__(self, oplan, *, impl: str = "prod", n_grid: int = 256):
        from dsart.x2.search.c1_cycle import C1CycleConfig, C1CyclePool
        from dsart.x2.search.engine import EngineConfig
        from dsart.x2.search.filters import FilterBank

        self.oplan = oplan
        self.impl = impl
        self.cfg = EngineConfig(n_grid=n_grid, families=("b3x",))
        self.bank = FilterBank.b3x()
        c1cfg = C1CycleConfig(chan_sum_factor=2, ext_period_us=524.288)
        self.geom = dict(n_grid=n_grid, cell_l_rad=1.0 / (n_grid * 140.0),
                         cell_m_rad=1.0 / (n_grid * 140.0), l0_rad=0.0, m0_rad=0.0)
        if impl == "ref":
            ref = load_ref()
            self._decode = ref.decode_topk
            self._merge = lambda cands: ref.engine_merge(cands, self.cfg)
            self.pool = ref.RefC1CyclePool(c1cfg)
            self._rows = ref.c1_rows_for_cycle
        else:
            from dsart.x2.search.candidates import decode_topk
            from dsart.x2.search.service import c1_rows_for_cycle

            self._decode = decode_topk
            self._merge = lambda cands: engine_merge(cands, self.cfg)
            self.pool = C1CyclePool(c1cfg)
            self._rows = c1_rows_for_cycle

    def run(self, k: int, per: dict, *, now_s: float, timings: dict = None):
        cfg = self.cfg
        a = time.perf_counter()
        cands = []
        n_dec = n_above = 0
        for spec in self.oplan.dms:                      # tier order (``order_dms``)
            topk, c_first, flags = per[spec.d]
            n_above += int((topk[0].astype(np.float64) > cfg.threshold).sum())
            got = self._decode(topk[0], topk[1], topk[2], shape=topk[3], c_first=c_first,
                               chunk=cfg.chunk, n_grid=cfg.n_grid, bank=self.bank,
                               threshold=cfg.threshold, spec=spec, half=self.oplan.half,
                               ext_factor=self.oplan.ext_factor(spec), radius_t=cfg.radius_t,
                               radius_f=cfg.radius_f, radius_lm=cfg.radius_lm, flags=flags)
            n_dec += len(got)
            cands.extend(got)
        b = time.perf_counter()
        merged = self._merge(cands)
        c = time.perf_counter()
        kept, legacy = self.pool.filter(merged, now_s=now_s, search_node_id=1, gpu_half=0)
        d = time.perf_counter()
        rows = self._rows(kept, geom=self.geom)
        e = time.perf_counter()
        if timings is not None:
            for key, v in (("decode", b - a), ("merge", c - b), ("filter", d - c),
                           ("rows", e - d), ("total", e - a)):
                timings.setdefault(key, []).append(1e3 * v)
            timings.setdefault("n_above", []).append(n_above)
            timings.setdefault("n_decoded", []).append(n_dec)
            timings.setdefault("n_merged", []).append(len(merged))
            timings.setdefault("n_kept", []).append(len(kept))
        return cands, merged, kept, legacy, rows


def _pct(v, q):
    return float(np.percentile(np.asarray(v, dtype=np.float64), q)) if len(v) else 0.0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--level", choices=sorted(LEVELS), default="flood")
    p.add_argument("--cycles", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261205)
    p.add_argument("--impl", choices=("prod", "ref"), default="prod")
    p.add_argument("--half", type=int, default=0)
    p.add_argument("--opoint", default="2x-gridded-ns4-cint4")
    p.add_argument("--repeat", type=int, default=1, help="passes over the same inputs")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--profile-top", type=int, default=25)
    p.add_argument("--json", action="store_true")
    p.add_argument("--gc", choices=("on", "freeze", "off"), default="freeze",
                   help="collector: on, freeze (the start-up heap, as the live halves: "
                        "DSART_X2_GC_FREEZE_HALVES=all), off (isolates collector pauses)")
    a = p.parse_args(argv)
    # the live halves log at INFO (service.main basicConfig): metering's SNR-protected-slot
    # check then runs its extra width-first selection, and the lines are formatted
    import logging
    import os
    logging.basicConfig(level=logging.INFO, stream=open(os.devnull, "w"))
    oplan, _op = owner_plan(a.opoint, a.half)
    t0 = time.perf_counter()
    inputs = make_cycle_inputs(oplan, level=a.level, cycles=a.cycles, seed=a.seed)
    gen_s = time.perf_counter() - t0
    warm = CyclePath(oplan, impl=a.impl)                  # first-call imports, untimed
    warm.run(inputs[0][0], inputs[0][1], now_s=0.0)
    path = CyclePath(oplan, impl=a.impl)
    import gc
    gc.collect()
    if a.gc == "freeze":
        gc.freeze()
    elif a.gc == "off":
        gc.disable()
    gc_ms: list = []
    _gc_t = [0.0]

    def _gc_cb(phase, info):
        if phase == "start":
            _gc_t[0] = time.perf_counter()
        else:
            gc_ms.append(1e3 * (time.perf_counter() - _gc_t[0]))

    gc.callbacks.append(_gc_cb)
    tm: dict = {}
    prof = None
    if a.profile:
        import cProfile
        prof = cProfile.Profile()
        prof.enable()
    # --repeat N: N independent passes (a fresh pool each, so the same state sequence) and
    # each cycle's MINIMUM over the passes -- the algorithmic cost without the scheduler /
    # memory noise of a shared node (the per-call spread on n03 under production is ~10x)
    passes = []
    for r in range(a.repeat):
        pth = path if r == 0 else CyclePath(oplan, impl=a.impl)
        t_r: dict = {}
        for i, (k, per) in enumerate(inputs):
            pth.run(k, per, now_s=1000.0 + 0.2013 * i, timings=t_r)
        passes.append(t_r)
    for key in passes[0]:
        tm[key] = (list(np.min(np.array([p_[key] for p_ in passes]), axis=0))
                   if key in ("decode", "merge", "filter", "rows", "total") else passes[0][key])
    if prof is not None:
        prof.disable()
    gc.callbacks.remove(_gc_cb)
    summ = dict(level=a.level, impl=a.impl, cycles=a.cycles, repeat=a.repeat,
                gen_s=round(gen_s, 2),
                dms=[(s.d, s.tier, s.n_fdm, s.hop) for s in oplan.dms],
                counters=dict(path.pool.counters), gc=a.gc,
                gc_pauses=dict(n=len(gc_ms), total_ms=round(sum(gc_ms), 2),
                               max_ms=round(max(gc_ms), 2) if gc_ms else 0.0))
    for key in ("decode", "merge", "filter", "rows", "total"):
        v = tm[key]
        summ[key] = dict(mean=round(statistics.fmean(v), 3), p50=round(_pct(v, 50), 3),
                         p90=round(_pct(v, 90), 3), p99=round(_pct(v, 99), 3),
                         max=round(max(v), 3))
    for key in ("n_above", "n_decoded", "n_merged", "n_kept"):
        v = tm[key]
        summ[key] = dict(mean=round(statistics.fmean(v), 1), p50=_pct(v, 50),
                         p99=_pct(v, 99), max=int(max(v)))
    if a.json:
        print(json.dumps(summ))
    else:
        for kk, vv in summ.items():
            print(f"{kk:>10}: {vv}")
    if prof is not None:
        import pstats
        pstats.Stats(prof).sort_stats("cumulative").print_stats(a.profile_top)
        pstats.Stats(prof).sort_stats("tottime").print_stats(a.profile_top)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
