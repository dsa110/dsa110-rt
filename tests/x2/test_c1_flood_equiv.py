"""The flood-path C1 rewrite (RESULTS §9 item 13) emits exactly what fb53a1d emitted.

Old = the verbatim fb53a1d copies in ``tests/x2/c1_ref_impl.py``; new = the code on
the path (``x2.search.candidates.decode_topk`` / ``merge_c1``, ``engine.merge_c1_split``,
``c1_cycle.C1CyclePool``, ``service.c1_rows_for_cycle``). Inputs: the seeded flood
model of ``tools/x2/c1_flood_bench.py`` at every level (quiet sky, moderate, satellite
flood, extreme, scattered hits) plus hand-made edge cases (threshold at its own float32
rounding, NaN / inf values, duplicate cells, ties, odd radii, tiny inputs). Every field
of every candidate, row and legacy row is compared with its type and ``repr`` (so a float
differing in the last bit, or an int turned numpy int, fails), plus the pool's counters,
governor state and the metering log lines.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import logging
import math
import zlib
from pathlib import Path

import numpy as np
import pytest

from dsart.x2.search.c1_cycle import C1CycleConfig, C1CyclePool
from dsart.x2.search.candidates import ANNULUS_FLAG, Candidate2x, decode_topk, merge_c1
from dsart.x2.search.engine import EngineConfig, merge_c1_split
from dsart.x2.search.filters import FilterBank, pack_tk
from dsart.x2.search.service import c1_rows_for_cycle

#: counters C1CyclePool gained after fb53a1d (2026-12-06: the fan-beam annulus rows' path
#: through C1, published on /mon); telemetry only, never part of the emitted output
NEW_COUNTERS = {"annulus_dropped_width", "annulus_width_escaped", "annulus_dropped_throttled",
                "annulus_dropped_meter", "annulus_out"}


def _same_counters(new: dict, old: dict) -> bool:
    """fb53a1d's counters equal, and the only extra keys are :data:`NEW_COUNTERS`."""
    return set(new) - set(old) == NEW_COUNTERS and {k: new[k] for k in old} == old

_HERE = Path(__file__).resolve().parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ref = _load("c1_ref_impl", _HERE / "c1_ref_impl.py")
bench = _load("c1_flood_bench", _HERE.parents[1] / "tools" / "x2" / "c1_flood_bench.py")


def sig(obj):
    """Every field with its exact type and repr."""
    return tuple((type(v).__name__, repr(v)) for v in dataclasses.astuple(obj))


def sigs(objs):
    return [sig(o) for o in objs]


@pytest.fixture(scope="module")
def oplan():
    return bench.owner_plan()[0]


@pytest.fixture(scope="module")
def bank():
    return FilterBank.b3x()


def _decode_kw(oplan, spec, cfg, bank, c_first, flags):
    return dict(c_first=c_first, chunk=cfg.chunk, n_grid=cfg.n_grid, bank=bank,
                threshold=cfg.threshold, spec=spec, half=oplan.half,
                ext_factor=oplan.ext_factor(spec), radius_t=cfg.radius_t,
                radius_f=cfg.radius_f, radius_lm=cfg.radius_lm, flags=flags)


# ---------------------------------------------------------------------------------------
# decode
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("level,cycles,seed", [("normal", 30, 1), ("moderate", 12, 2),
                                               ("flood", 12, 3), ("extreme", 8, 4),
                                               ("scatter", 6, 5)])
def test_decode_topk_equals_reference_on_flood_model(oplan, bank, level, cycles, seed):
    cfg = EngineConfig(families=("b3x",))
    n_checked = 0
    for k, per in bench.make_cycle_inputs(oplan, level=level, cycles=cycles, seed=seed):
        for spec in oplan.dms:
            (vals, idx, tk, shape), c_first, flags = per[spec.d]
            kw = _decode_kw(oplan, spec, cfg, bank, c_first, flags)
            want = ref.decode_topk(vals, idx, tk, shape=shape, **kw)
            got = decode_topk(vals, idx, tk, shape=shape, **kw)
            assert sigs(got) == sigs(want), (level, k, spec.d)
            n_checked += len(want)
    assert n_checked > 0 or level == "normal"


def _edge_topk(rng, spec, n_top, *, F, n_grid=256, n_ch=6, thr=9.55):
    """A top-k with the awkward values: the threshold at its own float32 rounding and the
    float32 neighbours, NaN, +-inf, duplicate cells (different (t, k)), value ties."""
    P = n_grid * n_grid
    t32 = np.float32(thr)
    special = np.array([t32, np.nextafter(t32, np.float32(0)), np.nextafter(t32, np.float32(99)),
                        np.nan, np.inf, -np.inf, 12.5, 12.5, 12.5, 30.0], dtype=np.float32)
    vals = np.concatenate([special, (9.0 + rng.exponential(2.0, n_top - special.size))
                           .astype(np.float32)])
    vals[rng.integers(0, n_top, 20)] = np.float32(15.25)              # ties
    idx = rng.integers(0, n_ch * F * P, n_top).astype(np.int64)
    # clustered cells: several hits within the merge radius of each other
    base = int(idx[0])
    idx[10:40] = base + rng.integers(-3, 4, 30) * n_grid + rng.integers(-3, 4, 30)
    idx[40:50] = idx[11]                                               # duplicate cells
    idx = np.clip(idx, 0, n_ch * F * P - 1)
    tk = pack_tk(rng.integers(0, 64, n_top), rng.integers(0, 8, n_top)).astype(np.int32)
    return vals, idx, tk, (n_ch, F, P)


@pytest.mark.parametrize("threshold", [9.55, 9, np.float32(9.55), np.float64(12.5), 40.0,
                                       -np.inf])
@pytest.mark.parametrize("radii", [(128, 5, 3), (0, 0, 0), (-1, 5, 3), (128.5, 5.9, 3.2),
                                   (10 ** 6, 40, 300), (float("nan"), 5, 3), (float("inf"), 5, 3),
                                   (64, 2, 1)])
def test_decode_topk_edge_cases(oplan, bank, threshold, radii):
    rng = np.random.default_rng(zlib.crc32(repr((threshold, radii)).encode()))
    spec = oplan.dms[0]
    for n_top in (5, 12, 13, 60, 448):
        vals, idx, tk, shape = _edge_topk(rng, spec, max(n_top, 60), F=spec.n_fdm)
        vals, idx, tk = vals[:n_top], idx[:n_top], tk[:n_top]
        kw = dict(c_first=123_456_789, chunk=64, n_grid=256, bank=bank, threshold=threshold,
                  spec=spec, half=3, ext_factor=2, radius_t=radii[0], radius_f=radii[1],
                  radius_lm=radii[2], flags=0x88)
        want = ref.decode_topk(vals, idx, tk, shape=shape, **kw)
        got = decode_topk(vals, idx, tk, shape=shape, **kw)
        assert sigs(got) == sigs(want), (threshold, radii, n_top)


def test_decode_topk_input_types(oplan, bank):
    """Lists, int64 tk, numpy-int c_first: same as the reference."""
    rng = np.random.default_rng(7)
    spec = oplan.dms[2]
    vals, idx, tk, shape = _edge_topk(rng, spec, 224, F=spec.n_fdm, n_ch=3)
    for v, i, t, cf in ((vals, idx, tk.astype(np.int64), np.int64(5000)),
                        (vals.tolist(), idx.tolist(), tk.tolist(), 77),
                        (vals.astype(np.float64), idx.astype(np.int32), tk, np.int32(-64))):
        kw = dict(c_first=cf, chunk=64, n_grid=256, bank=bank, threshold=9.55, spec=spec,
                  half=1, ext_factor=2, flags=0)
        assert sigs(decode_topk(v, i, t, shape=shape, **kw)) == \
            sigs(ref.decode_topk(v, i, t, shape=shape, **kw))


def test_decode_topk_empty_and_all_below(oplan, bank):
    spec = oplan.dms[0]
    kw = dict(c_first=0, chunk=64, n_grid=256, bank=bank, threshold=9.55, spec=spec, half=0,
              ext_factor=1)
    e = np.empty(0)
    assert decode_topk(e.astype(np.float32), e.astype(np.int64), e.astype(np.int32),
                       shape=(6, spec.n_fdm, 65536), **kw) == []
    v = np.full(50, 9.0, np.float32)
    assert decode_topk(v, np.arange(50), np.zeros(50, np.int32), shape=(6, spec.n_fdm, 65536),
                       **kw) == []


# ---------------------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------------------
def _rand_cands(rng, n, *, d_choices=(0, 8, 16), ann_frac=0.0, tie_frac=0.3):
    snr_pool = rng.uniform(9.6, 60.0, max(3, n // 4))
    widths = [1, 2, 4, 8, 16, 32, 64, 128]
    names = ["b1", "b2", "t2", "q4", "q8", "q16", "q32", "q64"]
    out = []
    for _ in range(n):
        d = int(rng.choice(d_choices))
        tier = "B" if d >= 16 else "A"
        kf = int(rng.integers(0, 8))
        f = int(rng.integers(0, 35))
        t = int(rng.integers(0, 600))
        flags = ANNULUS_FLAG if rng.random() < ann_frac else int(rng.choice([0, 8, 128]))
        snr = float(rng.choice(snr_pool)) if rng.random() < tie_frac else float(
            np.float32(rng.uniform(9.55, 80.0)))
        lo, hi = (-230, 486) if flags & ANNULUS_FLAG else (0, 256)
        out.append(Candidate2x(
            half=0, d=d, tier=tier, fdm_local=f, fine_global=35 * (d // 8) + f,
            dm=float(100 + 3 * (35 * (d // 8) + f)), l=int(rng.integers(lo, hi)),
            m=int(rng.integers(lo, hi)), t_tier=t, event_specnum=t * (2 if tier == "B" else 1),
            width_ext=widths[kf], support_ext=widths[kf], filt=names[kf], snr=snr,
            flags=flags))
    return out


@pytest.mark.parametrize("n", [0, 1, 5, 12, 13, 60, 128, 129, 300, 1100])
@pytest.mark.parametrize("kw", [dict(), dict(dm_index_mode="local"),
                                dict(lm_max_cells=0, dm_max_trials=0),
                                dict(t_frac=0.0), dict(t_frac=-1.0), dict(t_frac=float("nan")),
                                dict(t_frac=3.0, sample_period_specnum=8, dm_max_trials=5),
                                dict(dm_max_trials=2.5, lm_max_cells=5.5),
                                dict(dm_max_trials=float("inf"))])
def test_merge_c1_equals_reference(n, kw):
    rng = np.random.default_rng(n * 31 + len(kw))
    cands = _rand_cands(rng, n)
    assert sigs(merge_c1(cands, **kw)) == sigs(ref.merge_c1(cands, **kw))
    # identity too: the merger returns the input objects (C1 / cutouts key on them)
    assert all(a is b for a, b in zip(merge_c1(cands, **kw), ref.merge_c1(cands, **kw)))


@pytest.mark.parametrize("n", [40, 200, 900])
def test_merge_c1_split_with_annulus_equals_reference(n):
    rng = np.random.default_rng(n)
    cands = _rand_cands(rng, n, ann_frac=0.3)
    kw = dict(lm_max_cells=5, dm_max_trials=2, t_frac=1.0, sample_period_specnum=16)
    assert sigs(merge_c1_split(cands, **kw)) == sigs(ref.merge_c1_split(cands, **kw))


def test_merge_c1_clustered_and_degenerate():
    """All candidates on one DM band / one pixel row / one time (every pair close)."""
    rng = np.random.default_rng(11)
    base = _rand_cands(rng, 400, d_choices=(0,))
    for mut in (dict(fine_global=3, fdm_local=3), dict(l=17), dict(event_specnum=1000),
                dict(snr=12.0), dict(filt="q8")):
        cands = [dataclasses.replace(c, **mut) for c in base]
        assert sigs(merge_c1(cands)) == sigs(ref.merge_c1(cands)), mut
    # non-finite S/N and float coordinates take the loop: still identical
    odd = [dataclasses.replace(c, snr=float("nan")) if i % 50 == 0 else c
           for i, c in enumerate(base)]
    assert sigs(merge_c1(odd)) == sigs(ref.merge_c1(odd))
    flt = [dataclasses.replace(c, l=float(c.l) + 0.5) if i % 7 == 0 else c
           for i, c in enumerate(base)]
    assert sigs(merge_c1(flt)) == sigs(ref.merge_c1(flt))


def test_every_strategy_is_exercised(oplan, bank, monkeypatch):
    """The comparisons above go through each exact strategy (not only the loops)."""
    import dsart.x2.search.candidates as C

    seen = {"blocked": 0, "pairs": 0, "loop": 0, "merge_vec": 0}

    def spy(name, fn):
        def wrapped(*a, **k):
            out = fn(*a, **k)
            if name != "merge_vec" or out is not None:
                seen[name] += 1
            return out
        return wrapped

    monkeypatch.setattr(C, "_greedy_blocked", spy("blocked", C._greedy_blocked))
    monkeypatch.setattr(C, "_greedy_keep", spy("pairs", C._greedy_keep))
    monkeypatch.setattr(C, "_decode_keep_loop", spy("loop", C._decode_keep_loop))
    monkeypatch.setattr(C, "_merge_c1_vec", spy("merge_vec", C._merge_c1_vec))
    cfg = EngineConfig(families=("b3x",))
    for level in ("flood", "scatter", "normal"):
        for k, per in bench.make_cycle_inputs(oplan, level=level, cycles=3, seed=17):
            for spec in oplan.dms:
                (vals, idx, tk, shape), c_first, flags = per[spec.d]
                kw = _decode_kw(oplan, spec, cfg, bank, c_first, flags)
                assert sigs(C.decode_topk(vals, idx, tk, shape=shape, **kw)) == \
                    sigs(ref.decode_topk(vals, idx, tk, shape=shape, **kw))
    cands = _rand_cands(np.random.default_rng(3), 600)
    assert sigs(C.merge_c1(cands)) == sigs(ref.merge_c1(cands))
    assert all(v > 0 for v in seen.values()), seen


# ---------------------------------------------------------------------------------------
# the C1 pool + rows, cycle after cycle
# ---------------------------------------------------------------------------------------
def _pool_pair(cfg):
    return C1CyclePool(cfg), ref.RefC1CyclePool(cfg)


@pytest.mark.parametrize("cfg", [
    C1CycleConfig(chan_sum_factor=2, ext_period_us=524.288),          # the live 2x values
    C1CycleConfig.today_1x(),
    # de-rate and DM floor biting (8x channel sum at 2x units), no protected slots
    C1CycleConfig(chan_sum_factor=8, ext_period_us=524.288, snr_protected_slots=0,
                  max_annulus_per_cycle=None),
    C1CycleConfig(chan_sum_factor=16, noise_color_strength=None, dm_width_floor_frac=2.0,
                  max_candidates_per_cycle=None, max_width_ext=None),
])
def test_c1_pool_equals_reference_over_cycles(cfg, caplog):
    rng = np.random.default_rng(5)
    new, old = _pool_pair(cfg)
    geom = dict(n_grid=256, cell_l_rad=2.9e-5, cell_m_rad=2.9e-5, l0_rad=0.0, m0_rad=0.0)
    for cycle in range(60):
        n = int(rng.choice([0, 1, 3, 9, 25, 80, 400]))
        cands = _rand_cands(rng, n, ann_frac=0.1)
        if cycle % 7 == 3:                       # high DMs: the de-rate / floor regime
            cands = [dataclasses.replace(c, dm=float(rng.uniform(2000, 6000))) for c in cands]
        now = 100.0 + 0.2013 * cycle * (5 if cycle % 11 == 0 else 1)
        pred = (lambda c: c.snr > 50.0) if cycle % 5 == 0 else None
        with caplog.at_level(logging.INFO, logger="dsart.services.search_compute"):
            caplog.clear()
            k_new, l_new = new.filter(list(cands), now_s=now, search_node_id=2, gpu_half=1,
                                      cal_probe_predicate=pred)
            log_new = [r.getMessage() for r in caplog.records]
            caplog.clear()
            k_old, l_old = old.filter(list(cands), now_s=now, search_node_id=2, gpu_half=1,
                                      cal_probe_predicate=pred)
            log_old = [r.getMessage() for r in caplog.records]
        assert sigs(k_new) == sigs(k_old), cycle
        assert sigs(l_new) == sigs(l_old), cycle
        assert log_new == log_old, cycle
        assert sigs(c1_rows_for_cycle(k_new, geom=geom)) == \
            sigs(ref.c1_rows_for_cycle(k_old, geom=geom)), cycle
        assert _same_counters(new.counters, old.counters), cycle
        assert (new.gov.tokens, new.gov._t_last) == (old.gov.tokens, old.gov._t_last)


def test_to_legacy_equals_reference():
    rng = np.random.default_rng(9)
    cands = _rand_cands(rng, 50) + [dataclasses.replace(c, filt="g3", support_ext=s)
                                    for c, s in zip(_rand_cands(rng, 4), (1, 5, 64, 999))]
    for c in cands:
        for mode in ("global", "local"):
            assert sig(c.to_legacy(search_node_id=1, gpu_half=0, dm_index_mode=mode)) == \
                sig(ref.to_legacy(c, search_node_id=1, gpu_half=0, dm_index_mode=mode))


@pytest.mark.parametrize("level,cycles", [("normal", 25), ("moderate", 10), ("flood", 10),
                                          ("scatter", 4)])
def test_cycle_path_rows_identical(oplan, level, cycles):
    """The whole per-cycle path (decode per DM -> merge + threshold -> pool -> rows), old
    vs new, cycle after cycle on one half's state: identical C1 batches."""
    inputs = bench.make_cycle_inputs(oplan, level=level, cycles=cycles, seed=99)
    p_new = bench.CyclePath(oplan, impl="prod")
    p_old = bench.CyclePath(oplan, impl="ref")
    for i, (k, per) in enumerate(inputs):
        now = 500.0 + 0.2013 * i
        a = p_new.run(k, per, now_s=now)
        b = p_old.run(k, per, now_s=now)
        for x, y in zip(a, b):                   # decoded, merged, kept, legacy, rows
            assert sigs(x) == sigs(y), (level, k)
    assert _same_counters(p_new.pool.counters, p_old.pool.counters)
    assert not math.isnan(p_new.pool.gov.tokens)
