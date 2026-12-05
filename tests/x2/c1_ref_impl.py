"""Verbatim copies of the per-row C1 path as it was at fb53a1d (x2/kbring == x2/main,
live 2026-12-05), kept as the reference for the flood-path equivalence tests
(``tests/x2/test_c1_flood_equiv.py``) and the before/after bench
(``tools/x2/c1_flood_bench.py --impl ref``).

* :func:`decode_topk` -- ``x2.search.candidates.decode_topk``
* :func:`merge_c1` / :func:`merge_c1_split` -- ``x2.search.candidates.merge_c1`` /
  ``x2.search.engine.merge_c1_split``
* :class:`RefC1CyclePool` -- ``x2.search.c1_cycle.C1CyclePool`` (``filter``)
* :func:`c1_rows_for_cycle` -- ``x2.search.service.c1_rows_for_cycle``
* :func:`to_legacy` -- ``x2.search.candidates.Candidate2x.to_legacy``

Do not "fix" anything here: the point is that it is the old code.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from dsart.x2.search.c1_cycle import TIER_PERIOD_US, C1CycleConfig
from dsart.x2.search.candidates import ANNULUS_FLAG, Candidate2x
from dsart.x2.search.filters import FilterBank, unpack_tk


def to_legacy(self, *, search_node_id: int, gpu_half: int, dm_index_mode: str = "global",
              detector_version: str = "x2.owner"):
    from dsart.common.constants import DETECTOR_TIME_KERNELS_VALID
    from dsart.common.contracts import Candidate

    if self.filt in DETECTOR_TIME_KERNELS_VALID:
        tok = self.filt                    # b1..b64, t2, q4..q64 (b3x tokens)
    else:
        n = 1
        while n < max(1, self.support_ext):
            n *= 2
        tok = f"b{min(n, 128)}"
    dm_idx = self.fine_global if dm_index_mode == "global" else self.fdm_local
    return Candidate(
        l=float(self.l), m=float(self.m), dm_fine=float(self.dm), dm_idx=int(dm_idx),
        event_specnum=int(self.event_specnum), width_samples=int(self.width_ext),
        kernel_id=f"unit:d1:{tok}", snr=float(self.snr), detector_version=detector_version,
        flags=int(self.flags), search_node_id=int(search_node_id), gpu_half=int(gpu_half),
    )


def decode_topk(vals: np.ndarray, flat_idx: np.ndarray, tk_vals: np.ndarray, *, shape: tuple,
                c_first: int, chunk: int, n_grid: int, bank: FilterBank, threshold: float,
                spec, half: int, ext_factor: int, radius_t: int = 128, radius_f: int = 5,
                radius_lm: int = 3, flags: int = 0) -> List[Candidate2x]:
    n_ch, F, P = shape
    vals = np.asarray(vals, dtype=np.float32)
    flat_idx = np.asarray(flat_idx, dtype=np.int64)
    tk_vals = np.asarray(tk_vals)
    order = np.lexsort((flat_idx, -vals))
    out: List[Candidate2x] = []
    acc: list = []
    for j in order:
        ix = int(flat_idx[j])
        v = float(vals[j])
        if not v > threshold:
            break
        ci, rem = divmod(int(ix), F * P)
        f, p = divmod(rem, P)
        l_, m_ = divmod(p, n_grid)
        tin, kk = unpack_tk(tk_vals[j])
        t = int(c_first + ci * chunk + int(tin))
        if any(abs(t - a) <= radius_t and abs(f - b) <= radius_f
               and abs(l_ - c) <= radius_lm and abs(m_ - dd) <= radius_lm
               for a, b, c, dd in acc):
            continue
        acc.append((t, f, l_, m_))
        flt = bank.filters[int(kk)]
        out.append(Candidate2x(
            half=int(half), d=int(spec.d), tier=str(spec.tier), fdm_local=int(f),
            fine_global=int(spec.fine_global[f]), dm=float(spec.fine_dm[f]),
            l=int(l_), m=int(m_), t_tier=t, event_specnum=t * int(ext_factor),
            width_ext=int(flt.width) * int(ext_factor),
            support_ext=int(flt.length) * int(ext_factor),
            filt=flt.name, snr=v, flags=int(flags),
        ))
    return out


def merge_c1(cands: List[Candidate2x], *, lm_max_cells: int = 5, dm_max_trials: int = 2,
             t_frac: float = 1.0, sample_period_specnum: int = 16,
             dm_index_mode: str = "global") -> List[Candidate2x]:
    key = (lambda c: c.fine_global) if dm_index_mode == "global" else (lambda c: c.fdm_local)
    srt = sorted(cands, key=lambda c: (-c.snr, c.event_specnum, key(c), c.l, c.m, c.filt))
    keep: List[Candidate2x] = []
    for c in srt:
        sup = False
        for s in keep:
            win = t_frac * 0.5 * float(c.width_ext + s.width_ext) * float(sample_period_specnum)
            if abs(c.event_specnum - s.event_specnum) > win:
                continue
            if abs(key(c) - key(s)) > dm_max_trials:
                continue
            if abs(c.l - s.l) <= lm_max_cells or abs(c.m - s.m) <= lm_max_cells:
                sup = True
                break
        if not sup:
            keep.append(c)
    return keep


def merge_c1_split(cands: List[Candidate2x], **kw) -> List[Candidate2x]:
    ann = [c for c in cands if c.flags & ANNULUS_FLAG]
    if not ann:
        return merge_c1(cands, **kw)
    box = [c for c in cands if not c.flags & ANNULUS_FLAG]
    return (merge_c1(box, **kw) if box else []) + merge_c1(ann, **kw)


def engine_merge(cands: List[Candidate2x], cfg) -> List[Candidate2x]:
    """The tail of ``OwnerEngine.process_cycle`` (merge + threshold) at fb53a1d."""
    if cfg.c1_merge and cands:
        cands = merge_c1_split(cands, lm_max_cells=cfg.c1_lm_max_cells,
                               dm_max_trials=cfg.c1_dm_max_trials,
                               t_frac=cfg.c1_t_frac,
                               sample_period_specnum=cfg.c1_sample_period_specnum,
                               dm_index_mode=cfg.dm_index_mode)
        cands = [c for c in cands if c.snr >= cfg.threshold]
    return cands


class RefC1CyclePool:
    def __init__(self, cfg: C1CycleConfig) -> None:
        from dsart.services.c1_emit import WideEscapeGovernor

        self.cfg = cfg
        self.gov = WideEscapeGovernor(cfg.escape_per_block, cfg.escape_burst,
                                      cfg.escape_refill_s)
        self.counters = dict(dropped_color=0, dropped_dmfloor=0, dropped_width=0,
                             width_escaped=0, escape_throttled=0, dropped_meter=0, cycles=0,
                             annulus_in=0, dropped_annulus_cap=0)

    def _tier_us(self, c: Candidate2x) -> float:
        return TIER_PERIOD_US.get(c.tier, self.cfg.ext_period_us)

    def _width_tier(self, c: Candidate2x) -> int:
        return max(1, int(round(c.width_ext * self.cfg.ext_period_us / self._tier_us(c))))

    def filter(self, cands: List[Candidate2x], *, now_s: float, search_node_id: int = 0,
               gpu_half: int = 0,
               cal_probe_predicate: Optional[Callable] = None) -> Tuple[List[Candidate2x], list]:
        from dsart.services.search_compute import (
            boxcar_noise_color_factor,
            dm_smear_samples,
            meter_candidates,
        )

        cfg = self.cfg
        cnt = self.counters
        cnt["cycles"] += 1
        if cfg.noise_color_strength is not None and cfg.noise_color_strength > 0 and cands:
            floor = cfg.noise_color_snr_floor
            kept = []
            for c in cands:
                f = boxcar_noise_color_factor(float(c.dm), self._width_tier(c),
                                              chan_sum_factor=cfg.chan_sum_factor,
                                              t_search_us=self._tier_us(c))
                applied = 1.0 + float(cfg.noise_color_strength) * (f - 1.0)
                if applied <= 1.0:
                    kept.append(c)
                    continue
                snr = float(c.snr) / applied
                if floor is not None and snr < float(floor):
                    continue
                kept.append(replace(c, snr=snr))
            cnt["dropped_color"] += len(cands) - len(kept)
            cands = kept
        if cfg.dm_width_floor_frac is not None and cfg.dm_width_floor_frac > 0 and cands:
            kept = [c for c in cands if float(self._width_tier(c)) >= cfg.dm_width_floor_frac
                    * dm_smear_samples(float(c.dm), chan_sum_factor=cfg.chan_sum_factor,
                                       t_search_us=self._tier_us(c))]
            cnt["dropped_dmfloor"] += len(cands) - len(kept)
            cands = kept
        ann = [c for c in cands if int(c.flags) & ANNULUS_FLAG]
        if ann:
            cnt["annulus_in"] += len(ann)
            cap = cfg.max_annulus_per_cycle
            if cap is not None and len(ann) > int(cap):
                keep_ids = {id(c) for c in sorted(ann, key=lambda c: -float(c.snr))[:int(cap)]}
                n0 = len(cands)
                cands = [c for c in cands
                         if not (int(c.flags) & ANNULUS_FLAG) or id(c) in keep_ids]
                cnt["dropped_annulus_cap"] += n0 - len(cands)
        from dsart.services.c1_emit import pool_cycle

        legacy = [to_legacy(c, search_node_id=search_node_id, gpu_half=gpu_half,
                            dm_index_mode=cfg.dm_index_mode) for c in cands]
        back = {id(lg): c for lg, c in zip(legacy, cands)}
        by_d: Dict[int, list] = {}
        for lg, c in zip(legacy, cands):
            by_d.setdefault(int(c.d), []).append(lg)
        groups = [(d, by_d[d]) for d in sorted(by_d)] or [(-1, [])]
        now = float(now_s)

        def chain(pooled: list) -> list:
            mw = cfg.max_width_ext
            if mw is not None and pooled:
                esc = (float(cfg.max_width_snr_escape) if cfg.max_width_snr_escape is not None
                       and float(cfg.max_width_snr_escape) > 0 else None)
                narrow = [c for c in pooled if int(c.width_samples) <= int(mw)]
                escapes = [c for c in pooled if int(c.width_samples) > int(mw)
                           and esc is not None and float(c.snr) >= esc]
                cnt["dropped_width"] += len(pooled) - len(narrow) - len(escapes)
                cnt["width_escaped"] += len(escapes)
                if escapes:
                    admitted, n_thr = self.gov.admit(escapes, now)
                    cnt["escape_throttled"] += n_thr
                    escapes = admitted
                pooled = narrow + escapes
            kept, n_met = meter_candidates(pooled, cfg.max_candidates_per_cycle,
                                           always_keep_predicate=cal_probe_predicate,
                                           snr_protected_slots=int(cfg.snr_protected_slots))
            cnt["dropped_meter"] += n_met
            return list(kept)

        kept_l = [c for _d, surv in pool_cycle(groups, chain) for c in surv]
        return [back[id(lg)] for lg in kept_l], list(kept_l)


def c1_rows_for_cycle(cands, *, geom: dict):
    from dsart.services.c1_emit import C1CandidateRow

    N = int(geom["n_grid"])
    h = float(N // 2) if N > 0 else 0.0
    rows = []
    for c in cands:
        rows.append(C1CandidateRow(
            snr=float(c.snr),
            l_rad=float(geom.get("l0_rad", 0.0)) + float(geom["cell_l_rad"])
            * (float(c.m) - h),
            m_rad=float(geom.get("m0_rad", 0.0)) + float(geom["cell_m_rad"])
            * (float(c.l) - h),
            l_pix=int(c.l), m_pix=int(c.m), dm_pc_cc=float(c.dm),
            dm_idx_global=int(c.fine_global), fine_dm_idx=int(c.fdm_local),
            event_specnum=int(c.event_specnum), width_samples=int(c.width_ext),
            kernel_id=f"unit:d1:{c.filt}", flags=int(c.flags)))
    return rows
