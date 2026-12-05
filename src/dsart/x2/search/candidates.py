"""Owner candidates in external-clock units (SPEC §7, §8) + chunk-max decoder.

:class:`Candidate2x` is what one owner half reports per detection:
global coarse ``d``, tier, global fine-DM index and value, ``(l, m)``
pixel, centre time and width in EXTERNAL samples (T_ext = 524.288 us in
2x; tier-B samples count 2 each; 1x keeps today's 1.048576 ms sample),
the filter (family + width), S/N and flags.
:meth:`Candidate2x.to_legacy` maps it onto today's 12-field
``common.contracts.Candidate`` for the existing C1 path (WS-D owns any
schema change): ``dm_idx`` = global fine index in 2x (today's local fine
index in 1x), ``event_specnum`` / ``width_samples`` in external samples,
``kernel_id`` ``unit:d1:<filter>`` with the b3x tokens (b1, b2, t2,
q4..q64; ``DETECTOR_TIME_KERNELS_X2_B3X``) or today's ``b<w>``. NB the
tier is NOT in the kernel_id: a tier-B ``q8`` spans 2x the time of a
tier-A ``q8`` -- ``width_samples`` (T_ext) disambiguates.

:func:`decode_chunkmax` is today's ``decode_topk_argmax_lowmem`` applied
to the per-(pixel, 64-centre chunk) maxima: global top-``n_top`` by S/N
(stable on ties), threshold, merge-radius suppression with AND semantics
(``|dt| <= 128, |dfdm| <= 5, |dl|, |dm| <= 3`` in tier samples / local
fine index / pixels), winner filter from the packed ``(t, k)``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List

import numpy as np

from .filters import FilterBank, unpack_tk

__all__ = ["Candidate2x", "decode_chunkmax", "decode_topk", "merge_c1", "NOISE_WARMUP_FLAG", "ANNULUS_FLAG",
           "PARTIAL_FANIN_FLAG"]

#: ``CandidateFlags.NOISE_WARMUP`` (Layer-2 burn-in), same bit as today.
NOISE_WARMUP_FLAG = 1 << 3
#: Owner-specific: the cycle had rows flagged invalid (fan-in deadline).
PARTIAL_FANIN_FLAG = 1 << 7
#: Owner-specific: found by the fan-beam annulus search outside the imaged box
#: (gridkern/PLAN.md §4); its (l, m) pixel lies outside 3..252 on at least one axis
#: and may be < 0 or >= n_grid.
ANNULUS_FLAG = 1 << 8

#: ``Candidate2x.to_legacy``'s lazily resolved imports
_LEGACY_KERNELS = None
_LEGACY_CANDIDATE = None


@dataclass(frozen=True)
class Candidate2x:
    half: int
    d: int
    tier: str
    fdm_local: int
    fine_global: int
    dm: float
    l: int
    m: int
    t_tier: int              # absolute centre, tier samples
    event_specnum: int       # absolute centre, external samples
    width_ext: int           # filter base width in external samples
    support_ext: int         # filter support (L) in external samples
    filt: str                # e.g. "b8", "t4", "g2"
    snr: float
    flags: int = 0

    def to_legacy(self, *, search_node_id: int, gpu_half: int, dm_index_mode: str = "global",
                  detector_version: str = "x2.owner"):
        # resolved once (the function-level imports cost ~2 us per row in a flood)
        global _LEGACY_KERNELS, _LEGACY_CANDIDATE
        if _LEGACY_CANDIDATE is None:
            from ...common.constants import DETECTOR_TIME_KERNELS_VALID
            from ...common.contracts import Candidate
            _LEGACY_KERNELS, _LEGACY_CANDIDATE = DETECTOR_TIME_KERNELS_VALID, Candidate
        kernels_valid, candidate_cls = _LEGACY_KERNELS, _LEGACY_CANDIDATE

        if self.filt in kernels_valid:
            tok = self.filt                    # b1..b64, t2, q4..q64 (b3x tokens)
        else:
            n = 1
            while n < max(1, self.support_ext):
                n *= 2
            tok = f"b{min(n, 128)}"
        dm_idx = self.fine_global if dm_index_mode == "global" else self.fdm_local
        return candidate_cls(
            l=float(self.l), m=float(self.m), dm_fine=float(self.dm), dm_idx=int(dm_idx),
            event_specnum=int(self.event_specnum), width_samples=int(self.width_ext),
            kernel_id=f"unit:d1:{tok}", snr=float(self.snr), detector_version=detector_version,
            flags=int(self.flags), search_node_id=int(search_node_id), gpu_half=int(gpu_half),
        )

    def with_flags(self, flags: int) -> "Candidate2x":
        return replace(self, flags=int(flags))


def decode_chunkmax(
    best: np.ndarray,
    tk: np.ndarray,
    *,
    c_first: int,
    chunk: int,
    n_grid: int,
    bank: FilterBank,
    threshold: float,
    n_top: int,
    spec,
    half: int,
    ext_factor: int,
    radius_t: int = 128,
    radius_f: int = 5,
    radius_lm: int = 3,
    flags: int = 0,
) -> List[Candidate2x]:
    """``best/tk [n_ch, F, P]`` (from K3b) -> candidates of one DM-cycle."""
    n_ch, F, P = best.shape
    flat = np.asarray(best, dtype=np.float32).reshape(-1)
    k = int(min(max(1, n_top), flat.size))
    if k <= 0 or not np.isfinite(flat).any() or float(np.nanmax(flat)) <= threshold:
        return []
    part = np.argpartition(-flat, k - 1)[:k] if k < flat.size else np.arange(flat.size)
    tkf = np.asarray(tk).reshape(-1)
    return decode_topk(flat[part], part, tkf[part], shape=(n_ch, F, P), c_first=c_first,
                       chunk=chunk, n_grid=n_grid, bank=bank, threshold=threshold, spec=spec,
                       half=half, ext_factor=ext_factor, radius_t=radius_t, radius_f=radius_f,
                       radius_lm=radius_lm, flags=flags)


# ---------------------------------------------------------------------------------------
# Sequential greedy suppression, vectorised (RESULTS §9 item 13: C1 flood host time)
#
# Both the decoder's merge-radius suppression and the C1 merger are the same greedy:
# visit the entries in a fixed order and drop entry j iff it conflicts with an entry
# KEPT before it (a symmetric relation). The Python originals tested every visited entry
# against every kept one (O(n * kept) interpreted tuple tests) after a per-entry numpy
# scalar decode: 10-13 ms per cycle on one half at a satellite flood's 1120
# above-threshold top-k entries, ~160 ms when the hits scatter (tools/x2/c1_flood_bench.py,
# n03 CPU). Here the decode is one array pass, and the greedy runs on numpy conflict
# tests: in blocks of the still-alive entries when an emitter's hits cluster (its first
# kept hits remove most of the rest), or on the conflicting PAIRS only (bucketed on the
# most selective coordinate) when they scatter. Same visiting order, same relation, same
# kept set -- so the same candidates, in the same order, bit for bit
# (tests/x2/test_c1_flood_equiv.py against the fb53a1d code, tests/x2/c1_ref_impl.py).
# ---------------------------------------------------------------------------------------

#: at or below this many entries the plain loop is cheaper than the array set-up
_SMALL_N = 12
#: above this many candidate pairs the pair strategy is not used (memory bound; the
#: decoder (n_top <= 448 per DM) and the merger (<= ~1.1 k per cycle) stay far below it)
_MAX_PAIRS = 4_000_000


def _bucket_radius(r) -> int:
    """Integer bucket radius covering ``|d| <= r`` for integer ``d`` (bounded so ``key +
    radius`` cannot overflow int64 for ``|key| < 2**52``; NaN compares false: no pairs)."""
    import math

    x = float(r)
    if math.isnan(x) or x < 0:
        return -1
    if math.isinf(x):
        return 2 ** 60
    return int(min(math.floor(x), 2 ** 60))


def _pair_count(key: np.ndarray, radius) -> int:
    """Unordered pairs with ``|key_a - key_b| <= radius`` (``key`` int64)."""
    if key.size == 0 or radius < 0:
        return 0
    lo = int(key.min())
    span = int(key.max()) - lo
    if span < 4096 and radius < 4096:    # pixels / fine DMs: a histogram, no sort
        h = np.bincount(key - lo, minlength=span + 1)
        c = np.cumsum(np.concatenate(([0], h)))
        x = np.arange(span + 1)
        win = c[np.minimum(x + radius + 1, span + 1)] - c[np.maximum(x - radius, 0)]
        return int((int(np.dot(h, win)) - key.size) // 2)
    ks = np.sort(key, kind="stable")
    hi = np.searchsorted(ks, ks + radius, side="right")
    return int(np.maximum(hi - np.arange(1, ks.size + 1), 0).sum())


def _best_bucket(options) -> tuple:
    """``(n_pairs, key, radius)`` of the ``(key, radius)`` option generating fewest pairs
    (first on ties)."""
    best = None
    for k, r in options:
        n = _pair_count(k, r)
        if best is None or n < best[0]:
            best = (n, k, r)
    return best


def _window_pairs(key: np.ndarray, radius) -> tuple:
    """``(a, b)`` index arrays of every unordered pair ``a != b`` with ``|key_a - key_b|
    <= radius`` (``key`` int64)."""
    n = key.size
    o = np.argsort(key, kind="stable")
    ks = key[o]
    hi = np.searchsorted(ks, ks + radius, side="right")
    start = np.arange(1, n + 1)
    cnt = np.maximum(hi - start, 0)
    total = int(cnt.sum())
    if total == 0:
        e = np.empty(0, dtype=np.int64)
        return e, e
    p = np.repeat(np.arange(n), cnt)
    q = start[p] + (np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    return o[p], o[q]


def _greedy_keep(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Visit positions ``0..n-1`` kept by the sequential greedy whose (symmetric)
    conflicts are the pairs ``(a, b)``: ``j`` is dropped iff it pairs with a kept ``i <
    j``. A position's fate is final when the walk reaches it (only earlier positions can
    drop it), so walking the pairs' lower ends in increasing order is the original loop."""
    if a.size == 0:
        return np.arange(n)
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    o = np.argsort(lo, kind="stable")
    lo, hi = lo[o], hi[o]
    src, first = np.unique(lo, return_index=True)
    last = np.append(first[1:], lo.size)
    dropped = np.zeros(n, dtype=bool)
    for s, i0, i1 in zip(src.tolist(), first.tolist(), last.tolist()):
        if not dropped[s]:
            dropped[hi[i0:i1]] = True
    return np.flatnonzero(~dropped)


def _above_threshold(vals: np.ndarray, threshold) -> np.ndarray:
    """``float(v) > threshold`` per entry, as the decoder loop compares (a Python
    float, i.e. float64 -- NOT numpy's float32 compare of a float32 array with a Python
    scalar, which differs at the threshold's own float32 rounding)."""
    if isinstance(threshold, float) or (isinstance(threshold, int)
                                        and abs(threshold) < 2 ** 53):
        return vals.astype(np.float64) > float(threshold)
    return np.fromiter((v > threshold for v in vals.tolist()), dtype=bool, count=vals.size)


def _decode_keep_loop(t: list, f: list, l_: list, m_: list, radius_t: int, radius_f: int,
                      radius_lm: int) -> List[int]:
    """The original merge-radius loop on visit-ordered lists -> kept positions."""
    keep: List[int] = []
    acc: list = []
    for j in range(len(t)):
        tj, fj, lj, mj = t[j], f[j], l_[j], m_[j]
        if any(abs(tj - a) <= radius_t and abs(fj - b) <= radius_f
               and abs(lj - c) <= radius_lm and abs(mj - dd) <= radius_lm
               for a, b, c, dd in acc):
            continue
        acc.append((tj, fj, lj, mj))
        keep.append(j)
    return keep


def _greedy_blocked(n: int, conflict, b0: int = 32, b_max: int = 512) -> List[int]:
    """Kept visit positions of the sequential greedy for a symmetric ``conflict(ia, ib)
    -> bool [len(ia), len(ib)]``, in blocks of the still-alive entries: the greedy runs
    inside a block (its entries are alive, i.e. no earlier kept entry conflicts with
    them), then the block's kept entries remove every later entry they conflict with.
    Exactly the original loop's kept set; cheap when an emitter's first few kept hits
    suppress most of the rest (blocks double up to ``b_max``, so scattered hits cost about
    n^2/2 tests and one call holds at most ``b_max * n`` of them)."""
    alive = np.arange(n)
    keep: List[int] = []
    b = int(b0)
    while alive.size:
        blk, rest = alive[:b], alive[b:]
        cb = conflict(blk, blk)
        sup = np.zeros(blk.size, dtype=bool)
        kb: List[int] = []
        for j in range(blk.size):
            if sup[j]:
                continue
            kb.append(j)
            sup |= cb[j]
        kept = blk[kb]
        keep.extend(kept.tolist())
        if not rest.size:
            break
        if kept.size:
            alive = rest[~conflict(kept, rest).any(axis=0)]
        else:
            alive = rest
        b = min(2 * b, int(b_max))
    return keep


def _decode_conflict(t, f, l_, m_, rt: int, rf: int, rlm: int):
    """``conflict(ia, ib) -> bool [len(ia), len(ib)]`` of the decoder's merge radius
    (radii from :func:`_bucket_radius`, all >= 0). Each coordinate is offset to its
    minimum and held in the narrowest signed type its span allows, and ``|dx| <= r`` is
    one subtract plus one unsigned compare (``dx + r`` in ``[0, 2r]``); a coordinate whose
    span is within ``r`` always holds and is skipped."""
    cols = []
    for x, r in ((l_, rlm), (m_, rlm), (f, rf), (t, rt)):
        lo = int(x.min())
        span = int(x.max()) - lo
        if r >= span:
            continue
        dt, ut = ((np.int16, np.uint16) if span + r < 2 ** 15 else
                  (np.int32, np.uint32) if span + r < 2 ** 31 else (np.int64, np.uint64))
        cols.append(((x - lo).astype(dt), dt(r), ut(2 * r), ut))

    def conflict(ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
        out = None
        for xs, rd, r2, ut in cols:
            d = xs[ia][:, None] - xs[ib][None, :]
            d += rd
            w = d.view(ut) <= r2
            out = w if out is None else np.logical_and(out, w, out=out)
        return out if out is not None else np.ones((ia.size, ib.size), dtype=bool)
    return conflict


#: the merger's loop is cheaper than building its arrays up to about this many candidates
#: (a flood's ~100 merged per cycle, most of them suppressed early)
_MERGE_LOOP_N = 128


def _decode_keep(t: np.ndarray, f: np.ndarray, l_: np.ndarray, m_: np.ndarray, *,
                 radius_t: int, radius_f: int, radius_lm: int) -> List[int]:
    """Kept visit positions of the decoder's merge-radius suppression (AND of
    ``|dt| <= radius_t``, ``|df| <= radius_f``, ``|dl|, |dm| <= radius_lm``).

    Two exact strategies, picked by the pixel-neighbour pair count: hits clustered by an
    emitter (its sidelobe stripes share a row or a column across every fine DM, so most
    pairs are close) -> :func:`_greedy_blocked`, where the first few kept hits remove most
    of the rest; hits scattered over the image -> only the conflicting pairs
    (:func:`_greedy_keep`)."""
    n = t.size
    loop = (lambda: _decode_keep_loop(t.tolist(), f.tolist(), l_.tolist(), m_.tolist(),
                                      radius_t, radius_f, radius_lm))
    if n <= _SMALL_N:
        return loop()
    try:
        rt, rf, rlm = (_bucket_radius(r) for r in (radius_t, radius_f, radius_lm))
    except (TypeError, ValueError):
        return loop()
    if min(rt, rf, rlm) < 0:             # |d| <= r never holds: nothing is suppressed
        return list(range(n))
    n_pairs, bkey, brad = _best_bucket(((l_, rlm), (m_, rlm)))
    if 16 * n_pairs > n * n or n_pairs > _MAX_PAIRS:
        return _greedy_blocked(n, _decode_conflict(t, f, l_, m_, rt, rf, rlm), b0=32)
    a, b = _window_pairs(bkey, brad)
    if a.size:
        ok = ((np.abs(t[a] - t[b]) <= radius_t) & (np.abs(f[a] - f[b]) <= radius_f)
              & (np.abs(l_[a] - l_[b]) <= radius_lm) & (np.abs(m_[a] - m_[b]) <= radius_lm))
        a, b = a[ok], b[ok]
    return _greedy_keep(n, a, b).tolist()


def decode_topk(vals: np.ndarray, flat_idx: np.ndarray, tk_vals: np.ndarray, *, shape: tuple,
                c_first: int, chunk: int, n_grid: int, bank: FilterBank, threshold: float,
                spec, half: int, ext_factor: int, radius_t: int = 128, radius_f: int = 5,
                radius_lm: int = 3, flags: int = 0) -> List[Candidate2x]:
    """Decode a pre-selected top-k (values, flat indices into ``shape =
    (n_ch, F, P)``, packed ``(t, k)``) -- the GPU path ships only these to the
    host (one D2H per cube). Order: value desc, flat index asc.

    Vectorised (RESULTS §9 item 13); the candidates, their order and every field are
    those of the original per-entry loop (``tests/x2/c1_ref_impl.py``)."""
    n_ch, F, P = shape
    vals = np.asarray(vals, dtype=np.float32)
    flat_idx = np.asarray(flat_idx, dtype=np.int64)
    tk_vals = np.asarray(tk_vals)
    if (vals.ndim != 1 or flat_idx.shape != vals.shape or tk_vals.shape != vals.shape
            or not isinstance(c_first, (int, np.integer))
            or not isinstance(chunk, (int, np.integer))):
        return _decode_topk_loop(vals, flat_idx, tk_vals, shape=shape, c_first=c_first,
                                 chunk=chunk, n_grid=n_grid, bank=bank, threshold=threshold,
                                 spec=spec, half=half, ext_factor=ext_factor,
                                 radius_t=radius_t, radius_f=radius_f, radius_lm=radius_lm,
                                 flags=flags)
    # the loop visited lexsort((flat_idx, -vals)) order and stopped at the first entry not
    # above threshold (NaN sorts last): i.e. exactly the passing entries, in that order
    # (np.lexsort is stable, so the subset keeps the full sort's relative order)
    sel = np.flatnonzero(_above_threshold(vals, threshold))
    if sel.size == 0:
        return []
    sel = sel[np.lexsort((flat_idx[sel], -vals[sel]))]
    ci, rem = np.divmod(flat_idx[sel], F * P)
    f, p = np.divmod(rem, P)
    l_, m_ = np.divmod(p, n_grid)
    tin, kk = unpack_tk(tk_vals[sel])
    t = ci * int(chunk) + tin.astype(np.int64) + int(c_first)
    keep = _decode_keep(t, f, l_, m_, radius_t=radius_t, radius_f=radius_f,
                        radius_lm=radius_lm)
    if not keep:
        return []
    ext = int(ext_factor)
    fattr: dict = {}                     # filter index -> (name, width_ext, support_ext)
    fk = f[keep]
    fine_g = np.asarray(spec.fine_global)[fk].tolist()
    fine_dm = np.asarray(spec.fine_dm)[fk].tolist()
    d, tier, hf, fl = int(spec.d), str(spec.tier), int(half), int(flags)
    out: List[Candidate2x] = []
    for fj, gj, dmj, lj, mj, tj, kj, vj in zip(
            fk.tolist(), fine_g, fine_dm, l_[keep].tolist(), m_[keep].tolist(),
            t[keep].tolist(), kk[keep].tolist(), vals[sel[keep]].astype(np.float64).tolist()):
        fa = fattr.get(kj)
        if fa is None:
            flt = bank.filters[kj]
            fa = fattr[kj] = (flt.name, int(flt.width) * ext, int(flt.length) * ext)
        out.append(Candidate2x(
            half=hf, d=d, tier=tier, fdm_local=fj, fine_global=int(gj), dm=float(dmj),
            l=lj, m=mj, t_tier=tj, event_specnum=tj * ext, width_ext=fa[1],
            support_ext=fa[2], filt=fa[0], snr=vj, flags=fl,
        ))
    return out


def _decode_topk_loop(vals, flat_idx, tk_vals, *, shape, c_first, chunk, n_grid, bank,
                      threshold, spec, half, ext_factor, radius_t, radius_f, radius_lm,
                      flags) -> List[Candidate2x]:
    """The original per-entry decoder (inputs that are not 1-D)."""
    n_ch, F, P = shape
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
    """Today's ``merge_across_kernels_c1`` verbatim (OR-cross (l, m),
    ``|d dm_idx| <= dm_max_trials``, ``|d event_specnum| <= t_frac * (w_i +
    w_j) / 2 * sample_period_specnum``) on external samples. NB: today's
    window multiplies sample counts by ``sample_period_specnum`` (16) while
    comparing sample-unit ``event_specnum`` -- reproduced as is; the
    external-clock audit (WS-D) owns any change.

    Vectorised (RESULTS §9 item 13) above :data:`_MERGE_LOOP_N` candidates; same
    survivors in the same order as the loop (:func:`_merge_c1_loop`)."""
    if len(cands) <= _MERGE_LOOP_N:
        return _merge_c1_loop(cands, lm_max_cells=lm_max_cells, dm_max_trials=dm_max_trials,
                              t_frac=t_frac, sample_period_specnum=sample_period_specnum,
                              dm_index_mode=dm_index_mode)
    got = _merge_c1_vec(cands, lm_max_cells=lm_max_cells, dm_max_trials=dm_max_trials,
                        t_frac=t_frac, sample_period_specnum=sample_period_specnum,
                        dm_index_mode=dm_index_mode)
    if got is None:                       # an input the arrays can't mirror exactly
        return _merge_c1_loop(cands, lm_max_cells=lm_max_cells, dm_max_trials=dm_max_trials,
                              t_frac=t_frac, sample_period_specnum=sample_period_specnum,
                              dm_index_mode=dm_index_mode)
    return got


def _merge_c1_vec(cands: List[Candidate2x], *, lm_max_cells, dm_max_trials, t_frac,
                  sample_period_specnum, dm_index_mode) -> "List[Candidate2x] | None":
    """:func:`merge_c1` on arrays; ``None`` when an input could make the arrays differ
    from the Python comparisons (non-finite S/N or window, non-integer coordinates, ...)."""
    import math

    n = len(cands)
    # Python scalars only: a numpy float32 t_frac would make the loop's window float32
    scalars = (t_frac, sample_period_specnum, dm_max_trials, lm_max_cells)
    if not all(type(x) in (int, float) for x in scalars):
        return None

    def ints(vals: list) -> "np.ndarray | None":
        x = np.array(vals)                # Python ints -> int64; a float / huge int is not
        return x.astype(np.int64) if x.dtype.kind in "ib" and x.ndim == 1 else None

    try:
        snr = np.array([c.snr for c in cands], dtype=np.float64)
        es = ints([c.event_specnum for c in cands])
        key = ints([c.fine_global if dm_index_mode == "global" else c.fdm_local
                    for c in cands])
        ll = ints([c.l for c in cands])
        mm = ints([c.m for c in cands])
        ww = ints([c.width_ext for c in cands])
        filts = [c.filt for c in cands]
        if not all(type(s) is str for s in filts):
            return None
        names = sorted(set(filts))
        rank = {s: i for i, s in enumerate(names)}
        fr = np.array([rank[s] for s in filts], dtype=np.int64)
    except (TypeError, ValueError, OverflowError):
        return None
    if any(x is None for x in (es, key, ll, mm, ww)) or not np.isfinite(snr).all():
        return None
    if (max(int(np.abs(x).max()) for x in (es, key, ll, mm)) >= 2 ** 52
            or int(np.abs(ww).max()) >= 2 ** 40):
        return None                       # int -> float64 compares stay exact below this
    tf = t_frac * 0.5
    sps = float(sample_period_specnum)
    wins = [tf * float(2 * int(ww.min())) * sps, tf * float(2 * int(ww.max())) * sps]
    if not all(math.isfinite(x) for x in wins):
        return None
    try:
        dmt = float(dm_max_trials)
        lmc = float(lm_max_cells)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(dmt) and math.isfinite(lmc)):
        return None
    # the loop's visiting order: sorted() on (-snr, event_specnum, dm key, l, m, filt),
    # stable -> lexsort (last key primary) with the input position as the final tie-break
    order = np.lexsort((np.arange(n), fr, mm, ll, key, es, -snr))
    es, key, ll, mm, ww = es[order], key[order], ll[order], mm[order], ww[order]
    # pairs: bucket on the DM window or the widest time window (both AND terms of the
    # relation), whichever generates fewer pairs, then test the full relation
    n_pairs, bkey, brad = _best_bucket(((key, _bucket_radius(dmt)),
                                        (es, _bucket_radius(max(wins)))))
    if n_pairs > _MAX_PAIRS:
        return None
    a, b = _window_pairs(bkey, brad)
    if a.size:
        win = tf * (ww[a] + ww[b]).astype(np.float64) * sps
        ok = ~(np.abs(es[a] - es[b]) > win)
        ok &= ~(np.abs(key[a] - key[b]) > dm_max_trials)
        ok &= ((np.abs(ll[a] - ll[b]) <= lm_max_cells)
               | (np.abs(mm[a] - mm[b]) <= lm_max_cells))
        a, b = a[ok], b[ok]
    keep = _greedy_keep(n, a, b)
    return [cands[i] for i in order[keep].tolist()]


def _merge_c1_loop(cands: List[Candidate2x], *, lm_max_cells: int = 5, dm_max_trials: int = 2,
                   t_frac: float = 1.0, sample_period_specnum: int = 16,
                   dm_index_mode: str = "global") -> List[Candidate2x]:
    """:func:`merge_c1` as the original loop (small inputs, fallback)."""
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

