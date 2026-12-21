"""C2 handling of fan-beam annulus candidates (gridkern Phase R; x2/fu-annulus).

The search nodes' annulus (``dsart.x2.search.annulus``) emits C1 rows flagged
:data:`ANNULUS_FLAG` (bit 8) once ``--annulus emit`` is set; until then (``shadow``) no
such row reaches C2 and nothing here runs. The node emit gate already applies an annulus
threshold and RFI vetoes; this module is the C2-side cap, applied to annulus rows and to
RING-LED clusters (:func:`annulus_led`: the peak -- max-S/N -- member is an annulus row,
the member whose position ``coinc.stats.compute_stats`` gives the cluster), so box rows
and box-led clusters are never touched.

Ring-led, not annulus-only (2026-12-21): until then only annulus-ONLY clusters were held
and capped, so a cluster with any box member took the box path -- no hold, ring cap,
holdoff or broadband veto -- yet carried its ring peak's position and was dumped and
re-centred there. 81 such mixed dumps 12-06..12-21, all C3-REJECTed, mostly RFI
grating-lobe rows (e.g. 261220jqjc: ring (319, 17), box (201, 17) and (82, 17), all ~19
sigma, one DM). A mixed cluster whose peak is a box row is a box candidate with an
annulus ghost and stays on the box path, exactly as before.

* **row cap** (:meth:`AnnulusPolicy.admit_rows`): a token bucket on annulus rows fleet-wide
  (60/min, burst 120) before the window, so an annulus flood can neither fill the graph nor
  trip ``cluster_rate_max`` (which would block BOX dumps too). Measured steady state
  2026-12-05: ~35 annulus rows/h fleet-wide after the node gate, so it binds only in floods.
* **hold** (:meth:`defer` / :meth:`pop_due`): a ring-led cluster is decided ``hold_s``
  (2.5 s) after it first appears, so the other halves' rows of a broadband impulse
  (emitted up to the DM delay, ~2.3 s at DM 3000, after it) are in. A held cluster that
  meanwhile became box-led (a brighter box row joined: the box path evaluated it then) is
  dropped at the decision; one that became ring-led again is held again.
* **broadband veto** (:meth:`veto`): annulus rows within ``broadband_dt_s`` (label time) of
  the cluster's peak with S/N >= 0.5 x its peak, from >= 3 search halves or spanning
  > 300 pc/cc, are a broadband impulse (a real burst lights one coarse DM, i.e. one half,
  two at a boundary); ring-led clusters are then vetoed for ``broadband_tail_s`` (30 s).
  A ring-led cluster's own members (box ones included) count as evidence.
* **fire cap** (:meth:`fire_check` / :meth:`fire_commit`): ring-led clusters never
  consume a trigger class's holdoff (they cannot block a box trigger); instead they have
  their own 30 s holdoff and a token bucket of ``fires_per_hour`` (2/h, burst 2). Measured
  on the 2026-12-05 shadow JSONL (3.57 fleet-hours) with the node gate + the vetoes above +
  the 2x criteria: 1.1 annulus-only triggers/h, so the cap binds only in floods.
  The check consumes nothing; the token and the holdoff are charged only when the dump
  actually goes out (the coincidencer calls :meth:`fire_commit` from ``_fire`` after the
  sidereal / DM-comb vetoes, the cluster-rate limiter, the dumps gate and the dump-rate
  cap). Until 2026-12-06 one call did both BEFORE those suppressions, so comb-vetoed and
  rate-limited ring clusters burned the ring's 2/h budget and holdoff (``fires`` counted 3
  on 12-06 05:40-15:40 with zero ring dumps). ``fire_eligible`` counts clusters that passed
  the check; ``fires`` counts ring dumps.

All state is in-process; :attr:`AnnulusPolicy.counters` feeds ``/mon/c2``.
"""
from __future__ import annotations

import collections
import time
from dataclasses import dataclass, fields
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "ANNULUS_FLAG",
    "is_annulus",
    "annulus_only",
    "annulus_led",
    "is_mixed",
    "AnnulusPolicyConfig",
    "AnnulusPolicy",
]

#: C1 row flag of an annulus candidate (== ``dsart.x2.search.candidates.ANNULUS_FLAG``;
#: duplicated so C2 on h23 does not import the search package).
ANNULUS_FLAG: int = 1 << 8

_SECONDS_PER_DAY = 86400.0


def is_annulus(entry: Any) -> bool:
    return bool(int(getattr(entry, "flags", 0)) & ANNULUS_FLAG)


def annulus_only(members: Sequence[Any]) -> bool:
    return bool(members) and all(is_annulus(m) for m in members)


def annulus_led(members: Sequence[Any]) -> bool:
    """The cluster's peak member -- max S/N, the FIRST on a tie (``np.argmax``, as
    ``coinc.stats.compute_stats`` picks it, whose position the cluster then carries) --
    is an annulus row: the cluster takes the ring path (hold, broadband veto, ring fire
    cap). True for every annulus-only cluster; for a mixed one only when it is ring-led."""
    if not members:
        return False
    peak, best = members[0], float(members[0].snr)
    for m in members[1:]:
        s = float(m.snr)
        if s > best:                                   # strict: the first max wins
            peak, best = m, s
    return is_annulus(peak)


def is_mixed(members: Sequence[Any]) -> bool:
    """Both annulus and box members (positions far apart: use the peak's, not a median)."""
    a = [is_annulus(m) for m in members]
    return any(a) and not all(a)


@dataclass(frozen=True)
class AnnulusPolicyConfig:
    enabled: bool = True
    row_rate_per_min: float = 60.0
    row_burst: float = 120.0
    hold_s: float = 2.5
    broadband_dt_s: float = 2.5
    broadband_snr_frac: float = 0.5
    broadband_min_halves: int = 3
    broadband_dm_span_pc_cc: float = 300.0
    broadband_tail_s: float = 30.0
    holdoff_s: float = 30.0
    fires_per_hour: float = 2.0
    fire_burst: float = 2.0

    @classmethod
    def from_mapping(cls, d: Optional[Mapping[str, Any]]) -> "AnnulusPolicyConfig":
        """From the ``coinc.annulus`` YAML block (unknown keys rejected; missing keys keep
        the defaults above)."""
        d = dict(d or {})
        names = {f.name: f for f in fields(cls)}
        bad = set(d) - set(names)
        if bad:
            raise ValueError(f"coinc.annulus: unknown keys {sorted(bad)}")
        kw = {}
        for k, v in d.items():
            t = names[k].type
            kw[k] = (bool(v) if t in (bool, "bool") else int(v) if t in (int, "int")
                     else float(v))
        return cls(**kw)


class _Bucket:
    """Token bucket: ``rate`` tokens per second up to ``burst``."""

    def __init__(self, rate_per_s: float, burst: float) -> None:
        self.rate = float(rate_per_s)
        self.burst = float(burst)
        self.tokens = float(burst)
        self.t: Optional[float] = None

    def _refill(self, now: float) -> None:
        if self.t is not None:
            self.tokens = min(self.burst, self.tokens + max(0.0, now - self.t) * self.rate)
        self.t = now

    def available(self, now: float) -> bool:
        """A token could be taken now (nothing is taken)."""
        self._refill(now)
        return self.tokens >= 1.0

    def take(self, now: float) -> bool:
        self._refill(now)
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


class AnnulusPolicy:
    """See the module docstring. ``clock``: monotonic seconds (tests inject one)."""

    _ROW_MEMORY_S = 60.0

    def __init__(self, config: Optional[AnnulusPolicyConfig] = None, *,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.config = config or AnnulusPolicyConfig()
        self._clock = clock
        c = self.config
        self._rows_bucket = _Bucket(c.row_rate_per_min / 60.0, c.row_burst)
        self._fire_bucket = _Bucket(c.fires_per_hour / 3600.0, c.fire_burst)
        # admitted annulus rows: (t_s label, (node, half), dm, snr), label-time ordered-ish
        self._rows: collections.deque = collections.deque()
        self._latest_t = float("-inf")
        self._pending: List[Tuple[float, Any, Dict[int, Any]]] = []   # (deadline, anchor, members)
        self._bb_until = float("-inf")                       # label time (s)
        self._last_fire: Optional[float] = None
        self.counters: Dict[str, int] = collections.Counter()

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    # ------------------------------------------------------------------ rows
    def admit_rows(self, rows: Sequence[Any]) -> Tuple[Any, ...]:
        """The row cap: box rows pass untouched; annulus rows pass while the bucket has
        tokens (the rest are dropped and counted)."""
        if not self.enabled:
            return tuple(rows)
        now = self._clock()
        out = []
        for r in rows:
            if not is_annulus(r):
                out.append(r)
                continue
            self.counters["rows_in"] += 1
            if self._rows_bucket.take(now):
                out.append(r)
            else:
                self.counters["rows_capped"] += 1
        return tuple(out)

    def observe(self, entries: Iterable[Any]) -> None:
        """Remember the admitted annulus window entries (broadband evidence)."""
        for e in entries:
            if not is_annulus(e):
                continue
            t = float(e.mjd) * _SECONDS_PER_DAY
            self._rows.append((t, (int(e.search_node_id), int(e.gpu_half)),
                               float(e.dm_pc_cc), float(e.snr)))
            self._latest_t = max(self._latest_t, t)
        cut = self._latest_t - self._ROW_MEMORY_S
        while self._rows and self._rows[0][0] < cut:
            self._rows.popleft()

    # ------------------------------------------------------------------ hold
    def defer(self, members: Sequence[Any]) -> bool:
        """Hold a ring-led cluster for ``hold_s``. False if (a member of) it is
        already held: the held record absorbs the new members, and its decision will see
        the cluster as it is then. Records keep their entries alive, so ``id()`` cannot
        be reused while they are held."""
        ids = {id(m): m for m in members}
        for rec in self._pending:
            if rec[2].keys() & ids.keys():
                rec[2].update(ids)
                return False
        anchor = max(members, key=lambda m: m.snr)
        self._pending.append((self._clock() + self.config.hold_s, anchor, ids))
        self.counters["clusters_held"] += 1
        return True

    def pop_due(self, graph) -> List[List[Any]]:
        """The held clusters whose hold has expired, as their CURRENT components
        (``graph``: the coincidencer's ``CoincidenceGraph``), each once, if still
        ring-led. A cluster that aged out, or that meanwhile became box-led (a box row
        brighter than its ring peak joined; the box path evaluated it on that batch) is
        dropped; weaker box members just ride along."""
        if not self._pending:
            return []
        now = self._clock()
        due = [p for p in self._pending if p[0] <= now]
        if not due:
            return []
        self._pending = [p for p in self._pending if p[0] > now]
        out, seen = [], set()
        for _dl, anchor, ids in due:
            comp: List[Any] = []
            for e in [anchor] + list(ids.values()):          # anchor first; any survivor
                try:
                    comp = graph.component_members(graph.component_of(e))
                    break
                except KeyError:
                    continue
            if not comp:
                self.counters["held_aged_out"] += 1
                continue
            key = min(id(m) for m in comp)
            if key in seen:
                continue
            seen.add(key)
            if not annulus_led(comp):
                self.counters["held_became_box_led"] += 1
                continue
            out.append(comp)
        return out

    # ------------------------------------------------------------------ decisions
    def veto(self, stats, members: Sequence[Any] = ()) -> Optional[str]:
        """``"broadband"`` / ``"broadband_tail"`` / None for a ring-led cluster
        (``stats`` its ClusterStats, ``members`` its entries). Evidence: every admitted
        annulus row (this cluster's and others') within ``broadband_dt_s`` of the peak
        with S/N >= ``broadband_snr_frac`` x the peak, and the cluster's own members (box
        rows too) above that floor."""
        c = self.config
        t = float(stats.t_peak_mjd) * _SECONDS_PER_DAY
        floor = c.broadband_snr_frac * float(stats.snr_max)
        near = [r for r in self._rows if abs(r[0] - t) <= c.broadband_dt_s and r[3] >= floor]
        near += [(t, (int(m.search_node_id), int(m.gpu_half)), float(m.dm_pc_cc), float(m.snr))
                 for m in members if float(m.snr) >= floor]
        halves = {r[1] for r in near}
        dms = [r[2] for r in near] or [float(stats.dm_peak)]
        span = max(dms) - min(dms)
        if len(halves) >= c.broadband_min_halves or span > c.broadband_dm_span_pc_cc:
            self._bb_until = max(self._bb_until, t + c.broadband_tail_s)
            self.counters["vetoed_broadband"] += 1
            return "broadband"
        if t < self._bb_until:
            self.counters["vetoed_broadband_tail"] += 1
            return "broadband_tail"
        return None

    def fire_check(self) -> Optional[str]:
        """May a ring-led cluster dump now? None if so, else ``"holdoff"`` /
        ``"rate_cap"`` (counted). Consumes nothing: :meth:`fire_commit` charges the fire
        once the dump has actually gone out, so a cluster that C2's later vetoes / rate
        limits suppress leaves the ring's budget and holdoff untouched."""
        now = self._clock()
        if self._last_fire is not None and now - self._last_fire < self.config.holdoff_s:
            self.counters["fire_holdoff"] += 1
            return "holdoff"
        if not self._fire_bucket.available(now):
            self.counters["fire_rate_capped"] += 1
            return "rate_cap"
        self.counters["fire_eligible"] += 1
        return None

    def fire_commit(self) -> None:
        """Charge one fire (a ring dump went out): start the holdoff and take a token.
        The coincidencer's check -> commit has no ``await`` in between, so the token taken
        here is the one :meth:`fire_check` saw; an empty bucket is counted, never raised."""
        now = self._clock()
        self._last_fire = now
        if not self._fire_bucket.take(now):
            self.counters["fire_commit_overdraw"] += 1
        self.counters["fires"] += 1

    def fire_gate(self) -> Optional[str]:
        """:meth:`fire_check` then, if allowed, :meth:`fire_commit` (for a caller whose
        fire cannot be suppressed afterwards)."""
        why = self.fire_check()
        if why is None:
            self.fire_commit()
        return why

    def snapshot(self) -> Dict[str, Any]:
        out: Dict[str, Any] = dict(self.counters)
        out["pending"] = len(self._pending)
        return out
