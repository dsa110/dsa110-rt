"""New LabJack collimation terms from the measured offsets.

``cal_table = [vScale, vOff, aOff, collim]`` (``/cal/ant/N``); the Lua
reports ``acos((V - vOff)/vScale) - (aOff + collim)``, so a measured
``delta`` (reported - true) is corrected by ``collim_new = collim_used +
delta`` where ``collim_used`` is the term in force during the slew (0 for
a reset run). Antennas without a good measurement - the two references,
failed fits, and outliers against their physical neighbours - get the
median ``delta`` of their nearest measured neighbours (the offsets are
correlated by installation batch, which is spatial). Antennas not in the
correlator are never touched.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .fit import AntennaResult
from .geometry import physical_neighbours


@dataclass
class Guards:
    k_neighbours: int = 4
    #: core dishes are 6 m apart along the arms; outriggers (104-116) are
    #: 0.4-1.2 km from anything, so they never borrow from the core
    neighbour_radius_m: Optional[float] = 60.0
    #: |delta - neighbours' median| beyond this is LISTED for review, not
    #: rejected: offsets follow installation batch, which is not strictly
    #: spatial (2026-09-02: 93 at -1.77 beside +0.22 neighbours, accepted)
    outlier_tol_deg: float = 0.75
    max_fail_frac: float = 0.25            # of the measured (non-reference) dishes
    max_median_delta_deg: float = 1.0      # combine mode: a bigger common shift -> review
    decimals: int = 2


@dataclass
class Decision:
    ant: int
    collim_used: float
    new: float
    source: str                            # measured | neighbour_fill | unchanged
    delta: Optional[float]
    reason: str
    neighbours: List[int] = field(default_factory=list)


def compute(results: Dict[int, AntennaResult], refs: Sequence[int],
            collim_used: Dict[int, float], positions_enu: Dict[int, np.ndarray],
            antennas: Iterable[int], mode: str = "combine",
            guards: Optional[Guards] = None,
            collim_fallback: Optional[Dict[int, float]] = None
            ) -> Tuple[Dict[int, Decision], Dict[str, object]]:
    """Decide the new collim for every antenna in ``antennas``.

    ``collim_fallback`` is what an antenna with neither a measurement nor
    measured neighbours keeps: the term in force (default), or for a reset
    run the value from BEFORE the zeroing (keeping 0 is how ant 104 ended
    up at 0.00 in Sep26).

    Returns ``(decisions, summary)``; ``summary["apply"]`` is False (with
    ``summary["hold_reason"]``) when a guard says a human should look first.
    """
    g = guards or Guards()
    refs = [int(r) for r in refs]
    antennas = sorted(int(a) for a in antennas)
    measured = {a: r.delta for a, r in results.items() if r.ok and np.isfinite(r.delta)}

    # unusual against physical neighbours: listed for review only
    outliers: Dict[int, Tuple[float, List[int]]] = {}
    for a, d in measured.items():
        nb = physical_neighbours(positions_enu, a, [x for x in measured if x != a],
                                 g.k_neighbours, g.neighbour_radius_m)
        if len(nb) >= 2:
            med = float(np.median([measured[x] for x in nb]))
            if abs(d - med) > g.outlier_tol_deg:
                outliers[a] = (med, nb)
    good = dict(measured)
    fallback = collim_fallback or {}

    decisions: Dict[int, Decision] = {}
    for a in antennas:
        used = float(collim_used.get(a, 0.0))
        if a in good:
            decisions[a] = Decision(a, used, round(used + good[a], g.decimals), "measured",
                                    good[a], "ok" if results[a].reason == "ok" else results[a].reason)
            continue
        if a in refs:
            why = "reference"
        elif a in results:
            why = results[a].reason
        else:
            why = "not_measured"
        nb = physical_neighbours(positions_enu, a, list(good), g.k_neighbours, g.neighbour_radius_m)
        if nb:
            fill = float(np.median([good[x] for x in nb]))
            decisions[a] = Decision(a, used, round(used + fill, g.decimals), "neighbour_fill",
                                    fill, why, nb)
        else:
            keep = float(fallback.get(a, used))
            decisions[a] = Decision(a, used, round(keep, g.decimals), "unchanged", None, why)

    non_ref = [a for a in results if a not in refs]
    n_fail = sum(1 for a in non_ref if a not in good)
    fail_frac = n_fail / max(1, len(non_ref))
    deltas = np.array(list(good.values())) if good else np.array([np.nan])
    summary: Dict[str, object] = {
        "mode": mode,
        "n_antennas": len(antennas), "n_measured_ok": len(good), "n_non_reference": len(non_ref),
        "n_failed": n_fail, "fail_frac": round(fail_frac, 3),
        "failed": {a: decisions[a].reason for a in non_ref if a not in good and a in decisions},
        "unusual_vs_neighbours": {a: {"delta": round(measured[a], 3),
                                      "neighbour_median": round(m, 3), "neighbours": nb}
                                  for a, (m, nb) in sorted(outliers.items())},
        "single_pol": sorted(a for a, r in results.items() if r.ok and any(
            v.get("status") == "single_pol" for v in r.per_ref.values())),
        "neighbour_filled": sorted(a for a, d in decisions.items() if d.source == "neighbour_fill"),
        "delta_median": float(np.nanmedian(deltas)), "delta_mean": float(np.nanmean(deltas)),
        "delta_std": float(np.nanstd(deltas)),
        "delta_mad_std": float(1.4826 * np.nanmedian(np.abs(deltas - np.nanmedian(deltas)))),
        "delta_min": float(np.nanmin(deltas)), "delta_max": float(np.nanmax(deltas)),
        "apply": True, "hold_reason": "",
    }
    if fail_frac > g.max_fail_frac:
        summary["apply"] = False
        summary["hold_reason"] = (f"{n_fail}/{len(non_ref)} dishes failed or are outliers "
                                  f"(> {g.max_fail_frac:.0%})")
    elif mode == "combine" and abs(summary["delta_median"]) > g.max_median_delta_deg:
        summary["apply"] = False
        summary["hold_reason"] = (f"median correction {summary['delta_median']:+.2f} deg exceeds "
                                  f"{g.max_median_delta_deg} deg")
    return decisions, summary


def new_cal_tables(decisions: Dict[int, Decision], current: Dict[int, List[float]]
                   ) -> Dict[int, List[float]]:
    """Full 4-term tables with only ``collim`` replaced; antennas whose
    table is unknown or unchanged are omitted."""
    out = {}
    for a, d in decisions.items():
        tab = current.get(a)
        if tab is None or len(tab) != 4:
            continue
        if abs(float(tab[3]) - d.new) < 1e-6:
            continue
        out[a] = [float(tab[0]), float(tab[1]), float(tab[2]), float(d.new)]
    return out


def decisions_to_rows(decisions: Dict[int, Decision], current: Dict[int, List[float]]) -> List[Dict]:
    rows = []
    for a in sorted(decisions):
        d = asdict(decisions[a])
        d["collim_before"] = float(current[a][3]) if a in current else None
        rows.append(d)
    return rows
