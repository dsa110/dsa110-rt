"""Daily injection check: the inject bot's once-a-day Slack summary.

:func:`build_daily_summary` is a pure function of the bot's JSONL records,
its config, the window end and two lookups -- the parsed C2 trigger
criteria (:func:`load_c2_criteria`) and an optional C2-side diagnosis of a
miss -- so the message is unit-testable without Slack, etcd or journals.
Layout and wording were approved by the operator on 2026-12-14:

* a verdict (HEALTHY / CHECK / PROBLEM) and the recovered count, with the
  cycles that never fired reported on their own line;
* the injected S/N range, C2 trigger criteria and C1 threshold, all read
  from the live config;
* every miss classified. EXPECTED: seen by the search (C1) but measured
  below the C2 criterion for its width, or never seen at an injected S/N
  below the point where C1 detection becomes reliable. NEEDS A LOOK:
  everything else, each with a plain-words cause or "no cause found";
* today against the preceding 7 days, a calibration warning, and the
  recovered fraction by DM and by width.

Terminology is C1 (search) and C2 with their numbers, widths in ms; the
internal outcome names (``missed_c2`` etc.) never reach the text.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

#: One native (voltage-injector) sample, ms. Widths are reported in ms:
#: native samples 4..512 -> 0.13 .. 16.8 ms.
NATIVE_SAMPLE_MS = 0.032768

#: Fraction of shots MEASURED at or above their C2 criterion that a healthy
#: pipeline saves (operator value 2026-12-14; the rest go to the 30 s
#: cool-down and RFI suppression). The day's count is tested against it,
#: one-sided binomial: p < PROBLEM_P_VALUE -> PROBLEM, < CHECK_P_VALUE ->
#: CHECK.
HEALTHY_RECOVERY_P0 = 0.88
PROBLEM_P_VALUE = 0.01
CHECK_P_VALUE = 0.05

#: A recovered (DM, width) setting whose measured / injected S/N falls
#: outside [CAL_RATIO_MIN, CAL_RATIO_MAX] has a bad K: calibration warning.
CAL_RATIO_MIN = 0.67
CAL_RATIO_MAX = 1.5

#: A miss whose matched C1 row lies further than this from the injection
#: matched something else (RFI, another source): its "measured" S/N is not
#: the shot's. Recovered shots 2026-11-15..12-14 sat <= 33 arcsec from the
#: injection; the ten matched misses beyond 120 arcsec were all 1900-6300
#: arcsec away.
FALSE_MATCH_OFFSET_ARCSEC = 120.0

#: Baseline for "Compared with the last 7 days": the 7 x 24 h before the
#: summary window.
COMPARE_DAYS = 7

#: Expected misses listed one by one per group before "and N more".
MAX_DETAIL_LINES = 6

VERDICT_HEALTHY = "HEALTHY"
VERDICT_CHECK = "CHECK"
VERDICT_PROBLEM = "PROBLEM"
#: Attachment colour bar per verdict (green / amber / red; the per-shot
#: messages' green and red).
VERDICT_COLORS = {
    VERDICT_HEALTHY: "#2E7D32",
    VERDICT_CHECK: "#F9A825",
    VERDICT_PROBLEM: "#C62828",
}

#: Needs-a-look causes that do not, on their own, downgrade a HEALTHY day:
#: they are the trigger working as designed.
NON_DOWNGRADING_CAUSES = frozenset({"cooldown", "galactic"})

# Outcome strings (mirror of dsart.inject.bot.Outcome; the bot imports this
# module, so it cannot import the bot -- tests pin the two together).
RECOVERED = "recovered"
MISSED_SEARCH_OR_C1 = "missed_search_or_c1"
MISSED_C2 = "missed_c2"
MISSED_C3 = "missed_c3"
NOT_SEARCHING = "not_searching"
GUARD_REJECTED = "guard_rejected"
FIRE_FAILED = "fire_failed"
MISSES = (MISSED_SEARCH_OR_C1, MISSED_C2, MISSED_C3)
FIRED = (RECOVERED,) + MISSES

#: Why a cycle did not fire, in words.
_NOT_FIRED_WORDS = {
    NOT_SEARCHING: "pipeline was not searching",
    FIRE_FAILED: "the injection could not be fired",
    GUARD_REJECTED: "the brightness guard refused the injection",
}

#: A C2-side diagnosis: ``(cause_key, words)`` for one missed record.
Diagnosis = Tuple[str, str]


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _f(v: Any) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _num(x: float) -> str:
    """Config numbers as written: 11, 9.55, 8.3."""
    return f"{x:g}"


def fmt_ms(ms: float) -> str:
    """0.13, 0.26, 0.52, 1.05, 2.1, 4.2, 8.4, 16.8."""
    return f"{ms:.2f}" if ms < 2.0 else f"{ms:.1f}"


def injected_width_ms(row: Mapping[str, Any]) -> Optional[float]:
    w = _f(row.get("width_samples"))
    return w * NATIVE_SAMPLE_MS if w else None


def observed_width_ms(
    row: Mapping[str, Any], native_per_search_sample: int,
) -> Optional[float]:
    """Width of the matched C1 row (``observed_width_samples``, C1 samples
    of ``native_per_search_sample`` native each), when the record has it."""
    w = _f(row.get("observed_width_samples"))
    if not w or w <= 0:
        return None
    return w * float(native_per_search_sample) * NATIVE_SAMPLE_MS


def _ts(row: Mapping[str, Any]) -> Optional[float]:
    return _f(row.get("ts_unix"))


def _hhmm(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%H:%M")


def _ratio(row: Mapping[str, Any]) -> Optional[float]:
    r = _f(row.get("snr_ratio"))
    if r is not None:
        return r
    o, t = _f(row.get("observed_snr")), _f(row.get("target_snr"))
    return o / t if o is not None and t else None


def binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p): the one-sided p-value of seeing
    k or fewer successes when p is the truth."""
    if n <= 0:
        return 1.0
    k = min(int(k), int(n))
    return min(1.0, sum(
        math.comb(n, i) * p ** i * (1.0 - p) ** (n - i)
        for i in range(0, k + 1)))


# ---------------------------------------------------------------------------
# C2 trigger criteria
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class C2Criteria:
    """What the summary needs from the C2 trigger-criteria file.

    ``bands`` are ``(width_lo_ms, width_hi_ms, snr_floor)``, contiguous and
    increasing: a cluster of width w in (lo, hi] needs S/N >= snr_floor to
    trigger as an extragalactic burst (the lowest floor of the trigger
    classes covering that width). Defaults mirror the 2x file of
    2026-12-14; ``error`` says why the file could not be used."""

    bands: Tuple[Tuple[float, float, float], ...] = (
        (0.0, 8.3, 11.0), (8.3, 16.8, 14.0))
    galactic_snr: Optional[float] = 35.0
    galactic_fraction: Optional[float] = 0.75
    holdoff_s: float = 30.0
    source: str = ""
    error: str = ""

    def floor(self, width_ms: Optional[float]) -> float:
        """C2 S/N criterion at ``width_ms``. Unknown width -> the lowest
        (narrowest) band; above every band -> the widest band's."""
        if width_ms is None:
            return self.bands[0][2]
        for _lo, hi, snr in self.bands:
            if width_ms <= hi + 1e-9:
                return snr
        return self.bands[-1][2]

    def describe(self) -> str:
        parts = []
        for i, (lo, hi, snr) in enumerate(self.bands):
            span = (f"width ≤ {_num(hi)} ms" if i == 0
                    else f"width {_num(lo)}–{_num(hi)} ms")
            parts.append(f"S/N ≥ {_num(snr)} for {span}")
        return "  ·  ".join(parts)


DEFAULT_C2_CRITERIA = C2Criteria()


def load_c2_criteria(path: str, *, sample_ms: float) -> C2Criteria:
    """Parse the C2 trigger-criteria yaml. Never raises: on any failure it
    returns the built-in defaults with ``error`` set.

    Extragalactic classes are the ``dump_all_gpus`` classes gated on
    ``dm_galactic_fraction_min``; each covers a width range
    (``width_median_{min,max}_ms``, or ``_samples`` x ``sample_ms`` in the
    1x file) at its ``snr_max_min``. In the 2x file that is bright (12) and
    faint (11) up to 8.3 ms and wide (14) for 8.35-16.8 ms, so the floor is
    11 to 8.3 ms and 14 above. The Galactic class (``dm_galactic_fraction_max``)
    gives the Galactic DM rule's S/N."""
    if not path:
        return C2Criteria(error="no trigger_criteria_path in the config")
    try:
        with Path(path).open("r", encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}

        def width(req: Mapping[str, Any], end: str) -> Optional[float]:
            ms = _f(req.get(f"width_median_{end}_ms"))
            if ms is not None:
                return ms
            s = _f(req.get(f"width_median_{end}_samples"))
            return s * float(sample_ms) if s is not None else None

        extragal: List[Tuple[float, float, float]] = []
        galactic_snr: Optional[float] = None
        frac: Optional[float] = None
        holdoff = 0.0
        for cls in doc.get("trigger_classes") or []:
            if not isinstance(cls, Mapping) or cls.get("action") != "dump_all_gpus":
                continue
            req = cls.get("require") or {}
            snr = _f(req.get("snr_max_min"))
            if snr is None:
                continue
            if req.get("dm_galactic_fraction_min") is not None:
                lo = width(req, "min") or 0.0
                hi = width(req, "max")
                extragal.append((lo, hi if hi is not None else math.inf, snr))
                frac = _f(req.get("dm_galactic_fraction_min"))
                holdoff = max(holdoff, _f(cls.get("holdoff_s")) or 0.0)
            elif req.get("dm_galactic_fraction_max") is not None:
                galactic_snr = snr if galactic_snr is None else min(galactic_snr, snr)
        if not extragal:
            raise ValueError("no extragalactic dump_all_gpus class")
        edges = sorted({hi for _lo, hi, _s in extragal if math.isfinite(hi)})
        if not edges:
            raise ValueError("no width limits on the extragalactic classes")
        bands: List[Tuple[float, float, float]] = []
        prev = 0.0
        for hi in edges:
            covering = [s for lo, h, s in extragal if lo <= hi + 1e-9 and hi <= h + 1e-9]
            if covering:
                snr = min(covering)
                if bands and bands[-1][2] == snr:
                    bands[-1] = (bands[-1][0], hi, snr)
                else:
                    bands.append((prev, hi, snr))
            prev = hi
        if not bands:
            raise ValueError("no width band is covered by a trigger class")
        return C2Criteria(
            bands=tuple(bands), galactic_snr=galactic_snr,
            galactic_fraction=frac,
            holdoff_s=holdoff or DEFAULT_C2_CRITERIA.holdoff_s,
            source=str(path))
    except Exception as exc:  # noqa: BLE001 -- the summary must still post
        return C2Criteria(error=f"{type(exc).__name__}: {exc}", source=str(path))


# ---------------------------------------------------------------------------
# the summary
# ---------------------------------------------------------------------------


@dataclass
class DailySummary:
    text: str
    verdict: str
    color: str
    verdict_line: str
    window_start_unix: float
    window_end_unix: float
    stats: Dict[str, Any] = field(default_factory=dict)


@dataclass
class _Miss:
    ts: float
    group: str            # "expected_c2" | "expected_c1" | "look"
    detail: str           # the words after the em dash
    cause: str = ""       # needs-a-look cause key


def _cfg(cfg: Any, name: str, default: Any) -> Any:
    v = getattr(cfg, name, default)
    return default if v is None else v


def _shot_head(row: Mapping[str, Any]) -> str:
    """'DM 500, 16.8 ms, injected S/N 19.1'."""
    dm = _f(row.get("dm_pc_cm3"))
    w = injected_width_ms(row)
    t = _f(row.get("target_snr"))
    return "DM {dm}, {w}, injected S/N {t}".format(
        dm=f"{dm:.0f}" if dm is not None else "?",
        w=f"{fmt_ms(w)} ms" if w is not None else "width ?",
        t=f"{t:.1f}" if t is not None else "?")


def _classify_miss(
    row: Mapping[str, Any], *, criteria: C2Criteria, native_per: int,
    c1_reliable: float, diagnose: Optional[Callable[[Mapping[str, Any]], Optional[Diagnosis]]],
) -> _Miss:
    ts = _ts(row) or 0.0
    outcome = row.get("outcome")
    measured = _f(row.get("observed_snr"))
    inj_w = injected_width_ms(row)
    obs_w = observed_width_ms(row, native_per)
    width = obs_w if obs_w is not None else inj_w
    need = criteria.floor(width)
    at_w = ""
    if obs_w is not None and inj_w is not None and \
            criteria.floor(obs_w) != criteria.floor(inj_w):
        at_w = f" at {fmt_ms(obs_w)} ms width"
    need_words = f"needs S/N ≥ {_num(need)} at this width"

    false_match = outcome != MISSED_C3 and _false_match(row)
    if measured is None or false_match:
        target = _f(row.get("target_snr"))
        away = (f"{_f(row.get('offset_arcsec')) / 3600.0:.1f}° away"
                if false_match else "")
        if target is not None and target < c1_reliable:
            return _Miss(ts, "expected_c1", (
                f"matched only an unrelated candidate {away}"
                if false_match else ""))
        if false_match:
            snr = f" (S/N {measured:.1f})" if measured is not None else ""
            return _Miss(ts, "look", (
                f"the search's only match was an unrelated candidate {away}"
                f"{snr}, no cause found"), cause="false_match")
        return _Miss(ts, "look", "never seen by the search (C1), no cause found",
                     cause="none")
    if outcome == MISSED_C3:
        ev = row.get("event") or "an event"
        return _Miss(ts, "look", f"measured {measured:.1f}, saved as {ev} "
                     "but C3 did not keep it, no cause found", cause="none")
    if measured < need:
        return _Miss(ts, "expected_c2",
                     f"measured {measured:.1f}{at_w}, under C2 ({need_words})")
    head = f"measured {measured:.1f}{at_w}, enough for C2 ({need_words}) but not saved: "
    if row.get("discarded_event"):
        return _Miss(ts, "look", head + "event discarded: only {c} cube dumps "
                     "arrived".format(c=row.get("discarded_cubes") or "some"),
                     cause="discard")
    if diagnose is not None:
        try:
            found = diagnose(row)
        except Exception:  # noqa: BLE001 -- diagnosis is best-effort
            found = None
        if found:
            key, words = found
            return _Miss(ts, "look", head + str(words), cause=str(key))
    if row.get("holdoff_suspect"):
        return _Miss(ts, "look", head + "blocked by the {h} s cool-down after "
                     "event {ev}".format(h=_num(criteria.holdoff_s),
                                         ev=row["holdoff_suspect"]),
                     cause="cooldown")
    return _Miss(ts, "look", head + "no cause found", cause="none")


def _classify_safely(row: Mapping[str, Any], **kw: Any) -> _Miss:
    """:func:`_classify_miss`, but a malformed record reads as a miss to
    look at with no cause found rather than sinking the whole summary."""
    try:
        return _classify_miss(row, **kw)
    except Exception:  # noqa: BLE001 -- one bad record must not stop the post
        return _Miss(_ts(row) or 0.0, "look", "no cause found", cause="none")


def _false_match(row: Mapping[str, Any]) -> bool:
    off = _f(row.get("offset_arcsec"))
    return off is not None and off > FALSE_MATCH_OFFSET_ARCSEC


def _above_c2(
    rows: Sequence[Mapping[str, Any]], criteria: C2Criteria, native_per: int,
) -> Tuple[int, int]:
    """(recovered, total) over fired shots whose MEASURED S/N reached the
    C2 criterion for their width (observed width when recorded, else the
    injected one). Shots never seen by C1 have no measurement, and a
    false match's is not the shot's: both excluded."""
    k = n = 0
    for r in rows:
        if r.get("outcome") not in FIRED or _false_match(r):
            continue
        m = _f(r.get("observed_snr"))
        if m is None:
            continue
        w = observed_width_ms(r, native_per)
        if w is None:
            w = injected_width_ms(r)
        if m >= criteria.floor(w):
            n += 1
            k += int(r.get("outcome") == RECOVERED)
    return k, n


def _median_ratio(rows: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """True median of measured / injected S/N over RECOVERED shots only (a
    miss's matched row is not a trustworthy measurement of the shot)."""
    vals = [_ratio(r) for r in rows if r.get("outcome") == RECOVERED]
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def _streak_hit(
    rows: Sequence[Mapping[str, Any]], start: float, cfg: Any,
) -> bool:
    """Replays the bot's miss-streak rule (``_update_streaks_and_escalate``)
    over ``rows`` (chronological, history included): True when a miss inside
    the window brought the streak to ``miss_alert_streak``."""
    threshold = int(_cfg(cfg, "miss_alert_streak", 0))
    floor = float(_cfg(cfg, "miss_streak_snr_min", 0.0))
    if threshold <= 0:
        return False
    streak = 0
    hit = False
    for r in rows:
        o = r.get("outcome")
        if o == RECOVERED:
            streak = 0
        elif o in MISSES:
            t = _f(r.get("target_snr"))
            if t is not None and t < floor:
                continue
            streak += 1
            if streak >= threshold and (_ts(r) or 0.0) >= start:
                hit = True
    return hit


def _not_fired_line(today: Sequence[Mapping[str, Any]]) -> str:
    """'5 cycles not fired: pipeline was not searching (15:35–19:34)'; runs
    of consecutive cycles share one time range."""
    runs: Dict[str, List[List[float]]] = {}
    counts: Dict[str, int] = {}
    order: List[str] = []
    prev = None
    for r in today:
        o = str(r.get("outcome") or "")
        if o in FIRED:
            prev = None
            continue
        cat = o if o in _NOT_FIRED_WORDS else "other"
        if cat not in counts:
            order.append(cat)
            counts[cat] = 0
            runs[cat] = []
        counts[cat] += 1
        ts = _ts(r) or 0.0
        if prev == cat:
            runs[cat][-1].append(ts)
        else:
            runs[cat].append([ts])
        prev = cat
    if not counts:
        return ""
    n = sum(counts.values())

    def spans(cat: str) -> str:
        return ", ".join(
            _hhmm(run[0]) if len(run) == 1
            else f"{_hhmm(run[0])}–{_hhmm(run[-1])}" for run in runs[cat])

    words = {**_NOT_FIRED_WORDS, "other": "unrecorded reason"}
    head = f"{n} cycle{'s' if n != 1 else ''} not fired: "
    if len(order) == 1:
        return head + f"{words[order[0]]} ({spans(order[0])})"
    return head + "; ".join(
        f"{words[c]} ({counts[c]}: {spans(c)})" for c in order)


def _calibration_lines(today: Sequence[Mapping[str, Any]]) -> List[str]:
    by_setting: Dict[Tuple[float, float], List[float]] = {}
    for r in today:
        if r.get("outcome") != RECOVERED:
            continue
        dm, w, q = _f(r.get("dm_pc_cm3")), _f(r.get("width_samples")), _ratio(r)
        if dm is None or w is None or q is None or q <= 0:
            continue
        by_setting.setdefault((dm, w), []).append(q)
    off = []
    for (dm, w), qs in sorted(by_setting.items()):
        q = statistics.median(qs)
        setting = f"DM {dm:.0f} at {fmt_ms(w * NATIVE_SAMPLE_MS)} ms"
        if q > CAL_RATIO_MAX:
            off.append(f"{setting} came out {q:.1f}× too bright")
        elif q < CAL_RATIO_MIN:
            off.append(f"{setting} came out {1.0 / q:.1f}× too faint")
    lines = ["• " + "; ".join(off)] if off else []
    for r in today:
        k_info = r.get("k_info") or {}
        if not k_info.get("recal_anomalous"):
            continue
        kept, rej = _f(k_info.get("K")), _f(k_info.get("rejected_K"))
        dm, w = _f(r.get("dm_pc_cm3")), _f(r.get("width_samples"))
        setting = "DM {dm} at {w}".format(
            dm=f"{dm:.0f}" if dm is not None else "?",
            w=f"{fmt_ms(w * NATIVE_SAMPLE_MS)} ms" if w else "?")
        if kept and rej:
            x = rej / kept
            how = (f"{x:.1f}× higher" if x >= 1.0 else f"{1.0 / x:.1f}× lower")
            lines.append(f"• K recalibration rejected for {setting} "
                         f"({_hhmm(_ts(r) or 0.0)}): the probe measured {how} "
                         "than the stored K, which was kept")
        else:
            lines.append(f"• K recalibration rejected for {setting} "
                         f"({_hhmm(_ts(r) or 0.0)}); the stored K was kept")
    return lines


def _by_line(label: str, slots: Dict[float, List[int]], fmt: Callable[[float], str]) -> str:
    if not slots:
        return f"{label}no shots fired"
    return label + " · ".join(
        f"{fmt(k)} {v[0]}/{v[1]}" for k, v in sorted(slots.items()))


def build_daily_summary(
    rows: Sequence[Mapping[str, Any]],
    cfg: Any,
    window_end_unix: float,
    *,
    criteria: Optional[C2Criteria] = None,
    diagnose: Optional[Callable[[Mapping[str, Any]], Optional[Diagnosis]]] = None,
) -> DailySummary:
    """The daily summary for the 24 h ending at ``window_end_unix``.

    ``rows``: the bot's records from at least ``COMPARE_DAYS + 1`` days
    before the end (older and later rows are ignored). ``cfg``: the
    ``InjectBotConfig`` (read by attribute). ``criteria``: the parsed C2
    criteria (None = built-in defaults, flagged in the text).
    ``diagnose(record)``: best-effort C2-side cause of a miss measured at or
    above C2 (rate limiter, vetoes, the Galactic DM rule) as ``(key,
    words)``, or None; any exception it raises reads as no cause found."""
    if criteria is None:
        criteria = C2Criteria(error="trigger criteria not loaded")
    end = float(window_end_unix)
    start = end - 86400.0
    base_start = start - COMPARE_DAYS * 86400.0
    native_per = int(_cfg(cfg, "native_per_search_sample", 32))
    c1_reliable = float(_cfg(cfg, "c1_reliable_snr", 12.3))

    ordered = sorted(
        (r for r in rows if _ts(r) is not None and _ts(r) < end),
        key=lambda r: _ts(r))
    today = [r for r in ordered if _ts(r) >= start]
    before = [r for r in ordered if base_start <= _ts(r) < start]
    fired = [r for r in today if r.get("outcome") in FIRED]
    recovered = [r for r in fired if r.get("outcome") == RECOVERED]
    n_fired, n_rec = len(fired), len(recovered)

    miss_rows = [r for r in fired if r.get("outcome") in MISSES]
    misses = [_classify_safely(r, criteria=criteria, native_per=native_per,
                               c1_reliable=c1_reliable, diagnose=diagnose)
              for r in miss_rows]
    look = [(m, r) for m, r in zip(misses, miss_rows) if m.group == "look"]
    exp_c2 = [(m, r) for m, r in zip(misses, miss_rows) if m.group == "expected_c2"]
    exp_c1 = [(m, r) for m, r in zip(misses, miss_rows) if m.group == "expected_c1"]
    n_expected = len(exp_c2) + len(exp_c1)

    k_today, n_today = _above_c2(today, criteria, native_per)
    k_base, n_base = _above_c2(before, criteria, native_per)
    p_value = (binomial_cdf(k_today, n_today, HEALTHY_RECOVERY_P0)
               if n_today else None)
    med_today, med_base = _median_ratio(today), _median_ratio(before)
    cal_lines = _calibration_lines(today)
    not_fired = _not_fired_line(today)
    n_not_searching = sum(1 for r in today if r.get("outcome") == NOT_SEARCHING)

    # -- verdict ----------------------------------------------------------
    problems: List[str] = []
    checks: List[str] = []
    if _streak_hit(ordered, start, cfg):
        problems.append("miss streak")
    if today and n_not_searching > len(today) / 2.0:
        problems.append("not searching most of the day")
    if p_value is not None and p_value < PROBLEM_P_VALUE:
        problems.append(f"recovery above C2 low (p={p_value:.3g})")
    if not today:
        checks.append("no injection cycles")
    if any(m.cause not in NON_DOWNGRADING_CAUSES for m, _r in look):
        checks.append("unexplained or suppressed miss")
    if not_fired:
        checks.append("cycles not fired")
    if cal_lines:
        checks.append("calibration warning")
    if p_value is not None and p_value < CHECK_P_VALUE:
        checks.append(f"recovery above C2 low (p={p_value:.3g})")
    verdict = (VERDICT_PROBLEM if problems
               else VERDICT_CHECK if checks else VERDICT_HEALTHY)

    if today:
        verdict_line = f"{verdict} — {n_rec} of {n_fired} recovered."
    else:
        verdict_line = f"{verdict} — no injection cycles ran in this window."
    n_miss = len(misses)
    if n_expected:
        if not exp_c1:
            why = "below the C2 trigger criteria"
        elif not exp_c2:
            why = f"too faint for the search (injected below S/N {_num(c1_reliable)})"
        else:
            why = (f"expected ({len(exp_c2)} below the C2 trigger criteria, "
                   f"{len(exp_c1)} too faint for the search)")
        if n_expected < n_miss:
            lead = f"{n_expected} of the {n_miss} misses were"
        elif n_miss == 1:
            lead = "The miss was"
        else:
            lead = f"All {n_miss} misses were"
        verdict_line += f" {lead} {why}."

    # -- text ---------------------------------------------------------------
    end_dt = datetime.fromtimestamp(end, timezone.utc)
    out: List[str] = [
        f"*Injection check · 24 h to {end_dt:%H:%M} UTC, {end_dt:%b} {end_dt.day}*",
        "",
        verdict_line,
    ]
    if not_fired:
        out.append(not_fired)
    out.append("")

    lo, hi = _f(_cfg(cfg, "target_snr_min", None)), _f(_cfg(cfg, "target_snr_max", None))
    dist = str(_cfg(cfg, "target_snr_distribution", "") or "")
    rng = (f"{_num(lo)}–{_num(hi)}" if lo is not None and hi is not None else "?")
    out.append("Injected S/N range:   " + rng
               + (f" ({dist[:1].upper()}{dist[1:]})" if dist else ""))
    if criteria.error:
        out.append(
            "C2 trigger criteria:  could not read {src} ({err}); misses judged "
            "against {d}".format(src=criteria.source or "the criteria file",
                                 err=criteria.error, d=criteria.describe()))
    else:
        out.append("C2 trigger criteria:  " + criteria.describe())
    c1 = _f(_cfg(cfg, "c1_snr_min", None))
    out.append("C1 search threshold:  " + (
        f"S/N ≥ {_num(c1)}" if c1 is not None
        else "not in the config (c1.snr_min)"))
    out.append("")

    if look:
        out.append(f"*Needs a look ({len(look)})*")
        for m, r in look:
            out.append(f"• {_hhmm(m.ts)}  {_shot_head(r)} — {m.detail}")
        out.append("")
    if n_expected:
        out.append(f"*Expected misses ({n_expected})*")
        for group, head in (
            (exp_c2, "passed C1 but measured below C2"),
            (exp_c1, "never seen by C1, injected below S/N "
                     f"{_num(c1_reliable)} (where C1 detection becomes reliable)"),
        ):
            if not group:
                continue
            out.append(f"• {len(group)} {head}")
            for m, r in group[:MAX_DETAIL_LINES]:
                detail = f" — {m.detail}" if m.detail else ""
                out.append(f"    ◦ {_hhmm(m.ts)}  {_shot_head(r)}{detail}")
            if len(group) > MAX_DETAIL_LINES:
                out.append(f"    ◦ and {len(group) - MAX_DETAIL_LINES} more")
        out.append("")

    def pct(k: int, n: int) -> str:
        return f"{100.0 * k / n:.0f}%"

    out.append(f"*Compared with the last {COMPARE_DAYS} days*")
    out.append("• Recovered when above C2:   " + (
        f"{k_today} of {n_today} today ({pct(k_today, n_today)})"
        if n_today else "n/a today")
        + "  ·  " + (f"{COMPARE_DAYS}-day {pct(k_base, n_base)}"
                      if n_base else f"{COMPARE_DAYS}-day n/a"))
    out.append("• Measured / injected S/N:   " + (
        f"median {med_today:.2f} today" if med_today is not None
        else "n/a today")
        + "  ·  " + (f"{COMPARE_DAYS}-day {med_base:.2f}"
                      if med_base is not None else f"{COMPARE_DAYS}-day n/a"))
    out.append("")

    if cal_lines:
        out.append("*Injection S/N calibration warning*")
        out.extend(cal_lines)
        out.append("")

    by_dm: Dict[float, List[int]] = {}
    by_w: Dict[float, List[int]] = {}
    for r in fired:
        ok = int(r.get("outcome") == RECOVERED)
        dm, w = _f(r.get("dm_pc_cm3")), _f(r.get("width_samples"))
        if dm is not None:
            by_dm.setdefault(dm, [0, 0])
            by_dm[dm][0] += ok
            by_dm[dm][1] += 1
        if w is not None:
            by_w.setdefault(w, [0, 0])
            by_w[w][0] += ok
            by_w[w][1] += 1
    out.append(_by_line("By DM:     ", by_dm, lambda dm: f"{dm:.0f}:"))
    out.append(_by_line("By width:  ", by_w,
                        lambda w: f"{fmt_ms(w * NATIVE_SAMPLE_MS)} ms"))

    stats = {
        "verdict": verdict, "problems": problems, "checks": checks,
        "fired": n_fired, "recovered": n_rec, "cycles": len(today),
        "not_searching": n_not_searching,
        "needs_a_look": [{"ts_unix": m.ts, "cause": m.cause} for m, _r in look],
        "expected_below_c2": len(exp_c2), "expected_below_c1": len(exp_c1),
        "above_c2_today": [k_today, n_today],
        "above_c2_baseline": [k_base, n_base],
        "binomial_p": p_value,
        "median_ratio_today": med_today, "median_ratio_baseline": med_base,
        "criteria_error": criteria.error,
    }
    return DailySummary(
        text="\n".join(out), verdict=verdict, color=VERDICT_COLORS[verdict],
        verdict_line=verdict_line, window_start_unix=start,
        window_end_unix=end, stats=stats)
