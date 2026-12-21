"""Injection bot: hourly end-to-end test injections + Slack reporting.

Standalone h23 service (``systemd/dsart_inject_bot.service``,
modeled on the annotation relay). Every ``interval_s`` (default 1 h,
jittered) it:

1. pre-checks fleet health (mirrors
   ``tools/dashboard/dsa_monitor/inject_calibration.precheck_calibration_health``
   — corr_fast heartbeats on at least ``min_healthy_chgroups`` of the
   16 chgroups (a dead corr node is a supported degraded mode: the
   shot is scoped to the live ones), search-compute heartbeats
   on all 8 halves, ``c1_metering_active`` clear);
2. picks a random DM from ``dm_choices`` and a random target SNR in
   ``[target_snr_min, target_snr_max]`` (``target_snr_distribution``:
   uniform, or euclidean = N(>S) ~ S^-1.5, the sky's fluence
   distribution, so completeness is measured with real-sky weights
   down to below the trigger floor) — deliberately below the
   dashboard's ``IMAGER_SAFE_OBSERVED_SNR`` (30σ predicted) brightness
   guard, which this service never overrides (``allow_bright`` is
   intentionally not plumbed);
3. refreshes the DM bucket's K calibration first when it is older than
   ``k_max_age_s``, missing, or was measured at a pointing declination
   more than ``k_dec_tol_deg`` away from the current one (the K store
   itself carries no dec provenance — the bot records the dec it
   observed at calibration time in its own state file);
4. fires the injection through the dashboard's ``POST /control/inject``
   (so the K lookup, payload validation, and the fp16-imager brightness
   guard are shared with operator-fired injections), posts a plain-text
   "injection sent" Slack message with the full parameter set, and
   threads a "recovered / NOT recovered" reply once the C2 matcher's
   ``/mon/dsart/inject/matches/<inj_id>`` doc and the archived event
   settle;
5. appends one JSON line per attempt to ``results_path`` and, once a
   day at ``summary_hour_utc``, posts the daily injection check
   (:mod:`dsart.inject.daily_summary`: verdict, every miss classified as
   expected or needs-a-look, a 7-day comparison, calibration warnings)
   followed by the publication-style summary figures as top-level
   messages in the same channel — the only images this service ever
   uploads.

Loss-stage attribution (see ``Outcome``):

* ``missed_search_or_c1`` — the C2 matcher never published a match doc:
  the search nodes never emitted a coincident C1 row (or C1->C2 transport
  failed).
* ``missed_c2`` — a match doc exists (C1 rows arrived and matched) but
  no archived event referenced the ``inj_id`` within the recovery
  window: the coincidencer matched members but never fired/archived an
  event.
* ``missed_c3`` — an archived, injection-tagged event exists but C3
  decided something other than KEEP. ``cube_veto.decide`` always KEEPs
  known injections, so this should never fire; it is logged loudly as
  an anomaly (it means the injection marker failed to propagate).

Everything is best-effort: a failure in any one cycle (Slack down,
dashboard restarting, etcd hiccup) is recorded and never aborts the
loop. The service never writes to etcd and never touches
``/dataz/dsa110/candidates`` — its only writes are its own JSONL/state/
PNG files and HTTP POSTs to the dashboard, which owns the etcd side.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import signal
import statistics
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from dsart.inject import daily_summary
from dsart.services.slack_notify import SlackNotifier, SlackNotifyConfig

LOG = logging.getLogger("dsart.inject.bot")

# ---------------------------------------------------------------------------
# Constants mirrored from the dashboard's inject_calibration module.
# tools/dashboard/dsa_monitor is not an importable package from the
# service env, so the handful of values the bot needs are pinned
# here; ``tests/test_inject_bot.py`` cross-checks them against the
# dashboard source so drift is caught in CI, same pattern the matcher
# uses for ACTIVE_INJECT_PREFIX.
# ---------------------------------------------------------------------------

#: C2 matcher's per-injection match doc (inject_match.MATCH_EVENT_PREFIX).
MATCH_EVENT_PREFIX = "/mon/dsart/inject/matches/"
#: etcd prefix of the per-bucket K entries (mirrors
#: tools/dashboard/dsa_monitor/inject_calibration.py). The bot writes
#: here only from the recal guard, to restore a known-good entry after
#: rejecting an anomalous probe.
SNR_CALIBRATION_PREFIX = "/cnf/inject/snr_calibration/"
#: inj_id prefixes whose archived events the janitor may prune: the
#: bot's own shots and the dashboard's calibration probes. Anything
#: else (e.g. campaign injections like campcal_*) is never touched.
OWNED_INJ_ID_PREFIXES = ("inj_", "cal_probe_")

#: DM bucket granularity of the K store (inject_calibration.DM_BUCKET_PC_CC).
DM_BUCKET_PC_CC = 50.0

#: Reference probe width (inject_calibration.DEFAULT_CALIBRATION_WIDTH,
#: NATIVE 32.768 us samples). Buckets at this width keep the bare
#: ``dmNNNN`` key, so the pre-existing store needs no migration.
CALIBRATION_WIDTH_SAMPLES = 4

#: Separator for per-width bucket keys (mirror of
#: inject_calibration.WIDTH_BUCKET_INFIX). NOT ``_w`` — that is the
#: legacy infix whose entries dashboard lookup ignores.
WIDTH_BUCKET_INFIX = "@w"

#: Native samples per search sample at the production op-point:
#: 1048.576 us / 32.768 us. An injection's ``width_samples`` is in
#: NATIVE samples while a C1 row's is the detector boxcar index in
#: SEARCH samples (online.InjectionConfig's CROSS-READING HAZARD note).
NATIVE_PER_SEARCH_SAMPLE = 32

#: C1->C2 width cap (configs/dsart_search_rt.yaml
#: ``c1.max_c1c2_width_samples``, SEARCH samples): candidates wider
#: than this are dropped before transmission to C2, so the bot refuses
#: such widths -- see the escape caveat below.
MAX_C1C2_WIDTH_SEARCH_SAMPLES = 16

#: Brightness escape on that cap (``c1.max_c1c2_width_snr_escape``,
#: added 2026-09-22). Mirrored here the same way the cap is.
#:
#: The cap is no longer absolute: a candidate WIDER than the cap is
#: shipped anyway if its SNR reaches this. So "wider than the cap" is
#: no longer a guaranteed miss -- it is a guaranteed miss only BELOW
#: this threshold.
#:
#: The bot still refuses wide widths, because most of its target-S/N
#: window sits below 20 (14-25 Euclidean since 2026-12-14: 29% of draws
#: clear 20): a wide injection would be recovered or missed depending on
#: where in the window the draw landed, which is useless as a health
#: signal and would trip miss_alert_streak.
#: Consequence worth knowing: NOTHING currently exercises the escape on
#: sky. Validating it needs a wide width AND target_snr_min raised above
#: this value, which is an injection-campaign decision (each new (DM,
#: width) pair carries its own measured K, so it is not free).
#: Keep in step with the deployed yaml.
C1C2_WIDTH_SNR_ESCAPE = 20.0

#: Default injected widths, NATIVE samples. 32 x {1,2,4,8,16} spans the
#: shippable detector boxcar octaves (1..16 search samples = 1.05..16.8
#: ms), and 4 is retained as the historical reference width so its
#: bucket and its long K history stay live.
#:
#: K IS WIDTH-DEPENDENT, so every width carries its OWN measured K
#: (see inject_calibration.bucket_key): a w=1 probe at the
#: model-equivalent fluence measured K ~ 977 against 2890 at w=4, a
#: factor ~3 where the sqrt(width) model predicts equality. Nothing is
#: extrapolated across widths.
DEFAULT_WIDTH_CHOICES: Tuple[int, ...] = (4, 32, 64, 128, 256, 512)

#: Search halves the health gate checks (sid, gpu_half) — mirrors
#: inject_calibration.precheck_calibration_health's default.
SEARCH_HALVES: Tuple[Tuple[int, int], ...] = (
    (1, 0), (1, 1), (2, 0), (2, 1), (9, 0), (9, 1), (13, 0), (13, 1),
)

#: Recal guard: a probe whose K lies within this fraction of the K the guard
#: rejected last time confirms it (probe-to-probe scatter is ~20 %).
K_RECAL_CONFIRM_TOL = 0.25

#: Injected S/N from which C1 detection is reliable: 95% of shots at or
#: above it are seen by the search (operator value 2026-12-14). In the daily
#: summary a shot never seen by C1 below it is an expected miss, above it
#: one to look at (config ``inject_bot.c1_reliable_snr``).
C1_RELIABLE_SNR = 12.3

#: Heartbeat staleness bounds (inject_calibration.DEFAULT_CORR_FAST_MAX_AGE_S
#: / DEFAULT_SEARCH_MAX_AGE_S).
CORR_FAST_MAX_AGE_S = 30.0
SEARCH_MAX_AGE_S = 30.0

#: Every chgroup the fleet nominally provides (value == chgroup index;
#: chgroup g lives on corr node CORR_CN_IDS[g], so chgroup 0 == cn 3).
ALL_CHGROUPS: Tuple[int, ...] = tuple(range(16))

#: Dashboard hard limit is INJECT_LM_MAX_RAD = 0.0279; beyond ~0.02 the
#: primary beam attenuates and FFT aliasing risk grows (see the
#: /control/inject docstring), so the bot default stays inside it.
DEFAULT_LM_MAX_RAD = 0.02

#: gridkern R6/R8 annulus shots: (l, m) uniform over the disc of radius
#: ``annulus_lm_max_rad`` with max(|l|, |m|) beyond the imaged half-FoV
#: (``annulus_lm_min_rad``), fired with the dashboard's ``annulus`` flag
#: (per-axis bound INJECT_LM_MAX_ANNULUS_RAD = 0.052). Off by default:
#: only useful once the node emits annulus candidates to C1 (``emit``);
#: in ``shadow`` mode such a shot can only read as a miss in C2.
DEFAULT_ANNULUS_LM_MIN_RAD = 0.0279
DEFAULT_ANNULUS_LM_MAX_RAD = 0.045


def bucket_key(
    dm_pc_cm3: float,
    width_samples: int = CALIBRATION_WIDTH_SAMPLES,
) -> str:
    """Mirror of ``inject_calibration.bucket_key``.

    ``dm{round/50*50:04d}`` at the reference width, else
    ``dm{...}@w{width:04d}``. Must stay byte-identical to the dashboard
    helper or the bot looks up buckets the probe never writes.
    """
    if not math.isfinite(dm_pc_cm3):
        raise ValueError(f"dm_pc_cm3={dm_pc_cm3} is not finite")
    dm_round = max(
        0, int(round(float(dm_pc_cm3) / DM_BUCKET_PC_CC) * int(DM_BUCKET_PC_CC)),
    )
    w = int(width_samples)
    if w < 1:
        raise ValueError(f"width_samples={width_samples} must be >= 1")
    if w == CALIBRATION_WIDTH_SAMPLES:
        return f"dm{dm_round:04d}"
    return f"dm{dm_round:04d}{WIDTH_BUCKET_INFIX}{w:04d}"


def search_samples(
    width_native: int, native_per_sample: int = NATIVE_PER_SEARCH_SAMPLE,
) -> float:
    """Detector boxcar width (SEARCH samples) an injection of
    ``width_native`` NATIVE samples lands in, to first order. x2: the
    op-point's native samples per external sample (32 at 1x, 16 at 2x)."""
    return float(width_native) / float(native_per_sample)


def _parse_width_choices(
    d: Mapping[str, Any],
    *,
    native_per_sample: int = NATIVE_PER_SEARCH_SAMPLE,
    cap_search_samples: int = MAX_C1C2_WIDTH_SEARCH_SAMPLES,
) -> Tuple[int, ...]:
    """Validated injected widths in NATIVE samples.

    Back-compat: a config carrying only the scalar ``width_samples``
    and no ``width_choices`` keeps the old single-width behaviour.

    Widths implying a detector boxcar wider than
    :data:`MAX_C1C2_WIDTH_SEARCH_SAMPLES` are DROPPED with a warning.
    Since 2026-09-22 that cap has a brightness escape
    (:data:`C1C2_WIDTH_SNR_ESCAPE`), so such a width is only a
    guaranteed miss BELOW that SNR -- and the bot's target window
    straddles it, which would make recovery a coin flip rather than a
    health signal. They stay dropped for that reason, not because C2
    can never see them.
    """
    raw = d.get("width_choices")
    if raw is None:
        if "width_samples" in d:
            return (int(d["width_samples"]),)
        return DEFAULT_WIDTH_CHOICES
    out: List[int] = []
    for x in raw:
        w = int(x)
        if w < 1:
            raise ValueError(f"width_choices entry {x!r} must be >= 1")
        if search_samples(w, native_per_sample) > cap_search_samples:
            LOG.warning(
                "inject_bot: dropping width_choices entry %d native "
                "(~%.0f search samples): above the C1->C2 cap of %d. "
                "C2 would only see it if it landed at SNR >= %.1f (the "
                "brightness escape), and the target window is %s, so "
                "recovery would be a coin flip rather than a health "
                "signal",
                w, search_samples(w, native_per_sample), cap_search_samples,
                C1C2_WIDTH_SNR_ESCAPE, "{}-{}".format(
                    d.get("target_snr_min", 15.0),
                    d.get("target_snr_max", 25.0)))
            continue
        out.append(w)
    if not out:
        raise ValueError(
            "width_choices left empty after applying the C1->C2 width cap "
            f"of {cap_search_samples} search samples "
            f"({cap_search_samples * native_per_sample} native)")
    return tuple(sorted(set(out)))


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InjectBotConfig:
    enabled: bool = False
    #: Slack channel + token plumbing (SlackNotifyConfig subset).
    channel: str = ""
    token_file: str = ""
    token_env: str = "SLACK_TOKEN_DSA"
    slack_timeout_s: float = 10.0

    dashboard_base_url: str = "http://localhost:5778"
    #: HTTP timeout for dashboard POSTs. /control/inject_calibrate
    #: blocks through arm + a 30 s match poll, so this must comfortably
    #: exceed calibrate_poll_timeout_s.
    http_timeout_s: float = 180.0

    interval_s: float = 3600.0
    jitter_s: float = 300.0

    dm_choices: Tuple[float, ...] = (500.0, 1000.0, 1500.0, 2000.0)
    target_snr_min: float = 15.0
    target_snr_max: float = 25.0
    #: "uniform" over [min, max], or "euclidean": N(>S) proportional to
    #: S^-1.5 (Euclidean fluence counts; S/N is proportional to fluence
    #: at fixed width), truncated to [min, max]. 2026-12-04 (user):
    #: euclidean from 8.5 sigma; 2026-12-14 (user): from 14 (2x yaml).
    target_snr_distribution: str = "uniform"
    #: A miss whose target S/N is below this says nothing about pipeline
    #: health (it is a completeness measurement): it neither extends nor
    #: resets the miss streak and is not K-doctor evidence. 0 = all
    #: misses count (the pre-2026-12-04 behaviour).
    miss_streak_snr_min: float = 0.0
    #: Injected widths, NATIVE samples, cycled round-robin against
    #: dm_choices so every (DM, width) bucket gets even coverage.
    width_choices: Tuple[int, ...] = DEFAULT_WIDTH_CHOICES
    #: Retained for back-compat: a config that sets only the scalar
    #: ``width_samples`` (and no ``width_choices``) keeps the old
    #: single-width behaviour exactly.
    width_samples: int = CALIBRATION_WIDTH_SAMPLES
    profile: str = "gaussian"
    lm_max_rad: float = DEFAULT_LM_MAX_RAD
    #: Fraction of shots placed in the annulus (0 = never; see
    #: DEFAULT_ANNULUS_LM_MIN_RAD).
    annulus_frac: float = 0.0
    annulus_lm_min_rad: float = DEFAULT_ANNULUS_LM_MIN_RAD
    annulus_lm_max_rad: float = DEFAULT_ANNULUS_LM_MAX_RAD

    #: 3 days, raised from 1 day when multi-width injection landed.
    #: With len(dm_choices) x len(width_choices) = 24 buckets and ~24
    #: cycles/day, a bucket is revisited about once a day, so a 24 h
    #: age limit forced a recalibration probe on essentially every
    #: cycle (doubling injection traffic and leaving no clean shots).
    #: The physically meaningful invalidators — a new pointing dec and
    #: newly applied beamformer weights — still fire immediately.
    k_max_age_s: float = 259200.0
    k_dec_tol_deg: float = 0.5
    #: Reject a recalibration whose K moved by more than this factor in
    #: either direction. A railed probe (fp16 detector saturation, e.g.
    #: 226 sigma from a ~27 sigma prediction) or an RFI-storm noise
    #: collapse bakes an absurd K that silently blinds the bucket for a
    #: day (2026-08-09 and 2026-08-11 dm2000 incidents). 0 disables.
    k_recal_max_change_factor: float = 3.0
    calibrate_poll_timeout_s: float = 30.0
    #: Wait after a K-calibration probe before firing the shot. The
    #: probe fires a real C2 trigger whose class holdoff (30 s,
    #: configs/c2_trigger_criteria.yaml) suppresses the next event —
    #: on first start the shot followed the probe by 6 s and was
    #: demoted to log_only (a false missed_c2). 90 s also clears the
    #: probe's sigma_k EMA self-inflation (see the dashboard ladder's
    #: 60 s step delay).
    post_calibration_settle_s: float = 90.0
    #: Beamformer-weights provenance: a K measured before the currently
    #: applied weights is stale regardless of age (new weights change
    #: the fluence -> SNR gain; 2026-08-09 update shifted buckets by
    #: 5-25%). Newest file mtime in this directory is compared against
    #: last_calibrated_at_unix. Empty string disables the check.
    weights_applied_dir: str = (
        "/dataz/dsa110/operations/beamformer_weights/applied"
    )

    recovery_timeout_s: float = 720.0
    recovery_poll_s: float = 10.0

    summary_hour_utc: int = 16
    #: Daily summary inputs read from the rest of the same config file
    #: (``from_yaml``; an ``inject_bot`` key of the same name overrides):
    #: the C1 threshold (``c1.snr_min``), the C2 trigger-criteria yaml
    #: (``coinc.trigger_criteria_path``) and C2's hourly cluster CSVs
    #: (``coinc.csv_dir_c2``, read for the Galactic-DM-rule diagnosis).
    c1_snr_min: Optional[float] = None
    c2_trigger_criteria_path: str = ""
    c2_cluster_csv_dir: str = ""
    #: See C1_RELIABLE_SNR.
    c1_reliable_snr: float = C1_RELIABLE_SNR

    #: Daily janitor: after the summary posts, delete the ``cubes/``
    #: directory of the bot's OWN old injection events (Level3 tagged
    #: is_injection with every inj_id owned by the bot or a calibration
    #: probe). At ~24 shots/day x ~9 GB of cubes each, uncleaned
    #: injections alone eat ~250 GB/day of /dataz. JSON records, C3
    #: decisions, and plots are kept, so recovery statistics survive;
    #: only the bulk cube arrays go. Events younger than
    #: ``cleanup_min_age_s`` are kept for human inspection.
    cleanup_enabled: bool = True
    cleanup_min_age_s: float = 172800.0            # 2 days
    cleanup_max_per_run: int = 200

    results_path: str = (
        "/dataz/dsa110/operations/inject/inject_bot_results.jsonl"
    )
    state_path: str = "~/.dsa_monitor/inject_bot_state.json"
    summary_dir: str = "~/.dsa_monitor/inject_bot"
    candidates_root: str = "/dataz/dsa110/candidates"

    pointing_dec_etcd_key: str = "/mon/array/dec"
    #: Throttle for repeated "fleet unhealthy, skipping" Slack warnings.
    unhealthy_warn_interval_s: float = 21600.0
    #: Attention-message streak thresholds: N consecutive missed shots
    #: (a single miss can be threshold luck at the low end of the
    #: target range) / N consecutive not-searching cycles. One message
    #: per streak, re-armed when the condition clears.
    miss_alert_streak: int = 5
    unhealthy_alert_streak: int = 5
    #: Minimum chgroups with a fresh corr_fast heartbeat for a cycle to
    #: fire. Losing one corr node is a supported degraded mode
    #: (sensitivity drops by sqrt(15/16) ~ 3% and a chgroup-shaped hole
    #: appears in the band), so one dead node must not silently stop
    #: injection monitoring -- the shot is scoped to the live chgroups
    #: and the skip is reported. Below this the cycle skips entirely.
    min_healthy_chgroups: int = 15

    # -- x2 (D10; defaults = today) ------------------------------------
    #: Native samples per C1 width sample: 32 at 1x, 16 at 2x (from the
    #: active op-point when the service resolves one, SPEC §10).
    native_per_search_sample: int = NATIVE_PER_SEARCH_SAMPLE
    #: C1->C2 width cap in C1 samples (``c1.max_c1c2_width_samples`` of the
    #: same config file): 16 at 1x, 32 at 2x -- 512 native either way.
    max_c1c2_width_search_samples: int = MAX_C1C2_WIDTH_SEARCH_SAMPLES
    #: Search-health gate: "any" (today: any metering half blocks every
    #: shot) or "owner" (only the halves owning the shot's DM, from the
    #: tiered plan at ``plan_path``). 1x≠ flag; default "any".
    metering_gate: str = "any"
    plan_path: str = ""
    #: K family of the active op-point ("1x" | "2x"); a K entry tagged with
    #: another family is ignored (treated as missing -> recalibrate).
    k_family: str = ""

    @classmethod
    def from_dict(
        cls, d: Optional[Mapping[str, Any]], *,
        c1: Optional[Mapping[str, Any]] = None,
        native_per_search_sample: Optional[int] = None,
        k_family: str = "",
    ) -> "InjectBotConfig":
        d = d or {}
        c1 = c1 or {}
        native = int(native_per_search_sample or d.get(
            "native_per_search_sample", NATIVE_PER_SEARCH_SAMPLE))
        cap = int(c1.get("max_c1c2_width_samples",
                         MAX_C1C2_WIDTH_SEARCH_SAMPLES) or
                  MAX_C1C2_WIDTH_SEARCH_SAMPLES)
        dms = d.get("dm_choices", [500.0, 1000.0, 1500.0, 2000.0])
        snr_lo = float(d.get("target_snr_min", 15.0))
        snr_hi = float(d.get("target_snr_max", 25.0))
        if not snr_lo < snr_hi:
            # sample_target_snr would silently draw from [hi, lo].
            raise ValueError(
                f"inject_bot.target_snr_min ({snr_lo:g}) must be below "
                f"target_snr_max ({snr_hi:g})")
        return cls(
            enabled=bool(d.get("enabled", False)),
            channel=str(d.get("channel", "")),
            token_file=str(d.get("token_file", "")),
            token_env=str(d.get("token_env", "SLACK_TOKEN_DSA")),
            slack_timeout_s=float(d.get("slack_timeout_s", 10.0)),
            dashboard_base_url=str(
                d.get("dashboard_base_url", "http://localhost:5778")),
            http_timeout_s=float(d.get("http_timeout_s", 180.0)),
            interval_s=float(d.get("interval_s", 3600.0)),
            jitter_s=float(d.get("jitter_s", 300.0)),
            min_healthy_chgroups=int(
                d.get("min_healthy_chgroups", 15)),
            dm_choices=tuple(float(x) for x in dms),
            target_snr_min=snr_lo,
            target_snr_max=snr_hi,
            target_snr_distribution=_parse_snr_distribution(
                d.get("target_snr_distribution", "uniform")),
            miss_streak_snr_min=float(d.get("miss_streak_snr_min", 0.0)),
            width_samples=int(
                d.get("width_samples", CALIBRATION_WIDTH_SAMPLES)),
            width_choices=_parse_width_choices(
                d, native_per_sample=native, cap_search_samples=cap),
            native_per_search_sample=native,
            max_c1c2_width_search_samples=cap,
            metering_gate=str(d.get("metering_gate", "any")),
            plan_path=str(d.get("plan_path", "") or ""),
            k_family=str(k_family or ""),
            profile=str(d.get("profile", "gaussian")),
            lm_max_rad=float(d.get("lm_max_rad", DEFAULT_LM_MAX_RAD)),
            annulus_frac=float(d.get("annulus_frac", 0.0) or 0.0),
            annulus_lm_min_rad=float(d.get("annulus_lm_min_rad",
                                           DEFAULT_ANNULUS_LM_MIN_RAD)),
            annulus_lm_max_rad=float(d.get("annulus_lm_max_rad",
                                           DEFAULT_ANNULUS_LM_MAX_RAD)),
            k_max_age_s=float(d.get("k_max_age_s", 86400.0)),
            k_dec_tol_deg=float(d.get("k_dec_tol_deg", 0.5)),
            k_recal_max_change_factor=float(
                d.get("k_recal_max_change_factor", 3.0)),
            calibrate_poll_timeout_s=float(
                d.get("calibrate_poll_timeout_s", 30.0)),
            post_calibration_settle_s=float(
                d.get("post_calibration_settle_s", 90.0)),
            weights_applied_dir=str(d.get(
                "weights_applied_dir",
                "/dataz/dsa110/operations/beamformer_weights/applied")),
            recovery_timeout_s=float(d.get("recovery_timeout_s", 720.0)),
            recovery_poll_s=float(d.get("recovery_poll_s", 10.0)),
            summary_hour_utc=int(d.get("summary_hour_utc", 16)),
            c1_snr_min=_as_float(d.get("c1_snr_min")),
            c2_trigger_criteria_path=str(
                d.get("c2_trigger_criteria_path") or ""),
            c2_cluster_csv_dir=str(d.get("c2_cluster_csv_dir") or ""),
            c1_reliable_snr=float(
                d.get("c1_reliable_snr", C1_RELIABLE_SNR)),
            cleanup_enabled=bool(d.get("cleanup_enabled", True)),
            cleanup_min_age_s=float(d.get("cleanup_min_age_s", 172800.0)),
            cleanup_max_per_run=int(d.get("cleanup_max_per_run", 200)),
            results_path=str(d.get(
                "results_path",
                "/dataz/dsa110/operations/inject/inject_bot_results.jsonl")),
            state_path=str(d.get(
                "state_path", "~/.dsa_monitor/inject_bot_state.json")),
            summary_dir=str(d.get(
                "summary_dir", "~/.dsa_monitor/inject_bot")),
            candidates_root=str(d.get(
                "candidates_root", "/dataz/dsa110/candidates")),
            pointing_dec_etcd_key=str(d.get(
                "pointing_dec_etcd_key", "/mon/array/dec")),
            unhealthy_warn_interval_s=float(
                d.get("unhealthy_warn_interval_s", 21600.0)),
            miss_alert_streak=int(d.get("miss_alert_streak", 5)),
            unhealthy_alert_streak=int(
                d.get("unhealthy_alert_streak", 5)),
        )

    @classmethod
    def from_yaml(cls, path: Path, *, active: Any = None) -> "InjectBotConfig":
        """``active`` (x2): the resolved ``ActiveOpPoint``; its op-point sets
        the native-per-sample factor and the K family, and the width cap is
        read from the same file's ``c1`` block. None = today's constants."""
        with Path(path).open("r", encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}
        bot = dict(doc.get("inject_bot") or {})
        # The daily summary quotes the live C1 / C2 settings of this file.
        c1_block = doc.get("c1") or {}
        coinc = doc.get("coinc") or {}
        bot.setdefault("c1_snr_min", c1_block.get("snr_min"))
        bot.setdefault("c2_trigger_criteria_path",
                       coinc.get("trigger_criteria_path"))
        bot.setdefault("c2_cluster_csv_dir", coinc.get("csv_dir_c2"))
        if active is None:
            return cls.from_dict(bot)
        from dsart.x2.opoint_runtime import k_family_of
        if not bot.get("plan_path") and getattr(active, "plan_path", None):
            bot["plan_path"] = active.plan_path
        return cls.from_dict(
            bot, c1=doc.get("c1") or {},
            native_per_search_sample=int(active.opoint.t_ext_native),
            k_family=k_family_of(active.selection),
        )


# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------


SNR_DISTRIBUTIONS = ("uniform", "euclidean")


def _parse_snr_distribution(value: Any) -> str:
    v = str(value or "uniform").strip().lower()
    if v not in SNR_DISTRIBUTIONS:
        raise ValueError(
            f"inject_bot.target_snr_distribution={value!r}: "
            f"expected one of {SNR_DISTRIBUTIONS}")
    return v


def sample_annulus_lm(rng: random.Random, lm_min: float, lm_max: float,
                      max_tries: int = 10000) -> Tuple[float, float]:
    """``(l, m)`` uniform over the disc ``l^2 + m^2 <= lm_max^2`` with
    ``max(|l|, |m|) > lm_min`` (outside the imaged box; gridkern R6)."""
    if not 0.0 <= lm_min < lm_max:
        raise ValueError(f"annulus lm range ({lm_min}, {lm_max}) is empty")
    for _ in range(int(max_tries)):
        l = rng.uniform(-lm_max, lm_max)
        m = rng.uniform(-lm_max, lm_max)
        if l * l + m * m <= lm_max * lm_max and max(abs(l), abs(m)) > lm_min:
            return l, m
    raise ValueError(f"annulus lm range ({lm_min}, {lm_max}): no draw in {max_tries}")


def sample_target_snr(rng: random.Random, lo: float, hi: float,
                      distribution: str = "uniform") -> float:
    """One target S/N in [lo, hi].

    ``euclidean``: N(>S) proportional to S^-1.5 (Euclidean fluence counts;
    at fixed width S/N is proportional to fluence), truncated to
    [lo, hi] by inverse-CDF: with a = (hi/lo)^-1.5 and v uniform in
    (a, 1], S = lo * v^(-2/3). From lo = 14 to hi = 25 (the 2x config
    since 2026-12-14) half the draws are below 17.6 and 29% above 20.
    Needs lo < hi for a real range (``InjectBotConfig.from_dict``
    enforces it); lo >= hi falls back to ``rng.uniform``."""
    if distribution == "uniform" or hi <= lo:
        return rng.uniform(lo, hi)
    if distribution != "euclidean":
        raise ValueError(f"unknown target S/N distribution {distribution!r}")
    a = (hi / lo) ** -1.5
    v = a + (1.0 - a) * (1.0 - rng.random())        # (a, 1]
    return min(hi, max(lo, lo * v ** (-2.0 / 3.0)))


#: Target-S/N bins for the daily summary's completeness line.
_SNR_BIN_EDGES = (9.5, 11.0, 12.0, 15.0, 20.0)
_SNR_BIN_LABELS = ("<9.5", "9.5-11", "11-12", "12-15", "15-20", ">=20")


def _snr_bin(snr: float) -> str:
    for edge, label in zip(_SNR_BIN_EDGES, _SNR_BIN_LABELS):
        if snr < edge:
            return label
    return _SNR_BIN_LABELS[-1]


class Outcome:
    """String constants for the per-attempt ``outcome`` field."""
    RECOVERED = "recovered"
    MISSED_SEARCH_OR_C1 = "missed_search_or_c1"
    MISSED_C2 = "missed_c2"
    MISSED_C3 = "missed_c3"
    NOT_SEARCHING = "not_searching"
    GUARD_REJECTED = "guard_rejected"
    FIRE_FAILED = "fire_failed"

    MISSES = (MISSED_SEARCH_OR_C1, MISSED_C2, MISSED_C3)
    ALL = (
        RECOVERED, MISSED_SEARCH_OR_C1, MISSED_C2, MISSED_C3,
        NOT_SEARCHING, GUARD_REJECTED, FIRE_FAILED,
    )


_MISS_EXPLANATIONS = {
    Outcome.MISSED_SEARCH_OR_C1: (
        "lost at search/C1: the C2 matcher never saw a coincident "
        "candidate from any search half"
    ),
    Outcome.MISSED_C2: (
        "lost at C2: matcher saw candidate rows but the coincidencer "
        "never archived an event"
    ),
    Outcome.MISSED_C3: (
        "ANOMALY at C3: event archived and injection-tagged but C3 did "
        "not KEEP it (injections are always kept - marker propagation "
        "failure, investigate)"
    ),
}


# ---------------------------------------------------------------------------
# bot
# ---------------------------------------------------------------------------


class InjectBot:
    """One instance == one poll loop. All collaborators injectable for
    tests: ``store`` needs ``get_dict(key)``; ``http_post_form`` /
    ``http_get`` mimic the two ``requests`` calls; ``notifier`` needs
    ``post_text`` / ``post_file``."""

    def __init__(
        self,
        config: InjectBotConfig,
        *,
        store: Optional[Any] = None,
        notifier: Optional[Any] = None,
        http_post_form: Optional[Callable[..., Tuple[int, Dict[str, Any]]]] = None,
        http_get: Optional[Callable[..., Tuple[int, Dict[str, Any]]]] = None,
        rng: Optional[random.Random] = None,
        time_fn: Callable[[], float] = time.time,
        c2_trigger_reader: Optional[
            Callable[[float, float], List[Tuple[float, str]]]] = None,
        c2_discard_reader: Optional[
            Callable[[float, float], List[Tuple[float, str, str]]]] = None,
        c2_suppression_reader: Optional[
            Callable[[float, float],
                     List[Tuple[float, str, Optional[float]]]]] = None,
        c2_cluster_reader: Optional[
            Callable[[float, float], List[Dict[str, str]]]] = None,
    ) -> None:
        self._cfg = config
        self._store = store
        self._c2_trigger_reader = c2_trigger_reader or self._read_c2_triggers
        self._c2_discard_reader = c2_discard_reader or self._read_c2_discards
        self._c2_suppression_reader = (
            c2_suppression_reader or self._read_c2_suppressions)
        self._c2_cluster_reader = (
            c2_cluster_reader or self._read_c2_cluster_rows)
        self._notifier = notifier or SlackNotifier(SlackNotifyConfig(
            enabled=bool(config.enabled and config.channel),
            channel=config.channel,
            token_file=config.token_file,
            token_env=config.token_env,
            timeout_s=config.slack_timeout_s,
        ))
        self._http_post_form = http_post_form or self._requests_post_form
        self._http_get = http_get or self._requests_get
        self._rng = rng or random.Random()
        self._time = time_fn
        self._state: Dict[str, Any] = {}
        self._state_loaded = False

    # ----- plumbing --------------------------------------------------------

    def _get_store(self) -> Any:
        if self._store is None:
            from dsautils.dsa_store import DsaStore  # heavy; deferred
            self._store = DsaStore()
        return self._store

    def _requests_post_form(
        self, url: str, fields: Mapping[str, Any],
    ) -> Tuple[int, Dict[str, Any]]:
        import requests
        r = requests.post(
            url, data={k: str(v) for k, v in fields.items()},
            timeout=self._cfg.http_timeout_s,
        )
        try:
            doc = r.json()
        except ValueError:
            doc = {"ok": False, "error": f"non-json response ({r.status_code})"}
        return r.status_code, doc

    def _requests_get(self, url: str) -> Tuple[int, Dict[str, Any]]:
        import requests
        r = requests.get(url, timeout=self._cfg.http_timeout_s)
        try:
            doc = r.json()
        except ValueError:
            doc = {"ok": False, "error": f"non-json response ({r.status_code})"}
        return r.status_code, doc

    def _get_dict(self, key: str) -> Optional[Mapping[str, Any]]:
        try:
            raw = self._get_store().get_dict(key)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("etcd get_dict(%s) failed: %s", key, exc)
            return None
        return raw if isinstance(raw, Mapping) else None

    # ----- persistent state (last-calibration dec, throttles, summary) ----

    def _load_state(self) -> Dict[str, Any]:
        if not self._state_loaded:
            p = Path(self._cfg.state_path).expanduser()
            try:
                self._state = json.loads(p.read_text())
            except (OSError, ValueError):
                self._state = {}
            self._state_loaded = True
        return self._state

    def _save_state(self) -> None:
        p = Path(self._cfg.state_path).expanduser()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(p.suffix + ".tmp")
            tmp.write_text(json.dumps(self._state, indent=1, sort_keys=True))
            tmp.replace(p)
        except OSError as exc:
            LOG.warning("state save to %s failed: %s", p, exc)

    # ----- health gate -----------------------------------------------------

    def _owner_halves(self, dm: Optional[float]) -> Optional[set]:
        """(sid, g) halves owning ``dm`` in the tiered plan, or None (no
        plan / v2 plan / no DM) -> the gate falls back to "any"."""
        if dm is None or not self._cfg.plan_path:
            return None
        plan = getattr(self, "_plan_cache", None)
        if plan is None:
            try:
                from dsart.x2.plan import load_any_plan
                plan = load_any_plan(self._cfg.plan_path)
            except Exception as exc:  # noqa: BLE001
                LOG.warning("owner gate: cannot load plan %s: %s",
                            self._cfg.plan_path, exc)
                return None
            self._plan_cache = plan
        owner = getattr(plan, "owner_half", None)
        fine = getattr(plan, "fine_dm", None)
        f2c = getattr(plan, "fine_to_coarse", None)
        if owner is None or fine is None or f2c is None:
            return None
        import numpy as np
        f = int(np.argmin(np.abs(np.asarray(fine) - float(dm))))
        h = int(owner[int(f2c[f])])
        sid = (1, 2, 9, 13)[h // 2]
        return {(sid, h % 2)}

    def check_health(
        self, dm: Optional[float] = None,
    ) -> Tuple[bool, str, Tuple[int, ...]]:
        """Mirror of the dashboard's ``precheck_calibration_health``
        (read-only etcd; see the constants block for provenance).

        Returns ``(ok, reason, live_chgroups)``. Running one corr node
        short is a supported degraded mode, so instead of refusing on any
        stale chgroup we hand back the chgroups that *are* live and let
        the caller scope the shot to them. Only dropping below
        ``min_healthy_chgroups`` fails the gate. ``live_chgroups`` is
        always returned so the caller can report what it skipped.
        """
        now = self._time()
        # C2 is muted (elevation calibration slewing the dishes): an
        # injection now would be scored as a miss.
        mute = self._get_dict("/cmd/c2/mute") or {}
        try:
            if float(mute.get("until_unix", 0.0)) > now:
                return False, f"c2_muted: {mute.get('reason') or 'muted'}", ()
        except (TypeError, ValueError):
            pass
        live: List[int] = []
        stale: List[int] = []
        for cg in ALL_CHGROUPS:
            state = self._get_dict(f"/mon/corr_rt/{cg}/corr_fast")
            ts = (state or {}).get("ts_wall_unix")
            if (
                isinstance(ts, (int, float))
                and now - float(ts) <= CORR_FAST_MAX_AGE_S
            ):
                live.append(cg)
            else:
                stale.append(cg)
        stale_str = ",".join(str(c) for c in stale)
        min_live = int(self._cfg.min_healthy_chgroups)
        if len(live) < min_live:
            return False, (
                f"corr_fast_stale: chgroups={stale_str} "
                f"({len(live)}/{len(ALL_CHGROUPS)} live < {min_live})"
            ), tuple(live)
        sick: List[str] = []
        # x2 (flag): only the owner halves' metering blocks the shot.
        owners = (self._owner_halves(dm)
                  if self._cfg.metering_gate == "owner" else None)
        for sid, g in SEARCH_HALVES:
            state = self._get_dict(f"/mon/search_rt/{sid}/compute/{g}")
            ts = (state or {}).get("ts_wall_unix")
            if not (
                isinstance(ts, (int, float))
                and now - float(ts) <= SEARCH_MAX_AGE_S
            ):
                sick.append(f"s{sid}g{g}")
                continue
            if int((state or {}).get("c1_metering_active") or 0):
                if owners is None or (sid, g) in owners:
                    sick.append(f"s{sid}g{g}")
        if sick:
            return (
                False,
                "search_unhealthy: halves=" + ",".join(sick),
                tuple(live),
            )
        if stale:
            return True, (
                f"ok (degraded: skipping chgroups={stale_str})"
            ), tuple(live)
        return True, "ok", tuple(live)

    def read_pointing_dec(self) -> Optional[float]:
        """Live pointing dec (deg); mirrors coincidencer._read_pointing_dec."""
        doc = self._get_dict(self._cfg.pointing_dec_etcd_key)
        try:
            dec = float((doc or {})["dec_deg"])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(dec) or not -90.0 <= dec <= 90.0:
            return None
        return dec

    # ----- K freshness -----------------------------------------------------

    def _get_calibration_entry(
        self, dm: float,
        width_samples: int = CALIBRATION_WIDTH_SAMPLES,
    ) -> Optional[Dict[str, Any]]:
        url = f"{self._cfg.dashboard_base_url}/control/inject_calibrations"
        status, doc = self._http_get(url)
        if status != 200 or not doc.get("ok"):
            LOG.warning("inject_calibrations GET failed: %s %s", status, doc)
            return None
        want = bucket_key(dm, width_samples)
        for entry in doc.get("entries") or []:
            if entry.get("bucket") == want:
                fam = str(entry.get("k_family") or "")
                if fam and self._cfg.k_family and fam != self._cfg.k_family:
                    # x2: K measured at the other time resolution (a park
                    # that did not happen) -- never use it; recalibrate.
                    LOG.warning(
                        "K %s is tagged k_family=%s but this bot runs %s; "
                        "treating it as missing", want, fam,
                        self._cfg.k_family)
                    return None
                return dict(entry)
        return None

    def _weights_mtime(self) -> Optional[float]:
        """Newest file mtime in the applied beamformer-weights dir, or
        None when the directory is unset, missing, or empty. Best-effort:
        a filesystem hiccup must never block an injection cycle."""
        path = self._cfg.weights_applied_dir
        if not path:
            return None
        try:
            mtimes = [
                e.stat().st_mtime for e in os.scandir(path) if e.is_file()
            ]
            return max(mtimes) if mtimes else None
        except OSError:
            return None

    def ensure_k_fresh(
        self, dm: float,
        live_chgroups: Optional[Tuple[int, ...]] = None,
        width_samples: Optional[int] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Recalibrate the ``(DM, width)`` bucket when K is missing,
        stale, or was measured at a different pointing dec. Returns
        ``(usable, info)``; ``usable`` False means the bucket still has
        no valid K (the cycle is then recorded as fire_failed).

        The probe fires at ``width_samples`` and writes only that
        width's bucket, so calibrating a wide width can never overwrite
        the reference-width K — which matters because K is
        width-dependent by a factor ~3 (see :func:`bucket_key`)."""
        cfg = self._cfg
        width = int(
            cfg.width_samples if width_samples is None else width_samples)
        bucket = bucket_key(dm, width)
        info: Dict[str, Any] = {
            "bucket": bucket, "recalibrated": False,
            "width_samples": width,
        }
        entry = self._get_calibration_entry(dm, width)
        now = self._time()
        dec_now = self.read_pointing_dec()
        info["pointing_dec_deg"] = dec_now

        cal_decs = self._load_state().setdefault("k_calibration_dec", {})
        reasons: List[str] = []
        if entry is None or not (float(entry.get("K") or 0) > 0):
            reasons.append("no_k")
        else:
            age = now - float(entry.get("last_calibrated_at_unix") or 0)
            info["k_age_s"] = age
            if age > cfg.k_max_age_s:
                reasons.append(f"stale({age / 3600.0:.1f}h)")
            cal_dec = cal_decs.get(bucket)
            if (
                dec_now is not None and cal_dec is not None
                and abs(float(cal_dec) - dec_now) > cfg.k_dec_tol_deg
            ):
                reasons.append(
                    f"dec_changed({float(cal_dec):.2f}->{dec_now:.2f})")
            weights_mtime = self._weights_mtime()
            if (
                weights_mtime is not None
                and float(entry.get("last_calibrated_at_unix") or 0)
                < weights_mtime
            ):
                reasons.append("weights_newer_than_k")

        if reasons:
            prev_entry = dict(entry) if entry is not None else None
            prev_k = float((entry or {}).get("K") or 0)
            info["recal_reasons"] = reasons
            LOG.info("K recal for %s: %s", bucket, ",".join(reasons))
            recal_fields: Dict[str, Any] = {
                "dm_pc_cm3": dm,
                "width_samples": width,
                "poll_timeout_s": cfg.calibrate_poll_timeout_s,
                "user": "inject_bot",
            }
            if (
                live_chgroups is not None
                and len(live_chgroups) < len(ALL_CHGROUPS)
            ):
                # The dashboard runs its OWN precheck over these; without
                # scoping it too, one dead chgroup fails the recal probe
                # and the cycle dies as fire_failed/no_k.
                recal_fields["chgroups"] = ",".join(
                    str(c) for c in live_chgroups)
            status, doc = self._http_post_form(
                f"{cfg.dashboard_base_url}/control/inject_calibrate",
                recal_fields,
            )
            info["recalibrated"] = bool(doc.get("ok"))
            info["recal_response_status"] = status
            if not doc.get("ok"):
                info["recal_error"] = doc.get(
                    "error") or doc.get("reason") or f"http {status}"
                LOG.warning("K recal for %s failed: %s", bucket, info)
            entry = self._get_calibration_entry(dm, width)
            new_k = float((entry or {}).get("K") or 0)
            factor = cfg.k_recal_max_change_factor
            # A jump that REPRODUCES the K this guard rejected last time is a
            # real change (or the previous K was the poisoned one), not a
            # one-off railed probe: accept it. Without this the guard anchors
            # on a bad K forever -- 2026-12-04 dm0500@w0064 kept K 178k and
            # rejected the correct 783k, so its science shots fired 2.7-4.1x
            # brighter than their target S/N.
            pending_k = float((prev_entry or {}).get("rejected_K") or 0)
            confirmed = (
                pending_k > 0 and new_k > 0
                and abs(new_k / pending_k - 1.0) <= K_RECAL_CONFIRM_TOL
            )
            if confirmed and info["recalibrated"]:
                LOG.warning(
                    "K recal for %s ACCEPTED on repeat: K %.0f -> %.0f "
                    "reproduces the previously rejected %.0f",
                    bucket, prev_k, new_k, pending_k)
                info["recal_confirmed_repeat"] = True
            if (
                info["recalibrated"] and factor > 0 and not confirmed
                and prev_entry is not None and prev_k > 0 and new_k > 0
                and (new_k > prev_k * factor or new_k < prev_k / factor)
            ):
                # A railed probe (detector saturation) or an RFI-storm
                # noise collapse bakes an absurd K; accepting it makes
                # every subsequent shot in the bucket invisibly faint
                # (or railed) until a human notices. Keep the previous
                # K, stamped now so the next cycle does not immediately
                # re-probe, and write it back over the poisoned entry.
                LOG.warning(
                    "K recal for %s REJECTED: K %.0f -> %.0f moved more "
                    "than x%.1f; restoring previous value",
                    bucket, prev_k, new_k, factor)
                restored = dict(prev_entry)
                restored["last_calibrated_at_unix"] = now
                restored["actor"] = "inject_bot_recal_guard"
                # remembered so a repeat probe that agrees can be accepted
                restored["rejected_K"] = new_k
                restored["rejected_at_unix"] = now
                try:
                    self._get_store().put_dict(
                        SNR_CALIBRATION_PREFIX + bucket, restored)
                except Exception as exc:  # noqa: BLE001 — keep cycle alive
                    LOG.warning("recal-guard restore write failed: %s", exc)
                info["recal_anomalous"] = True
                info["rejected_K"] = new_k
                entry = restored
            if info["recalibrated"] and dec_now is not None:
                cal_decs[bucket] = dec_now
                self._save_state()
        elif dec_now is not None and bucket not in cal_decs:
            # First sighting of an already-fresh bucket: adopt the
            # current dec as its provenance baseline.
            cal_decs[bucket] = dec_now
            self._save_state()

        if entry is None or not (float(entry.get("K") or 0) > 0):
            info["error"] = "no usable K after recalibration attempt"
            return False, info
        info["K"] = float(entry["K"])
        return True, info

    # ----- one injection cycle ---------------------------------------------

    def _dm_width_grid(self) -> Tuple[Tuple[float, int], ...]:
        """Every (DM, native width) pair the bot cycles through."""
        cfg = self._cfg
        return tuple(
            (float(dm), int(w))
            for dm in cfg.dm_choices
            for w in cfg.width_choices
        )

    def _pick_params(self) -> Dict[str, Any]:
        cfg = self._cfg
        r = self._rng
        # (DM, width) is ROUND-ROBIN, not random: with 24 pairs and ~24
        # shots/day, uniform sampling would leave a third of the grid
        # unvisited on any given day (and some pairs' K permanently
        # stale), which defeats the point of spanning the widths.
        grid = self._dm_width_grid()
        state = self._load_state()
        idx = int(state.get("dm_width_rr_index", 0)) % len(grid)
        dm, width = grid[idx]
        state["dm_width_rr_index"] = (idx + 1) % len(grid)
        self._save_state()
        # l, m uniform over the inner disc-ish box, both axes bounded
        # well inside the dashboard's 0.0279 rad limit -- or, for a
        # fraction ``annulus_frac`` of shots, in the annulus (R6/R8).
        out = {
            "dm_pc_cm3": dm,
            "target_snr": round(sample_target_snr(
                r, cfg.target_snr_min, cfg.target_snr_max,
                cfg.target_snr_distribution), 2),
            "l_rad": round(r.uniform(-cfg.lm_max_rad, cfg.lm_max_rad), 6),
            "m_rad": round(r.uniform(-cfg.lm_max_rad, cfg.lm_max_rad), 6),
            "width_samples": width,
            "width_search_samples": round(
                search_samples(width, cfg.native_per_search_sample), 3),
            "profile": cfg.profile,
        }
        if cfg.annulus_frac > 0.0 and r.random() < cfg.annulus_frac:
            l, m = sample_annulus_lm(r, cfg.annulus_lm_min_rad, cfg.annulus_lm_max_rad)
            out.update(l_rad=round(l, 6), m_rad=round(m, 6), annulus=True)
        return out

    def _make_inj_id(self, dm: float) -> str:
        """Short, readable, unique at one shot/hour:
        ``inj_070826_0315`` (UTC day-month-2-digit-year + hour-minute).
        DM and the rest of the parameters live in the Slack message /
        JSONL row, not the id."""
        del dm
        stamp = datetime.fromtimestamp(
            self._time(), timezone.utc).strftime("%d%m%y_%H%M")
        return f"inj_{stamp}"

    def run_cycle(self) -> Dict[str, Any]:
        """One full attempt. Returns the JSONL record (also appended to
        ``results_path``). Never raises."""
        try:
            record = self._run_cycle_inner()
        except Exception as exc:  # noqa: BLE001 — the loop must survive
            LOG.exception("bot cycle failed unexpectedly")
            record = {
                "ts_unix": self._time(),
                "outcome": Outcome.FIRE_FAILED,
                "error": f"{type(exc).__name__}: {exc}",
            }
        record.setdefault("ts_unix", self._time())
        record["ts_utc"] = datetime.fromtimestamp(
            record["ts_unix"], timezone.utc).isoformat()
        try:
            self._k_doctor(record)
        except Exception:  # noqa: BLE001 — self-repair must never kill a cycle
            LOG.exception("k doctor failed")
        self._append_result(record)
        try:
            self._update_streaks_and_escalate(record)
        except Exception:  # noqa: BLE001 — escalation must never kill a cycle
            LOG.exception("streak escalation failed")
        return record

    def _miss_counts(self, record: Mapping[str, Any]) -> bool:
        """Whether a miss is health evidence: its target S/N is at or
        above ``miss_streak_snr_min`` (an unknown target counts). An
        annulus (ring) shot never is: its target is the BOX S/N of its
        fluence and the ring reads ~0.71 x that (no primary beam applied),
        so most ring shots at the box floor miss the ring emit gate (12)
        by design -- they are completeness data, like faint shots, and
        must neither extend the miss streak nor wake the K doctor."""
        if record.get("annulus"):
            return False
        t = _as_float(record.get("target_snr"))
        return t is None or t >= self._cfg.miss_streak_snr_min

    def _k_doctor(self, record: Dict[str, Any]) -> None:
        """Per-bucket K self-repair, run after every resolved cycle.

        A recovered shot with a sane ratio proves the bucket's K:
        remember it (``k_last_good`` in the state file). A shot that
        vanishes entirely (missed_search_or_c1 on a healthy fleet) or
        recovers at an absurd ratio suggests the stored K went bad via
        some path the recal guard doesn't see (manual probe, another
        actor). If the live etcd K then disagrees with the last proven
        value by more than the guard factor, write the proven value
        back (actor ``inject_bot_k_doctor``) — the automated version of
        the manual restores of 2026-08-10/12. No probe is fired here:
        probing during the anomalous state is how K got poisoned in the
        first place."""
        cfg = self._cfg
        outcome = record.get("outcome")
        k_info = record.get("k_info") or {}
        bucket = k_info.get("bucket")
        dm = record.get("dm_pc_cm3")
        if not bucket or dm is None:
            return
        ratio = _as_float(record.get("snr_ratio"))
        good = self._load_state().setdefault("k_last_good", {})
        factor = cfg.k_recal_max_change_factor
        if outcome == Outcome.RECOVERED and ratio and 0.5 <= ratio <= 2.0:
            k_used = _as_float(k_info.get("K"))
            if k_used and good.get(bucket) != k_used:
                good[bucket] = k_used
                self._save_state()
            return
        suspicious = (outcome == Outcome.MISSED_SEARCH_OR_C1
                      and self._miss_counts(record)) or (
            outcome == Outcome.RECOVERED and ratio is not None
            and factor > 0 and not (1.0 / factor <= ratio <= factor)
        )
        last_good = _as_float(good.get(bucket))
        if not suspicious or not last_good or factor <= 0:
            return
        entry = self._get_calibration_entry(
            float(dm),
            int(record.get("width_samples") or cfg.width_samples),
        )
        cur_k = _as_float((entry or {}).get("K"))
        if not entry or not cur_k:
            return
        if 1.0 / factor <= cur_k / last_good <= factor:
            record["k_doctor"] = "k_consistent"
            return
        restored = dict(entry)
        restored["K"] = last_good
        restored["last_calibrated_at_unix"] = self._time()
        restored["actor"] = "inject_bot_k_doctor"
        LOG.warning(
            "k doctor: %s shot with K=%.0f while last proven K=%.0f; "
            "restoring the proven value", bucket, cur_k, last_good)
        try:
            self._get_store().put_dict(
                SNR_CALIBRATION_PREFIX + bucket, restored)
        except Exception as exc:  # noqa: BLE001
            LOG.warning("k doctor restore write failed: %s", exc)
            return
        record["k_doctor"] = "restored_last_good"
        record["k_doctor_restored_K"] = last_good
        record["k_doctor_replaced_K"] = cur_k

    def _run_cycle_inner(self) -> Dict[str, Any]:
        cfg = self._cfg
        record: Dict[str, Any] = {"ts_unix": self._time()}

        if cfg.metering_gate == "owner":
            # The gate needs the shot's DM: pick first (x2 owner gate).
            params = self._pick_params()
            ok, reason, live_chgroups = self.check_health(params["dm_pc_cm3"])
        else:
            ok, reason, live_chgroups = self.check_health()
        if not ok:
            record["outcome"] = Outcome.NOT_SEARCHING
            record["reason"] = reason
            LOG.warning("cycle skipped: %s", reason)
            return record

        if cfg.metering_gate != "owner":
            params = self._pick_params()
        record.update(params)
        dm = params["dm_pc_cm3"]

        usable, k_info = self.ensure_k_fresh(
            dm, live_chgroups=live_chgroups,
            width_samples=params["width_samples"])
        record["k_info"] = k_info
        record["pointing_dec_deg"] = k_info.get("pointing_dec_deg")
        if not usable:
            record["outcome"] = Outcome.FIRE_FAILED
            record["reason"] = k_info.get("error", "no_k")
            return record
        if k_info.get("recalibrated") and cfg.post_calibration_settle_s > 0:
            # The probe fired a real trigger; wait out its class
            # holdoff (and sigma_k settling) or the shot lands as
            # log_only and reads as a false missed_c2.
            LOG.info(
                "post-calibration settle: %.0fs before firing the shot",
                cfg.post_calibration_settle_s)
            self._sleep(cfg.post_calibration_settle_s)

        inj_id = self._make_inj_id(dm)
        record["inj_id"] = inj_id
        inject_fields: Dict[str, Any] = {
            "inj_id": inj_id,
            "l_rad": params["l_rad"],
            "m_rad": params["m_rad"],
            "dm_pc_cm3": dm,
            "target_snr": params["target_snr"],
            "width_samples": params["width_samples"],
            "profile": params["profile"],
        }
        if params.get("annulus"):
            inject_fields["annulus"] = "1"           # dashboard's wider lm bound
        if len(live_chgroups) < len(ALL_CHGROUPS):
            # Scope the shot to the live chgroups: injecting into a dead
            # one is a guaranteed partial fan-out and reads as a miss.
            inject_fields["chgroups"] = ",".join(
                str(c) for c in live_chgroups)
            record["chgroups"] = list(live_chgroups)
            record["skipped_chgroups"] = [
                c for c in ALL_CHGROUPS if c not in live_chgroups
            ]
            record["health_note"] = reason
        status, doc = self._http_post_form(
            f"{cfg.dashboard_base_url}/control/inject", inject_fields,
        )
        record["fire_response_status"] = status
        if not doc.get("ok"):
            record["reason"] = doc.get("error") or f"http {status}"
            record["outcome"] = (
                Outcome.GUARD_REJECTED
                if status == 400 and "imager-safe" in str(doc.get("error"))
                else Outcome.FIRE_FAILED
            )
            LOG.warning("inject POST failed (%s): %s", status, record["reason"])
            return record
        fired_at = self._time()
        record["fired_at_unix"] = fired_at
        record["fluence_jy_ms"] = (doc.get("val") or {}).get("fluence_jy_ms")

        sent_ts = self._post_sent_message(record)

        recovery = self.watch_recovery(inj_id, fired_at)
        record.update(recovery)

        self._post_recovery_message(record, sent_ts=sent_ts)
        return record

    # ----- Slack messages (plain text only) ---------------------------------

    #: Outcome colors for the Slack attachment bar (same mechanism the
    #: annotation relay uses; actual color without emoji).
    _COLOR_RECOVERED = "#2E7D32"
    _COLOR_MISSED = "#C62828"

    def _sent_text(self, record: Mapping[str, Any]) -> str:
        # NBSP joins every number to its unit so Slack's line wrapping
        # can never split them; (l, m) are reported in mrad at two
        # decimals (0.01 mrad ~ 2 arcsec, ample for a message).
        dec = record.get("pointing_dec_deg")
        skipped = list(record.get("skipped_chgroups") or ())
        note = (
            "\n:warning: degraded fleet - shot scoped to "
            f"{len(ALL_CHGROUPS) - len(skipped)}/{len(ALL_CHGROUPS)}"
            " chgroups (skipped "
            f"{','.join(str(c) for c in skipped)})"
        ) if skipped else ""
        return (
            "injection sent: `{inj_id}`\n"
            "DM {dm:.0f} pc/cc | target SNR {snr:.1f} | "
            "fluence {fl} | width {w} native "
            "(~{ws:g} search samp) | "
            "(l,m) = ({l:+.2f}, {m:+.2f}) mrad | pointing dec {dec}"
        ).format(
            inj_id=record.get("inj_id"),
            dm=float(record.get("dm_pc_cm3") or 0),
            snr=float(record.get("target_snr") or 0),
            fl=(
                f"{float(record['fluence_jy_ms']):.3g} Jy ms"
                if record.get("fluence_jy_ms") is not None else "n/a"
            ),
            w=record.get("width_samples"),
            ws=round(search_samples(
                int(record.get("width_samples") or 0),
                self._cfg.native_per_search_sample), 2),
            l=float(record.get("l_rad") or 0) * 1e3,
            m=float(record.get("m_rad") or 0) * 1e3,
            dec=(f"{float(dec):.2f} deg" if dec is not None else "n/a"),
        ) + note

    def _outcome_line(self, record: Mapping[str, Any]) -> str:
        """One line describing how the shot resolved (goes into the
        colored attachment of the edited sent message)."""
        outcome = record.get("outcome")
        if outcome == Outcome.RECOVERED:
            event = record.get("event")
            if event:
                # Same burst-page link the candidate cards carry.
                event_ref = "<{base}/bursts/{ev}|{ev}>".format(
                    base=self._cfg.dashboard_base_url.rstrip("/"), ev=event)
            else:
                event_ref = "(pending archive)"
            dm_obs = record.get("observed_dm_pc_cm3")
            line = (
                "recovered -> {event} | SNR {osnr:.1f} (ratio {ratio:.2f})"
                " | DM {odm} (delta {ddm}) | offset {off}"
            ).format(
                event=event_ref,
                osnr=float(record.get("observed_snr") or 0),
                ratio=float(record.get("snr_ratio") or 0),
                odm=(f"{float(dm_obs):.1f}"
                     if dm_obs is not None else "n/a"),
                ddm=(
                    f"{float(record['delta_dm_pc_cm3']):+.1f}"
                    if record.get("delta_dm_pc_cm3") is not None else "n/a"
                ),
                off=(
                    f"{float(record['offset_arcsec']):.0f} arcsec"
                    if record.get("offset_arcsec") is not None else "n/a"
                ),
            )
            # Cube count is printed ONLY when incomplete: a recovered
            # shot archived with < 8 cubes flags dump-path trouble;
            # a healthy 8/8 stays silent. 0 is not incomplete: a 2x
            # event is cutouts and never has cubes.
            cubes = record.get("cubes")
            if isinstance(cubes, int) and 0 < cubes < 8:
                line += f" | cubes {cubes}/8"
            return line
        if (
            outcome == Outcome.MISSED_C2
            and record.get("discarded_event")
        ):
            return (
                "NOT recovered: detected by the search (matched at "
                "{snr}) and C2 triggered `{ev}`, but the archive was "
                "discarded when only {cubes} cube dumps arrived, "
                "likely a cube-dump delivery failure"
            ).format(
                snr=(
                    f"{float(record['observed_snr']):.1f} sigma"
                    if record.get("observed_snr") is not None else "C1"
                ),
                ev=record["discarded_event"],
                cubes=record.get("discarded_cubes") or "partial",
            )
        if (
            outcome == Outcome.MISSED_C2
            and record.get("holdoff_suspect")
        ):
            return (
                "NOT recovered: detected by the search (matched at "
                "{snr}) but no event archived, likely the 30 s "
                "post-trigger holdoff after `{ev}`"
            ).format(
                snr=(
                    f"{float(record['observed_snr']):.1f} sigma"
                    if record.get("observed_snr") is not None else "C1"
                ),
                ev=record["holdoff_suspect"],
            )
        return "NOT recovered: " + _MISS_EXPLANATIONS.get(
            str(outcome), f"outcome={outcome}")

    def _post_sent_message(self, record: Mapping[str, Any]) -> Optional[str]:
        resp = self._notifier.post_text(
            self._sent_text(record) + "\n_awaiting recovery..._")
        if not resp.get("ok"):
            LOG.warning("slack sent-post failed: %s", resp)
            return None
        return resp.get("ts")

    def _post_recovery_message(
        self, record: Mapping[str, Any], *, sent_ts: Optional[str],
    ) -> None:
        """Resolve the shot in Slack: EDIT the sent message in place so
        the channel holds exactly one message per injection, outcome
        readable at a skim (colored attachment bar, no thread click).
        A miss additionally posts its own fresh top-level alert: quiet
        on success, loud on failure."""
        outcome = record.get("outcome")
        recovered = outcome == Outcome.RECOVERED
        line = self._outcome_line(record)
        attachment = {
            "color": (self._COLOR_RECOVERED if recovered
                      else self._COLOR_MISSED),
            "text": line,
            "fallback": line,
        }
        if sent_ts:
            resp = self._notifier.update_text(
                sent_ts, self._sent_text(record),
                attachments=[attachment])
            if not resp.get("ok"):
                LOG.warning("slack sent-edit failed: %s", resp)
                # Degrade to a fresh message so the outcome is never lost.
                self._notifier.post_text(
                    f"`{record.get('inj_id')}`: {line}",
                    attachments=[attachment])
        else:
            self._notifier.post_text(
                f"`{record.get('inj_id')}`: {line}",
                attachments=[attachment])

        if outcome == Outcome.MISSED_C3:
            LOG.error(
                "C3 rejected a tagged injection (%s): marker "
                "propagation failure, investigate", record.get("inj_id"),
            )

    def _update_streaks_and_escalate(self, record: Mapping[str, Any]) -> None:
        """Streak-based attention messages: a single miss (or one
        skipped cycle) never posts anything beyond the edited shot
        message — one miss at the low end of the target range can be
        threshold luck, and a per-miss alert would double-count misses
        for anyone skimming the channel. When ``miss_alert_streak``
        consecutive shots are missed, or the pipeline stays
        not-searching for ``unhealthy_alert_streak`` consecutive
        cycles, ONE attention message posts (per streak — it re-arms
        only after the condition clears). Streaks persist in the state
        file across restarts."""
        state = self._load_state()
        outcome = record.get("outcome")
        if outcome == Outcome.RECOVERED:
            state["miss_streak"] = 0
            state["miss_streak_ids"] = []
            state["unhealthy_streak"] = 0
        elif outcome in Outcome.MISSES and not self._miss_counts(record):
            # Below miss_streak_snr_min: a completeness shot. The
            # pipeline was searching, so the unhealthy streak clears,
            # but a faint miss is expected and leaves the miss streak
            # exactly where it was.
            state["unhealthy_streak"] = 0
        elif outcome in Outcome.MISSES:
            state["unhealthy_streak"] = 0
            streak = int(state.get("miss_streak") or 0) + 1
            state["miss_streak"] = streak
            ids = list(state.get("miss_streak_ids") or [])
            ids.append(str(record.get("inj_id")))
            state["miss_streak_ids"] = ids[-10:]
            # Re-alert at every multiple of the threshold (5, 10, 15,
            # ...): a persisting failure re-pings every ~threshold
            # cycles with the updated count, but never per-cycle.
            if (
                self._cfg.miss_alert_streak > 0
                and streak % self._cfg.miss_alert_streak == 0
            ):
                text = (
                    "*ATTENTION*: {n} consecutive test injections missed "
                    "({ids}). The search pipeline may be missing real "
                    "FRBs; latest loss stage: {why}"
                ).format(
                    n=streak,
                    ids=", ".join(f"`{i}`" for i in state["miss_streak_ids"]),
                    why=_MISS_EXPLANATIONS.get(
                        str(outcome), f"outcome={outcome}"),
                )
                resp = self._notifier.post_text(text, attachments=[{
                    "color": self._COLOR_MISSED,
                    "text": "", "fallback": text,
                }])
                if not resp.get("ok"):
                    LOG.warning("slack miss-streak alert failed: %s", resp)
        elif outcome == Outcome.NOT_SEARCHING:
            streak = int(state.get("unhealthy_streak") or 0) + 1
            state["unhealthy_streak"] = streak
            if (
                self._cfg.unhealthy_alert_streak > 0
                and streak % self._cfg.unhealthy_alert_streak == 0
            ):
                hours = streak * self._cfg.interval_s / 3600.0
                text = (
                    "*ATTENTION*: pipeline not searching for {n} "
                    "consecutive test-injection cycles (~{h:.0f} h); "
                    "no shots attempted. Latest reason: {reason}"
                ).format(n=streak, h=hours,
                         reason=record.get("reason", "unknown"))
                resp = self._notifier.post_text(text, attachments=[{
                    "color": self._COLOR_MISSED,
                    "text": "", "fallback": text,
                }])
                if not resp.get("ok"):
                    LOG.warning("slack unhealthy alert failed: %s", resp)
        # guard_rejected / fire_failed leave both streaks unchanged:
        # they are bot-side plumbing, not pipeline sensitivity signals.
        self._save_state()

    # ----- recovery watch ---------------------------------------------------

    def watch_recovery(
        self, inj_id: str, fired_at: float,
    ) -> Dict[str, Any]:
        """Poll the matcher doc + candidate archive until the injection
        settles or ``recovery_timeout_s`` elapses. Returns the fields to
        merge into the attempt record (``outcome`` + observed values)."""
        cfg = self._cfg
        deadline = fired_at + cfg.recovery_timeout_s
        match_doc: Optional[Mapping[str, Any]] = None
        event: Optional[str] = None
        out: Dict[str, Any] = {}
        while True:
            if match_doc is None:
                match_doc = self._get_dict(MATCH_EVENT_PREFIX + inj_id)
            if match_doc is not None and event is None:
                event = self._find_event_for_inj(inj_id, fired_at)
            if event is not None:
                break
            if self._time() >= deadline:
                break
            self._sleep(cfg.recovery_poll_s)

        if match_doc is None:
            out["outcome"] = Outcome.MISSED_SEARCH_OR_C1
            return out

        best = match_doc.get("best") or {}
        out["observed_snr"] = _as_float(best.get("observed_snr"))
        out["observed_dm_pc_cm3"] = _as_float(best.get("observed_dm_pc_cm3"))
        out["observed_l_rad"] = _as_float(best.get("observed_l_rad"))
        out["observed_m_rad"] = _as_float(best.get("observed_m_rad"))
        out["observed_search_node_id"] = best.get("observed_search_node_id")
        out["observed_gpu_half"] = best.get("observed_gpu_half")
        # Matched C1 row's width, C1 samples (native_per_search_sample
        # native each): the daily summary judges a miss against the C2
        # criterion for the width C2 saw.
        out["observed_width_samples"] = _as_float(
            best.get("observed_width_samples"))
        out["n_matches"] = match_doc.get("n_matches")
        inj = match_doc.get("active") or {}
        self._compute_deltas(out, inj)

        if event is None:
            out["outcome"] = Outcome.MISSED_C2
            # Matched at search but no event archived. Two known causes,
            # distinguished via the C2 journal: (a) C2 triggered on the
            # shot itself but DISCARDed the archive when the cube dumps
            # never arrived; (b) another event's 30 s post-trigger
            # holdoff (c2_trigger_criteria.yaml) swallowed the shot.
            try:
                triggers = self._c2_trigger_reader(
                    fired_at - 35.0, fired_at + 25.0)
            except Exception as exc:  # noqa: BLE001 — diagnosis only
                LOG.warning("holdoff-suspect lookup failed: %s", exc)
                triggers = []
            inj_dm = _as_float(inj.get("dm_pc_cm3"))
            own_name = None
            others: List[Tuple[float, str]] = []
            for t in triggers:
                ts, name, t_dm = (tuple(t) + (None,))[:3]
                ts = float(ts)
                # The shot's own trigger: fired after us, at our DM.
                # (Stubbed 2-tuple readers carry no DM and fall through
                # to the holdoff branch, the pre-existing behavior.)
                if (
                    own_name is None and inj_dm is not None
                    and t_dm is not None and ts >= fired_at - 5.0
                    and abs(float(t_dm) - inj_dm) <= max(10.0, 0.01 * inj_dm)
                ):
                    own_name = str(name)
                else:
                    others.append((ts, str(name)))
            if own_name is not None:
                try:
                    discards = self._c2_discard_reader(
                        fired_at, self._time() + 1.0)
                except Exception as exc:  # noqa: BLE001 — diagnosis only
                    LOG.warning("discard lookup failed: %s", exc)
                    discards = []
                for _dts, dname, cubes in discards:
                    if dname == own_name:
                        out["discarded_event"] = dname
                        out["discarded_cubes"] = cubes
                        break
            if "discarded_event" not in out and others:
                ts, name = max(others, key=lambda t: t[0])
                out["holdoff_suspect"] = name
                out["holdoff_suspect_unix"] = ts
            return out
        out["event"] = event
        out.update(self._read_event_details(event))
        if out.get("c3_keep") is False:
            out["outcome"] = Outcome.MISSED_C3
        else:
            out["outcome"] = Outcome.RECOVERED
        return out

    def _compute_deltas(
        self, out: Dict[str, Any], inj: Mapping[str, Any],
    ) -> None:
        il, im = _as_float(inj.get("l_rad")), _as_float(inj.get("m_rad"))
        idm = _as_float(inj.get("dm_pc_cm3"))
        tsnr = _as_float(inj.get("target_snr"))
        ol, om = out.get("observed_l_rad"), out.get("observed_m_rad")
        if None not in (il, im, ol, om):
            out["delta_l_rad"] = ol - il
            out["delta_m_rad"] = om - im
            # (l, m) are direction cosines; near beam centre (|l|,|m| <=
            # 0.028) the offset angle is hypot(dl, dm) radians to O(l^3),
            # converted at 206264.8 arcsec/rad. Both values live in the
            # corr gridder's INSTRUMENT frame (see sky_astrometry.py), so
            # this measures injection->recovery self-consistency; the
            # true-sky m-offset is larger by 1/cos(lat - dec) (~1.21x at
            # dec 71.6).
            out["offset_arcsec"] = math.hypot(
                ol - il, om - im) * (180.0 / math.pi * 3600.0)
        if idm is not None and out.get("observed_dm_pc_cm3") is not None:
            out["delta_dm_pc_cm3"] = out["observed_dm_pc_cm3"] - idm
        if tsnr and out.get("observed_snr") is not None:
            out["snr_ratio"] = out["observed_snr"] / tsnr

    def _find_event_for_inj(
        self, inj_id: str, fired_at: float,
    ) -> Optional[str]:
        """Scan recently-modified candidate dirs for a Level3 JSON whose
        ``injection.inj_ids`` names this injection. Read-only."""
        root = Path(self._cfg.candidates_root)
        try:
            entries = list(root.iterdir())
        except OSError as exc:
            LOG.warning("candidates root %s unreadable: %s", root, exc)
            return None
        for d in entries:
            try:
                if not d.is_dir() or d.stat().st_mtime < fired_at - 60.0:
                    continue
                l3 = d / "Level3" / f"{d.name}.json"
                if not l3.is_file():
                    continue
                doc = json.loads(l3.read_text())
            except (OSError, ValueError):
                continue
            inj_ids = ((doc.get("injection") or {}).get("inj_ids")) or []
            if inj_id in inj_ids:
                return d.name
        return None

    @staticmethod
    def _read_c2_triggers(t0: float, t1: float) -> List[Tuple[float, str]]:
        """C2 trigger broadcasts in ``[t0, t1]`` as ``(unix_ts, event)``,
        parsed from the dsart_c2 user-unit journal (same host, same
        user — the bot runs beside C2 on h23). Best-effort: any failure
        returns an empty list."""
        import re
        import subprocess
        try:
            out = subprocess.run(
                ["journalctl", "--user", "-u", "dsart_c2",
                 "--since", "@%d" % int(t0), "--until", "@%d" % (int(t1) + 1),
                 "--no-pager", "-o", "short-unix"],
                capture_output=True, text=True, timeout=15,
            ).stdout
        except Exception as exc:  # noqa: BLE001
            LOG.warning("journalctl read failed: %s", exc)
            return []
        triggers: List[Tuple[float, str]] = []
        for line in out.splitlines():
            if "DUMP class=" not in line:
                continue
            m_ts = re.match(r"^(\d+\.\d+)", line)
            m_name = re.search(r"name=(\S+)", line)
            m_dm = re.search(r"dm_med=([0-9.]+)", line)
            if m_ts and m_name:
                triggers.append((
                    float(m_ts.group(1)), m_name.group(1),
                    float(m_dm.group(1)) if m_dm else None,
                ))
        return triggers

    @staticmethod
    def _read_c2_discards(t0: float, t1: float) -> List[Tuple[float, str, str]]:
        """C2 archive DISCARDs in ``[t0, t1]`` as ``(unix_ts, event,
        "n/total")`` — events whose cube dumps never arrived ("DISCARD
        <name>: 1/8 cubes after 360s"). Best-effort like
        :meth:`_read_c2_triggers`."""
        import re
        import subprocess
        try:
            out = subprocess.run(
                ["journalctl", "--user", "-u", "dsart_c2",
                 "--since", "@%d" % int(t0), "--until", "@%d" % (int(t1) + 1),
                 "--no-pager", "-o", "short-unix"],
                capture_output=True, text=True, timeout=15,
            ).stdout
        except Exception as exc:  # noqa: BLE001
            LOG.warning("journalctl read failed: %s", exc)
            return []
        discards: List[Tuple[float, str, str]] = []
        for line in out.splitlines():
            m = re.match(
                r"^(\d+\.\d+).*DISCARD (\S+): (\d+/\d+) cubes", line)
            if m:
                discards.append((float(m.group(1)), m.group(2), m.group(3)))
        return discards

    #: C2 journal lines that suppress a trigger-eligible cluster, as
    #: ``(cause key, words for the daily summary)``. DUMP <KIND> lines
    #: (coincidencer._fire) first, then the WOULD-FIRE / WOULD-DUMP
    #: ``suppressed=<reason>`` lines. DEDUP-SUPPRESSED is not a loss (the
    #: cluster was already dumped) and is not listed.
    _C2_SUPPRESSIONS: Dict[str, Tuple[str, str]] = {
        "RATE-LIMITED": (
            "rate_limited", "C2 rate limiter was tripped (RFI flood)"),
        "RATE-CAPPED": ("rate_capped", "C2 dump-rate cap was reached"),
        "DM-COMB-VETOED": (
            "comb_veto", "C2 vetoed it as broadband RFI (DM comb)"),
        "SIDEREAL-VETOED": (
            "sidereal_veto",
            "C2 vetoed it as a stationary source (sidereal veto)"),
        "muted": ("muted", "C2 was muted"),
        "startup_grace": (
            "startup_grace", "C2 was in its start-up grace period"),
        "dumps_disabled": ("dumps_disabled", "C2 dumps were switched off"),
    }

    @staticmethod
    def _read_c2_suppressions(
        t0: float, t1: float,
    ) -> List[Tuple[float, str, Optional[float]]]:
        """C2 trigger suppressions in ``[t0, t1]`` as ``(unix_ts, kind,
        dm_med)``, ``kind`` a key of :attr:`_C2_SUPPRESSIONS`, from the
        same dsart_c2 journal :meth:`_read_c2_triggers` reads ("DUMP
        RATE-LIMITED class=... dm_med=...", "WOULD-FIRE ...
        suppressed=muted"). Best-effort: any failure returns []."""
        import re
        import subprocess
        try:
            out = subprocess.run(
                ["journalctl", "--user", "-u", "dsart_c2",
                 "--since", "@%d" % int(t0), "--until", "@%d" % (int(t1) + 1),
                 "--no-pager", "-o", "short-unix"],
                capture_output=True, text=True, timeout=15,
            ).stdout
        except Exception as exc:  # noqa: BLE001
            LOG.warning("journalctl read failed: %s", exc)
            return []
        found: List[Tuple[float, str, Optional[float]]] = []
        for line in out.splitlines():
            m_ts = re.match(r"^(\d+\.\d+)", line)
            if not m_ts:
                continue
            m_kind = re.search(
                r"DUMP (RATE-LIMITED|RATE-CAPPED|DM-COMB-VETOED|"
                r"SIDEREAL-VETOED) class=", line)
            kind = m_kind.group(1) if m_kind else None
            if kind is None and re.search(r"WOULD-(?:FIRE|DUMP) class=", line):
                m_why = re.search(r"suppressed=(\w+)", line)
                kind = m_why.group(1) if m_why else None
            if kind not in InjectBot._C2_SUPPRESSIONS:
                continue
            m_dm = re.search(r"dm_med=([0-9.]+)", line)
            found.append((float(m_ts.group(1)), kind,
                          float(m_dm.group(1)) if m_dm else None))
        return found

    def _read_c2_cluster_rows(
        self, t0: float, t1: float,
    ) -> List[Dict[str, str]]:
        """C2's hourly cluster CSV rows (``coinc.csv_dir_c2``,
        ``c2_YYYYMMDD_HH.csv``; one row per cluster decision, log_only
        included) whose ``mjd_peak`` lies in ``[t0, t1]``. Read-only and
        best-effort: a missing directory or file yields []."""
        import csv
        root = self._cfg.c2_cluster_csv_dir
        if not root:
            return []
        hours = sorted({
            datetime.fromtimestamp(t, timezone.utc).strftime("%Y%m%d_%H")
            for t in (t0, t1)})
        rows: List[Dict[str, str]] = []
        for hour in hours:
            path = Path(root) / f"c2_{hour}.csv"
            try:
                with path.open("r", encoding="utf-8", newline="") as fh:
                    for row in csv.DictReader(fh):
                        mjd = _as_float(row.get("mjd_peak"))
                        if mjd is None:
                            continue
                        t = (mjd - 40587.0) * 86400.0
                        if t0 <= t <= t1:
                            rows.append(row)
            except (OSError, csv.Error, ValueError):
                continue
        return rows

    def _diagnose_c2_miss(
        self, record: Mapping[str, Any],
        criteria: "daily_summary.C2Criteria",
    ) -> Optional["daily_summary.Diagnosis"]:
        """Why a shot the search measured at or above C2 left no event,
        from C2's own records: a suppression line in its journal (rate
        limiter, dump-rate cap, vetoes, mute) or, from its cluster CSV, the
        Galactic DM rule (the cluster's DM / NE2001 max-LOS DM below the
        extragalactic classes' fraction: only the Galactic class, at a
        much higher S/N, could fire). A line or row counts when it is in
        the minute and a half after the shot at the shot's DM (measured or
        injected, within max(10, 1%) pc/cc). Best-effort: None when
        nothing matches; the caller treats exceptions the same way."""
        fired = _as_float(record.get("fired_at_unix")) or _as_float(
            record.get("ts_unix"))
        if fired is None:
            return None
        dms = [d for d in (_as_float(record.get("observed_dm_pc_cm3")),
                           _as_float(record.get("dm_pc_cm3")))
               if d is not None]
        if not dms:
            return None

        def near(dm: Optional[float]) -> bool:
            return dm is not None and any(
                abs(dm - d) <= max(10.0, 0.01 * d) for d in dms)

        t0, t1 = fired - 5.0, fired + 90.0
        for _ts, kind, dm in self._c2_suppression_reader(t0, t1):
            if near(dm) and kind in self._C2_SUPPRESSIONS:
                return self._C2_SUPPRESSIONS[kind]
        frac_min = criteria.galactic_fraction
        if frac_min is None or criteria.galactic_snr is None:
            return None
        best = None
        for row in self._c2_cluster_reader(t0, t1):
            if not near(_as_float(row.get("dm_median"))):
                continue
            snr = _as_float(row.get("snr_max")) or 0.0
            if best is None or snr > best[0]:
                best = (snr, row)
        if best is None:
            return None
        row = best[1]
        frac = _as_float(row.get("dm_galactic_fraction"))
        if frac is not None and frac < frac_min and not row.get("trigger"):
            return ("galactic", "Galactic DM rule: needs S/N ≥ {:g} at this "
                    "time".format(criteria.galactic_snr))
        return None

    def cleanup_old_injection_cubes(self) -> Dict[str, Any]:
        """Daily janitor: delete the bulk ``cubes/`` payload of the
        bot's own old injection events so hourly testing does not eat
        the shared archive (~9 GB of cubes per event, ~250 GB/day).

        Hard safety rails, in order:
          - the event's Level3 JSON must tag ``injection.is_injection``
            AND list at least one inj_id, and EVERY inj_id must carry an
            owned prefix (bot shots / calibration probes) — a real event,
            a campaign injection, or a real+injection coincidence is
            never touched;
          - only the ``cubes/`` subdirectory is deleted — Level3 JSON,
            C2 CSVs, C3 decision, and plots stay, so recovery stats and
            the website record survive;
          - events younger than ``cleanup_min_age_s`` are kept for
            human inspection, and at most ``cleanup_max_per_run`` are
            pruned per day.
        Best-effort: any error skips that event, never the cycle."""
        cfg = self._cfg
        out = {"removed": 0, "freed_bytes": 0}
        if not cfg.cleanup_enabled:
            return out
        import shutil
        root = Path(cfg.candidates_root)
        now = self._time()
        try:
            entries = list(root.iterdir())
        except OSError as exc:
            LOG.warning("janitor: candidates root unreadable: %s", exc)
            return out
        for d in entries:
            if out["removed"] >= cfg.cleanup_max_per_run:
                break
            try:
                if not d.is_dir():
                    continue
                if d.stat().st_mtime > now - cfg.cleanup_min_age_s:
                    continue
                cubes = d / "cubes"
                if not cubes.is_dir() or not any(cubes.iterdir()):
                    continue
                doc = json.loads(
                    (d / "Level3" / f"{d.name}.json").read_text())
                injb = doc.get("injection") or {}
                inj_ids = [str(i) for i in (injb.get("inj_ids") or [])]
                if not (injb.get("is_injection") and inj_ids):
                    continue
                if not all(
                    i.startswith(OWNED_INJ_ID_PREFIXES) for i in inj_ids
                ):
                    continue
                freed = sum(
                    f.stat().st_size for f in cubes.iterdir()
                    if f.is_file()
                )
                shutil.rmtree(cubes)
                out["removed"] += 1
                out["freed_bytes"] += freed
                LOG.info(
                    "janitor: pruned %s/cubes (%.1f GB, inj_ids=%s)",
                    d.name, freed / 1e9, ",".join(inj_ids))
            except (OSError, ValueError) as exc:
                LOG.warning("janitor: skipping %s: %s", d, exc)
                continue
        return out

    def _read_event_details(self, event: str) -> Dict[str, Any]:
        """Cube count + C3 decision for an archived event (read-only)."""
        out: Dict[str, Any] = {}
        ev_dir = Path(self._cfg.candidates_root) / event
        try:
            out["cubes"] = len(list((ev_dir / "cubes").glob("*.npz")))
        except OSError:
            out["cubes"] = None
        c3_path = ev_dir / "C3_decision.json"
        if c3_path.is_file():
            try:
                c3 = json.loads(c3_path.read_text())
                out["c3_keep"] = bool(c3.get("keep"))
                out["c3_decision"] = "KEEP" if c3.get("keep") else "REJECT"
            except (OSError, ValueError):
                pass
        return out

    # ----- results log -------------------------------------------------------

    def _append_result(self, record: Mapping[str, Any]) -> None:
        p = Path(self._cfg.results_path)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
        except (OSError, TypeError, ValueError) as exc:
            LOG.warning("results append to %s failed: %s", p, exc)

    def load_results_since(self, since_unix: float) -> List[Dict[str, Any]]:
        p = Path(self._cfg.results_path)
        rows: List[Dict[str, Any]] = []
        try:
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if float(row.get("ts_unix") or 0) >= since_unix:
                        rows.append(row)
        except OSError:
            pass
        return rows

    def _last_attempt_unix(self) -> Optional[float]:
        """Timestamp of the most recent attempt in the results JSONL,
        or None if there is none / the file is unreadable. Used by the
        startup crash-loop guard; reads only the file's tail."""
        p = Path(self._cfg.results_path)
        try:
            with p.open("rb") as fh:
                fh.seek(0, 2)
                fh.seek(max(0, fh.tell() - 65536))
                lines = fh.read().decode("utf-8", "replace").splitlines()
        except OSError:
            return None
        for line in reversed(lines):
            line = line.strip()
            if not line:
                continue
            try:
                ts = float(json.loads(line).get("ts_unix") or 0)
            except (ValueError, TypeError):
                continue
            if ts > 0:
                return ts
        return None

    # ----- daily summary -----------------------------------------------------

    def summary_due(self) -> bool:
        now = datetime.fromtimestamp(self._time(), timezone.utc)
        if now.hour < int(self._cfg.summary_hour_utc):
            return False
        last = str(self._load_state().get("last_summary_date") or "")
        return last != now.strftime("%Y-%m-%d")

    def compute_summary_stats(
        self, rows: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        by_outcome: Dict[str, int] = {}
        by_dm: Dict[str, Dict[str, int]] = {}
        by_width: Dict[str, Dict[str, int]] = {}
        missed_dms: Dict[str, List[str]] = {}
        missed_widths: Dict[str, List[str]] = {}
        ratios: List[float] = []
        ratios_by_width: Dict[str, List[float]] = {}
        by_snr: Dict[str, Dict[str, int]] = {}
        for r in rows:
            outcome = str(r.get("outcome") or "unknown")
            t_snr = _as_float(r.get("target_snr"))
            if t_snr is not None and (
                    outcome == Outcome.RECOVERED or outcome in Outcome.MISSES):
                sslot = by_snr.setdefault(
                    _snr_bin(t_snr), {"injected": 0, "recovered": 0})
                sslot["injected"] += 1
                if outcome == Outcome.RECOVERED:
                    sslot["recovered"] += 1
            by_outcome[outcome] = by_outcome.get(outcome, 0) + 1
            if outcome in Outcome.MISSES:
                dm_val = r.get("dm_pc_cm3")
                missed_dms.setdefault(outcome, []).append(
                    f"{float(dm_val):.0f}" if dm_val is not None else "?")
                w_val = r.get("width_samples")
                missed_widths.setdefault(outcome, []).append(
                    f"{int(w_val)}" if w_val is not None else "?")
            dm = r.get("dm_pc_cm3")
            if dm is not None:
                key = f"{float(dm):.0f}"
                slot = by_dm.setdefault(key, {"injected": 0, "recovered": 0})
                if outcome not in (
                    Outcome.NOT_SEARCHING, Outcome.GUARD_REJECTED,
                    Outcome.FIRE_FAILED,
                ):
                    slot["injected"] += 1
                if outcome == Outcome.RECOVERED:
                    slot["recovered"] += 1
            width = r.get("width_samples")
            if width is not None:
                wkey = str(int(width))
                wslot = by_width.setdefault(
                    wkey, {"injected": 0, "recovered": 0})
                if outcome not in (
                    Outcome.NOT_SEARCHING, Outcome.GUARD_REJECTED,
                    Outcome.FIRE_FAILED,
                ):
                    wslot["injected"] += 1
                if outcome == Outcome.RECOVERED:
                    wslot["recovered"] += 1
            # Ratios over RECOVERED shots only: a miss's matched C1 row
            # (missed_c2) is not a trustworthy measurement of the shot.
            if (outcome == Outcome.RECOVERED
                    and _as_float(r.get("snr_ratio")) is not None):
                ratios.append(float(r["snr_ratio"]))
                if width is not None:
                    ratios_by_width.setdefault(
                        str(int(width)), []).append(float(r["snr_ratio"]))
        injected = sum(
            v for k, v in by_outcome.items()
            if k in (Outcome.RECOVERED,) + Outcome.MISSES
        )
        recovered = by_outcome.get(Outcome.RECOVERED, 0)
        stats: Dict[str, Any] = {
            "injected": injected,
            "recovered": recovered,
            "by_outcome": by_outcome,
            "by_dm": by_dm,
            "by_width": by_width,
            "by_target_snr": by_snr,
            "missed_dms": missed_dms,
            "missed_widths": missed_widths,
        }
        if ratios:
            stats["snr_ratio_median"] = statistics.median(ratios)
            stats["snr_ratio_min"] = min(ratios)
            stats["snr_ratio_max"] = max(ratios)
        if ratios_by_width:
            # Per-width calibration health: K is measured per
            # (DM, width), so a width whose median ratio sits away
            # from 1.0 has a bad bucket, not a bad model.
            stats["snr_ratio_median_by_width"] = {
                w: statistics.median(v)
                for w, v in ratios_by_width.items()
            }
        return stats

    def build_summary(
        self, rows: Sequence[Mapping[str, Any]], window_end_unix: float,
    ) -> "daily_summary.DailySummary":
        """The daily injection check for the 24 h ending at
        ``window_end_unix`` (:func:`daily_summary.build_daily_summary`,
        with this bot's config, the live C2 criteria file and the C2
        journal / cluster-CSV miss diagnosis). Never raises: if the
        builder itself fails, a short fallback message says so, so the
        daily post still goes out."""
        cfg = self._cfg
        sample_ms = (cfg.native_per_search_sample
                     * daily_summary.NATIVE_SAMPLE_MS)
        criteria = daily_summary.load_c2_criteria(
            cfg.c2_trigger_criteria_path, sample_ms=sample_ms)
        if criteria.error:
            LOG.warning("daily summary: C2 criteria %s unusable: %s",
                        criteria.source or "(unset)", criteria.error)
        try:
            return daily_summary.build_daily_summary(
                rows, cfg, window_end_unix, criteria=criteria,
                diagnose=lambda r: self._diagnose_c2_miss(r, criteria))
        except Exception as exc:  # noqa: BLE001 -- the post must go out
            LOG.exception("daily summary build failed")
            end = datetime.fromtimestamp(window_end_unix, timezone.utc)
            fired = [r for r in rows
                     if window_end_unix - 86400.0
                     <= (_as_float(r.get("ts_unix")) or 0.0) < window_end_unix
                     and r.get("outcome") in (Outcome.RECOVERED,)
                     + Outcome.MISSES]
            n_rec = sum(1 for r in fired
                        if r.get("outcome") == Outcome.RECOVERED)
            verdict = daily_summary.VERDICT_CHECK
            line = f"{verdict} — {n_rec} of {len(fired)} recovered."
            text = (
                f"*Injection check · 24 h to {end:%H:%M} UTC, "
                f"{end:%b} {end.day}*\n\n{line}\n"
                f"(the full summary could not be built: "
                f"{type(exc).__name__}; see the inject bot journal)")
            return daily_summary.DailySummary(
                text=text, verdict=verdict,
                color=daily_summary.VERDICT_COLORS[verdict],
                verdict_line=line,
                window_start_unix=window_end_unix - 86400.0,
                window_end_unix=window_end_unix,
                stats={"error": f"{type(exc).__name__}: {exc}"})

    # ----- daily summary figures ---------------------------------------------

    #: Fixed identity encoding per DM bucket: (fill, marker, edge).
    #: Open-Color vivid hues with a darker same-hue edge (reads richer
    #: than a white outline on a white ground); marker shape doubles
    #: the encoding so identity never rides on color alone. Misses use
    #: the SAME marker but OPEN (hollow) — at their measured S/N when the
    #: search saw them, else at recovered S/N = 0 — the standard
    #: filled-vs-open detection/non-detection convention, so a lost shot
    #: still says which DM it was. Assigned to ``dm_choices`` in ascending
    #: order (:meth:`_dm_styles`), so every configured DM has one and the
    #: legend lists exactly the injected DMs.
    _DM_PALETTE = (
        ("#4C6EF5", "o", "#364FC7"),
        ("#F59F00", "s", "#E67700"),
        ("#12B886", "^", "#087F5B"),
        ("#BE4BDB", "D", "#9C36B5"),
        ("#FA5252", "v", "#C92A2A"),
        ("#15AABF", "P", "#0B7285"),
        ("#82C91E", "X", "#5C940D"),
        ("#FD7E14", "h", "#D9480F"),
    )
    _NEUTRAL = "#9E9E9E"

    def _dm_styles(self) -> Dict[float, Tuple[str, str, str]]:
        """(fill, marker, edge) per configured DM; beyond the palette
        the styles repeat."""
        dms = sorted({float(d) for d in self._cfg.dm_choices})
        return {dm: self._DM_PALETTE[i % len(self._DM_PALETTE)]
                for i, dm in enumerate(dms)}
    _INK = "#262626"

    @staticmethod
    def _pub_rc() -> Dict[str, Any]:
        """Publication-style rcParams (applied via rc_context so
        nothing leaks into other users of matplotlib in-process)."""
        return {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 11.0,
            "axes.labelsize": 11.5,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 4.0,
            "ytick.major.size": 4.0,
            "xtick.minor.size": 2.2,
            "ytick.minor.size": 2.2,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.top": False,
            "ytick.right": False,
            "legend.frameon": False,
            "legend.fontsize": 10.0,
            "savefig.dpi": 200,
            "savefig.facecolor": "white",
            "figure.constrained_layout.use": True,
        }

    @staticmethod
    def _width_marker_size(width_native: Optional[float]) -> float:
        """Marker area encoding the injected width.

        Width spans 4..512 native samples (7 octaves), so area is
        log-scaled: 4 -> 40, 32 -> 130, 512 -> 250. DM keeps colour and
        shape, so the two encodings never collide.
        """
        try:
            w = float(width_native or 0)
        except (TypeError, ValueError):
            w = 0.0
        if w <= 0:
            return 70.0
        octaves = math.log2(max(w, 1.0) / float(CALIBRATION_WIDTH_SAMPLES))
        return float(min(260.0, max(40.0, 40.0 + 30.0 * octaves)))

    def _despine(self, ax: Any) -> None:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(self._INK)
        ax.tick_params(colors=self._INK, labelsize=10)
        ax.yaxis.label.set_color(self._INK)
        ax.xaxis.label.set_color(self._INK)

    def _window_span(self, end_unix: float) -> str:
        """Fixed 24 h summary window ending at ``end_unix`` — the
        summary always covers exactly the past 24 h, independent of
        when the individual shots landed."""
        d1 = datetime.fromtimestamp(end_unix, timezone.utc)
        d0 = datetime.fromtimestamp(end_unix - 86400.0, timezone.utc)
        return f"{d0:%Y-%m-%d %H:%M} to {d1:%Y-%m-%d %H:%M} UTC"

    def _dm_legend_handles(self, line2d: Any, with_miss: bool) -> List[Any]:
        handles = [
            line2d([], [], marker=m, color=c, ls="none", ms=8,
                   mec=e, mew=0.9, label=f"DM {dm:.0f}")
            for dm, (c, m, e) in sorted(self._dm_styles().items())
        ]
        if with_miss:
            handles.append(line2d(
                [], [], marker="o", mfc="none", mec=self._INK, ls="none",
                ms=8, mew=1.1, label="open = missed"))
        return handles

    def render_summary_plots(
        self, rows: Sequence[Mapping[str, Any]], out_dir: Path,
        *, window_end_unix: Optional[float] = None,
    ) -> List[Tuple[Path, str]]:
        """Render the daily summary as SEPARATE publication-style
        figures (serif, inward ticks, despined, white-edged markers,
        legends outside the data area). Figure titles carry the fixed
        24 h window ending at ``window_end_unix`` (default: now).
        Returns ``[(path, title), ...]`` for the figures that rendered;
        empty list if matplotlib is unavailable or everything failed."""
        try:
            import matplotlib
            matplotlib.use("Agg", force=True)
            from matplotlib import rc_context
            from matplotlib.figure import Figure
            from matplotlib.lines import Line2D
        except Exception as exc:  # noqa: BLE001
            LOG.warning("matplotlib unavailable: %s", exc)
            return []

        fired = [
            r for r in rows
            if r.get("outcome") in (Outcome.RECOVERED,) + Outcome.MISSES
        ]
        span = self._window_span(
            self._time() if window_end_unix is None else window_end_unix)
        styles = self._dm_styles()
        out_dir = Path(out_dir)
        out: List[Tuple[Path, str]] = []

        def _save(fig: Any, name: str, title: str) -> None:
            path = out_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(path))
            out.append((path, title))

        with rc_context(self._pub_rc()):
            try:
                out_dir.mkdir(parents=True, exist_ok=True)

                # Figure 1: recovered vs injected S/N against the 1:1
                # line. Square axes, equal limits, legend fully outside
                # (a horizontal row above the axes) so it can never
                # touch the data or the reference line.
                # Square-ish axes without box_aspect: constrained
                # layout mis-measures a box-aspect axes and clips the
                # y-label, so the figure geometry itself carries the
                # near-square shape instead.
                fig = Figure(figsize=(6.3, 5.2))
                ax = fig.add_subplot(111)
                targets = [_as_float(r.get("target_snr")) for r in fired]
                targets = [t for t in targets if t is not None]
                observed = [_as_float(r.get("observed_snr")) for r in fired]
                observed = [o for o in observed if o is not None]
                lo = min(targets) - 2 if targets else 10.0
                hi = max(targets + observed) + 2 if targets else 30.0
                # One K-poisoned shot (22 -> 68 on 2026-12-14) must not
                # squash the rest: cap the axes at 1.5x the top of the
                # target range and pin anything beyond at the edge,
                # labelled with its value.
                cap = 1.5 * float(self._cfg.target_snr_max)
                hi = max(min(hi, cap), lo + 1.0)
                ax.plot([lo, hi], [lo, hi], color=self._NEUTRAL, lw=0.9,
                        ls=(0, (5, 3)), zorder=1)
                lbl = lo + 0.93 * (hi - lo)
                ax.annotate("1:1", (lbl, lbl),
                            xytext=(5, -6), textcoords="offset points",
                            fontsize=9.5, color=self._NEUTRAL,
                            ha="left", va="top")
                for r in fired:
                    dm = float(r.get("dm_pc_cm3") or 0)
                    color, marker, edge = styles.get(
                        dm, (self._NEUTRAL, "o", self._INK))
                    t = _as_float(r.get("target_snr"))
                    o = _as_float(r.get("observed_snr"))
                    if t is None:
                        continue
                    msize = self._width_marker_size(
                        r.get("width_samples"))
                    y = 0.0 if o is None else o
                    if y > hi:
                        ax.annotate(
                            f"{y:.0f}", (min(t, hi), hi), xytext=(0, 5),
                            textcoords="offset points", ha="center",
                            va="bottom", fontsize=8.5, color=edge,
                            annotation_clip=False)
                        y = hi
                    if r.get("outcome") == Outcome.RECOVERED:
                        ax.scatter([min(t, hi)], [y], s=msize,
                                   marker=marker, facecolor=color,
                                   edgecolor=edge, linewidth=0.9,
                                   alpha=0.9, zorder=3, clip_on=False)
                    else:
                        # Every miss: same DM marker, OPEN (filled =
                        # recovered, open = missed), at its measured S/N
                        # when the search saw it, else at 0.
                        ax.scatter([min(t, hi)], [y], s=msize,
                                   marker=marker, facecolor="none",
                                   edgecolor=edge, linewidth=1.4,
                                   zorder=3, clip_on=False)
                ax.set_xlim(lo, hi)
                ax.set_ylim(-1.0, hi)
                ax.set_xlabel("injected S/N")
                ax.set_ylabel("recovered S/N")
                widths_seen = sorted({
                    int(r["width_samples"]) for r in fired
                    if r.get("width_samples") is not None
                })
                # Second title line, not a suffix: the span string
                # alone already fills the axes width, so appending to
                # it clipped the note off the right edge.
                wsub = (
                    "\nmarker size = width, {lo}-{hi} native samp".format(
                        lo=widths_seen[0], hi=widths_seen[-1])
                    if len(widths_seen) > 1 else ""
                )
                ax.set_title(f"Injection recovery, {span}{wsub}",
                             fontsize=11.5, color=self._INK,
                             loc="left", pad=10)
                fig.legend(
                    handles=self._dm_legend_handles(Line2D, True),
                    loc="outside center right", ncol=1,
                    handletextpad=0.3, labelspacing=0.6, fontsize=9.5)
                self._despine(ax)
                _save(fig, "snr_recovery.png",
                      f"recovered vs injected S/N, {span}")

                # Figure 2: outcome counts (horizontal, direct-labeled;
                # the numbers are the axis).
                fig = Figure(figsize=(6.2, 3.2))
                ax = fig.add_subplot(111)
                outcome_colors = {
                    Outcome.RECOVERED: "#2E7D32",
                    Outcome.MISSED_SEARCH_OR_C1: "#C62828",
                    Outcome.MISSED_C2: "#E65100",
                    Outcome.MISSED_C3: "#6A1B9A",
                    Outcome.NOT_SEARCHING: self._NEUTRAL,
                    Outcome.GUARD_REJECTED: self._NEUTRAL,
                    Outcome.FIRE_FAILED: self._NEUTRAL,
                }
                counts = {o: 0 for o in Outcome.ALL}
                for r in rows:
                    o = str(r.get("outcome") or "")
                    if o in counts:
                        counts[o] += 1
                labels = [o for o in Outcome.ALL if counts[o] > 0] or [
                    Outcome.RECOVERED]
                labels = labels[::-1]  # recovered on top
                vals = [counts[o] for o in labels]
                bars = ax.barh(
                    range(len(labels)), vals,
                    color=[outcome_colors[o] for o in labels],
                    height=0.6, zorder=3)
                for rect, v in zip(bars, vals):
                    ax.annotate(
                        f" {v}",
                        (v, rect.get_y() + rect.get_height() / 2),
                        ha="left", va="center", fontsize=11,
                        color=self._INK)
                ax.set_yticks(range(len(labels)))
                ax.set_yticklabels(
                    [o.replace("_", " ") for o in labels])
                ax.set_xlim(0, max(vals) * 1.15 if vals else 1)
                ax.xaxis.set_visible(False)
                ax.minorticks_off()
                ax.tick_params(axis="y", length=0)
                for side in ("top", "right", "bottom"):
                    ax.spines[side].set_visible(False)
                ax.spines["left"].set_color(self._INK)
                ax.tick_params(colors=self._INK, labelsize=10.5)
                ax.set_title(f"Outcomes, {span}", fontsize=11.5,
                             color=self._INK, loc="left", pad=10)
                _save(fig, "outcomes.png", f"outcomes, {span}")

                # Figure 3: recovery accuracy — position offset between
                # injection and detection vs DM error.
                fig = Figure(figsize=(6.6, 4.9))
                ax = fig.add_subplot(111)
                for r in fired:
                    off = _as_float(r.get("offset_arcsec"))
                    ddm = _as_float(r.get("delta_dm_pc_cm3"))
                    if off is None or ddm is None:
                        continue
                    dm = float(r.get("dm_pc_cm3") or 0)
                    color, marker, edge = styles.get(
                        dm, (self._NEUTRAL, "o", self._INK))
                    ax.scatter([ddm], [off], s=70, marker=marker,
                               facecolor=color, edgecolor=edge,
                               linewidth=0.9, alpha=0.9, zorder=3)
                ax.axvline(0.0, color=self._NEUTRAL, lw=0.8, alpha=0.7,
                           zorder=1)
                ax.set_xlabel(
                    "DM error (detection $-$ injection) [pc cm$^{-3}$]")
                ax.set_ylabel(
                    "position error (injection $-$ detection) [arcsec]")
                ax.set_ylim(bottom=0)
                ax.set_title(f"Recovery accuracy, {span}",
                             fontsize=11.5, color=self._INK,
                             loc="left", pad=10)
                fig.legend(
                    handles=self._dm_legend_handles(Line2D, False),
                    loc="outside center right", ncol=1,
                    handletextpad=0.3, labelspacing=0.6, fontsize=9.5)
                self._despine(ax)
                _save(fig, "accuracy.png", f"recovery accuracy, {span}")
            except Exception as exc:  # noqa: BLE001
                LOG.warning(
                    "summary figure render failed: %s", exc, exc_info=True)
        return out

    #: Summary figures, in the order they follow the text in the channel,
    #: each with a short plain comment.
    _FIGURE_ORDER = ("snr_recovery.png", "outcomes.png", "accuracy.png")
    _FIGURE_COMMENTS = {
        "snr_recovery.png": "Measured vs injected S/N (open markers: missed)",
        "outcomes.png": "What happened to each injection cycle",
        "accuracy.png": "Position and DM error of the recovered injections",
    }

    def post_daily_summary(self) -> Dict[str, Any]:
        """Post the daily injection check (:meth:`build_summary`, 24 h
        ending now) with its verdict colour bar, then the summary figures
        as top-level messages in the same channel right after it, in
        :attr:`_FIGURE_ORDER` (no thread). The figures go out only once
        the text has posted, and the day is stamped as soon as it has: a
        failed text post is retried whole at the next cycle, and a failed
        figure upload never repeats the text or blocks the other figures.
        Never raises."""
        now = self._time()
        rows = self.load_results_since(
            now - (daily_summary.COMPARE_DAYS + 1) * 86400.0)
        window = [r for r in rows
                  if now - 86400.0 <= (_as_float(r.get("ts_unix")) or 0.0)
                  < now]
        try:
            stats = self.compute_summary_stats(window)
        except Exception:  # noqa: BLE001 -- legacy stats are informational
            LOG.exception("summary stats failed")
            stats = {}
        summary = self.build_summary(rows, now)
        day = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")
        out_dir = Path(self._cfg.summary_dir).expanduser() / day
        try:
            figures = self.render_summary_plots(
                window, out_dir, window_end_unix=now)
        except Exception:  # noqa: BLE001 -- the text must still post
            LOG.exception("summary figure render failed")
            figures = []
        text = summary.text
        if not figures:
            text += ("\n(summary figures failed to render; see the inject "
                     "bot journal)")
        attachment = {
            "color": summary.color,
            "text": summary.verdict_line,
            "fallback": summary.verdict_line,
        }
        result: Dict[str, Any] = {
            "ok": False, "stats": stats, "verdict": summary.verdict,
            "verdict_line": summary.verdict_line, "summary": summary.stats,
            "figures": [str(p) for p, _ in figures], "n_uploaded": 0,
        }
        resp = self._notifier.post_text(text, attachments=[attachment])
        if not resp.get("ok"):
            LOG.warning("daily summary post failed (figures held back, "
                        "retried next cycle): %s", resp)
            return result
        result["ok"] = True
        self._load_state()["last_summary_date"] = day
        self._save_state()
        rank = {name: i for i, name in enumerate(self._FIGURE_ORDER)}
        for path, title in sorted(
                figures, key=lambda f: rank.get(Path(f[0]).name, len(rank))):
            try:
                fresp = self._notifier.post_file(
                    path, title=title,
                    initial_comment=self._FIGURE_COMMENTS.get(
                        Path(path).name))
            except Exception as exc:  # noqa: BLE001 -- next figure still goes
                fresp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if fresp.get("ok"):
                result["n_uploaded"] += 1
            else:
                LOG.warning("summary figure %s upload failed: %s",
                            Path(path).name, fresp)
        return result

    # ----- loop --------------------------------------------------------------

    _stop_event: Optional[threading.Event] = None

    def _sleep(self, seconds: float) -> None:
        ev = self._stop_event
        if ev is not None:
            ev.wait(seconds)
        else:
            time.sleep(seconds)

    def run_forever(self, stop_event: Optional[threading.Event] = None) -> None:
        cfg = self._cfg
        stop_event = stop_event or threading.Event()
        self._stop_event = stop_event
        LOG.info(
            "inject_bot: starting (interval=%.0fs jitter=%.0fs "
            "dms=%s widths_native=%s (~%s search samp) "
            "%d (dm,width) pairs round-robin, k_max_age=%.1fh "
            "snr=[%.1f, %.1f] %s, miss streak counts S/N>=%.1f channel=%s)",
            cfg.interval_s, cfg.jitter_s, list(cfg.dm_choices),
            list(cfg.width_choices),
            [
                (int(x) if float(x).is_integer() else x)
                for x in (round(search_samples(
                    w, cfg.native_per_search_sample), 2)
                          for w in cfg.width_choices)
            ],
            len(cfg.dm_choices) * len(cfg.width_choices),
            cfg.k_max_age_s / 3600.0,
            cfg.target_snr_min, cfg.target_snr_max,
            cfg.target_snr_distribution, cfg.miss_streak_snr_min,
            cfg.channel or "(none)",
        )
        # Wall-clock anchored cadence: the next shot is scheduled one
        # interval after the PREVIOUS shot's scheduled time, not after
        # the cycle finished — a cycle spends up to ~13 min in the
        # recovery watch (plus K recals), and sleep-after-finish would
        # yield ~20-23 attempts/day instead of the expected 24. Jitter
        # perturbs each tick but does not accumulate. If a cycle ever
        # overruns its whole slot, the anchor is re-based (no backlog
        # of instant catch-up shots).
        # First shot fires immediately on startup (an end-to-end check
        # right after a (re)start is the point of this service) —
        # UNLESS the previous attempt was less than half an interval
        # ago, in which case wait out the remainder of its slot. This
        # keeps a crash-looping unit (Restart=on-failure, 10 s) from
        # firing an injection per restart.
        next_fire = self._time()
        last = self._last_attempt_unix()
        if last is not None:
            since = self._time() - last
            if 0.0 <= since < cfg.interval_s / 2.0:
                next_fire = last + cfg.interval_s
                LOG.info(
                    "startup: previous attempt %.0fs ago; first shot "
                    "delayed to its slot in %.0fs",
                    since, next_fire - self._time(),
                )
                stop_event.wait(max(0.0, next_fire - self._time()))
        while not stop_event.is_set():
            record = self.run_cycle()
            LOG.info(
                "cycle done: outcome=%s inj_id=%s",
                record.get("outcome"), record.get("inj_id"),
            )
            try:
                if self.summary_due():
                    summary = self.post_daily_summary()
                    LOG.info("daily summary posted: ok=%s verdict=%s "
                             "figures=%s/%s", summary.get("ok"),
                             summary.get("verdict"),
                             summary.get("n_uploaded"),
                             len(summary.get("figures") or ()))
                    cleaned = self.cleanup_old_injection_cubes()
                    if cleaned.get("removed"):
                        LOG.info(
                            "janitor: pruned cubes of %d old injection "
                            "events (freed %.1f GB)",
                            cleaned["removed"],
                            cleaned["freed_bytes"] / 1e9,
                        )
            except Exception:  # noqa: BLE001 -- the shot loop must survive
                LOG.exception("daily summary / janitor failed")
            next_fire += cfg.interval_s
            now = self._time()
            if next_fire < now + 60.0:
                next_fire = now + 60.0
            delay = max(
                60.0,
                next_fire - now + self._rng.uniform(
                    -cfg.jitter_s, cfg.jitter_s),
            )
            stop_event.wait(delay)
        LOG.info("inject_bot: stopped")


def _as_float(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


class _NoSlack:
    """Notifier for dry runs: any attempt to reach Slack is an error."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"dry run: Slack call {name} refused")


def _summary_dry_run(cfg: InjectBotConfig, end: Optional[str]) -> int:
    """Print the summary for the 24 h ending at ``end`` (default now). Reads
    the results JSONL, the C2 criteria file, journal and cluster CSVs; posts,
    renders and writes nothing."""
    if end is None:
        end_unix = time.time()
    else:
        try:
            end_unix = float(end)
        except ValueError:
            dt = datetime.fromisoformat(end)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            end_unix = dt.timestamp()
    bot = InjectBot(cfg, notifier=_NoSlack(), store=object())
    rows = bot.load_results_since(
        end_unix - (daily_summary.COMPARE_DAYS + 1) * 86400.0)
    summary = bot.build_summary(rows, end_unix)
    print(summary.text)
    print(f"\n[attachment colour {summary.color}: {summary.verdict_line}]")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Hourly injection bot with Slack reporting")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--summary-now", action="store_true",
        help="render + post the 24 h summary immediately and exit")
    parser.add_argument(
        "--once", action="store_true",
        help="run a single injection cycle and exit (smoke test)")
    parser.add_argument(
        "--summary-dry-run", action="store_true",
        help="print the daily summary text that would be posted and exit: "
             "no Slack, no figures, no state written")
    parser.add_argument(
        "--summary-end", default=None,
        help="with --summary-dry-run: window end, ISO UTC "
             "(2026-12-14T16:00) or unix seconds; default now")
    from dsart.x2.opoint_runtime import add_opoint_argument, select_service_config
    add_opoint_argument(parser)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    # x2 (SPEC §10): resolve the op-point once at startup; it picks the
    # config set (incl. this op-point's own bot state file), the width
    # factor and the K family. A switch restarts the bot.
    active, cfg_path = select_service_config(args.config, cli_opoint=args.opoint)
    cfg = InjectBotConfig.from_yaml(cfg_path, active=active)
    LOG.info("inject_bot: op-point %s (k_family %s, %d native/sample, "
             "state %s)", active.opoint_id, cfg.k_family,
             cfg.native_per_search_sample, cfg.state_path)
    if args.summary_dry_run:
        return _summary_dry_run(cfg, args.summary_end)
    if not cfg.enabled and not (args.summary_now or args.once):
        LOG.error(
            "inject_bot: disabled in config (inject_bot.enabled); "
            "refusing to start the loop")
        return 2
    bot = InjectBot(cfg)

    if args.summary_now:
        result = bot.post_daily_summary()
        print(json.dumps(result.get("stats", {}), indent=1, sort_keys=True))
        return 0 if result.get("ok") else 1
    if args.once:
        record = bot.run_cycle()
        print(json.dumps(record, indent=1, sort_keys=True, default=str))
        return 0

    stop_event = threading.Event()

    def _handle_signal(signum: int, frame: Any) -> None:
        LOG.info("inject_bot: received signal %s, shutting down", signum)
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    bot.run_forever(stop_event)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
