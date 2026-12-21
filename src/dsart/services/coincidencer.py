"""C2 (h23 coincidencer) service entry.

Top-level async orchestrator that wires the
:mod:`dsart.coinc` library into one long-running service. Lifted into
``dsart.services.coincidencer`` so systemd's ExecStart can target it
as ``python -u -m dsart.services.coincidencer``.

Lifecycle (matches docs/c1c2/C1C2_DESIGN.md §3):

  1. Parse CLI args, load YAML.
  2. Bind the TCP receiver on ``coinc.bind`` (default 0.0.0.0:11500).
  3. Start two RollingCsvWriter instances (C1 per-row, C2 per-cluster).
  4. Spawn the PlotWorker (ThreadPoolExecutor).
  5. Per accepted C1 batch: push to TimeWindow + CoincidenceGraph,
     evaluate each touched component, on ``dump_all_gpus``:
       - allocate a name (EventNameAllocator);
       - append the hourly C2 CSV row (unconditional audit trail);
       - UDP-broadcast the trigger to the 8 C1 listeners;
       - wait for the cube set. ONLY once all
         ``plot_expected_cube_count`` cubes have landed (2026-06-09):
         create the per-event archive directory, write
         Level2/C2_<name>.csv + Level2/C1_window_<name>.csv +
         Level3/<name>.json, and dispatch the plot job. If the
         deadline (``plot_cube_wait_s``) expires with an incomplete
         set, the event is discarded and any partial cubes/ dir is
         deleted — dumps disabled / rate-capped / under-delivered
         events never leave a directory in candidates/.
  6. Hourly housekeeping: CSV rotation + retention enforcement +
     stale-pending-plot reaper.
  7. SIGHUP → ``CriteriaEvaluator.force_reload``.
  8. SIGTERM / SIGINT → graceful shutdown.
  9. Mon-points export to etcd at ``/mon/c2/h23`` every 5 s.

The service is single-threaded asyncio (plus the plotter
ThreadPoolExecutor); per-connection work serialises through one loop.

CLI mirrors ``search_compute.py`` for operator muscle memory:

  python -u -m dsart.services.coincidencer
      --config /path/to/dsart_search_rt.yaml
      --criteria /path/to/c2_trigger_criteria.yaml
      [--log-level INFO]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import shutil
import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from ..coinc import wire
from ..coinc.annulus_policy import AnnulusPolicy, AnnulusPolicyConfig, annulus_led
from ..coinc.archive import (
    EventArchiveWriter,
    c1_window_fields,
    c2_cluster_fields,
    entry_to_csv_row,
    stats_to_csv_row,
    stats_to_l3_metadata,
)
from ..coinc.broadcast import TriggerBroadcaster, VoltageBroadcaster
from ..coinc.components import CoincidenceGraph
from ..coinc.criteria import CriteriaEvaluator
from ..coinc.csv_rotator import RollingCsvWriter, concat_recent_hourly
from ..coinc.cutout_lifecycle import (
    PARTIAL_POLICY_ARCHIVE,
    PARTIAL_POLICY_DISCARD,
    CutoutConfig,
    CutoutStatusProtocol,
    CutoutTracker,
    build_request,
    check_partial_policy,
    expected_halves,
    products_block,
    read_pending,
    write_pending,
)
from ..coinc.inject_match import (
    DEFAULT_REGISTRY_REFRESH_S as INJECT_REGISTRY_REFRESH_S,
    InjectionMatcher,
)
from ..coinc.names import EventNameAllocator
from ..coinc.plotter import PlotWorker, enqueue_event
from ..coinc.receiver import C1BatchReceiver
from ..coinc.stats import ClusterStats, compute_stats
from ..coinc.veto import (
    ARCSEC_TO_RAD,
    ClusterRateLimiter,
    SiderealVetoRegistry,
    dm_comb_detected,
)
from ..coinc.window import TimeWindow, WindowEntry
from ..common.constants import SPECNUM_PERIOD_US

__all__ = [
    "CoincidencerConfig",
    "CoincidencerService",
    "DumpsGate",
    "DUMPS_ENABLED_KEY",
    "VOLTAGES_ENABLED_KEY",
    "main",
]


_LOG = logging.getLogger("dsart.services.coincidencer")


# ---------------------------------------------------------------------------
# Dumps-enabled etcd gate (M7.4 Phase 6c)
# ---------------------------------------------------------------------------
#
# Operator-controlled runtime kill-switch for UDP dump triggers. The
# dashboard's Control tab writes ``/cmd/c2/dumps_enabled`` as
# ``{"enabled": bool, "ts": float, "actor": str, "reason": str}``; the
# coincidencer consults this key on every classification through the
# small in-process cache implemented below. When ``enabled=False`` C2
# still runs the criteria + writes the per-event archive rows, but
# skips the UDP fan-out into ``broadcast.broadcast_triggers`` AND does
# NOT advance the per-class holdoff timer — so flipping dumps back on
# makes the next match fire immediately rather than being eaten by a
# stale holdoff.
#
# Default (missing key) is fail-OPEN: ``enabled=True``. Any etcd error
# (outage, dropped connection, malformed payload) is also treated as
# enabled — we never want a transient etcd hiccup to silently suppress
# dumps in production. Errors are logged at WARNING rate-limited to
# 1/min so the operator sees the problem in the dashboard without
# flooding the journal.
#
# See ``docs/c1c2/C1C2_DESIGN.md`` §6c for the operational contract.
# ---------------------------------------------------------------------------


#: etcd key the dashboard writes; the coincidencer polls.
DUMPS_ENABLED_KEY: str = "/cmd/c2/dumps_enabled"

#: etcd kill-switch for VOLTAGE dumps (corr-node retention). Separate from
#: the cube dumps gate and fail-CLOSED by default: voltage dumps are a new,
#: expensive (~103 GiB/event) capability that stays dark until an operator
#: explicitly writes ``{"enabled": true}`` here from the dashboard.
VOLTAGES_ENABLED_KEY: str = "/cmd/c2/voltages_enabled"

#: Temporary search mute (elevation calibration slews the dishes): while
#: ``{"until_unix": t, "reason": str, "actor": str}`` has ``t`` in the
#: future, C2 fires NOTHING (no dump, no log_only record, no plot, no
#: event dir). Self-expiring, so a crashed writer cannot leave the search
#: deaf; any etcd error reads as not muted (fail-OPEN).
MUTE_KEY: str = "/cmd/c2/mute"

#: Default cache TTL: 200 ms. Bigger than a single batch's eval time
#: (microseconds) so back-to-back classifications share the same etcd
#: read, but small enough that an operator flip is honoured within
#: ~one ``_housekeep_loop`` tick (~1 Hz).
DEFAULT_DUMPS_CACHE_TTL_S: float = 0.2


class MuteGate:
    """Polled, cached reader of :data:`MUTE_KEY`; fail-OPEN (never mutes on
    an etcd problem) and self-expiring via ``until_unix``."""

    def __init__(self, store: Optional[Any], *, key: str = MUTE_KEY,
                 cache_ttl_s: float = 1.0,
                 now: Optional[Callable[[], float]] = None,
                 wall: Optional[Callable[[], float]] = None) -> None:
        self._store = store
        self._key = str(key)
        self._ttl = float(cache_ttl_s)
        self._now = now if now is not None else time.monotonic
        self._wall = wall if wall is not None else time.time
        self._cached: Optional[dict] = None
        self._cached_at: float = -math.inf
        self.fail_count = 0

    def _doc(self) -> Optional[dict]:
        now = self._now()
        if (now - self._cached_at) < self._ttl:
            return self._cached
        self._cached_at = now
        if self._store is None:
            self._cached = None
            return None
        try:
            doc = self._store.get_dict(self._key)
            self._cached = doc if isinstance(doc, dict) else None
        except Exception:  # noqa: BLE001
            self.fail_count += 1
            self._cached = None
        return self._cached

    def muted(self) -> Tuple[bool, str]:
        """``(muted, reason)``; muted only while ``until_unix`` is in the future."""
        doc = self._doc()
        if not doc:
            return False, ""
        try:
            until = float(doc.get("until_unix", 0.0))
        except (TypeError, ValueError):
            return False, ""
        if self._wall() >= until:
            return False, ""
        return True, str(doc.get("reason") or "muted")


class DumpsGate:
    """Polled etcd cache for the dump-enabled runtime gate.

    Construction is cheap and side-effect free; the first call to
    :meth:`enabled` reads etcd. Subsequent calls within ``cache_ttl_s``
    serve the cached answer.

    All failure modes are fail-OPEN (returns True + logs WARNING on
    the first failure of a window). The coincidencer never sees an
    exception out of :meth:`enabled`.

    Parameters
    ----------
    store:
        A duck-typed DsaStore-like object exposing ``get_dict(key)``.
        ``None`` is allowed (e.g. the dsa_store import failed on
        boot); :meth:`enabled` then permanently returns True.
    key:
        etcd key to poll; defaults to :data:`DUMPS_ENABLED_KEY`.
    cache_ttl_s:
        Maximum age of the cached value before the next
        :meth:`enabled` triggers a re-read.
    now:
        Monotonic clock function; injected by tests to drive the TTL
        deterministically.
    warn_rate_limit_s:
        Minimum interval between WARNING logs on repeated etcd failure
        (default 60 s).
    """

    def __init__(
        self,
        store: Optional[Any],
        *,
        key: str = DUMPS_ENABLED_KEY,
        cache_ttl_s: float = DEFAULT_DUMPS_CACHE_TTL_S,
        now: Optional[Callable[[], float]] = None,
        warn_rate_limit_s: float = 60.0,
        default_enabled: bool = True,
    ) -> None:
        self._store = store
        self._key = str(key)
        self._ttl = float(cache_ttl_s)
        self._now = now if now is not None else time.monotonic
        self._warn_rate_limit_s = float(warn_rate_limit_s)
        # Default applied before the first refresh and on every missing /
        # malformed / etcd-error read. Cube dumps fail-OPEN (True — never
        # silently suppress on a transient etcd hiccup); voltage dumps
        # fail-CLOSED (False — an expensive capability stays dark until the
        # operator explicitly enables it).
        self._default_enabled = bool(default_enabled)
        self._cached_value: bool = bool(default_enabled)
        self._cached_at: float = -math.inf
        self._last_warn_at: float = -math.inf
        self._read_count: int = 0
        self._fail_count: int = 0

    @property
    def key(self) -> str:
        return self._key

    @property
    def cache_ttl_s(self) -> float:
        return self._ttl

    @property
    def read_count(self) -> int:
        return self._read_count

    @property
    def fail_count(self) -> int:
        return self._fail_count

    def enabled(self) -> bool:
        """Return the current dump-enabled state (cached)."""
        now = self._now()
        if (now - self._cached_at) < self._ttl:
            return self._cached_value
        self._refresh(now=now)
        return self._cached_value

    def invalidate(self) -> None:
        """Force the next :meth:`enabled` call to re-read etcd."""
        self._cached_at = -math.inf

    def _refresh(self, *, now: float) -> None:
        self._read_count += 1
        if self._store is None:
            self._cached_value = self._default_enabled
            self._cached_at = now
            return
        try:
            doc = self._store.get_dict(self._key)
        except Exception as exc:  # noqa: BLE001
            self._fail_count += 1
            self._cached_value = self._default_enabled   # fail to default
            self._cached_at = now
            if (now - self._last_warn_at) > self._warn_rate_limit_s:
                _LOG.warning(
                    "gate(%s): etcd read failed (%s); falling back to "
                    "default_enabled=%s",
                    self._key, exc, self._default_enabled,
                )
                self._last_warn_at = now
            return
        if isinstance(doc, Mapping) and "enabled" in doc:
            self._cached_value = bool(doc["enabled"])
        else:
            # Missing / malformed payload — fall back to the default.
            self._cached_value = self._default_enabled
        self._cached_at = now


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CoincidencerConfig:
    bind_host: str = "0.0.0.0"
    bind_port: int = 11500

    window_s: float = 5.0
    csv_retention_hours: int = 48
    csv_dir_c1: Path = Path("/dataz/dsa110/operations/C1/cluster_output")
    csv_dir_c2: Path = Path("/dataz/dsa110/operations/C2/cluster_output")
    #: M7.6: write the per-candidate C1 hiplot CSV. Default off — the C1
    #: row volume is large and rarely useful (every received candidate,
    #: including late arrivals). C2 cluster rows + the rolling 24h C2 view
    #: are the operator-facing hiplot surfaces.
    write_c1_csv: bool = False
    #: M7.6: hours of C2 cluster history to expose as a single rolling
    #: ``c2_last24h.csv`` (concatenation of the recent hourly C2 CSVs) so
    #: the C2 hiplot always shows ~the last day in one experiment. 0
    #: disables the rolling file.
    c2_rolling_window_hours: int = 24
    event_archive_root: Path = Path("/dataz/dsa110/candidates")
    trigger_criteria_path: Path = Path(
        "/home/ubuntu/vikram/dev/dsa110-rt/configs/c2_trigger_criteria.yaml"
    )

    dump_broadcast_port_base: int = 11227
    dump_broadcast_hosts: Mapping[int, str] = field(default_factory=dict)

    # Voltage-dump broadcast to the 16 corr nodes (NEW). The voltage
    # trigger is gated separately from cubes: it fires only when
    # ``/cmd/c2/voltages_enabled`` is true (default-CLOSED) AND the event
    # is not an injection. Empty ``voltage_broadcast_hosts`` disables the
    # voltage path entirely (no broadcaster is constructed).
    voltage_broadcast_port: int = 11229
    voltage_broadcast_hosts: Mapping[int, str] = field(default_factory=dict)
    voltages_enabled_key: str = VOLTAGES_ENABLED_KEY

    plotter_n_workers: int = 2
    plotter_per_event_timeout_s: float = 30.0
    plotter_use_process_pool: bool = True
    """2026-05-30 resilience: render plots in a separate PROCESS, not a
    thread. Plotting touches ~855 MB cubes + matplotlib (both GIL-heavy);
    in a ThreadPoolExecutor that work serialises against the single
    asyncio event loop in THIS process and can starve the C1 receiver —
    the observed failure mode where a dump storm (one noisy high-DM half
    matching ``bright_pulsar`` every 5 s) wedged the loop for ~34 min and
    flatlined C1->C2. A ProcessPoolExecutor isolates that CPU/IO so the
    receiver always drains its sockets. Set false to fall back to threads
    (e.g. in restricted sandboxes where fork/spawn is unavailable)."""

    # 2026-05-30 dump-rate cap: bound how often a dump-class trigger can
    # fire a full 8-GPU broadcast, regardless of candidate volume, so a
    # single persistently-noisy source cannot drive a cube-dump storm
    # (the proximate cause of the C2 stall). 0 disables the cap.
    dump_rate_max_per_window: int = 6
    dump_rate_window_s: float = 60.0

    # 2026-06-14 C2 cluster-rate limiter (RFI-storm guard). Counts EVERY
    # cluster the coincidencer evaluates (fleet-wide) in a sliding
    # window; when the count reaches ``cluster_rate_max`` the sky is in
    # an RFI storm and dump-triggering actions are suppressed until the
    # rate falls back under the cap. 0 disables.
    cluster_rate_window_s: float = 60.0
    cluster_rate_max: int = 100

    # 2026-06-14 sidereal (l, m) registry veto. Positions that keep
    # producing dump-eligible clusters are almost always stationary RFI /
    # continuum sources (real FRBs do not repeat at a fixed l,m). After
    # ``sidereal_veto_min_hits`` dump-eligible clusters land within
    # ``sidereal_veto_tol_arcsec`` spanning ``sidereal_veto_min_span_s``,
    # the position is vetoed for ``sidereal_veto_expiry_s`` (rolling off
    # the last hit). The registry persists to / loads from etcd so it
    # survives a C2 restart, is published for the sky-monitor display,
    # and is clearable from the dashboard Control tab.
    #
    # tol default 90" = 2 px at the new 45" Tee image scale (the spec's
    # "~50\" / 2-px" was 2 px at the legacy ~25.6" grid; 2 px is the
    # physically-motivated value and tracks the ~1-px centroid jitter of
    # a stationary source).
    sidereal_veto_enabled: bool = True
    sidereal_veto_tol_arcsec: float = 90.0
    sidereal_veto_min_hits: int = 3
    sidereal_veto_min_span_s: float = 60.0
    sidereal_veto_expiry_s: float = 86400.0
    sidereal_veto_cnf_key: str = "/cnf/c2/sidereal_vetos"
    sidereal_veto_mon_key: str = "/mon/c2/sidereal_vetos"
    sidereal_veto_clear_key: str = "/cmd/c2/sidereal_vetos_clear"

    # 2026-06-15 broadband-RFI ("DM comb") veto. Impulsive terrestrial
    # signals deposit power at every dispersion delay, lighting up many
    # trial DMs at the SAME (l, m) and time. Because the firing trials are
    # often non-adjacent, the time-only clusterer splits them into several
    # separate clusters, so the per-cluster dm_iqr cap never sees the full
    # spread. At dump time we scan the clusters currently in the C2 window:
    # if >= dm_comb_min_clusters of them sit within dm_comb_lm_tol_arcsec
    # (box) and dm_comb_dt_s of the candidate and their DM span exceeds
    # dm_comb_dm_span_min_pc_cc, the dump is suppressed as a comb fragment.
    # A single-DM repeater (pulsar) is safe: its clusters share ~one DM so
    # the span gate never trips. 0 min_clusters disables.
    dm_comb_veto_enabled: bool = True
    dm_comb_lm_tol_arcsec: float = 90.0
    dm_comb_dt_s: float = 2.0
    dm_comb_min_clusters: int = 3
    dm_comb_dm_span_min_pc_cc: float = 300.0

    # gridkern Phase R fan-beam annulus (x2/fu-annulus): the C2 cap / hold /
    # broadband veto for annulus rows and RING-LED clusters (peak member an
    # annulus row; coinc/annulus_policy.py; YAML block ``coinc.annulus``).
    # Inert until a search half runs --annulus emit.
    annulus: AnnulusPolicyConfig = field(default_factory=AnnulusPolicyConfig)

    # Event-name allocator config.
    etcd_lastname_key: str = "/mon/corr/1/trigger"
    event_pkg_path: Optional[Path] = Path(
        "/home/ubuntu/proj/dsa110-shell/dsa110-event"
    )
    name_allocator_offline: bool = False

    # Plot dispatcher (how long to wait for cubes before plotting).
    plot_cube_wait_s: float = 60.0
    plot_dispatch_poll_s: float = 5.0
    plot_expected_cube_count: int = 8

    # x2 (docs/x2/downstream_inventory.md D1): archive schema 1 writes
    # today's CSV columns + Level3 keys byte-for-byte; 2 appends the sample
    # unit + peak provenance (sample_period_us, width_ms, dm_peak, ...).
    # ``opoint`` is the op-point label recorded at schema 2 ("1x"/"2x").
    archive_schema: int = 1
    opoint: str = ""
    # x2 D6 (docs/x2/downstream_inventory.md §3.5). All defaults = today.
    #: ``coinc.cutout``: the 2x on-demand cutout lifecycle (off = cube path).
    cutout: CutoutConfig = field(default_factory=CutoutConfig)
    #: What an event with an incomplete product set becomes at the
    #: deadline: "discard" (today: rmtree, 1x default) or "archive"
    #: (Level3 written with products.status=incomplete; never deleted).
    #: The cutout lifecycle always archives. 1x≠: needs sign-off for 1x.
    partial_event_policy: str = "discard"
    #: Search sample period assumed when a peak member's batch header is
    #: unusable (voltage-dump specnum fallback). 1048.576 = today's x16.
    fallback_sample_period_us: float = 1048.576
    #: Never dump the same cluster twice: suppress a dump whose cluster
    #: contains a member of an already-dumped event (the class-holdoff
    #: fall-through duplicate). 1x≠ flag, default off.
    dedupe_fired_clusters: bool = False
    #: Inject-matcher time gate in SECONDS, applied with each C1 row's own
    #: sample period (x2: 4.294967296 reproduces today's 4096 x 1.05 ms).
    #: None = today's fixed 4096-sample gate.
    inject_specnum_tol_s: Optional[float] = None
    #: SPEC §10 (set from the resolved op-point at startup, not the YAML):
    #: the selection and the active record's plan_id ("0x..."); C2 refuses
    #: to run its cutout lifecycle on a plan with a different plan_id.
    opoint_selection: str = ""
    active_plan_id: str = ""

    # Mon-points export.
    mon_etcd_key: str = "/mon/c2/h23"
    mon_publish_interval_s: float = 5.0

    # Galactic-DM discriminant (added 2026-05-27).
    # The C2 service polls /mon/array/gal_dm (written by
    # declination.service on h23 from NE2001) every
    # gal_dm_poll_interval_s seconds and threads the value through
    # compute_stats so trigger classes can gate on the
    # ``dm_galactic_fraction_*`` predicates. Set
    # ``gal_dm_max_los_override`` to a positive number to pin the
    # value (useful for offline replay tests or when the etcd
    # pointing path is dark).
    gal_dm_etcd_key: str = "/mon/array/gal_dm"
    gal_dm_poll_interval_s: float = 30.0
    gal_dm_max_los_override: Optional[float] = None

    # Array pointing declination (deg), snapshotted into every event's
    # Level3 ``c2.pointing_dec_deg`` at archive time (data-provenance
    # gap fix, 2026-07-15). The l/m image offsets are RELATIVE to this
    # pointing, and the live etcd key is overwritten (no history) on
    # every re-point, so without a per-event snapshot a historical
    # event's absolute RA/Dec is unrecoverable. Same key C3 reads for
    # the bbproc beamform (filterbank.dec_key); keep the default aligned.
    pointing_dec_etcd_key: str = "/mon/array/dec"
    gal_dm_max_age_s: float = 600.0

    # Startup trigger-grace window (M7.4 Phase 8c, 2026-05-29). For this
    # many seconds after the FIRST C1 batch arrives, C2 evaluates
    # coincidences as usual but SUPPRESSES the trigger action (no UDP
    # dump fan-out, no log_only record, no plot) and counts the would-be
    # triggers in ``triggers_startup_grace``. Rationale: the corr-side
    # RFI bandpass-outlier excisor is bypassed during its cold-start
    # warmup (``RFI_BANDPASS_WARMUP_CUBES_DEFAULT ≈ 1118 cubes ≈ 5·τ_B ≈
    # 150 s`` at the canonical τ_B=30 s). During that window persistent
    # narrowband RFI leaks into the gridded cubes and the search detector
    # fires on it — but the warmup state is collapsed to a boolean
    # validity mask at the search RX boundary, so those candidates reach
    # C2 UNFLAGGED (NOISE_WARMUP only covers the search-side Layer-2 σ_k
    # burn-in, ~4 s). This produced the observed ~3-minute post-restart
    # burst (437 rows / 150 false log_only triggers in the first 3 min,
    # then ~0/min steady state, with rows_warmup_drop=0). The grace
    # window is keyed on the first CANDIDATE-bearing batch (not C2 start,
    # and explicitly NOT the continuous 0-row heartbeats idle halves now
    # send) so it tracks the fleet's synchronized utc_start RFI warmup,
    # and is set ONCE (never re-armed on reconnects). Default 180 s >
    # the ~150 s RFI warmup. Set to 0 to disable.
    startup_grace_s: float = 180.0

    # 2026-07-21 C2 ingest queue (drain-collapse guard). Historically the
    # C1BatchReceiver awaited the heavy per-batch processing (window +
    # O(N^2) graph age-out + cluster eval) INLINE on the socket-reader
    # coroutine. During a candidate storm (bright-burst sidelobes / RFI
    # floods) each batch took long enough that the single asyncio loop
    # could no longer drain the TCP sockets at the offered C1 rate
    # (~1.1 batch/s serviced vs ~5/s offered per node-half). The kernel
    # recv buffers then backpressured the search-side c1_emit, whose OWN
    # bounded outbound queue (c1.queue_depth, default 16) silently dropped
    # whole C1 batches (counted only as c1_emit.batches_dropped, invisible
    # on the /mon/c2 surface). On 2026-07-21T20:36:55Z a 112.75-sigma
    # injection's primary batch was lost this way.
    #
    # Fix: decouple receive from process with a bounded in-process queue
    # drained by a dedicated worker, so the receiver always drains its
    # sockets fast (removing the backpressure that caused the upstream
    # drops). If C2 STILL cannot keep up and this queue overflows, drops
    # are now (a) counted (ingest_batches_dropped) and rate-limited
    # WARNING-logged with the dropped batch's max SNR, and (b) governed by
    # a top-N-by-max-SNR admission policy: a batch whose max SNR exceeds
    # ``priority_snr`` is never dropped in favour of a dimmer queued batch
    # — the lowest-max-SNR queued batch is evicted instead. A dropped
    # batch that itself exceeds ``priority_snr`` is logged at ERROR every
    # time (detection-critical loss).
    ingest_queue_depth: int = 512
    priority_snr: float = 30.0

    # 2026-07-21 late-priority rescue. A C1 row whose mjd is already below
    # the TimeWindow cutoff on arrival is inserted then immediately aged
    # out ("late arrival", coincidencer.py ~L1330) and NEVER graph-added:
    # the inject matcher still runs on it (so a match is recorded) but it
    # can never form a cluster or trigger a dump. That path is SILENT
    # (counter rows_late_drop only). Incident 2026-07-21 21:05: an
    # le_w64_r3 111.75 sigma injection was matched but never clustered
    # because a transient C2 event-loop stall (in-process plotter
    # waterfall reduce, ~20 s) burst-drained the sockets per-connection,
    # advancing the window anchor on one connection before the primary's
    # batch was processed, so it landed >5 s (window_s) behind the cutoff.
    # When rescue_late_priority is True, a late arrival whose SNR >=
    # priority_snr is RE-ADMITTED to the window with its mjd clamped to
    # the current cutoff (so it lives ~window_s longer at the window tail
    # WITHOUT moving the anchor) and graph-added, so it is still clustered
    # and can trigger — a slightly-stale bright component is vastly better
    # than a silently-lost FRB. Graph membership still mirrors window
    # membership (the clamped entry ages out normally later). Dim late
    # arrivals are dropped-and-counted exactly as before. Every late drop
    # of a >= priority_snr row is WARNING-logged either way (never silent).
    # Set False to restore the exact pre-2026-07-21 late-drop behaviour.
    rescue_late_priority: bool = True

    @classmethod
    def from_yaml(cls, path: Path, *, override: Optional[Mapping[str, Any]] = None
                 ) -> "CoincidencerConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        coinc = doc.get("coinc", {}) or {}
        if override:
            coinc = {**coinc, **override}
        # x2: at a 2x op-point (resolved at startup, SPEC §10) the 2x
        # behaviours default ON; any explicit key still wins. At 1x every
        # default below is today's.
        is2x = str(coinc.get("opoint") or "").startswith("2x")
        bind = coinc.get("bind", {}) or {}
        dump = coinc.get("dump_broadcast", {}) or {}
        volt = coinc.get("voltage_broadcast", {}) or {}
        plotter = coinc.get("plotter", {}) or {}
        hosts_raw = dump.get("hosts", {}) or {}
        hosts: Dict[int, str] = {int(k): str(v) for k, v in hosts_raw.items()}
        volt_hosts_raw = volt.get("hosts", {}) or {}
        volt_hosts: Dict[int, str] = {
            int(k): str(v) for k, v in volt_hosts_raw.items()
        }
        return cls(
            bind_host=str(bind.get("host", "0.0.0.0")),
            bind_port=int(bind.get("port", 11500)),
            window_s=float(coinc.get("window_s", 5.0)),
            csv_retention_hours=int(coinc.get("csv_retention_hours", 48)),
            csv_dir_c1=Path(coinc.get(
                "csv_dir_c1",
                "/dataz/dsa110/operations/C1/cluster_output",
            )),
            csv_dir_c2=Path(coinc.get(
                "csv_dir_c2",
                "/dataz/dsa110/operations/C2/cluster_output",
            )),
            write_c1_csv=bool(coinc.get("write_c1_csv", False)),
            c2_rolling_window_hours=int(
                coinc.get("c2_rolling_window_hours", 24)
            ),
            event_archive_root=Path(coinc.get(
                "event_archive_root", "/dataz/dsa110/candidates",
            )),
            trigger_criteria_path=Path(coinc.get(
                "trigger_criteria_path",
                "/home/ubuntu/vikram/dev/dsa110-rt/configs/c2_trigger_criteria.yaml",
            )),
            dump_broadcast_port_base=int(dump.get("port_base", 11227)),
            dump_broadcast_hosts=hosts,
            voltage_broadcast_port=int(volt.get("port", 11229)),
            voltage_broadcast_hosts=volt_hosts,
            voltages_enabled_key=str(
                volt.get("enabled_key", VOLTAGES_ENABLED_KEY)
            ),
            plotter_n_workers=int(plotter.get("n_workers", 2)),
            plotter_per_event_timeout_s=float(
                plotter.get("per_event_timeout_s", 30.0),
            ),
            plotter_use_process_pool=bool(
                plotter.get("use_process_pool", True),
            ),
            dump_rate_max_per_window=int(
                coinc.get("dump_rate_max_per_window", 6),
            ),
            dump_rate_window_s=float(
                coinc.get("dump_rate_window_s", 60.0),
            ),
            cluster_rate_window_s=float(
                coinc.get("cluster_rate_window_s", 60.0),
            ),
            cluster_rate_max=int(coinc.get("cluster_rate_max", 100)),
            sidereal_veto_enabled=bool(
                coinc.get("sidereal_veto_enabled", True),
            ),
            sidereal_veto_tol_arcsec=float(
                coinc.get("sidereal_veto_tol_arcsec", 90.0),
            ),
            sidereal_veto_min_hits=int(
                coinc.get("sidereal_veto_min_hits", 3),
            ),
            sidereal_veto_min_span_s=float(
                coinc.get("sidereal_veto_min_span_s", 60.0),
            ),
            sidereal_veto_expiry_s=float(
                coinc.get("sidereal_veto_expiry_s", 86400.0),
            ),
            sidereal_veto_cnf_key=str(coinc.get(
                "sidereal_veto_cnf_key", "/cnf/c2/sidereal_vetos",
            )),
            sidereal_veto_mon_key=str(coinc.get(
                "sidereal_veto_mon_key", "/mon/c2/sidereal_vetos",
            )),
            sidereal_veto_clear_key=str(coinc.get(
                "sidereal_veto_clear_key", "/cmd/c2/sidereal_vetos_clear",
            )),
            dm_comb_veto_enabled=bool(
                coinc.get("dm_comb_veto_enabled", True),
            ),
            dm_comb_lm_tol_arcsec=float(
                coinc.get("dm_comb_lm_tol_arcsec", 90.0),
            ),
            dm_comb_dt_s=float(coinc.get("dm_comb_dt_s", 2.0)),
            dm_comb_min_clusters=int(
                coinc.get("dm_comb_min_clusters", 3),
            ),
            dm_comb_dm_span_min_pc_cc=float(
                coinc.get("dm_comb_dm_span_min_pc_cc", 300.0),
            ),
            annulus=AnnulusPolicyConfig.from_mapping(coinc.get("annulus")),
            etcd_lastname_key=str(coinc.get(
                "etcd_lastname_key", "/mon/corr/1/trigger",
            )),
            event_pkg_path=(
                Path(coinc["event_pkg_path"])
                if coinc.get("event_pkg_path") else None
            ),
            name_allocator_offline=bool(
                coinc.get("name_allocator_offline", False),
            ),
            plot_cube_wait_s=float(coinc.get("plot_cube_wait_s", 60.0)),
            plot_dispatch_poll_s=float(
                coinc.get("plot_dispatch_poll_s", 5.0),
            ),
            plot_expected_cube_count=int(
                coinc.get("plot_expected_cube_count", 8),
            ),
            archive_schema=int(coinc.get("archive_schema", 2 if is2x else 1)),
            opoint=str(coinc.get("opoint", "") or ""),
            cutout=CutoutConfig.from_mapping(
                coinc.get("cutout"), default_enabled=is2x),
            partial_event_policy=check_partial_policy(
                coinc.get("partial_event_policy",
                          PARTIAL_POLICY_ARCHIVE if is2x
                          else PARTIAL_POLICY_DISCARD)),
            fallback_sample_period_us=float(
                coinc.get("fallback_sample_period_us",
                          524.288 if is2x else 1048.576)),
            dedupe_fired_clusters=bool(
                coinc.get("dedupe_fired_clusters", False)),
            opoint_selection=str(coinc.get("opoint_selection", "") or ""),
            active_plan_id=str(coinc.get("active_plan_id", "") or ""),
            inject_specnum_tol_s=(
                float(coinc["inject_specnum_tol_s"])
                if coinc.get("inject_specnum_tol_s") is not None
                else (4.294967296 if is2x else None)),
            mon_etcd_key=str(coinc.get("mon_etcd_key", "/mon/c2/h23")),
            mon_publish_interval_s=float(
                coinc.get("mon_publish_interval_s", 5.0),
            ),
            gal_dm_etcd_key=str(coinc.get(
                "gal_dm_etcd_key", "/mon/array/gal_dm",
            )),
            pointing_dec_etcd_key=str(coinc.get(
                "pointing_dec_etcd_key", "/mon/array/dec",
            )),
            gal_dm_poll_interval_s=float(
                coinc.get("gal_dm_poll_interval_s", 30.0),
            ),
            gal_dm_max_los_override=(
                float(coinc["gal_dm_max_los_override"])
                if coinc.get("gal_dm_max_los_override") is not None
                else None
            ),
            gal_dm_max_age_s=float(
                coinc.get("gal_dm_max_age_s", 600.0),
            ),
            startup_grace_s=float(coinc.get("startup_grace_s", 180.0)),
            ingest_queue_depth=int(coinc.get("ingest_queue_depth", 512)),
            priority_snr=float(coinc.get("priority_snr", 30.0)),
            rescue_late_priority=bool(
                coinc.get("rescue_late_priority", True),
            ),
        )


# ---------------------------------------------------------------------------
# Mon-points etcd wrapper (mockable, exactly like other dsart services)
# ---------------------------------------------------------------------------


class _StoreWrapper:
    """Thin DsaStore wrapper; falls back to a no-op when etcd is gone."""

    def __init__(self, mock: Optional[Any] = None) -> None:
        if mock is not None:
            self._store = mock
            self._available = True
            return
        try:
            from dsautils.dsa_store import DsaStore  # noqa: WPS433
            self._store = DsaStore()
            self._available = True
        except Exception as exc:  # noqa: BLE001
            _LOG.warning(
                "DsaStore unavailable (%s); mon-points export disabled",
                exc,
            )
            self._store = None
            self._available = False

    @property
    def available(self) -> bool:
        return self._available and self._store is not None

    def put_dict(self, key: str, value: Mapping[str, Any]) -> None:
        if not self._available or self._store is None:
            return
        try:
            self._store.put_dict(key, dict(value))
        except Exception:  # noqa: BLE001
            _LOG.exception("etcd put_dict(%s) failed", key)

    def get_dict(self, key: str) -> Optional[Mapping[str, Any]]:
        """Best-effort etcd read; returns None on outage / missing key.

        Used by the galactic-DM poll loop (which expects to fail
        silently when /mon/array/gal_dm hasn't been written yet on a
        cold boot).
        """
        if not self._available or self._store is None:
            return None
        try:
            return self._store.get_dict(key)
        except Exception:  # noqa: BLE001
            _LOG.exception("etcd get_dict(%s) failed", key)
            return None

    def get_etcd(self) -> Any:
        """Passthrough to the underlying ``DsaStore.get_etcd()`` so
        consumers needing the raw ``etcd3`` client (e.g.
        :class:`dsart.coinc.inject_match.InjectionMatcher` walking the
        ``/cnf/inject/active/`` prefix) can use it.

        Raises ``RuntimeError`` when etcd is unavailable so the caller
        can fall back to a degraded mode (the matcher counts this as
        a refresh failure).
        """
        if not self._available or self._store is None:
            raise RuntimeError("etcd unavailable")
        return self._store.get_etcd()


# ---------------------------------------------------------------------------
# Pending plot bookkeeping
# ---------------------------------------------------------------------------


@dataclass
class _PendingPlot:
    """One in-flight ``dump_all_gpus`` event awaiting its cube set.

    2026-06-09: this now carries everything needed to write the
    per-event archive directory AFTER the full cube set lands, so
    ``/dataz/dsa110/candidates/<name>/`` is only ever created for
    events whose cubes all arrived (no dirs at all when dumping is
    off / rate-capped / the fleet under-delivers).
    """

    event_name: str
    submitted_at_monotonic: float
    stats: ClusterStats
    members: Tuple[WindowEntry, ...]
    trigger_class_name: str = ""
    trigger_action: str = ""
    trigger_holdoff_s: float = 0.0
    #: id(member) → inj_id labels, computed at fire time (the inject
    #: registry is time-sensitive; matching later would miss).
    member_inj_ids: Dict[int, str] = field(default_factory=dict)
    # -- x2 cutout lifecycle (``mode == "cutouts"``) --------------------
    mode: str = "cubes"
    expected_halves: Tuple[Tuple[int, int], ...] = ()
    request: Optional[wire.CutoutRequest] = None
    #: Level3 doc without ``products`` (persisted; lets a restarted C2
    #: finalise an event whose stats/members it no longer holds).
    l3_draft: Optional[Dict[str, Any]] = None
    fired_unix: float = 0.0


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


#: Fallback specnums-per-search-sample when the peak member's batch
#: header is unusable (production t_int_search = 1048.576 us / 65.536).
_SPECNUM_FACTOR_FALLBACK = 16


def _load_cutout_plan(path: Optional[Path]) -> Optional[Any]:
    """The deployed DM plan (v3 tiered, or v2) for the cutout lifecycle;
    None (logged) when absent/unreadable -- C2 must keep running."""
    if path is None:
        return None
    try:
        from ..x2.plan import load_any_plan   # numpy-only, no torch
        return load_any_plan(path)
    except Exception as exc:  # noqa: BLE001
        _LOG.error("cutout lifecycle: cannot load DM plan %s: %r", path, exc)
        return None


def _plan_fine_resolver(plan: Any):
    """``dm_idx_global -> (coarse, tier)`` for a tiered plan, else None."""
    f2c = getattr(plan, "fine_to_coarse", None)
    tier = getattr(plan, "fine_tier", None)
    if f2c is None or tier is None:
        return None

    def _resolve(f: int) -> Tuple[int, int]:
        if f < 0:
            raise IndexError(f)
        return int(f2c[f]), int(tier[f])

    return _resolve


def search_to_snap_specnum(event_specnum: int,
                           sample_period_us: float,
                           fallback_factor: int = _SPECNUM_FACTOR_FALLBACK,
                           ) -> int:
    """Convert a C1 search-sample specnum to SNAP specnums (65.536 us).

    The factor comes from the peak member's own C1 batch header
    (``WindowEntry.sample_period_us``), NOT from a compile-time
    constant: with t_int_search = 524.288 us the factor is 8, at the
    production 1048.576 us it is 16 — a fixed x16 stages 0 blocks the
    moment the op-point changes (VOLTAGE_DUMP_TIMING_FIX.md §4).
    Guards fall back to the production factor rather than raising:
    this path runs inside the trigger flow and must never break the
    cube dump. ``fallback_factor`` (x2) is the op-point's own factor
    (``coinc.fallback_sample_period_us`` / 65.536: 16 at 1x, 8 at 2x) so
    a malformed 2x header can never stage the window at twice the
    specnum.
    """
    factor = int(fallback_factor)
    if sample_period_us > 100.0:      # excludes heartbeat placeholder 1.0
        cand = round(sample_period_us / SPECNUM_PERIOD_US)
        if cand >= 1 and abs(cand * SPECNUM_PERIOD_US
                             - sample_period_us) < 1e-6:
            factor = int(cand)
        else:
            _LOG.warning(
                "sample_period_us=%.6f is not an integer multiple of the "
                "specnum period %.3f us — falling back to factor %d",
                sample_period_us, SPECNUM_PERIOD_US, factor)
    else:
        _LOG.warning(
            "peak sample_period_us=%.3f unusable — falling back to "
            "factor %d", sample_period_us, factor)
    return int(event_specnum) * factor


@dataclass
class _QueuedBatch:
    """A C1 batch waiting in the C2 ingest queue.

    ``max_snr`` is the max SNR over the batch's candidate rows (or
    ``-1.0`` for a 0-row heartbeat) and drives the priority-admission
    policy on overflow. ``seq`` is a monotonically-increasing arrival
    sequence used both to preserve FIFO processing order and to break
    ties deterministically when choosing an eviction victim.
    """

    batch: "wire.C1Batch"
    peer_repr: str
    max_snr: float
    seq: int


class CoincidencerService:
    """C2 orchestrator. Construct, then call :meth:`run`."""

    #: Seconds after an incomplete-event discard before the partial
    #: dir is checked (and removed) once more — covers straggler cube
    #: rsyncs that land just after the deadline cleanup.
    _DISCARD_RESWEEP_S: float = 300.0

    def __init__(
        self,
        config: CoincidencerConfig,
        *,
        mon_store: Optional[Any] = None,
        name_allocator: Optional[EventNameAllocator] = None,
        broadcaster: Optional[TriggerBroadcaster] = None,
        voltage_broadcaster: Optional[VoltageBroadcaster] = None,
        dumps_gate: Optional[DumpsGate] = None,
        voltages_gate: Optional[DumpsGate] = None,
        inject_matcher: Optional[InjectionMatcher] = None,
    ) -> None:
        self._config = config

        self._window = TimeWindow(window_s=config.window_s)
        self._graph = CoincidenceGraph()
        # x2: the op-point picks its ``opoints.<id>`` section of the
        # criteria file (and keeps it on hot reload); "" = top level.
        self._criteria = CriteriaEvaluator(
            config.trigger_criteria_path, opoint=config.opoint or None,
        )
        # Voltage-dump specnum fallback factor (x16 at today's default).
        self._specnum_fallback_factor = max(1, int(round(
            float(config.fallback_sample_period_us) / SPECNUM_PERIOD_US)))

        # M7.6: the per-candidate C1 hiplot CSV is opt-in (large + rarely
        # useful). Default off — see ``CoincidencerConfig.write_c1_csv``.
        self._c1_csv: Optional[RollingCsvWriter] = (
            RollingCsvWriter(
                config.csv_dir_c1, "c1",
                c1_window_fields(config.archive_schema),
                retention_hours=config.csv_retention_hours,
            )
            if config.write_c1_csv
            else None
        )
        self._c2_csv = RollingCsvWriter(
            config.csv_dir_c2, "c2",
            c2_cluster_fields(config.archive_schema),
            retention_hours=config.csv_retention_hours,
        )

        # x2 cutout lifecycle (off unless coinc.cutout.enabled): the
        # deployed tiered plan gives the expected halves (owner map), the
        # plan_id carried by requests and the fine -> (coarse, tier)
        # resolver for the archived C1 rows.
        self._cutout_plan: Optional[Any] = None
        self._cutout_plan_id = 0
        fine_resolver = None
        if config.cutout.enabled:
            self._cutout_plan = _load_cutout_plan(config.cutout.plan_path)
            if self._cutout_plan is not None:
                self._cutout_plan_id = int(
                    getattr(self._cutout_plan, "plan_id", 0) or 0)
                fine_resolver = _plan_fine_resolver(self._cutout_plan)
                want = str(config.active_plan_id or "")
                have = f"0x{self._cutout_plan_id:016x}"
                if want and want.lower() != have:
                    # SPEC §10 plan check: never run on a plan the active
                    # op-point record does not name.
                    raise RuntimeError(
                        f"cutout plan {config.cutout.plan_path} has plan_id "
                        f"{have}, /cnf/opoint says {want}")
        self._archive = EventArchiveWriter(
            config.event_archive_root,
            schema=config.archive_schema,
            opoint=config.opoint,
            fine_index_resolver=fine_resolver,
        )

        self._broadcaster = broadcaster or TriggerBroadcaster(
            config.dump_broadcast_hosts,
            port_base=config.dump_broadcast_port_base,
        )

        # x2 cutout request / ack / resend tracking + expected halves.
        self._cutout_tracker: Optional[CutoutTracker] = None
        self._cutout_expected: Tuple[Tuple[int, int], ...] = ()
        self._cutout_status_transport: Optional[Any] = None
        #: finalised cutout events still accepting late manifests:
        #: name -> (finalised monotonic, products block as written)
        self._finalised_cutouts: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._cutout_request_seq = int(time.time()) & 0x7FFFFFFF
        if config.cutout.enabled:
            self._cutout_tracker = CutoutTracker(
                self._broadcaster.send_to, config.cutout)
            if self._cutout_plan is not None:
                self._cutout_expected = tuple(
                    expected_halves(self._cutout_plan))
            else:
                self._cutout_expected = tuple(
                    (int(sid), g)
                    for sid in sorted(config.dump_broadcast_hosts)
                    for g in (0, 1)
                )
                _LOG.warning(
                    "cutout lifecycle without a readable tiered plan "
                    "(coinc.cutout.plan_path=%s): expecting every dump "
                    "host x 2 halves, plan_id 0 (halves skip the check)",
                    config.cutout.plan_path,
                )
        # dedupe_fired_clusters: member keys of dumped clusters -> mono.
        self._fired_member_keys: Dict[Tuple[int, int, int, int, int], float] = {}

        # Voltage broadcaster (NEW). Only constructed when corr hosts are
        # configured; otherwise the voltage path is fully disabled and
        # ``_fire`` skips it. Tests can inject a fake.
        self._voltage_broadcaster: Optional[VoltageBroadcaster]
        if voltage_broadcaster is not None:
            self._voltage_broadcaster = voltage_broadcaster
        elif config.voltage_broadcast_hosts:
            self._voltage_broadcaster = VoltageBroadcaster(
                config.voltage_broadcast_hosts,
                port=config.voltage_broadcast_port,
            )
        else:
            self._voltage_broadcaster = None

        self._allocator = name_allocator or EventNameAllocator(
            etcd_key=config.etcd_lastname_key,
            event_pkg_path=config.event_pkg_path,
            offline=config.name_allocator_offline,
        )

        self._plot_worker = PlotWorker(
            max_workers=config.plotter_n_workers,
            per_event_timeout_s=config.plotter_per_event_timeout_s,
            use_process_pool=config.plotter_use_process_pool,
        )
        self._pending_plots: Dict[str, _PendingPlot] = {}
        # Names discarded for an incomplete cube set, re-swept once
        # more after _DISCARD_RESWEEP_S in case a straggler rsync
        # re-created the partial dir after the deadline cleanup.
        self._discarded_events: Dict[str, float] = {}
        # 2026-05-30 dump-rate cap: monotonic timestamps of recent dump
        # broadcasts, trimmed to the rolling window on each check.
        self._dump_fire_times: List[float] = []

        # 2026-06-14 C2 cluster-rate limiter (RFI-storm guard): counts
        # every evaluated cluster fleet-wide in a sliding window.
        self._cluster_rate = ClusterRateLimiter(
            window_s=config.cluster_rate_window_s,
            max_clusters=config.cluster_rate_max,
        )
        # Annulus rows / ring-led clusters (coinc/annulus_policy.py).
        self._annulus = AnnulusPolicy(config.annulus)

        # 2026-06-14 sidereal (l, m) registry veto.
        self._veto = SiderealVetoRegistry(
            tol_rad=config.sidereal_veto_tol_arcsec * ARCSEC_TO_RAD,
            min_hits=config.sidereal_veto_min_hits,
            min_span_s=config.sidereal_veto_min_span_s,
            expiry_s=config.sidereal_veto_expiry_s,
        )
        self._veto_published_gen: int = -1
        self._veto_clear_ts_applied: float = 0.0

        self._mon_store = _StoreWrapper(mock=mon_store)

        # Load any persisted veto registry so it survives a C2 restart.
        try:
            doc = self._mon_store.get_dict(config.sidereal_veto_cnf_key)
            n_loaded = self._veto.load_payload(doc)
            if n_loaded:
                _LOG.info(
                    "sidereal veto registry: loaded %d region(s) from %s "
                    "(%d active)",
                    n_loaded, config.sidereal_veto_cnf_key,
                    len(self._veto.active_regions()),
                )
        except Exception:  # noqa: BLE001
            _LOG.exception("sidereal veto registry load failed (continuing)")

        # M7.4 Phase 6c: operator-controlled dump kill-switch. Wired
        # against the same DsaStore wrapper that drives the mon-points
        # export so a single etcd outage has a single failure mode
        # (the wrapper's get_dict() returns None on outage; the gate
        # then fail-OPENs by design).
        self._dumps_gate: DumpsGate = (
            dumps_gate if dumps_gate is not None
            else DumpsGate(self._mon_store)
        )

        # Temporary search mute (elevation calibration); fail-OPEN.
        self._mute_gate = MuteGate(self._mon_store)

        # Voltage-dump kill-switch — fail-CLOSED (default disabled).
        self._voltages_gate: DumpsGate = (
            voltages_gate if voltages_gate is not None
            else DumpsGate(
                self._mon_store,
                key=config.voltages_enabled_key,
                default_enabled=False,
            )
        )

        # M7.4 Phase 6c.A: C1-row ↔ active-injection matcher. The
        # matcher reads /cnf/inject/active/<inj_id> from etcd via the
        # same DsaStore the rest of the service uses; on a row that
        # matches an active injection it (a) publishes the running
        # best to /mon/dsart/inject/matches/<inj_id> for the
        # dashboard's bootstrap-SNR calibration to consume, and (b)
        # stamps the C1 CSV's inj_id column so injection candidates
        # are visibly labelled.
        # DIAGNOSTIC (2026-05-31): allow widening the match tolerances
        # via env so an operator can discover WHERE an injection images
        # (and whether it images at all) without redeploying. Defaults
        # fall back to the production constants in inject_match.
        _lm_tol_env = os.environ.get("DSART_INJECT_LM_TOL_RAD")
        _dm_tol_env = os.environ.get("DSART_INJECT_DM_TOL_FRAC")
        _max_snr_env = os.environ.get("DSART_INJECT_MAX_OBSERVED_SNR")
        _min_snr_env = os.environ.get("DSART_INJECT_MIN_OBSERVED_SNR")
        _wall_tol_env = os.environ.get("DSART_INJECT_WALL_TOL_S")
        _matcher_kwargs: dict = {
            "store": self._mon_store,
            "refresh_s": INJECT_REGISTRY_REFRESH_S,
        }
        if _lm_tol_env:
            _matcher_kwargs["lm_tol_rad"] = float(_lm_tol_env)
        if _dm_tol_env:
            _matcher_kwargs["dm_tol_frac"] = float(_dm_tol_env)
        if _max_snr_env:
            _matcher_kwargs["max_observed_snr"] = float(_max_snr_env)
        if _min_snr_env:
            _matcher_kwargs["min_observed_snr"] = float(_min_snr_env)
        if _wall_tol_env:
            _matcher_kwargs["wall_tol_s"] = float(_wall_tol_env)
        # x2 D10: time gate in seconds with each row's own period
        # (coinc.inject_specnum_tol_s; None = today's 4096 samples).
        if config.inject_specnum_tol_s is not None:
            _matcher_kwargs["specnum_tol_s"] = float(config.inject_specnum_tol_s)
        self._inject_matcher: InjectionMatcher = (
            inject_matcher if inject_matcher is not None
            else InjectionMatcher(**_matcher_kwargs)
        )

        # 2026-07-21 drain-collapse guard: the receiver hands batches to
        # the bounded ingest queue (``_ingest_batch``) and returns at
        # once, so the socket-reader coroutine keeps draining TCP at line
        # rate. The heavy per-batch processing (``_on_batch``) runs on a
        # dedicated worker coroutine (``_ingest_worker``) that pops the
        # queue. See CoincidencerConfig.ingest_queue_depth / priority_snr.
        self._receiver = C1BatchReceiver(
            host=config.bind_host,
            port=config.bind_port,
            on_batch=self._ingest_batch,
        )
        # Bounded FIFO ingest buffer + wakeup event for the worker.
        self._ingest_buf: List[_QueuedBatch] = []
        self._ingest_max: int = max(1, int(config.ingest_queue_depth))
        self._ingest_evt: asyncio.Event = asyncio.Event()
        self._ingest_seq: int = 0
        # Rate-limited overflow-warning bookkeeping.
        self._ingest_drop_last_warn_mono: float = 0.0
        self._ingest_drop_since_warn: int = 0
        self._ingest_drop_max_snr_since_warn: float = -1.0

        # Bookkeeping / mon-points.
        self._counters: Dict[str, int] = {
            "rows_in": 0,
            "rows_late_drop": 0,
            # 2026-07-21 late-priority rescue: bright (>= priority_snr) rows
            # that arrived with mjd already below the window cutoff (would
            # otherwise be silently late-dropped) but were re-admitted with
            # their mjd clamped to the cutoff so they still get graphed +
            # evaluated. Incident: le_w64_r3 111.75 sigma injection at
            # 2026-07-21 21:05 was matched by the inject matcher but never
            # clustered because its C1 batch landed >5 s behind the anchor
            # (C2 event-loop stall -> bursty per-connection socket drain ->
            # anchor advanced on one connection before this row processed).
            "rows_late_rescued": 0,
            # 2026-07-21 drain-collapse guard: whole C1 batches dropped at
            # the C2 ingest queue because C2 could not process the offered
            # rate and the bounded queue overflowed. Non-zero here means
            # C2 is the bottleneck (previously this loss was silent and
            # only visible as c1_emit.batches_dropped on the search side).
            "ingest_batches_dropped": 0,
            # Subset of the above whose OWN max SNR exceeded
            # config.priority_snr — a detection-critical loss (logged at
            # ERROR every occurrence). Should stay 0 in normal operation.
            "ingest_priority_dropped": 0,
            # High-water mark of the ingest queue depth over the service
            # lifetime; approaching ingest_queue_depth is the early-warning
            # signal that C2 is falling behind the C1 rate.
            "ingest_queue_hwm": 0,
            # M7.4 Phase 8 (2026-05-28): rows dropped because the
            # search-side Layer-2 σ_k EMA was still in burn-in
            # (CandidateFlags.NOISE_WARMUP). Exposed in the mon-dict
            # for Grafana so the operator can see the warmup-filter
            # activity during the first ~30 cubes after each search
            # restart and after the first ~50 s of every cold start
            # (slow ramp from 0.96 -> 7.55 cubes/s in search_compute
            # gives ~30 cubes spread over ~30 s).
            "rows_warmup_drop": 0,
            "components_evaluated": 0,
            "triggers_dump": 0,
            "triggers_suppressed": 0,
            # 2026-05-30: dump broadcasts skipped by the rolling-window
            # dump-rate cap (CoincidencerConfig.dump_rate_max_per_window).
            # A persistent rise here means a noisy source is hammering a
            # dump class -- check the C1 DM-smearing-floor filter / criteria.
            "dumps_rate_capped": 0,
            # 2026-06-14: dump-eligible triggers suppressed by the C2
            # cluster-rate limiter (RFI-storm guard, cluster_rate_max /
            # cluster_rate_window_s).
            "dumps_cluster_rate_limited": 0,
            # 2026-06-14: dump-eligible triggers suppressed because the
            # cluster (l,m) fell in an active sidereal veto region.
            "dumps_sidereal_vetoed": 0,
            # 2026-06-14: count of new sidereal veto regions promoted to
            # active over the service lifetime.
            "sidereal_vetos_added": 0,
            # 2026-06-15: dump-eligible triggers suppressed because the
            # candidate is a fragment of a broadband DM comb (>= N
            # co-located clusters spanning a wide DM range).
            "dumps_dm_comb_vetoed": 0,
            # M7.4 Phase 8c (2026-05-29): would-be triggers suppressed
            # because they fired inside the startup grace window (corr
            # RFI bandpass warmup leaks RFI -> false candidates that
            # reach C2 unflagged). See CoincidencerConfig.startup_grace_s.
            "triggers_startup_grace": 0,
            "triggers_muted": 0,
            "triggers_log_only": 0,
            "broadcast_send_ok": 0,
            "broadcast_send_fail": 0,
            # Voltage-dump broadcast to corr nodes (NEW).
            "voltage_broadcast_ok": 0,
            "voltage_broadcast_fail": 0,
            # Voltage dumps skipped because the event is an injection
            # (no voltages for synthetic events — legacy behaviour).
            "voltages_skipped_injection": 0,
            # Voltage dumps skipped because the /cmd/c2/voltages_enabled
            # kill-switch is off (default).
            "voltages_skipped_disabled": 0,
            # Voltage triggers actually fanned out to the corr fleet.
            "voltages_broadcast": 0,
            "plots_dispatched": 0,
            # 2026-06-09: per-event archive dirs are written only when
            # the FULL cube set lands. events_archived counts dirs
            # materialised; events_incomplete_discarded counts dump
            # events dropped (and partial cubes deleted) because fewer
            # than plot_expected_cube_count cubes arrived in
            # plot_cube_wait_s.
            "events_archived": 0,
            "events_incomplete_discarded": 0,
            "csv_rotations": 0,
            "csv_removed": 0,
            # x2 D6: product lifecycle (cutouts, or 1x cubes under
            # partial_event_policy=archive). Never-delete accounting.
            "events_complete": 0,
            "events_incomplete": 0,
            "events_finalised_late": 0,
            "late_cutouts_after_reject": 0,
            "events_recovered": 0,
            "halves_missing": 0,
            "dumps_dedup_suppressed": 0,
        }
        self._last_event_name: Optional[str] = None
        self._last_trigger_class: Optional[str] = None
        self._last_event_mjd: Optional[float] = None
        # Monotonic time of the first C1 batch ever received; anchors the
        # startup grace window (see CoincidencerConfig.startup_grace_s).
        # None until the first batch arrives.
        self._first_batch_mono: Optional[float] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._tasks: List[asyncio.Task] = []
        self._started_unix: float = 0.0

        # Galactic-DM discriminant cache (refreshed by
        # _gal_dm_poll_loop). ``_gal_dm_value_pc_cc`` is None until the
        # first successful poll OR an operator override is in place;
        # ``_gal_dm_fetched_at_mono`` is used to age out a stale value
        # (declination.service hiccup → gal_dm_max_age_s elapsed → fall
        # back to None and emit nan into ClusterStats).
        if config.gal_dm_max_los_override is not None:
            self._gal_dm_value_pc_cc: Optional[float] = float(
                config.gal_dm_max_los_override,
            )
            self._gal_dm_fetched_at_mono: Optional[float] = float("inf")
        else:
            self._gal_dm_value_pc_cc = None
            self._gal_dm_fetched_at_mono = None
        self._gal_dm_polls_ok = 0
        self._gal_dm_polls_fail = 0

    # ----- public API ---------------------------------------------------

    async def run(self) -> int:
        loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        self._install_signal_handlers(loop)
        self._started_unix = time.time()

        # 2026-06-10: pre-expire the startup grace window when the corr
        # fleet has already been streaming longer than the grace. The
        # grace exists to mask the corr-side RFI bandpass warmup after a
        # FLEET start — but it was keyed on "first batch after C2
        # start", so a C2-only restart (code deploy, plotter bounce)
        # re-armed it against a long-warm fleet and silently suppressed
        # the first 180 s of genuine triggers (observed 2026-06-10
        # 05:09: operator injections produced WOULD-FIRE/suppressed).
        self._maybe_pre_expire_startup_grace()

        await self._receiver.start()
        self._tasks.append(
            asyncio.create_task(self._receiver.serve_forever(),
                                name="c2-receiver"),
        )
        # 2026-07-21 drain-collapse guard: dedicated worker that drains
        # the bounded ingest queue and runs the heavy per-batch pipeline
        # off the socket-reader path.
        self._tasks.append(
            asyncio.create_task(self._ingest_worker(),
                                name="c2-ingest-worker"),
        )
        self._tasks.append(
            asyncio.create_task(self._housekeep_loop(),
                                name="c2-housekeep"),
        )
        self._tasks.append(
            asyncio.create_task(self._plot_dispatcher_loop(),
                                name="c2-plot-dispatcher"),
        )
        if self._cutout_tracker is not None:
            # x2 cutout lifecycle: status endpoint (advisory), resend
            # loop, and re-adoption of events a previous process fired.
            await self._start_cutout_status_endpoint()
            self._recover_pending_cutout_events()
            self._tasks.append(
                asyncio.create_task(self._cutout_ack_loop(),
                                    name="c2-cutout-acks"),
            )
        self._tasks.append(
            asyncio.create_task(self._mon_publish_loop(),
                                name="c2-mon-publish"),
        )
        # Galactic-DM poll loop: refreshes /mon/array/gal_dm so each
        # cluster is tagged with dm_galactic_fraction for the
        # gal/extragal C2 discriminant. No-op when the operator pinned
        # an override.
        if self._config.gal_dm_max_los_override is None:
            self._tasks.append(
                asyncio.create_task(self._gal_dm_poll_loop(),
                                    name="c2-gal-dm-poll"),
            )

        _LOG.info(
            "coincidencer up: bind=%s:%d window=%.1fs criteria=%s "
            "archive_root=%s csv_dir_c1=%s csv_dir_c2=%s",
            self._config.bind_host, self._config.bind_port,
            self._config.window_s, self._config.trigger_criteria_path,
            self._config.event_archive_root,
            self._config.csv_dir_c1, self._config.csv_dir_c2,
        )

        rc = 0
        try:
            await self._stop_event.wait()
        finally:
            await self.stop()
        return rc

    async def stop(self) -> None:
        _LOG.info("coincidencer shutdown begin")
        for t in self._tasks:
            t.cancel()
        await self._receiver.stop()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        if self._cutout_status_transport is not None:
            try:
                self._cutout_status_transport.close()
            except Exception:  # noqa: BLE001
                pass
            self._cutout_status_transport = None
        try:
            self._broadcaster.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._plot_worker.shutdown(wait=True)
        except Exception:  # noqa: BLE001
            pass
        _LOG.info("coincidencer shutdown done")

    # ----- ingest queue (drain-collapse guard, 2026-07-21) --------------

    #: Minimum seconds between aggregate ingest-overflow WARNING logs.
    #: ERROR logs for dropped PRIORITY batches are never rate-limited.
    _INGEST_DROP_WARN_INTERVAL_S: float = 2.0

    async def _ingest_batch(
        self, batch: wire.C1Batch, peer_repr: str,
    ) -> None:
        """Receiver callback: admit ``batch`` to the bounded queue.

        Runs on the socket-reader coroutine and must be cheap so the
        receiver keeps draining TCP. All heavy work happens later on the
        ``_ingest_worker`` coroutine. This method never awaits, so it is
        atomic w.r.t. the worker under asyncio's cooperative scheduling.
        """
        max_snr = max(
            (float(c.snr) for c in batch.candidates), default=-1.0,
        )
        qb = _QueuedBatch(
            batch=batch, peer_repr=peer_repr, max_snr=max_snr,
            seq=self._ingest_seq,
        )
        self._ingest_seq += 1

        buf = self._ingest_buf
        if len(buf) < self._ingest_max:
            buf.append(qb)
        else:
            # Queue full: keep the top-N batches by max SNR. Evict the
            # lowest-max-SNR queued batch iff the newcomer is brighter;
            # otherwise the newcomer is itself the dimmest and is dropped.
            # Ties broken by arrival order (lower seq = older = evicted
            # first). This guarantees a bright (>= priority_snr) batch is
            # never dropped in favour of a dimmer queued one.
            victim_idx = min(
                range(len(buf)),
                key=lambda i: (buf[i].max_snr, buf[i].seq),
            )
            victim = buf[victim_idx]
            if (qb.max_snr, qb.seq) > (victim.max_snr, victim.seq):
                buf.pop(victim_idx)
                buf.append(qb)
                self._record_ingest_drop(victim)
            else:
                self._record_ingest_drop(qb)

        if len(buf) > self._counters["ingest_queue_hwm"]:
            self._counters["ingest_queue_hwm"] = len(buf)
        self._ingest_evt.set()

    def _record_ingest_drop(self, dropped: _QueuedBatch) -> None:
        """Count + log an ingest-overflow batch drop (never silent)."""
        self._counters["ingest_batches_dropped"] += 1
        n_cand = int(dropped.batch.header.n_candidates)
        if dropped.max_snr >= self._config.priority_snr:
            # Detection-critical loss: a bright batch could not be kept
            # even after evicting the dimmest queued batch (the queue was
            # full of equally/brighter batches). Log every occurrence.
            self._counters["ingest_priority_dropped"] += 1
            _LOG.error(
                "C2 ingest overflow DROPPED a PRIORITY C1 batch: "
                "max_snr=%.2f n_cand=%d peer=%s queue_depth=%d "
                "(drain-collapse guard, incident 2026-07-21)",
                dropped.max_snr, n_cand, dropped.peer_repr,
                self._ingest_max,
            )
            return
        # Ordinary (sub-priority) drop: aggregate + rate-limit the WARNING
        # so a storm cannot itself flood the log.
        self._ingest_drop_since_warn += 1
        if dropped.max_snr > self._ingest_drop_max_snr_since_warn:
            self._ingest_drop_max_snr_since_warn = dropped.max_snr
        now = time.monotonic()
        if (now - self._ingest_drop_last_warn_mono
                >= self._INGEST_DROP_WARN_INTERVAL_S):
            _LOG.warning(
                "C2 ingest overflow: dropped %d C1 batch(es) since last "
                "warning (max_snr among dropped=%.2f, queue_depth=%d); "
                "C2 is not keeping up with the offered C1 rate "
                "(drain-collapse guard, incident 2026-07-21)",
                self._ingest_drop_since_warn,
                self._ingest_drop_max_snr_since_warn,
                self._ingest_max,
            )
            self._ingest_drop_last_warn_mono = now
            self._ingest_drop_since_warn = 0
            self._ingest_drop_max_snr_since_warn = -1.0

    async def _ingest_worker(self) -> None:
        """Drain the ingest queue, running ``_on_batch`` per batch.

        FIFO over arrival order (``buf.pop(0)``) so window/graph age-out
        still sees batches in roughly MJD-monotone order. The clear-then-
        check-then-wait ordering below is lost-wakeup-safe.
        """
        while True:
            self._ingest_evt.clear()
            if self._ingest_buf:
                qb = self._ingest_buf.pop(0)
                try:
                    await self._on_batch(qb.batch, qb.peer_repr)
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    _LOG.exception(
                        "C2 _on_batch raised (batch dropped): peer=%s",
                        qb.peer_repr,
                    )
                continue
            await self._ingest_evt.wait()

    # ----- batch handler ------------------------------------------------

    async def _on_batch(self, batch: wire.C1Batch, peer_repr: str) -> None:
        # Annulus holds expire on heartbeats too (coinc/annulus_policy.py).
        if batch.header.n_candidates == 0 and self._annulus.enabled:
            await self._run_annulus_due()
        # M7.4 Phase 6c.A: refresh the active-injection registry on
        # every batch (heartbeat or non-empty); the matcher's
        # refresh_if_due gates on its own cadence so this is a cheap
        # no-op when the cadence hasn't elapsed.
        self._inject_matcher.refresh_if_due()
        if batch.header.n_candidates == 0:
            # Empty heartbeat; nothing to do for the graph but record.
            # NOTE: heartbeats are emitted continuously by idle C1 halves
            # (including before utc_start), so they must NOT anchor the
            # startup grace window — otherwise the window would open at
            # connect time and expire before the post-utc_start RFI-warmup
            # candidate burst it is meant to absorb.
            return
        # Anchor the startup grace window on the first CANDIDATE-bearing
        # batch we ever see. Keying on first-candidate (rather than C2 start
        # or first heartbeat) tracks the fleet's synchronized utc_start RFI
        # warmup even if C2 was launched well before the search nodes. Set
        # exactly once.
        if self._first_batch_mono is None:
            self._first_batch_mono = time.monotonic()

        # M7.4 Phase 8 (2026-05-28): drop noise-warmup-flagged candidate
        # rows before they hit the window/graph. The search-side
        # Layer-2 σ_k EMA is in burn-in for the first N_burnin cubes
        # (default 30 cubes = ~4 s at production cadence); during this
        # window σ_k is computed by a Welford running mean that has not
        # yet absorbed enough samples to be a reliable estimator. The
        # detector sets ``flags & NOISE_WARMUP`` on every Candidate
        # emitted while ``Layer2State.is_warming_up`` is True (see
        # ``detector/forward.py``); we filter on that bit here so the
        # coincidencer's window count, graph membership, MJD-key gate,
        # triggers_log_only counter, and per-event archives all reflect
        # ONLY post-burn-in (statistically valid) candidates. Without
        # this filter the cold-start burst at 2026-05-28T21:29:30Z
        # produced 407 rows_in over 50 s (peak 107 rows/s vs ~0/s
        # steady state) and 25 false log_only triggers/s — exactly
        # matching the L2 burn-in (30 cubes) × the slow-start
        # (~0.96 cubes/s during the first ~30 cubes) = ~30 s of
        # rolling false-positive rate per search half. Dropped rows
        # are counted in self._counters["rows_warmup_drop"] for the
        # /mon/c2 monitor surface so the operator can see warmup
        # filtering activity. The full row list is still streamed
        # into the rolling C1 CSV further down (faithful wire log of
        # everything received); only the trigger pipeline skips them.
        # Per the wire schema the bit set is
        # ``CandidateFlags.NOISE_WARMUP = 1 << 3 = 8``.
        warmup_mask = 1 << 3  # CandidateFlags.NOISE_WARMUP -- see contracts.py
        all_candidates = tuple(batch.candidates)
        candidates_post_warmup = tuple(
            r for r in all_candidates if (int(r.flags) & warmup_mask) == 0
        )
        warmup_dropped = len(all_candidates) - len(candidates_post_warmup)
        if warmup_dropped:
            self._counters["rows_warmup_drop"] = (
                self._counters.get("rows_warmup_drop", 0) + warmup_dropped
            )
        # Annulus rows: fleet-wide row cap (box rows untouched).
        candidates_post_warmup = self._annulus.admit_rows(candidates_post_warmup)
        if not candidates_post_warmup:
            # All rows were warmup-flagged; nothing to graph. Still
            # bump rows_in by zero (no-op) and skip the rest of the
            # heavy graph/trigger path.
            return

        new_entries = self._window.add(batch.header, candidates_post_warmup)
        aged = self._window.aged_out()
        # Split aged into "really aged" entries (were already in the window
        # at the start of this batch) and "late arrivals" (rows that came in
        # with mjd already below the window cutoff and were inserted then
        # immediately popped by the same age-out pass). Without this split
        # we'd graph.add the late arrivals (since they appear in new_entries)
        # which makes the components graph diverge from the window: the
        # window correctly drops them but the graph would carry them
        # forever, producing the graph_size >> window_size leak observed
        # in /mon/c2/h23. The leak is triggered any time the search side
        # restarts with mjd_at_specnum_0=0 (so a fresh session's batches
        # arrive with mjd values older than the C2 window's anchor) — but
        # the contract belongs here regardless: graph membership must
        # mirror window membership.
        new_id_to_entry = {id(e): e for e in new_entries}
        late_arrivals_ids = {id(e) for e in aged if id(e) in new_id_to_entry}
        really_aged = [e for e in aged if id(e) not in new_id_to_entry]
        if really_aged:
            self._graph.remove_many(really_aged)
        survivors = [e for e in new_entries if id(e) not in late_arrivals_ids]
        for e in survivors:
            self._graph.add(e)
        self._counters["rows_in"] += len(new_entries)

        # 2026-07-21 late-priority rescue. ``late_arrivals`` are rows that
        # landed with mjd already below the window cutoff and were popped
        # by the same age-out pass. Historically ALL of them were silently
        # dropped (rows_late_drop counter only) and never graph-added — the
        # leak the block above guards against. But a BRIGHT late arrival is
        # a detection-critical loss (a real FRB that reached C2 a few
        # seconds late during an event-loop stall, e.g. the le_w64_r3
        # 111.75 sigma injection on 2026-07-21 21:05). So:
        #   * every late drop whose SNR >= priority_snr is WARNING-logged
        #     with snr/dm/mjd/lateness (never silent), and
        #   * when rescue_late_priority is on, such a row is RE-ADMITTED to
        #     the window with its mjd clamped to the cutoff (tail-extended,
        #     anchor untouched) and graph-added, so it is clustered +
        #     evaluated this batch. Dim late arrivals are dropped exactly
        #     as before. Graph membership still mirrors window membership:
        #     the clamped entry is a real in-window row that ages out (and
        #     is graph-removed) normally on a later batch.
        rescued: List[WindowEntry] = []
        n_dropped = 0
        if late_arrivals_ids:
            latest = self._window.latest_mjd
            window_s = self._config.window_s
            prio = self._config.priority_snr
            for e in new_entries:
                if id(e) not in late_arrivals_ids:
                    continue
                is_bright = e.snr >= prio
                if is_bright:
                    lateness_s = (latest - e.mjd) * 86400.0
                    beyond_s = lateness_s - window_s
                    clamped = (
                        self._window.readd_clamped(e)
                        if self._config.rescue_late_priority
                        else None
                    )
                    if clamped is not None:
                        self._graph.add(clamped)
                        rescued.append(clamped)
                        self._counters["rows_late_rescued"] += 1
                        _LOG.warning(
                            "C2 late-priority RESCUED a bright C1 row: "
                            "snr=%.2f dm=%.2f mjd=%.9f arrived %.2fs late "
                            "(%.2fs beyond the %.1fs window; anchor "
                            "mjd=%.9f) s%d_g%d specnum=%d — clamped to "
                            "window cutoff and graphed (incident "
                            "2026-07-21 21:05 le_w64_r3)",
                            e.snr, e.dm_pc_cc, e.mjd, lateness_s, beyond_s,
                            window_s, latest, e.search_node_id, e.gpu_half,
                            e.event_specnum,
                        )
                    else:
                        n_dropped += 1
                        _LOG.warning(
                            "C2 DROPPED a bright late C1 row (rescue "
                            "disabled): snr=%.2f dm=%.2f mjd=%.9f arrived "
                            "%.2fs late (%.2fs beyond the %.1fs window; "
                            "anchor mjd=%.9f) s%d_g%d specnum=%d",
                            e.snr, e.dm_pc_cc, e.mjd, lateness_s, beyond_s,
                            window_s, latest, e.search_node_id, e.gpu_half,
                            e.event_specnum,
                        )
                else:
                    n_dropped += 1
        if n_dropped:
            self._counters["rows_late_drop"] = (
                self._counters.get("rows_late_drop", 0) + n_dropped
            )

        # Hot-reload criteria if the file mtime changed under us.
        self._criteria.reload_if_changed()

        # M7.4 Phase 6c.A: run each new C1 row through the matcher
        # against the active-injection registry (already refreshed at
        # batch entry). Match hits update the per-id best, publish to
        # /mon/dsart/inject/matches/<id>, and produce an ``inj_id``
        # label we stamp into both the rolling hiplot CSV and (later,
        # on a dump_all_gpus trigger) the per-event C1 window CSV.
        inj_id_by_entry_id: Dict[int, str] = {}
        for e in new_entries:
            label = self._inject_matcher.try_match(
                snr=e.snr,
                dm_pc_cc=e.dm_pc_cc,
                l_rad=e.l_rad,
                m_rad=e.m_rad,
                width_samples=e.width_samples,
                event_specnum=e.event_specnum,
                kernel_id=e.kernel_id,
                search_node_id=e.search_node_id,
                gpu_half=e.gpu_half,
                mjd=e.mjd,
                sample_period_us=e.sample_period_us,
            )
            if label is not None:
                inj_id_by_entry_id[id(e)] = label.inj_id

        # Write the per-row C1 hiplot CSV for *every* received candidate
        # (independent of triggering) — including late arrivals, so the
        # csv is a faithful record of what hit the wire even when those
        # rows didn't make it into the in-window graph.
        now_utc = datetime.now(timezone.utc)
        if self._c1_csv is not None:
            for e in new_entries:
                self._c1_csv.append_row(
                    entry_to_csv_row(
                        e, trigger="",
                        inj_id=inj_id_by_entry_id.get(id(e), ""),
                        schema=self._config.archive_schema,
                    ),
                    now_utc=now_utc,
                )

        # Walk only the components touched by this batch. ``survivors`` are
        # the new_entries that actually made it into the graph; passing
        # late arrivals here would be harmless (components_touched skips
        # ids not in the graph) but ``survivors`` is the clearer contract.
        # ``rescued`` are the clamped bright late arrivals (2026-07-21
        # late-priority rescue) — they were graph-added above and MUST be
        # walked here so a rescued bright row's component is evaluated (and
        # can trigger a dump) on the very batch it arrived.
        gal_dm = self._current_gal_dm_max_los()
        touched = self._graph.components_touched(survivors + rescued)
        # Ring-led clusters (peak member an annulus row, annulus-only or mixed)
        # are held (coinc/annulus_policy.py) and decided here once their hold
        # expires; box-led clusters (box-only, or a box peak with annulus
        # ghosts) take the box path, untouched. Until 2026-12-21 only
        # annulus-ONLY clusters were held: a mixed ring-led cluster bypassed the
        # ring cap / holdoff / broadband veto and dumped at its ring peak.
        if self._annulus.enabled:
            self._annulus.observe(survivors + rescued)
            await self._run_annulus_due()
        for comp_id in touched:
            members = self._graph.component_members(comp_id)
            if not members:
                continue
            if self._annulus.enabled and annulus_led(members):
                self._annulus.defer(members)
                continue
            stats = compute_stats(members, gal_dm_max_los=gal_dm)
            self._counters["components_evaluated"] += 1
            # RFI-storm guard: every evaluated cluster counts toward the
            # sliding-window rate (checked at dump time in _fire).
            self._cluster_rate.record()
            # Snapshot per-class holdoff state BEFORE evaluate (which
            # mutates ``_last_fired_at[name] = now`` on every match).
            # If the resulting trigger is suppressed by the dumps gate
            # we restore that one entry so the next eval still sees a
            # cold (or pre-suppression) holdoff and fires immediately
            # when the operator flips dumps back on.
            holdoff_snapshot = self._criteria.last_fired_at_snapshot()
            tc = self._criteria.evaluate(stats)
            if tc is None:
                continue
            prev_holdoff = holdoff_snapshot.get(tc.holdoff_key)
            await self._fire(
                stats, members, tc, prev_holdoff=prev_holdoff,
            )

    def _in_startup_grace(self) -> bool:
        """True while inside the post-first-batch startup grace window
        (see CoincidencerConfig.startup_grace_s). Disabled when
        startup_grace_s <= 0 or before the first batch arrives."""
        grace = self._config.startup_grace_s
        if grace <= 0 or self._first_batch_mono is None:
            return False
        return (time.monotonic() - self._first_batch_mono) < grace

    def _maybe_pre_expire_startup_grace(self) -> None:
        """Disarm the startup grace when the corr fleet is already warm.

        The grace window masks candidates produced while the corr-side
        RFI bandpass excisor is in cold-start warmup (~150 s after a
        fleet utc_start). That warmup is a property of the CORR fleet,
        not of C2 — so when C2 alone restarts mid-run we must not
        suppress trigger actions for another 180 s. We read the
        fleet's ``/mon/corr_rt/<cn>/corr_fast`` heartbeat (published
        every ~2 s): ``block_n × NPACKETS_PER_BLOCK × 65.536 µs`` is
        the corr service uptime. If the freshest publisher has been up
        longer than the grace, pre-expire the window by back-dating
        the first-batch anchor. Best-effort: any etcd problem leaves
        the conservative (armed) behaviour in place.
        """
        grace = float(self._config.startup_grace_s)
        if grace <= 0 or not self._mon_store.available:
            return
        specnum_seconds = 65.536e-6
        now_wall = time.time()
        best_uptime_s: Optional[float] = None
        for cn in range(16):
            doc = self._mon_store.get_dict(f"/mon/corr_rt/{cn}/corr_fast")
            if not isinstance(doc, Mapping):
                continue
            ts_wall = doc.get("ts_wall_unix")
            if not isinstance(ts_wall, (int, float)):
                continue
            # Freshness window: the publisher PUTs every ~2.1 s, so a
            # LIVE fleet is never more than a few seconds stale. Keep
            # this tight (≪ the restart_all pkill→C2-restart gap):
            # with a generous 30 s window the first deploy of this fix
            # mis-classified a FLEET restart as "fleet warm" because
            # C2 came up within 30 s of the old corr processes dying,
            # and their last mon-points still carried hours of uptime
            # (observed 2026-06-10 06:37: warmup-junk dump 260610ejnr
            # fired on the very first post-utc_start batch).
            if (now_wall - float(ts_wall)) > 8.0:
                continue  # stale publisher from a previous run
            bss = doc.get("block_specnum_start")
            if not isinstance(bss, int):
                continue
            uptime_s = float(bss) * specnum_seconds
            if best_uptime_s is None or uptime_s > best_uptime_s:
                best_uptime_s = uptime_s
        if best_uptime_s is not None and best_uptime_s > grace:
            self._first_batch_mono = time.monotonic() - grace
            _LOG.info(
                "startup grace pre-expired: corr fleet has been "
                "streaming for ~%.0f s (> grace %.0f s) — C2-only "
                "restart detected, triggers will NOT be suppressed",
                best_uptime_s, grace,
            )
        elif best_uptime_s is not None:
            _LOG.info(
                "startup grace stays armed: corr fleet uptime ~%.0f s "
                "<= grace %.0f s (fresh fleet start)",
                best_uptime_s, grace,
            )

    def _dump_rate_exceeded(self) -> bool:
        """True if firing another dump broadcast now would exceed the
        configured rolling-window cap. Trims the timestamp buffer to the
        window as a side effect. A cap of ``<= 0`` disables (always
        False)."""
        cap = self._config.dump_rate_max_per_window
        if cap <= 0:
            return False
        window = float(self._config.dump_rate_window_s)
        now = time.monotonic()
        self._dump_fire_times = [
            t for t in self._dump_fire_times if (now - t) < window
        ]
        return len(self._dump_fire_times) >= cap

    def _record_dump_fire(self) -> None:
        """Record a dump broadcast against the rate-cap window."""
        self._dump_fire_times.append(time.monotonic())

    def _maybe_broadcast_voltage(
        self,
        *,
        event_name: str,
        stats: ClusterStats,
        trigger_class: Any,
        is_injection: bool,
    ) -> None:
        """Best-effort voltage-dump trigger to the corr fleet.

        Gated independently of the cube broadcast:

        * no broadcaster configured  -> silent no-op (feature off);
        * event is an injection       -> skip (no voltages for synthetics);
        * ``voltages_enabled`` off    -> skip (default-CLOSED kill-switch).

        Never raises: a failure here must not disturb the cube dump path,
        which has already fired. Counters record every outcome for /mon.
        """
        if self._voltage_broadcaster is None:
            return
        if is_injection:
            self._counters["voltages_skipped_injection"] += 1
            _LOG.info(
                "VOLTAGE-SKIP name=%s reason=injection", event_name,
            )
            return
        if not self._voltages_gate.enabled():
            self._counters["voltages_skipped_disabled"] += 1
            _LOG.info(
                "VOLTAGE-SKIP name=%s reason=voltages_disabled", event_name,
            )
            return
        # Units: C1/C2 specnums count SEARCH samples but the corr-side
        # voltage ring is keyed by SNAP specnums (block = 2048). The
        # factor is derived from the peak member's own batch header so
        # an op-point change (t_int_search 1048.576 -> 524.288 us)
        # cannot silently stage 0 blocks (2026-07-13 incident +
        # VOLTAGE_DUMP_TIMING_FIX.md §4).
        native_specnum = search_to_snap_specnum(
            stats.peak_event_specnum, stats.peak_sample_period_us,
            self._specnum_fallback_factor)
        try:
            result = self._voltage_broadcaster.broadcast(
                event_name=event_name,
                event_specnum=native_specnum,
                mjd_target=stats.t_peak_mjd,
                trigger_class_id=hash(trigger_class.name) & 0xFFFF,
            )
        except Exception as exc:  # noqa: BLE001
            self._counters["voltage_broadcast_fail"] += 1
            _LOG.warning(
                "VOLTAGE-BROADCAST-ERR name=%s: %s", event_name, exc,
            )
            return
        ok = sum(1 for v in result.values() if v)
        fail = len(result) - ok
        self._counters["voltage_broadcast_ok"] += ok
        self._counters["voltage_broadcast_fail"] += fail
        self._counters["voltages_broadcast"] += 1
        _LOG.info(
            "VOLTAGE-DUMP name=%s snr_max=%.2f dm_med=%.2f broadcast=%d/%d",
            event_name, stats.snr_max, stats.dm_median, ok, len(result),
        )

    async def _run_annulus_due(self) -> None:
        """Decide the ring-led clusters whose hold has expired. Runs on every
        batch, heartbeats included, so a held cluster is decided within a cycle
        of its hold even when no other candidate arrives."""
        if not self._annulus.enabled:
            return
        gal_dm = None
        for held in self._annulus.pop_due(self._graph):
            if gal_dm is None:
                gal_dm = self._current_gal_dm_max_los()
            await self._decide_annulus_cluster(held, gal_dm)

    async def _decide_annulus_cluster(
        self, members: List[WindowEntry], gal_dm: Optional[float],
    ) -> None:
        """A ring-led cluster (annulus-only, or mixed with an annulus peak) after
        its hold: the broadband veto, the trigger criteria, then -- for a dump
        class -- the annulus fire cap (own holdoff + rate). A ring-led cluster
        never consumes a trigger class's holdoff, so it cannot block a box
        trigger. The cap is only CHECKED here; ``_fire`` charges it
        (``on_fire``) once the dump actually goes out, so a cluster that the
        sidereal / DM-comb vetoes or the rate limits suppress does not burn the
        ring's budget. A ``log_only`` match is neither checked nor charged (it
        dumps nothing; checking it inflated ``annulus_fire_eligible`` and let a
        ring holdoff swallow its CSV row). Never raises."""
        try:
            stats = compute_stats(members, gal_dm_max_los=gal_dm)
            self._counters["components_evaluated"] += 1
            self._cluster_rate.record()
            why = self._annulus.veto(stats, members)
            if why is not None:
                _LOG.info(
                    "ANNULUS-VETO %s n=%d snr_max=%.2f dm_med=%.2f l=%.6g m=%.6g",
                    why, stats.n_events, stats.snr_max, stats.dm_median,
                    stats.l_median, stats.m_median,
                )
                return
            snap = self._criteria.last_fired_at_snapshot()
            tc = self._criteria.evaluate(stats)
            if tc is None:
                return
            prev = snap.get(tc.holdoff_key)
            self._criteria.restore_last_fired_at(tc.holdoff_key, prev)
            cap = (self._annulus.fire_check() if tc.action == "dump_all_gpus"
                   else None)
            if cap is not None:
                _LOG.info(
                    "WOULD-FIRE class=%s n=%d snr_max=%.2f dm_med=%.2f "
                    "suppressed=annulus_%s",
                    tc.name, stats.n_events, stats.snr_max, stats.dm_median, cap,
                )
                return
        except Exception:  # noqa: BLE001 -- the box path must not be disturbed
            self._counters["annulus_decide_errors"] = (
                self._counters.get("annulus_decide_errors", 0) + 1
            )
            _LOG.exception("annulus cluster decision failed (ignored)")
            return
        await self._fire(stats, members, tc, prev_holdoff=prev,
                         on_fire=self._annulus.fire_commit)
        self._criteria.restore_last_fired_at(tc.holdoff_key, prev)

    def _dm_comb_vetoed(self, stats: ClusterStats) -> bool:
        """True if ``stats`` is a fragment of a broadband DM comb.

        Scans every cluster currently in the C2 window (all connected
        components in the graph) and delegates the box / DM-span decision
        to :func:`dsart.coinc.veto.dm_comb_detected`. Cheap because the
        dump path is throttled by the per-class holdoff, so this runs at
        most ~once per comb burst rather than per candidate.
        """
        if (
            not self._config.dm_comb_veto_enabled
            or self._config.dm_comb_min_clusters <= 0
        ):
            return False
        siblings: List[tuple] = []
        for comp in self._graph.components():
            if not comp:
                continue
            cs = compute_stats(comp)
            siblings.append((
                cs.l_median, cs.m_median, cs.dm_median,
                cs.t_peak_mjd * 86400.0,
            ))
        return dm_comb_detected(
            stats.l_median, stats.m_median, stats.t_peak_mjd * 86400.0,
            siblings,
            lm_tol_rad=self._config.dm_comb_lm_tol_arcsec * ARCSEC_TO_RAD,
            dt_s=self._config.dm_comb_dt_s,
            min_clusters=self._config.dm_comb_min_clusters,
            dm_span_min=self._config.dm_comb_dm_span_min_pc_cc,
        )

    async def _fire(
        self,
        stats: ClusterStats,
        members: List[WindowEntry],
        trigger_class,
        *,
        prev_holdoff: Optional[float] = None,
        on_fire: Optional[Callable[[], None]] = None,
    ) -> None:
        """Dispatch on the trigger-class action.

        ``on_fire`` (ring-led clusters: ``AnnulusPolicy.fire_commit``) is
        called exactly when a dump broadcast goes out -- after the mute, startup
        grace, dedupe, sidereal and DM-comb vetoes, the cluster-rate limiter,
        the dumps gate and the dump-rate cap -- and never for ``log_only``.

        ``prev_holdoff`` is the per-class ``last_fired_at`` snapshot
        captured before :meth:`CriteriaEvaluator.evaluate` advanced it.
        When ``action == "dump_all_gpus"`` and
        :attr:`_dumps_gate` reports ``enabled=False`` we use it to
        roll the timer back to its pre-evaluate value, so the very
        next match after the operator flips dumps on fires
        immediately rather than being eaten by a stale holdoff.
        """
        action = trigger_class.action
        now_utc = datetime.now(timezone.utc)

        # Search mute (elevation calibration slewing the dishes): fire
        # nothing, roll the holdoff back so the first trigger afterwards
        # fires immediately.
        muted, mute_reason = self._mute_gate.muted()
        if muted:
            self._counters["triggers_muted"] += 1
            if prev_holdoff is not None:
                self._criteria.restore_last_fired_at(
                    trigger_class.holdoff_key, prev_holdoff,
                )
            _LOG.info(
                "WOULD-FIRE class=%s action=%s n=%d snr_max=%.2f "
                "dm_med=%.2f suppressed=muted (%s)",
                trigger_class.name, action, stats.n_events,
                stats.snr_max, stats.dm_median, mute_reason,
            )
            return

        # M7.4 Phase 8c: startup grace window. During the corr-side RFI
        # bandpass warmup (~150 s) un-excised RFI leaks into the cubes and
        # the search detector fires on it, producing a burst of false
        # coincident triggers that reach C2 UNFLAGGED. Suppress the
        # trigger ACTION here (no dump fan-out / log_only record / plot /
        # event-dir), count it, and roll back the per-class holdoff so the
        # first genuine trigger after the window fires immediately.
        if self._in_startup_grace():
            self._counters["triggers_startup_grace"] += 1
            if prev_holdoff is not None:
                self._criteria.restore_last_fired_at(
                    trigger_class.holdoff_key, prev_holdoff,
                )
            elapsed = (
                time.monotonic() - self._first_batch_mono
                if self._first_batch_mono is not None else 0.0
            )
            _LOG.info(
                "WOULD-FIRE class=%s action=%s n=%d snr_max=%.2f "
                "dm_med=%.2f suppressed=startup_grace (%.0fs/%.0fs)",
                trigger_class.name, action, stats.n_events,
                stats.snr_max, stats.dm_median,
                elapsed, self._config.startup_grace_s,
            )
            return

        if action == "dump_all_gpus":
            # x2 D6 (flag, default off): a cluster that already produced a
            # dump (a member of it was dumped) is never dumped again under
            # another class -- the holdoff fall-through duplicate. Checked
            # before the name allocation so no name is consumed.
            if self._config.dedupe_fired_clusters and self._already_dumped(members):
                self._counters["dumps_dedup_suppressed"] += 1
                if prev_holdoff is not None:
                    self._criteria.restore_last_fired_at(
                        trigger_class.holdoff_key, prev_holdoff,
                    )
                _LOG.info(
                    "DUMP DEDUP-SUPPRESSED class=%s n=%d snr_max=%.2f "
                    "dm_med=%.2f -- cluster already dumped",
                    trigger_class.name, stats.n_events, stats.snr_max,
                    stats.dm_median,
                )
                return
            dumps_enabled = self._dumps_gate.enabled()
            event_name = self._allocator.allocate(stats.t_peak_mjd)
            self._last_event_name = event_name
            self._last_trigger_class = trigger_class.name
            self._last_event_mjd = stats.t_peak_mjd

            # 2026-06-14: feed the sidereal (l,m) veto registry from EVERY
            # dump-eligible cluster (independent of the dumps gate / other
            # suppressions) so it keeps learning stationary-RFI positions
            # during the dumps-off soak too. Then evaluate the two new
            # guards so we can report how often each WOULD suppress even
            # while the global dumps gate is off.
            if self._config.sidereal_veto_enabled:
                if self._veto.observe(stats.l_median, stats.m_median):
                    self._counters["sidereal_vetos_added"] += 1
                    _LOG.warning(
                        "SIDEREAL VETO added: l=%.6g m=%.6g rad "
                        "(n_active=%d, tol=%.0f\")",
                        stats.l_median, stats.m_median,
                        len(self._veto.active_regions()),
                        self._config.sidereal_veto_tol_arcsec,
                    )
                sidereal_vetoed = self._veto.is_vetoed(
                    stats.l_median, stats.m_median,
                )
            else:
                sidereal_vetoed = False
            cluster_rate_limited = self._cluster_rate.exceeded()

            # The hourly C2 CSV (csv_dir_c2, OUTSIDE the candidates
            # tree) is the unconditional audit trail. The per-event
            # directory under /dataz/dsa110/candidates is written ONLY
            # once the full cube set has landed (2026-06-09 operator
            # request): suppressed / rate-capped / under-delivered
            # events never leave a directory behind.
            self._c2_csv.append_row(
                stats_to_csv_row(
                    stats, trigger_class=trigger_class.name,
                    trigger=event_name,
                    schema=self._config.archive_schema,
                    opoint=self._config.opoint,
                ),
                now_utc=now_utc,
            )

            # Sidereal (l,m) veto: a stationary RFI / continuum position.
            # Suppress + roll back the per-class holdoff so a genuine
            # (non-vetoed) trigger of this class still fires immediately.
            # Checked before the global dumps gate so the soak logs show
            # the veto working even while dumps are off.
            if sidereal_vetoed:
                self._counters["dumps_sidereal_vetoed"] += 1
                self._criteria.restore_last_fired_at(
                    trigger_class.holdoff_key, prev_holdoff,
                )
                _LOG.warning(
                    "DUMP SIDEREAL-VETOED class=%s name=%s n=%d "
                    "snr_max=%.2f dm_med=%.2f l=%.6g m=%.6g -- stationary "
                    "(l,m) veto",
                    trigger_class.name, event_name, stats.n_events,
                    stats.snr_max, stats.dm_median,
                    stats.l_median, stats.m_median,
                )
                return

            # Broadband DM-comb veto: an impulsive terrestrial signal that
            # lit up many trial DMs at this (l,m)+time, split by the
            # time-only clusterer into several co-located clusters with a
            # wide DM span. Suppress + roll back the per-class holdoff so a
            # genuine (single-DM) trigger of this class still fires
            # immediately afterwards.
            if self._dm_comb_vetoed(stats):
                self._counters["dumps_dm_comb_vetoed"] += 1
                self._criteria.restore_last_fired_at(
                    trigger_class.holdoff_key, prev_holdoff,
                )
                _LOG.warning(
                    "DUMP DM-COMB-VETOED class=%s name=%s n=%d snr_max=%.2f "
                    "dm_med=%.2f l=%.6g m=%.6g -- broadband comb "
                    "(>=%d clusters within %.0f\"/%.1fs, DM span >%.0f)",
                    trigger_class.name, event_name, stats.n_events,
                    stats.snr_max, stats.dm_median,
                    stats.l_median, stats.m_median,
                    self._config.dm_comb_min_clusters,
                    self._config.dm_comb_lm_tol_arcsec,
                    self._config.dm_comb_dt_s,
                    self._config.dm_comb_dm_span_min_pc_cc,
                )
                return

            # Cluster-rate limiter: the sky is in an RFI storm
            # (fleet-wide cluster rate over the cap). Suppress the
            # dump-triggering action; holdoff stays advanced (transient
            # volume guard, like the dump-rate cap).
            if cluster_rate_limited:
                self._counters["dumps_cluster_rate_limited"] += 1
                _LOG.warning(
                    "DUMP RATE-LIMITED class=%s name=%s n=%d snr_max=%.2f "
                    "dm_med=%.2f (cluster rate %d >= %d / %.0fs) -- "
                    "skipping broadcast",
                    trigger_class.name, event_name, stats.n_events,
                    stats.snr_max, stats.dm_median,
                    self._cluster_rate.count(),
                    self._config.cluster_rate_max,
                    self._config.cluster_rate_window_s,
                )
                return

            if not dumps_enabled:
                # Suppressed path: NO UDP fan-out, NO event dir, NO
                # plot scheduling (there will be no cubes), and roll
                # back the per-class holdoff so the next genuine
                # trigger after dumps re-enable fires immediately.
                self._counters["triggers_suppressed"] += 1
                self._criteria.restore_last_fired_at(
                    trigger_class.holdoff_key, prev_holdoff,
                )
                _LOG.info(
                    "WOULD-DUMP class=%s name=%s n=%d snr_max=%.2f "
                    "dm_med=%.2f suppressed=dumps_disabled",
                    trigger_class.name, event_name, stats.n_events,
                    stats.snr_max, stats.dm_median,
                )
                return

            # 2026-05-30 dump-rate cap: even with dumps enabled, bound how
            # many full-fleet dump broadcasts fire per rolling window so a
            # persistently-noisy source cannot drive a cube-dump storm (the
            # proximate cause of the C2 stall). The hourly C2 CSV row above
            # is still written; we skip the UDP fan-out + plot scheduling
            # (and hence the event dir — no cubes, no dir).
            # Holdoff stays advanced so normal per-class backoff applies.
            if self._dump_rate_exceeded():
                self._counters["dumps_rate_capped"] += 1
                _LOG.warning(
                    "DUMP RATE-CAPPED class=%s name=%s n=%d snr_max=%.2f "
                    "dm_med=%.2f (>%d dumps / %.0fs) -- skipping broadcast",
                    trigger_class.name, event_name, stats.n_events,
                    stats.snr_max, stats.dm_median,
                    self._config.dump_rate_max_per_window,
                    self._config.dump_rate_window_s,
                )
                return
            self._record_dump_fire()
            if on_fire is not None:
                try:
                    on_fire()
                except Exception:  # noqa: BLE001 -- accounting must not stop a dump
                    _LOG.exception("on_fire callback failed (ignored)")
            if self._config.dedupe_fired_clusters:
                self._remember_dumped(members)

            if self._cutout_tracker is not None:
                # x2: on-demand cutouts from every expected half instead
                # of the 64-byte cube trigger (SPEC §9).
                self._fire_cutouts(event_name, stats, members, trigger_class)
                return

            result = self._broadcaster.broadcast(
                event_name=event_name,
                event_specnum=stats.peak_event_specnum,
                mjd_target=stats.t_peak_mjd,
                trigger_class_id=hash(trigger_class.name) & 0xFFFF,
            )
            ok = sum(1 for v in result.values() if v)
            fail = len(result) - ok
            self._counters["broadcast_send_ok"] += ok
            self._counters["broadcast_send_fail"] += fail
            self._counters["triggers_dump"] += 1

            # M7.4 Phase 6c.A: tag injection-matching members NOW (the
            # inject registry is time-sensitive; matching at archive
            # time would miss). matched_inj_id is side-effect-free and
            # walks the same registry the batch-time try_match consults.
            member_inj_ids: Dict[int, str] = {}
            for m in members:
                label = self._inject_matcher.matched_inj_id(
                    dm_pc_cc=m.dm_pc_cc,
                    l_rad=m.l_rad,
                    m_rad=m.m_rad,
                    width_samples=m.width_samples,
                    snr=m.snr,
                    event_specnum=m.event_specnum,
                    mjd=m.mjd,
                    sample_period_us=m.sample_period_us,
                )
                if label is not None:
                    member_inj_ids[id(m)] = label

            # Voltage-dump broadcast to the 16 corr nodes (NEW). Fires only
            # when (a) a voltage broadcaster is configured, (b) the
            # /cmd/c2/voltages_enabled kill-switch is on (default off), and
            # (c) the event is NOT an injection (synthetic events get no
            # voltages — legacy behaviour, saves ~103 GiB/event). The corr
            # VoltageTriggerListeners ignore the DUMP_VOLTAGE flag when off,
            # so a stray packet to a node without the retention service is a
            # harmless no-op. Best-effort, never blocks the cube path.
            self._maybe_broadcast_voltage(
                event_name=event_name,
                stats=stats,
                trigger_class=trigger_class,
                is_injection=bool(member_inj_ids),
            )

            # Schedule the event; the dispatcher loop watches for the
            # FULL cube set to arrive (or the deadline). The per-event
            # archive directory + CSVs + L3 metadata are written there,
            # only on a complete cube set.
            self._pending_plots[event_name] = _PendingPlot(
                event_name=event_name,
                submitted_at_monotonic=time.monotonic(),
                stats=stats,
                members=tuple(members),
                trigger_class_name=trigger_class.name,
                trigger_action=trigger_class.action,
                trigger_holdoff_s=trigger_class.holdoff_s,
                member_inj_ids=member_inj_ids,
            )
            _LOG.info(
                "DUMP class=%s name=%s n=%d snr_max=%.2f dm_med=%.2f "
                "broadcast=%d/%d",
                trigger_class.name, event_name, stats.n_events,
                stats.snr_max, stats.dm_median, ok, len(result),
            )
        elif action == "log_only":
            self._c2_csv.append_row(
                stats_to_csv_row(
                    stats, trigger_class=trigger_class.name,
                    trigger="",
                    schema=self._config.archive_schema,
                    opoint=self._config.opoint,
                ),
                now_utc=now_utc,
            )
            self._counters["triggers_log_only"] += 1
            _LOG.info(
                "LOG class=%s n=%d snr_max=%.2f dm_med=%.2f",
                trigger_class.name, stats.n_events, stats.snr_max,
                stats.dm_median,
            )
        else:
            _LOG.warning(
                "unknown trigger action %r for class %s; skipping",
                action, trigger_class.name,
            )

    # ----- x2: dump dedupe + cutout lifecycle ---------------------------

    _DEDUPE_MEMORY_S: float = 120.0

    @staticmethod
    def _member_key(m: WindowEntry) -> Tuple[int, int, int, int, int]:
        return (int(m.search_node_id), int(m.gpu_half), int(m.cube_id),
                int(m.event_specnum), int(m.dm_idx_global))

    def _already_dumped(self, members: Sequence[WindowEntry]) -> bool:
        now = time.monotonic()
        for k, t in list(self._fired_member_keys.items()):
            if now - t > self._DEDUPE_MEMORY_S:
                del self._fired_member_keys[k]
        return any(self._member_key(m) in self._fired_member_keys
                   for m in members)

    def _remember_dumped(self, members: Sequence[WindowEntry]) -> None:
        now = time.monotonic()
        for m in members:
            self._fired_member_keys[self._member_key(m)] = now

    def _tag_injection_members(
        self, members: Sequence[WindowEntry],
    ) -> Dict[int, str]:
        """id(member) -> inj_id for members matching a live injection."""
        out: Dict[int, str] = {}
        for m in members:
            label = self._inject_matcher.matched_inj_id(
                dm_pc_cc=m.dm_pc_cc,
                l_rad=m.l_rad,
                m_rad=m.m_rad,
                width_samples=m.width_samples,
                snr=m.snr,
                event_specnum=m.event_specnum,
                mjd=m.mjd,
                sample_period_us=m.sample_period_us,
            )
            if label is not None:
                out[id(m)] = label
        return out

    def _fire_cutouts(
        self,
        event_name: str,
        stats: ClusterStats,
        members: List[WindowEntry],
        trigger_class,
    ) -> None:
        """2x dump: request cutouts from every expected half, write the
        event dir + Level2 CSVs NOW (a C2 crash cannot lose the record),
        persist the pending state, then wait for per-half manifests."""
        assert self._cutout_tracker is not None
        cfg = self._config.cutout
        member_inj_ids = self._tag_injection_members(members)
        is_inj = bool(member_inj_ids)
        self._cutout_request_seq = (self._cutout_request_seq + 1) & 0xFFFFFFFF
        req = build_request(
            event_name=event_name, request_id=self._cutout_request_seq,
            stats=stats, members=members, cfg=cfg,
            trigger_class_name=trigger_class.name, is_injection=is_inj,
            plan=self._cutout_plan, plan_id=self._cutout_plan_id,
        )
        result = self._cutout_tracker.start(req, self._cutout_expected)
        ok = sum(1 for v in result.values() if v)
        self._counters["broadcast_send_ok"] += ok
        self._counters["broadcast_send_fail"] += len(result) - ok
        self._counters["triggers_dump"] += 1

        self._maybe_broadcast_voltage(
            event_name=event_name, stats=stats,
            trigger_class=trigger_class, is_injection=is_inj,
        )
        pointing_dec_deg, pointing_dec_meta = self._read_pointing_dec()
        l3_draft = stats_to_l3_metadata(
            event_name=event_name, stats=stats,
            trigger_class_name=trigger_class.name,
            trigger_action=trigger_class.action,
            holdoff_s=trigger_class.holdoff_s,
            inj_ids=member_inj_ids.values(),
            pointing_dec_deg=pointing_dec_deg,
            pointing_dec_meta=pointing_dec_meta,
            archive_schema=self._config.archive_schema,
            opoint=self._config.opoint,
        )
        pp = _PendingPlot(
            event_name=event_name,
            submitted_at_monotonic=time.monotonic(),
            stats=stats,
            members=tuple(members),
            trigger_class_name=trigger_class.name,
            trigger_action=trigger_class.action,
            trigger_holdoff_s=trigger_class.holdoff_s,
            member_inj_ids=member_inj_ids,
            mode="cutouts",
            expected_halves=tuple(self._cutout_expected),
            request=req,
            l3_draft=l3_draft,
            fired_unix=time.time(),
        )
        try:
            ev_dir = self._archive.create(event_name)
            self._archive.write_c2_cluster_csv(
                ev_dir, event_name, stats,
                trigger_class=trigger_class.name, trigger=event_name,
            )
            self._archive.write_c1_window_csv(
                ev_dir, event_name, list(members), trigger=event_name,
                inj_ids=member_inj_ids,
            )
            write_pending(ev_dir, self._pending_doc(pp))
        except Exception:                                  # noqa: BLE001
            _LOG.exception("cutout event %s: early archive write failed",
                           event_name)
        self._pending_plots[event_name] = pp
        _LOG.info(
            "DUMP class=%s name=%s n=%d snr_max=%.2f dm_med=%.2f "
            "cutout_request=%d sent=%d/%d inj=%s raw=%s",
            trigger_class.name, event_name, stats.n_events, stats.snr_max,
            stats.dm_median, req.request_id, ok, len(result), is_inj,
            req.wants_raw,
        )

    def _pending_doc(self, pp: _PendingPlot) -> Dict[str, Any]:
        req = pp.request
        return {
            "event_name": pp.event_name,
            "mode": pp.mode,
            "fired_unix": pp.fired_unix,
            "expected_halves": [list(sg) for sg in pp.expected_halves],
            "request": (
                {f: getattr(req, f) for f in req.__dataclass_fields__}
                if req is not None else None
            ),
            "l3_draft": pp.l3_draft,
            "trigger_class": pp.trigger_class_name,
        }

    def _finalise_event(
        self, pp: _PendingPlot, *, kind: str,
        present: Sequence[Tuple[int, int]], late_ok: bool,
        now_mono: float,
    ) -> Dict[str, Any]:
        """Write Level3 (+ products) for a pending event and queue its
        plots. Never deletes anything. Returns the products block."""
        tracker = self._cutout_tracker
        states = tracker.half_states(pp.event_name) if tracker else {}
        expected = pp.expected_halves or tuple(
            (int(s), g) for s in sorted(self._config.dump_broadcast_hosts)
            for g in (0, 1))
        products = products_block(
            kind=kind, expected=expected, present=present,
            half_states=states, opoint=self._config.opoint,
            plan_id=self._cutout_plan_id if kind == "cutouts" else 0,
            request=pp.request,
            raw=({"requested": bool(pp.request.wants_raw)}
                 if pp.request is not None else None),
        )
        name = pp.event_name
        try:
            if pp.l3_draft is not None:
                # Cutout mode: the CSVs were written at fire time and the
                # Level3 body was snapshotted then (also what a restarted
                # C2 recovers); only the products block is added now.
                ev_dir = self._archive.create(name)
                doc = dict(pp.l3_draft)
                doc["products"] = products
                self._archive.write_l3_metadata(ev_dir, name, doc)
            else:
                ev_dir = self._write_event_archive(pp, products=products)
            try:
                (ev_dir / "Level2" / "products_pending.json").unlink()
            except FileNotFoundError:
                pass
            self._counters["events_archived"] += 1
        except Exception:                                  # noqa: BLE001
            _LOG.exception("event archive write failed for %s "
                           "(plot still dispatched)", name)
        complete = products["status"] == "complete"
        self._counters["events_complete" if complete else "events_incomplete"] += 1
        self._counters["halves_missing"] += len(products["missing"])
        enqueue_event(
            self._plot_worker, name, self._config.event_archive_root,
            stats=pp.stats, members=list(pp.members),
        )
        self._counters["plots_dispatched"] += 1
        if tracker is not None:
            tracker.forget(name)
        if late_ok:
            self._finalised_cutouts[name] = (now_mono, products)
        log = _LOG.info if complete else _LOG.warning
        log(
            "FINALISE %s %s: %d/%d halves after %.1fs%s",
            name, products["status"], len(products["present"]),
            len(products["expected"]),
            now_mono - pp.submitted_at_monotonic,
            "" if complete else f" missing={products['missing']}",
        )
        return products

    def _scan_pending_cutouts(self, now_mono: float) -> None:
        """Cutout-mode dispatcher pass: finalise on a full manifest set or
        at ``coinc.cutout.wait_s`` (incomplete, recorded, never deleted);
        then fold late manifests into recently finalised events."""
        from ..x2.cutout.products import halves_with_products

        cfg = self._config.cutout
        for name, pp in list(self._pending_plots.items()):
            ev_dir = self._config.event_archive_root / name
            _kind, present, _n = halves_with_products(ev_dir)
            want = set(pp.expected_halves)
            age = now_mono - pp.submitted_at_monotonic
            if (want and want <= present) or age >= cfg.wait_s:
                self._pending_plots.pop(name, None)
                self._finalise_event(
                    pp, kind="cutouts", present=sorted(present),
                    late_ok=True, now_mono=now_mono,
                )
        for name, (t_fin, products) in list(self._finalised_cutouts.items()):
            if now_mono - t_fin > cfg.late_accept_s:
                del self._finalised_cutouts[name]
                continue
            if not products.get("missing"):
                del self._finalised_cutouts[name]
                continue
            ev_dir = self._config.event_archive_root / name
            _kind, present, _n = halves_with_products(ev_dir)
            labels = {f"s{s}g{g}" for s, g in present}
            newly = sorted(lb for lb in products["missing"] if lb in labels)
            if not newly:
                continue
            self._record_late_halves(ev_dir, name, products, newly)

    def _record_late_halves(
        self, ev_dir: Path, name: str, products: Dict[str, Any],
        newly: Sequence[str],
    ) -> None:
        """Append late halves to Level3 ``products.late`` (C3 is not re-run;
        the plots can be regenerated)."""
        l3 = ev_dir / "Level3" / f"{name}.json"
        try:
            with l3.open("r", encoding="utf-8") as fh:
                doc = json.load(fh)
        except FileNotFoundError:
            # C3 REJECTed it and moved Level3 to candidates_rejected; the
            # cutouts stay with the tombstone. Stop watching (this used to
            # warn every pass for the whole late_accept_s, 2026-11-20).
            self._finalised_cutouts.pop(name, None)
            self._counters["late_cutouts_after_reject"] = (
                self._counters.get("late_cutouts_after_reject", 0) + 1)
            _LOG.info("late cutouts for %s (%s) arrived after its Level3 left %s "
                      "(C3 reject); not recorded", name, ", ".join(newly), ev_dir)
            return
        except (OSError, ValueError) as exc:
            _LOG.warning("late cutouts for %s: cannot read %s: %s", name, l3, exc)
            return
        block = doc.setdefault("products", products)
        late = list(block.get("late", []))
        for lb in newly:
            late.append({"half": lb, "t_unix": time.time()})
            block.get("missing", {}).pop(lb, None)
            products.get("missing", {}).pop(lb, None)
        block["late"] = late
        self._archive.write_l3_metadata(ev_dir, name, doc)
        self._counters["events_finalised_late"] += 1
        _LOG.info("LATE cutouts for %s: %s", name, ", ".join(newly))

    def _recover_pending_cutout_events(self) -> int:
        """Re-adopt cutout events a previous C2 process fired but never
        finalised (``Level2/products_pending.json`` without Level3)."""
        root = self._config.event_archive_root
        cfg = self._config.cutout
        if not root.is_dir():
            return 0
        now_unix = time.time()
        now_mono = time.monotonic()
        n = 0
        horizon = cfg.late_accept_s + cfg.wait_s
        try:
            entries = list(os.scandir(root))
        except OSError:
            return 0
        for ent in entries:
            try:
                if not ent.is_dir() or now_unix - ent.stat().st_mtime > horizon:
                    continue
            except OSError:
                continue
            ev_dir = Path(ent.path)
            if (ev_dir / "Level3" / f"{ent.name}.json").exists():
                continue
            doc = read_pending(ev_dir)
            if not doc or doc.get("mode") != "cutouts":
                continue
            req = None
            if isinstance(doc.get("request"), dict):
                try:
                    req = wire.CutoutRequest(**doc["request"])
                except (TypeError, ValueError):
                    req = None
            age = max(0.0, now_unix - float(doc.get("fired_unix") or now_unix))
            pp = _PendingPlot(
                event_name=ent.name,
                submitted_at_monotonic=now_mono - age,
                stats=None,  # type: ignore[arg-type]
                members=(),
                trigger_class_name=str(doc.get("trigger_class", "")),
                mode="cutouts",
                expected_halves=tuple(
                    (int(s), int(g)) for s, g in doc.get("expected_halves", [])),
                request=req,
                l3_draft=doc.get("l3_draft"),
                fired_unix=float(doc.get("fired_unix") or now_unix),
            )
            self._pending_plots[ent.name] = pp
            if req is not None and self._cutout_tracker is not None:
                # Track again; re-send only while the halves' raw rings can
                # still hold the window (the deadline the request carries).
                if age <= float(req.deadline_s):
                    self._cutout_tracker.start(req, pp.expected_halves)
            n += 1
        if n:
            self._counters["events_recovered"] += n
            _LOG.warning("recovered %d pending cutout event(s) after restart", n)
        return n

    async def _cutout_ack_loop(self) -> None:
        """Resend unacknowledged cutout requests (0.5 s cadence)."""
        try:
            while True:
                await asyncio.sleep(0.5)
                if self._cutout_tracker is not None:
                    self._cutout_tracker.service_resends()
        except asyncio.CancelledError:
            return

    async def _start_cutout_status_endpoint(self) -> None:
        if self._cutout_tracker is None:
            return
        loop = asyncio.get_running_loop()
        cfg = self._config.cutout
        try:
            transport, _ = await loop.create_datagram_endpoint(
                lambda: CutoutStatusProtocol(self._cutout_tracker),
                local_addr=(cfg.status_bind_host, int(cfg.status_port)),
            )
            self._cutout_status_transport = transport
            _LOG.info("cutout status endpoint bound %s:%d",
                      cfg.status_bind_host, cfg.status_port)
        except OSError as exc:
            # Status is advisory (manifests are authoritative): keep going.
            _LOG.error("cutout status endpoint bind %s:%d failed: %r",
                       cfg.status_bind_host, cfg.status_port, exc)

    # ----- background loops --------------------------------------------

    async def _housekeep_loop(self) -> None:
        """Hourly CSV rotation check + retention enforcement."""
        try:
            while True:
                await asyncio.sleep(60.0)
                now_utc = datetime.now(timezone.utc)
                rotated = int(self._c2_csv.maybe_rotate(now_utc))
                removed = self._c2_csv.housekeep(now_utc)
                if self._c1_csv is not None:
                    rotated += int(self._c1_csv.maybe_rotate(now_utc))
                    removed += self._c1_csv.housekeep(now_utc)
                self._counters["csv_rotations"] += rotated
                self._counters["csv_removed"] += removed
                # M7.6: refresh the rolling ~24h C2 view (single file the
                # C2 hiplot can pin) by concatenating the recent hourly
                # C2 CSVs. Best-effort; never let it sink the loop.
                win = int(self._config.c2_rolling_window_hours)
                if win > 0:
                    try:
                        # x2 D6: off the event loop. Re-reading 24 h of
                        # CSV synchronously stalled C1 ingest for the
                        # duration; the output is identical, only the
                        # thread changes (a row appended mid-read shows
                        # up in the next refresh, 60 s later).
                        await asyncio.to_thread(
                            concat_recent_hourly,
                            self._config.csv_dir_c2, "c2",
                            now_utc=now_utc, window_hours=win,
                            out_name="c2_last24h.csv",
                        )
                    except Exception:                          # noqa: BLE001
                        _LOG.warning(
                            "c2 rolling-24h concat failed", exc_info=True,
                        )
        except asyncio.CancelledError:
            return

    def _write_event_archive(
        self, pp: _PendingPlot,
        products: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        """Materialise ``<archive_root>/<event_name>/`` (dir tree +
        Level2 CSVs + Level3 metadata) for a completed cube set.

        Deferred from fire time (2026-06-09) so the directory only
        ever exists for events whose full cube set landed. The
        ``cubes/`` subdir typically already exists — the search-node
        uploaders rsync straight into it — and ``create()`` is
        idempotent over it.
        """
        name = pp.event_name
        ev_dir = self._archive.create(name)
        self._archive.write_c2_cluster_csv(
            ev_dir, name, pp.stats,
            trigger_class=pp.trigger_class_name, trigger=name,
        )
        self._archive.write_c1_window_csv(
            ev_dir, name, list(pp.members), trigger=name,
            inj_ids=pp.member_inj_ids,
        )
        pointing_dec_deg, pointing_dec_meta = self._read_pointing_dec()
        self._archive.write_l3_metadata(
            ev_dir, name,
            stats_to_l3_metadata(
                event_name=name,
                stats=pp.stats,
                trigger_class_name=pp.trigger_class_name,
                trigger_action=pp.trigger_action,
                holdoff_s=pp.trigger_holdoff_s,
                inj_ids=pp.member_inj_ids.values(),
                pointing_dec_deg=pointing_dec_deg,
                pointing_dec_meta=pointing_dec_meta,
                archive_schema=self._config.archive_schema,
                opoint=self._config.opoint,
                products=products,
            ),
        )
        return ev_dir

    def _read_pointing_dec(self) -> Tuple[Optional[float], Dict[str, Any]]:
        """Snapshot the array pointing declination for the L3 archive.

        Reads ``/mon/array/dec`` (config ``pointing_dec_etcd_key``) ONCE
        per event at archive time so the event's absolute sky position
        stays recoverable: the ``c2.l_median``/``c2.m_median`` offsets are
        relative to this pointing, and the live key is overwritten with no
        history on every re-point. Mirrors the read pattern C3 uses for
        the bbproc beamform (``c3._resolve_pointing_dec``).

        Best-effort: any failure (store down, missing key, malformed doc,
        non-numeric / non-finite / out-of-range ``dec_deg``) yields
        ``(None, meta)`` and a WARNING so
        the archive path never crashes on a hung / missing etcd. The
        underlying ``DsaStore``/``etcd3`` client carries its own
        connection timeout, so a single non-responsive read cannot stall
        the archive path (same guarantee the gal_dm poll relies on).
        Returns ``(dec_deg, meta)`` where ``meta`` is
        ``{"etcd_key", "read_unix"}`` for provenance.
        """
        key = self._config.pointing_dec_etcd_key
        meta: Dict[str, Any] = {"etcd_key": key, "read_unix": time.time()}
        if not key or not self._mon_store.available:
            _LOG.warning(
                "pointing dec: store unavailable or no key configured; "
                "c2.pointing_dec_deg will be null",
            )
            return None, meta
        try:
            dd = self._mon_store.get_dict(key) or {}
            dec = float(dd["dec_deg"])
            # Non-finite dec must never reach the archive: json.dumps
            # would emit a literal NaN/Infinity token — invalid strict
            # JSON that breaks non-Python consumers. Out-of-range dec is
            # corrupt. Both → null (matches the gal_dm isfinite
            # precedent in archive.py).
            if not math.isfinite(dec) or not -90.0 <= dec <= 90.0:
                raise ValueError(
                    f"dec_deg={dec!r} non-finite or out of range [-90, 90]")
        except Exception as exc:  # noqa: BLE001
            _LOG.warning(
                "pointing dec: read of %s failed (%s); "
                "c2.pointing_dec_deg will be null", key, exc,
            )
            return None, meta
        return dec, meta

    def _discard_partial_event_dir(self, name: str) -> None:
        """Remove a partial ``<archive_root>/<name>/`` left behind by
        cube rsyncs for an event that never completed. Validated +
        best-effort; never raises."""
        if not name or "/" in name or name.startswith("."):
            return
        ev_dir = self._config.event_archive_root / name
        if not ev_dir.is_dir():
            return
        try:
            shutil.rmtree(ev_dir)
            _LOG.info("removed partial event dir %s", ev_dir)
        except OSError as exc:
            _LOG.warning("could not remove partial dir %s: %s", ev_dir, exc)

    async def _plot_dispatcher_loop(self) -> None:
        """Periodically scan pending events.

        * Full cube set arrived → write the per-event archive dir +
          CSVs + L3 metadata, then dispatch the plot job.
        * Deadline expired with an incomplete set → discard: no
          archive dir is written and any partial ``cubes/`` rsynced
          by the search nodes is deleted (2026-06-09: a burst dir in
          /dataz/dsa110/candidates exists iff ALL cubes were dumped).

        A straggler rsync can re-create a partial dir moments after
        the deadline discard; ``_discarded_events`` re-sweeps each
        discarded name once more after ``_DISCARD_RESWEEP_S``.
        """
        try:
            while True:
                await asyncio.sleep(self._config.plot_dispatch_poll_s)
                self._scan_pending_events(time.monotonic())
        except asyncio.CancelledError:
            return

    def _scan_pending_events(self, now_mono: float) -> None:
        """One dispatcher pass (factored out of the loop for tests)."""
        if self._cutout_tracker is not None:
            # x2: manifest-counted halves, finalise-never-delete.
            self._scan_pending_cutouts(now_mono)
            return
        # Re-sweep straggler partial dirs from earlier discards.
        for name, t_disc in list(self._discarded_events.items()):
            if now_mono - t_disc >= self._DISCARD_RESWEEP_S:
                self._discard_partial_event_dir(name)
                del self._discarded_events[name]

        if not self._pending_plots:
            return
        ready: List[str] = []
        expired: List[Tuple[str, int]] = []
        for name, pp in list(self._pending_plots.items()):
            cubes_dir = (
                self._config.event_archive_root / name / "cubes"
            )
            n_cubes = 0
            if cubes_dir.is_dir():
                n_cubes = sum(
                    1 for p in cubes_dir.glob("cube_s*_g*_*.npz")
                    if p.is_file()
                )
            age = now_mono - pp.submitted_at_monotonic
            if n_cubes >= self._config.plot_expected_cube_count:
                ready.append(name)
            elif age >= self._config.plot_cube_wait_s:
                expired.append((name, n_cubes))
        for name in ready:
            pp = self._pending_plots.pop(name)
            try:
                self._write_event_archive(pp)
                self._counters["events_archived"] += 1
            except Exception:                              # noqa: BLE001
                _LOG.exception(
                    "event archive write failed for %s "
                    "(plot still dispatched)", name,
                )
            enqueue_event(
                self._plot_worker, name,
                self._config.event_archive_root,
                stats=pp.stats, members=list(pp.members),
            )
            self._counters["plots_dispatched"] += 1
            _LOG.info(
                "plot dispatched for %s (waited %.1fs)",
                name, now_mono - pp.submitted_at_monotonic,
            )
        for name, n_cubes in expired:
            pp_exp = self._pending_plots.pop(name, None)
            if (self._config.partial_event_policy == PARTIAL_POLICY_ARCHIVE
                    and pp_exp is not None):
                # 1x≠ (flag): keep the event with its incomplete cube set
                # recorded in Level3 ``products`` instead of deleting it.
                from ..x2.cutout.products import cube_file_halves
                _files, halves = cube_file_halves(
                    self._config.event_archive_root / name / "cubes")
                self._finalise_event(
                    pp_exp, kind="cubes", present=sorted(halves),
                    late_ok=False, now_mono=now_mono,
                )
                continue
            self._counters["events_incomplete_discarded"] += 1
            _LOG.warning(
                "DISCARD %s: %d/%d cubes after %.0fs -- no "
                "event dir written; partial cubes removed",
                name, n_cubes,
                self._config.plot_expected_cube_count,
                self._config.plot_cube_wait_s,
            )
            self._discard_partial_event_dir(name)
            self._discarded_events[name] = now_mono

    def _sync_veto_registry(self) -> None:
        """Per-tick veto-registry housekeeping: honour an operator clear
        command, expire stale regions, and publish/persist to etcd when
        the registry changed. Best-effort; never raises into the loop."""
        try:
            # 1. Operator clear command (dashboard Control tab). Mirrors
            #    the dumps-gate command pattern: a newer ``ts`` than the
            #    last we applied triggers a full wipe.
            clr = self._mon_store.get_dict(self._config.sidereal_veto_clear_key)
            if isinstance(clr, Mapping):
                ts = clr.get("ts")
                if (
                    isinstance(ts, (int, float))
                    and float(ts) > self._veto_clear_ts_applied
                ):
                    n = self._veto.clear()
                    self._veto_clear_ts_applied = float(ts)
                    _LOG.warning(
                        "sidereal veto registry CLEARED by operator "
                        "(actor=%s, dropped %d region(s))",
                        clr.get("actor", "?"), n,
                    )
            # 2. Expire stale regions (rolling 24h off last hit).
            self._veto.expire()
            # 3. Publish + persist when the registry changed.
            if self._veto.generation != self._veto_published_gen:
                self._mon_store.put_dict(
                    self._config.sidereal_veto_mon_key,
                    self._veto.to_payload(),
                )
                self._mon_store.put_dict(
                    self._config.sidereal_veto_cnf_key,
                    self._veto.to_full_payload(),
                )
                self._veto_published_gen = self._veto.generation
        except Exception:  # noqa: BLE001
            _LOG.exception("sidereal veto registry sync failed (continuing)")

    async def _mon_publish_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self._config.mon_publish_interval_s)
                self._sync_veto_registry()
                gal_dm = self._current_gal_dm_max_los()
                _veto_active = self._veto.active_regions()
                payload: Dict[str, Any] = {
                    "ts_unix": time.time(),
                    "uptime_s": time.time() - self._started_unix,
                    "window_size": len(self._window),
                    "graph_size": len(self._graph),
                    # 2026-07-21 drain-collapse guard: live ingest-queue
                    # depth + capacity. ingest_queue_size approaching
                    # ingest_queue_depth (and ingest_batches_dropped in
                    # counters climbing) means C2 is the bottleneck.
                    "ingest_queue_size": len(self._ingest_buf),
                    "ingest_queue_depth": self._ingest_max,
                    "pending_plots": len(self._pending_plots),
                    "last_event_name": self._last_event_name,
                    "last_trigger_class": self._last_trigger_class,
                    "last_event_mjd": self._last_event_mjd,
                    "receiver": self._receiver.counters.snapshot(),
                    "counters": self._mon_counters(),
                    "gal_dm_max_los_pc_cc": (
                        float(gal_dm) if gal_dm is not None else None
                    ),
                    "gal_dm_polls_ok": self._gal_dm_polls_ok,
                    "gal_dm_polls_fail": self._gal_dm_polls_fail,
                    "dumps_enabled": bool(self._dumps_gate.enabled()),
                    "muted": bool(self._mute_gate.muted()[0]),
                    "mute_reason": self._mute_gate.muted()[1],
                    "dumps_gate_reads": int(self._dumps_gate.read_count),
                    "dumps_gate_fails": int(self._dumps_gate.fail_count),
                    "voltages_enabled": bool(self._voltages_gate.enabled()),
                    "voltages_gate_reads": int(self._voltages_gate.read_count),
                    "voltages_gate_fails": int(self._voltages_gate.fail_count),
                    "voltage_broadcast_configured": (
                        self._voltage_broadcaster is not None
                    ),
                    "inject_match": self._inject_matcher.snapshot(),
                    "cluster_rate": int(self._cluster_rate.count()),
                    "cluster_rate_max": int(self._config.cluster_rate_max),
                    "sidereal_vetos_active": len(_veto_active),
                    "sidereal_veto_tol_arcsec": float(
                        self._config.sidereal_veto_tol_arcsec
                    ),
                    "dm_comb_veto_enabled": bool(
                        self._config.dm_comb_veto_enabled
                    ),
                    "dm_comb_dm_span_min_pc_cc": float(
                        self._config.dm_comb_dm_span_min_pc_cc
                    ),
                }
                if self._config.opoint:
                    payload["opoint"] = self._config.opoint
                    payload["opoint_selection"] = self._config.opoint_selection
                    payload["plan_id"] = (
                        f"0x{self._cutout_plan_id:016x}"
                        if self._cutout_plan_id else
                        (self._config.active_plan_id or None))
                if self._cutout_tracker is not None:
                    payload["cutout_pending_events"] = len(self._pending_plots)
                    payload["cutout_expected_halves"] = len(self._cutout_expected)
                    payload["cutout_late_watch"] = len(self._finalised_cutouts)
                self._mon_store.put_dict(
                    self._config.mon_etcd_key, payload,
                )
        except asyncio.CancelledError:
            return

    def _mon_counters(self) -> Dict[str, int]:
        """Service counters (+ the cutout tracker's, when the x2 lifecycle
        is on) for ``/mon/c2/h23 counters`` -> Influx ``c2_service``."""
        out = dict(self._counters)
        if self._cutout_tracker is not None:
            out.update(self._cutout_tracker.counters)
        for k, v in self._annulus.counters.items():
            out[f"annulus_{k}"] = int(v)
        return out

    # ----- galactic-DM poller ------------------------------------------

    def _current_gal_dm_max_los(self) -> Optional[float]:
        """Return the freshest gal_dm_max_los value (pc/cc), or None.

        Falls back to None when the cached poll value is older than
        ``gal_dm_max_age_s``; in that case ClusterStats records nan and
        criteria predicates that gate on the fraction don't match.
        Operator-pinned overrides bypass the age check entirely.
        """
        if self._config.gal_dm_max_los_override is not None:
            return float(self._config.gal_dm_max_los_override)
        if (
            self._gal_dm_value_pc_cc is None
            or self._gal_dm_fetched_at_mono is None
        ):
            return None
        age = time.monotonic() - self._gal_dm_fetched_at_mono
        if age > self._config.gal_dm_max_age_s:
            return None
        return self._gal_dm_value_pc_cc

    async def _gal_dm_poll_loop(self) -> None:
        """Refresh ``/mon/array/gal_dm`` periodically.

        On every successful poll, replaces the in-memory value. Failures
        (etcd outage, missing key, malformed payload) just bump the
        ``gal_dm_polls_fail`` counter — the existing cached value is
        kept until it ages out via ``_current_gal_dm_max_los``. The
        very first poll runs immediately so the operator can confirm
        the wiring on startup.
        """
        if not self._mon_store.available:
            _LOG.warning(
                "gal_dm poll loop: DsaStore unavailable; "
                "dm_galactic_fraction will stay nan",
            )
            return
        key = self._config.gal_dm_etcd_key
        interval = float(self._config.gal_dm_poll_interval_s)
        try:
            while True:
                doc = self._mon_store.get_dict(key)
                ok = False
                if doc is not None and isinstance(doc, Mapping):
                    val = doc.get("gal_dm")
                    try:
                        v = float(val) if val is not None else None
                    except (TypeError, ValueError):
                        v = None
                    if v is not None and math.isfinite(v) and v > 0.0:
                        self._gal_dm_value_pc_cc = v
                        self._gal_dm_fetched_at_mono = time.monotonic()
                        self._gal_dm_polls_ok += 1
                        ok = True
                if not ok:
                    self._gal_dm_polls_fail += 1
                    _LOG.debug(
                        "gal_dm poll: bad/missing value at %s (doc=%r)",
                        key, doc,
                    )
                # First poll is logged at INFO so the operator sees the
                # wiring on startup; subsequent polls are DEBUG.
                if self._gal_dm_polls_ok == 1:
                    _LOG.info(
                        "gal_dm: first successful poll, value=%.3f pc/cc",
                        self._gal_dm_value_pc_cc,
                    )
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            return

    # ----- signals ------------------------------------------------------

    def _install_signal_handlers(
        self, loop: asyncio.AbstractEventLoop,
    ) -> None:
        def _on_term() -> None:
            _LOG.info("SIGTERM/SIGINT received; stopping")
            if self._stop_event is not None:
                self._stop_event.set()

        def _on_hup() -> None:
            _LOG.info("SIGHUP received; reloading criteria")
            try:
                self._criteria.force_reload()
            except Exception:  # noqa: BLE001
                _LOG.exception("criteria reload failed")

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, _on_term)
            except (NotImplementedError, RuntimeError):
                pass
        try:
            loop.add_signal_handler(signal.SIGHUP, _on_hup)
        except (NotImplementedError, RuntimeError):
            pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config", type=Path,
        default=Path(
            "/home/ubuntu/vikram/dev/dsa110-rt/configs/dsart_search_rt.yaml",
        ),
        help="YAML config; reads the 'coinc:' top-level block.",
    )
    p.add_argument(
        "--criteria", type=Path, default=None,
        help="Optional override for coinc.trigger_criteria_path.",
    )
    p.add_argument(
        "--bind-host", type=str, default=None,
        help="Override coinc.bind.host.",
    )
    p.add_argument(
        "--bind-port", type=int, default=None,
        help="Override coinc.bind.port.",
    )
    p.add_argument(
        "--archive-root", type=Path, default=None,
        help="Override coinc.event_archive_root.",
    )
    p.add_argument(
        "--name-allocator-offline", action="store_true",
        help="Force the FallbackAllocator (no etcd / event.names).",
    )
    p.add_argument(
        "--log-level", default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    from ..x2.opoint_runtime import add_opoint_argument
    add_opoint_argument(parser=p)
    return p


async def _run_async(args: argparse.Namespace) -> int:
    override: Dict[str, Any] = {}
    if args.bind_host or args.bind_port:
        bind = {}
        if args.bind_host:
            bind["host"] = args.bind_host
        if args.bind_port:
            bind["port"] = args.bind_port
        override["bind"] = bind
    if args.archive_root is not None:
        override["event_archive_root"] = str(args.archive_root)
    if args.criteria is not None:
        override["trigger_criteria_path"] = str(args.criteria)
    if args.name_allocator_offline:
        override["name_allocator_offline"] = True
    # x2 (SPEC §10): the op-point is resolved ONCE at startup (/cnf/opoint
    # unless --opoint names one); it selects the config set file and is
    # fixed for the process lifetime (a switch restarts C2).
    from ..x2.opoint_runtime import select_service_config
    active, cfg_path = select_service_config(
        args.config, cli_opoint=getattr(args, "opoint", "auto"))
    override["opoint"] = active.opoint_id
    override["opoint_selection"] = active.selection
    if active.plan_id:
        override["active_plan_id"] = str(active.plan_id)
    cut = None
    if active.plan_path:
        with Path(cfg_path).open("r", encoding="utf-8") as fh:
            cut = dict(((yaml.safe_load(fh) or {}).get("coinc") or {})
                       .get("cutout") or {})
        if not cut.get("plan_path"):
            cut["plan_path"] = active.plan_path
            override["cutout"] = cut

    cfg = CoincidencerConfig.from_yaml(cfg_path, override=override)
    svc = CoincidencerService(cfg)
    return await svc.run()


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    sys.exit(main())
