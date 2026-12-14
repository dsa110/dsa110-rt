"""C3 — voltage-dump collector + cube-veto service (h23).

The dsa110-rt replacement for the legacy ``dsa110-T3`` voltage handler.
C3 watches the candidate archive C2 materialises and, for each completed
event:

  1. runs the cube-morphology veto (:mod:`dsart.coinc.cube_veto`),
     ALWAYS keeping injections and anything ambiguous;
  2. KEEP   → collects the 16 per-corr staged voltage fragments into
     ``<cand>/Level2/voltages/`` (:mod:`dsart.coinc.voltage_collect`),
     writes a collection report, and (optionally) frees the corr staging;
  3. REJECT → conservative cleanup: tell the corr nodes to delete their
     staged voltages, delete the bulky ``cubes/*.npz``, and MOVE the
     event's metadata + plots to ``candidates_rejected/<event>/`` with a
     full ``REJECT.json`` audit. Never an outright ``rm -rf``.

Rollout safety: ``flag_only`` (default **True**) makes C3 log every
decision + write the audit sidecar but skip all destructive REJECT
actions — the report's "flag-first for a few days, confirm 0 real losses,
then enable auto-delete" plan. Voltage collection (non-destructive) still
runs in flag-only mode.

See ``docs/voltage_dumps/VOLTAGE_DUMP_C3_DESIGN.md``.
"""

from __future__ import annotations

import argparse
import dataclasses
import asyncio
import json
import logging
import math
import queue
import shutil
import signal
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set

import numpy as np
import yaml

from ..coinc.broadcast import DEFAULT_VOLTAGE_PORT, VoltageBroadcaster
from ..coinc.cube_veto import (
    CubeVetoThresholds,
    VetoDecision,
    compute_metrics,
    confirmed_injection_id,
    decide,
    event_is_injection,
)
from ..coinc.dmt_ridge import event_ridge, narrowband_verdict, r12_bw_max
from ..coinc.cal_hdf5_archive import CalHdf5Config
from ..coinc.cal_hdf5_archive import archive_event as cal_hdf5_archive_event
from ..coinc.filterbank import FilterbankConfig, run_for_event
from ..coinc.voltage_collect import (
    CorrNode,
    collect_fragments,
    collection_done,
    plan_fragments,
    plan_manifests,
    rsync_pull,
)
from .slack_notify import SlackNotifier, SlackNotifyConfig

LOG = logging.getLogger("dsart.services.c3")


def _r12_note(r12: Mapping[str, Any]) -> str:
    """Log suffix: ' r12=FLAG@1341.3MHz(B0.79 f0.60 98sig)', ' r12=pass@...', ' r12=n/a(...)'."""
    if not r12:
        return ""
    f = r12.get("features") or {}
    if not r12.get("ok"):
        return f" r12=n/a({str(r12.get('reason', ''))[:40]})"
    tag = ("REJECT" if r12.get("acted") else "FLAG") if r12.get("would_reject") else "pass"
    return (f" r12={tag}@{f.get('freq_mhz', 0):.1f}MHz(B{f.get('bw_fit_mhz', 0):.2f} "
            f"f{f.get('f_fit', 0):.2f} {f.get('fit_sigma', 0):.0f}sig)")


def _count_pngs(d: Path) -> int:
    try:
        return sum(1 for _ in d.glob("*.png"))
    except OSError:
        return 0

__all__ = ["C3Config", "C3Service", "C3_FLAG_ONLY_KEY", "main"]

#: Runtime override key for the keep/delete mode, written by the
#: dashboard Control tab ("C3 reject mode" panel) as
#: ``{"flag_only": bool, "ts": float, "actor": str, "reason": str}``.
#: When the key is present C3 uses its ``flag_only`` value on every
#: event; when it is absent (or malformed, or etcd is unreachable) C3
#: falls back to the configured / CLI default (which itself defaults to
#: the safe ``flag_only=True``). This makes the destructive REJECT path
#: a deliberate, audited, fail-safe flip rather than a config redeploy.
#: Mirrored by ``tools/dashboard/dsa_monitor/voltage_controls.py``;
#: drift is caught by ``tests/test_voltage_controls.py``.
C3_FLAG_ONLY_KEY: str = "/cmd/c3/flag_only"


@dataclass(frozen=True)
class R12Config:
    """R12: DM-time ridge narrow-band rule (docs/x2/dmt_ridge_study).

    The candidate's cutout DM-time plane (light curve at the trigger pixel)
    shows a narrow-band impulse as a line through the trigger whose slope is
    its frequency and whose in-focus DM range is w nu^3 / (2 k B); R12 fires
    when the fitted bandwidth B <= ``bw_max_mhz`` and the line carries the
    trigger (``f_min``) at ``sigma_min``. ``mode``: "shadow" records the
    features and the would-be verdict and never acts; "reject" REJECTs a
    non-injection event R12 fires on (rule ``R12_narrowband``; voltages and
    cubes go with the usual REJECT cleanup). Injections are never rejected
    by R12; one it fires on is counted (``r12_injection_flagged``).
    """

    enabled: bool = False
    mode: str = "shadow"
    bw_max_mhz: float = 6.0
    #: Width scaling of the bandwidth cut (2026-12-04): a line's in-focus DM
    #: range grows with the trigger width, so B is resolved worse for wide
    #: triggers (the 16.8 ms emitter lines fit 6-15 MHz). With
    #: ``bw_width_ref`` > 0 the cut is min(bw_max_cap_mhz,
    #: bw_max_mhz * sqrt(max(1, w / bw_width_ref))), w the trigger width in
    #: T_ext samples. 0 = the flat ``bw_max_mhz`` (pre-2026-12-04).
    bw_width_ref: float = 0.0
    bw_max_cap_mhz: float = 0.0
    f_min: float = 0.45
    sigma_min: float = 8.0
    plane: str = "pix"
    #: stacked DM-time plane (float16) + features per event, OUTSIDE the
    #: event dir (survives REJECT moves and candidate clean-up); "" = off
    archive_dir: str = ""

    @classmethod
    def from_dict(cls, d: Optional[Mapping[str, Any]]) -> "R12Config":
        d = dict(d or {})
        mode = str(d.get("mode", "shadow"))
        if mode not in ("shadow", "reject"):
            raise ValueError(f"c3.r12.mode={mode!r}: 'shadow' or 'reject'")
        plane = str(d.get("plane", "pix"))
        if plane not in ("pix", "max"):
            raise ValueError(f"c3.r12.plane={plane!r}: 'pix' or 'max'")
        return cls(enabled=bool(d.get("enabled", False)), mode=mode,
                   bw_max_mhz=float(d.get("bw_max_mhz", 6.0)),
                   bw_width_ref=float(d.get("bw_width_ref", 0.0) or 0.0),
                   bw_max_cap_mhz=float(d.get("bw_max_cap_mhz", 0.0) or 0.0),
                   f_min=float(d.get("f_min", 0.45)),
                   sigma_min=float(d.get("sigma_min", 8.0)), plane=plane,
                   archive_dir=str(d.get("archive_dir", "") or ""))


def _newest_ctime(root: Path) -> float:
    """Newest ctime of ``root`` and everything under it (rsync -a keeps the
    source mtimes, so when a file landed shows only in its ctime)."""
    newest = root.stat().st_ctime
    for f in root.rglob("*"):
        try:
            newest = max(newest, f.stat().st_ctime)
        except OSError:
            continue
    return newest


@dataclass(frozen=True)
class C3Config:
    archive_root: Path = Path("/dataz/dsa110/candidates")
    rejected_root: Path = Path("/dataz/dsa110/candidates_rejected")
    state_path: Path = Path("/dataz/dsa110/operations/c3/c3_state.json")
    # Durable, never-expiring fired-injection log (written by the
    # dashboard's publish_active_inject). Used as a registry-independent
    # backstop so C3 exempts injections the live C2 matcher missed at
    # fire time. None disables the coincidence fallback (L3 marker + CSV
    # inj_id checks still run).
    fired_injection_log: Optional[Path] = Path(
        "/dataz/dsa110/operations/inject/fired_injections.jsonl"
    )
    staging_dir: str = "/home/ubuntu/data/voltage_staging"
    corr_nodes: Mapping[int, CorrNode] = field(default_factory=dict)
    voltage_port: int = DEFAULT_VOLTAGE_PORT
    expected_cube_count: int = 8
    scan_interval_s: float = 10.0
    collect_timeout_s: float = 1800.0
    collect_poll_s: float = 15.0
    collect_min_fragments: int = 8       # legacy MIN_CT
    # Give-up window when NO fragment shows up at all (event was never
    # dumped — e.g. voltages disabled, or trigger predates the corr
    # retention window). Bounds the per-event wait so the scan loop can
    # never wedge on an uncollectable KEEP. Once >=1 fragment lands the
    # full collect_timeout_s / collect_min_fragments logic takes over.
    collect_no_show_grace_s: float = 120.0
    rsync_bwlimit_kbps: int = 0
    # A destructive REJECT deletes raw/ at decision time, but each search
    # half keeps uploading its raw windows on its own queue -- up to ~18 min
    # later (2026-11-16..19 median 128 s) -- and rsync recreates raw/, which
    # nothing revisited: 91 of 303 REJECTs, 278 GiB. The reaper re-deletes
    # raw/ of destructively REJECTed events once it has been quiet for
    # raw_reap_quiet_s, and keeps watching each event for raw_reap_horizon_s.
    raw_reap_quiet_s: float = 120.0
    raw_reap_horizon_s: float = 6 * 3600.0
    # At start-up, REJECTed events of the last N days whose raw/ is back are
    # queued too (reclaims what was left before the reaper existed).
    raw_reap_backfill_days: float = 14.0
    # Deletions per scan pass, so a backlog never stalls event processing.
    raw_reap_max_per_pass: int = 10
    # Fragments pulled at once (each from a different corr node); 1 =
    # one after another, as before.
    collect_parallel: int = 1
    cleanup_staging_after_keep: bool = True
    # False: a CONFIRMED injection (cube_veto.confirmed_injection_id -- C2's
    # marker, a C1 inj_id, or a tight DM+sky+time match to the fired log)
    # is still KEPT but its voltages are not collected (~108 GB each at
    # 2x); its staged fragments are released on the corr nodes. (Since
    # 2026-12-05 event_is_injection uses the same tight fired-log gates,
    # so every event treated as an injection here is a confirmed one.)
    collect_injection_voltages: bool = True
    flag_only: bool = True               # conservative default
    mon_key: str = "/mon/c3/h23"
    mon_interval_s: float = 5.0
    veto: CubeVetoThresholds = field(default_factory=CubeVetoThresholds)
    # M8+bbproc: coherent filterbank + inspection plot per KEEP event
    # (dsa110-bbproc toolkit; runs synchronously in the scan loop so
    # filterbank jobs are strictly serialized).
    filterbank: FilterbankConfig = field(default_factory=FilterbankConfig)
    # Correlator-HDF5 calibration archive per voltage-carrying KEEP
    # (T3 link_hdf5_files equivalent; dsart/coinc/cal_hdf5_archive.py).
    cal_hdf5: CalHdf5Config = field(default_factory=CalHdf5Config)
    # Slack KEEP notifications (best-effort; token from env var named by
    # slack.token_env, never logged). See services/slack_notify.py.
    slack: SlackNotifyConfig = field(default_factory=SlackNotifyConfig)
    r12: R12Config = field(default_factory=R12Config)
    #: SPEC §10: the op-point resolved at startup (published in the mon key).
    opoint: str = ""
    opoint_selection: str = ""

    @classmethod
    def from_yaml(cls, path: Path) -> "C3Config":
        with Path(path).open("r", encoding="utf-8") as f:
            doc = yaml.safe_load(f) or {}
        c3 = doc.get("c3", {}) or {}
        corr_raw = c3.get("corr_nodes", {}) or {}
        corr: Dict[int, CorrNode] = {}
        for chg, spec in corr_raw.items():
            corr[int(chg)] = CorrNode(
                chgroup=int(chg),
                ssh_host=str(spec["ssh_host"]),
                udp_ip=str(spec["udp_ip"]),
            )
        vt = c3.get("veto", {}) or {}
        th = CubeVetoThresholds(
            r1_img_off_px=float(vt.get("r1_img_off_px", 40.0)),
            r2_t_shift_samples=int(vt.get("r2_t_shift_samples", 30)),
            r3_dm_shift_trials=int(vt.get("r3_dm_shift_trials", 8)),
            r4_time_prom_sigma=float(vt.get("r4_time_prom_sigma", 4.0)),
            r4_image_prom_sigma=float(vt.get("r4_image_prom_sigma", 4.0)),
            r5_dm_shift_trials=int(vt.get("r5_dm_shift_trials", 4)),
            r10_tz_trig_sigma=float(vt.get("r10_tz_trig_sigma", 8.0)),
            r10_enabled=bool(vt.get("r10_enabled", True)),
            # x2: R2 in ms for cutout events; absent = samples rule only.
            r2_t_shift_ms=(
                float(vt["r2_t_shift_ms"])
                if vt.get("r2_t_shift_ms") is not None else None
            ),
        )
        fired_log_raw = c3.get(
            "fired_injection_log",
            "/dataz/dsa110/operations/inject/fired_injections.jsonl",
        )
        return cls(
            archive_root=Path(c3.get("archive_root", "/dataz/dsa110/candidates")),
            rejected_root=Path(c3.get(
                "rejected_root", "/dataz/dsa110/candidates_rejected")),
            state_path=Path(c3.get(
                "state_path", "/dataz/dsa110/operations/c3/c3_state.json")),
            fired_injection_log=(
                Path(fired_log_raw) if fired_log_raw else None
            ),
            staging_dir=str(c3.get(
                "staging_dir", "/home/ubuntu/data/voltage_staging")),
            corr_nodes=corr,
            voltage_port=int(c3.get("voltage_port", DEFAULT_VOLTAGE_PORT)),
            expected_cube_count=int(c3.get("expected_cube_count", 8)),
            scan_interval_s=float(c3.get("scan_interval_s", 10.0)),
            collect_timeout_s=float(c3.get("collect_timeout_s", 1800.0)),
            collect_poll_s=float(c3.get("collect_poll_s", 15.0)),
            collect_min_fragments=int(c3.get("collect_min_fragments", 8)),
            collect_no_show_grace_s=float(
                c3.get("collect_no_show_grace_s", 120.0)),
            rsync_bwlimit_kbps=int(c3.get("rsync_bwlimit_kbps", 0)),
            raw_reap_quiet_s=float(c3.get("raw_reap_quiet_s", 120.0)),
            raw_reap_horizon_s=float(c3.get("raw_reap_horizon_s", 6 * 3600.0)),
            raw_reap_backfill_days=float(c3.get("raw_reap_backfill_days", 14.0)),
            raw_reap_max_per_pass=int(c3.get("raw_reap_max_per_pass", 10)),
            collect_parallel=max(1, int(c3.get("collect_parallel", 1))),
            cleanup_staging_after_keep=bool(
                c3.get("cleanup_staging_after_keep", True)),
            collect_injection_voltages=bool(
                c3.get("collect_injection_voltages", True)),
            flag_only=bool(c3.get("flag_only", True)),
            mon_key=str(c3.get("mon_key", "/mon/c3/h23")),
            mon_interval_s=float(c3.get("mon_interval_s", 5.0)),
            veto=th,
            filterbank=FilterbankConfig.from_dict(c3.get("filterbank")),
            cal_hdf5=CalHdf5Config.from_dict(c3.get("cal_hdf5")),
            r12=R12Config.from_dict(c3.get("r12")),
            slack=SlackNotifyConfig.from_dict(c3.get("slack")),
        )


class _StoreWrapper:
    def __init__(self, mock: Optional[Any] = None) -> None:
        if mock is not None:
            self._store, self._available = mock, True
            return
        try:
            from dsautils.dsa_store import DsaStore  # noqa: WPS433
            self._store, self._available = DsaStore(), True
        except Exception as exc:  # noqa: BLE001
            LOG.warning("DsaStore unavailable (%s); mon export disabled", exc)
            self._store, self._available = None, False

    def put_dict(self, key: str, value: Mapping[str, Any]) -> None:
        if not self._available or self._store is None:
            return
        try:
            self._store.put_dict(key, dict(value))
        except Exception:  # noqa: BLE001
            LOG.exception("etcd put_dict(%s) failed", key)

    def get_dict(self, key: str) -> Optional[Any]:
        if not self._available or self._store is None:
            return None
        try:
            return self._store.get_dict(key)
        except Exception:  # noqa: BLE001
            LOG.exception("etcd get_dict(%s) failed", key)
            return None


class C3Service:
    def __init__(
        self,
        config: C3Config,
        *,
        mon_store: Optional[Any] = None,
        broadcaster: Optional[VoltageBroadcaster] = None,
    ) -> None:
        self._cfg = config
        self._mon_store = _StoreWrapper(mock=mon_store)
        self._broadcaster: Optional[VoltageBroadcaster] = broadcaster
        if self._broadcaster is None and config.corr_nodes:
            self._broadcaster = VoltageBroadcaster(
                {chg: n.udp_ip for chg, n in config.corr_nodes.items()},
                port=config.voltage_port,
            )
        self._slack = SlackNotifier(config.slack)
        self._processed: Dict[str, str] = {}   # event_name -> action
        self._stop = asyncio.Event()
        self._counters: Dict[str, int] = {
            "scanned": 0,
            "kept": 0,
            "rejected": 0,
            "rejected_flagged_only": 0,
            "veto_errors": 0,
            # Shadow veto: what the veto WOULD have said about an
            # injection had it been a real burst (see _process_one).
            "shadow_keep": 0,
            "shadow_reject": 0,
            "fragments_collected": 0,
            "filterbanks_ok": 0,
            "filterbanks_failed": 0,
            "filterbanks_queued": 0,
            "cal_hdf5_complete": 0,
            "cal_hdf5_partial": 0,
            "cal_hdf5_failed": 0,
            "slack_ok": 0,
            "slack_failed": 0,
            "slack_followup_ok": 0,
            "slack_followup_failed": 0,
            # R12 (DM-time ridge): evaluated / would-reject / acted / no
            # verdict (no cutouts, too little coverage) / errors / fired on
            # an injection (must stay 0 -- the safety monitor)
            "r12_evaluated": 0,
            "r12_would_reject": 0,
            "r12_rejected": 0,
            "r12_no_verdict": 0,
            "r12_errors": 0,
            "r12_injection_flagged": 0,
        }
        # name -> {"due_unix": float, "attempts": int} — cal archives
        # whose +window is still in the future (persisted; re-checked
        # each scan tick until complete or too late).
        self._cal_pending: Dict[str, Dict[str, Any]] = {}
        # name -> {"is_inj", "thread_ts", "report", "queued_unix"} --
        # KEEPs whose filterbank runs on the background worker
        # (filterbank.background; persisted, re-queued on restart).
        self._fb_pending: Dict[str, Dict[str, Any]] = {}
        # name -> unix time of its destructive REJECT: events whose raw/ the
        # reaper keeps deleting as late raw uploads recreate it (persisted).
        self._raw_reap: Dict[str, float] = {}
        self._fb_queue: "queue.Queue[str]" = queue.Queue()
        self._fb_stop = threading.Event()
        self._state_lock = threading.Lock()
        self._load_state()
        self._seed_raw_reap()

    # ----- state -------------------------------------------------------

    def _load_state(self) -> None:
        p = self._cfg.state_path
        if p.is_file():
            try:
                with p.open("r") as fh:
                    doc = json.load(fh)
                self._processed = dict(doc.get("processed", {}))
                self._cal_pending = dict(doc.get("cal_pending", {}))
                self._fb_pending = dict(doc.get("filterbank_pending", {}))
                self._raw_reap = {str(k): float(v)
                                  for k, v in doc.get("raw_reap", {}).items()}
            except (OSError, ValueError):
                LOG.warning("could not read C3 state %s; starting fresh", p)

    def _save_state(self) -> None:
        p = self._cfg.state_path
        # Two writers (scan loop, filterbank worker): serialise, and dump
        # copies so the other thread can't resize a dict mid-dump.
        with self._state_lock:
            doc = {"processed": dict(self._processed),
                   "cal_pending": dict(self._cal_pending),
                   "filterbank_pending": dict(self._fb_pending),
                   "raw_reap": dict(self._raw_reap)}
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".tmp")
                with tmp.open("w") as fh:
                    json.dump(doc, fh, indent=2)
                tmp.replace(p)
            except OSError as exc:
                LOG.warning("could not write C3 state %s: %s", p, exc)

    # ----- discovery ---------------------------------------------------

    def _completed_events(self) -> List[str]:
        """Event names with a Level3 JSON (C2 writes it last, only on a
        complete cube set) that C3 has not processed yet, oldest Level3
        first. (Alphabetical order let newer events overtake an older one
        while its corr staging ages towards the orphan TTL.)"""
        root = self._cfg.archive_root
        out: List[tuple] = []
        if not root.is_dir():
            return []
        for d in root.iterdir():
            if not d.is_dir():
                continue
            name = d.name
            if name in self._processed:
                continue
            try:
                out.append(((d / "Level3" / f"{name}.json").stat().st_mtime, name))
            except OSError:
                continue
        return [name for _, name in sorted(out)]

    # ----- runtime mode ------------------------------------------------

    def _effective_flag_only(self) -> bool:
        """Resolve the live keep/delete mode.

        Returns the dashboard's ``/cmd/c3/flag_only`` override when that
        key is present and well-formed, else the configured / CLI default
        (:attr:`C3Config.flag_only`). Fail-safe in every direction: a
        missing key, a malformed payload, or an etcd read error all keep
        the configured value — and since that defaults to ``True``, the
        destructive REJECT path stays OFF unless an operator has
        deliberately (and auditably) flipped the key to ``flag_only:
        false``.
        """
        doc = self._mon_store.get_dict(C3_FLAG_ONLY_KEY)
        if isinstance(doc, Mapping) and "flag_only" in doc:
            return bool(doc["flag_only"])
        return self._cfg.flag_only

    # ----- per-event processing ----------------------------------------

    def process_event(self, name: str) -> Dict[str, Any]:
        ev_dir = self._cfg.archive_root / name
        self._counters["scanned"] += 1
        override = self._mon_store.get_dict(C3_FLAG_ONLY_KEY)
        if isinstance(override, Mapping) and "flag_only" in override:
            flag_only = bool(override["flag_only"])
            flag_only_source = "etcd_override"
        else:
            flag_only = self._cfg.flag_only
            flag_only_source = "config"
        is_inj = event_is_injection(
            ev_dir, name, fired_log_path=self._cfg.fired_injection_log,
        )
        metrics = compute_metrics(ev_dir, name)
        if not metrics.ok:
            self._counters["veto_errors"] += 1
        decision = decide(metrics, is_injection=is_inj, thresholds=self._cfg.veto)
        r12 = self._r12(name, ev_dir, is_inj=is_inj)
        if (r12.get("would_reject") and self._cfg.r12.mode == "reject"
                and decision.keep and not is_inj and not metrics.ok):
            # A KEEP with metrics.ok False is the veto failing open (no
            # trigger cutout / no valid rows): no data is not evidence, so
            # R12 must not turn it into a REJECT either. With the trigger
            # half missing the ridge is anchored at the nearest surviving DM
            # row, not the trigger. 2026-11-16..19: 29 of 103 R12 rejects
            # were such events (261117mhma, S/N 34.4).
            r12["gated"] = "metrics_not_ok"
            self._counters["r12_gated_metrics_not_ok"] = (
                self._counters.get("r12_gated_metrics_not_ok", 0) + 1)
        elif (r12.get("would_reject") and self._cfg.r12.mode == "reject"
                and decision.keep and not is_inj):
            f12 = r12["features"]
            decision = VetoDecision(
                keep=False, rules_fired=("R12_narrowband",), is_injection=False,
                notes=f"R12: narrow-band line at {f12['freq_mhz']:.1f} MHz "
                      f"(B {f12['bw_fit_mhz']:.2f} MHz, f {f12['f_fit']:.2f})")
            r12["acted"] = True
            self._counters["r12_rejected"] += 1
        # Shadow veto (2026-08-24). ``decide`` short-circuits injections to
        # an unconditional KEEP ("injection - exempt from veto"), so in
        # production the veto thresholds are NEVER exercised: every hourly
        # injection yields a tautological KEEP that tells us nothing about
        # whether R1-R11 still behave. The metrics are computed either way,
        # so re-run the SAME metrics as if the event were real and record
        # the counterfactual. Purely observational -- ``decision`` above is
        # what acts, and this cannot change it. A shadow REJECT on a clean
        # injection means a veto rule has drifted into rejecting real
        # bursts, which is exactly the regression nothing else catches.
        shadow = None
        if is_inj and metrics.ok:
            shadow = decide(
                metrics, is_injection=False, thresholds=self._cfg.veto,
            )
        rec: Dict[str, Any] = {
            "event_name": name,
            "decided_at_unix": time.time(),
            "is_injection": is_inj,
            "action": decision.action,
            "rules_fired": list(decision.rules_fired),
            "notes": decision.notes,
            "flag_only": flag_only,
            "flag_only_source": flag_only_source,
            "metrics": metrics.__dict__,
        }
        if r12:
            rec["r12"] = r12
        if shadow is not None:
            rec["shadow_action"] = shadow.action
            rec["shadow_keep"] = bool(shadow.keep)
            rec["shadow_rules_fired"] = list(shadow.rules_fired)
            self._counters[
                "shadow_keep" if shadow.keep else "shadow_reject"] += 1
        if decision.keep:
            rec.update(self._do_keep(name, ev_dir, is_inj))
            self._counters["kept"] += 1
        else:
            rec.update(self._do_reject(name, ev_dir, decision, flag_only))
        # Always drop an audit sidecar in the (still-present or moved) dir.
        self._write_audit(name, ev_dir, rec)
        self._processed[name] = decision.action + (
            "(flagged)" if (not decision.keep and flag_only) else ""
        )
        self._save_state()
        shadow_note = ""
        if shadow is not None:
            shadow_note = " shadow=%s%s" % (
                shadow.action,
                "" if shadow.keep else str(list(shadow.rules_fired)),
            )
        LOG.info(
            "C3 %s name=%s inj=%s rules=%s%s%s%s",
            decision.action, name, is_inj, list(decision.rules_fired),
            " [flag-only]" if (not decision.keep and flag_only) else "",
            shadow_note, _r12_note(r12),
        )
        return rec

    # ----- R12: DM-time ridge ----------------------------------------------

    def _r12(self, name: str, ev_dir: Path, *, is_inj: bool) -> Dict[str, Any]:
        """Features + verdict of the DM-time ridge rule; {} when disabled.

        Never raises: an error or a missing plane gives no verdict (the event
        is decided by the other rules, as before).
        """
        cfg = self._cfg.r12
        if not cfg.enabled:
            return {}
        t0 = time.monotonic()
        out: Dict[str, Any] = {"mode": cfg.mode, "would_reject": False, "acted": False,
                               "thresholds": {"bw_max_mhz": cfg.bw_max_mhz, "f_min": cfg.f_min,
                                              "sigma_min": cfg.sigma_min, "plane": cfg.plane}}
        try:
            feats, _spec, plane = event_ridge(ev_dir, kind=cfg.plane)
            width = int((plane or {}).get("width", 0) or 0) if isinstance(plane, Mapping) else 0
            bw_eff = r12_bw_max(cfg.bw_max_mhz, width, width_ref=cfg.bw_width_ref,
                                cap_mhz=cfg.bw_max_cap_mhz)
            out["thresholds"]["bw_max_eff_mhz"] = round(bw_eff, 3)
            out["thresholds"]["width"] = width
            flag = narrowband_verdict(feats, bw_max_mhz=bw_eff, f_min=cfg.f_min,
                                      sigma_min=cfg.sigma_min)
            out.update(ok=bool(feats.ok), reason=feats.reason, would_reject=flag,
                       features=feats.to_dict())
            if plane is not None and cfg.archive_dir:
                out["archive"] = self._r12_archive(name, plane, out)
        except Exception as exc:  # noqa: BLE001
            LOG.exception("R12 %s failed", name)
            self._counters["r12_errors"] += 1
            out.update(ok=False, reason=f"error: {exc!r}"[:200])
        out["elapsed_s"] = round(time.monotonic() - t0, 2)
        self._counters["r12_evaluated"] += 1
        if not out.get("ok"):
            self._counters["r12_no_verdict"] += 1
        if out["would_reject"]:
            self._counters["r12_would_reject"] += 1
            if is_inj:
                self._counters["r12_injection_flagged"] += 1
                LOG.warning("R12 fired on INJECTION %s (%s) -- never acted on; check the rule",
                            name, _r12_note(out).strip())
        return out

    def _r12_archive(self, name: str, plane: Dict[str, Any], rec: Dict[str, Any]) -> str:
        """<archive_dir>/<yymmdd>/<event>.npz: the stacked plane + features."""
        d = Path(self._cfg.r12.archive_dir) / name[:6]
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{name}.npz"
        tmp = d / f".{name}.tmp.npz"
        np.savez_compressed(
            tmp, plane=np.asarray(plane["plane"], np.float16),
            dms=np.asarray(plane["dms"], np.float32), t_trig=np.int64(plane["t_trig"]),
            width=np.int64(plane["width"]), dm_trig=np.float64(plane["dm_trig"]),
            n_halves=np.int64(plane["n_halves"]), kind=self._cfg.r12.plane,
            r12=json.dumps({k: v for k, v in rec.items() if k != "archive"}, default=str))
        tmp.replace(path)
        return str(path)

    def _do_keep(
        self, name: str, ev_dir: Path, is_inj: bool = False,
    ) -> Dict[str, Any]:
        """Collect voltage fragments (non-destructive).

        ``is_inj`` gates BOTH Slack calls: injections always KEEP (see
        ``cube_veto.decide`` — exempt from the veto), so this is reached
        for injection events too, but C3 must never post an injection to
        Slack. Guarded here rather than upstream so the guard sits right
        next to the two call sites it protects.
        """
        # c2 dict (from the Level3 JSON C2 writes) is needed immediately
        # for the KEEP card, and again later for the filterbank beamform
        # + followup message — read it once, up front.
        c2row = self._read_c2row(name, ev_dir)

        # Slack KEEP card — posted IMMEDIATELY, before voltage collection
        # / filterbank even start, so ops sees a candidate within
        # seconds. Never posted for injections.
        card_status: Dict[str, Any] = {"ok": False, "error": "injection"}
        if not is_inj:
            card_status = self._slack.post_keep_card(name, c2row, ev_dir=ev_dir)
            if self._cfg.slack.enabled:
                if card_status.get("ok"):
                    self._counters["slack_ok"] += 1
                else:
                    self._counters["slack_failed"] += 1
        thread_ts = card_status.get("ts")
        # "likely a pulsar" card label (label only): the notifier matched it
        # once for the card text; the audit records it next to the slack
        # block (C3_decision.json "known_pulsar"), not inside the card status.
        known_pulsar = (card_status.pop("known_pulsar", None)
                        if isinstance(card_status, dict) else None)

        dest = ev_dir / "Level2" / "voltages"
        skip_inj = None
        if is_inj and not self._cfg.collect_injection_voltages:
            skip_inj = confirmed_injection_id(
                ev_dir, name, fired_log_path=self._cfg.fired_injection_log)
        plans = [] if skip_inj is not None else plan_fragments(
            event_name=name,
            corr_nodes=self._cfg.corr_nodes,
            staging_dir=self._cfg.staging_dir,
            dest_dir=dest,
        )
        n_total = len(plans)
        present: Dict[int, bool] = {}
        n_present = 0
        empties: Set[int] = set()      # dumps that wrote 0 blocks (final)
        t0 = time.monotonic()
        if n_total:
            while not self._stop.is_set():
                present, n_present = collect_fragments(
                    plans,
                    pull_fn=lambda r, d: rsync_pull(
                        r, d, bwlimit_kbps=self._cfg.rsync_bwlimit_kbps),
                    max_workers=self._cfg.collect_parallel,
                    empty=empties,
                )
                elapsed = time.monotonic() - t0
                if collection_done(
                    n_present=n_present, n_total=n_total,
                    min_fragments=self._cfg.collect_min_fragments,
                    elapsed_s=elapsed, timeout_s=self._cfg.collect_timeout_s,
                    no_show_grace_s=self._cfg.collect_no_show_grace_s,
                    n_failed=len(empties),
                ):
                    break
                time.sleep(self._cfg.collect_poll_s)
            if empties:
                LOG.warning("collect %s: %d/%d fragments in %.0f s; %d EMPTY "
                            "(dump wrote 0 blocks on sb %s)", name, n_present,
                            n_total, time.monotonic() - t0, len(empties),
                            ",".join(f"{c:02d}" for c in sorted(empties)))
            else:
                LOG.info("collect %s: %d/%d fragments in %.0f s (%d at once)",
                         name, n_present, n_total, time.monotonic() - t0,
                         self._cfg.collect_parallel)
        self._counters["fragments_collected"] += n_present
        self._counters["fragments_empty"] = (
            self._counters.get("fragments_empty", 0) + len(empties))
        report = {
            "n_fragments_present": n_present,
            "n_fragments_total": n_total,
            "n_fragments_empty": len(empties),
            "empty_chgroups": sorted(empties),
            "present_by_chgroup": {str(k): v for k, v in present.items()},
        }
        if skip_inj is not None:
            report["skipped"] = f"confirmed injection ({skip_inj})"
            self._counters["injection_voltages_skipped"] = (
                self._counters.get("injection_voltages_skipped", 0) + 1)
        # Staging manifests (<event>_sbNN.json: target/first/last block,
        # drop list, mjd_target). Best-effort, single pass, NOT counted
        # toward completion — but MUST land before the staging-cleanup
        # broadcast below deletes the originals (260715twmx lost its
        # dump provenance this way, 2026-07-15).
        n_manifests = 0
        if n_present > 0 or empties:   # manifests say why a dump came back empty
            try:
                man_plans = plan_manifests(
                    event_name=name,
                    corr_nodes=self._cfg.corr_nodes,
                    staging_dir=self._cfg.staging_dir,
                    dest_dir=dest,
                )
                _mp, n_manifests = collect_fragments(
                    man_plans,
                    pull_fn=lambda r, d: rsync_pull(
                        r, d, bwlimit_kbps=self._cfg.rsync_bwlimit_kbps),
                    max_workers=self._cfg.collect_parallel,
                )
            except Exception:  # noqa: BLE001
                LOG.exception("manifest collection failed for %s", name)
        report["n_manifests"] = n_manifests

        try:
            with (ev_dir / "Level3" / f"{name}_voltages.json").open("w") as fh:
                json.dump(report, fh, indent=2)
        except OSError as exc:
            LOG.warning("could not write voltage report for %s: %s", name, exc)

        # Correlator-HDF5 calibration archive (T3 link_hdf5_files
        # equivalent) — only when this KEEP actually carries voltages.
        # Phase 1 links whatever exists now (the future half of the
        # window hasn't been written yet); the scan loop re-runs it
        # after the window closes (idempotent hard links).
        cal_report: Dict[str, Any] = {"skipped": "disabled"}
        if self._cfg.cal_hdf5.enabled and n_present > 0:
            cal_report = self._run_cal_archive(name, first_pass=True)

        # bbproc coherent filterbank + inspection plot (best-effort — a
        # filterbank failure never affects the KEEP). Inline, events queue
        # one after another behind it (~11 min per KEEP at 2x with
        # rfi_mode both); with filterbank.background it goes to the worker
        # and this event's staging is released right away.
        fb_report: Dict[str, Any] = {"skipped": "disabled"}
        if self._cfg.filterbank.enabled and n_present > 0:
            if self._cfg.filterbank.background:
                fb_report = self._queue_filterbank(
                    name, is_inj=is_inj, thread_ts=thread_ts, report=report)
            else:
                fb_report = self._run_filterbank(name, ev_dir, c2row)

        if (
            (n_present > 0 or skip_inj is not None)
            and self._cfg.cleanup_staging_after_keep
            and self._broadcaster is not None
        ):
            # Voltages are safely in the candidate dir (or, for a confirmed
            # injection, not wanted) -> free corr NVMe.
            self._broadcaster.broadcast(name, 0, 0.0)

        # Slack bbproc follow-up (best-effort; never affects the KEEP
        # outcome above). Runs after the filterbank so the notifier can
        # attach the inspection plot when one was produced; threads onto
        # the card message via `thread_ts` (falls back to a fresh
        # top-level message if the card post failed/was skipped — see
        # SlackNotifier.post_keep_followup). Never posted for injections.
        followup_status: Dict[str, Any] = {"ok": False, "error": "injection"}
        if fb_report.get("queued"):
            followup_status = {"ok": False, "error": "after the filterbank"}
        elif not is_inj:
            followup_status = self._post_followup(
                name, ev_dir, fb_report, report, thread_ts)

        out: Dict[str, Any] = {
            "keep": report, "filterbank": fb_report, "cal_hdf5": cal_report,
            "slack": {"card": card_status, "followup": followup_status}}
        if known_pulsar is not None:
            out["known_pulsar"] = known_pulsar
        return out

    def _read_c2row(self, name: str, ev_dir: Path) -> Dict[str, Any]:
        l3p = ev_dir / "Level3" / f"{name}.json"
        try:
            with l3p.open("r") as fh:
                return (json.load(fh) or {}).get("c2", {}) or {}
        except (OSError, json.JSONDecodeError) as exc:
            LOG.warning("keep %s: could not read %s: %s — slack summary "
                        "will be sparse; filterbank beamforms at "
                        "(l,m)=(0,0)", name, l3p, exc)
            return {}

    def _run_filterbank(self, name: str, ev_dir: Path,
                        c2row: Mapping[str, Any]) -> Dict[str, Any]:
        dec_deg = self._resolve_pointing_dec(name, c2row)
        fb_report = run_for_event(
            self._cfg.filterbank, ev_dir, name, c2row, dec_deg=dec_deg)
        if fb_report.get("ok"):
            self._counters["filterbanks_ok"] += 1
        else:
            self._counters["filterbanks_failed"] += 1
        return fb_report

    def _post_followup(self, name: str, ev_dir: Path,
                       fb_report: Dict[str, Any], report: Dict[str, Any],
                       thread_ts: Optional[str]) -> Dict[str, Any]:
        status = self._slack.post_keep_followup(
            name, ev_dir, fb_report, report, thread_ts=thread_ts)
        if self._cfg.slack.enabled:
            if status.get("ok"):
                self._counters["slack_followup_ok"] += 1
            else:
                self._counters["slack_followup_failed"] += 1
        return status

    # ----- background filterbank --------------------------------------

    def _queue_filterbank(self, name: str, *, is_inj: bool,
                          thread_ts: Optional[str],
                          report: Dict[str, Any]) -> Dict[str, Any]:
        with self._state_lock:
            self._fb_pending[name] = {
                "is_inj": bool(is_inj), "thread_ts": thread_ts,
                "report": report, "queued_unix": time.time()}
        self._save_state()
        self._fb_queue.put(name)
        self._counters["filterbanks_queued"] += 1
        LOG.info("filterbank %s: queued (%d waiting)", name,
                 self._fb_queue.qsize())
        return {"queued": True}

    def _filterbank_one(self, name: str) -> None:
        ent = self._fb_pending.get(name)
        if ent is None:
            return
        ev_dir = self._cfg.archive_root / name
        try:
            fb_report = self._run_filterbank(
                name, ev_dir, self._read_c2row(name, ev_dir))
            LOG.info("filterbank %s: ok=%s (%.0f s after the KEEP)", name,
                     fb_report.get("ok"),
                     time.time() - float(ent.get("queued_unix") or 0))
            if not ent.get("is_inj"):
                self._post_followup(name, ev_dir, fb_report,
                                    ent.get("report") or {},
                                    ent.get("thread_ts"))
        except Exception:  # noqa: BLE001
            LOG.exception("background filterbank %s failed", name)
        with self._state_lock:
            self._fb_pending.pop(name, None)
        self._save_state()

    def _filterbank_worker(self) -> None:
        while not self._fb_stop.is_set():
            try:
                name = self._fb_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            self._filterbank_one(name)

    def _resolve_pointing_dec(
        self, name: str, c2row: Mapping[str, Any],
    ) -> Optional[float]:
        """Resolve the pointing declination (deg) for the bbproc beamform.

        Prefer ``c2.pointing_dec_deg`` archived into the Level3 JSON by
        the coincidencer at trigger time — a contemporaneous snapshot of
        ``/mon/array/dec``. C3 can re-run days after a re-point, at which
        point the live etcd key would be wrong; the archived snapshot is
        the correct pointing for THIS event. Fall back to the live etcd
        read (the historical behaviour) only when the archived value is
        absent (old events, pre-provenance-fix) or null. Returns ``None``
        when neither source yields a numeric value (bbproc then beamforms
        at (l,m)=(0,0) with the DEC fringe-stop skipped).
        """
        archived = c2row.get("pointing_dec_deg")
        if archived is not None:
            try:
                dec = float(archived)
            except (TypeError, ValueError):
                LOG.warning(
                    "filterbank %s: archived c2.pointing_dec_deg=%r is "
                    "not numeric; falling back to live etcd", name, archived)
            else:
                # Non-finite or out-of-range dec is corrupt provenance
                # (matches the gal_dm isfinite precedent in archive.py);
                # treat as absent and fall through to the live read.
                if not math.isfinite(dec) or not -90.0 <= dec <= 90.0:
                    LOG.warning(
                        "filterbank %s: archived c2.pointing_dec_deg=%r "
                        "is non-finite or out of range [-90, 90]; "
                        "falling back to live etcd", name, archived)
                else:
                    LOG.info(
                        "filterbank %s: pointing dec %.6f deg from "
                        "archived c2.pointing_dec_deg", name, dec)
                    return dec
        if self._cfg.filterbank.dec_key:
            try:
                dd = self._mon_store.get_dict(
                    self._cfg.filterbank.dec_key) or {}
                dec = float(dd["dec_deg"])
                if not math.isfinite(dec) or not -90.0 <= dec <= 90.0:
                    raise ValueError(
                        f"dec_deg={dec!r} non-finite or out of "
                        f"range [-90, 90]")
            except Exception as exc:  # noqa: BLE001
                LOG.warning(
                    "filterbank %s: no pointing dec from %s (%s) — "
                    "the F21 DEC fringe-stop will be skipped and the "
                    "beamform will be decorrelated", name,
                    self._cfg.filterbank.dec_key, exc)
            else:
                LOG.info(
                    "filterbank %s: pointing dec %.6f deg from live etcd "
                    "%s (no archived c2.pointing_dec_deg)", name, dec,
                    self._cfg.filterbank.dec_key)
                return dec
        return None

    def _do_reject(
        self, name: str, ev_dir: Path, decision, flag_only: bool,
    ) -> Dict[str, Any]:
        """Conservative cleanup (gated by the live ``flag_only`` mode)."""
        if flag_only:
            self._counters["rejected_flagged_only"] += 1
            return {"reject": {"flag_only": True, "no_action_taken": True}}

        self._counters["rejected"] += 1
        actions: Dict[str, Any] = {}

        # 1. tell corr nodes to delete staged voltages
        if self._broadcaster is not None:
            actions["delete_broadcast"] = self._broadcaster.broadcast(
                name, 0, 0.0)

        # 2. delete bulky cubes
        n_cubes_deleted = 0
        cubes_dir = ev_dir / "cubes"
        if cubes_dir.is_dir():
            for cf in cubes_dir.glob("*.npz"):
                try:
                    cf.unlink()
                    n_cubes_deleted += 1
                except OSError as exc:
                    LOG.warning("could not delete cube %s: %s", cf, exc)
        actions["cubes_deleted"] = n_cubes_deleted

        # 2b. x2: delete the archived raw-stream windows (GB per event);
        # the cutouts (a few MB) stay so the event can still be re-plotted
        # and its veto audited. Only when nothing has landed for
        # raw_reap_quiet_s: deleting raw/ under a half's running rsync
        # killed it (rc 23) and that half then kept its copy in staging
        # with no UPLOAD_OK, so it was never purged (2026-11-20: every
        # failed raw upload of 11-16..20 was a REJECT 3-42 s into the
        # transfer). A busy raw/ is left to the reaper.
        raw_dir = ev_dir / "raw"
        quiet = self._cfg.raw_reap_quiet_s
        if raw_dir.is_dir() and time.time() - _newest_ctime(raw_dir) < quiet:
            actions["raw_deferred_to_reaper"] = True
        elif raw_dir.is_dir():
            n_raw = sum(1 for f in raw_dir.rglob("*") if f.is_file())
            try:
                shutil.rmtree(raw_dir)
                actions["raw_files_deleted"] = n_raw
                self._counters["raw_deleted"] = (
                    self._counters.get("raw_deleted", 0) + 1)
            except OSError as exc:
                LOG.warning("could not delete raw windows %s: %s", raw_dir, exc)
        # Late raw windows keep landing after this; the reaper deletes them.
        self._raw_reap[name] = time.time()

        # 3. move metadata aside (never rm the dir) — EXCEPT the
        # inspection plots (Level2/plots/*.png, ~1 MB/event): those stay
        # in the original candidate dir so the dashboard's event page
        # keeps rendering them for rejected events (operator request
        # 2026-07-15 — cheap artifacts for auditing the veto's
        # judgment after the cubes are gone).
        rej_dir = self._cfg.rejected_root / name
        try:
            rej_dir.mkdir(parents=True, exist_ok=True)
            l2_src = ev_dir / "Level2"
            if l2_src.exists():
                l2_dst = rej_dir / "Level2"
                l2_dst.mkdir(parents=True, exist_ok=True)
                for child in sorted(l2_src.iterdir()):
                    if child.name == "plots":
                        continue                # keep with the tombstone
                    shutil.move(str(child), str(l2_dst / child.name))
            l3_src = ev_dir / "Level3"
            if l3_src.exists():
                shutil.move(str(l3_src), str(rej_dir / "Level3"))
            # leave the (now cube-less / voltage-less) original dir as a
            # tombstone; remove only if it is empty of bulky data.
            actions["moved_to"] = str(rej_dir)
            actions["plots_kept"] = _count_pngs(ev_dir / "Level2" / "plots")
            self._write_audit(name, rej_dir, {"event_name": name})
        except OSError as exc:
            LOG.warning("reject move failed for %s: %s", name, exc)
            actions["move_error"] = str(exc)
        return {"reject": actions}

    def _seed_raw_reap(self) -> None:
        """Queue destructively REJECTed events of the last
        ``raw_reap_backfill_days`` whose raw/ has come back. They are queued
        as already past the horizon, so each is dropped once its raw/ is gone.
        Event names start with their UTC date (YYMMDD)."""
        days = self._cfg.raw_reap_backfill_days
        if days <= 0:
            return
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%y%m%d")
        t_old = time.time() - self._cfg.raw_reap_horizon_s
        added = 0
        for name, action in list(self._processed.items()):
            if action != "REJECT" or name in self._raw_reap or name[:6] < cutoff:
                continue
            if (self._cfg.archive_root / name / "raw").is_dir():
                self._raw_reap[name] = t_old
                added += 1
        if added:
            LOG.info("raw reaper: %d REJECTed events of the last %g days have raw/ "
                     "back; queued", added, days)

    def _reap_raw(self) -> None:
        """Delete raw/ recreated under destructively REJECTed events by late
        raw uploads, once it has been quiet ``raw_reap_quiet_s`` (arrival is
        judged by ctime: rsync -a preserves mtimes). Does nothing while the
        live mode is flag-only."""
        if not self._raw_reap or self._effective_flag_only():
            return
        now = time.time()
        n_done, changed = 0, False
        for name, t_rej in sorted(self._raw_reap.items(), key=lambda kv: kv[1]):
            raw = self._cfg.archive_root / name / "raw"
            if not raw.is_dir():
                if now - t_rej >= self._cfg.raw_reap_horizon_s:
                    del self._raw_reap[name]
                    changed = True
                continue
            if n_done >= self._cfg.raw_reap_max_per_pass:
                continue
            if now - _newest_ctime(raw) < self._cfg.raw_reap_quiet_s:
                continue                       # an upload is still landing
            n_files = sum(1 for f in raw.rglob("*") if f.is_file())
            try:
                shutil.rmtree(raw)
            except OSError as exc:
                LOG.warning("raw reaper: could not delete %s: %s", raw, exc)
                continue
            n_done += 1
            if now - t_rej >= self._cfg.raw_reap_horizon_s:
                del self._raw_reap[name]
                changed = True
            self._counters["raw_reaped"] = self._counters.get("raw_reaped", 0) + 1
            LOG.info("raw reaper: deleted %d late raw files of %s (%.0f s after "
                     "the REJECT)", n_files, name, now - t_rej)
        if n_done or changed:
            self._save_state()

    def _run_cal_archive(self, name: str,
                         first_pass: bool) -> Dict[str, Any]:
        """One (idempotent) cal_hdf5 archive pass for one event.

        On an incomplete first pass whose window extends into the
        future, the event is queued in ``_cal_pending`` and re-run by
        the scan loop after window-end + settle. Best-effort: never
        raises into the KEEP path."""
        cfg = self._cfg.cal_hdf5
        try:
            rep = cal_hdf5_archive_event(
                name,
                candidates_root=self._cfg.archive_root,
                correlator_dir=Path(cfg.correlator_dir),
                dest_subdir=cfg.dest_subdir,
                hours_each_side=cfg.hours_each_side,
            )
        except Exception as exc:  # noqa: BLE001
            LOG.exception("cal_hdf5 archive failed for %s", name)
            self._counters["cal_hdf5_failed"] += 1
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        t_center = (rep["t_peak_mjd"] - 40587.0) * 86400.0
        due = t_center + cfg.hours_each_side * 3600.0 + cfg.settle_s
        now = time.time()
        if rep["complete"]:
            self._counters["cal_hdf5_complete"] += 1
            self._cal_pending.pop(name, None)
        elif now < due:
            # future half of the window not written yet — expected on
            # the first pass; re-check after it closes.
            ent = self._cal_pending.get(name, {"attempts": 0})
            self._cal_pending[name] = {
                "due_unix": due, "attempts": int(ent.get("attempts", 0))}
            LOG.info("cal_hdf5 %s: %d/%d so far; re-check after %s",
                     name, rep["n_files"], rep["n_expected"],
                     datetime.fromtimestamp(
                         due, timezone.utc).strftime("%H:%M:%SZ"))
        else:
            self._counters["cal_hdf5_partial"] += 1
            self._cal_pending.pop(name, None)
            LOG.warning("cal_hdf5 %s: incomplete after window close: "
                        "%d/%d files", name, rep["n_files"],
                        rep["n_expected"])
        if not first_pass:
            self._save_state()
        return rep

    def _recheck_cal_pending(self) -> None:
        """Re-run due pending cal archives (scan-loop tick)."""
        if not self._cal_pending:
            return
        now = time.time()
        cfg = self._cfg.cal_hdf5
        for name in list(self._cal_pending):
            ent = self._cal_pending[name]
            due = float(ent.get("due_unix", 0.0))
            if now < due:
                continue
            ent["attempts"] = int(ent.get("attempts", 0)) + 1
            rep = self._run_cal_archive(name, first_pass=False)
            still = name in self._cal_pending
            if still and (now > due + cfg.max_late_s
                          or ent["attempts"] >= 5):
                self._counters["cal_hdf5_partial"] += 1
                self._cal_pending.pop(name, None)
                LOG.warning("cal_hdf5 %s: giving up after %d attempts "
                            "(%s files)", name, ent["attempts"],
                            rep.get("n_files"))
                self._save_state()

    def _write_audit(self, name: str, where: Path, rec: Dict[str, Any]) -> None:
        try:
            where.mkdir(parents=True, exist_ok=True)
            fname = "C3_decision.json" if rec.get("action") else "REJECT.json"
            with (where / fname).open("w") as fh:
                json.dump(rec, fh, indent=2, default=str)
        except OSError as exc:
            LOG.warning("could not write C3 audit for %s: %s", name, exc)

    # ----- loops -------------------------------------------------------

    async def _scan_loop(self) -> None:
        try:
            while not self._stop.is_set():
                for name in self._completed_events():
                    if self._stop.is_set():
                        break
                    try:
                        await asyncio.to_thread(self.process_event, name)
                    except Exception:  # noqa: BLE001
                        LOG.exception("C3 process_event(%s) failed", name)
                        self._processed[name] = "ERROR"
                        self._save_state()
                try:
                    await asyncio.to_thread(self._recheck_cal_pending)
                except Exception:  # noqa: BLE001
                    LOG.exception("cal_hdf5 pending re-check failed")
                try:
                    await asyncio.to_thread(self._reap_raw)
                except Exception:  # noqa: BLE001
                    LOG.exception("raw reaper failed")
                await asyncio.sleep(self._cfg.scan_interval_s)
        except asyncio.CancelledError:
            return

    async def _mon_loop(self) -> None:
        try:
            while not self._stop.is_set():
                self._mon_store.put_dict(self._cfg.mon_key, {
                    "ts_unix": time.time(),
                    "counters": dict(self._counters),
                    "cal_hdf5_pending": len(self._cal_pending),
                    "filterbank_pending": len(self._fb_pending),
                    "n_processed": len(self._processed),
                    "flag_only": self._effective_flag_only(),
                    "flag_only_config": self._cfg.flag_only,
                    "n_corr_nodes": len(self._cfg.corr_nodes),
                    **({"opoint": self._cfg.opoint,
                        "opoint_selection": self._cfg.opoint_selection}
                       if self._cfg.opoint else {}),
                })
                await asyncio.sleep(self._cfg.mon_interval_s)
        except asyncio.CancelledError:
            return

    async def run(self) -> int:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self._stop.set)
            except (NotImplementedError, RuntimeError):
                pass
        LOG.info(
            "C3 up: archive=%s rejected=%s flag_only=%s corr_nodes=%d",
            self._cfg.archive_root, self._cfg.rejected_root,
            self._cfg.flag_only, len(self._cfg.corr_nodes),
        )
        fb_thread: Optional[threading.Thread] = None
        if self._cfg.filterbank.background or self._fb_pending:
            # filterbanks queued before a restart run first, oldest first
            for name, _ent in sorted(
                    self._fb_pending.items(),
                    key=lambda kv: float(kv[1].get("queued_unix") or 0)):
                self._fb_queue.put(name)
            fb_thread = threading.Thread(
                target=self._filterbank_worker, name="c3-filterbank",
                daemon=True)
            fb_thread.start()
        tasks = [
            asyncio.create_task(self._scan_loop(), name="c3-scan"),
            asyncio.create_task(self._mon_loop(), name="c3-mon"),
        ]
        try:
            await self._stop.wait()
        finally:
            self._fb_stop.set()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if self._broadcaster is not None:
                self._broadcaster.close()
        return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--config", type=Path,
        default=Path(
            "/home/ubuntu/vikram/dev/dsa110-rt/configs/dsart_search_rt.yaml"),
        help="YAML config; reads the top-level 'c3:' block.",
    )
    p.add_argument("--flag-only", dest="flag_only", action="store_true",
                   default=None, help="Force flag-only (no destructive REJECT).")
    p.add_argument("--no-flag-only", dest="flag_only", action="store_false",
                   help="Enable destructive REJECT cleanup.")
    from ..x2.opoint_runtime import add_opoint_argument
    add_opoint_argument(p)
    p.add_argument("--log-level", default="INFO",
                   choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return p


def main(argv: Optional[list] = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    # x2 (SPEC §10): resolve the op-point once; its config set supplies the
    # c3: block (e.g. veto.r2_t_shift_ms at 2x). A switch restarts C3.
    from ..x2.opoint_runtime import select_service_config
    active, cfg_path = select_service_config(
        args.config, cli_opoint=getattr(args, "opoint", "auto"))
    cfg = dataclasses.replace(
        C3Config.from_yaml(cfg_path), opoint=active.opoint_id,
        opoint_selection=active.selection)
    if args.flag_only is not None:
        cfg = C3Config(**{**cfg.__dict__, "flag_only": bool(args.flag_only)})
    svc = C3Service(cfg)
    return asyncio.run(svc.run())


if __name__ == "__main__":
    sys.exit(main())
