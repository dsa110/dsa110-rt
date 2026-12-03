"""Elevation-calibration orchestrator (systemd --user ``dsart_elcal`` on h23).

etcd interface (dashboard Control tab):

* ``/cmd/elcal`` ``{"cmd": ..., "id": unique, "actor": str, ...}``
    - ``schedule`` ``{"mode": "combine"|"reset", "source": opt. name, "dry_run": bool}``
    - ``cancel`` - abort the active run safely
    - ``apply_held`` ``{"run_id"}`` - apply a run held by a guard
    - ``restore`` ``{"run_id"}`` - put back the tables that run replaced
* ``/mon/elcal`` - status for the dashboard (state, plan, progress, last result).

A run (one calibrator transit):

1. plan - next suitable calibrator at the pointing dec (:mod:`calibrators`),
   references alternate [104, 106] / [1, 102], slew direction alternates;
   register ``/cmd/cal/skip`` for that pass (the preprocess service would
   otherwise calibrate on slewed data).
2. reset mode only - save the tables, zero every collim, re-point.
3. record 1 Hz telemetry; the dishes sit at the observing elevation for the
   bandpass window, then (``/cmd/c2/mute`` set) every non-reference dish
   steps across the source (+-range/2 in ``step``) centred on transit and
   returns; the mute is cleared.
4. wait for the correlator UVH5, analyse (:mod:`analysis`), write the run
   directory.
5. unless a guard holds it: write the new ``/cal/ant/N`` tables (hwmc
   flashes them and restarts the Lua), check ``collim`` reads back, and
   re-point every dish (a new collim changes the REPORTED elevation; only
   a new move turns it into a physical correction).

Everything lives under ``/dataz/dsa110/operations/elevation_cal``:
``state.json``, ``history.jsonl``, ``runs/<run_id>/``. No measurement sets.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import calibrators, geometry
from .telemetry import TelemetryRecorder

LOG = logging.getLogger("dsart.elevation_cal")

BASE_DIR = "/dataz/dsa110/operations/elevation_cal"
CORR_DIR = "/dataz/dsa110/operations/correlator"
CMD_KEY = "/cmd/elcal"
MON_KEY = "/mon/elcal"
MUTE_KEY = "/cmd/c2/mute"
SKIP_KEY = "/cmd/cal/skip"
POINTING_KEY = "/mon/array/dec"
REF_PAIRS: List[List[int]] = [[104, 106], [1, 102]]
ACTIVE = ("scheduled", "resetting", "bandpass", "slewing", "returning",
          "waiting_data", "analysing", "applying", "repointing")


def _clean(x):
    """JSON-safe copy: NaN/inf -> None, numpy scalars -> Python (etcd's
    put_dict is strict JSON; a NaN statistic once froze /mon/elcal)."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _now_mjd() -> float:
    return time.time() / 86400.0 + 40587.0


def _iso(mjd: Optional[float]) -> Optional[str]:
    if mjd is None:
        return None
    return datetime.fromtimestamp((mjd - 40587.0) * 86400.0, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S")


@dataclass
class ServiceConfig:
    base_dir: str = BASE_DIR
    corr_dir: str = CORR_DIR
    range_deg: float = 12.0
    step_deg: float = 0.4
    est_step_s: float = 11.0            # 2026-09-02: 25 steps in ~297 s
    first_move_timeout_s: float = 150.0
    step_timeout_s: float = 30.0
    return_timeout_s: float = 180.0
    acquired_frac: float = 0.9
    dwell_s: float = 1.5
    cmd_tol_deg: float = 0.05
    bp_minutes: float = 5.0
    lead_combine_min: float = 12.0      # schedule at least this long before the slew
    lead_reset_min: float = 30.0
    reset_settle_s: float = 240.0
    mute_safety_min: float = 40.0
    skip_hours: float = 3.0
    data_timeout_min: float = 75.0
    workers: int = 8
    readback_timeout_s: float = 120.0
    #: every return to the observing elevation (after the slew, after new
    #: offsets, after an abort) is sent this many times, ``repoint_spacing_s``
    #: apart, to catch dishes that miss a move (2026-12-03: ant 48 halted
    #: 0.5 deg short after the first run)
    repoint_repeats: int = 2
    repoint_spacing_s: float = 10.0
    stale_telemetry_s: float = 30.0


@dataclass
class Plan:
    run_id: str
    mode: str
    source: Dict[str, Any]
    transit_mjd: float
    source_el: float
    observing_el: float
    pt_dec: float
    refs: List[int]
    direction: str
    positions: List[float]
    t_first_step_mjd: float
    t_bp0_mjd: float
    t_bp1_mjd: float
    t_reset_mjd: Optional[float]
    moving: List[int]
    dry_run: bool = False
    actor: str = ""
    created_unix: float = field(default_factory=time.time)

    def brief(self) -> Dict[str, Any]:
        return {"run_id": self.run_id, "mode": self.mode, "source": self.source.get("name"),
                "flux_jy": self.source.get("flux_jy"), "transit_utc": _iso(self.transit_mjd),
                "source_el": round(self.source_el, 3), "observing_el": round(self.observing_el, 3),
                "refs": self.refs, "direction": self.direction, "n_steps": len(self.positions) - 1,
                "slew_start_utc": _iso(self.t_first_step_mjd), "bandpass_utc": [
                    _iso(self.t_bp0_mjd), _iso(self.t_bp1_mjd)],
                "reset_utc": _iso(self.t_reset_mjd), "dry_run": self.dry_run, "actor": self.actor}


class Cancelled(Exception):
    pass


class ElevationCalService:
    def __init__(self, store, cfg: Optional[ServiceConfig] = None):
        self.store = store                 # DsaStore-like: get_dict/put_dict + .etcd
        self.cfg = cfg or ServiceConfig()
        self.base = Path(self.cfg.base_dir)
        (self.base / "runs").mkdir(parents=True, exist_ok=True)
        self.state = self._load_state()
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self.status: Dict[str, Any] = {"state": "idle", "message": "", "updated_unix": time.time()}
        self.recorder: Optional[TelemetryRecorder] = None
        self.run: Dict[str, Any] = {}

    # ------------------------------------------------------------------ state
    def _load_state(self) -> Dict[str, Any]:
        p = self.base / "state.json"
        if p.exists():
            try:
                return json.loads(p.read_text())
            except ValueError:
                LOG.error("state.json unreadable; starting fresh")
        # first run uses [1, 102] so ant 104 (0.00 since Sep26, unintended) is measured
        return {"next_ref_pair": 1, "next_direction": "up", "last_cmd_id": None, "current": None}

    def _save_state(self) -> None:
        p = self.base / "state.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(_clean(self.state), indent=1, default=str))
        os.replace(tmp, p)

    def _set(self, state: Optional[str] = None, message: Optional[str] = None, **kw) -> None:
        with self._lock:
            if state is not None:
                self.status["state"] = state
                if self.run:
                    self.run.setdefault("phases", []).append([state, time.time()])
            if message is not None:
                self.status["message"] = message
                LOG.info("[%s] %s", self.status.get("state"), message)
                if self.run:
                    self.run.setdefault("log", []).append([round(time.time(), 1), message])
            self.status.update(kw)
            self.status["updated_unix"] = time.time()
        if self.run:
            self._save_run()
        self.publish()

    def _save_run(self) -> None:
        d = Path(self.run["dir"])
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "run.json.tmp"
        tmp.write_text(json.dumps(_clean(self.run), indent=1, default=str))
        os.replace(tmp, d / "run.json")
        self.state["current"] = {"run_id": self.run["run_id"], "dir": self.run["dir"],
                                 "phase": self.status.get("state")}
        self._save_state()

    def publish(self) -> None:
        with self._lock:
            doc = dict(self.status)
        doc["next"] = {"refs": REF_PAIRS[int(self.state.get("next_ref_pair", 0)) % 2],
                       "direction": self.state.get("next_direction", "up")}
        doc["last"] = self.state.get("last")
        doc["heartbeat_unix"] = time.time()
        try:
            self.store.put_dict(MON_KEY, _clean(doc))
        except Exception:                                          # noqa: BLE001
            LOG.warning("could not publish %s", MON_KEY, exc_info=True)

    # ------------------------------------------------------------- etcd io
    def _get(self, key: str) -> Optional[Dict[str, Any]]:
        try:
            return self.store.get_dict(key)
        except Exception:                                          # noqa: BLE001
            LOG.warning("etcd get %s failed", key, exc_info=True)
            return None

    def _get_quiet(self, key: str) -> Optional[Dict[str, Any]]:
        """Raw read without dsautils' per-miss WARNING (polled every second)."""
        try:
            value, _ = self.store.etcd.get(key)
            return json.loads(value) if value else None
        except Exception:                                          # noqa: BLE001
            return None

    def _put(self, key: str, val: Dict[str, Any]) -> None:
        self.store.put_dict(key, val)

    def mon_ant(self) -> Dict[int, Dict[str, Any]]:
        out = {}
        for value, _ in self.store.etcd.get_prefix("/mon/ant/"):
            try:
                d = json.loads(value)
                out[int(d["ant_num"])] = d
            except (ValueError, KeyError, TypeError):
                continue
        return out

    def correlator_antennas(self) -> List[int]:
        try:
            from dsautils import cnf
            return sorted(int(a) for a in cnf.Conf(use_etcd=True).get("corr")["antenna_order"].values())
        except Exception:                                          # noqa: BLE001
            LOG.warning("cnf corr antenna_order unavailable; using /mon/ant", exc_info=True)
            return sorted(self.mon_ant())

    def cal_tables(self, ants: Sequence[int]) -> Dict[int, List[float]]:
        out = {}
        for a in ants:
            d = self._get(f"/cal/ant/{a}")
            if d and isinstance(d.get("cal_table"), list) and len(d["cal_table"]) == 4:
                out[int(a)] = [float(x) for x in d["cal_table"]]
        return out

    # ------------------------------------------------------------ planning
    def make_plan(self, mode: str, source_name: Optional[str], dry_run: bool, actor: str) -> Plan:
        c = self.cfg
        pt = self._get(POINTING_KEY) or {}
        pt_dec = float(pt["dec_deg"])
        ants = self.correlator_antennas()
        mon = self.mon_ant()
        cmd_els = [float(mon[a]["ant_cmd_el"]) for a in ants if a in mon and mon[a].get("ant_cmd_el")]
        observing_el = float(np.median(cmd_els)) if cmd_els else geometry.pointing_elevation(pt_dec)
        n_steps = int(round(c.range_deg / c.step_deg))
        lead = (c.lead_reset_min if mode == "reset" else c.lead_combine_min) * 60.0
        lead += (c.bp_minutes * 60.0 + n_steps * c.est_step_s / 2.0 + 60.0)
        cands = calibrators.upcoming(pt_dec, _now_mjd(), min_lead_s=lead, only=source_name)
        if not cands:
            raise RuntimeError(f"no suitable calibrator transit at dec {pt_dec:.2f}"
                               + (f" named {source_name}" if source_name else ""))
        cd = cands[0]
        refs = list(REF_PAIRS[int(self.state.get("next_ref_pair", 0)) % 2])
        direction = self.state.get("next_direction", "up")
        lo, hi = cd.transit_el_deg - c.range_deg / 2.0, cd.transit_el_deg + c.range_deg / 2.0
        positions = [round(lo + k * c.step_deg, 3) for k in range(n_steps + 1)]
        if direction == "down":
            positions = positions[::-1]
        t_first = cd.transit_mjd - (n_steps * c.est_step_s / 2.0) / 86400.0
        t_bp1 = t_first - 60.0 / 86400.0                  # before the move to the start position
        t_bp0 = t_bp1 - c.bp_minutes * 60.0 / 86400.0
        t_reset = (t_bp0 - c.reset_settle_s / 86400.0 - 120.0 / 86400.0) if mode == "reset" else None
        stamp = _iso(cd.transit_mjd)
        run_id = f"{stamp[:10]}_{cd.name}_{stamp[11:13]}{stamp[14:16]}"
        moving = [a for a in ants if a not in refs]
        return Plan(run_id=run_id, mode=mode, source=cd.to_dict(), transit_mjd=cd.transit_mjd,
                    source_el=cd.transit_el_deg, observing_el=observing_el, pt_dec=pt_dec,
                    refs=refs, direction=direction, positions=positions, t_first_step_mjd=t_first,
                    t_bp0_mjd=t_bp0, t_bp1_mjd=t_bp1, t_reset_mjd=t_reset, moving=moving,
                    dry_run=bool(dry_run), actor=actor)

    # ------------------------------------------------------------- helpers
    def _wait_until(self, mjd: float, what: str) -> None:
        while True:
            left = (mjd - _now_mjd()) * 86400.0
            if left <= 0:
                return
            self.status["eta_s"] = round(left)
            if self._cancel.wait(min(left, 5.0)):
                raise Cancelled(f"cancelled while waiting for {what}")

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise Cancelled("cancelled")

    def move(self, ants: Sequence[int], el: float, dry: bool) -> None:
        if dry:
            return
        for a in ants:
            self._put(f"/cmd/ant/{a}", {"cmd": "move", "val": round(float(el), 3)})

    def wait_acquired(self, ants: Sequence[int], el: float, timeout_s: float, dry: bool) -> float:
        """Fraction of the live ``ants`` settled (drv_state 2) at the commanded ``el``."""
        if dry:
            return 1.0
        c = self.cfg
        t_end = time.monotonic() + timeout_s
        frac = 0.0
        while time.monotonic() < t_end:
            self._check_cancel()
            mon = self.mon_ant()
            now = _now_mjd()
            live = [a for a in ants if a in mon and (now - float(mon[a].get("time", 0))) * 86400 < c.stale_telemetry_s]
            done = [a for a in live if int(mon[a].get("drv_state", -1)) == 2
                    and abs(float(mon[a].get("ant_cmd_el", -999)) - el) < c.cmd_tol_deg]
            frac = len(done) / max(1, len(live))
            if frac >= c.acquired_frac:
                return frac
            time.sleep(0.5)
        return frac

    def set_mute(self, minutes: float, reason: str, dry: bool) -> None:
        if dry:
            return
        self._put(MUTE_KEY, {"until_unix": time.time() + minutes * 60.0, "reason": reason,
                             "actor": "dsart_elcal", "set_unix": time.time()})

    def clear_mute(self, dry: bool) -> None:
        if dry:
            return
        try:
            self._put(MUTE_KEY, {"until_unix": 0.0, "reason": "", "actor": "dsart_elcal",
                                 "cleared_unix": time.time()})
        except Exception:                                          # noqa: BLE001
            LOG.error("could not clear the C2 mute (it self-expires)", exc_info=True)

    def add_cal_skip(self, plan: Plan) -> None:
        if plan.dry_run:
            return
        doc = self._get(SKIP_KEY) or {}
        now = time.time()
        entries = [e for e in doc.get("entries", []) if float(e.get("until_unix", 0)) > now]
        entries.append({"calname": plan.source["name"], "from_unix": now,
                        "until_unix": (plan.transit_mjd - 40587.0) * 86400.0 + self.cfg.skip_hours * 3600.0,
                        "reason": f"elevation calibration {plan.run_id}", "actor": "dsart_elcal",
                        "run_id": plan.run_id})
        self._put(SKIP_KEY, {"entries": entries})

    def remove_cal_skip(self, run_id: str) -> None:
        doc = self._get(SKIP_KEY) or {}
        entries = [e for e in doc.get("entries", []) if e.get("run_id") != run_id]
        try:
            self._put(SKIP_KEY, {"entries": entries})
        except Exception:                                          # noqa: BLE001
            LOG.warning("could not remove cal skip for %s", run_id, exc_info=True)

    def write_tables(self, tables: Dict[int, List[float]], dry: bool) -> Dict[str, Any]:
        """Push ``/cal/ant/N`` and wait for ``collim`` to read back."""
        if dry or not tables:
            return {"written": 0, "confirmed": 0, "unconfirmed": []}
        for a, tab in sorted(tables.items()):
            self._put(f"/cal/ant/{a}", {"cal_table": [float(x) for x in tab]})
            time.sleep(0.1)
        t_end = time.monotonic() + self.cfg.readback_timeout_s
        pending = set(tables)
        while pending and time.monotonic() < t_end:
            mon = self.mon_ant()
            for a in list(pending):
                m = mon.get(a)
                if m is not None and m.get("collim") is not None and \
                        abs(float(m["collim"]) - tables[a][3]) < 0.006:
                    pending.discard(a)
            if pending:
                time.sleep(2.0)
        return {"written": len(tables), "confirmed": len(tables) - len(pending),
                "unconfirmed": sorted(pending)}

    def repoint(self, plan: Plan, ants: Sequence[int], repeats: int = 1) -> float:
        """Command ``ants`` to the observing elevation ``repeats`` times
        (``repoint_spacing_s`` apart), then wait for them to settle."""
        for k in range(max(1, int(repeats))):
            if k:
                time.sleep(0.0 if plan.dry_run else self.cfg.repoint_spacing_s)
            self.move(ants, plan.observing_el, plan.dry_run)
        return self.wait_acquired(ants, plan.observing_el, self.cfg.return_timeout_s, plan.dry_run)

    def repoint_applied(self, plan: Plan, ants: Sequence[int]) -> float:
        """Return ``ants`` to the observing elevation, sending the move
        ``repoint_repeats`` times (twice by default)."""
        return self.repoint(plan, ants, repeats=self.cfg.repoint_repeats)

    # --------------------------------------------------------------- a run
    def _execute(self, plan: Plan) -> None:
        c = self.cfg
        rdir = Path(self.run["dir"])
        dry = plan.dry_run
        zeroed = False
        muted = False
        slew_window: Optional[Tuple[float, float]] = None
        try:
            self._set("scheduled", f"{plan.source['name']} transits {_iso(plan.transit_mjd)}; "
                                   f"refs {plan.refs}, {plan.direction}, mode {plan.mode}"
                                   + (" (DRY RUN)" if dry else ""))
            self.add_cal_skip(plan)
            all_ants = sorted(set(plan.moving) | set(plan.refs))
            before = self.cal_tables(all_ants)
            (rdir / "cal_before.json").write_text(json.dumps(before))
            collim_used = {a: t[3] for a, t in before.items()}
            fallback = dict(collim_used)

            if plan.mode == "reset":
                self._wait_until(plan.t_reset_mjd, "the reset")
                self._set("resetting", "zeroing every collim and re-pointing")
                zero = {a: t[:3] + [0.0] for a, t in before.items() if abs(t[3]) > 1e-9}
                rb = self.write_tables(zero, dry)
                zeroed = True
                self.run["reset_readback"] = rb
                frac = self.repoint_applied(plan, all_ants)
                self._set(message=f"reset: {rb['confirmed']}/{rb['written']} confirmed, "
                                  f"{frac:.0%} re-pointed")
                collim_used = {a: 0.0 for a in before}

            self._wait_until(plan.t_bp0_mjd - 60.0 / 86400.0, "the bandpass window")
            self.recorder = TelemetryRecorder(self.store.etcd).start()
            self._set("bandpass", "recording; dishes at the observing elevation for the bandpass")
            self._wait_until(plan.t_bp1_mjd, "the slew")

            self._set("slewing", f"muting C2; moving {len(plan.moving)} dishes to {plan.positions[0]:.2f}")
            self.set_mute(c.mute_safety_min, f"elevation calibration {plan.run_id}", dry)
            muted = True
            self.move(plan.moving, plan.positions[0], dry)
            frac = self.wait_acquired(plan.moving, plan.positions[0], c.first_move_timeout_s, dry)
            if dry:                                   # keep real timing: the data path runs for real
                self._cancel.wait(30.0)
            t_start = _now_mjd()
            for k, el in enumerate(plan.positions[1:], 1):
                self._check_cancel()
                self.move(plan.moving, el, dry)
                frac = self.wait_acquired(plan.moving, el, c.step_timeout_s, dry)
                if self._cancel.wait(c.est_step_s if dry else c.dwell_s):
                    raise Cancelled("cancelled during the slew")
                self.status["progress"] = f"step {k}/{len(plan.positions) - 1} at {el:.2f} ({frac:.0%} settled)"
                if k % 5 == 0:
                    self.publish()
            slew_window = (t_start, _now_mjd())
            self.run["slew_window_mjd"] = list(slew_window)

            self._set("returning", f"slew done ({(slew_window[1] - slew_window[0]) * 86400:.0f} s); "
                                   f"returning to {plan.observing_el:.2f}")
            frac = self.repoint_applied(plan, plan.moving)
            self.clear_mute(dry)
            muted = False
            time.sleep(30.0 if not dry else 0.0)
            self.recorder.stop()
            tel = self.recorder.arrays()
            self.recorder = None
            np.savez_compressed(rdir / "telemetry_raw.npz", **{str(a): v for a, v in tel.items()})
            # the dishes have moved: advance the alternation now, even if analysis fails
            if not dry:
                self.state["next_ref_pair"] = (int(self.state.get("next_ref_pair", 0)) + 1) % 2
                self.state["next_direction"] = "down" if plan.direction == "up" else "up"
                self._save_state()

            self._set("waiting_data", "C2 unmuted; waiting for the correlator files")
            self._wait_for_data(plan, slew_window)

            self._set("analysing", "reading reference baselines and fitting")
            from . import analysis
            result = analysis.analyse(
                out_dir=str(rdir), source=dict(plan.source, transit_mjd=plan.transit_mjd),
                refs=plan.refs, bp_window_mjd=(plan.t_bp0_mjd, plan.t_bp1_mjd),
                slew_window_mjd=slew_window, telemetry_arrays=tel,
                cal_tables=self.cal_tables(all_ants), collim_used=collim_used, mode=plan.mode,
                corr_dir=c.corr_dir, workers=c.workers, collim_fallback=fallback,
                meta={"run_id": plan.run_id, "plan": plan.brief(), "collim_prior": fallback})
            summ = result["summary"]
            new_tables = result["new_tables"]
            (rdir / "cal_after.json").write_text(json.dumps(new_tables))
            self.run["result"] = {k: summ.get(k) for k in (
                "apply", "hold_reason", "n_measured_ok", "n_failed", "fail_frac", "failed",
                "delta_median", "delta_mad_std", "delta_min", "delta_max", "n_tables_changed",
                "single_pol", "neighbour_filled", "flag_frac", "band_contaminated_frac")}
            self.run["result"]["unusual_vs_neighbours"] = list(summ.get("unusual_vs_neighbours", {}))

            if summ["apply"] and not dry:
                self._set("applying", f"writing {len(new_tables)} tables")
                rb = self.write_tables(new_tables, dry)
                self.run["apply_readback"] = rb
                self._set("repointing", f"{rb['confirmed']}/{rb['written']} confirmed; re-pointing every dish "
                                        f"(x{c.repoint_repeats}, {c.repoint_spacing_s:.0f} s apart)")
                frac = self.repoint_applied(plan, all_ants)
                self.run["applied"] = True
                final = "done"
                msg = (f"applied: {summ['n_measured_ok']} measured, median δ {summ['delta_median']:+.3f}°, "
                       f"{len(summ.get('failed', {}))} filled/kept; re-pointed {frac:.0%}")
            else:
                self.run["applied"] = False
                final = "held" if not dry else "done"
                msg = ("DRY RUN: nothing applied" if dry else f"HELD for review: {summ['hold_reason']}")
                if zeroed and not dry:
                    rb = self.write_tables({a: t for a, t in before.items()}, dry)
                    self.repoint_applied(plan, all_ants)
                    msg += f"; reset undone ({rb['confirmed']}/{rb['written']})"
                    zeroed = False
            self.state["last"] = {"run_id": plan.run_id, "state": final, "message": msg,
                                  "finished_unix": time.time(), **self.run["result"]}
            self._finish(final, msg)
        except Cancelled as exc:
            self._abort(plan, str(exc), muted, zeroed, slew_window, before_tables=locals().get("before"))
        except Exception as exc:                                   # noqa: BLE001
            LOG.error("run %s failed:\n%s", plan.run_id, traceback.format_exc())
            self._abort(plan, f"failed: {exc!r}", muted, zeroed, slew_window,
                        before_tables=locals().get("before"), failed=True)

    def _wait_for_data(self, plan: Plan, slew_window: Tuple[float, float]) -> None:
        from .data import find_sets, SET_SPAN_S
        t_lo, t_hi = plan.t_bp0_mjd - 30 / 86400, slew_window[1] + 30 / 86400
        deadline = time.monotonic() + self.cfg.data_timeout_min * 60.0
        while True:
            self._check_cancel()
            sets = find_sets(self.cfg.corr_dir, t_lo, t_hi)
            covered = bool(sets) and sets[-1].start_mjd + SET_SPAN_S / 86400 >= t_hi and \
                sets[0].start_mjd <= t_lo
            complete = covered and all(s.complete for s in sets)
            settled = complete and all(time.time() - os.path.getmtime(p) > 15
                                       for s in sets for p in s.files.values())
            self.status["progress"] = (f"{len(sets)} file sets, "
                                       f"{sum(len(s.files) for s in sets)} files"
                                       + ("" if covered else " (window not covered yet)"))
            if settled:
                return
            if time.monotonic() > deadline:
                if covered:
                    self._set(message="data timeout: continuing with incomplete subbands")
                    return
                raise RuntimeError("correlator files for the slew never arrived")
            if self._cancel.wait(20.0):
                raise Cancelled("cancelled while waiting for data")

    def _abort(self, plan: Plan, why: str, muted: bool, zeroed: bool,
               slew_window, before_tables=None, failed: bool = False) -> None:
        dry = plan.dry_run
        notes = [why]
        try:
            if self.recorder is not None:
                self.recorder.stop()
                tel = self.recorder.arrays()
                np.savez_compressed(Path(self.run["dir"]) / "telemetry_raw.npz",
                                    **{str(a): v for a, v in tel.items()})
                self.recorder = None
            if self.status.get("state") in ("slewing", "returning", "resetting") or zeroed:
                self.repoint_applied(plan, sorted(set(plan.moving) | set(plan.refs)))
                notes.append("dishes returned to the observing elevation")
            if zeroed and before_tables:
                rb = self.write_tables(before_tables, dry)
                self.repoint_applied(plan, sorted(before_tables))
                notes.append(f"reset undone ({rb['confirmed']}/{rb['written']})")
            if self.status.get("state") in ("scheduled", "bandpass") and not zeroed and \
                    plan.mode != "reset" and not dry:
                self.remove_cal_skip(plan.run_id)     # the pass is untouched: let it calibrate
                notes.append("calibration skip removed")
        except Exception:                                          # noqa: BLE001
            LOG.error("cleanup after abort failed:\n%s", traceback.format_exc())
            notes.append("CLEANUP FAILED - check dishes and /cal/ant")
        finally:
            if muted:
                self.clear_mute(dry)
        msg = "; ".join(notes)
        state = "failed" if failed else "aborted"
        self.state["last"] = {"run_id": plan.run_id, "state": state, "message": msg,
                              "finished_unix": time.time()}
        self._finish(state, msg)

    def _finish(self, state: str, msg: str) -> None:
        self._set(state, msg, progress="", eta_s=None)
        rec = {"run_id": self.run["run_id"], "state": state, "message": msg,
               "plan": self.run.get("plan"), "result": self.run.get("result"),
               "applied": self.run.get("applied", False), "dir": self.run["dir"],
               "finished_unix": time.time()}
        with open(self.base / "history.jsonl", "a") as fh:
            fh.write(json.dumps(_clean(rec), default=str) + "\n")
        self.state["current"] = None
        self._save_state()
        self.run = {}

    # ------------------------------------------------------------ commands
    def handle(self, cmd: Dict[str, Any]) -> str:
        what = cmd.get("cmd")
        active = self._worker is not None and self._worker.is_alive()
        if what == "schedule":
            if active:
                return "refused: a run is already active"
            mode = cmd.get("mode", "combine")
            if mode not in ("combine", "reset"):
                return f"refused: mode {mode!r}"
            plan = self.make_plan(mode, cmd.get("source") or None, bool(cmd.get("dry_run")),
                                  str(cmd.get("actor", "")))
            if plan.dry_run:
                plan.run_id += "_dry"
            rdir, k = self.base / "runs" / plan.run_id, 1
            while rdir.exists():                    # a re-scheduled pass keeps the aborted run
                k += 1
                rdir = self.base / "runs" / f"{plan.run_id}_{k}"
            plan.run_id = rdir.name
            self.run = {"run_id": plan.run_id, "dir": str(rdir), "plan": plan.brief(),
                        "plan_full": asdict(plan), "phases": [], "log": []}
            self._cancel.clear()
            self._worker = threading.Thread(target=self._execute, args=(plan,), name="elcal-run",
                                            daemon=True)
            self._worker.start()
            return f"scheduled {plan.run_id}"
        if what == "cancel":
            if not active:
                return "nothing to cancel"
            self._cancel.set()
            return "cancelling"
        if what in ("apply_held", "restore"):
            if active:
                return "refused: a run is active"
            rid = str(cmd.get("run_id", ""))
            rdir = self.base / "runs" / rid
            if not (rdir / "run.json").exists():
                return f"refused: no run {rid}"
            src = "cal_after.json" if what == "apply_held" else "cal_before.json"
            tables = {int(a): t for a, t in json.loads((rdir / src).read_text()).items()}
            run = json.loads((rdir / "run.json").read_text())
            plan = Plan(**run["plan_full"])
            rb = self.write_tables(tables, False)
            frac = self.repoint_applied(plan, sorted(set(plan.moving) | set(plan.refs)))
            with open(rdir / f"{what}.json", "w") as fh:
                json.dump({"readback": rb, "repointed_frac": frac, "time": time.time(),
                           "actor": cmd.get("actor")}, fh)
            msg = f"{what} {rid}: {rb['confirmed']}/{rb['written']} confirmed, re-pointed {frac:.0%}"
            self.state["last"] = dict(self.state.get("last") or {}, message=msg)
            self._save_state()
            self._set(message=msg)
            return msg
        return f"refused: unknown cmd {what!r}"

    def recover(self) -> None:
        """After a restart: never leave dishes mid-slew, C2 muted or collims zeroed."""
        cur = self.state.get("current")
        if not cur:
            return
        rdir = Path(cur["dir"])
        try:
            run = json.loads((rdir / "run.json").read_text())
        except (OSError, ValueError):
            self.state["current"] = None
            self._save_state()
            return
        self.run = run
        plan = Plan(**run["plan_full"])
        phase = cur.get("phase")
        LOG.warning("recovering run %s interrupted in phase %s", plan.run_id, phase)
        before = None
        if plan.mode == "reset" and (rdir / "cal_before.json").exists():
            before = {int(a): t for a, t in json.loads((rdir / "cal_before.json").read_text()).items()}
        zeroed = plan.mode == "reset" and phase in ("resetting", "bandpass", "slewing", "returning",
                                                    "waiting_data", "analysing")
        self.status["state"] = phase
        self._abort(plan, f"service restarted during {phase}", muted=True, zeroed=zeroed,
                    slew_window=None, before_tables=before, failed=True)

    def serve_forever(self) -> None:
        self.recover()
        self._set("idle" if self.status.get("state") not in ("held", "done", "failed", "aborted")
                  else None, "service started")
        last_pub = 0.0
        while True:
            cmd = self._get_quiet(CMD_KEY)
            if cmd and cmd.get("id") and cmd.get("id") != self.state.get("last_cmd_id"):
                self.state["last_cmd_id"] = cmd["id"]
                self._save_state()
                try:
                    reply = self.handle(cmd)
                except Exception as exc:                           # noqa: BLE001
                    LOG.error("command %s failed:\n%s", cmd, traceback.format_exc())
                    reply = f"error: {exc}"
                self.status["last_reply"] = {"id": cmd["id"], "cmd": cmd.get("cmd"), "reply": reply,
                                             "time": time.time()}
                LOG.info("cmd %s -> %s", cmd.get("cmd"), reply)
                self.publish()
            if time.time() - last_pub > 5.0:
                if not (self._worker and self._worker.is_alive()) and \
                        self.status.get("state") in ACTIVE:
                    self.status["state"] = "idle"
                self.publish()
                last_pub = time.time()
            time.sleep(1.0)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("serve", help="run the service")
    p = sub.add_parser("plan", help="print the next plan without scheduling")
    p.add_argument("--mode", default="combine")
    p.add_argument("--source", default=None)
    ap.add_argument("--base-dir", default=BASE_DIR)
    ap.add_argument("--corr-dir", default=CORR_DIR)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from dsautils import dsa_store
    svc = ElevationCalService(dsa_store.DsaStore(),
                              ServiceConfig(base_dir=args.base_dir, corr_dir=args.corr_dir))
    if args.what == "plan":
        print(json.dumps(svc.make_plan(args.mode, args.source, True, "cli").brief(), indent=1))
        return
    svc.serve_forever()


if __name__ == "__main__":
    main()
