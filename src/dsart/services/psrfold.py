"""psrfold: schedule, collect and fold catalogue-pulsar transits (h23 service).

docs/x2/psrfold/CONTRACT.md. One loop (every ``loop.active_s`` while a job is
scheduled / recording, else ``loop.idle_s``):

1. **pointing** -- ``/mon/array/dec`` + ``/mon/ant/<n>`` + ``/mon/elcal``
   (:func:`dsart.x2.psr.schedule.evaluate_pointing`): nothing is planned until the
   array has been pointed and still for ``pointing.stable_min_s``; every plan uses the
   CURRENT stable dec. When the dec moves by > ``pointing.replan_dec_deg`` from a
   job's dec, or the pointing stays unstable for ``pointing.unstable_grace_s``, every
   not-yet-finished job is cancelled (etcd key deleted, DB ``cancelled``, a recording
   job's node directory removed once the tap has closed it) and the new dec is
   re-planned once stable;
2. **plan + post** -- catalogue pulsars within +-``catalog.dec_half_width_deg`` of the
   dec, transit windows within ``schedule.lookahead_h``; a job is posted to
   ``/cmd/psrtrack/<job_id>`` ``schedule.post_lead_min`` before its window (DB
   ``scheduled``). Never double-posts: the DB is the state (one non-cancelled row per
   pulsar per transit);
3. **watch** -- ``/mon/psrtrack/<job_id>/*`` (tap status): ``recording`` -> DB
   ``recording``; after the window, ``done`` -> collect; no ``done`` within
   ``collect.done_timeout_min`` -> ``failed`` / ``missing``;
4. **collect + fold** (one background worker thread, so posting never waits on a
   fold): rsync the node directory into ``products.root/<YYYYMMDD>/<job_id>/``,
   verify (DONE present, sizes match), write ``psr.par``, fold
   (:func:`dsart.x2.psr.fold.fold_file`), render ``plot.png``
   (:func:`dsart.x2.psr.plot.render`), update the DB, delete the etcd job key and
   (only after the verified pull) that job's node directory;
5. **retention** (hourly) -- delete ``beam.fil`` older than
   ``products.fil_retention_days``; everything else is kept;
6. **plan snapshot** (every step) -- ``products.root/plan.json``: the pointing and
   every transit in the lookahead, for the dashboard's planned-transits table.

CLI::

    python -m dsart.services.psrfold --config configs/psrfold.yaml            # service
    python -m dsart.services.psrfold --config configs/psrfold.yaml --once --dry-run
    python -m dsart.services.psrfold --config configs/psrfold.yaml --fold <product_dir>
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import queue
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from dsart.x2.psr import catalog as _cat
from dsart.x2.psr import expected as _exp
from dsart.x2.psr import schedule as _sch
from dsart.x2.psr.db import PsrDb

LOG = logging.getLogger("dsart.psrfold")

ACTIVE_STATES = ("scheduled", "recording")


# =============================================================================== config
def _deep_update(a: dict, b: Mapping) -> dict:
    for k, v in b.items():
        if isinstance(v, Mapping) and isinstance(a.get(k), dict):
            _deep_update(a[k], v)
        else:
            a[k] = v
    return a


DEFAULTS: Dict[str, Any] = {
    "etcd": {"cmd_prefix": "/cmd/psrtrack/", "mon_prefix": "/mon/psrtrack/",
             "array_dec_key": "/mon/array/dec", "ant_prefix": "/mon/ant/",
             "elcal_key": "/mon/elcal"},
    "catalog": {"psrcat": "/usr/bin/psrcat", "s1400_min_mjy": 0.5, "dec_half_width_deg": 1.6,
                "exclude": [], "refresh_s": 3600},
    "schedule": {"lookahead_h": 4.0, "post_lead_min": 30.0, "gain_min": 0.25, "field_frac": 0.48,
                 "n_grid": 256, "cell_rad": 2.1817e-4, "track_step_s": 10.0,
                 "min_window_s": 120.0, "replan_cache_s": 600.0,
                 "dm_plan": "/home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz",
                 # ring (fan-beam) tap planning (x2/fu-psr; schedule.plan_transit doc).
                 # Posted only while EVERY search half's mon psrtrack says ring (the
                 # tap reads schema 2 and has the annulus geometry); else box-only
                 "ring": {"enabled": False, "gain_min": 0.10, "gain_rel": 0.375,
                          "snr_min": 5.0, "dec_half_width_deg": 2.9,
                          # ring wings for bright box transits (expected main-window
                          # S/N >= this; None = off): folded apart into <product>/wings/
                          "wings_snr_min": None}},
    "pointing": {"stable_min_s": 120.0, "fresh_s": 120.0, "max_el_err_deg": 0.2,
                 "max_moving_frac": 0.10, "max_dec_disagree_deg": 0.1, "min_fresh": 10,
                 "replan_dec_deg": 0.05, "unstable_grace_s": 25.0, "slew_settle_s": 600.0,
                 "lat_deg": 37.2339},
    "loop": {"active_s": 30.0, "idle_s": 60.0},
    "collect": {"grace_s": 60.0, "done_timeout_min": 10.0, "rsync_timeout_s": 1800.0,
                "node_root": "/home/ubuntu/data/psrtrack", "ssh_domain": "pro.pvt",
                "cleanup_wait_s": 300.0, "max_attempts": 3, "min_partial_s": 60.0},
    "products": {"root": "/dataz/dsa110/operations/psrfold",
                 "db": "/dataz/dsa110/operations/psrfold/psrfold.sqlite",
                 "fil_retention_days": 14.0, "retention_every_s": 3600.0,
                 "plan_file": None},           # None: <root>/plan.json (dashboard's plan table)
    "fold": {"python": "/home/ubuntu/anaconda3/envs/chr-preview/bin/python", "sub_s": 30.0,
             "block_s": 10.0, "zap_z": 5.0, "clip_sigma": 8.0, "zerodm_sigma": 7.0,
             "phase_model": "pint", "write_archive": True, "extra_zap_chans": [],
             "plot": True},
    "expected": {"sefd_jy": 110.0, "bandwidth_hz": 187.5e6, "n_pol": 2,
                 # gridkern K8: exact response map of the active (format, owner kernel);
                 # the kernel comes from the product (beam.json) / the half's mon payload
                 # (owner_kernel, opoint); these override it when set
                 "owner_kernel": None, "opoint": None,
                 "response_dir": None,         # None: configs/x2/gridkern_response
                 "search_mon_prefix": "/mon/search_rt/", "kernel_cache_s": 300.0,
                 # effective width (RESULTS 9.11): the fold's measured on-pulse width at
                 # S/N >= this, else W50 broadened in quadrature (expected.width_model_ms)
                 "width_snr_min": 15.0,
                 # a fold below this S/N is a NON-detection (fold.detection): its S/N is the
                 # noise maximum over the trials; the efficiency becomes an upper limit
                 # (detect_snr_min / expected). null = no verdict
                 "detect_snr_min": 6.0},
}


def _finite(x: Any) -> Optional[float]:
    """float(x), or None when missing / non-finite (plan.json stays strict JSON)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def load_config(path: Optional[str]) -> Dict[str, Any]:
    import copy
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        import yaml
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        _deep_update(cfg, raw.get("psrfold", raw))
    return cfg


# =============================================================================== etcd
class EtcdIO:
    """DsaStore wrapper (``c3._StoreWrapper`` pattern). Reads raise on failure so the
    caller can tell "unreadable" from "absent"; writes return success."""

    def __init__(self, store: Optional[Any] = None) -> None:
        if store is None:
            from dsautils.dsa_store import DsaStore
            store = DsaStore()
        self._s = store

    def get(self, key: str) -> Optional[dict]:
        return self._s.get_dict(key)

    def get_prefix(self, prefix: str) -> Dict[str, dict]:
        out: Dict[str, dict] = {}
        etcd = self._s.get_etcd() if hasattr(self._s, "get_etcd") else self._s.etcd
        for value, meta in etcd.get_prefix(prefix):
            key = meta.key.decode() if isinstance(meta.key, (bytes, bytearray)) else str(meta.key)
            try:
                v = json.loads(value.decode() if isinstance(value, (bytes, bytearray)) else value)
            except Exception:                                      # noqa: BLE001
                continue
            if isinstance(v, dict):
                out[key] = v
        return out

    def put(self, key: str, value: Mapping) -> bool:
        try:
            self._s.put_dict(key, dict(value))
            return True
        except Exception:                                          # noqa: BLE001
            LOG.exception("etcd put %s failed", key)
            return False

    def delete(self, key: str) -> bool:
        try:
            self._s.delete(key)
            return True
        except Exception:                                          # noqa: BLE001
            LOG.exception("etcd delete %s failed", key)
            return False


# =============================================================================== node I/O
def node_ssh_host(host: str, sid_key: str = "", domain: str = "pro.pvt") -> Optional[str]:
    """Tap ``host`` ('n13', 'lxd110h13', 'n13.pro.pvt', ...) or the status key's
    ``s<sid>`` -> ``nNN.pro.pvt`` (zero-padded)."""
    h = str(host or "").strip()
    m = re.search(r"(?:^n|h)(\d{1,2})(?:\.|$)", h)
    if m:
        return f"n{int(m.group(1)):02d}.{domain}"
    m = re.match(r"s(\d+)g\d+$", sid_key or "")
    if m:
        return f"n{int(m.group(1)):02d}.{domain}"
    return None


def _safe_node_path(path: str, job_id: str, node_root: str) -> bool:
    p = os.path.normpath(str(path))
    return (os.path.dirname(p) == os.path.normpath(node_root) and os.path.basename(p) == job_id
            and re.fullmatch(r"[A-Za-z0-9+_.\-]+", job_id) is not None)


class NodeIO:
    """ssh / rsync to search nodes (BatchMode; never interactive)."""

    SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]

    def run(self, args: Sequence[str], timeout: float) -> Tuple[int, str]:
        try:
            p = subprocess.run(list(args), capture_output=True, text=True, timeout=timeout)
            return p.returncode, (p.stdout + p.stderr)[-2000:]
        except subprocess.TimeoutExpired:
            return 124, "timeout"

    def pull(self, host: str, path: str, dest: Path, timeout: float) -> Tuple[bool, str]:
        dest.mkdir(parents=True, exist_ok=True)
        rc, out = self.run(["rsync", "-a", "--partial", "-e", " ".join(self.SSH),
                            f"{host}:{path}/", f"{dest}/"], timeout)
        if rc != 0:
            return False, f"rsync rc={rc}: {out.strip()[-300:]}"
        if not (dest / "DONE").exists():
            return False, "DONE missing after pull"
        rc, out = self.run(self.SSH + [host, f"cd {shlex.quote(path)} && stat -c '%s %n' *"], 60)
        if rc != 0:
            return False, f"remote stat rc={rc}: {out.strip()[-200:]}"
        for line in out.strip().splitlines():
            try:
                size, name = line.split(" ", 1)
            except ValueError:
                continue
            lp = dest / name
            if not lp.exists() or lp.stat().st_size != int(size):
                return False, f"size mismatch for {name}"
        return True, ""

    def remove(self, host: str, path: str) -> Tuple[bool, str]:
        rc, out = self.run(self.SSH + [host, f"rm -rf -- {shlex.quote(path)}"], 120)
        return rc == 0, out.strip()[-200:]


# =============================================================================== service
@dataclass
class _CatCache:
    dec: Optional[float] = None
    t: float = 0.0
    psrs: List[_cat.Pulsar] = field(default_factory=list)
    half_width: Optional[float] = None


class PsrFoldService:
    def __init__(self, cfg: Dict[str, Any], *, etcd: Optional[EtcdIO] = None,
                 db: Optional[PsrDb] = None, node: Optional[NodeIO] = None,
                 catalog_fn: Optional[Callable[[float], List[_cat.Pulsar]]] = None,
                 plan=None, now_fn: Callable[[], float] = time.time,
                 dry_run: bool = False, start_worker: bool = True,
                 fold_fn: Optional[Callable[..., Dict[str, Any]]] = None,
                 par_fn: Optional[Callable[[str], str]] = None) -> None:
        self.cfg = cfg
        self.etcd = etcd
        self.db = db
        self.node = node or NodeIO()
        self.now = now_fn
        self.dry_run = dry_run
        self._catalog_fn = catalog_fn
        self._plan = plan
        self._fold_fn = fold_fn
        self._par_fn = par_fn
        pc = cfg["pointing"]
        self.monitor = _sch.PointingMonitor(stable_min_s=pc["stable_min_s"],
                                            same_dec_deg=pc["replan_dec_deg"])
        self._cat = _CatCache()
        self._tp_cache: Tuple[Optional[float], float, List[_sch.TransitPlan]] = (None, 0.0, [])
        self._q: "queue.Queue[str]" = queue.Queue()
        self._queued: set = set()
        self._qlock = threading.Lock()
        self._stop = threading.Event()
        self._last_retention = 0.0
        self._plan_err_t = -1e18
        self._worker: Optional[threading.Thread] = None
        if start_worker and not dry_run:
            self._worker = threading.Thread(target=self._worker_loop, name="psrfold-collect",
                                            daemon=True)
            self._worker.start()

    # ------------------------------------------------------------------ helpers
    @property
    def plan(self):
        if self._plan is None:
            self._plan = _sch.load_plan(self.cfg["schedule"]["dm_plan"])
        return self._plan

    def dec_half_width(self) -> float:
        """Catalogue half-width: the box's, widened to the ring's reach (R10) while ring
        jobs can be posted."""
        hw = float(self.cfg["catalog"]["dec_half_width_deg"])
        if self._ring_kw() is not None:
            rc = self.cfg["schedule"].get("ring") or {}
            hw = max(hw, float(rc.get("dec_half_width_deg", hw)))
        return hw

    def catalog(self, dec: float) -> List[_cat.Pulsar]:
        cc = self.cfg["catalog"]
        now = self.now()
        hw = self.dec_half_width()
        if (self._cat.dec is None or abs(self._cat.dec - dec) > 0.01
                or now - self._cat.t > float(cc["refresh_s"]) or self._cat.half_width != hw):
            if self._catalog_fn is not None:
                psrs = list(self._catalog_fn(dec))
            else:
                psrs = _cat.query(dec, half_width_deg=hw,
                                  s1400_min=cc["s1400_min_mjy"], psrcat=cc["psrcat"])
            excl = set(cc.get("exclude") or [])
            self._cat = _CatCache(dec=dec, t=now, half_width=hw,
                                  psrs=[p for p in psrs if p.name not in excl and p.jname not in excl])
        return self._cat.psrs

    def _plan_kw(self) -> Dict[str, Any]:
        s = self.cfg["schedule"]
        kern, op, _src = self.active_kernel()
        return dict(plan=self.plan, gain_min=s["gain_min"], field_frac=s["field_frac"],
                    n_grid=s["n_grid"], cell_rad=s["cell_rad"], track_step_s=s["track_step_s"],
                    sefd_jy=self.cfg["expected"]["sefd_jy"], min_window_s=s["min_window_s"],
                    owner_kernel=kern, opoint=op,
                    response_dir=self.cfg["expected"].get("response_dir"),
                    ring=self._ring_kw())

    # ------------------------------------------------------------------ ring capability
    def ring_status(self) -> Dict[str, Any]:
        """``{enabled, capable, reason, n_halves}``: ring / mixed (schema-2) jobs are
        planned only when enabled in the config AND every search half publishing an
        enabled psrtrack tap (``<search_mon_prefix><sid>/compute/<g>`` ``psrtrack``)
        reports ``ring`` true: its tap reads schema 2 and holds the annulus fan-beam
        geometry. Any doubt (old tap, annulus off, unreadable etcd) = box-only, exactly
        as before x2/fu-psr. Cached ``expected.kernel_cache_s``."""
        rc = self.cfg["schedule"].get("ring") or {}
        if not rc.get("enabled"):
            return dict(enabled=False, capable=False, reason="disabled in config", n_halves=0)
        now = self.now()
        cache = getattr(self, "_ring_cache", None)
        if cache is not None and now - cache[0] <= float(self.cfg["expected"].get("kernel_cache_s",
                                                                                  300.0)):
            return cache[1]
        st: Dict[str, Any] = dict(enabled=True, capable=False, reason="", n_halves=0)
        try:
            raw = (self.etcd.get_prefix(self.cfg["expected"]["search_mon_prefix"])
                   if self.etcd is not None else {})
            taps = {k: v["psrtrack"] for k, v in (raw or {}).items()
                    if "/compute/" in k and isinstance(v, dict) and isinstance(v.get("psrtrack"), dict)
                    and v["psrtrack"].get("enabled")}
            no = sorted(k for k, p in taps.items() if p.get("ring") is not True)
            st["n_halves"] = len(taps)
            if not taps:
                st["reason"] = "no search half publishes an enabled psrtrack tap"
            elif no:
                errs = {str(taps[k].get("ring_error") or "") for k in no} - {""}
                st["reason"] = (f"{len(no)}/{len(taps)} halves without the ring tap"
                                + (f" ({'; '.join(sorted(errs))[:200]})" if errs else ""))
            else:
                st["capable"] = True
        except Exception as exc:                                   # noqa: BLE001
            st["reason"] = f"search mon unreadable: {exc}"[:300]
        if (cache is None or cache[1].get("capable") != st["capable"]) and not st["capable"]:
            LOG.info("ring jobs off: %s", st["reason"])
        elif cache is None or cache[1].get("capable") != st["capable"]:
            LOG.info("ring jobs on: all %d search halves carry the ring tap", st["n_halves"])
        self._ring_cache = (now, st)
        return st

    def _ring_kw(self) -> Optional[Dict[str, Any]]:
        """The ``ring`` argument of :func:`schedule.plan_transit` (None = box-only)."""
        if not self.ring_status().get("capable"):
            return None
        rc = dict(self.cfg["schedule"].get("ring") or {})
        rc.pop("dec_half_width_deg", None)
        return rc

    # ------------------------------------------------------------------ owner kernel (K8)
    def _half_status(self, sid: Any, g: Any) -> Optional[dict]:
        """The search half's mon payload (``<search_mon_prefix><sid>/compute/<g>``)."""
        if self.etcd is None or sid is None or g is None:
            return None
        try:
            key = f"{self.cfg['expected']['search_mon_prefix']}{int(sid)}/compute/{int(g)}"
            v = self.etcd.get(key)
        except Exception as exc:                                   # noqa: BLE001
            LOG.warning("half status s%s g%s unreadable: %s", sid, g, exc)
            return None
        return v if isinstance(v, dict) else None

    def active_kernel(self, bj: Optional[Mapping[str, Any]] = None) -> Tuple[Optional[str], Optional[str], str]:
        """``(owner kernel label, opoint, source)`` for the expected-S/N response map:
        config override > the product's beam.json (written by the tap) > its half's mon
        payload (``owner_kernel`` / ``opoint``; OPS publishes them) > any half's (cached
        ``expected.kernel_cache_s``) > ``(None, None)`` = production gridded nearest."""
        e = self.cfg["expected"]
        if e.get("owner_kernel"):
            return str(e["owner_kernel"]), e.get("opoint"), "config"
        bj = bj or {}

        def ok(lab):
            return bool(lab) and not str(lab).startswith("kb?")
        if ok(bj.get("owner_kernel")):
            return str(bj["owner_kernel"]), bj.get("opoint") or e.get("opoint"), "beam.json"
        st = self._half_status(bj.get("search_node_id"), bj.get("gpu_half")) if bj else None
        if st and ok(st.get("owner_kernel")):
            return str(st["owner_kernel"]), st.get("opoint") or bj.get("opoint"), "half mon"
        now = self.now()
        cache = getattr(self, "_kern_cache", None)
        if cache is None or now - cache[0] > float(e.get("kernel_cache_s", 300.0)):
            found: Tuple[Optional[str], Optional[str]] = (None, None)
            try:
                raw = self.etcd.get_prefix(e["search_mon_prefix"]) if self.etcd is not None else {}
                labs: Dict[Tuple[str, Optional[str]], int] = {}
                for k, v in (raw or {}).items():
                    if "/compute/" in k and isinstance(v, dict) and ok(v.get("owner_kernel")):
                        kk = (str(v["owner_kernel"]), v.get("opoint"))
                        labs[kk] = labs.get(kk, 0) + 1
                if labs:
                    found = max(labs.items(), key=lambda x: x[1])[0]
            except Exception as exc:                               # noqa: BLE001
                LOG.warning("search mon read for the owner kernel failed: %s", exc)
            cache = (now, found)
            self._kern_cache = cache
        if cache[1][0]:
            return cache[1][0], cache[1][1] or bj.get("opoint") or e.get("opoint"), "halves mon"
        return None, bj.get("opoint") or e.get("opoint"), "production default"

    def upcoming(self, dec: float, now_unix: float) -> List[_sch.TransitPlan]:
        cdec, ct, tps = self._tp_cache
        s = self.cfg["schedule"]
        now_mjd = _sch.unix_to_mjd(now_unix)
        ring_on = self._ring_kw() is not None
        if cdec is None or abs(cdec - dec) > 1e-6 or now_unix - ct > float(s["replan_cache_s"]) \
                or ring_on != getattr(self, "_tp_ring", False):
            tps = _sch.upcoming(self.catalog(dec), dec, now_mjd,
                                lookahead_s=float(s["lookahead_h"]) * 3600.0, **self._plan_kw())
            self._tp_cache = (dec, now_unix, tps)
            self._tp_ring = ring_on
        return [t for t in tps if t.mjd_stop > now_mjd]

    def read_pointing(self, now: float) -> _sch.PointingCheck:
        e, pc = self.cfg["etcd"], self.cfg["pointing"]
        try:
            arr = self.etcd.get(e["array_dec_key"])
            ants = list(self.etcd.get_prefix(e["ant_prefix"]).values())
            elcal = self.etcd.get(e["elcal_key"])
        except Exception as exc:                                   # noqa: BLE001
            LOG.warning("pointing read failed: %s", exc)
            return _sch.PointingCheck(ok=False, known=False, dec_deg=None, dec_el_deg=None,
                                      reasons=[f"etcd: {exc}"])
        return _sch.evaluate_pointing(arr, ants, elcal, now, fresh_s=pc["fresh_s"],
                                      max_el_err_deg=pc["max_el_err_deg"],
                                      max_moving_frac=pc["max_moving_frac"],
                                      max_dec_disagree_deg=pc["max_dec_disagree_deg"],
                                      min_fresh=int(pc["min_fresh"]),
                                      slew_settle_s=pc["slew_settle_s"], lat_deg=pc["lat_deg"])

    def _cmd_key(self, job_id: str) -> str:
        return self.cfg["etcd"]["cmd_prefix"] + job_id

    def _mon_prefix(self, job_id: str) -> str:
        return self.cfg["etcd"]["mon_prefix"] + job_id + "/"

    def _statuses(self, job_id: str) -> Optional[Dict[str, dict]]:
        try:
            raw = self.etcd.get_prefix(self._mon_prefix(job_id))
        except Exception as exc:                                   # noqa: BLE001
            LOG.warning("status read %s failed: %s", job_id, exc)
            return None
        return {k.rsplit("/", 1)[-1]: v for k, v in raw.items()}

    def product_dir(self, job_id: str, mjd_transit: float) -> Path:
        day = _sch.mjd_to_utc(mjd_transit).strftime("%Y%m%d")
        return Path(self.cfg["products"]["root"]) / day / job_id

    def _unique_job_id(self, tag: str) -> str:
        """``tag`` (``<jname>_<UTC start>``), bumped by whole seconds if that id was used
        before (a re-plan after a cancellation must never reuse a job id)."""
        import datetime as _dt
        jid = tag
        base_psr, ts = tag.rsplit("_", 1)
        t0 = _dt.datetime.strptime(ts, "%Y%m%dT%H%M%S")
        n = 0
        while self.db is not None and self.db.job_id_exists(jid):
            n += 1
            jid = f"{base_psr}_{(t0 + _dt.timedelta(seconds=n)).strftime('%Y%m%dT%H%M%S')}"
        return jid

    # ------------------------------------------------------------------ plan snapshot
    def plan_path(self) -> Path:
        p = self.cfg["products"].get("plan_file")
        return Path(p) if p else Path(self.cfg["products"]["root"]) / "plan.json"

    def plan_snapshot(self, check: _sch.PointingCheck, stable: Optional[float],
                      now: float) -> Dict[str, Any]:
        """What the scheduler will do next (CONTRACT.md "plan.json"): the pointing it is
        planning for and every transit in the lookahead window (in progress or upcoming),
        with the expected S/N the DB row will carry once the job is posted. Planned from
        the stable dec when there is one, else from the current dec (``posting`` False:
        nothing is posted until the pointing has been stable ``stable_min_s``)."""
        s, cc = self.cfg["schedule"], self.cfg["catalog"]
        dec = stable if stable is not None else (check.dec_deg if check.known else None)
        snap: Dict[str, Any] = dict(
            version=1, generated_unix=float(now),
            generated_utc=_sch.utc_iso(_sch.unix_to_mjd(now)),
            pointing=dict(ok=bool(check.ok), known=bool(check.known),
                          dec_deg=_finite(check.dec_deg), dec_el_deg=_finite(check.dec_el_deg),
                          n_fresh=int(check.n_fresh), reasons=[str(r) for r in check.reasons],
                          stable_dec=_finite(stable)),
            posting=stable is not None, dec_planned=_finite(dec),
            lookahead_h=float(s["lookahead_h"]), post_lead_min=float(s["post_lead_min"]),
            s1400_min_mjy=float(cc["s1400_min_mjy"]),
            dec_half_width_deg=float(self.dec_half_width()),
            stable_min_s=float(self.cfg["pointing"]["stable_min_s"]),
            ring={k: v for k, v in self.ring_status().items()},
            n_catalog=None, transits=[])
        if dec is None:
            return snap
        tps = self.upcoming(float(dec), now)
        snap["n_catalog"] = len(self.catalog(float(dec)))
        lead_d = float(s["post_lead_min"]) / 1440.0
        for tp in sorted(tps, key=lambda t: t.mjd_start):
            p = tp.psr
            snap["transits"].append(dict(
                psr=p.jname, psr_name=p.name, job_tag=tp.job_tag,
                mjd_transit=tp.mjd_transit, mjd_start=tp.mjd_start, mjd_stop=tp.mjd_stop,
                mjd_post=tp.mjd_start - lead_d,
                utc_transit=_sch.utc_iso(tp.mjd_transit), utc_start=_sch.utc_iso(tp.mjd_start),
                utc_stop=_sch.utc_iso(tp.mjd_stop), duration_s=round(tp.duration_s, 1),
                dm=_finite(p.dm), p0_s=_finite(p.p0_s), s1400_mjy=_finite(p.s1400_mjy),
                w50_ms=_finite(p.w50_ms), binary=bool(p.binary), low_dm=bool(tp.low_dm),
                coarse_d=int(tp.coarse_d), fine_dm=_finite(tp.fine_dm),
                gain_peak=_finite(tp.gain_peak), min_sep_deg=_finite(tp.min_sep_deg),
                snr_expected=_finite(tp.snr_expected),
                kind=str(tp.kind), segments=[[float(a), float(b), str(c)] for a, b, c in tp.segments],
                snr_by_src={k: _finite(v) for k, v in tp.snr_by_src.items()},
                w_model_ms=_finite(tp.w_model_ms), snr_expected_w50=_finite(tp.snr_expected_w50),
                main_window=([float(tp.main_window[0]), float(tp.main_window[1])]
                             if tp.main_window is not None else None),
                snr_wings=_finite(tp.snr_wings)))
        return snap

    def write_plan(self, check: _sch.PointingCheck, stable: Optional[float], now: float) -> None:
        """Atomically (re)write :meth:`plan_path` for the dashboard. Never raises."""
        if self.dry_run:
            return
        try:
            snap = self.plan_snapshot(check, stable, now)
            path = self.plan_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(snap, indent=1))
            os.replace(tmp, path)
        except Exception as exc:                                   # noqa: BLE001
            if now - self._plan_err_t > 600.0:
                self._plan_err_t = now
                LOG.warning("plan snapshot not written: %r", exc)

    # ------------------------------------------------------------------ main step
    def step(self) -> Dict[str, Any]:
        now = self.now()
        info: Dict[str, Any] = {"t": now, "posted": [], "cancelled": [], "finalised": []}
        check = self.read_pointing(now)
        stable = self.monitor.update(check, now)
        info.update(pointing_ok=check.ok, pointing_known=check.known, dec=check.dec_deg,
                    stable_dec=stable, reasons=check.reasons)
        self.write_plan(check, stable, now)
        if self.db is None:
            return info
        self._cancel_if_needed(check, now, info)
        if stable is not None:
            self._plan_and_post(stable, now, info)
        self._watch(now, info)
        self._cleanup_cancelled(now)
        if now - self._last_retention > float(self.cfg["products"]["retention_every_s"]):
            self._last_retention = now
            try:
                self.retention(now)
            except Exception:                                      # noqa: BLE001
                LOG.exception("retention failed")
        return info

    def _active_jobs(self, now: float) -> List[Dict[str, Any]]:
        """Posted jobs whose window has not ended (cancellable)."""
        out = []
        now_mjd = _sch.unix_to_mjd(now)
        for row in self.db.transits(states=ACTIVE_STATES):
            job = self.db.get_job(row["job_id"])
            if job is None or job.get("mjd_stop") is None:
                continue
            if job["mjd_stop"] > now_mjd:
                out.append(dict(row, _job=job))
        return out

    def _cancel_if_needed(self, check: _sch.PointingCheck, now: float, info: Dict) -> None:
        pc = self.cfg["pointing"]
        unstable = self.monitor.unstable_for(now) >= float(pc["unstable_grace_s"])
        for row in self._active_jobs(now):
            why = None
            if unstable:
                why = "pointing changed (unstable: " + "; ".join(check.reasons)[:200] + ")"
            elif check.ok and check.dec_deg is not None and row.get("dec_pointing") is not None \
                    and abs(check.dec_deg - float(row["dec_pointing"])) > float(pc["replan_dec_deg"]):
                why = f"pointing changed (dec {row['dec_pointing']:.3f} -> {check.dec_deg:.3f})"
            if why:
                self.cancel(row["job_id"], why, now)
                info["cancelled"].append(row["job_id"])

    def cancel(self, job_id: str, why: str, now: float) -> None:
        row = self.db.get_transit(job_id) or {}
        started = row.get("state") == "recording"
        job = self.db.get_job(job_id) or {}
        if job.get("mjd_start") is not None and _sch.unix_to_mjd(now) >= job["mjd_start"]:
            started = True
        LOG.warning("cancel %s (%s): %s", job_id, "recording" if started else "not started", why)
        if not self.dry_run:
            ok = self.etcd.delete(self._cmd_key(job_id))
            self.db.upsert_job(job_id, key_deleted=int(ok), cleanup_pending=int(started))
        self.db.upsert_transit(job_id, state="cancelled", notes=why)

    def _plan_and_post(self, dec: float, now: float, info: Dict) -> None:
        s = self.cfg["schedule"]
        now_mjd = _sch.unix_to_mjd(now)
        lead = float(s["post_lead_min"]) * 60.0
        for tp in self.upcoming(dec, now):
            if (tp.mjd_start - now_mjd) * 86400.0 > lead:
                continue
            if self.db.find_transit(tp.psr.jname, tp.mjd_transit) is not None:
                continue
            if now_mjd > tp.mjd_start:                           # window in progress: start now
                tp = _sch.plan_transit(tp.psr, dec, now_mjd, transit_mjd=tp.mjd_transit,
                                       clip_start_mjd=now_mjd + 5.0 / 86400.0, **self._plan_kw())
                if tp is None:
                    continue
            self.post(tp, now, info)

    def post(self, tp: _sch.TransitPlan, now: float, info: Optional[Dict] = None) -> Optional[str]:
        job_id = self._unique_job_id(tp.job_tag)
        spec = _sch.job_spec(tp, job_id, created_unix=now)
        _sch.validate_job_spec(spec)
        if self.dry_run:
            LOG.info("dry-run: would post %s (%s, %s) window %s..%s coarse_d=%d S/N_exp=%.1f",
                     job_id, tp.psr.name, tp.kind, _sch.utc_iso(tp.mjd_start),
                     _sch.utc_iso(tp.mjd_stop), tp.coarse_d, tp.snr_expected)
            if info is not None:
                info["posted"].append(job_id)
            return job_id
        if not self.etcd.put(self._cmd_key(job_id), spec):
            return None
        p = tp.psr
        self.db.upsert_job(job_id, psr=p.jname, psr_name=p.name, mjd_transit=tp.mjd_transit,
                           mjd_start=tp.mjd_start, mjd_stop=tp.mjd_stop,
                           dec_pointing=tp.dec_pointing, spec_json=spec, posted_unix=now,
                           product_dir=str(self.product_dir(job_id, tp.mjd_transit)))
        self.db.upsert_transit(
            job_id, psr=p.jname, mjd_transit=tp.mjd_transit, utc=_sch.utc_iso(tp.mjd_transit),
            dec_pointing=tp.dec_pointing, dm_cat=p.dm, p0_cat=p.p0_s, s1400_mjy=p.s1400_mjy,
            w50_ms=p.w50_ms, binary=int(bool(p.binary)), low_dm=int(tp.low_dm), state="scheduled",
            snr_expected=tp.snr_expected, tobs_s=tp.duration_s,
            notes=(self._kind_note(tp)
                   + f"{p.name}; window {_sch.utc_iso(tp.mjd_start)}..{_sch.utc_iso(tp.mjd_stop)}; "
                   f"coarse_d {tp.coarse_d} fine {tp.fine_global} (DM {tp.fine_dm:.2f})"
                   + ("; low DM: below the search's fine-DM floor" if tp.low_dm else "")))
        LOG.info("posted %s (%s, %s) window %s..%s coarse_d=%d S/N_exp=%.1f", job_id, p.name,
                 tp.kind, _sch.utc_iso(tp.mjd_start), _sch.utc_iso(tp.mjd_stop), tp.coarse_d,
                 tp.snr_expected)
        if info is not None:
            info["posted"].append(job_id)
        return job_id

    @staticmethod
    def _kind_note(tp: _sch.TransitPlan) -> str:
        """``"RING job (fan-beam tap): ring 840 s; "`` / ``"MIXED job: box 300 s + ring
        420 s; "`` (the DB has no kind column: the dashboard shows notes); "" for box."""
        if tp.kind == "box":
            return ""
        if tp.main_window is not None:
            a, b = tp.main_window
            main_s = (float(b) - float(a)) * 86400.0
            wing_s = tp.duration_s - main_s
            exp = ", ".join(f"{k} {v:.1f}" for k, v in tp.snr_by_src.items())
            return (f"WINGS job (box window + ring wings, folded apart): main {main_s:.0f} s "
                    f"(S/N_exp {exp}); wings {wing_s:.0f} s (S/N_exp {float(tp.snr_wings or 0):.1f}); ")
        dur: Dict[str, float] = {}
        for a, b, src in tp.segments:
            dur[src] = dur.get(src, 0.0) + (float(b) - float(a)) * 86400.0
        parts = " + ".join(f"{k} {v:.0f} s" for k, v in dur.items())
        exp = ", ".join(f"{k} {v:.1f}" for k, v in tp.snr_by_src.items())
        return (f"{tp.kind.upper()} job ({'fan-beam tap' if tp.kind == 'ring' else 'box + fan-beam taps'}"
                f"): {parts}; S/N_exp {exp}; ")

    def _watch(self, now: float, info: Dict) -> None:
        c = self.cfg["collect"]
        now_mjd = _sch.unix_to_mjd(now)
        for row in self.db.transits(states=ACTIVE_STATES):
            jid = row["job_id"]
            job = self.db.get_job(jid)
            if job is None or job.get("mjd_stop") is None:
                continue
            with self._qlock:
                if jid in self._queued:
                    continue
            st = self._statuses(jid)
            if st is None:
                continue
            if st:
                self.db.upsert_job(jid, last_status_json=st)
            states = {v.get("state") for v in st.values()}
            if "recording" in states and row["state"] == "scheduled":
                self.db.upsert_transit(jid, state="recording")
            after = (now_mjd - job["mjd_stop"]) * 86400.0
            if after < float(c["grace_s"]):
                continue
            done = [(k, v) for k, v in st.items() if v.get("state") == "done"]
            if done:
                k, v = max(done, key=lambda kv: int(kv[1].get("n_samples", 0) or 0))
                host = node_ssh_host(v.get("host", ""), k, c["ssh_domain"])
                self.db.upsert_job(jid, host=host, node_path=v.get("path"))
                self.enqueue(jid)
                continue
            # no half finished the window: fold a dropped half's partial data rather
            # than delete it (2026-12-04: 832,896 samples of B1933+16, the transit
            # peak included, were removed after a drop)
            timed_out = after >= float(c["done_timeout_min"]) * 60.0
            part = self._partial_half(st)
            if part is not None and ("recording" not in states or timed_out):
                k, v, secs = part
                host = node_ssh_host(v.get("host", ""), k, c["ssh_domain"])
                self.db.upsert_job(jid, host=host, node_path=v.get("path"))
                notes = str(row.get("notes") or "")
                if not notes.startswith("PARTIAL"):
                    notes = (f"PARTIAL {secs:.0f} s: {k} {v.get('state')} "
                             f"({v.get('error', '')}); {notes}")[:500]
                    self.db.upsert_transit(jid, notes=notes)
                LOG.warning("%s: no half finished; folding %.0f s of partial data from %s (%s: %s)",
                            jid, secs, k, v.get("state"), v.get("error", ""))
                self.enqueue(jid)
                continue
            all_bad = bool(states) and states <= {"failed", "dropped", "cancelled"}
            if not timed_out and not all_bad:
                continue
            # timed out, or every half reported failed / dropped
            if states & {"failed", "dropped", "cancelled"}:
                errs = "; ".join(f"{k}:{v.get('state')}:{v.get('error', '')}" for k, v in st.items())
                state, note = "failed", f"tap: {errs}"[:500]
            elif "recording" in states:
                state, note = "missing", "tap never reported done (timeout)"
            else:
                state, note = "missing", "no tap status (no half recorded the job)"
            LOG.warning("%s -> %s: %s", jid, state, note)
            if not self.dry_run:
                self.etcd.delete(self._cmd_key(jid))
                self.db.upsert_job(jid, key_deleted=1, cleanup_pending=1)
            self.db.upsert_transit(jid, state=state, notes=note)
            info["finalised"].append(jid)

    def _partial_half(self, st: Mapping[str, dict]) -> Optional[Tuple[str, dict, float]]:
        """The half with the longest usable partial recording: a ``dropped`` job (or one
        ``failed`` because its search half stopped) whose closed beam.fil covers at
        least ``collect.min_partial_s``. Other failures (start / write errors) and
        cancelled jobs (pointing changed) are never folded."""
        min_s = float(self.cfg["collect"].get("min_partial_s", 60.0))
        best = None
        for k, v in st.items():
            state, err = v.get("state"), str(v.get("error") or "")
            if not (state == "dropped" or (state == "failed" and err.startswith("search half stopped"))):
                continue
            if int(v.get("n_samples") or 0) <= 0:
                continue
            secs = (float(v.get("mjd_last") or 0.0) - float(v.get("mjd_first") or 0.0)) * 86400.0
            if secs >= min_s and (best is None or secs > best[2]):
                best = (k, v, secs)
        return best

    def _cleanup_cancelled(self, now: float) -> None:
        """Remove node directories of cancelled / failed jobs once the tap closed them."""
        c = self.cfg["collect"]
        for job in self.db.jobs():
            if not job.get("cleanup_pending") or job.get("node_cleaned"):
                continue
            st = self._statuses(job["job_id"])
            if st is None:
                continue
            waited = now - float(job.get("updated_unix") or now)
            if any(v.get("state") == "recording" for v in st.values()) \
                    and waited < float(c["cleanup_wait_s"]):
                continue
            ok_all = True
            for k, v in st.items():
                host = node_ssh_host(v.get("host", ""), k, c["ssh_domain"])
                path = v.get("path") or ""
                if host is None or not _safe_node_path(path, job["job_id"], c["node_root"]):
                    continue
                if self.dry_run:
                    continue
                ok, msg = self.node.remove(host, path)
                ok_all &= ok
                if not ok:
                    LOG.warning("cleanup %s:%s failed: %s", host, path, msg)
            if ok_all and not self.dry_run:
                self.db.upsert_job(job["job_id"], node_cleaned=1, cleanup_pending=0)

    # ------------------------------------------------------------------ collection
    def enqueue(self, job_id: str) -> None:
        with self._qlock:
            if job_id in self._queued:
                return
            self._queued.add(job_id)
        self._q.put(job_id)

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                jid = self._q.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                self.collect_and_fold(jid)
            except Exception:                                      # noqa: BLE001
                LOG.exception("collect/fold %s crashed", jid)
            finally:
                with self._qlock:
                    self._queued.discard(jid)

    def collect_and_fold(self, job_id: str) -> None:
        c = self.cfg["collect"]
        job = self.db.get_job(job_id)
        row = self.db.get_transit(job_id)
        if job is None or row is None:
            return
        dest = Path(job.get("product_dir") or self.product_dir(job_id, row["mjd_transit"]))
        host, path = job.get("host"), job.get("node_path") or ""
        if not (dest / "DONE").exists():
            if not host or not _safe_node_path(path, job_id, c["node_root"]):
                self.db.upsert_transit(job_id, state="failed", notes=f"bad node host/path {host}:{path}")
                return
            ok, msg = self.node.pull(host, path, dest, float(c["rsync_timeout_s"]))
            attempts = int(job.get("attempts") or 0) + 1
            self.db.upsert_job(job_id, attempts=attempts)
            if not ok:
                LOG.warning("pull %s from %s failed (%d): %s", job_id, host, attempts, msg)
                if attempts >= int(c["max_attempts"]):
                    self.db.upsert_transit(job_id, state="failed", notes=f"pull failed: {msg}"[:500])
                    self.etcd.delete(self._cmd_key(job_id))
                    self.db.upsert_job(job_id, key_deleted=1)
                return                                             # retried next loop
            self.db.upsert_transit(job_id, state="collected", fil_path=str(dest / "beam.fil"))
            # verified pull: remove the job key and only this job's node directory
            self.etcd.delete(self._cmd_key(job_id))
            okr, msgr = self.node.remove(host, path)
            self.db.upsert_job(job_id, key_deleted=1, node_cleaned=int(okr))
            if not okr:
                LOG.warning("node cleanup %s:%s failed: %s", host, path, msgr)
        else:
            self.db.upsert_transit(job_id, state="collected", fil_path=str(dest / "beam.fil"))
        self.fold_product(dest, job_id=job_id)

    def fold_product(self, dest: Path, *, job_id: Optional[str] = None) -> Dict[str, Any]:
        """Fold ``dest/beam.fil`` (writes psr.par if missing), plot, update the DB."""
        from dsart.x2.psr import fold as _fold
        dest = Path(dest)
        bj = {}
        if (dest / "beam.json").exists():
            try:
                bj = json.loads((dest / "beam.json").read_text())
            except Exception:                                      # noqa: BLE001
                bj = {}
        jobj = bj.get("job") if isinstance(bj.get("job"), dict) else bj
        job_id = job_id or jobj.get("job_id") or dest.name
        row = (self.db.get_transit(job_id) if self.db is not None else None) or {}
        job = (self.db.get_job(job_id) if self.db is not None else None) or {}
        spec = job.get("spec") or {}
        psr_j = row.get("psr") or jobj.get("psr") or job_id.rsplit("_", 1)[0]
        psr_name = job.get("psr_name") or jobj.get("psr_name") or psr_j
        par = dest / "psr.par"
        if not par.exists():
            txt = (self._par_fn or (lambda n: _cat.par_text(n, psrcat=self.cfg["catalog"]["psrcat"])))(psr_name)
            par.write_text(txt)
        p = _cat.find(psr_name, psrcat=self.cfg["catalog"]["psrcat"]) if self._catalog_fn is None else None
        dm_cat = float(row.get("dm_cat") or jobj.get("dm") or (p.dm if p else 0.0))
        p0 = float(row.get("p0_cat") or jobj.get("p0") or (p.p0_s if p else 0.0))
        s14 = row.get("s1400_mjy") if row.get("s1400_mjy") is not None else (p.s1400_mjy if p else None)
        w50 = row.get("w50_ms") if row.get("w50_ms") is not None else (p.w50_ms if p else None)
        binary = row.get("binary") if row.get("binary") is not None else int(bool(p and p.binary))
        low_dm = row.get("low_dm")
        if low_dm is None:
            low_dm = int(dm_cat < float(np.min(self.plan.fine_dm)))
        mjd_tr = row.get("mjd_transit") or jobj.get("mjd_transit") or spec.get("mjd_transit")
        # box / ring segments in MJD (the posted spec; beam.json's copy for --fold)
        segs_mjd = spec.get("segments") or bj.get("job_segments") or None
        kind = str(spec.get("kind") or bj.get("kind") or jobj.get("kind")
                   or (_sch.kind_of(segs_mjd) if segs_mjd else "box"))
        meta = dict(psr=psr_j, psr_name=psr_name, job_id=job_id, mjd_transit=mjd_tr,
                    dm_cat=dm_cat, p0_cat=p0, s1400_mjy=s14, w50_ms=w50,
                    dec_pointing=row.get("dec_pointing") or jobj.get("dec_pointing"),
                    binary=bool(binary), low_dm=bool(low_dm),
                    coarse_d=jobj.get("coarse_d", spec.get("coarse_d")),
                    coarse_dm=bj.get("coarse_dm"), kind=kind, job_segments=segs_mjd,
                    ra_deg=p.ra_deg if p else None, dec_deg=p.dec_deg if p else None,
                    detect_snr_min=self.cfg["expected"].get("detect_snr_min"))
        # ring wings (schedule module doc): the main fold is the main window only, folded
        # exactly as a box job; the wings are folded apart below (_fold_wings)
        mw = spec.get("main_window") or jobj.get("main_window")
        main_window = None
        if isinstance(mw, (list, tuple)) and len(mw) == 2:
            main_window = [float(mw[0]), float(mw[1])]
            segs_main = _sch.clip_segments(segs_mjd, [main_window])
            meta.update(main_window=main_window, job_kind=kind, job_segments=segs_main,
                        kind=_sch.kind_of(segs_main) if segs_main else "box")
        # expected-S/N gain track: the job's track (sky gain), else beam.json positions
        # gain x gridding response: the primary-beam gain from the TRUE sky offset, the
        # EXACT image response of the active (format, owner kernel) at the IMAGE position
        # the tap used (gridkern K8; the key stays "gridding_taper" for the DB / plots)
        gtrack = None
        tr = spec.get("track")
        n_grid = int(self.cfg["schedule"]["n_grid"])
        kern, op, ksrc = self.active_kernel(bj)
        rdir = self.cfg["expected"].get("response_dir")

        def _resp(l_, m_, cell_, t_=None):
            if not segs_mjd or kind == "box" or t_ is None:
                s_, key_ = _exp.response_taper(l_, m_, owner_kernel=kern, opoint=op, cell_rad=cell_,
                                               n_grid=n_grid, directory=rdir)
                keys_ = {"box": key_}
            else:                      # box map in box segments, ring map in ring segments
                s_, keys_ = _exp.segment_response(l_, m_, _sch.src_per_time(segs_mjd, t_),
                                                  owner_kernel=kern, opoint=op, cell_rad=cell_,
                                                  n_grid=n_grid, directory=rdir)
            meta.update(response_map=keys_.get("box", keys_.get("ring")),
                        owner_kernel=kern or "nearest", opoint=op, owner_kernel_source=ksrc)
            if "ring" in keys_:
                meta["response_map_ring"] = keys_["ring"]
            return s_
        if tr:
            tra = np.asarray(tr, np.float64).reshape(-1, 3)
            g, dt_tr = _exp.track_gain_dt(tra)                     # image-frame fallback
            dec_pt = meta.get("dec_pointing")
            if p is not None and dec_pt is not None:
                try:
                    ls, ms = _sch._radec_to_c1_lm(p.ra_deg, p.dec_deg, tra[:, 0], float(dec_pt),
                                                  instrument=False, correct=False)
                    g = _exp.gain_from_lm(ls, ms)
                except Exception as exc:                           # noqa: BLE001
                    LOG.warning("%s: sky gain failed (%s); image-frame gain used", job_id, exc)
            tap = _resp(tra[:, 1], tra[:, 2], float(self.cfg["schedule"]["cell_rad"]), tra[:, 0])
            meta["gridding_taper"] = round(_exp.taper_factor(g, tap, dt_tr), 4)
            gtrack = np.column_stack([tra[:, 0], g * tap])
        elif bj.get("positions"):
            pos = np.asarray(bj["positions"], np.float64)
            cell = float(bj.get("cell_rad", self.cfg["schedule"]["cell_rad"]))
            half = n_grid // 2
            l = cell * (pos[:, 2] - half)
            m = cell * (pos[:, 1] - half)
            tap = _resp(l, m, cell, pos[:, 0])
            g = _exp.gain_from_lm(l, m)
            meta["gridding_taper"] = round(_exp.taper_factor(g, tap, 1.0), 4)
            gtrack = np.column_stack([pos[:, 0], g * tap])
        e = self.cfg["expected"]
        snr_fn = None
        if s14 is not None and p0 > 0:
            def snr_fn(gain, dt, valid, w_eff_ms=None, _s=float(s14), _p=p0, _w=w50):
                # w_eff_ms: the fold's effective width (RESULTS 9.11); None = catalogue W50
                return _exp.expected_snr(s1400_mjy=_s, p0_s=_p, w50_ms=w_eff_ms if w_eff_ms else _w,
                                         gain=gain, dt_s=dt, valid=valid, sefd_jy=float(e["sefd_jy"]),
                                         bandwidth_hz=float(e["bandwidth_hz"]), n_pol=int(e["n_pol"]))
        f = self.cfg["fold"]
        fold_kw = dict(
            dm=dm_cat, out_dir=dest, meta=meta,
            block_s=f["block_s"], sub_s=f["sub_s"], zap_z=f["zap_z"],
            clip_sigma=f["clip_sigma"], zerodm_sigma=f["zerodm_sigma"],
            extra_zap=f.get("extra_zap_chans") or (), phase_model=f["phase_model"],
            ra_deg=meta["ra_deg"], dec_deg=meta["dec_deg"], gain_track=gtrack,
            snr_expected_fn=snr_fn, python=f["python"], write_archive=bool(f["write_archive"]),
            segments=bj.get("segments"), width_snr_min=e.get("width_snr_min"), log=LOG)
        main_kw = dict(fold_kw, keep_mjd=[main_window]) if main_window else fold_kw
        try:
            res = (self._fold_fn or _fold.fold_file)(dest / "beam.fil", par, **main_kw)
        except Exception as exc:                                   # noqa: BLE001
            LOG.exception("fold %s failed", job_id)
            if self.db is not None:
                self.db.upsert_transit(job_id, state="failed", notes=f"fold error: {exc!r}"[:500])
            raise
        plot_path = None
        if f.get("plot", True):
            try:
                from dsart.x2.psr import plot as _plot
                plot_path = _plot.render(str(dest / "fold.npz"), str(dest / "plot.png"))
            except Exception as exc:                               # noqa: BLE001
                LOG.warning("plot %s failed: %s", job_id, exc)
            try:
                from dsart.x2.psr import plot as _plot
                _plot.render_ppdot_file(str(dest / "fold.npz"), str(dest / "ppdot.png"))
            except Exception as exc:                               # noqa: BLE001
                LOG.warning("P-Pdot plot %s failed: %s", job_id, exc)
        wing_note = ""
        if main_window:
            wings = self._fold_wings(dest, par, fold_kw, meta, main_window, segs_mjd, res, job_id)
            res["wings"] = wings
            try:                                   # the main result.json carries the summary
                rj = json.loads((dest / "result.json").read_text())
                rj["wings"] = wings
                (dest / "result.json").write_text(json.dumps(_fold._jsonable(rj), indent=1))
            except Exception as exc:                               # noqa: BLE001
                LOG.warning("%s: result.json wings summary not written: %s", job_id, exc)
            wing_note = self._wing_note(wings)
        nd_note = self._nd_note(res)
        if self.db is not None:
            if not row:                                    # product folded outside the scheduler
                self.db.upsert_transit(
                    job_id, psr=psr_j, mjd_transit=mjd_tr,
                    utc=_sch.utc_iso(mjd_tr) if mjd_tr else None, dec_pointing=meta["dec_pointing"],
                    dm_cat=dm_cat, p0_cat=p0, s1400_mjy=s14, w50_ms=w50, binary=int(bool(binary)),
                    low_dm=int(bool(low_dm)), notes="folded with --fold")
            self.db.upsert_transit(
                job_id, state="folded", snr=res.get("snr"), snr_expected=res.get("snr_expected"),
                efficiency=res.get("efficiency"), best_dm=res.get("best_dm"), best_p=res.get("best_p"),
                tobs_s=res.get("tobs_s"), valid_frac=res.get("valid_frac"),
                plot_path=plot_path, archive_path=res.get("archive"),
                fil_path=str(dest / "beam.fil"), result_path=str(dest / "result.json"))
            if wing_note or nd_note:
                cur = (self.db.get_transit(job_id) or {}).get("notes") or ""
                self.db.upsert_transit(job_id, notes=(nd_note + cur + wing_note)[:1000])
        LOG.info("folded %s: S/N %.1f (exp %s) DM %.2f P %.6f%s%s", job_id, res.get("snr", 0.0),
                 res.get("snr_expected"), res.get("best_dm", 0.0), res.get("best_p", 0.0),
                 f"; {nd_note.strip()}" if nd_note else "",
                 f"; {wing_note.strip()}" if wing_note else "")
        return res

    @staticmethod
    def _nd_note(res: Mapping[str, Any]) -> str:
        """The DB-notes line of a non-detection (fold.detection), '' otherwise."""
        if res.get("detected") is not False:
            return ""
        up = res.get("efficiency_upper")
        return (f"NOT DETECTED: S/N {float(res.get('snr', 0.0)):.1f} < "
                f"{float(res['detect_snr_min']):g}"
                + (f" (efficiency < {float(up):.2f})" if up is not None else "") + "; ")

    def _fold_wings(self, dest: Path, par: Path, fold_kw: Dict[str, Any], meta: Dict[str, Any],
                    main_window: List[float], segs_mjd, res: Dict[str, Any],
                    job_id: str) -> Dict[str, Any]:
        """Fold a wings job's ring wings (everything outside ``main_window``) apart into
        ``dest/wings/`` with the main fold's effective width, and summarise: the wing
        S/N, expected S/N, efficiency, their equal-weight versions, and ``ring_over_box``
        = wing / main equal-weight efficiency (the ring response against its model,
        relative to the box, on one transit). Never raises."""
        from dsart.x2.psr import fold as _fold
        wdir = dest / "wings"
        outside = [[None, main_window[0]], [main_window[1], None]]
        wmeta = {k: v for k, v in meta.items() if k not in ("main_window", "job_kind")}
        wmeta.update(kind="ring", wing_of=job_id, job_segments=_sch.clip_segments(segs_mjd, outside))
        kw = dict(fold_kw, out_dir=wdir, meta=wmeta, write_archive=False, keep_mjd=outside,
                  fixed_w_eff_ms=res.get("w_eff_ms"))
        try:
            rw = (self._fold_fn or _fold.fold_file)(dest / "beam.fil", par, **kw)
        except Exception as exc:                                   # noqa: BLE001
            LOG.warning("wing fold %s failed: %s", job_id, exc)
            return dict(error=str(exc)[:300])
        plot = None
        if self.cfg["fold"].get("plot", True):
            try:
                from dsart.x2.psr import plot as _plot
                plot = _plot.render(str(wdir / "fold.npz"), str(wdir / "plot.png"))
            except Exception as exc:                               # noqa: BLE001
                LOG.warning("wing plot %s failed: %s", job_id, exc)
        ring = (rw.get("sources") or {}).get("ring") or {}
        e_w, e_m = rw.get("efficiency_eqw"), res.get("efficiency_eqw")
        # a non-detection (fold.detection) on either side: no ratio; with the main window
        # detected and the wings not, ring/box is an upper limit
        det_w, det_m = rw.get("detected"), res.get("detected")
        rob = rob_up = None
        if det_m is not False and e_m:
            if det_w is False:
                up = rw.get("efficiency_eqw_upper")
                rob_up = float(up) / float(e_m) if up is not None else None
            elif e_w:
                rob = float(e_w) / float(e_m)
        return dict(snr=rw.get("snr"), snr_expected=rw.get("snr_expected"),
                    efficiency=rw.get("efficiency"), snr_expected_eqw=rw.get("snr_expected_eqw"),
                    efficiency_eqw=e_w, main_efficiency_eqw=e_m,
                    ring_over_box=rob, ring_over_box_upper=rob_up,
                    detected=det_w, detect_snr_min=rw.get("detect_snr_min"),
                    efficiency_eqw_upper=rw.get("efficiency_eqw_upper"),
                    main_detected=det_m,
                    duration_s=ring.get("duration_s"), valid_frac=rw.get("valid_frac"),
                    w_eff_ms=rw.get("w_eff_ms"), best_dm=rw.get("best_dm"),
                    result=str(wdir / "result.json"), plot=plot)

    @staticmethod
    def _wing_note(w: Mapping[str, Any]) -> str:
        """The DB-notes line for a wing fold (the dashboard shows notes)."""
        if w.get("error"):
            return f"WINGS: fold failed ({w['error'][:120]}); "

        def f(v, spec):
            return format(float(v), spec) if v is not None and math.isfinite(float(v)) else "-"
        if w.get("detected") is False:
            return (f"WINGS: ring NOT DETECTED, S/N {f(w.get('snr'), '.1f')} < "
                    f"{f(w.get('detect_snr_min'), 'g')} vs exp {f(w.get('snr_expected_eqw'), '.1f')} "
                    f"(eff < {f(w.get('efficiency_eqw_upper'), '.2f')}; box eff "
                    f"{f(w.get('main_efficiency_eqw'), '.2f')}; ring/box < "
                    f"{f(w.get('ring_over_box_upper'), '.2f')}) over {f(w.get('duration_s'), '.0f')} s; ")
        return (f"WINGS: ring S/N {f(w.get('snr'), '.1f')} vs exp {f(w.get('snr_expected_eqw'), '.1f')} "
                f"(eff {f(w.get('efficiency_eqw'), '.2f')}; box eff {f(w.get('main_efficiency_eqw'), '.2f')}; "
                f"ring/box {f(w.get('ring_over_box'), '.2f')}) over {f(w.get('duration_s'), '.0f')} s; ")

    def resume(self) -> None:
        """Restart safety: re-fold products that were collected but not folded."""
        if self.db is None:
            return
        for row in self.db.transits(states=("collected",)):
            self.enqueue(row["job_id"])

    # ------------------------------------------------------------------ retention
    def retention(self, now: float) -> int:
        root = Path(self.cfg["products"]["root"])
        cutoff = now - float(self.cfg["products"]["fil_retention_days"]) * 86400.0
        n = 0
        if not root.exists():
            return 0
        for fil in root.glob("[0-9]" * 8 + "/*/beam.fil"):
            try:
                if fil.stat().st_mtime < cutoff:
                    if not self.dry_run:
                        fil.unlink()
                    n += 1
            except OSError:
                continue
        if n:
            LOG.info("retention: removed %d beam.fil older than %.0f d", n,
                     self.cfg["products"]["fil_retention_days"])
        return n

    # ------------------------------------------------------------------ run
    def interval(self) -> float:
        lp = self.cfg["loop"]
        busy = self.db is not None and bool(self.db.transits(states=ACTIVE_STATES))
        return float(lp["active_s"] if busy else lp["idle_s"])

    def run(self) -> None:
        self.resume()
        while not self._stop.is_set():
            try:
                info = self.step()
                if info["posted"] or info["cancelled"] or info["finalised"]:
                    LOG.info("step: %s", {k: info[k] for k in ("posted", "cancelled", "finalised")})
                if info.get("stable_dec") is None:
                    LOG.info("pointing not stable: dec=%s reasons=%s", info.get("dec"), info.get("reasons"))
            except Exception:                                      # noqa: BLE001
                LOG.exception("step failed")
            self._stop.wait(self.interval())

    def stop(self) -> None:
        self._stop.set()


# =============================================================================== CLI
def dry_run_report(svc: PsrFoldService, *, dec_override: Optional[float] = None) -> str:
    now = svc.now()
    lines = []
    if dec_override is not None:
        dec = float(dec_override)
        lines.append(f"dec (override) {dec:.4f}")
    else:
        chk = svc.read_pointing(now)
        dec = chk.dec_deg
        lines.append(f"pointing: dec={chk.dec_deg} dish-dec={chk.dec_el_deg} n_fresh={chk.n_fresh} "
                     f"ok={chk.ok} reasons={chk.reasons}")
        if dec is None:
            return "\n".join(lines + ["no pointing dec; nothing to plan"])
    tps = svc.upcoming(dec, now)
    lh = svc.cfg["schedule"]["lookahead_h"]
    lines.append(f"now {_sch.utc_iso(_sch.unix_to_mjd(now))} UTC; {len(svc.catalog(dec))} catalogue "
                 f"pulsars within +-{svc.cfg['catalog']['dec_half_width_deg']} deg; "
                 f"{len(tps)} transits in the next {lh} h")
    hdr = (f"{'psr':<11} {'jname':<11} {'transit UTC':<19} {'window UTC':<19} {'dur_s':>5} "
           f"{'DM':>7} {'P0_s':>9} {'S1400':>6} {'d':>3} {'fine':>4} {'fineDM':>7} {'lowDM':>5} "
           f"{'g_pk':>5} {'S/N_exp':>8} {'npt':>4} job_id")
    lines.append(hdr)
    for tp in tps:
        p = tp.psr
        jid = tp.job_tag
        lines.append(f"{p.name:<11} {p.jname:<11} {_sch.utc_iso(tp.mjd_transit):<19} "
                     f"{_sch.utc_iso(tp.mjd_start)[11:]}-{_sch.utc_iso(tp.mjd_stop)[11:]:<10} "
                     f"{tp.duration_s:5.0f} {p.dm:7.2f} {p.p0_s:9.6f} {p.s1400_mjy:6.2f} "
                     f"{tp.coarse_d:3d} {tp.fine_global:4d} {tp.fine_dm:7.2f} {str(tp.low_dm):>5} "
                     f"{tp.gain_peak:5.2f} {tp.snr_expected:8.1f} {len(tp.track):4d} {jid}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--once", action="store_true", help="one step, then exit")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; never post")
    ap.add_argument("--dec", type=float, default=None, help="dry-run: override the pointing dec")
    ap.add_argument("--fold", default=None, metavar="PRODUCT_DIR", help="re-fold an existing beam.fil")
    ap.add_argument("--no-db", action="store_true", help="--fold without touching the DB")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("dsautils", "dsaStore", "etcd3", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = load_config(a.config)

    if a.fold:
        db = None if a.no_db else PsrDb(cfg["products"]["db"])
        svc = PsrFoldService(cfg, etcd=None, db=db, start_worker=False)
        res = svc.fold_product(Path(a.fold))
        print(json.dumps({k: res.get(k) for k in ("psr", "job_id", "kind", "snr", "snr_expected",
                                                  "efficiency", "snr_expected_w50", "efficiency_w50",
                                                  "w_eff_ms", "width_source", "w_model_ms",
                                                  "w_meas_ms", "sources", "best_dm", "best_p",
                                                  "nbin", "nsub", "n_zapped", "phase_model",
                                                  "archive")}, indent=1, default=str))
        return 0

    etcd = None
    try:
        etcd = EtcdIO()
    except Exception as exc:                                       # noqa: BLE001
        if not (a.dry_run and a.dec is not None):
            LOG.error("etcd unavailable: %s", exc)
            return 2
    if a.dry_run:
        svc = PsrFoldService(cfg, etcd=etcd, db=None, dry_run=True, start_worker=False)
        print(dry_run_report(svc, dec_override=a.dec))
        if etcd is not None and a.dec is None:
            # one real step against live etcd with a throw-away in-memory DB: what the
            # service would post right now (nothing is written to etcd in dry-run)
            svc.db = PsrDb(":memory:")
            info = svc.step()
            print(f"pointing stable dec: {info.get('stable_dec')} (reasons: {info.get('reasons')}); "
                  f"would post now: {info['posted']}")
        return 0

    db = PsrDb(cfg["products"]["db"])
    svc = PsrFoldService(cfg, etcd=etcd, db=db)
    if a.once:
        info = svc.step()
        print(json.dumps({k: v for k, v in info.items()}, default=str, indent=1))
        # let the collector finish what it was given
        while svc._queued:
            time.sleep(1.0)
        svc.stop()
        return 0

    def _sig(*_):
        LOG.info("signal: stopping")
        svc.stop()
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    LOG.info("psrfold service started (db %s, products %s)", cfg["products"]["db"],
             cfg["products"]["root"])
    svc.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
