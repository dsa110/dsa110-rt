"""Control-tab helpers for the elevation calibration (``dsart_elcal`` service).

The service owns everything; the dashboard only writes ``/cmd/elcal`` and
reads ``/mon/elcal`` plus the run directories under
``/dataz/dsa110/operations/elevation_cal``.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE = Path("/dataz/dsa110/operations/elevation_cal")
CMD_KEY = "/cmd/elcal"
MON_KEY = "/mon/elcal"
FILES = {"summary.png": "image/png", "transits.png": "image/png", "offsets.csv": "text/csv",
         "summary.json": "application/json", "run.json": "application/json"}
CONFIRM = {"schedule": "elcal", "schedule_reset": "reset", "cancel": "cancel",
           "apply_held": "apply", "restore": "restore"}

_cand_cache: Dict[str, Any] = {"t": 0.0, "dec": None, "rows": []}


def _iso(mjd: float) -> str:
    from astropy.time import Time
    return Time(mjd, format="mjd").isot[:19]


def candidates(pt_dec: Optional[float], n: int = 4) -> List[Dict[str, Any]]:
    """Upcoming suitable calibrator transits (cached 5 min)."""
    if pt_dec is None:
        return []
    now = time.time()
    if _cand_cache["dec"] == round(pt_dec, 3) and now - _cand_cache["t"] < 300:
        return _cand_cache["rows"]
    from astropy.time import Time
    from dsart.elevation_cal import calibrators
    rows = [{"name": c.name, "flux_jy": c.flux_jy, "code": c.code,
             "transit_utc": _iso(c.transit_mjd), "transit_el": round(c.transit_el_deg, 3),
             "minutes_away": round((c.transit_mjd - Time.now().mjd) * 1440.0, 1)}
            for c in calibrators.upcoming(pt_dec, Time.now().mjd, min_lead_s=0.0)[:n]]
    _cand_cache.update(t=now, dec=round(pt_dec, 3), rows=rows)
    return rows


def history(n: int = 12) -> List[Dict[str, Any]]:
    p = BASE / "history.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines()[-n:]:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        res = r.get("result") or {}
        rows.append({"run_id": r.get("run_id"), "state": r.get("state"), "applied": r.get("applied"),
                     "message": r.get("message"), "finished_unix": r.get("finished_unix"),
                     "source": (r.get("plan") or {}).get("source"),
                     "mode": (r.get("plan") or {}).get("mode"),
                     "refs": (r.get("plan") or {}).get("refs"),
                     "direction": (r.get("plan") or {}).get("direction"),
                     "n_ok": res.get("n_measured_ok"), "n_failed": res.get("n_failed"),
                     "median": res.get("delta_median"), "spread": res.get("delta_mad_std"),
                     "has_results": (BASE / "runs" / str(r.get("run_id")) / "summary.json").exists()})
    return rows[::-1]


def _clean(x):
    """Browser-safe JSON: NaN/inf -> None (Python's json writes NaN, which
    JSON.parse rejects - a dry run's NaN statistics froze the panel at
    '... loading', 2026-12-03)."""
    import math
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def status(store) -> Dict[str, Any]:
    mon = store.get_dict(MON_KEY) or {}
    pt = store.get_dict("/mon/array/dec") or {}
    pt_dec = pt.get("dec_deg")
    try:
        cands = candidates(float(pt_dec)) if pt_dec is not None else []
        cand_err = ""
    except Exception as exc:                                       # noqa: BLE001
        cands, cand_err = [], repr(exc)
    age = time.time() - float(mon.get("heartbeat_unix", mon.get("updated_unix", 0)) or 0)
    return _clean({"mon": mon, "service_alive": age < 60, "mon_age_s": round(age),
                   "pointing_dec": pt_dec, "candidates": cands, "candidates_error": cand_err,
                   "history": history()})


def command(store, action: str, *, actor: str, mode: str = "combine", source: str = "",
            dry_run: bool = False, run_id: str = "") -> Dict[str, Any]:
    cmd: Dict[str, Any] = {"id": uuid.uuid4().hex, "actor": actor, "ts": time.time()}
    if action == "schedule":
        cmd.update(cmd="schedule", mode=mode, source=source or None, dry_run=bool(dry_run))
    elif action in ("cancel",):
        cmd.update(cmd="cancel")
    elif action in ("apply_held", "restore"):
        if not (BASE / "runs" / run_id / "run.json").exists():
            raise ValueError(f"no run {run_id!r}")
        cmd.update(cmd=action, run_id=run_id)
    else:
        raise ValueError(f"unknown action {action!r}")
    store.put_dict(CMD_KEY, cmd)
    return cmd


def run_view(run_id: str) -> Dict[str, Any]:
    d = BASE / "runs" / run_id
    if not d.is_dir() or "/" in run_id or run_id.startswith("."):
        raise FileNotFoundError(run_id)
    out: Dict[str, Any] = {"run_id": run_id, "dir": str(d)}
    for name in ("run.json", "summary.json"):
        p = d / name
        if p.exists():
            try:
                out[name.split(".")[0]] = json.loads(p.read_text())
            except ValueError:
                out[name.split(".")[0]] = None
    out["images"] = [n for n in ("summary.png", "transits.png") if (d / n).exists()]
    return _clean(out)
