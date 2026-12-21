"""dsa_monitor: HI zoom on/off switch + latest-spectrum reader.

The HI zoom is a correlator data product on ONE sub-band (sb06, corr
node cn 10 = lxd110h10): ``corr_slow`` re-channelises the 32 coarse
channels around the HI line (local channels 248..279, about -101..+105
km/s topocentric) into 1024 fine bins and spools XX+YY visibilities,
which a writer turns into HDF5 and a puller on h23 copies to
``/dataz/dsa110/hizoom/<date>/``. The binding interface is
``scratch/hizoom/IMPLEMENTATION_SPEC.md`` (2026-12-21).

This module is the dashboard's whole share of it:

1. ``/cnf/hizoom`` — the switch. ``corr_slow`` on cn 10 polls it every
   ~10 s and starts or stops the zoom without a restart. Schema::

       {"mode": "enabled" | "disabled", "updated_utc": str,
        "updated_by": "dashboard" | "operator", "note": str}

   A missing key, or anything unparseable, means DISABLED. The reader
   here is strict in the same way: only ``mode == "enabled"`` counts as
   on, so the page can never show ON while ``corr_slow`` reads OFF.

2. ``latest_spectrum.json`` — written by the h23 puller from the last
   integration of the newest file: per-input autocorrelations (96 ants x
   XX/YY, dead inputs dropped), quantisation floor subtracted, PFB
   response corrected, each input divided by the median of its outer 64
   fine channels on each side, then the median and the 10/25/75/90th
   percentiles across inputs, with topocentric and LSRK radio velocity
   axes. The values are therefore a RATIO to the baseline (1.0 = no
   line); the page plots ``100 * (ratio - 1)``, "% above baseline". A
   ``units`` field in the file, if present, overrides that assumption
   (see :func:`_to_percent`).

stdlib + numpy only at import time.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import math
import os
import socket
import threading
import time
from typing import Any, Optional

import numpy as np

LOG = logging.getLogger("dsa_monitor.hizoom_panel")


# ---------------------------------------------------------------------------
# Constants. The key and the h23 directory are pinned copies of
# dsart.hizoom.constants (ETCD_KEY, H23_DATA_DIR); the dashboard env does
# not always have dsart on its path. tests/test_hizoom_dashboard.py
# checks them against that module whenever it is importable.
# ---------------------------------------------------------------------------

#: etcd switch polled by corr_slow on cn 10.
HIZOOM_KEY: str = "/cnf/hizoom"

#: Per-toggle audit rows, ``<prefix><unix_ms>``. Under
#: ``/mon/audit/control/`` so the Control tab's recent-audit panel lists
#: them alongside every other verb.
HIZOOM_AUDIT_PREFIX: str = "/mon/audit/control/hizoom/"

MODE_ENABLED: str = "enabled"
MODE_DISABLED: str = "disabled"

#: ``updated_by`` written by this dashboard (the spec's other value is
#: ``"operator"``, for hand edits).
UPDATED_BY: str = "dashboard"

#: Longest operator note accepted (same cap as the other toggles).
MAX_NOTE_LEN: int = 240

#: Where the h23 puller lands everything.
H23_DATA_DIR: str = "/dataz/dsa110/hizoom"

#: The single latest spectrum shown on the Array sums page. Override with
#: ``DSA_MONITOR_HIZOOM_SPECTRUM`` (tests, smoke runs).
DEFAULT_SPECTRUM_PATH: str = os.path.join(H23_DATA_DIR, "latest_spectrum.json")
SPECTRUM_PATH: str = os.environ.get(
    "DSA_MONITOR_HIZOOM_SPECTRUM", DEFAULT_SPECTRUM_PATH,
)

#: A spectrum older than this is shown as stale. While the zoom is on,
#: one file closes every 24 integrations (24 x 12.885 s = 5.2 min) and
#: the puller runs every 60 s, so the newest integration is normally
#: < ~7 min old; 15 min means at least one file has gone missing.
#: Override with ``DSA_MONITOR_HIZOOM_STALE_S``.
STALE_AFTER_S: float = float(os.environ.get("DSA_MONITOR_HIZOOM_STALE_S", "900"))

#: The one-line explanation shown beside the switch.
EXPLAIN: str = (
    "Takes effect within ~20 s while observing (corr_slow on h10 polls "
    "the key); sb06 / h10 only, \u00b1100 km/s around HI, XX+YY."
)

VELOCITY_FRAMES: tuple[str, ...] = ("lsrk", "topo")
FRAME_LABELS: dict[str, str] = {
    "lsrk": "LSRK",
    "topo": "topocentric",
}
_FRAME_FIELDS: dict[str, str] = {
    "lsrk": "v_lsrk_kms",
    "topo": "v_topo_kms",
}

#: Percentile series read from the file: (output name, accepted keys).
_SERIES_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("median", ("median", "p50")),
    ("p10", ("p10",)),
    ("p25", ("p25",)),
    ("p75", ("p75",)),
    ("p90", ("p90",)),
)

_MJD_UNIX_EPOCH: float = 40587.0


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _utc_iso(unix_seconds: float, *, micro: bool = False) -> str:
    fmt = "%Y-%m-%dT%H:%M:%S.%fZ" if micro else "%Y-%m-%dT%H:%M:%SZ"
    return _dt.datetime.fromtimestamp(
        float(unix_seconds), _dt.timezone.utc,
    ).strftime(fmt)


def _finite_or_none(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _parse_utc(s: Any) -> Optional[float]:
    """ISO-ish UTC string -> unix seconds (naive strings are UTC)."""
    if not isinstance(s, str) or not s.strip():
        return None
    txt = s.strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    try:
        d = _dt.datetime.fromisoformat(txt)
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=_dt.timezone.utc)
    return d.timestamp()


def format_age(age_s: Optional[float]) -> str:
    """``42 s`` / ``7.5 min`` / ``3.2 h`` / ``2.0 d``; ``—`` for None."""
    if age_s is None or not math.isfinite(age_s):
        return "\u2014"
    a = max(0.0, float(age_s))
    if a < 90:
        return "%d s" % round(a)
    if a < 90 * 60:
        return "%.1f min" % (a / 60.0)
    if a < 48 * 3600:
        return "%.1f h" % (a / 3600.0)
    return "%.1f d" % (a / 86400.0)


# ---------------------------------------------------------------------------
# /cnf/hizoom — read + write
# ---------------------------------------------------------------------------


def normalise_mode(value: Any) -> str:
    """Operator input -> ``"enabled"`` / ``"disabled"``. Raises ValueError."""
    if isinstance(value, bool):
        return MODE_ENABLED if value else MODE_DISABLED
    txt = str(value if value is not None else "").strip().lower()
    if txt in ("enabled", "enable", "on", "true", "1", "yes"):
        return MODE_ENABLED
    if txt in ("disabled", "disable", "off", "false", "0", "no"):
        return MODE_DISABLED
    raise ValueError(
        f"mode={value!r}: must be 'enabled' or 'disabled' (or on / off)"
    )


def confirm_word(mode: str) -> str:
    """Literal confirm token the POST route requires for a flip to ``mode``."""
    return "enable" if mode == MODE_ENABLED else "disable"


def get_hizoom_state(store: Any) -> dict[str, Any]:
    """Current ``/cnf/hizoom`` state.

    Returns ``{"mode", "enabled", "updated_utc", "updated_by", "note",
    "default", "unrecognised"}``. ``default`` is True when the key is
    missing; ``unrecognised`` when it exists but is not a dict carrying
    ``mode`` = ``"enabled"`` / ``"disabled"`` (unparseable JSON included).
    Both read as disabled, matching ``corr_slow``. An etcd transport
    error is NOT turned into "disabled": it propagates, so the page shows
    the read failing instead of a reassuring OFF.
    """
    base: dict[str, Any] = {
        "mode": MODE_DISABLED,
        "enabled": False,
        "updated_utc": None,
        "updated_by": None,
        "note": None,
        "default": False,
        "unrecognised": False,
    }
    try:
        raw = store.get_dict(HIZOOM_KEY)
    except ValueError as exc:          # JSONDecodeError / UnicodeDecodeError
        LOG.warning("%s is not valid JSON (%s): reading as disabled",
                    HIZOOM_KEY, exc)
        base["unrecognised"] = True
        return base
    if raw is None:
        base["default"] = True
        return base
    if not isinstance(raw, dict):
        base["unrecognised"] = True
        return base
    mode = raw.get("mode")
    if mode == MODE_ENABLED:
        base["mode"], base["enabled"] = MODE_ENABLED, True
    elif mode != MODE_DISABLED:
        base["unrecognised"] = True
    for k in ("updated_utc", "updated_by", "note"):
        v = raw.get(k)
        base[k] = None if v is None else str(v)
    return base


def set_hizoom_state(
    store: Any,
    *,
    mode: Any,
    note: Any = None,
    actor: Optional[str] = None,
    host: Optional[str] = None,
    now_unix: Optional[float] = None,
) -> dict[str, Any]:
    """Write ``/cnf/hizoom`` + one audit row.

    ``mode`` and ``note`` are validated BEFORE any etcd write
    (``ValueError``). An empty note gets a default naming the actor. A
    transport error on the key write propagates; a failed audit write is
    logged and swallowed (the switch has already moved).
    """
    new_mode = normalise_mode(mode)
    note_txt = "" if note is None else str(note).strip()
    if len(note_txt) > MAX_NOTE_LEN:
        raise ValueError(
            f"note too long: {len(note_txt)} chars (max {MAX_NOTE_LEN})"
        )
    actor_txt = str(actor or "anon")
    host_txt = str(host or socket.gethostname())
    now = float(now_unix) if now_unix is not None else time.time()
    if not note_txt:
        note_txt = f"set {new_mode} from dsa_monitor by {actor_txt}"

    try:
        previous = get_hizoom_state(store).get("mode")
    except Exception as exc:  # noqa: BLE001  (best-effort, audit only)
        LOG.warning("hizoom: previous-state read failed: %s", exc)
        previous = None

    payload = {
        "mode": new_mode,
        "updated_utc": _utc_iso(now),
        "updated_by": UPDATED_BY,
        "note": note_txt,
    }
    store.put_dict(HIZOOM_KEY, payload)

    unix_ms = int(now * 1000.0)
    audit_key = f"{HIZOOM_AUDIT_PREFIX}{unix_ms}"
    audit_row = {
        "iso_ts": _utc_iso(now, micro=True),
        "ts_unix_ms": unix_ms,
        "user": actor_txt,
        "host": host_txt,
        "namespace": "control.hizoom",
        "cn_target": "h10",
        "cmd": "hizoom_set",
        "val": {"mode": new_mode, "previous_mode": previous},
        "ok": True,
        "note": note_txt,
    }
    try:
        store.put_dict(audit_key, audit_row)
    except Exception as exc:  # noqa: BLE001
        LOG.error("hizoom audit write to %s failed: %s", audit_key, exc)

    return {
        **payload,
        "enabled": new_mode == MODE_ENABLED,
        "previous_mode": previous,
        "default": False,
        "unrecognised": False,
        "audit_key": audit_key,
    }


def list_recent_changes(store: Any, *, limit: int = 5) -> list[dict[str, Any]]:
    """Most recent hizoom audit rows, newest first (best-effort)."""
    from voltage_controls import _list_recent                   # local
    return _list_recent(store, prefix=HIZOOM_AUDIT_PREFIX, limit=limit)


# ---------------------------------------------------------------------------
# latest_spectrum.json
# ---------------------------------------------------------------------------

_cache_lock = threading.Lock()
_cache: dict[str, Any] = {"sig": None, "doc": None, "err": None}


def _read_json_cached(path: str, st: os.stat_result) -> dict[str, Any]:
    """Parse ``path`` once per (path, mtime, size); raises on bad JSON."""
    sig = (path, st.st_mtime_ns, st.st_size)
    with _cache_lock:
        if _cache["sig"] == sig:
            if _cache["err"] is not None:
                raise ValueError(_cache["err"])
            return _cache["doc"]
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        if not isinstance(doc, dict):
            raise ValueError("top level is not a JSON object")
        err = None
    except (OSError, ValueError) as exc:
        doc, err = None, f"{type(exc).__name__}: {exc}"
    with _cache_lock:
        _cache.update(sig=sig, doc=doc, err=err)
    if err is not None:
        raise ValueError(err)
    return doc


def _as_array(v: Any) -> Optional[np.ndarray]:
    if v is None:
        return None
    try:
        arr = np.asarray(
            [np.nan if x is None else x for x in v], dtype=np.float64,
        )
    except (TypeError, ValueError):
        return None
    return arr if arr.ndim == 1 and arr.size else None


def _series(doc: dict[str, Any], keys: tuple[str, ...]) -> Optional[np.ndarray]:
    nested = doc.get("percentiles")
    for k in keys:
        if k in doc:
            return _as_array(doc[k])
        if isinstance(nested, dict):
            for nk in (k, k.lstrip("p")):
                if nk in nested:
                    return _as_array(nested[nk])
    return None


def _to_percent(arr: np.ndarray, units: Optional[str]) -> np.ndarray:
    """The file's values -> % above baseline.

    Default (no ``units``, or one mentioning "ratio"): ratio to the
    baseline, so ``100 * (x - 1)``. ``units`` mentioning "percent" or
    "%" is taken as already in percent; "fraction" / "excess" as a
    fractional excess (``100 * x``).
    """
    u = (units or "").strip().lower()
    if "percent" in u or "%" in u:
        return arr.copy()
    if "fraction" in u or "excess" in u:
        return 100.0 * arr
    return 100.0 * (arr - 1.0)


def load_latest_spectrum(
    path: Optional[str] = None,
    *,
    now_unix: Optional[float] = None,
    stale_after_s: Optional[float] = None,
) -> dict[str, Any]:
    """Read ``latest_spectrum.json`` and judge its freshness.

    Never raises. Returns ``{"meta": {...}, "arrays": {...}}``;
    ``meta["status"]`` is one of

    * ``"missing"``    no file yet,
    * ``"unreadable"`` the file exists but is not a usable spectrum,
    * ``"stale"``      a usable spectrum older than ``stale_after_s``,
    * ``"ok"``         a usable, fresh spectrum,

    with ``meta["message"]`` the line the page shows. ``arrays`` (empty
    unless ok / stale) holds ``median`` / ``p10`` / ``p25`` / ``p75`` /
    ``p90`` in % above baseline plus ``v_lsrk_kms`` / ``v_topo_kms``.
    """
    p = path or SPECTRUM_PATH
    now = float(now_unix) if now_unix is not None else time.time()
    stale_s = float(STALE_AFTER_S if stale_after_s is None else stale_after_s)
    meta: dict[str, Any] = {
        "path": p,
        "status": "missing",
        "message": "no HI zoom data yet",
        "stale_after_s": stale_s,
        "file_mtime_utc": None,
        "file_age_s": None,
        "utc": None,
        "mjd": None,
        "data_age_s": None,
        "dec_deg": None,
        "glon": None,
        "glat": None,
        "n_inputs": None,
        "file": None,
        "n_chan": 0,
        "frames": [],
        "units": None,
        "peak_pct": None,
        "peak_v_lsrk_kms": None,
    }
    arrays: dict[str, np.ndarray] = {}
    out = {"meta": meta, "arrays": arrays}

    try:
        st = os.stat(p)
    except FileNotFoundError:
        return out
    except OSError as exc:
        meta.update(status="unreadable", message=f"cannot stat {p}: {exc}")
        return out
    meta["file_mtime_utc"] = _utc_iso(st.st_mtime)
    meta["file_age_s"] = round(max(0.0, now - st.st_mtime), 1)

    try:
        doc = _read_json_cached(p, st)
    except ValueError as exc:
        meta.update(status="unreadable", message=f"unreadable {os.path.basename(p)}: {exc}")
        return out

    for k in ("utc", "file", "units"):
        v = doc.get(k)
        meta[k] = None if v is None else str(v)
    for k in ("mjd", "dec_deg", "glon", "glat"):
        meta[k] = _finite_or_none(doc.get(k))
    n_in = _finite_or_none(doc.get("n_inputs"))
    meta["n_inputs"] = int(n_in) if n_in is not None else None

    series = {name: _series(doc, keys) for name, keys in _SERIES_KEYS}
    vel = {f: _as_array(doc.get(field)) for f, field in _FRAME_FIELDS.items()}
    have_v = {f: a for f, a in vel.items() if a is not None}
    missing = [n for n, a in series.items() if a is None]
    if missing or not have_v:
        what = missing + ([] if have_v else ["v_lsrk_kms/v_topo_kms"])
        meta.update(status="unreadable",
                    message="latest_spectrum.json lacks " + ", ".join(what))
        return out
    n = series["median"].size
    bad = [k for k, a in list(series.items()) + list(have_v.items())
           if a.size != n]
    if bad:
        meta.update(status="unreadable",
                    message=f"array length mismatch ({', '.join(bad)} != {n})")
        return out

    for name, arr in series.items():
        arrays[name] = _to_percent(arr, meta["units"])
    for f, arr in have_v.items():
        arrays[_FRAME_FIELDS[f]] = arr
    meta["n_chan"] = int(n)
    meta["frames"] = [f for f in VELOCITY_FRAMES if f in have_v]

    med = arrays["median"]
    if np.isfinite(med).any():
        i = int(np.nanargmax(med))
        meta["peak_pct"] = round(float(med[i]), 3)
        if "lsrk" in have_v:
            meta["peak_v_lsrk_kms"] = round(float(have_v["lsrk"][i]), 2)

    data_unix = None
    if meta["mjd"] is not None:
        data_unix = (meta["mjd"] - _MJD_UNIX_EPOCH) * 86400.0
    if data_unix is None:
        data_unix = _parse_utc(meta["utc"])
    if data_unix is not None:
        meta["data_age_s"] = round(now - data_unix, 1)
    # Data time when known, else when the puller last wrote the file.
    age = meta["data_age_s"] if meta["data_age_s"] is not None else meta["file_age_s"]
    when = meta["utc"] or meta["file_mtime_utc"]
    if age is not None and age > stale_s:
        meta.update(status="stale",
                    message=f"stale: last at {when} ({format_age(age)} ago)")
    else:
        meta.update(status="ok",
                    message=f"latest at {when} ({format_age(age)} ago)")
    return out


def status_payload(
    store: Any,
    *,
    path: Optional[str] = None,
    now_unix: Optional[float] = None,
    include_arrays: bool = False,
) -> dict[str, Any]:
    """Mode + spectrum metadata for ``/api/hizoom/status`` and the page.

    Never raises: an etcd read failure gives ``mode = "unknown"`` with
    ``state_error`` set, and the spectrum half is filled in regardless.
    """
    try:
        state = get_hizoom_state(store)
        state_error = None
    except Exception as exc:  # noqa: BLE001
        LOG.warning("get_hizoom_state failed: %s", exc)
        state = {"mode": "unknown", "enabled": None}
        state_error = f"{type(exc).__name__}: {exc}"
    spec = load_latest_spectrum(path, now_unix=now_unix)
    meta = dict(spec["meta"])
    meta["file_age_s_human"] = format_age(meta.get("file_age_s"))
    meta["data_age_s_human"] = format_age(meta.get("data_age_s"))
    out: dict[str, Any] = {
        "ok": state_error is None,
        "key": HIZOOM_KEY,
        "mode": state.get("mode"),
        "state": state,
        "state_error": state_error,
        "spectrum": meta,
        "explain": EXPLAIN,
    }
    if include_arrays and spec["arrays"]:
        out["arrays"] = {
            k: [None if not math.isfinite(x) else round(float(x), 5) for x in v]
            for k, v in spec["arrays"].items()
        }
    return out


__all__ = [
    "HIZOOM_KEY",
    "HIZOOM_AUDIT_PREFIX",
    "MODE_ENABLED",
    "MODE_DISABLED",
    "UPDATED_BY",
    "MAX_NOTE_LEN",
    "H23_DATA_DIR",
    "DEFAULT_SPECTRUM_PATH",
    "SPECTRUM_PATH",
    "STALE_AFTER_S",
    "EXPLAIN",
    "VELOCITY_FRAMES",
    "FRAME_LABELS",
    "format_age",
    "normalise_mode",
    "confirm_word",
    "get_hizoom_state",
    "set_hizoom_state",
    "list_recent_changes",
    "load_latest_spectrum",
    "status_payload",
]
