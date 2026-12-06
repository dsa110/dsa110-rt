"""Pulsars tab: catalogue-pulsar transit folds from the 2x search.

Read-only view of the psrfold service's products (docs/x2/psrfold/
CONTRACT.md): the SQLite table ``transits`` and each transit's ``plot.png``
/ ``result.json`` under the psrfold root. Nothing here writes; the database
is opened ``mode=ro`` per request (cheap, no long-lived handle to go stale
when the service rewrites it).

Routes (Blueprint ``psrfold``, registered from app.py):

  /pulsars                       transits not yet finished (plan.json joined to the
                                 DB, plus DB rows still in progress) + one row per
                                 observed pulsar with its observation count (?psr=)
  /pulsars/<job_id>              one transit: plot + DB row + result.json
  /pulsars/img/<job_id>.png      the transit's plot.png (path from the DB,
                                 must resolve under the psrfold root)
  /pulsars/ppdot/<job_id>.png    the transit's P-Pdot optimisation figure
  /pulsars/snr_time/<job_id>.png S/N vs time across the transit (per sub-integration +
                                 cumulative, measured and expected; dsart.x2.psr.snr_time
                                 from fold.npz, cached in memory per input version). A
                                 wings job (wings/fold.npz present): the box window AND
                                 the ring wings, in time order (snr_time.compute_combined)
  /pulsars/combined/<job_id>.png a wings job's box fold and ring-wing fold on one page
                                 (dsart.x2.psr.combine; rendered from the two fold.npz,
                                 cached like the S/N-vs-time figure)

The ephemeris a fold used (``psr.par`` in its product directory) is shown on
the transit page and, from the latest fold, on the pulsar's history page.
  /pulsars/history/<psr>         one pulsar's transits (table first, newest first)

Configuration (read per request, so tests can point at a temp tree):
  DSA_PSRFOLD_ROOT  default /dataz/dsa110/operations/psrfold
  DSA_PSRFOLD_DB    default $DSA_PSRFOLD_ROOT/psrfold.sqlite
  DSA_PSRFOLD_PLAN  default $DSA_PSRFOLD_ROOT/plan.json
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import sqlite3
import threading
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from flask import Blueprint, abort, make_response, render_template, request, send_file

LOG = logging.getLogger(__name__)

DEFAULT_ROOT = "/dataz/dsa110/operations/psrfold"
MJD_EPOCH = datetime(1858, 11, 17, tzinfo=timezone.utc)
DASH = "–"
RESULT_MAX_BYTES = 1 << 20
PAR_MAX_BYTES = 64 << 10
STATES = ("scheduled", "recording", "collected", "folded", "failed", "missing",
          "cancelled")
ACTIVE_STATES = ("scheduled", "recording", "collected")   # posted / executing / fold pending
OBSERVED_STATES = ("folded", "failed", "missing")         # finished, counted as observations
PLAN_STALE_S = 600.0          # the service rewrites plan.json every 30-60 s
PLAN_MATCH_DAYS = 0.02        # planned transit <-> DB row: same psr, transit within ~29 min
SNR_TIME_CACHE_N = 64         # rendered S/N-vs-time PNGs kept in memory (~100 kB each)
COMBINED_CACHE_N = 16         # rendered box + ring-wing fold pages (~250 kB each)
#: a folded transit below this S/N is a NON-detection (= psrfold.yaml
#: expected.detect_snr_min; dsart.x2.psr.fold.detection). Judged from the DB S/N, so folds
#: from before the verdict existed are classified too. Its S/N is the noise maximum over the
#: trials: the efficiency shown is the upper limit DETECT_SNR_MIN / expected.
DETECT_SNR_MIN = 6.0


def detection_view(snr: Any, snr_expected: Any, thr: Any = None) -> dict:
    """``{"nd": bool, "eff_upper": str, "title": str}`` for one fold (``nd`` False when the
    S/N is missing or at / above the threshold)."""
    t = _num(thr if thr is not None else DETECT_SNR_MIN)
    s, e = _num(snr), _num(snr_expected)
    if math.isnan(s) or math.isnan(t) or s >= t:
        return {"nd": False, "eff_upper": "", "title": ""}
    up = f"< {t / e:.2f}" if e > 0 else DASH
    return {"nd": True, "eff_upper": up,
            "title": (f"not detected: fold S/N {s:.1f} < {t:g}; the S/N of a non-detection is "
                      f"the noise maximum over the DM / period / phase trials, so the "
                      f"efficiency is an upper limit ({t:g} / expected)")}

bp = Blueprint("psrfold", __name__)


# ---------------------------------------------------------------------------
# Config + DB access
# ---------------------------------------------------------------------------


def psrfold_root() -> str:
    return os.environ.get("DSA_PSRFOLD_ROOT", DEFAULT_ROOT)


def db_path() -> str:
    return os.environ.get("DSA_PSRFOLD_DB",
                          os.path.join(psrfold_root(), "psrfold.sqlite"))


def plan_path() -> str:
    return os.environ.get("DSA_PSRFOLD_PLAN",
                          os.path.join(psrfold_root(), "plan.json"))


class DbUnavailable(Exception):
    """The database is missing / unreadable / has no ``transits`` table."""


def _connect() -> sqlite3.Connection:
    p = db_path()
    if not os.path.isfile(p):
        raise DbUnavailable(f"no psrfold database yet at {p}")
    uri = Path(p).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=2.0)
    con.row_factory = sqlite3.Row
    return con


def _query(sql: str, args: tuple = ()) -> list[dict]:
    try:
        con = _connect()
    except sqlite3.Error as exc:
        raise DbUnavailable(f"cannot open {db_path()}: {exc}") from exc
    try:
        return [dict(r) for r in con.execute(sql, args).fetchall()]
    except sqlite3.OperationalError as exc:
        raise DbUnavailable(f"{db_path()}: {exc}") from exc
    finally:
        con.close()


_ORDER = ("ORDER BY (mjd_transit IS NULL), mjd_transit DESC, "
          "updated_unix DESC")


#: "wings" = a bright box transit that also recorded the ring wings (folded apart)
BEAM_KINDS = ("box", "ring", "mixed", "wings")


def _kind_of_segments(segs: Any) -> Optional[str]:
    """"box" / "ring" / "mixed" from ``[[from, to, src], ...]`` (None if unusable)."""
    if not isinstance(segs, list):
        return None
    srcs = {str(s[2]) for s in segs if isinstance(s, (list, tuple)) and len(s) >= 3} - {"gap"}
    if not srcs:
        return None
    return "mixed" if len(srcs) > 1 else ("ring" if srcs == {"ring"} else "box")


def _spec_kind(spec_json: Any) -> Optional[str]:
    """The beam kind of a posted job spec: ``kind`` (schema 2), else its ``segments``,
    else "box" for any valid spec (schema 1 jobs are box-only)."""
    try:
        s = json.loads(spec_json) if isinstance(spec_json, (str, bytes)) else spec_json
    except ValueError:
        return None
    if not isinstance(s, dict):
        return None
    if s.get("main_window"):
        return "wings"
    k = str(s.get("kind") or "").lower()
    if k in BEAM_KINDS:
        return k
    return _kind_of_segments(s.get("segments")) or "box"


def _notes_kind(notes: Any) -> Optional[str]:
    n = str(notes or "").lstrip().upper()
    for prefix, k in (("RING JOB", "ring"), ("MIXED JOB", "mixed"), ("WINGS JOB", "wings")):
        if n.startswith(prefix):
            return k
    return None


def _attach_kind(rows: list[dict]) -> list[dict]:
    """Adds ``kind`` (box / ring / mixed) to transit rows: from the ``jobs`` table's
    posted spec, else the fold's notes ("RING job ..." / "MIXED job ..."), else box.
    Never raises (an older DB without ``jobs`` just falls back)."""
    ids = [str(r.get("job_id")) for r in rows if r.get("job_id")]
    kinds: dict[str, str] = {}
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        try:
            got = _query("SELECT job_id, spec_json FROM jobs WHERE job_id IN "
                         f"({', '.join('?' * len(chunk))})", tuple(chunk))
        except DbUnavailable:
            break
        for g in got:
            k = _spec_kind(g.get("spec_json"))
            if k:
                kinds[str(g["job_id"])] = k
    for r in rows:
        r["kind"] = kinds.get(str(r.get("job_id"))) or _notes_kind(r.get("notes")) or "box"
    return rows


def fetch_transits(psr: Optional[str] = None, limit: int = 500) -> list[dict]:
    if psr:
        return _attach_kind(_query(f"SELECT * FROM transits WHERE psr = ? {_ORDER} LIMIT ?",
                                   (psr, int(limit))))
    return _attach_kind(_query(f"SELECT * FROM transits {_ORDER} LIMIT ?", (int(limit),)))


def fetch_transit(job_id: str) -> Optional[dict]:
    rows = _attach_kind(_query("SELECT * FROM transits WHERE job_id = ?", (job_id,)))
    return rows[0] if rows else None


def fetch_active() -> list[dict]:
    """DB rows not finished yet (posted, recording, or pulled and awaiting the fold)."""
    q = ", ".join("?" * len(ACTIVE_STATES))
    return _attach_kind(_query(f"SELECT * FROM transits WHERE state IN ({q}) {_ORDER}",
                               ACTIVE_STATES))


def fetch_observed(psr: Optional[str] = None) -> list[dict]:
    """Finished, non-cancelled DB rows (folded / failed / missing), newest first."""
    q = ", ".join("?" * len(OBSERVED_STATES))
    if psr:
        return _attach_kind(_query(
            f"SELECT * FROM transits WHERE state IN ({q}) AND psr = ? {_ORDER}",
            OBSERVED_STATES + (psr,)))
    return _attach_kind(_query(f"SELECT * FROM transits WHERE state IN ({q}) {_ORDER}",
                               OBSERVED_STATES))


def state_counts() -> dict:
    rows = _query("SELECT state, COUNT(*) AS n FROM transits GROUP BY state")
    return {str(r["state"]): int(r["n"]) for r in rows}


# ---------------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------------


def safe_product_path(p: Any) -> Optional[str]:
    """Real path of a product file iff it resolves inside the psrfold root
    (relative paths are taken relative to the root); else None."""
    if not p or not isinstance(p, str) or "\x00" in p:
        return None
    root = os.path.realpath(psrfold_root())
    q = os.path.realpath(os.path.join(root, p))
    try:
        if os.path.commonpath([root, q]) != root or q == root:
            return None
    except ValueError:
        return None
    return q if os.path.isfile(q) else None


def plot_file(row: dict) -> Optional[str]:
    q = safe_product_path(row.get("plot_path"))
    if q is None and row.get("result_path"):
        q = safe_product_path(os.path.join(
            os.path.dirname(str(row["result_path"])), "plot.png"))
    return q


def product_file(row: dict, name: str) -> Optional[str]:
    """``name`` in the transit's product directory (the directory of its
    result.json, plot.png or beam.fil), iff it exists under the psrfold root."""
    for key in ("result_path", "plot_path", "fil_path"):
        p = row.get(key)
        if p:
            q = safe_product_path(os.path.join(os.path.dirname(str(p)), name))
            if q is not None:
                return q
    return None


def read_par(row: dict) -> tuple[Optional[str], str]:
    """``(psr.par text, note)``; never raises."""
    q = product_file(row, "psr.par")
    if q is None:
        return None, "no psr.par in the product directory (written when the transit is folded)"
    try:
        if os.path.getsize(q) > PAR_MAX_BYTES:
            return None, "psr.par too large to show"
        with open(q, encoding="utf-8", errors="replace") as fh:
            return fh.read(), ""
    except OSError as exc:
        return None, f"psr.par unreadable: {exc}"


def read_result(row: dict) -> tuple[Optional[dict], str]:
    """``(result.json dict, note)``; never raises."""
    q = safe_product_path(row.get("result_path"))
    if q is None:
        return None, ("no result.json" if not row.get("result_path")
                      else "result.json missing or outside the psrfold root")
    try:
        if os.path.getsize(q) > RESULT_MAX_BYTES:
            return None, "result.json too large to show"
        with open(q, encoding="utf-8") as fh:
            d = json.load(fh)
    except (OSError, ValueError) as exc:
        return None, f"result.json unreadable: {exc}"
    return (d, "") if isinstance(d, dict) else (None, "result.json is not an object")


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def _num(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def fmt(x: Any, spec: str = ".2f") -> str:
    v = _num(x)
    return DASH if math.isnan(v) else f"{v:{spec}}"


def mjd_to_dt(mjd: Any) -> Optional[datetime]:
    v = _num(mjd)
    if math.isnan(v) or not (10000.0 < v < 100000.0):
        return None
    return MJD_EPOCH + timedelta(days=v)


def utc_str(row: dict) -> str:
    dt = mjd_to_dt(row.get("mjd_transit"))
    if dt is not None:
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    u = row.get("utc")
    return str(u) if u else DASH


def _flags(row: dict) -> str:
    out = []
    for k, name in (("binary", "binary"), ("low_dm", "low DM")):
        v = row.get(k)
        try:
            if v is not None and int(v):
                out.append(name)
        except (TypeError, ValueError):
            if str(v).lower() in ("true", "yes"):
                out.append(name)
    return ", ".join(out)


def view_row(row: dict) -> dict:
    """Display strings for one ``transits`` row (table + detail header)."""
    p0 = _num(row.get("p0_cat"))
    tobs = _num(row.get("tobs_s"))
    state = str(row.get("state") or "unknown")
    kind = str(row.get("kind") or "box").lower()
    det = (detection_view(row.get("snr"), row.get("snr_expected")) if state == "folded"
           else detection_view(None, None))
    return {
        "job_id": str(row.get("job_id") or ""),
        "psr": str(row.get("psr") or ""),
        "kind": kind,
        "kind_cls": kind if kind in BEAM_KINDS else "unknown",
        "utc": utc_str(row),
        "dm": fmt(row.get("dm_cat"), ".2f"),
        "p0_ms": DASH if math.isnan(p0) else f"{p0 * 1e3:.3f}",
        "s1400": fmt(row.get("s1400_mjy"), ".2f"),
        "state": state,
        "state_cls": state if state in STATES else "unknown",
        "snr": fmt(row.get("snr"), ".1f"),
        "snr_expected": fmt(row.get("snr_expected"), ".1f"),
        "efficiency": det["eff_upper"] if det["nd"] else fmt(row.get("efficiency"), ".2f"),
        "nd": det["nd"],
        "nd_title": det["title"],
        "tobs": DASH if math.isnan(tobs) else f"{tobs:.0f}",
        "flags": _flags(row),
        "notes": str(row.get("notes") or ""),
        "has_plot": bool(row.get("plot_path") or row.get("result_path")),
    }


def _kv_items(d: dict) -> list[tuple[str, str]]:
    out = []
    for k in sorted(d):
        v = d[k]
        if isinstance(v, float):
            s = DASH if not math.isfinite(v) else f"{v:.10g}"
        elif v is None:
            s = DASH
        elif isinstance(v, (dict, list)):
            s = json.dumps(v)
            if len(s) > 300:
                s = s[:300] + " …"
        else:
            s = str(v)
        out.append((str(k), s))
    return out


def pulsar_summary(rows: list[dict]) -> list[dict]:
    """One display row per pulsar from its finished transits (``rows`` newest first,
    as ``fetch_observed`` returns them); pulsars ordered by their latest transit.
    ``n_obs`` counts folded + failed + missing (cancelled transits never ran); S/N,
    expected S/N and efficiency are from the latest *folded* transit, the catalogue
    properties from the latest transit; ``n_detected`` counts folds at S/N >=
    :data:`DETECT_SNR_MIN`."""
    by_psr: dict[str, list[dict]] = {}
    for r in rows:
        by_psr.setdefault(str(r.get("psr") or ""), []).append(r)
    out = []
    for psr, rs in by_psr.items():
        latest = view_row(rs[0])
        folded = [r for r in rs if str(r.get("state")) == "folded"]
        last_f = view_row(folded[0]) if folded else None
        snrs = [v for v in (_num(r.get("snr")) for r in folded) if not math.isnan(v)]
        n_det = sum(1 for v in snrs if v >= DETECT_SNR_MIN)
        kinds = [str(r.get("kind") or "box").lower() for r in rs]
        out.append({
            "psr": psr,
            "beams": [(k, kinds.count(k)) for k in BEAM_KINDS if k in kinds],
            "flags": latest["flags"],
            "dm": latest["dm"],
            "p0_ms": latest["p0_ms"],
            "s1400": latest["s1400"],
            "n_obs": len(rs),
            "n_folded": len(folded),
            "n_detected": n_det,
            "last_nd": bool(last_f and last_f["nd"]),
            "last_nd_title": last_f["nd_title"] if last_f else "",
            "last_utc": latest["utc"],
            "last_state": latest["state"],
            "last_state_cls": latest["state_cls"],
            "last_snr": last_f["snr"] if last_f else DASH,
            "last_snr_expected": last_f["snr_expected"] if last_f else DASH,
            "last_efficiency": last_f["efficiency"] if last_f else DASH,
            "best_snr": fmt(max(snrs), ".1f") if snrs else DASH,
        })
    return out


BOX_ONLY_NOTE = ("box only: the window ends at the box edge, where the fan-beam (ring) "
                 "response falls below 0.375 of this transit's peak signal; with an "
                 "equal-weight fold those samples would lower the S/N")


def beam_view(row: dict, result: Optional[dict]) -> dict:
    """Detail-page beam facts: the job's kind, seconds recorded through the box beam,
    the ring (fan-beam) and tap-paused gaps (result.json ``segments_s``), and the
    response map(s) the expected S/N used. Folds from before the ring have none of
    these keys and read as box."""
    r = result if isinstance(result, dict) else {}
    kind = str(r.get("kind") or row.get("kind") or "box").lower()
    if r.get("main_window") or isinstance(r.get("wings"), dict) or row.get("kind") == "wings":
        kind = "wings"
    secs: dict[str, float] = {}
    for s in r.get("segments_s") or []:
        try:
            a, b, src = float(s[0]), float(s[1]), str(s[2])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(a) and math.isfinite(b) and b > a:
            secs[src] = secs.get(src, 0.0) + (b - a)
    maps = []
    for key, lab in (("response_map", "map"), ("response_map_ring", "ring map")):
        m = r.get(key)
        if m and str(m) not in [x for _, x in maps]:
            maps.append((lab, str(m)))
    sec = (lambda k: f"{secs[k]:.0f}" if k in secs else ("0" if secs else DASH))
    w = r.get("wings") if isinstance(r.get("wings"), dict) else None
    wings = None
    if w is not None:
        wd = detection_view(w.get("snr"), w.get("snr_expected_eqw"), w.get("detect_snr_min"))
        main_nd = detection_view(row.get("snr"), row.get("snr_expected"),
                                 r.get("detect_snr_min"))["nd"]
        rob = fmt(w.get("ring_over_box"), ".2f")
        e_m = _num(w.get("main_efficiency_eqw"))
        if main_nd:
            rob = DASH                                    # no box reference on this transit
        elif wd["nd"]:
            e_up = _num(w.get("efficiency_eqw_upper"))
            if math.isnan(e_up):
                t_, e_ = _num(w.get("detect_snr_min") or DETECT_SNR_MIN), _num(w.get("snr_expected_eqw"))
                e_up = t_ / e_ if e_ > 0 else math.nan
            rob = f"< {e_up / e_m:.2f}" if e_m > 0 and not math.isnan(e_up) else DASH
        wings = {"error": str(w.get("error") or ""),
                 "snr": fmt(w.get("snr"), ".1f"),
                 "snr_expected": fmt(w.get("snr_expected_eqw"), ".1f"),
                 "efficiency": wd["eff_upper"] if wd["nd"] else fmt(w.get("efficiency_eqw"), ".2f"),
                 "box_efficiency": fmt(w.get("main_efficiency_eqw"), ".2f"),
                 "ring_over_box": rob,
                 "nd": wd["nd"], "nd_title": wd["title"],
                 "duration": fmt(w.get("duration_s"), ".0f")}
    return {
        "kind": kind,
        "kind_cls": kind if kind in BEAM_KINDS else "unknown",
        "box_s": sec("box"), "ring_s": sec("ring"), "gap_s": sec("gap"),
        "has_segments": bool(secs),
        "maps": ", ".join(f"{lab} {m}" for lab, m in maps),
        "note": BOX_ONLY_NOTE if kind == "box" and secs else "",
        "wings": wings,
    }


def ring_planning(plan: dict) -> Optional[dict]:
    """plan.json ``ring`` header -> ``{"on": bool, "text": str}`` (None if the plan
    predates the ring)."""
    rg = plan.get("ring")
    if not isinstance(rg, dict):
        return None
    n = rg.get("n_halves")
    if not rg.get("enabled"):
        return {"on": False, "text": "ring (fan-beam) planning off: box jobs only"}
    if not rg.get("capable"):
        why = str(rg.get("reason") or "not every search half reports the ring tap")
        return {"on": False, "text": f"ring planning on but not usable ({why}): box jobs only"}
    halves = f" ({n} search halves ring-capable)" if isinstance(n, int) else ""
    return {"on": True, "text": f"ring (fan-beam) planning on{halves}"}


# ---------------------------------------------------------------------------
# Planned transits (plan.json, rewritten by dsart_psrfold every 30-60 s)
# ---------------------------------------------------------------------------


def read_plan() -> tuple[Optional[dict], str]:
    """``(plan dict, note)``; never raises."""
    p = plan_path()
    if not os.path.isfile(p):
        return None, f"no plan yet at {p} (is dsart_psrfold running?)"
    try:
        if os.path.getsize(p) > RESULT_MAX_BYTES:
            return None, f"{p} is too large to show"
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
    except (OSError, ValueError) as exc:
        return None, f"plan unreadable: {exc}"
    return (d, "") if isinstance(d, dict) else (None, "plan.json is not an object")


def fetch_recent(mjd_min: float) -> list[dict]:
    return _query("SELECT * FROM transits WHERE mjd_transit >= ?", (float(mjd_min),))


def _mjd_unix(mjd: Any) -> float:
    dt = mjd_to_dt(mjd)
    return math.nan if dt is None else dt.timestamp()


def _hms(mjd: Any) -> str:
    dt = mjd_to_dt(mjd)
    return DASH if dt is None else dt.strftime("%H:%M:%S")


def fmt_span(sec: float) -> str:
    """``40s`` / ``12m`` / ``1h 05m`` for a span in seconds (negative -> 0)."""
    if math.isnan(sec):
        return DASH
    s = int(round(max(sec, 0.0)))
    if s < 60:
        return f"{s}s"
    h, m = divmod(s // 60, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m"


def match_db_row(t: dict, rows: list[dict]) -> Optional[dict]:
    """The DB row of a planned transit: same psr, transit within PLAN_MATCH_DAYS.
    After a cancel + re-plan there are two; the live (non-cancelled), newest wins."""
    mt = _num(t.get("mjd_transit"))
    psr = str(t.get("psr") or "")
    cands = [r for r in rows if str(r.get("psr") or "") == psr
             and abs(_num(r.get("mjd_transit")) - mt) <= PLAN_MATCH_DAYS]
    if not cands:
        return None
    return max(cands, key=lambda r: (str(r.get("state")) != "cancelled",
                                     _num(r.get("updated_unix")) if not math.isnan(
                                         _num(r.get("updated_unix"))) else -1.0))


def plan_view(plan: dict, db_rows: list[dict], now_unix: float,
              psr: Optional[str] = None) -> dict:
    """Display model of plan.json: header facts + one row per transit that has not
    ended yet, or has ended while its DB row is still in progress (recording /
    collected), joined to its DB state. Finished transits are left to the pulsar
    table and the history pages."""
    gen = _num(plan.get("generated_unix"))
    age = now_unix - gen if not math.isnan(gen) else math.nan
    pt = plan.get("pointing") if isinstance(plan.get("pointing"), dict) else {}
    posting = bool(plan.get("posting"))
    ncat = plan.get("n_catalog")
    v = {
        "generated": (datetime.fromtimestamp(gen, timezone.utc).strftime("%H:%M:%S")
                      if not math.isnan(gen) else DASH),
        "age": fmt_span(age),
        "stale": math.isnan(age) or age > PLAN_STALE_S,
        "posting": posting,
        "dec": fmt(plan.get("dec_planned"), ".3f"),
        "dish_dec": fmt(pt.get("dec_el_deg"), ".3f"),
        "n_fresh": pt.get("n_fresh"),
        "reasons": [str(r) for r in (pt.get("reasons") or [])][:6],
        "n_catalog": ncat if isinstance(ncat, int) else None,
        "s1400_min": fmt(plan.get("s1400_min_mjy"), ".2g"),
        "half_width": fmt(plan.get("dec_half_width_deg"), ".1f"),
        "lookahead": fmt(plan.get("lookahead_h"), ".0f"),
        "lead": fmt(plan.get("post_lead_min"), ".0f"),
        "stable_min": fmt(_num(plan.get("stable_min_s")) / 60.0, ".0f"),
        "ring": ring_planning(plan),
        "rows": [],
    }
    for t in plan.get("transits") or []:
        if not isinstance(t, dict):
            continue
        if psr and psr not in (str(t.get("psr")), str(t.get("psr_name"))):
            continue
        start, stop = _mjd_unix(t.get("mjd_start")), _mjd_unix(t.get("mjd_stop"))
        post = _mjd_unix(t.get("mjd_post"))
        ended = not math.isnan(stop) and stop <= now_unix
        row = match_db_row(t, db_rows)
        if ended and (row is None or str(row.get("state")) not in ACTIVE_STATES):
            continue
        if row is not None:
            state = str(row.get("state") or "unknown")
        elif not posting:
            state = "waiting"
        elif not math.isnan(post) and now_unix >= post:
            state = "posting"
        else:
            state = "planned"
        if ended:
            when = f"ended {fmt_span(now_unix - stop)} ago"
        elif not math.isnan(start) and now_unix < start:
            when = f"in {fmt_span(start - now_unix)}"
        elif not math.isnan(stop):
            when = f"now, {fmt_span(stop - now_unix)} left"
        else:
            when = DASH
        note = ""
        if row is None and state == "planned" and not math.isnan(post):
            note = f"job posts in {fmt_span(post - now_unix)}"
        elif row is None and state == "waiting":
            note = "posts once the pointing is stable"
        elif ended:
            note = ACTIVE_NOTES.get(state, "")
        p0 = _num(t.get("p0_s"))
        flags = [n for k, n in (("low_dm", "low DM"), ("binary", "binary")) if t.get(k)]
        kind = str(t.get("kind") or "").lower()
        if kind not in BEAM_KINDS:
            kind = _kind_of_segments(t.get("segments")) or "box"
        if t.get("main_window"):
            kind = "wings"
        sbs = t.get("snr_by_src") if isinstance(t.get("snr_by_src"), dict) else {}
        by_src = ", ".join(f"{k} {fmt(sbs[k], '.1f')}" for k in ("box", "ring") if k in sbs)
        if t.get("main_window") and t.get("snr_wings") is not None:
            by_src = (by_src + ", " if by_src else "") + f"wings {fmt(t.get('snr_wings'), '.1f')}"
        v["rows"].append({
            "psr": str(t.get("psr") or ""),
            "name": str(t.get("psr_name") or ""),
            "kind": kind,
            "kind_cls": kind,
            "snr_by_src": by_src,
            "utc": (mjd_to_dt(t.get("mjd_transit")).strftime("%Y-%m-%d %H:%M:%S")
                    if mjd_to_dt(t.get("mjd_transit")) else DASH),
            "window": f"{_hms(t.get('mjd_start'))}–{_hms(t.get('mjd_stop'))}",
            "dur_min": fmt(_num(t.get("duration_s")) / 60.0, ".1f"),
            "when": when,
            "in_progress": not ended and not math.isnan(start) and start <= now_unix,
            "dm": fmt(t.get("dm"), ".2f"),
            "p0_ms": DASH if math.isnan(p0) else f"{p0 * 1e3:.3f}",
            "s1400": fmt(t.get("s1400_mjy"), ".2f"),
            "gain": fmt(t.get("gain_peak"), ".2f"),
            "snr_expected": fmt(t.get("snr_expected"), ".1f"),
            "flags": ", ".join(flags),
            "state": state,
            "state_cls": state if state in STATES + ("planned", "waiting", "posting")
            else "unknown",
            "note": note,
            "job_id": str(row.get("job_id")) if row is not None else "",
        })
    return v


ACTIVE_NOTES = {"collected": "beam pulled, fold pending"}


def active_view(row: dict, now_unix: float) -> dict:
    """A DB row still in progress that no plan.json transit shows (plan missing, or
    the transit has dropped out of the plan): same keys as a ``plan_view`` row."""
    v = view_row(row)
    t = _mjd_unix(row.get("mjd_transit"))
    if math.isnan(t):
        when = DASH
    elif t > now_unix:
        when = f"transit in {fmt_span(t - now_unix)}"
    else:
        when = f"transit {fmt_span(now_unix - t)} ago"
    return {
        "psr": v["psr"], "name": "", "kind": v["kind"], "kind_cls": v["kind_cls"],
        "snr_by_src": "", "utc": v["utc"], "window": DASH,
        "dur_min": fmt(_num(row.get("tobs_s")) / 60.0, ".1f"), "when": when,
        "in_progress": v["state"] == "recording", "dm": v["dm"], "p0_ms": v["p0_ms"],
        "s1400": v["s1400"], "gain": DASH, "snr_expected": v["snr_expected"],
        "flags": v["flags"], "state": v["state"], "state_cls": v["state_cls"],
        "note": ACTIVE_NOTES.get(v["state"], ""), "job_id": v["job_id"],
    }


def _plan_for_page(psr: Optional[str]) -> tuple[Optional[dict], str, list[dict]]:
    """``(plan view or None, note, rows)``; ``rows`` are the transits not finished
    yet: DB-only in-progress rows (oldest first) ahead of the plan's rows."""
    plan, note = read_plan()
    now = time.time()
    try:
        recent = fetch_recent(now / 86400.0 + 40587.0 - 1.0) if plan is not None else []
        active = fetch_active()
    except DbUnavailable:
        recent, active = [], []
    except Exception:                                         # noqa: BLE001
        LOG.exception("pulsars: DB read for the plan failed")
        recent, active = [], []
    pv = None
    if plan is not None:
        try:
            pv = plan_view(plan, recent, now, psr)
        except Exception as exc:                              # noqa: BLE001
            LOG.exception("pulsars: plan view failed")
            note = f"plan could not be shown: {exc}"
    shown = {r["job_id"] for r in pv["rows"]} if pv else set()
    extra = [r for r in active if str(r.get("job_id") or "") not in shown
             and (not psr or str(r.get("psr") or "") == psr)]
    extra.sort(key=lambda r: (math.isnan(_num(r.get("mjd_transit"))),
                              _num(r.get("mjd_transit"))))
    return pv, note, [active_view(r, now) for r in extra] + (pv["rows"] if pv else [])


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@bp.route("/pulsars")
def pulsars_index():
    psr = (request.args.get("psr") or "").strip() or None
    error, pulsars, counts = "", [], {}
    try:
        pulsars = pulsar_summary(fetch_observed(psr))
        counts = state_counts()
    except DbUnavailable as exc:
        error = str(exc)
    except Exception as exc:                                  # noqa: BLE001
        LOG.exception("pulsars: DB read failed")
        error = f"database read failed: {exc}"
    plan, plan_note, current = _plan_for_page(psr)
    resp = make_response(render_template(
        "pulsars.html", active_tab="pulsars", pulsars=pulsars,
        n_obs=sum(p["n_obs"] for p in pulsars), counts=counts, states=STATES,
        error=error, psr=psr, db=db_path(), plan=plan, current=current,
        plan_note=plan_note, plan_file=plan_path(), detect_snr_min=f"{DETECT_SNR_MIN:g}"))
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@bp.route("/pulsars/<job_id>")
def pulsar_detail(job_id: str):
    try:
        row = fetch_transit(job_id)
    except DbUnavailable as exc:
        return render_template("pulsar_detail.html", active_tab="pulsars",
                               v=None, error=str(exc), job_id=job_id), 404
    if row is None:
        return render_template("pulsar_detail.html", active_tab="pulsars",
                               v=None, error=f"no transit {job_id}",
                               job_id=job_id), 404
    result, result_note = read_result(row)
    par_text, par_note = read_par(row)
    resp = make_response(render_template(
        "pulsar_detail.html", active_tab="pulsars", job_id=job_id, error="",
        v=view_row(row), beam=beam_view(row, result), plot_ok=plot_file(row) is not None,
        ppdot_ok=product_file(row, "ppdot.png") is not None,
        wings_plot_ok=product_file(row, "wings/plot.png") is not None,
        snr_time_ok=product_file(row, "fold.npz") is not None,
        combined_ok=combined_inputs(row) is not None,
        par_text=par_text, par_note=par_note,
        db_items=_kv_items(row), result_items=_kv_items(result or {}),
        result_note=result_note,
        products=[(k, row.get(k) or DASH) for k in
                  ("plot_path", "archive_path", "fil_path", "result_path")]))
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@bp.route("/pulsars/img/<job_id>.png")
def pulsar_img(job_id: str):
    try:
        row = fetch_transit(job_id)
    except DbUnavailable:
        abort(404)
    if row is None:
        abort(404)
    q = plot_file(row)
    if q is None:
        abort(404)
    return send_file(q, mimetype="image/png", max_age=60)


def _row_or_404(job_id: str) -> dict:
    try:
        row = fetch_transit(job_id)
    except DbUnavailable:
        abort(404)
    if row is None:
        abort(404)
    return row


@bp.route("/pulsars/ppdot/<job_id>.png")
def pulsar_ppdot(job_id: str):
    q = product_file(_row_or_404(job_id), "ppdot.png")
    if q is None:
        abort(404)
    return send_file(q, mimetype="image/png", max_age=60)


@bp.route("/pulsars/wings/<job_id>.png")
def pulsar_wings_img(job_id: str):
    """The ring-wing fold's diagnostic plot (wings jobs only)."""
    q = product_file(_row_or_404(job_id), "wings/plot.png")
    if q is None:
        abort(404)
    return send_file(q, mimetype="image/png", max_age=60)


_SNR_TIME_CACHE: "OrderedDict[tuple, bytes]" = OrderedDict()
_SNR_TIME_LOCK = threading.Lock()


def _file_version(p: Optional[str]) -> Optional[tuple]:
    if p is None:
        return None
    try:
        st = os.stat(p)
    except OSError:
        return None
    return (p, st.st_mtime_ns, st.st_size)


def fetch_job_spec(job_id: str) -> Optional[str]:
    """The posted job spec (``jobs.spec_json``: its ``track`` drives the expected S/N),
    None when the DB has no jobs table / row."""
    try:
        rows = _query("SELECT spec_json FROM jobs WHERE job_id = ?", (job_id,))
    except DbUnavailable:
        return None
    return str(rows[0]["spec_json"]) if rows and rows[0].get("spec_json") else None


def _read_json(p: Optional[str], max_bytes: int = 16 << 20) -> dict:
    if p is None:
        return {}
    try:
        if os.path.getsize(p) > max_bytes:
            return {}
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def combined_inputs(row: dict) -> Optional[tuple]:
    """``(fold.npz, wings/fold.npz)`` of a wings job whose ring wings were folded, else None."""
    npz = product_file(row, "fold.npz")
    wnpz = product_file(row, "wings/fold.npz")
    return (npz, wnpz) if npz is not None and wnpz is not None else None


_COMBINED_CACHE: "OrderedDict[tuple, bytes]" = OrderedDict()


def combined_png(row: dict) -> Optional[bytes]:
    """A wings job's box fold and ring-wing fold on one page (dsart.x2.psr.plot.combined_png),
    rendered once per version of the two fold.npz and kept in a small in-memory LRU; None
    unless both folds exist."""
    inp = combined_inputs(row)
    if inp is None:
        return None
    key = (str(row.get("job_id") or ""), _file_version(inp[0]), _file_version(inp[1]))
    with _SNR_TIME_LOCK:
        png = _COMBINED_CACHE.get(key)
        if png is not None:
            _COMBINED_CACHE.move_to_end(key)
            return png
    from dsart.x2.psr import plot as _plot

    png = _plot.combined_png(inp[0], inp[1])
    with _SNR_TIME_LOCK:
        _COMBINED_CACHE[key] = png
        _COMBINED_CACHE.move_to_end(key)
        while len(_COMBINED_CACHE) > COMBINED_CACHE_N:
            _COMBINED_CACHE.popitem(last=False)
    return png


def snr_time_png(row: dict) -> Optional[bytes]:
    """The S/N-vs-time PNG of a folded transit, from its fold.npz (+ the job's track for the
    expected curves: the posted spec's, else beam.json's positions); for a wings job with a
    ring-wing fold, the box window and the wings together (``compute_combined``). Rendered
    once per version of the inputs (fold.npz / wings fold.npz / beam.json mtime + size, spec
    text) and kept in a small in-memory LRU; nothing is written under the psrfold root. None
    without a fold.npz."""
    npz = product_file(row, "fold.npz")
    if npz is None:
        return None
    wnpz = product_file(row, "wings/fold.npz")
    bjp = product_file(row, "beam.json")
    spec_txt = fetch_job_spec(str(row.get("job_id") or ""))
    key = (str(row.get("job_id") or ""), _file_version(npz), _file_version(wnpz),
           _file_version(bjp), hash(spec_txt) if spec_txt else None)
    with _SNR_TIME_LOCK:
        png = _SNR_TIME_CACHE.get(key)
        if png is not None:
            _SNR_TIME_CACHE.move_to_end(key)
            return png
    from dsart.x2.psr import snr_time as _st

    track = None
    if spec_txt:
        try:
            spec = json.loads(spec_txt)
            track = spec.get("track") if isinstance(spec, dict) else None
        except ValueError:
            track = None
    bj = _read_json(bjp) if not track else {}
    cell = bj.get("cell_rad") if isinstance(bj.get("cell_rad"), (int, float)) else None
    kw = dict(track=track or None, positions=bj.get("positions") or None, cell_rad=cell)
    d = (_st.compute_combined(npz, wnpz, **kw) if wnpz is not None
         else _st.compute(npz, **kw))
    png = _st.render_png(d)
    with _SNR_TIME_LOCK:
        _SNR_TIME_CACHE[key] = png
        _SNR_TIME_CACHE.move_to_end(key)
        while len(_SNR_TIME_CACHE) > SNR_TIME_CACHE_N:
            _SNR_TIME_CACHE.popitem(last=False)
    return png


@bp.route("/pulsars/snr_time/<job_id>.png")
def pulsar_snr_time(job_id: str):
    row = _row_or_404(job_id)
    try:
        png = snr_time_png(row)
    except Exception:                                         # noqa: BLE001
        LOG.exception("pulsars: S/N-vs-time figure for %s failed", job_id)
        abort(404)
    if png is None:
        abort(404)
    return send_file(io.BytesIO(png), mimetype="image/png", max_age=60)


@bp.route("/pulsars/combined/<job_id>.png")
def pulsar_combined(job_id: str):
    """A wings job's box fold and ring-wing fold on the same axes."""
    row = _row_or_404(job_id)
    try:
        png = combined_png(row)
    except Exception:                                         # noqa: BLE001
        LOG.exception("pulsars: combined box + ring figure for %s failed", job_id)
        abort(404)
    if png is None:
        abort(404)
    return send_file(io.BytesIO(png), mimetype="image/png", max_age=60)


@bp.route("/pulsars/history/<psr>")
def pulsar_history(psr: str):
    error, raw = "", []
    try:
        raw = fetch_transits(psr, 5000)
    except DbUnavailable as exc:
        error = str(exc)
    # the ephemeris of the latest fold that has one (rows are newest first)
    par_text, par_note, par_from = None, "no psr.par yet (written when a transit is folded)", None
    for r in raw:
        t, _note = read_par(r)
        if t:
            par_text, par_from = t, view_row(r)
            break
    resp = make_response(render_template(
        "pulsar_history.html", active_tab="pulsars", psr=psr,
        rows=[view_row(r) for r in raw], error=error, par_text=par_text,
        par_note=par_note, par_from=par_from))
    resp.headers["Cache-Control"] = "no-cache"
    return resp
