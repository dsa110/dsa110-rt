"""Pulsars tab: catalogue-pulsar transit folds from the 2x search.

Read-only view of the psrfold service's products (docs/x2/psrfold/
CONTRACT.md): the SQLite table ``transits`` and each transit's ``plot.png``
/ ``result.json`` under the psrfold root. Nothing here writes; the database
is opened ``mode=ro`` per request (cheap, no long-lived handle to go stale
when the service rewrites it).

Routes (Blueprint ``psrfold``, registered from app.py):

  /pulsars                       planned transits (plan.json) + transits table,
                                 newest first (?psr=, ?limit=)
  /pulsars/<job_id>              one transit: plot + DB row + result.json
  /pulsars/img/<job_id>.png      the transit's plot.png (path from the DB,
                                 must resolve under the psrfold root)
  /pulsars/ppdot/<job_id>.png    the transit's P-Pdot optimisation figure
  /pulsars/par/<job_id>.par      the ephemeris the fold used (psr.par; text,
                                 ?download=1 saves it as <PSR>.par)
  /pulsars/history/<psr>         one pulsar's transits over time
  /pulsars/history/<psr>/plot.png  S/N and efficiency vs date (two panels)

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
import re
import sqlite3
import time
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
PLAN_STALE_S = 600.0          # the service rewrites plan.json every 30-60 s
PLAN_MATCH_DAYS = 0.02        # planned transit <-> DB row: same psr, transit within ~29 min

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


def fetch_transits(psr: Optional[str] = None, limit: int = 500) -> list[dict]:
    if psr:
        return _query(f"SELECT * FROM transits WHERE psr = ? {_ORDER} LIMIT ?",
                      (psr, int(limit)))
    return _query(f"SELECT * FROM transits {_ORDER} LIMIT ?", (int(limit),))


def fetch_transit(job_id: str) -> Optional[dict]:
    rows = _query("SELECT * FROM transits WHERE job_id = ?", (job_id,))
    return rows[0] if rows else None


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
    return {
        "job_id": str(row.get("job_id") or ""),
        "psr": str(row.get("psr") or ""),
        "utc": utc_str(row),
        "dm": fmt(row.get("dm_cat"), ".2f"),
        "p0_ms": DASH if math.isnan(p0) else f"{p0 * 1e3:.3f}",
        "s1400": fmt(row.get("s1400_mjy"), ".2f"),
        "state": state,
        "state_cls": state if state in STATES else "unknown",
        "snr": fmt(row.get("snr"), ".1f"),
        "snr_expected": fmt(row.get("snr_expected"), ".1f"),
        "efficiency": fmt(row.get("efficiency"), ".2f"),
        "tobs": DASH if math.isnan(tobs) else f"{tobs:.0f}",
        "flags": _flags(row),
        "notes": str(row.get("notes") or ""),
        "has_plot": bool(row.get("plot_path") or row.get("result_path")),
        "has_par": product_file(row, "psr.par") is not None,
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
    ended yet (ended ones are in the DB table below), joined to its DB state."""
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
        "rows": [],
    }
    for t in plan.get("transits") or []:
        if not isinstance(t, dict):
            continue
        if psr and psr not in (str(t.get("psr")), str(t.get("psr_name"))):
            continue
        start, stop = _mjd_unix(t.get("mjd_start")), _mjd_unix(t.get("mjd_stop"))
        post = _mjd_unix(t.get("mjd_post"))
        if not math.isnan(stop) and stop <= now_unix:
            continue
        row = match_db_row(t, db_rows)
        if row is not None:
            state = str(row.get("state") or "unknown")
        elif not posting:
            state = "waiting"
        elif not math.isnan(post) and now_unix >= post:
            state = "posting"
        else:
            state = "planned"
        if not math.isnan(start) and now_unix < start:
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
        p0 = _num(t.get("p0_s"))
        flags = [n for k, n in (("low_dm", "low DM"), ("binary", "binary")) if t.get(k)]
        v["rows"].append({
            "psr": str(t.get("psr") or ""),
            "name": str(t.get("psr_name") or ""),
            "utc": (mjd_to_dt(t.get("mjd_transit")).strftime("%Y-%m-%d %H:%M:%S")
                    if mjd_to_dt(t.get("mjd_transit")) else DASH),
            "window": f"{_hms(t.get('mjd_start'))}–{_hms(t.get('mjd_stop'))}",
            "dur_min": fmt(_num(t.get("duration_s")) / 60.0, ".1f"),
            "when": when,
            "in_progress": not math.isnan(start) and start <= now_unix,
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


def _plan_for_page(psr: Optional[str]) -> tuple[Optional[dict], str]:
    plan, note = read_plan()
    if plan is None:
        return None, note
    now = time.time()
    try:
        recent = fetch_recent(now / 86400.0 + 40587.0 - 1.0)
    except DbUnavailable:
        recent = []
    except Exception:                                         # noqa: BLE001
        LOG.exception("pulsars: DB read for the plan failed")
        recent = []
    try:
        return plan_view(plan, recent, now, psr), ""
    except Exception as exc:                                  # noqa: BLE001
        LOG.exception("pulsars: plan view failed")
        return None, f"plan could not be shown: {exc}"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


def _limit() -> int:
    try:
        return max(1, min(int(request.args.get("limit", 500)), 5000))
    except ValueError:
        return 500


@bp.route("/pulsars")
def pulsars_index():
    psr = (request.args.get("psr") or "").strip() or None
    error, rows, counts = "", [], {}
    try:
        rows = [view_row(r) for r in fetch_transits(psr, _limit())]
        counts = state_counts()
    except DbUnavailable as exc:
        error = str(exc)
    except Exception as exc:                                  # noqa: BLE001
        LOG.exception("pulsars: DB read failed")
        error = f"database read failed: {exc}"
    plan, plan_note = _plan_for_page(psr)
    resp = make_response(render_template(
        "pulsars.html", active_tab="pulsars", rows=rows, counts=counts,
        states=STATES, error=error, psr=psr, db=db_path(), plan=plan,
        plan_note=plan_note, plan_file=plan_path()))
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
        v=view_row(row), plot_ok=plot_file(row) is not None,
        ppdot_ok=product_file(row, "ppdot.png") is not None,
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


@bp.route("/pulsars/par/<job_id>.par")
def pulsar_par(job_id: str):
    row = _row_or_404(job_id)
    q = product_file(row, "psr.par")
    if q is None:
        abort(404)
    name = re.sub(r"[^A-Za-z0-9+._-]", "_", str(row.get("psr") or job_id)) + ".par"
    return send_file(q, mimetype="text/plain", max_age=60, download_name=name,
                     as_attachment=request.args.get("download") == "1")


@bp.route("/pulsars/history/<psr>")
def pulsar_history(psr: str):
    error, rows = "", []
    try:
        rows = [view_row(r) for r in fetch_transits(psr, 5000)]
    except DbUnavailable as exc:
        error = str(exc)
    resp = make_response(render_template(
        "pulsar_history.html", active_tab="pulsars", psr=psr, rows=rows,
        error=error))
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@bp.route("/pulsars/history/<psr>/plot.png")
def pulsar_history_png(psr: str):
    try:
        rows = fetch_transits(psr, 5000)
    except DbUnavailable:
        rows = []
    buf = render_history_png(psr, rows)
    resp = send_file(io.BytesIO(buf), mimetype="image/png", max_age=0)
    resp.headers["Cache-Control"] = "no-store"
    return resp


# ---------------------------------------------------------------------------
# History chart (server-side matplotlib; one quantity per axis)
# ---------------------------------------------------------------------------

INK, INK2, GRID, SPINE = "#191919", "#666666", "#ebebeb", "#bdbdbd"
DATA, DATA_LIGHT = "#257de0", "#9c9c9c"


def _style(ax, title: str) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SPINE)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=8, width=0.6, length=3)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=9.5, color=INK, pad=4,
                 fontweight="semibold")


def render_history_png(psr: str, rows: list[dict]) -> bytes:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    from matplotlib.figure import Figure

    pts = []
    for r in rows:
        dt = mjd_to_dt(r.get("mjd_transit"))
        if dt is None:
            continue
        pts.append((dt, _num(r.get("snr")), _num(r.get("snr_expected")),
                    _num(r.get("efficiency"))))
    pts.sort(key=lambda p: p[0])

    fig = Figure(figsize=(10.0, 5.6), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2, sharex=ax1)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.1, hspace=0.38)
    _style(ax1, "S/N per transit")
    _style(ax2, "efficiency (measured / expected S/N)")
    ax1.set_ylabel("S/N", fontsize=9, color=INK)
    ax2.set_ylabel("efficiency", fontsize=9, color=INK)

    def series(i):
        xs = [p[0] for p in pts if not math.isnan(p[i])]
        ys = [p[i] for p in pts if not math.isnan(p[i])]
        return xs, ys

    have, top = False, 1.0
    xs, ys = series(2)
    if xs:
        ax1.plot(xs, ys, ls="none", marker="o", ms=6, mfc="white",
                 mec=DATA_LIGHT, mew=1.2, label="expected", zorder=3)
        have, top = True, max(top, max(ys))
    xs, ys = series(1)
    if xs:
        ax1.plot(xs, ys, ls="none", marker="o", ms=6, color=DATA,
                 mec="white", mew=0.8, label="measured", zorder=4)
        have, top = True, max(top, max(ys))
    if have:
        ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8,
                   frameon=False, ncol=2, labelcolor=INK, borderaxespad=0.2)
        ax1.set_ylim(0, top * 1.15)
    xs, ys = series(3)
    if xs:
        ax2.axhline(1.0, color=DATA_LIGHT, lw=0.8, ls=(0, (3, 2)), zorder=2)
        ax2.plot(xs, ys, ls="none", marker="o", ms=6, color=DATA, mec="white",
                 mew=0.8, zorder=4)
        ax2.set_ylim(0, max(1.15, max(ys) * 1.15))
    elif have:
        ax2.text(0.5, 0.5, "no efficiency values", transform=ax2.transAxes,
                 ha="center", va="center", fontsize=9, color=INK2)
    if not pts or not have:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "no folded transits yet", transform=ax.transAxes,
                    ha="center", va="center", fontsize=9, color=INK2)
    else:
        loc = AutoDateLocator()
        ax2.xaxis.set_major_locator(loc)
        ax2.xaxis.set_major_formatter(ConciseDateFormatter(loc))
        ax1.tick_params(labelbottom=False)
        t_lo, t_hi = pts[0][0], pts[-1][0]
        pad = max((t_hi - t_lo) * 0.05, timedelta(hours=12))
        ax2.set_xlim(t_lo - pad, t_hi + pad)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor="white")
    return buf.getvalue()
