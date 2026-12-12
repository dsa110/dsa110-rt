"""Slow transients tab: candidates of the slow-transient imaging search (docs/slowtrans/DESIGN.md §Web).

Blueprint ``slowtrans``; served standalone on port 5779 by ``slowtrans_app.py`` until it is registered in
dsa_monitor (``app.register_blueprint(slowtrans_pages.bp)``). Needs ``dsart.slowtrans`` importable
(PYTHONPATH=<checkout>/src) and the config (DSART_SLOWTRANS_CONFIG, else configs/slowtrans.yaml of the checkout).

Routes
  GET  /slowtrans                        status bar + Start/Stop + the latest 10 candidates as cards
                                         (?inj=1 includes the hourly synthetic injections)
  GET  /slowtrans/search                 filter: from/to (UTC), snr_min/snr_max, w=13|26|52|103 (repeat), ra/dec
                                         (sexagesimal or deg) + radius (arcmin), label (repeat), inj, sort,
                                         stokes=I|V|all (default all)
  GET  /slowtrans/cand/<id or name>      full card, every event with its products, label/note history,
                                         also seen at this position, chunk links
  GET  /slowtrans/chunks                 last ~200 chunks (?n=, ?status=)
  GET  /slowtrans/chunk/<stamp|key>      one chunk: DB row, chunk.json, its events (I and V; <key>_V = the same page)
  GET  /slowtrans/ev/<event_id>/<kind>   a product of an event (panels | lc | sblc | spec | npz ...), from the
                                         event's bundle dir (or its saved copy); only under h23.products/saved
  GET  /slowtrans/file/<products|saved>/<path>  any product file under those roots (path-traversal safe)
  POST /slowtrans/control                {"state": "running"|"stopped"}  (db.set_pipeline_state)
  POST /slowtrans/cand/<id>/label        {"label": ...}                    (db.set_label)
  POST /slowtrans/cand/<id>/note         {"note": ...}                     (db.set_note)
  POST /slowtrans/cand/<id>/save         hard-link the raw data (saving.save_candidate)
  POST /slowtrans/cand/<id>/unsave       remove saved/<name>/ (saving.unsave_candidate)

No astrophysical vetoes (user decision 2026-12-07). Instrumental auto-reject tests (narrow-band, not in the
visibilities) drop failing events on h20 before they reach the DB (spectra.event_checks; <bundle>/rejected.json), so
nothing here needs hiding. Every stored event is a normal candidate; the per-event annotations "nvss"
(nearest NVSS source), "near_bright" (a > 3 Jy apparent source within 15') and "arm" (the event lies on the
cross-shaped PSF arm of a > 0.3 Jy apparent source of its chunk; computed here from chunk.json bright_sources so
older events get it too) and "track" (the event is one of >= 4 events of its chunk on a straight constant-velocity
line: satellites and their grating-lobe ghosts; group.find_tracks, computed here) and "planet" (the Moon / a planet
within 5′: planets are kept and labelled, user decision 2026-12-07; group.planet_near, computed here for older
events) are shown so the user can judge variable known sources and bright-source residuals. Only test injections (candidate.injection=1) are hidden by default.

Stokes V (2026-12-12): V candidates (stokes='V', names SV...) are listed with the I ones (filter stokes=I|V), with a
V badge and the sign of V (S/N is |V|/sigma). Every candidate lists the OTHER-Stokes candidates within
stokes_v.assoc_r_arcmin (2') at any time, those overlapping in time (same chunk or within 10 min) first and marked
(db.stokes_associations); "earlier within" and "also seen" stay within one Stokes.

POSTs require a JSON body (a cross-site HTML form cannot send one without a CORS preflight). The DB is opened per
request (WAL; every write is one short transaction).
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import json
import logging
import math
import os
import statistics
from typing import Any, Optional

from urllib.parse import parse_qsl

import numpy as np
from flask import Blueprint, abort, jsonify, render_template, request, send_file, url_for
from werkzeug.datastructures import MultiDict

from dsart.slowtrans import common, db, group, saving, spectra

LOG = logging.getLogger(__name__)
bp = Blueprint("slowtrans", __name__)

DASH = "–"
LABEL_TEXT = {"unreviewed": "unreviewed", "real": "real?", "rfi": "RFI", "sidelobe": "sidelobe",
              "artefact": "artefact", "known_variable": "known variable"}
LABEL_BUTTONS = [("real", "Real?"), ("rfi", "RFI"), ("sidelobe", "Sidelobe"), ("artefact", "Artefact"),
                 ("known_variable", "Known variable")]
STATUS_ORDER = ("done", "failed", "skipped_sun", "skipped_ateam", "skipped_slew", "skipped_lag", "incomplete", "stopped", "sent",
                "queued", "seen")
IMG_KINDS = (("panels", "cutouts"), ("lc", "light curve"), ("sblc", "16 sub-band light curves"),
             ("spec", "on / off spectrum"))
SERVE_EXT = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".json": "application/json",
             ".npz": "application/octet-stream", ".txt": "text/plain", ".log": "text/plain", ".csv": "text/csv",
             ".pdf": "application/pdf"}
WINDOWS = (13, 26, 52, 103)                 # 103 s = 8 integrations (Stokes V only for now)
WKEYS = tuple(f"w{w}" for w in WINDOWS)
STOKES_CHOICES = (("all", "I + V"), ("I", "Stokes I"), ("V", "Stokes V"))
ASSOC_OVERLAP_S = 600.0                     # "overlapping in time": same chunk or within 10 min
_CFG: dict = {}


# ----------------------------------------------------------------------------------------------- config / db
def cfg() -> dict:
    """configs/slowtrans.yaml, reloaded when the file changes."""
    p = common.config_path()
    m = os.stat(p).st_mtime
    if _CFG.get("key") != (p, m):
        _CFG.clear()
        _CFG.update(key=(p, m), cfg=common.load_config(p))
    return _CFG["cfg"]


@contextlib.contextmanager
def _db():
    """One connection per request, always closed (sqlite3's own context manager only commits)."""
    con = db.connect(cfg()["h23"]["db"])
    try:
        yield con
    finally:
        con.close()


def _now() -> _dt.datetime:
    return _dt.datetime.now(common.UTC)


def _remote() -> str:
    return (request.headers.get("X-Forwarded-For") or request.remote_addr or "")[:100]


# ----------------------------------------------------------------------------------------------- formatting
def _num(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def fmt(x: Any, spec: str = ".1f") -> str:
    v = _num(x)
    return DASH if math.isnan(v) else format(v, spec)


def fmt_ra(deg: Any) -> str:
    v = _num(deg)
    if math.isnan(v):
        return DASH
    s = round((v % 360.0) / 15.0 * 3600.0, 1)
    if s >= 86400.0:
        s -= 86400.0
    h, rem = divmod(s, 3600.0)
    m, sec = divmod(rem, 60.0)
    return f"{int(h):02d}:{int(m):02d}:{sec:04.1f}"


def fmt_dec(deg: Any) -> str:
    v = _num(deg)
    if math.isnan(v):
        return DASH
    sign = "-" if v < 0 else "+"
    s = round(abs(v) * 3600.0)
    d, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{sign}{int(d):02d}:{int(m):02d}:{int(sec):02d}"


def fmt_utc(s: Optional[str], seconds: bool = True) -> str:
    if not s:
        return DASH
    try:
        t = common.parse_utc(s)
    except ValueError:
        return str(s)
    return t.strftime("%Y-%m-%d %H:%M:%S" if seconds else "%Y-%m-%d %H:%M")


def fmt_age(sec: Optional[float]) -> str:
    if sec is None or math.isnan(sec):
        return DASH
    sec = max(0.0, sec)
    if sec < 90:
        return f"{sec:.0f} s"
    if sec < 5400:
        return f"{sec / 60:.0f} min"
    if sec < 2 * 86400:
        return f"{sec / 3600:.1f} h"
    return f"{int(sec // 86400)} d {int(sec % 86400 // 3600)} h"


def fmt_gb(b: Any) -> str:
    v = _num(b)
    return DASH if math.isnan(v) else f"{v / 1e9:.1f} GB"


def _age_s(utc: Optional[str], now: _dt.datetime) -> Optional[float]:
    if not utc:
        return None
    try:
        return (now - common.parse_utc(utc)).total_seconds()
    except ValueError:
        return None


def _jl(s: Any) -> list:
    if isinstance(s, list):
        return s
    try:
        v = json.loads(s or "[]")
        return v if isinstance(v, list) else []
    except (TypeError, ValueError):
        return []


def _jd(s: Any) -> dict:
    if isinstance(s, dict):
        return s
    try:
        v = json.loads(s or "{}")
        return v if isinstance(v, dict) else {}
    except (TypeError, ValueError):
        return {}


def hhmm(utc: Optional[str]) -> str:
    try:
        return common.parse_utc(utc).strftime("%H:%M UTC") if utc else ""
    except ValueError:
        return ""


def stokes_badge(stokes: Any, sign: Any = None, signs: Any = None) -> Optional[str]:
    """'V+' / 'V−' / 'V±' (events of both signs) / 'V' (sign unknown) for a V candidate or event, None for I."""
    if (stokes or "I") != "V":
        return None
    ss = {int(x) for x in (signs or []) if x in (1, -1)}
    if len(ss) > 1:
        return "V±"
    sg = sign if sign in (1, -1) else (next(iter(ss)) if ss else None)
    return "V+" if sg == 1 else ("V−" if sg == -1 else "V")


def stokes_title(badge: Optional[str]) -> str:
    return {"V+": "Stokes V, positive (V > 0); S/N = |V|/σ", "V−": "Stokes V, negative (V < 0); S/N = |V|/σ",
            "V±": "Stokes V, events of both signs; S/N = |V|/σ"}.get(badge or "", "Stokes V; S/N = |V|/σ")


def fmt_dt(sec: Any) -> str:
    """Signed time offset: '+3 min', '−2.1 h', '+4 d 3 h'."""
    v = _num(sec)
    if math.isnan(v):
        return DASH
    return ("−" if v < 0 else "+") + fmt_age(abs(v))


def assoc_r_arcmin(c: dict) -> float:
    try:
        r = float((c.get("stokes_v") or {}).get("assoc_r_arcmin", 2.0))
        return r if r > 0 else 2.0
    except (TypeError, ValueError):
        return 2.0


def assoc_items(hits: list) -> list:
    """db.stokes_associations entries -> template dicts."""
    out = []
    for h in hits or []:
        b = stokes_badge(h.get("stokes"), h.get("sign")) or "I"
        out.append(dict(id=h["id"], name=h["name"], stokes=h.get("stokes") or "I", badge=b,
                        utc=fmt_utc(h["utc_peak"], seconds=False), sep=fmt(h["sep_arcmin"], ".2f"),
                        dt=fmt_dt(h["dt_s"]), overlap=bool(h["overlap"]), snr=fmt(h["snr"]),
                        s_true=fmt(h.get("s_true_mjy")), label=h["label"],
                        label_text=LABEL_TEXT.get(h["label"], h["label"]), injection=bool(h["injection"]),
                        url=url_for("slowtrans.cand_page", ref=str(h["id"]))))
    return out


def associations(con, c: dict, cands: list, include_injections: bool) -> dict:
    """{cand id: [assoc_items]} of the other-Stokes candidates within stokes_v.assoc_r_arcmin (any time)."""
    try:
        hits = db.stokes_associations(con, cands, assoc_r_arcmin(c), ASSOC_OVERLAP_S, include_injections)
    except Exception:                                   # annotation only: never break a page
        LOG.exception("Stokes association failed")
        return {}
    return {k: assoc_items(v) for k, v in hits.items()}


# ----------------------------------------------------------------------------------------------- status bar
def status_view(con, c: dict, now: _dt.datetime) -> dict:
    ps = db.pipeline_state(con)
    if not isinstance(ps, dict):
        ps = {"state": str(ps)}
    v: dict = dict(pipeline=ps, running=ps.get("state") == "running")

    # feeder heartbeat (written by the feeder every poll; optional)
    fd = db.get_control(con, "feeder")
    poll = float((c.get("feeder") or {}).get("poll_s", 30))
    if isinstance(fd, dict):
        age = _age_s(fd.get("utc"), now)
        workers = fd.get("workers") or []
        # the feeder forwards h20's state/workers.json: {"workers": {id: {key, step, since, ...}}, "queue": {...}, ...}
        if isinstance(workers, dict) and isinstance(workers.get("workers"), dict):
            workers = [dict(w, id=k) for k, w in sorted(workers["workers"].items())]
        elif isinstance(workers, dict):
            workers = [workers]
        wtxt = []
        for w in workers:
            if isinstance(w, dict) and "step" in w:
                busy = w.get("key") and w.get("step") not in (None, "idle")
                wtxt.append(f"w{w.get('id', '?')}: " + (f"{w.get('step')} {str(w.get('key'))[-6:]}" if busy else "idle"))
            elif isinstance(w, dict):
                wtxt.append(" ".join(f"{k}={w[k]}" for k in list(w)[:5]))
            else:
                wtxt.append(str(w))
        v["feeder"] = dict(present=True, age=fmt_age(age), stale=(age is None or age > max(180.0, 6 * poll)),
                           queue=fd.get("h20_queue"), workers=wtxt, last_error=fd.get("last_error"),
                           utc=fd.get("utc"), vqueue=(fd.get("h20_vqueue") if fd.get("stokes_v") else None))
    else:
        fd = {}
        v["feeder"] = dict(present=False)

    # last processed chunk + lag; calibration falls back to it when the feeder heartbeat has none
    last = db.rows(con, "SELECT * FROM chunk WHERE status IN ('done','failed') ORDER BY stamp DESC LIMIT 1")
    last = last[0] if last else None
    newest = db.rows(con, "SELECT stamp, status FROM chunk ORDER BY stamp DESC LIMIT 1")
    if last:
        end = common.parse_utc(last["stamp"]) + _dt.timedelta(seconds=common.CHUNK_S)
        v["last"] = dict(stamp=last["stamp"], key=common.stamp_key(last["stamp"]),
                         time=common.parse_utc(last["stamp"]).strftime("%H:%M:%S UTC"),
                         date=last["stamp"][:10], status=last["status"],
                         lag=fmt_age((now - end).total_seconds()), t_proc=fmt(last["t_proc_s"], ".0f"),
                         lag_s=(now - end).total_seconds())
    else:
        v["last"] = None
    v["newest"] = newest[0] if newest else None

    bcal = fd.get("bcal") or (last or {}).get("bcal")
    bcal_dec = fd.get("bcal_dec", (last or {}).get("bcal_dec"))
    pt_dec = fd.get("pointing_dec", (last or {}).get("dec_pointing"))
    warn_deg = float((c.get("calibration") or {}).get("warn_dec_offset_deg", 2.0))
    off = abs(_num(bcal_dec) - _num(pt_dec))
    v["cal"] = dict(bcal=bcal, age=(fmt(fd.get("bcal_age_h"), ".1f") + " h") if fd.get("bcal_age_h") is not None else None,
                    bcal_dec=fmt(bcal_dec, "+.2f"), pt_dec=fmt(pt_dec, "+.2f"),
                    offset=fmt(off, ".2f"), warn=(not math.isnan(off) and off > warn_deg), warn_deg=warn_deg,
                    source="feeder" if fd.get("bcal") else ("last chunk" if bcal else None))

    # today's chunks by status
    day0 = now.strftime("%Y-%m-%dT00:00:00")
    cnt = {r["status"]: r["n"] for r in db.rows(con, "SELECT status, COUNT(*) AS n FROM chunk WHERE stamp >= ? "
                                                     "GROUP BY status", (day0,))}
    v["today"] = [(s, cnt[s]) for s in STATUS_ORDER if s in cnt] + sorted((s, n) for s, n in cnt.items()
                                                                          if s not in STATUS_ORDER)
    v["today_total"] = sum(cnt.values())
    vcnt = {r["status"]: r["n"] for r in db.rows(con, "SELECT status, COUNT(*) AS n FROM vchunk WHERE stamp >= ? "
                                                      "GROUP BY status", (day0,))}
    v["vtoday"] = [(s, vcnt[s]) for s in STATUS_ORDER if s in vcnt] + sorted((s, n) for s, n in vcnt.items()
                                                                            if s not in STATUS_ORDER)
    v["v_enabled"] = bool((c.get("stokes_v") or {}).get("enabled"))

    # noise: median over the last hour's processed chunks (else the last chunk)
    h1 = (now - _dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S")
    rs = db.rows(con, "SELECT sigma13, sigma26, sigma52, chunk_json FROM chunk WHERE status='done' AND stamp >= ?",
                 (h1,))
    v["noise_scope"] = f"median of {len(rs)} chunk{'s' if len(rs) != 1 else ''}, last hour"
    if not rs and last and last["status"] == "done":
        rs = [last]
        v["noise_scope"] = f"last chunk ({v['last']['time']})"

    def _med(vals):
        vals = [x for x in (_num(a) for a in vals) if not math.isnan(x)]
        return statistics.median(vals) if vals else float("nan")
    v["noise"] = [fmt(_med([r[k] for r in rs]), ".2f") for k in ("sigma13", "sigma26", "sigma52")]
    tc = [(_jd(r.get("chunk_json")).get("sigma_true_centre_mjy") or {}) for r in rs]
    true = [_med([t.get(k) for t in tc]) for k in ("1", "2", "4")]
    v["noise_true"] = None if all(math.isnan(x) for x in true) else [fmt(x, ".1f") for x in true]

    # injections, last 24 h
    d1 = (now - _dt.timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S")
    r = con.execute("SELECT COUNT(*), COALESCE(SUM(inj_recovered), 0) FROM chunk WHERE injection IS NOT NULL "
                    "AND injection != 'null' AND inj_recovered IS NOT NULL AND stamp >= ?", (d1,)).fetchone()
    n_inj, n_rec = int(r[0]), int(r[1])
    v["inj"] = dict(n=n_inj, rec=n_rec, pct=(f"{100.0 * n_rec / n_inj:.0f}%" if n_inj else DASH))

    # saved raw data
    st = saving.saved_total(con)
    warn_gb = float((c.get("retention") or {}).get("save_warn_gb", 200))
    v["saved"] = dict(n=st["n"], gb=fmt_gb(st["bytes"]), warn=st["bytes"] / 1e9 > warn_gb, warn_gb=warn_gb,
                      root=c["h23"]["saved"])
    v["backfill_min"] = (c.get("feeder") or {}).get("backfill_minutes")
    return v


# ----------------------------------------------------------------------------------------------- cards
def _member_rows(ev: dict) -> list[dict]:
    ms = ev.get("members") or []
    out = []
    for m in ms:
        if not isinstance(m, dict):
            continue
        w = _num(m.get("w"))
        out.append(dict(utc=fmt_utc(m.get("utc")) if m.get("utc") else (f"int {m.get('t')}" if m.get("t") is not None else DASH),
                        width=(f"{w * common.TINT_S:.1f} s" if not math.isnan(w) else DASH),
                        stat=str(m.get("stat", DASH)), snr=fmt(m.get("snr")), mjy=fmt(m.get("mjy")),
                        snr_v=_num(m.get("snr")), sort=(m.get("utc") or "", _num(m.get("t")))))
    if out:
        best = max(range(len(out)), key=lambda i: (out[i]["snr_v"] if not math.isnan(out[i]["snr_v"]) else -1e9))
        out[best]["best"] = True
    out.sort(key=lambda r: (r["sort"][0], r["sort"][1] if not math.isnan(r["sort"][1]) else 0))
    return out


def nvss_text(nv: Any) -> Optional[str]:
    """'near NVSS J1234+1612 (0.4′, 85 mJy)' from events.json "nvss" (dict name / sep_arcmin / flux_mjy)."""
    if not isinstance(nv, dict) or not nv:
        return None
    name = str(nv.get("name") or "?")
    if not name.upper().startswith("NVSS"):
        name = "NVSS " + name
    return f"near {name} ({fmt(nv.get('sep_arcmin'))}′, {fmt(nv.get('flux_mjy'), '.0f')} mJy)"


def bright_text(nb: Any) -> Optional[str]:
    """events.json "near_bright" (a > 3 Jy apparent source within 15', or null) as one line."""
    if not nb:
        return None
    if not isinstance(nb, dict):
        return f"near bright source: {nb}"
    jy = next((nb[k] for k in ("app_jy", "apparent_jy", "flux_jy", "jy") if nb.get(k) is not None), None)
    parts = [f"{fmt(nb.get('sep_arcmin'))}′" if nb.get("sep_arcmin") is not None else None,
             f"{fmt(jy)} Jy apparent" if jy is not None else None]
    extra = ", ".join(x for x in parts if x)
    return f"near bright {nb.get('name') or 'source'}" + (f" ({extra})" if extra else "")


_ARM_CACHE: dict = {}


def chunk_bright(stamp: Optional[str]) -> list:
    """chunk.json bright_sources of a chunk ({name, ra, dec, app_jy (image units)}), cached per stamp."""
    if not stamp:
        return []
    if stamp not in _ARM_CACHE:
        with _db() as con:
            r = db.rows(con, "SELECT chunk_json FROM chunk WHERE stamp=?", (stamp,))
        bs = _jd(r[0]["chunk_json"] if r else None).get("bright_sources") or []
        if not r or not r[0]["chunk_json"]:
            return bs                                   # not ingested yet: do not cache
        if len(_ARM_CACHE) > 2000:
            _ARM_CACHE.clear()
        _ARM_CACHE[stamp] = bs
    return _ARM_CACHE[stamp]


def event_arm(stamp: Optional[str], ra: Any, dec: Any, ev: Optional[dict] = None) -> Optional[dict]:
    """The brightest > group.BRIGHT_ARM_APP_JY source of the chunk whose PSF arm passes through (ra, dec)."""
    ra, dec = _num(ra), _num(dec)
    if math.isnan(ra) or math.isnan(dec):
        return (ev or {}).get("bright_arm")
    try:
        src = [b for b in chunk_bright(stamp) if _num(b.get("app_jy")) > group.BRIGHT_ARM_APP_JY]
        return (group.bright_arm(ra, dec, src)
                or group.near_bright(ra, dec, src, radius_arcmin=group.BRIGHT_ARM_PERP_ARCMIN)
                or (ev or {}).get("bright_arm"))         # h20's own (NVSS-based) arm annotation
    except Exception:                                   # annotation only: never break a page
        LOG.exception("bright-arm annotation failed for %s", stamp)
        return (ev or {}).get("bright_arm")


_TRACK_CACHE: dict = {}


def chunk_tracks(stamp: Optional[str], stokes: str = "I") -> dict:
    """group.find_tracks over a chunk's events of one Stokes (moving sources: satellites and their grating-lobe
    ghosts), {event_id: {track, n, v_deg_min, pa_deg}}, cached per (stamp, stokes) once the chunk is ingested."""
    if not stamp:
        return {}
    stokes = stokes if stokes in ("I", "V") else "I"
    ck = (stamp, stokes)
    if ck not in _TRACK_CACHE:
        with _db() as con:
            rows = db.rows(con, "SELECT event_id, utc_peak, ra, dec, snr FROM event WHERE stamp=? AND stokes=?",
                           (stamp, stokes))
            done = db.rows(con, f"SELECT status FROM {'vchunk' if stokes == 'V' else 'chunk'} WHERE stamp=?", (stamp,))
        evs = []
        for r in rows:
            try:
                evs.append(dict(id=r["event_id"], t_s=common.parse_utc(r["utc_peak"]).timestamp(),
                                ra=float(r["ra"]), dec=float(r["dec"]), snr=float(r["snr"])))
            except (TypeError, ValueError):
                continue
        try:
            tr = group.find_tracks(evs)
        except Exception:                                  # annotation only: never break a page
            LOG.exception("track annotation failed for %s", stamp)
            tr = {}
        if not (done and done[0]["status"] == "done"):
            return tr                                      # not final yet: do not cache
        if len(_TRACK_CACHE) > 2000:
            _TRACK_CACHE.clear()
        _TRACK_CACHE[ck] = tr
    return _TRACK_CACHE[ck]


def track_text(t: Any) -> Optional[str]:
    """'moving: one of 8 events on a 0.57°/min track (PA 33°), satellite-like'."""
    if not isinstance(t, dict) or not t:
        return None
    return (f"moving: one of {t.get('n')} events on a {fmt(t.get('v_deg_min'), '.2f')}°/min track "
            f"(PA {fmt(t.get('pa_deg'), '.0f')}°), satellite-like")


def event_planet(ev: dict, ra: Any, dec: Any, utc: Any) -> Optional[dict]:
    """The Moon / planet at the event (group.planet_near): the h20 value when the event has one (events processed
    after 2026-12-07 ~16:30), else computed here from its peak time and position so older events get the label too."""
    if isinstance(ev, dict) and "planet" in ev:
        return ev.get("planet")
    try:
        t = common.parse_utc(str(utc))
        mjd = t.replace(tzinfo=_dt.timezone.utc).timestamp() / 86400.0 + 40587.0
        return group.planet_near(float(ra), float(dec), mjd)
    except Exception:                                  # noqa: BLE001
        return None


def planet_text(p: Any) -> Optional[str]:
    """'Jupiter (0.2′)'."""
    if not isinstance(p, dict) or not p:
        return None
    return f"{p.get('name')} ({fmt(p.get('sep_arcmin'), '.1f')}′)"


def event_pulsar(ev: dict, ra: Any, dec: Any) -> Optional[dict]:
    """The known pulsar at the event (group.pulsar_near, ATNF bright subset): the h20 value when the event has one
    (events processed after 2026-12-08 ~22:00), else computed here so older events get the label too (user request
    2026-12-08: label known pulsars like planets)."""
    if isinstance(ev, dict) and "pulsar" in ev:
        return ev.get("pulsar")
    try:
        return group.pulsar_near(float(ra), float(dec))
    except Exception:                                  # noqa: BLE001
        return None


def pulsar_text(p: Any) -> Optional[str]:
    """'B1133+16 (J1136+1551, 0.3′, S1400 20 mJy)'."""
    if not isinstance(p, dict) or not p:
        return None
    jn = p.get("jname")
    extra = [x for x in ((jn if jn and jn != p.get("name") else None), f"{fmt(p.get('sep_arcmin'), '.1f')}′",
                         (f"S1400 {fmt(p.get('s1400_mjy'), '.0f')} mJy" if p.get("s1400_mjy") else None),
                         (f"DM {fmt(p.get('dm'), '.1f' if (p.get('dm') or 0) < 100 else '.0f')}" if p.get("dm")
                          else None)) if x]
    return f"{p.get('name')} ({', '.join(extra)})"


_OUTR_CACHE: dict = {}


def event_outriggers(e: dict, ev: dict) -> Optional[dict]:
    """Core / outrigger noise of the event, whether the outrigger images can judge it (spectra.outrigger_check; user
    request 2026-12-08) and its structured-field measurements (spectra.structure_check). The h20 results when stored
    (outriggers: events processed after 2026-12-08 14:11; structure: after ~23:30), else measured here from the event's
    _diag.npz (cached per file)."""
    ch = (ev or {}).get("checks") or {}
    o, st = ch.get("outriggers"), ch.get("structure")
    if not (isinstance(o, dict) and o.get("tested") and isinstance(st, dict)):
        files = (ev or {}).get("files") or {}
        f, bd = files.get("npz"), e.get("bundle_dir")
        if not (files.get("outriggers") and isinstance(f, str) and bd and os.path.basename(f) == f):
            return None
        p = os.path.join(bd, f)
        try:
            key = (p, os.path.getmtime(p))
        except OSError:
            return None
        if key not in _OUTR_CACHE:
            try:
                import numpy as np
                with np.load(p, allow_pickle=False) as z:
                    def im(k):
                        return z[k] if k in z.files and np.ndim(z[k]) == 2 else None
                    core = {k: im(f"core_{k}") for k in ("before", "during", "after", "diff")}
                    outr = {k: im(f"outr_{k}") for k in ("before", "during", "after", "diff")}
                rj = spectra.reject_cfg(cfg())
                o2 = spectra.outrigger_check(core, outr, rj["not_in_outriggers"])
                _OUTR_CACHE[key] = (o2, spectra.structure_check(core, outr, o2, rj["structured_field"]))
            except Exception:                          # noqa: BLE001
                LOG.exception("outrigger noise of %s", p)
                _OUTR_CACHE[key] = (None, None)
            if len(_OUTR_CACHE) > 4000:
                _OUTR_CACHE.clear()
        o2, st2 = _OUTR_CACHE[key]
        if not (isinstance(o, dict) and o.get("tested")):
            o = o2
        if not isinstance(st, dict):
            st = st2
    if not (isinstance(o, dict) and o.get("tested")):
        return None
    md = float(spectra.reject_cfg(cfg())["not_in_outriggers"].get("min_depth", 4.0))
    v = o.get("verdict") or spectra.outrigger_verdict(o.get("depth"), md)
    return dict(verdict=v, cls=(v or "").replace(" ", "-"), text=spectra.outrigger_noise_text(o, md),
                depth=fmt(o.get("depth"), ".1f"), structure=structure_text(st))


def structure_text(st: Any) -> Optional[str]:
    """'steady structure: c2m 2.4×, EW stripe 0.12×, core line 0.10× (of the event flux) → structured (c2m), confirmed
    in the outriggers' (spectra.structure_check)."""
    if not isinstance(st, dict) or not st.get("tested"):
        return None
    verdict = ((f"structured ({', '.join(st.get('why') or [])}), " +
                ("confirmed in the outriggers: kept" if st.get("confirmed") else "NOT confirmed (would be auto-rejected)"))
               if st.get("structured") else "not structured")
    return (f"steady structure: within 2′ {fmt(st.get('c2m'), '.2f')}×, {st.get('stripe_axis') or ''} stripe "
            f"{fmt(st.get('stripe'), '.2f')}×, core E–W line {fmt(st.get('core_line'), '.2f')}× the event flux → {verdict}")


def gain_text(g: Any) -> Optional[dict]:
    """The field-wide gain test (spectra.field_gain_check; a label only, user request 2026-12-08)."""
    if not isinstance(g, dict) or not g.get("tested"):
        return None
    pct = lambda v: "–" if v is None else f"{100 * v:+.0f}"   # noqa: E731
    err = "–" if g.get("frac_err") is None else f"{100 * g['frac_err']:.0f}"
    txt = (f"{g.get('n_src')} unpeeled field sources stepped {pct(g.get('frac'))} ± {err} % "
           f"({fmt(g.get('frac_snr'), '+.1f')}σ) in the event's planes")
    if (g.get("app_ev_mjy") or 0) > 0:
        txt += (f"; × the {fmt(g.get('app_ev_mjy'), '.0f')} mJy (app.) NVSS source at the event predicts "
                f"{fmt(g.get('pred_mjy'), '+.1f')} of its {fmt(g.get('obs_mjy'), '+.1f')} mJy step "
                f"({fmt(100 * g['explain'] if g.get('explain') is not None else None, '.0f')} %)")
    else:
        txt += "; no NVSS source at the event, so a gain change cannot make it"
    return dict(glitch=bool(g.get("glitch")), text=txt, frac=pct(g.get("frac")))


def arm_text(a: Any) -> Optional[str]:
    """'on N-S PSF arm of J054046+172839 (0.71 Jy app., 0.75° along, 2.1′ off)' / 'on J0540+1728 itself'."""
    if not isinstance(a, dict) or not a:
        return None
    name = a.get("name") or "source"
    if "axis" not in a:
        return f"at bright {name} ({fmt(a.get('app_jy'))} Jy app., {fmt(a.get('sep_arcmin'))}′)"
    ax = "N–S" if a.get("axis") == "ns" else "E–W"
    return (f"on {ax} PSF arm of {name} ({fmt(a.get('app_jy'))} Jy app., {fmt(a.get('along_deg'))}° along, "
            f"{fmt(a.get('perp_arcmin'))}′ off)")


def event_view(e: dict) -> dict:
    ev = e.get("ev") or {}
    files = ev.get("files") or {}
    imgs = []
    for k, title in IMG_KINDS:
        if isinstance(files.get(k), str):
            imgs.append(dict(kind=k, title=title,
                             url=url_for("slowtrans.ev_file", event_id=e["event_id"], kind=k)))
    extra = [dict(kind=k, name=f, url=url_for("slowtrans.ev_file", event_id=e["event_id"], kind=k))
             for k, f in files.items() if isinstance(f, str) and k not in dict(IMG_KINDS)]
    wins = [round(_num(w)) for w in _jl(e.get("windows")) if not math.isnan(_num(w))]
    stokes = e.get("stokes") or "I"
    vb = stokes_badge(stokes, e.get("sign"))
    return dict(event_id=e["event_id"], stamp=e["stamp"], stamp_key=common.stamp_key(e["stamp"]) if e["stamp"] else "",
                stokes=stokes, sign=e.get("sign"), vbadge=vb, vtitle=stokes_title(vb) if vb else "",
                utc=fmt_utc(e["utc_peak"]), utc_start=fmt_utc(e["utc_start"]), utc_end=fmt_utc(e["utc_end"]),
                snr=fmt(e["snr"]), s_true=fmt(e["s_true_mjy"]), s_app=fmt(e["s_app_mjy"]),
                window=fmt(e["window_s"]), duration=fmt(e["duration_s"]), stat=e["stat"] or DASH,
                windows=", ".join(f"{w} s" for w in wins) or DASH, r_deg=fmt(e["r_deg"], ".2f"),
                pb=fmt(e["pb"], ".2f"), ra=fmt_ra(e["ra"]), dec=fmt_dec(e["dec"]),
                ra_deg=fmt(e["ra"], ".4f"), dec_deg=fmt(e["dec"], "+.4f"),
                injection=bool(e["injection"]), n_det=ev.get("n_det", len(ev.get("members") or [])),
                nvss=nvss_text(ev.get("nvss")), near_bright=bright_text(ev.get("near_bright")),
                arm=arm_text(event_arm(e["stamp"], e["ra"], e["dec"], ev)),
                track=track_text(chunk_tracks(e["stamp"], stokes).get(e["event_id"])),
                planet=planet_text(event_planet(ev, e["ra"], e["dec"], e["utc_peak"])),
                pulsar=pulsar_text(event_pulsar(ev, e["ra"], e["dec"])), outr=event_outriggers(e, ev),
                gain=gain_text(ev.get("field_gain")),
                members=_member_rows(ev), imgs=imgs, extra=extra, snr_v=_num(e["snr"]))


def card_view(con, c: dict, cand: dict, idx: Optional[saving.CorrIndex], now: _dt.datetime,
              events: Optional[list] = None, assoc: Optional[list] = None) -> dict:
    events = events if events is not None else db.events_of(con, cand["id"])
    evs = [event_view(e) for e in events]
    best = next((e for e in evs if e["event_id"] == cand.get("best_event")), None) or \
        (max(evs, key=lambda e: -1e9 if math.isnan(e["snr_v"]) else e["snr_v"]) if evs else None)
    wins = [w for w, k in zip(WINDOWS, WKEYS) if cand.get(k)]
    stamps = saving.cand_stamps(cand)
    stokes = cand.get("stokes") or "I"
    vb = stokes_badge(stokes, cand.get("sign"), [e.get("sign") for e in evs])
    sv = saving.save_row(con, cand["id"])
    plan = saving.plan(cand, idx)
    dv = saving.deadline_view(plan, now)
    saved = None
    if sv:
        grown = sorted(set(stamps) - set(_jl(sv.get("stamps"))))
        saved = dict(n_files=sv.get("n_files"), gb=fmt_gb(sv.get("bytes")), utc=fmt_utc(sv.get("requested_utc"), False),
                     grown=grown, dir=sv.get("target_dir"), error=sv.get("error"),
                     manifest=(url_for("slowtrans.any_file", area="saved",
                                       relpath=os.path.basename(sv["target_dir"].rstrip("/")) + "/manifest.json")
                               if sv.get("target_dir") else None))
    n_det = sum(int(e["n_det"] or 0) for e in evs)
    last_fail = None
    if not sv:
        r = con.execute("SELECT requested_utc, error FROM save WHERE cand_id=? AND status='failed' ORDER BY id DESC "
                        "LIMIT 1", (cand["id"],)).fetchone()
        if r is not None:
            last_fail = dict(utc=fmt_utc(r[0], False), error=r[1])
    return dict(
        id=cand["id"], name=cand["name"], label=cand.get("label") or "unreviewed",
        label_text=LABEL_TEXT.get(cand.get("label") or "unreviewed", cand.get("label")),
        note=cand.get("note") or "", note_saved=hhmm(cand.get("note_utc")) if cand.get("note_utc") else "",
        label_utc=fmt_utc(cand.get("label_utc"), False) if cand.get("label_utc") else "",
        utc=fmt_utc(cand.get("utc_peak")), utc_first=fmt_utc(cand.get("utc_first")),
        utc_last=fmt_utc(cand.get("utc_last")),
        ra=fmt_ra(cand.get("ra")), dec=fmt_dec(cand.get("dec")), ra_deg=fmt(cand.get("ra"), ".4f"),
        dec_deg=fmt(cand.get("dec"), "+.4f"), snr=fmt(cand.get("snr")), s_true=fmt(cand.get("s_true_mjy")),
        s_app=fmt(cand.get("s_app_mjy")), duration=fmt(cand.get("duration_s")), window=fmt(cand.get("window_s")),
        wins=wins, n_events=cand.get("n_events") or len(evs), n_det=n_det, stamps=stamps,
        stamp_keys=[(s, common.stamp_key(s)) for s in stamps],
        injection=bool(cand.get("injection")), planet=(best or {}).get("planet"),
        pulsar=(best or {}).get("pulsar"), glitch=any((e.get("gain") or {}).get("glitch") for e in evs),
        best=best, events=evs, saved=saved, save_fail=last_fail,
        plan=dict(n_chunks=plan["n_chunks"], gb=fmt_gb(plan["bytes"]), n_files=len(plan["files"]),
                  missing=plan["missing_stamps"], before=plan["before"], after=plan["after"]),
        dl=dv, url=url_for("slowtrans.cand_page", ref=str(cand["id"])),
        stokes=stokes, other_stokes=("I" if stokes == "V" else "V"), vbadge=vb, vtitle=stokes_title(vb) if vb else "",
        assoc=assoc or [], assoc_r=fmt(assoc_r_arcmin(c), "g"), assoc_n_overlap=sum(1 for a in assoc or [] if a["overlap"]),
    )


def _cards(con, c: dict, cands: list, now: _dt.datetime, include_injections: bool = True) -> list:
    idx = saving.CorrIndex.for_candidates(c["h23"]["corr_dir"], cands)
    assoc = associations(con, c, cands, include_injections)
    return [card_view(con, c, cd, idx, now, assoc=assoc.get(cd["id"])) for cd in cands]


# ----------------------------------------------------------------------------------------------- pages
@bp.route("/slowtrans")
def index():
    c = cfg()
    now = _now()
    inc_i = request.args.get("inj") == "1"
    with _db() as con:
        st = status_view(con, c, now)
        cands = db.latest_candidates(con, 10, include_vetoed=True, include_injections=inc_i)
        cards = _cards(con, c, cands, now, include_injections=inc_i)
        n_inj = con.execute("SELECT COUNT(*) FROM candidate WHERE injection=1").fetchone()[0]
    return render_template("slowtrans.html", active_tab="slowtrans", st=st, cards=cards, inc_i=inc_i,
                           now=now.strftime("%Y-%m-%d %H:%M:%S UTC"), labels=LABEL_BUTTONS, n_inj=n_inj)


def _search_args(a) -> tuple[dict, list]:
    """Parse /slowtrans/search GET parameters -> (kwargs for db.search_candidates, errors)."""
    kw: dict = {}
    errs: list = []
    for k, dst in (("from", "t0"), ("to", "t1")):
        s = (a.get(k) or "").strip()
        if s:
            try:
                t = common.parse_utc(s)
                if dst == "t1" and len(s) <= 10:          # a bare date means the whole day
                    t += _dt.timedelta(days=1) - _dt.timedelta(seconds=1)
                kw[dst] = t.strftime("%Y-%m-%dT%H:%M:%S")
            except ValueError:
                errs.append(f"cannot parse {k} time {s!r} (use YYYY-MM-DD[ HH:MM[:SS]])")
    for k in ("snr_min", "snr_max"):
        s = (a.get(k) or "").strip()
        if s:
            try:
                kw[k] = float(s)
            except ValueError:
                errs.append(f"{k} must be a number")
    ws = [int(w) for w in a.getlist("w") if w.strip().isdigit() and int(w) in WINDOWS]
    if ws:
        kw["windows"] = ws
    ra_s, dec_s = (a.get("ra") or "").strip(), (a.get("dec") or "").strip()
    if ra_s or dec_s:
        try:
            ra, dec = common.parse_ra(ra_s), common.parse_dec(dec_s)
            if not (0.0 <= ra < 360.0 and -90.0 <= dec <= 90.0):
                raise ValueError
            rad = float((a.get("radius") or "").strip() or 5.0)
            if rad <= 0:
                raise ValueError
            kw.update(ra=ra, dec=dec, radius_deg=rad / 60.0)
        except ValueError:
            errs.append("cone search needs RA (HH:MM:SS or deg), Dec (±DD:MM:SS or deg) and a radius > 0 (arcmin)")
    ls = [x for x in a.getlist("label") if x in db.LABELS]
    if ls:
        kw["labels"] = ls
    st = (a.get("stokes") or "").strip().upper()
    if st in ("I", "V"):
        kw["stokes"] = st
    kw["include_vetoed"] = True                       # no auto-vetoes: never hide anything but injections
    kw["include_injections"] = a.get("inj") == "1"
    return kw, errs


PREV_R_ARCMIN = 2.0                 # default radius of the list's "earlier within" column (user request 2026-12-10)
LIST_LIMIT = 500


def _list(con, a) -> tuple[list, dict, list, str]:
    """The candidate list a search URL's arguments select, in display order: (rows, kw, errs, sort). Shared by the
    list page and the candidate page's previous / next navigation, so both walk the same list."""
    kw, errs = _search_args(a)
    sort = a.get("sort", "time")
    res = [] if errs else db.search_candidates(con, limit=LIST_LIMIT, **kw)
    if sort == "snr":
        res.sort(key=lambda r: -(r["snr"] or 0.0))
    return res, kw, errs, sort


def _prev_r(a) -> float:
    try:
        r = float((a.get("prev_r") or "").strip() or PREV_R_ARCMIN)
        return r if 0 < r <= 60 else PREV_R_ARCMIN
    except ValueError:
        return PREV_R_ARCMIN


def earlier_within(con, res: list, radius_arcmin: float, include_injections: bool) -> dict:
    """{cand id: [earlier candidates OF THE SAME STOKES within radius_arcmin of it, nearest first]} for the listed
    candidates, over the WHOLE database (any label; injections only when the list includes them). The other Stokes
    is listed by associations()."""
    allc = db.rows(con, "SELECT id, name, ra, dec, utc_peak, label, injection, snr, stokes FROM candidate"
                   + ("" if include_injections else " WHERE injection=0"))
    if not allc or not res:
        return {}
    ra = np.array([c["ra"] for c in allc], float)
    dec = np.array([c["dec"] for c in allc], float)
    t = np.array([c["utc_peak"] or "" for c in allc])
    stk = np.array([c["stokes"] or "I" for c in allc])
    out = {}
    for r in res:
        if r.get("ra") is None or r.get("dec") is None:
            continue
        near = (np.abs(dec - r["dec"]) <= radius_arcmin / 60.0) & (stk == (r.get("stokes") or "I"))
        if not near.any():
            continue
        idx = np.nonzero(near & (t < (r["utc_peak"] or "")))[0]
        if not idx.size:
            continue
        sep = np.atleast_1d(common.ang_sep_deg(r["ra"], r["dec"], ra[idx], dec[idx])) * 60.0
        hits = sorted(((float(s), allc[i]) for s, i in zip(sep, idx) if s <= radius_arcmin and allc[i]["id"] != r["id"]),
                      key=lambda x: x[0])
        if hits:
            out[r["id"]] = [dict(id=c["id"], name=c["name"], utc=fmt_utc(c["utc_peak"], seconds=False),
                                 sep=fmt(s, ".2f"), snr=fmt(c["snr"]), label=c["label"],
                                 label_text=LABEL_TEXT.get(c["label"], c["label"]), injection=bool(c["injection"]),
                                 url=url_for("slowtrans.cand_page", ref=str(c["id"]))) for s, c in hits]
    return out


def list_nav(con, cand_id: int, q: str) -> Optional[dict]:
    """Previous / next candidate in the list the candidate was opened from (q = that list's query string; empty =
    the default list), or None when the candidate is not in it."""
    a = MultiDict(parse_qsl(q or "", keep_blank_values=True))
    res, _kw, errs, _sort = _list(con, a)
    ids = [r["id"] for r in res]
    if errs or cand_id not in ids:
        return None
    i = ids.index(cand_id)
    link = lambda j: url_for("slowtrans.cand_page", ref=str(ids[j]), q=q) if q else \
        url_for("slowtrans.cand_page", ref=str(ids[j]))
    return dict(pos=i + 1, n=len(ids), prev=link(i - 1) if i > 0 else None,
                next=link(i + 1) if i + 1 < len(ids) else None,
                prev_name=res[i - 1]["name"] if i > 0 else None, next_name=res[i + 1]["name"] if i + 1 < len(ids) else None,
                list=url_for("slowtrans.search") + ("?" + q if q else ""), filtered=bool(q))


@bp.route("/slowtrans/search")
def search():
    c = cfg()
    q = request.query_string.decode("utf-8", "replace")
    prev_r = _prev_r(request.args)
    with _db() as con:
        res, kw, errs, sort = _list(con, request.args)
        earlier = earlier_within(con, res, prev_r, bool(kw.get("include_injections"))) if not errs else {}
        assoc = associations(con, c, res, bool(kw.get("include_injections"))) if not errs else {}
        n_v = con.execute("SELECT COUNT(*) FROM candidate WHERE stokes='V'").fetchone()[0]
        saved_ids = {r[0] for r in con.execute("SELECT DISTINCT cand_id FROM save WHERE status='done'")}
        best_ids = [r["best_event"] for r in res if r.get("best_event")]
        best_ev = {}
        for i in range(0, len(best_ids), 500):
            chunk_ids = best_ids[i:i + 500]
            for eid, ej in con.execute(f"SELECT event_id, event_json FROM event WHERE event_id IN "
                                       f"({','.join('?' * len(chunk_ids))})", chunk_ids):
                best_ev[eid] = _jd(ej)
    rows = []
    for r in res:
        vb = stokes_badge(r.get("stokes"), r.get("sign"))
        rows.append(dict(id=r["id"], name=r["name"], utc=fmt_utc(r["utc_peak"]), ra=fmt_ra(r["ra"]),
                         dec=fmt_dec(r["dec"]), ra_deg=fmt(r["ra"], ".3f"), dec_deg=fmt(r["dec"], "+.3f"),
                         snr=fmt(r["snr"]), s_true=fmt(r["s_true_mjy"]), duration=fmt(r["duration_s"], ".0f"),
                         wins=[w for w, k in zip(WINDOWS, WKEYS) if r.get(k)],
                         stokes=r.get("stokes") or "I", vbadge=vb, vtitle=stokes_title(vb) if vb else "",
                         assoc=assoc.get(r["id"], []),
                         label=r["label"], label_text=LABEL_TEXT.get(r["label"], r["label"]),
                         injection=bool(r["injection"]), saved=r["id"] in saved_ids,
                         planet=planet_text(event_planet(best_ev.get(r.get("best_event"), {}), r["ra"], r["dec"],
                                                         r["utc_peak"])),
                         pulsar=pulsar_text(event_pulsar(best_ev.get(r.get("best_event"), {}), r["ra"], r["dec"])),
                         glitch=bool(((best_ev.get(r.get("best_event"), {}) or {}).get("field_gain") or {}).get("glitch")),
                         sep=(fmt(r["sep_deg"] * 60.0, ".2f") if "sep_deg" in r else None),
                         thumb=(url_for("slowtrans.ev_file", event_id=r["best_event"], kind="panels")
                                if r.get("best_event") else None),
                         earlier=earlier.get(r["id"], []),
                         base=url_for("slowtrans.cand_page", ref=str(r["id"])),
                         url=(url_for("slowtrans.cand_page", ref=str(r["id"]), q=q) if q
                              else url_for("slowtrans.cand_page", ref=str(r["id"])))))
    a = request.args
    form = dict(frm=a.get("from", ""), to=a.get("to", ""), snr_min=a.get("snr_min", ""), snr_max=a.get("snr_max", ""),
                w=[int(w) for w in a.getlist("w") if w.isdigit()], ra=a.get("ra", ""), dec=a.get("dec", ""),
                radius=a.get("radius", ""), labels=a.getlist("label"),
                inj=a.get("inj") == "1", sort=sort, prev_r=a.get("prev_r", ""), stokes=kw.get("stokes", "all"))
    return render_template("slowtrans_search.html", active_tab="slowtrans", rows=rows, errs=errs, form=form,
                           all_labels=[(k, LABEL_TEXT[k]) for k in db.LABELS], windows=WINDOWS,
                           searched=bool(request.args), n=len(rows), cone=("ra" in kw), labels=LABEL_BUTTONS,
                           prev_r=fmt(prev_r, "g"), limit=LIST_LIMIT, stokes_choices=STOKES_CHOICES,
                           show_assoc=bool(n_v) or bool((c.get("stokes_v") or {}).get("enabled")),
                           assoc_r=fmt(assoc_r_arcmin(c), "g"))


def _cand_or_404(con, ref: str) -> dict:
    cand = db.get_candidate(con, int(ref)) if ref.isdigit() else db.candidate_by_name(con, ref)
    if cand is None:
        abort(404)
    return cand


@bp.route("/slowtrans/cand/<ref>")
def cand_page(ref: str):
    c = cfg()
    now = _now()
    with _db() as con:
        cand = _cand_or_404(con, ref)
        card = _cards(con, c, [cand], now)[0]
        hist = db.rows(con, "SELECT * FROM label_log WHERE cand_id=? ORDER BY id DESC", (cand["id"],))
        also = db.also_seen(con, cand, float((c.get("search") or {}).get("same_pos_arcmin", 3)))
        saves = db.rows(con, "SELECT * FROM save WHERE cand_id=? ORDER BY id DESC", (cand["id"],))
        nav = list_nav(con, cand["id"], request.args.get("q", ""))
        chunks = {r["stamp"]: r for r in db.rows(
            con, f"SELECT stamp, status, bcal, sigma13, sigma26, sigma52, n_events FROM chunk WHERE stamp IN "
                 f"({','.join('?' * len(card['stamps']))})", card["stamps"])} if card["stamps"] else {}
    for h in hist:
        h["utc"] = fmt_utc(h["utc"])
    also_v = [dict(id=a["id"], name=a["name"], utc=fmt_utc(a["utc_peak"]), snr=fmt(a["snr"]),
                   s_true=fmt(a["s_true_mjy"]),
                   sep=fmt(common.ang_sep_deg(cand["ra"], cand["dec"], a["ra"], a["dec"]) * 60, ".2f"),
                   label=LABEL_TEXT.get(a["label"], a["label"]), injection=bool(a["injection"]),
                   url=url_for("slowtrans.cand_page", ref=str(a["id"]))) for a in also]
    for s in saves:
        s["requested_utc"] = fmt_utc(s["requested_utc"])
        s["unsaved_utc"] = fmt_utc(s["unsaved_utc"]) if s["unsaved_utc"] else ""
        s["gb"] = fmt_gb(s["bytes"])
    chunk_rows = [dict(stamp=s, key=k, row=chunks.get(s)) for s, k in card["stamp_keys"]]
    return render_template("slowtrans_cand.html", active_tab="slowtrans", c=card, hist=hist, also=also_v, saves=saves,
                           chunk_rows=chunk_rows, labels=LABEL_BUTTONS, fmt=fmt, label_text=LABEL_TEXT, nav=nav,
                           now=now.strftime("%Y-%m-%d %H:%M:%S UTC"))


@bp.route("/slowtrans/chunks")
def chunks():
    try:
        n = max(1, min(int(request.args.get("n", 200)), 5000))
    except ValueError:
        n = 200
    status = request.args.get("status") or None
    with _db() as con:
        if status:
            rs = db.rows(con, "SELECT * FROM chunk WHERE status=? ORDER BY stamp DESC LIMIT ?", (status, n))
        else:
            rs = db.rows(con, "SELECT * FROM chunk ORDER BY stamp DESC LIMIT ?", (n,))
        statuses = [r[0] for r in con.execute("SELECT DISTINCT status FROM chunk ORDER BY status")]
        has_v = con.execute("SELECT 1 FROM vchunk LIMIT 1").fetchone() is not None
        vrows = {}
        stamps = [r["stamp"] for r in rs]
        for i in range(0, len(stamps) if has_v else 0, 500):
            part = stamps[i:i + 500]
            for vr in db.rows(con, f"SELECT stamp, status, detail, n_det, n_events, t_proc_s FROM vchunk WHERE stamp IN "
                                   f"({','.join('?' * len(part))})", part):
                vrows[vr["stamp"]] = vr
    out = []
    for r in rs:
        vr = vrows.get(r["stamp"])
        out.append(dict(stamp=r["stamp"], key=common.stamp_key(r["stamp"]), status=r["status"], detail=r["detail"] or "",
                        n_subbands=r["n_subbands"] if r["n_subbands"] is not None else DASH,
                        dec=fmt(r["dec_pointing"], "+.2f"), sun=fmt(r["sun_sep_deg"], ".0f"), bcal=r["bcal"] or DASH,
                        sig=" / ".join(fmt(r[k], ".2f") for k in ("sigma13", "sigma26", "sigma52")),
                        flag=fmt(100.0 * _num(r["flag_frac"]), ".1f") if r["flag_frac"] is not None else DASH,
                        det=" / ".join(str(r[k]) if r[k] is not None else DASH for k in ("n_det", "n_events")),
                        t_proc=fmt(r["t_proc_s"], ".0f"), inj=(None if r["inj_recovered"] is None else bool(r["inj_recovered"])),
                        updated=fmt_utc(r["updated_utc"]),
                        v=(dict(status=vr["status"], detail=vr["detail"] or "",
                                det=" / ".join(str(vr[k]) if vr[k] is not None else DASH for k in ("n_det", "n_events")),
                                t_proc=fmt(vr["t_proc_s"], ".0f")) if vr else None)))
    return render_template("slowtrans_chunks.html", active_tab="slowtrans", rows=out, n=n, status=status,
                           statuses=statuses, has_v=has_v)


def _pretty(cj: Any) -> str:
    try:
        return json.dumps(json.loads(cj), indent=1) if cj else ""
    except (TypeError, ValueError):
        return str(cj)


def _bundle_files(bd: Optional[str]) -> list:
    files = []
    root = cfg()["h23"].get("products")
    if bd and root and os.path.isdir(bd) and saving.under(bd, root):
        rel = os.path.relpath(os.path.realpath(bd), os.path.realpath(root))
        for f in sorted(os.listdir(bd)):
            if os.path.splitext(f)[1].lower() in SERVE_EXT:
                files.append(dict(name=f, url=url_for("slowtrans.any_file", area="products", relpath=f"{rel}/{f}")))
    return files


@bp.route("/slowtrans/chunk/<key>")
def chunk_page(key: str):
    if key.endswith("_V"):                       # the V bundle key: same page (I and V of the chunk)
        key = key[:-2]
    try:
        stamp = common.stamp_iso(key)
    except ValueError:
        abort(404)
    with _db() as con:
        row = db.get_chunk(con, stamp)
        vrow = db.get_vchunk(con, stamp)
        if row is None and vrow is None:
            abort(404)
        evs = db.rows(con, "SELECT e.event_id, e.utc_peak, e.ra, e.dec, e.snr, e.s_true_mjy, e.window_s, e.event_json, "
                           "e.injection, e.stokes, e.sign, "
                           "e.cand_id, c.name AS cand_name FROM event e LEFT JOIN candidate c ON c.id=e.cand_id "
                           "WHERE e.stamp=? ORDER BY e.stokes, e.snr DESC", (stamp,))
    row = row or dict(stamp=stamp, status="–", updated_utc=None)
    cj_pretty = _pretty(row.pop("chunk_json", None))
    vcj_pretty = _pretty(vrow.pop("chunk_json", None)) if vrow else ""
    for e in evs:
        e["utc"] = fmt_utc(e["utc_peak"])
        ej = _jd(e.pop("event_json", None))
        pl = planet_text(event_planet(ej, e.get("ra"), e.get("dec"), e.get("utc_peak")))
        ps = pulsar_text(event_pulsar(ej, e.get("ra"), e.get("dec")))
        gg = gain_text(ej.get("field_gain"))
        e["vbadge"] = stokes_badge(e.get("stokes"), e.get("sign"))
        e["notes"] = "; ".join(x for x in ((f"planet: {pl}" if pl else None), (f"pulsar: {ps}" if ps else None),
                                           ("GAIN GLITCH: " + gg["text"] if gg and gg["glitch"] else None),
                                           track_text(chunk_tracks(stamp, e.get("stokes") or "I").get(e["event_id"])),
                                           nvss_text(ej.get("nvss")), bright_text(ej.get("near_bright")),
                                           arm_text(event_arm(stamp, e.get("ra"), e.get("dec"), ej))) if x)
        e["url"] = url_for("slowtrans.cand_page", ref=str(e["cand_id"])) if e["cand_id"] else None
    return render_template("slowtrans_chunk.html", active_tab="slowtrans", row=row, cj=cj_pretty, evs=evs,
                           files=_bundle_files(row.get("bundle_dir")), key=common.stamp_key(stamp), vrow=vrow,
                           vcj=vcj_pretty, vfiles=_bundle_files((vrow or {}).get("bundle_dir")))


# ----------------------------------------------------------------------------------------------- files
def _roots() -> dict:
    h = cfg()["h23"]
    return {k: h[k] for k in ("products", "saved") if h.get(k)}


def _serve(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext not in SERVE_EXT or not os.path.isfile(path):
        abort(404)
    if not any(saving.under(path, r) for r in _roots().values()):
        abort(404)
    return send_file(os.path.realpath(path), mimetype=SERVE_EXT[ext], max_age=300, conditional=True)


@bp.route("/slowtrans/file/<area>/<path:relpath>")
def any_file(area: str, relpath: str):
    root = _roots().get(area)
    if root is None or "\x00" in relpath:
        abort(404)
    p = os.path.realpath(os.path.join(root, relpath))
    if not saving.under(p, root) or p == os.path.realpath(root):
        abort(404)
    return _serve(p)


@bp.route("/slowtrans/ev/<event_id>/<kind>")
def ev_file(event_id: str, kind: str):
    with _db() as con:
        r = con.execute("SELECT bundle_dir, event_json, cand_id FROM event WHERE event_id=?", (event_id,)).fetchone()
        if r is None:
            abort(404)
        bd, ev, cid = r[0], _jd(r[1]), r[2]
        dirs = [t for (t,) in con.execute("SELECT target_dir FROM save WHERE cand_id=? AND status='done'", (cid,))]
    f = (ev.get("files") or {}).get(kind)
    if not isinstance(f, str) or not f or os.path.basename(f) != f or f.startswith("."):
        abort(404)
    cands = []
    if bd:
        cands.append(os.path.join(bd, f))
        cands += [os.path.join(t, "bundles", os.path.basename(bd.rstrip("/")), f) for t in dirs if t]
    for p in cands:
        if os.path.isfile(p) and any(saving.under(p, root) for root in _roots().values()):
            return _serve(p)
    abort(404)


# ----------------------------------------------------------------------------------------------- POST actions
def _json_body() -> dict:
    if not request.is_json:
        abort(415)
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        abort(400)
    return body


def _err(msg: str, code: int = 400):
    return jsonify(ok=False, error=msg), code


@bp.route("/slowtrans/control", methods=["POST"])
def control():
    body = _json_body()
    state = body.get("state")
    if state not in ("running", "stopped"):
        return _err("state must be 'running' or 'stopped'")
    with _db() as con:
        v = db.set_pipeline_state(con, state, by=f"web {_remote()}".strip())
    LOG.info("slowtrans pipeline -> %s by %s", state, _remote())
    return jsonify(ok=True, **v)


def _cand_post(con, cid: int) -> dict:
    cand = db.get_candidate(con, cid)
    if cand is None:
        abort(404)
    return cand


@bp.route("/slowtrans/cand/<int:cid>/label", methods=["POST"])
def post_label(cid: int):
    body = _json_body()
    label = body.get("label")
    if label not in db.LABELS:
        return _err(f"label must be one of {', '.join(db.LABELS)}")
    with _db() as con:
        _cand_post(con, cid)
        db.set_label(con, cid, label, remote=_remote())
        cand = db.get_candidate(con, cid)
    return jsonify(ok=True, label=cand["label"], label_text=LABEL_TEXT.get(cand["label"], cand["label"]),
                   label_utc=cand["label_utc"])


@bp.route("/slowtrans/cand/<int:cid>/note", methods=["POST"])
def post_note(cid: int):
    body = _json_body()
    note = body.get("note", "")
    if not isinstance(note, str):
        return _err("note must be text")
    with _db() as con:
        _cand_post(con, cid)
        db.set_note(con, cid, note, remote=_remote())
        cand = db.get_candidate(con, cid)
    return jsonify(ok=True, note=cand["note"], note_utc=cand["note_utc"], saved=hhmm(cand["note_utc"]))


@bp.route("/slowtrans/cand/<int:cid>/save", methods=["POST"])
def post_save(cid: int):
    _json_body()
    with _db() as con:
        cand = _cand_post(con, cid)
        r = saving.save_candidate(cfg(), con, cand, remote=_remote())
    LOG.info("slowtrans save %s -> %s", cand["name"], r)
    return (jsonify(**r), 200) if r.get("ok") else _err(r.get("error") or "save failed", 409)


@bp.route("/slowtrans/cand/<int:cid>/unsave", methods=["POST"])
def post_unsave(cid: int):
    _json_body()
    with _db() as con:
        cand = _cand_post(con, cid)
        r = saving.unsave_candidate(cfg(), con, cid, remote=_remote())
    LOG.info("slowtrans unsave %s -> %s", cand["name"], r)
    return (jsonify(**r), 200) if r.get("ok") else _err(r.get("error") or "unsave failed", 409)
