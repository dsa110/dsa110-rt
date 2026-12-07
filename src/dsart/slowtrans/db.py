"""SQLite bookkeeping for the slow-transient search (h23: /dataz/dsa110/operations/slowtrans/slowtrans.sqlite).

Writers: the feeder (chunks, ingest of h20 bundles, control heartbeat) and the web page (labels, notes, saves,
control start/stop). WAL mode + busy_timeout make the two processes safe; every write is one short transaction.

Hierarchy (DESIGN.md §bookkeeping):
    chunk      one 5-min correlator chunk (status, noise, calibration, timings)
    event      merged detections within one chunk (written by the h20 worker into events.json)
    candidate  events grouped across chunks: same position (< same_pos_arcmin) and contiguous in time
               (gap <= group_gap_s). Named after its max-S/N event; label/note belong to the candidate.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import sqlite3
from typing import Any, Iterable, Optional

import numpy as np

from .common import UTC, ang_sep_deg, cand_name, parse_utc

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunk (
    stamp TEXT PRIMARY KEY,            -- '2026-12-07T06:01:52' (earliest sub-band file stamp)
    status TEXT NOT NULL,              -- seen|queued|sent|done|failed|skipped_sun|skipped_ateam|skipped_slew|skipped_lag|incomplete|stopped
    detail TEXT,                       -- reason / error text
    n_subbands INTEGER,
    dec_pointing REAL, ra0 REAL, dec0 REAL,
    sun_sep_deg REAL,
    bcal TEXT, bcal_dec REAL,
    fluxscale REAL,
    sigma13 REAL, sigma26 REAL, sigma52 REAL,       -- image-unit mJy, median local sigma of D
    flag_frac REAL,
    n_det INTEGER, n_events INTEGER, n_vetoed INTEGER,
    t_proc_s REAL,
    injection TEXT,                    -- json or NULL
    inj_recovered INTEGER,             -- 1/0/NULL
    bundle_dir TEXT,
    chunk_json TEXT,                   -- full chunk.json from the worker
    updated_utc TEXT
);
CREATE TABLE IF NOT EXISTS candidate (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,                -- ST<YYMMDD>_<HHMMSS>_J<HHMM><+-><DDMM> of the max-S/N event
    best_event TEXT,
    utc_peak TEXT, utc_first TEXT, utc_last TEXT,
    ra REAL, dec REAL,
    snr REAL, s_true_mjy REAL, s_app_mjy REAL, duration_s REAL, window_s REAL,
    w13 INTEGER DEFAULT 0, w26 INTEGER DEFAULT 0, w52 INTEGER DEFAULT 0,
    n_events INTEGER DEFAULT 0,
    stamps TEXT,                       -- json list of chunk stamps
    vetoed INTEGER DEFAULT 0,          -- 1 when EVERY event is auto-vetoed
    vetoes TEXT,                       -- json list (union)
    injection INTEGER DEFAULT 0,
    label TEXT DEFAULT 'unreviewed',   -- unreviewed|real|rfi|sidelobe|artefact|known_variable
    note TEXT DEFAULT '',
    label_utc TEXT, note_utc TEXT,
    created_utc TEXT, updated_utc TEXT
);
CREATE INDEX IF NOT EXISTS cand_peak ON candidate(utc_peak);
CREATE INDEX IF NOT EXISTS cand_dec ON candidate(dec);
CREATE TABLE IF NOT EXISTS event (
    event_id TEXT PRIMARY KEY,         -- '<stamp key>_<k>'
    cand_id INTEGER REFERENCES candidate(id),
    stamp TEXT,
    name TEXT,
    utc_peak TEXT, utc_start TEXT, utc_end TEXT,
    ra REAL, dec REAL, r_deg REAL, pb REAL,
    snr REAL, s_app_mjy REAL, s_true_mjy REAL, duration_s REAL, window_s REAL, stat TEXT,
    windows TEXT,                      -- json list of seconds fired, e.g. [12.9, 25.8]
    vetoes TEXT, injection INTEGER DEFAULT 0,
    bundle_dir TEXT,
    event_json TEXT
);
CREATE INDEX IF NOT EXISTS ev_cand ON event(cand_id);
CREATE TABLE IF NOT EXISTS label_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, cand_id INTEGER, utc TEXT, field TEXT, value TEXT, remote TEXT
);
CREATE TABLE IF NOT EXISTS save (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cand_id INTEGER, name TEXT,
    requested_utc TEXT, status TEXT,   -- done|failed|unsaved
    stamps TEXT, n_files INTEGER, bytes INTEGER, target_dir TEXT, error TEXT, unsaved_utc TEXT
);
CREATE TABLE IF NOT EXISTS control (
    key TEXT PRIMARY KEY, value TEXT, utc TEXT
);
"""

LABELS = ("unreviewed", "real", "rfi", "sidelobe", "artefact", "known_variable")


def now_utc() -> str:
    return _dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S")


def connect(path: str, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        con = sqlite3.connect(path, timeout=30)
        con.execute("PRAGMA journal_mode=WAL")
        con.executescript(SCHEMA)
    con.execute("PRAGMA busy_timeout=30000")
    con.row_factory = sqlite3.Row
    return con


def rows(con, sql: str, args: Iterable = ()) -> list[dict]:
    return [dict(r) for r in con.execute(sql, tuple(args)).fetchall()]


# ----------------------------------------------------------------------------------------------- control
def get_control(con, key: str, default: Any = None) -> Any:
    r = con.execute("SELECT value FROM control WHERE key=?", (key,)).fetchone()
    if r is None:
        return default
    try:
        return json.loads(r[0])
    except (TypeError, ValueError):
        return r[0]


def set_control(con, key: str, value: Any) -> None:
    with con:
        con.execute("INSERT INTO control(key, value, utc) VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, utc=excluded.utc",
                    (key, json.dumps(value), now_utc()))


def pipeline_state(con) -> dict:
    """{'state': 'running'|'stopped', 'since': utc, 'by': ...}. Default: stopped (nothing runs until Start)."""
    return get_control(con, "pipeline", {"state": "stopped", "since": None, "by": "default"})


def set_pipeline_state(con, state: str, by: str = "web") -> dict:
    assert state in ("running", "stopped"), state
    v = {"state": state, "since": now_utc(), "by": by}
    set_control(con, "pipeline", v)
    return v


# ----------------------------------------------------------------------------------------------- chunks
_CHUNK_COLS = ("status", "detail", "n_subbands", "dec_pointing", "ra0", "dec0", "sun_sep_deg", "bcal", "bcal_dec",
               "fluxscale", "sigma13", "sigma26", "sigma52", "flag_frac", "n_det", "n_events", "n_vetoed", "t_proc_s",
               "injection", "inj_recovered", "bundle_dir", "chunk_json")


def upsert_chunk(con, stamp: str, **kw) -> None:
    kw = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in kw.items() if k in _CHUNK_COLS}
    kw["updated_utc"] = now_utc()
    cols = ["stamp"] + list(kw)
    with con:
        con.execute(f"INSERT INTO chunk({','.join(cols)}) VALUES({','.join('?' * len(cols))}) "
                    f"ON CONFLICT(stamp) DO UPDATE SET {','.join(f'{c}=excluded.{c}' for c in kw)}",
                    [stamp] + list(kw.values()))


def get_chunk(con, stamp: str) -> Optional[dict]:
    r = rows(con, "SELECT * FROM chunk WHERE stamp=?", (stamp,))
    return r[0] if r else None


# ----------------------------------------------------------------------------------------------- ingest + grouping
def _win_flags(windows_s) -> dict:
    ws = [float(w) for w in windows_s or []]
    return dict(w13=int(any(abs(w - 12.9) < 3 for w in ws)), w26=int(any(abs(w - 25.8) < 4 for w in ws)),
                w52=int(any(abs(w - 51.5) < 6 for w in ws)))


def _cand_from_events(con, cid: int) -> None:
    """Recompute a candidate's summary from its events (max-S/N event names it)."""
    evs = rows(con, "SELECT * FROM event WHERE cand_id=?", (cid,))
    if not evs:
        con.execute("DELETE FROM candidate WHERE id=?", (cid,))
        return
    best = max(evs, key=lambda e: (e["snr"] or 0.0))
    wins = sorted({w for e in evs for w in json.loads(e["windows"] or "[]")})
    vet = sorted({v for e in evs for v in json.loads(e["vetoes"] or "[]")})
    allvet = int(all(json.loads(e["vetoes"] or "[]") for e in evs))
    first = min(e["utc_start"] or e["utc_peak"] for e in evs)
    last = max(e["utc_end"] or e["utc_peak"] for e in evs)
    dur = (parse_utc(last) - parse_utc(first)).total_seconds()
    con.execute("""UPDATE candidate SET name=?, best_event=?, utc_peak=?, utc_first=?, utc_last=?, ra=?, dec=?, snr=?,
                   s_true_mjy=?, s_app_mjy=?, duration_s=?, window_s=?, w13=?, w26=?, w52=?, n_events=?, stamps=?,
                   vetoed=?, vetoes=?, injection=?, updated_utc=? WHERE id=?""",
                (cand_name(best["utc_peak"], best["ra"], best["dec"]), best["event_id"], best["utc_peak"], first, last,
                 best["ra"], best["dec"], best["snr"], best["s_true_mjy"], best["s_app_mjy"], max(dur, best["duration_s"] or 0),
                 best["window_s"], *_win_flags(wins).values(), len(evs), json.dumps(sorted({e["stamp"] for e in evs})),
                 allvet, json.dumps(vet), int(any(e["injection"] for e in evs)), now_utc(), cid))


def _matching_candidates(con, ev: dict, same_pos_arcmin: float, gap_s: float) -> list[dict]:
    lo = (parse_utc(ev["utc_start"]) - _dt.timedelta(seconds=gap_s)).strftime("%Y-%m-%dT%H:%M:%S")
    hi = (parse_utc(ev["utc_end"]) + _dt.timedelta(seconds=gap_s)).strftime("%Y-%m-%dT%H:%M:%S")
    dd = same_pos_arcmin / 60.0
    cands = rows(con, "SELECT * FROM candidate WHERE utc_last >= ? AND utc_first <= ? AND dec BETWEEN ? AND ?",
                 (lo, hi, ev["dec"] - dd, ev["dec"] + dd))
    if not cands:
        return []
    # match against ANY event of the candidate (a long candidate's best event may sit far from ev in time)
    out = []
    for c in cands:
        evs = rows(con, "SELECT ra, dec, utc_start, utc_end FROM event WHERE cand_id=?", (c["id"],))
        for e in evs:
            near = ang_sep_deg(ev["ra"], ev["dec"], e["ra"], e["dec"]) * 60.0 < same_pos_arcmin
            t_ok = (parse_utc(ev["utc_start"]) - parse_utc(e["utc_end"])).total_seconds() <= gap_s and \
                   (parse_utc(e["utc_start"]) - parse_utc(ev["utc_end"])).total_seconds() <= gap_s
            if near and t_ok:
                out.append(c)
                break
    return out


def ingest_event(con, ev: dict, bundle_dir: str, same_pos_arcmin: float = 3.0, gap_s: float = 120.0) -> int:
    """Insert one event (idempotent) and attach it to a candidate. Returns the candidate id."""
    r = con.execute("SELECT cand_id FROM event WHERE event_id=?", (ev["event_id"],)).fetchone()
    if r is not None:
        return r[0]
    with con:
        matches = _matching_candidates(con, ev, same_pos_arcmin, gap_s)
        if matches:
            # keep the most-reviewed / oldest candidate; merge any others into it (an event bridging two groups)
            matches.sort(key=lambda c: (c["label"] == "unreviewed", c["id"]))
            cid = matches[0]["id"]
            for other in matches[1:]:
                con.execute("UPDATE event SET cand_id=? WHERE cand_id=?", (cid, other["id"]))
                if other["note"]:
                    con.execute("UPDATE candidate SET note = trim(note || char(10) || ?) WHERE id=?", (other["note"], cid))
                con.execute("UPDATE save SET cand_id=? WHERE cand_id=?", (cid, other["id"]))
                con.execute("UPDATE label_log SET cand_id=? WHERE cand_id=?", (cid, other["id"]))
                con.execute("DELETE FROM candidate WHERE id=?", (other["id"],))
        else:
            cur = con.execute("INSERT INTO candidate(name, created_utc, updated_utc) VALUES(?,?,?)",
                              (ev.get("name") or cand_name(ev["utc_peak"], ev["ra"], ev["dec"]), now_utc(), now_utc()))
            cid = cur.lastrowid
        con.execute("""INSERT INTO event(event_id, cand_id, stamp, name, utc_peak, utc_start, utc_end, ra, dec, r_deg, pb, snr,
                       s_app_mjy, s_true_mjy, duration_s, window_s, stat, windows, vetoes, injection, bundle_dir, event_json)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (ev["event_id"], cid, ev["stamp"], ev.get("name"), ev["utc_peak"], ev["utc_start"], ev["utc_end"],
                     ev["ra"], ev["dec"], ev.get("r_deg"), ev.get("pb"), ev["snr"], ev.get("s_app_mjy"), ev.get("s_true_mjy"),
                     ev.get("duration_s"), ev.get("window_s"), ev.get("stat"), json.dumps(ev.get("windows_fired", [])),
                     json.dumps(ev.get("vetoes", [])), int(bool(ev.get("injection"))), bundle_dir, json.dumps(ev)))
        _cand_from_events(con, cid)
    return cid


def ingest_bundle(con, bundle_dir: str, same_pos_arcmin: float = 3.0, gap_s: float = 120.0) -> dict:
    """Ingest one h20 bundle (chunk.json + events.json, DONE present). Idempotent."""
    cj = json.load(open(os.path.join(bundle_dir, "chunk.json")))
    evp = os.path.join(bundle_dir, "events.json")
    evs = json.load(open(evp)) if os.path.exists(evp) else []
    sig = cj.get("sigma_mjy") or {}
    inj = cj.get("injection")
    upsert_chunk(con, cj["stamp"], status=cj.get("status", "done"), detail=cj.get("error"),
                 n_subbands=cj.get("n_subbands"), dec_pointing=(cj.get("pointing") or {}).get("dec_deg"),
                 ra0=(cj.get("pointing") or {}).get("ra0_deg"), dec0=(cj.get("pointing") or {}).get("dec0_deg"),
                 sun_sep_deg=cj.get("sun_sep_deg"), bcal=cj.get("bcal"), bcal_dec=cj.get("bcal_dec_deg"),
                 fluxscale=(cj.get("fluxscale") or {}).get("value"),
                 sigma13=sig.get("1"), sigma26=sig.get("2"), sigma52=sig.get("4"), flag_frac=cj.get("flag_frac"),
                 n_det=cj.get("n_detections"), n_events=cj.get("n_events"), n_vetoed=cj.get("n_vetoed"),
                 t_proc_s=(cj.get("timings") or {}).get("total"), injection=inj,
                 inj_recovered=(None if not inj else int(bool(inj.get("recovered")))),
                 bundle_dir=bundle_dir, chunk_json=cj)
    cids = [ingest_event(con, ev, bundle_dir, same_pos_arcmin, gap_s) for ev in evs]
    return dict(stamp=cj["stamp"], n_events=len(evs), candidates=sorted(set(cids)))


# ----------------------------------------------------------------------------------------------- labels / notes
def set_label(con, cid: int, label: str, remote: str = "") -> None:
    if label not in LABELS:
        raise ValueError(label)
    with con:
        con.execute("UPDATE candidate SET label=?, label_utc=? WHERE id=?", (label, now_utc(), cid))
        con.execute("INSERT INTO label_log(cand_id, utc, field, value, remote) VALUES(?,?,?,?,?)", (cid, now_utc(), "label", label, remote))


def set_note(con, cid: int, note: str, remote: str = "") -> None:
    note = (note or "")[:5000]
    with con:
        con.execute("UPDATE candidate SET note=?, note_utc=? WHERE id=?", (note, now_utc(), cid))
        con.execute("INSERT INTO label_log(cand_id, utc, field, value, remote) VALUES(?,?,?,?,?)", (cid, now_utc(), "note", note, remote))


# ----------------------------------------------------------------------------------------------- queries
def get_candidate(con, cid: int) -> Optional[dict]:
    r = rows(con, "SELECT * FROM candidate WHERE id=?", (cid,))
    return r[0] if r else None


def candidate_by_name(con, name: str) -> Optional[dict]:
    r = rows(con, "SELECT c.* FROM candidate c WHERE c.name=? UNION SELECT c.* FROM candidate c JOIN event e ON e.cand_id=c.id "
                  "WHERE e.name=? LIMIT 1", (name, name))
    return r[0] if r else None


def events_of(con, cid: int) -> list[dict]:
    out = rows(con, "SELECT * FROM event WHERE cand_id=? ORDER BY utc_peak", (cid,))
    for e in out:
        e["ev"] = json.loads(e.pop("event_json") or "{}")
    return out


def latest_candidates(con, n: int = 10, include_vetoed: bool = False, include_injections: bool = False) -> list[dict]:
    w = []
    if not include_vetoed:
        w.append("vetoed=0")
    if not include_injections:
        w.append("injection=0")
    sql = "SELECT * FROM candidate" + (" WHERE " + " AND ".join(w) if w else "") + " ORDER BY utc_peak DESC LIMIT ?"
    return rows(con, sql, (n,))


def search_candidates(con, t0: Optional[str] = None, t1: Optional[str] = None, snr_min: Optional[float] = None,
                      snr_max: Optional[float] = None, windows: Optional[Iterable[int]] = None,
                      ra: Optional[float] = None, dec: Optional[float] = None, radius_deg: Optional[float] = None,
                      labels: Optional[Iterable[str]] = None, include_vetoed: bool = False,
                      include_injections: bool = False, limit: int = 500) -> list[dict]:
    """windows: subset of (13, 26, 52) -> candidate must have fired in at least one of them."""
    w, a = [], []
    if t0:
        w.append("utc_peak >= ?"); a.append(t0)
    if t1:
        w.append("utc_peak <= ?"); a.append(t1)
    if snr_min is not None:
        w.append("snr >= ?"); a.append(snr_min)
    if snr_max is not None:
        w.append("snr <= ?"); a.append(snr_max)
    if windows:
        ws = [f"w{int(x)}=1" for x in windows if int(x) in (13, 26, 52)]
        if ws:
            w.append("(" + " OR ".join(ws) + ")")
    if labels:
        ls = [l for l in labels if l in LABELS]
        if ls:
            w.append(f"label IN ({','.join('?' * len(ls))})"); a += ls
    if not include_vetoed:
        w.append("vetoed=0")
    if not include_injections:
        w.append("injection=0")
    cone = ra is not None and dec is not None and radius_deg
    if cone:
        w.append("dec BETWEEN ? AND ?"); a += [dec - radius_deg, dec + radius_deg]
    sql = "SELECT * FROM candidate" + (" WHERE " + " AND ".join(w) if w else "") + " ORDER BY utc_peak DESC"
    out = rows(con, sql, a)
    if cone and out:
        sep = ang_sep_deg(ra, dec, np.array([c["ra"] for c in out]), np.array([c["dec"] for c in out]))
        out = [dict(c, sep_deg=float(s)) for c, s in zip(out, np.atleast_1d(sep)) if s <= radius_deg]
    return out[:limit]


def also_seen(con, cand: dict, radius_arcmin: float = 3.0) -> list[dict]:
    """Other candidates at the same position at any time (repeat detections)."""
    out = search_candidates(con, ra=cand["ra"], dec=cand["dec"], radius_deg=radius_arcmin / 60.0,
                            include_vetoed=True, include_injections=True, limit=200)
    return [c for c in out if c["id"] != cand["id"]]
