"""SQLite bookkeeping for the slow-transient search (h23: /dataz/dsa110/operations/slowtrans/slowtrans.sqlite).

Writers: the feeder (chunks, ingest of h20 bundles, control heartbeat) and the web page (labels, notes, saves,
control start/stop). WAL mode + busy_timeout make the two processes safe; every write is one short transaction.

Hierarchy (DESIGN.md §bookkeeping):
    chunk      one 5-min correlator chunk (status, noise, calibration, timings)
    event      merged detections within one chunk (written by the h20 worker into events.json)
    candidate  events grouped across chunks: same position (< same_pos_arcmin) and contiguous in time
               (gap <= group_gap_s). Named after its max-S/N event; label/note belong to the candidate.
    vchunk     the Stokes V processing of a chunk (h20 V worker, bundle <key>_V; same stamp as the I chunk). Kept apart
               so the I `chunk` table and its consumers are untouched.

Stokes (2026-12-12, plan scratch/slowtrans/stokesv/STOKES_V_PLAN.md v2): event and candidate carry `stokes` ('I' or
'V', default 'I') and, for V, `sign` (+1 / -1; snr = |S/N|). Grouping never mixes Stokes; V candidates are named
SV<YYMMDD>_... instead of ST...; V event ids are namespaced '<key>_V_<k>' so they never collide with the I events of the
same chunk (bundles arrive in either order). `migrate()` adds the columns to an existing DB (idempotent, run by every
read-write `connect()`).
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import re
import sqlite3
from typing import Any, Iterable, Optional

import numpy as np

from .common import UTC, ang_sep_deg, cand_name, parse_utc

LOG = logging.getLogger("slowtrans.db")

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
    created_utc TEXT, updated_utc TEXT,
    stokes TEXT NOT NULL DEFAULT 'I',  -- I|V (SV... names for V); grouping never mixes them
    sign INTEGER,                      -- V: sign of the max-S/N event (+1/-1); NULL for I
    w103 INTEGER DEFAULT 0             -- fired at 103 s (8 integrations; V only for now)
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
    event_json TEXT,
    stokes TEXT NOT NULL DEFAULT 'I',  -- I|V
    sign INTEGER                       -- V: +1/-1 (snr is |S/N|); NULL for I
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
CREATE TABLE IF NOT EXISTS vchunk (
    stamp TEXT PRIMARY KEY,            -- the I chunk's stamp (bundle <key>_V)
    status TEXT NOT NULL,              -- sent|done|failed|failed_send
    detail TEXT,
    t_proc_s REAL,
    n_det INTEGER, n_events INTEGER, n_vetoed INTEGER,
    sigma13 REAL, sigma26 REAL, sigma52 REAL, sigma103 REAL,   -- image-unit mJy (V)
    flag_frac REAL,
    xyphase_applied INTEGER,           -- 1/0/NULL
    xyphase TEXT,                      -- json (chunk.json xyphase info)
    bundle_dir TEXT,
    chunk_json TEXT,                   -- full chunk.json of the V bundle
    sent_utc TEXT,                     -- job_v.json written to h20
    updated_utc TEXT
);
"""

STOKES = ("I", "V")
# columns added after the first deployment: (table, column, declaration). SQLite ADD COLUMN with a constant default
# does not rewrite the table; existing rows read the default.
MIGRATIONS = (("event", "stokes", "TEXT NOT NULL DEFAULT 'I'"), ("event", "sign", "INTEGER"),
              ("candidate", "stokes", "TEXT NOT NULL DEFAULT 'I'"), ("candidate", "sign", "INTEGER"),
              ("candidate", "w103", "INTEGER DEFAULT 0"))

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
        migrate(con)
    con.execute("PRAGMA busy_timeout=30000")
    con.row_factory = sqlite3.Row
    return con


def _cols(con, table: str) -> set:
    return {r[1] for r in con.execute(f"PRAGMA table_info({table})").fetchall()}


def migrate(con) -> list:
    """Add the MIGRATIONS columns that are missing (idempotent). Returns the 'table.column' names added.

    Every read-write connect() calls this (feeder and both web units), so whichever process opens the DB first with
    this code migrates it. The check + ALTERs run inside BEGIN IMMEDIATE (re-checked under the write lock), so two
    processes starting together cannot both add a column. Old code keeps working on a migrated DB: it never names the
    new columns, and inserts get the defaults (stokes 'I')."""
    have = {t: _cols(con, t) for t in {m[0] for m in MIGRATIONS}}
    if all(c in have[t] for t, c, _ in MIGRATIONS):
        return []
    if con.in_transaction:
        con.commit()
    added = []
    con.execute("BEGIN IMMEDIATE")
    try:
        for t, c, decl in MIGRATIONS:
            if c not in _cols(con, t):
                con.execute(f"ALTER TABLE {t} ADD COLUMN {c} {decl}")
                added.append(f"{t}.{c}")
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    if added:
        LOG.warning("slowtrans DB migrated: added %s", ", ".join(added))
    return added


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


# ----------------------------------------------------------------------------------------------- V chunks
_VCHUNK_COLS = ("status", "detail", "t_proc_s", "n_det", "n_events", "n_vetoed", "sigma13", "sigma26", "sigma52",
                "sigma103", "flag_frac", "xyphase_applied", "xyphase", "bundle_dir", "chunk_json", "sent_utc")


def upsert_vchunk(con, stamp: str, **kw) -> None:
    kw = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in kw.items() if k in _VCHUNK_COLS}
    kw["updated_utc"] = now_utc()
    cols = ["stamp"] + list(kw)
    with con:
        con.execute(f"INSERT INTO vchunk({','.join(cols)}) VALUES({','.join('?' * len(cols))}) "
                    f"ON CONFLICT(stamp) DO UPDATE SET {','.join(f'{c}=excluded.{c}' for c in kw)}",
                    [stamp] + list(kw.values()))


def get_vchunk(con, stamp: str) -> Optional[dict]:
    r = rows(con, "SELECT * FROM vchunk WHERE stamp=?", (stamp,))
    return r[0] if r else None


# ----------------------------------------------------------------------------------------------- ingest + grouping
_KEY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{6})_(.+)$")


def norm_stokes(x: Any) -> str:
    """'I' (default for None / '') or 'V'; anything else is a contract violation (ValueError)."""
    s = str(x or "I").strip().upper()
    if s not in STOKES:
        raise ValueError(f"unknown stokes {x!r} (expected one of {STOKES})")
    return s


def stokes_name(name: Optional[str], stokes: str) -> Optional[str]:
    """V candidates / events are named SV... instead of ST... (same time + J-name)."""
    if name and stokes == "V" and name.startswith("ST"):
        return "SV" + name[2:]
    return name


def name_for(utc, ra: float, dec: float, stokes: str = "I") -> str:
    return stokes_name(cand_name(utc, ra, dec), stokes)


def v_event_id(event_id: str) -> str:
    """Namespace a V event id so it can never collide with the I event of the same chunk and index:
    '<key>_<k>' -> '<key>_V_<k>'; ids that already carry the '_V' marker are kept."""
    eid = str(event_id)
    m = _KEY_RE.match(eid)
    if m and (m.group(2) == "V" or m.group(2).startswith("V_")):
        return eid
    if m:
        return f"{m.group(1)}_V_{m.group(2)}"
    return eid if eid.endswith("_V") or "_V_" in eid else eid + "_V"


def _sign(x: Any) -> Optional[int]:
    if isinstance(x, str):
        x = {"+": 1, "-": -1, "+1": 1, "-1": -1}.get(x.strip())
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return 1 if v > 0 else (-1 if v < 0 else None)


def _win_flags(windows_s) -> dict:
    ws = [float(w) for w in windows_s or []]
    return dict(w13=int(any(abs(w - 12.9) < 3 for w in ws)), w26=int(any(abs(w - 25.8) < 4 for w in ws)),
                w52=int(any(abs(w - 51.5) < 6 for w in ws)), w103=int(any(abs(w - 103.1) < 12 for w in ws)))


def _cand_from_events(con, cid: int) -> None:
    """Recompute a candidate's summary from its events (max-S/N event names it)."""
    evs = rows(con, "SELECT * FROM event WHERE cand_id=?", (cid,))
    if not evs:
        con.execute("DELETE FROM candidate WHERE id=?", (cid,))
        return
    st = con.execute("SELECT stokes FROM candidate WHERE id=?", (cid,)).fetchone()
    stokes = norm_stokes(st[0] if st else "I")
    best = max(evs, key=lambda e: (e["snr"] or 0.0))
    wins = sorted({w for e in evs for w in json.loads(e["windows"] or "[]")})
    vet = sorted({v for e in evs for v in json.loads(e["vetoes"] or "[]")})
    allvet = int(all(json.loads(e["vetoes"] or "[]") for e in evs))
    first = min(e["utc_start"] or e["utc_peak"] for e in evs)
    last = max(e["utc_end"] or e["utc_peak"] for e in evs)
    dur = (parse_utc(last) - parse_utc(first)).total_seconds()
    con.execute("""UPDATE candidate SET name=?, best_event=?, utc_peak=?, utc_first=?, utc_last=?, ra=?, dec=?, snr=?,
                   s_true_mjy=?, s_app_mjy=?, duration_s=?, window_s=?, w13=?, w26=?, w52=?, w103=?, n_events=?, stamps=?,
                   vetoed=?, vetoes=?, injection=?, sign=?, updated_utc=? WHERE id=?""",
                (name_for(best["utc_peak"], best["ra"], best["dec"], stokes), best["event_id"], best["utc_peak"], first,
                 last, best["ra"], best["dec"], best["snr"], best["s_true_mjy"], best["s_app_mjy"],
                 max(dur, best["duration_s"] or 0), best["window_s"], *_win_flags(wins).values(), len(evs),
                 json.dumps(sorted({e["stamp"] for e in evs})), allvet, json.dumps(vet),
                 int(any(e["injection"] for e in evs)), (best["sign"] if stokes == "V" else None), now_utc(), cid))


def _matching_candidates(con, ev: dict, same_pos_arcmin: float, gap_s: float, stokes: str = "I") -> list[dict]:
    lo = (parse_utc(ev["utc_start"]) - _dt.timedelta(seconds=gap_s)).strftime("%Y-%m-%dT%H:%M:%S")
    hi = (parse_utc(ev["utc_end"]) + _dt.timedelta(seconds=gap_s)).strftime("%Y-%m-%dT%H:%M:%S")
    dd = same_pos_arcmin / 60.0
    cands = rows(con, "SELECT * FROM candidate WHERE stokes=? AND utc_last >= ? AND utc_first <= ? AND dec BETWEEN ? AND ?",
                 (stokes, lo, hi, ev["dec"] - dd, ev["dec"] + dd))
    if not cands:
        return []
    # match against ANY event of the candidate (a long candidate's best event may sit far from ev in time)
    out = []
    for c in cands:
        evs = rows(con, "SELECT ra, dec, utc_start, utc_end FROM event WHERE cand_id=? AND stokes=?", (c["id"], stokes))
        for e in evs:
            near = ang_sep_deg(ev["ra"], ev["dec"], e["ra"], e["dec"]) * 60.0 < same_pos_arcmin
            t_ok = (parse_utc(ev["utc_start"]) - parse_utc(e["utc_end"])).total_seconds() <= gap_s and \
                   (parse_utc(e["utc_start"]) - parse_utc(ev["utc_end"])).total_seconds() <= gap_s
            if near and t_ok:
                out.append(c)
                break
    return out


def ingest_event(con, ev: dict, bundle_dir: str, same_pos_arcmin: float = 3.0, gap_s: float = 120.0,
                 stokes: Optional[str] = None) -> int:
    """Insert one event (idempotent) and attach it to a candidate of the same Stokes. Returns the candidate id.

    stokes: the bundle's Stokes (overrides the event's own "stokes"; default: the event's, else 'I'). A V event gets a
    namespaced id (v_event_id), an SV name, |snr| and its sign (+1/-1) from the event's "sign"."""
    stokes = norm_stokes(stokes if stokes is not None else ev.get("stokes"))
    sign = None
    if stokes == "V":
        eid = v_event_id(ev["event_id"])
        sign = _sign(ev.get("sign"))
        ev = dict(ev, event_id=eid, stokes="V", sign=sign, snr=abs(float(ev["snr"])),
                  name=stokes_name(ev.get("name"), "V"),
                  **({"worker_event_id": ev["event_id"]} if eid != ev["event_id"] else {}))
    r = con.execute("SELECT cand_id FROM event WHERE event_id=?", (ev["event_id"],)).fetchone()
    if r is not None:
        return r[0]
    with con:
        matches = _matching_candidates(con, ev, same_pos_arcmin, gap_s, stokes)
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
            cur = con.execute("INSERT INTO candidate(name, stokes, created_utc, updated_utc) VALUES(?,?,?,?)",
                              (ev.get("name") or name_for(ev["utc_peak"], ev["ra"], ev["dec"], stokes), stokes,
                               now_utc(), now_utc()))
            cid = cur.lastrowid
        con.execute("""INSERT INTO event(event_id, cand_id, stamp, name, utc_peak, utc_start, utc_end, ra, dec, r_deg, pb, snr,
                       s_app_mjy, s_true_mjy, duration_s, window_s, stat, windows, vetoes, injection, bundle_dir, event_json,
                       stokes, sign)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (ev["event_id"], cid, ev["stamp"], ev.get("name"), ev["utc_peak"], ev["utc_start"], ev["utc_end"],
                     ev["ra"], ev["dec"], ev.get("r_deg"), ev.get("pb"), ev["snr"], ev.get("s_app_mjy"), ev.get("s_true_mjy"),
                     ev.get("duration_s"), ev.get("window_s"), ev.get("stat"), json.dumps(ev.get("windows_fired", [])),
                     json.dumps(ev.get("vetoes", [])), int(bool(ev.get("injection"))), bundle_dir, json.dumps(ev),
                     stokes, sign))
        _cand_from_events(con, cid)
    return cid


def bundle_stokes(bundle_dir: str, cj: dict) -> str:
    """chunk.json "stokes" (V bundles must carry it); a '<key>_V' directory without it counts as V too, and one that
    claims another Stokes is refused (it must never overwrite the I chunk row)."""
    dir_v = os.path.basename(bundle_dir.rstrip("/")).endswith("_V")
    s = norm_stokes(cj["stokes"]) if cj.get("stokes") else ("V" if dir_v else "I")
    if dir_v and s != "V":
        raise ValueError(f"{bundle_dir}: a <key>_V bundle with chunk.json stokes {cj.get('stokes')!r}")
    return s


def ingest_bundle(con, bundle_dir: str, same_pos_arcmin: float = 3.0, gap_s: float = 120.0) -> dict:
    """Ingest one h20 bundle (chunk.json + events.json, DONE present). Idempotent. A Stokes V bundle (chunk.json
    "stokes": "V") goes to the vchunk table and V candidates; it never touches the I chunk row."""
    cj = json.load(open(os.path.join(bundle_dir, "chunk.json")))
    evp = os.path.join(bundle_dir, "events.json")
    evs = json.load(open(evp)) if os.path.exists(evp) else []
    sig = cj.get("sigma_mjy") or {}
    stokes = bundle_stokes(bundle_dir, cj)
    if stokes == "V":
        xy = cj.get("xyphase")
        xa = cj.get("xyphase_applied", (xy or {}).get("applied") if isinstance(xy, dict) else None)
        upsert_vchunk(con, cj["stamp"], status=cj.get("status", "done"), detail=cj.get("error"),
                      t_proc_s=(cj.get("timings") or {}).get("total"), n_det=cj.get("n_detections"),
                      n_events=cj.get("n_events"), n_vetoed=cj.get("n_vetoed"), sigma13=sig.get("1"),
                      sigma26=sig.get("2"), sigma52=sig.get("4"), sigma103=sig.get("8"), flag_frac=cj.get("flag_frac"),
                      xyphase_applied=(None if xa is None else int(bool(xa))), xyphase=xy, bundle_dir=bundle_dir,
                      chunk_json=cj)
        cids = [ingest_event(con, ev, bundle_dir, same_pos_arcmin, gap_s, stokes="V") for ev in evs]
        return dict(stamp=cj["stamp"], stokes="V", n_events=len(evs), candidates=sorted(set(cids)))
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
    cids = [ingest_event(con, ev, bundle_dir, same_pos_arcmin, gap_s, stokes="I") for ev in evs]
    return dict(stamp=cj["stamp"], stokes="I", n_events=len(evs), candidates=sorted(set(cids)))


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


def latest_candidates(con, n: int = 10, include_vetoed: bool = False, include_injections: bool = False,
                      stokes: Optional[str] = None) -> list[dict]:
    """stokes: 'I' / 'V' / None (both)."""
    w, a = [], []
    if not include_vetoed:
        w.append("vetoed=0")
    if not include_injections:
        w.append("injection=0")
    if stokes:
        w.append("stokes=?"); a.append(norm_stokes(stokes))
    sql = "SELECT * FROM candidate" + (" WHERE " + " AND ".join(w) if w else "") + " ORDER BY utc_peak DESC LIMIT ?"
    return rows(con, sql, a + [n])


def search_candidates(con, t0: Optional[str] = None, t1: Optional[str] = None, snr_min: Optional[float] = None,
                      snr_max: Optional[float] = None, windows: Optional[Iterable[int]] = None,
                      ra: Optional[float] = None, dec: Optional[float] = None, radius_deg: Optional[float] = None,
                      labels: Optional[Iterable[str]] = None, include_vetoed: bool = False,
                      include_injections: bool = False, limit: int = 500, stokes: Optional[str] = None) -> list[dict]:
    """windows: subset of (13, 26, 52, 103) -> candidate must have fired in at least one of them.
    stokes: 'I' / 'V' / None (both)."""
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
        ws = [f"w{int(x)}=1" for x in windows if int(x) in (13, 26, 52, 103)]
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
    if stokes:
        w.append("stokes=?"); a.append(norm_stokes(stokes))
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
    """Other candidates of the same Stokes at the same position at any time (repeat detections)."""
    out = search_candidates(con, ra=cand["ra"], dec=cand["dec"], radius_deg=radius_arcmin / 60.0,
                            include_vetoed=True, include_injections=True, limit=200, stokes=cand.get("stokes") or "I")
    return [c for c in out if c["id"] != cand["id"]]


def _unix(utc: Optional[str]) -> float:
    try:
        return parse_utc(utc).timestamp() if utc else float("nan")
    except ValueError:
        return float("nan")


def stokes_associations(con, cands: list, radius_arcmin: float = 2.0, overlap_s: float = 600.0,
                        include_injections: bool = False) -> dict:
    """{cand id: [OTHER-Stokes candidates within radius_arcmin, at any time]} for the given candidate rows (I -> V, V ->
    I; user request 2026-12-12: "associate V transients with I transients and vice versa"). Each entry is the other
    candidate's row subset plus sep_arcmin, dt_s (its peak minus this one's) and overlap = True when the two share a
    chunk or their spans [utc_first, utc_last] come within overlap_s. Ordered overlapping first, then nearest."""
    if not cands:
        return {}
    allc = rows(con, "SELECT id, name, stokes, sign, ra, dec, utc_peak, utc_first, utc_last, stamps, label, injection, "
                     "snr, s_true_mjy FROM candidate" + ("" if include_injections else " WHERE injection=0"))
    if not allc:
        return {}
    ra = np.array([c["ra"] if c["ra"] is not None else np.nan for c in allc], float)
    dec = np.array([c["dec"] if c["dec"] is not None else np.nan for c in allc], float)
    stk = np.array([c["stokes"] or "I" for c in allc])
    out = {}
    for r in cands:
        if r.get("ra") is None or r.get("dec") is None:
            continue
        mine = r.get("stokes") or "I"
        idx = np.nonzero((stk != mine) & (np.abs(dec - r["dec"]) <= radius_arcmin / 60.0))[0]
        if not idx.size:
            continue
        sep = np.atleast_1d(ang_sep_deg(r["ra"], r["dec"], ra[idx], dec[idx])) * 60.0
        st_r = set(json.loads(r.get("stamps") or "[]"))
        a0, a1, ap = _unix(r.get("utc_first") or r.get("utc_peak")), _unix(r.get("utc_last") or r.get("utc_peak")), \
            _unix(r.get("utc_peak"))
        hits = []
        for s, i in zip(sep, idx):
            if not s <= radius_arcmin:
                continue
            c = allc[i]
            b0, b1 = _unix(c["utc_first"] or c["utc_peak"]), _unix(c["utc_last"] or c["utc_peak"])
            gap = max(a0, b0) - min(a1, b1)
            ov = bool(st_r & set(json.loads(c["stamps"] or "[]"))) or bool(gap <= overlap_s)
            hits.append(dict(c, sep_arcmin=float(s), dt_s=_unix(c["utc_peak"]) - ap, overlap=ov))
        if hits:
            hits.sort(key=lambda h: (not h["overlap"], h["sep_arcmin"]))
            out[r["id"]] = hits
    return out
