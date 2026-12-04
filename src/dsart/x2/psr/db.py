"""psrfold SQLite database (docs/x2/psrfold/CONTRACT.md).

Table ``transits`` is the contract table (the dashboard reads it). Table ``jobs``
is the scheduler's private, restart-safe state (posted spec, node host/path,
collection bookkeeping); WEB does not read it. WAL mode; one connection per
:class:`PsrDb`, guarded by a lock (the service's collector thread shares it).

``state``: scheduled | recording | collected | folded | failed | missing | cancelled.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DB_PATH = "/dataz/dsa110/operations/psrfold/psrfold.sqlite"
STATES = ("scheduled", "recording", "collected", "folded", "failed", "missing", "cancelled")

TRANSIT_COLUMNS = (
    ("job_id", "TEXT PRIMARY KEY"), ("psr", "TEXT"), ("mjd_transit", "REAL"), ("utc", "TEXT"),
    ("dec_pointing", "REAL"), ("dm_cat", "REAL"), ("p0_cat", "REAL"), ("s1400_mjy", "REAL"),
    ("w50_ms", "REAL"), ("binary", "INTEGER"), ("low_dm", "INTEGER"), ("state", "TEXT"),
    ("snr", "REAL"), ("snr_expected", "REAL"), ("efficiency", "REAL"), ("best_dm", "REAL"),
    ("best_p", "REAL"), ("tobs_s", "REAL"), ("valid_frac", "REAL"), ("plot_path", "TEXT"),
    ("archive_path", "TEXT"), ("fil_path", "TEXT"), ("result_path", "TEXT"), ("notes", "TEXT"),
    ("updated_unix", "REAL"),
)
_TCOLS = [c for c, _ in TRANSIT_COLUMNS]

JOB_COLUMNS = (
    ("job_id", "TEXT PRIMARY KEY"), ("psr", "TEXT"), ("psr_name", "TEXT"),
    ("mjd_transit", "REAL"), ("mjd_start", "REAL"), ("mjd_stop", "REAL"),
    ("dec_pointing", "REAL"), ("spec_json", "TEXT"), ("posted_unix", "REAL"),
    ("key_deleted", "INTEGER DEFAULT 0"), ("host", "TEXT"), ("node_path", "TEXT"),
    ("product_dir", "TEXT"), ("node_cleaned", "INTEGER DEFAULT 0"),
    ("cleanup_pending", "INTEGER DEFAULT 0"), ("attempts", "INTEGER DEFAULT 0"),
    ("last_status_json", "TEXT"), ("updated_unix", "REAL"),
)
_JCOLS = [c for c, _ in JOB_COLUMNS]


def _nan_to_none(v: Any) -> Any:
    if isinstance(v, float) and v != v:
        return None
    return v


class PsrDb:
    def __init__(self, path: str = DB_PATH) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = sqlite3.connect(self.path, timeout=30.0, check_same_thread=False,
                                    isolation_level=None)
        self._con.row_factory = sqlite3.Row
        with self._lock:
            self._con.execute("PRAGMA journal_mode=WAL")
            self._con.execute("PRAGMA synchronous=NORMAL")
            self._con.execute("CREATE TABLE IF NOT EXISTS transits ("
                              + ", ".join(f"{c} {t}" for c, t in TRANSIT_COLUMNS) + ")")
            self._con.execute("CREATE TABLE IF NOT EXISTS jobs ("
                              + ", ".join(f"{c} {t}" for c, t in JOB_COLUMNS) + ")")
            self._con.execute("CREATE INDEX IF NOT EXISTS transits_mjd ON transits (mjd_transit)")
            self._con.execute("CREATE INDEX IF NOT EXISTS transits_psr ON transits (psr)")

    def close(self) -> None:
        with self._lock:
            self._con.close()

    # ------------------------------------------------------------------ transits
    def upsert_transit(self, job_id: str, **fields: Any) -> None:
        bad = set(fields) - set(_TCOLS)
        if bad:
            raise KeyError(f"unknown transits columns {sorted(bad)}")
        if "state" in fields and fields["state"] not in STATES:
            raise ValueError(f"bad state {fields['state']!r}")
        fields = {k: _nan_to_none(v) for k, v in fields.items()}
        fields["updated_unix"] = time.time()
        with self._lock:
            cur = self._con.execute("SELECT 1 FROM transits WHERE job_id=?", (job_id,))
            if cur.fetchone() is None:
                cols = ["job_id"] + list(fields)
                self._con.execute(
                    f"INSERT INTO transits ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                    [job_id] + list(fields.values()))
            elif fields:
                self._con.execute(
                    f"UPDATE transits SET {', '.join(f'{k}=?' for k in fields)} WHERE job_id=?",
                    list(fields.values()) + [job_id])

    def get_transit(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            r = self._con.execute("SELECT * FROM transits WHERE job_id=?", (job_id,)).fetchone()
        return dict(r) if r is not None else None

    def transits(self, states: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
        q, args = "SELECT * FROM transits", []
        if states is not None:
            st = list(states)
            q += f" WHERE state IN ({', '.join('?' * len(st))})"
            args = st
        q += " ORDER BY mjd_transit"
        with self._lock:
            return [dict(r) for r in self._con.execute(q, args).fetchall()]

    def find_transit(self, psr: str, mjd_transit: float, *, tol_days: float = 1.0 / 24,
                     exclude_states: Iterable[str] = ("cancelled",)) -> Optional[Dict[str, Any]]:
        """An existing (non-excluded) row of ``psr`` whose transit is within ``tol_days``."""
        ex = list(exclude_states)
        q = ("SELECT * FROM transits WHERE psr=? AND abs(mjd_transit - ?) < ?"
             + (f" AND state NOT IN ({', '.join('?' * len(ex))})" if ex else ""))
        with self._lock:
            r = self._con.execute(q, [psr, float(mjd_transit), float(tol_days)] + ex).fetchone()
        return dict(r) if r is not None else None

    def job_id_exists(self, job_id: str) -> bool:
        with self._lock:
            a = self._con.execute("SELECT 1 FROM transits WHERE job_id=?", (job_id,)).fetchone()
            b = self._con.execute("SELECT 1 FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        return a is not None or b is not None

    # ------------------------------------------------------------------ jobs (private)
    def upsert_job(self, job_id: str, **fields: Any) -> None:
        bad = set(fields) - set(_JCOLS)
        if bad:
            raise KeyError(f"unknown jobs columns {sorted(bad)}")
        if "spec_json" in fields and not isinstance(fields["spec_json"], str):
            fields["spec_json"] = json.dumps(fields["spec_json"])
        if "last_status_json" in fields and not isinstance(fields["last_status_json"], (str, type(None))):
            fields["last_status_json"] = json.dumps(fields["last_status_json"])
        fields["updated_unix"] = time.time()
        with self._lock:
            cur = self._con.execute("SELECT 1 FROM jobs WHERE job_id=?", (job_id,))
            if cur.fetchone() is None:
                cols = ["job_id"] + list(fields)
                self._con.execute(
                    f"INSERT INTO jobs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                    [job_id] + list(fields.values()))
            else:
                self._con.execute(
                    f"UPDATE jobs SET {', '.join(f'{k}=?' for k in fields)} WHERE job_id=?",
                    list(fields.values()) + [job_id])

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            r = self._con.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if r is None:
            return None
        d = dict(r)
        d["spec"] = json.loads(d["spec_json"]) if d.get("spec_json") else None
        return d

    def jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = [dict(r) for r in self._con.execute("SELECT * FROM jobs ORDER BY mjd_start")]
        for d in rows:
            d["spec"] = json.loads(d["spec_json"]) if d.get("spec_json") else None
        return rows
