"""1 Hz antenna telemetry for the elevation calibration.

The recorder reads every ``/mon/ant/N`` in one etcd range call per second
(~7 ms) and keeps the fields the fit and the history need. The record's
own ``time`` (the LabJack read time, MJD) is used, not the read time.
:func:`load_influx` rebuilds the same thing from Influx ``antmon`` for
re-analysis of past runs.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Dict, List, Optional

import numpy as np

from .fit import AntTelemetry

FIELDS = ("ant_el", "drv_state", "ant_cmd_el", "ant_el_err", "collim",
          "focus_temp", "motor_temp", "lj_temp")


class TelemetryRecorder:
    """Background 1 Hz sampler of ``/mon/ant/*``."""

    def __init__(self, etcd_client, prefix: str = "/mon/ant/", period_s: float = 1.0):
        self._etcd = etcd_client
        self._prefix = prefix
        self._period = float(period_s)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._rows: Dict[int, List[tuple]] = {}
        self._last_time: Dict[int, float] = {}
        self._thread: Optional[threading.Thread] = None
        self.errors = 0

    def start(self) -> "TelemetryRecorder":
        self._thread = threading.Thread(target=self._run, name="elcal-telemetry", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def sample_once(self) -> int:
        n = 0
        for value, meta in self._etcd.get_prefix(self._prefix):
            try:
                d = json.loads(value)
                ant = int(d["ant_num"])
                t = float(d["time"])
            except (ValueError, KeyError, TypeError):
                continue
            if self._last_time.get(ant) == t:            # not refreshed since last poll
                continue
            self._last_time[ant] = t
            row = (t,) + tuple(float(d.get(f, np.nan)) if d.get(f) is not None else np.nan
                               for f in FIELDS)
            with self._lock:
                self._rows.setdefault(ant, []).append(row)
            n += 1
        return n

    def _run(self) -> None:
        nxt = time.monotonic()
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception:                                   # noqa: BLE001
                self.errors += 1
            nxt += self._period
            self._stop.wait(max(0.0, nxt - time.monotonic()))

    def arrays(self) -> Dict[int, np.ndarray]:
        """``{ant: (n, 1 + len(FIELDS))}`` rows sorted by time."""
        with self._lock:
            return {a: np.array(sorted(r)) for a, r in self._rows.items() if r}

    def latest(self) -> Dict[int, Dict[str, float]]:
        out = {}
        with self._lock:
            for a, r in self._rows.items():
                if r:
                    out[a] = dict(zip(("time",) + FIELDS, r[-1]))
        return out


def to_fit_telemetry(arrays: Dict[int, np.ndarray]) -> Dict[int, AntTelemetry]:
    i_el, i_st = 1 + FIELDS.index("ant_el"), 1 + FIELDS.index("drv_state")
    return {a: AntTelemetry(v[:, 0], v[:, i_el], v[:, i_st]) for a, v in arrays.items() if len(v)}


def load_influx(t0_mjd: float, t1_mjd: float, host: str = "lxd110h20.pro.pvt",
                port: int = 8086, db: str = "dsa110") -> Dict[int, np.ndarray]:
    """``antmon`` rows in the :class:`TelemetryRecorder` layout (Influx point
    time stands in for the record time)."""
    from influxdb import InfluxDBClient
    from astropy.time import Time
    c = InfluxDBClient(host, port, database=db)
    t0 = Time(t0_mjd, format="mjd").isot + "Z"
    t1 = Time(t1_mjd, format="mjd").isot + "Z"
    q = (f"SELECT {', '.join(FIELDS)} FROM antmon WHERE time >= '{t0}' AND time < '{t1}' "
         "GROUP BY ant_num")
    out: Dict[int, np.ndarray] = {}
    for (_, tags), pts in c.query(q, epoch="ms").items():
        rows = [(p["time"] / 86400000.0 + 40587.0,) +
                tuple(np.nan if p.get(f) is None else float(p[f]) for f in FIELDS) for p in pts]
        if rows:
            out[int(tags["ant_num"])] = np.array(rows)
    return out
