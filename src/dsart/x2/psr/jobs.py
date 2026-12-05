"""Node-side pulsar-track jobs: etcd ``/cmd/psrtrack/<job_id>`` polling + status.

:class:`TrackJob` is one job spec (docs/x2/psrfold/CONTRACT.md); :class:`EtcdLink`
is the search half's ONE background thread to etcd for the tap: it polls the
job prefix every ``poll_s`` (default 5 s) into an immutable snapshot the cycle
thread reads without locking, and publishes coalesced status payloads
(``/mon/psrtrack/<job_id>/s<sid>g<g>``, latest per key) every ``flush_s``.
Nothing here ever blocks the caller: :meth:`EtcdLink.publish` is a dict store
under a lock, :meth:`EtcdLink.snapshot` returns a reference. A failed poll keeps
the previous snapshot (a transient etcd error must not cancel jobs).

The etcd client is the one the search service already uses for its monitoring
keys (``dsautils.dsa_store.DsaStore``; prefix reads through its raw etcd3
client, ``store.get_etcd().get_prefix``, as ``inject.cal_probe_shadow``).
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

__all__ = ["CMD_PREFIX", "MON_PREFIX", "SCHEMAS", "SOURCES", "TrackJob", "parse_jobs",
           "status_key", "EtcdLink", "JobSnapshot"]

_LOG = logging.getLogger("dsart.x2.psr.jobs")

CMD_PREFIX = "/cmd/psrtrack/"
#: job schemas this tap reads: 1 = box only (every tap); 2 = adds ``segments`` (box / ring
#: per time range; ring = the fan-beam tap). Taps before x2/fu-psr skip schema 2 as bad
#: jobs, so a ring job never records as an aliased box beam on an old tap.
SCHEMAS = (1, 2)
MON_PREFIX = "/mon/psrtrack/"


def status_key(job_id: str, sid: int, g: int) -> str:
    return f"{MON_PREFIX}{job_id}/s{int(sid)}g{int(g)}"


#: per-row tap sources (``segments`` of a schema-2 job, beam.json ``segments``)
SOURCES = ("box", "ring")
SRC_GAP = "gap"


@dataclass(frozen=True)
class TrackJob:
    job_id: str
    psr: str
    dm: float
    coarse_d: int
    fine_global: int
    priority: float
    mjd_start: float
    mjd_stop: float
    track: np.ndarray                 # [n, 3] (mjd, l_rad, m_rad), mjd ascending
    created_unix: float = 0.0
    spec: dict = field(default_factory=dict)     # the JSON without "track"
    #: "box" (schema 1, or every segment box), "ring" (every segment ring) or "mixed"
    kind: str = "box"
    #: schema 2: ``[[mjd_from, mjd_to], ...]`` with ``seg_src`` ("box" | "ring") each,
    #: ascending, covering the window; None = the whole job is "box" (schema 1)
    seg_mjd: Optional[np.ndarray] = None
    seg_src: Tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, d: dict) -> "TrackJob":
        tr = np.asarray(d["track"], dtype=np.float64)
        if tr.ndim != 2 or tr.shape[1] != 3 or tr.shape[0] < 1:
            raise ValueError(f"track shape {tr.shape}")
        if not np.all(np.isfinite(tr)):
            raise ValueError("non-finite track")
        tr = tr[np.argsort(tr[:, 0], kind="stable")]
        schema = int(d.get("schema", 1))
        seg_mjd, seg_src = None, ()
        if schema >= 2 and d.get("segments") is not None:
            seg_mjd, seg_src = _parse_segments(d["segments"])
        kind = ("box" if seg_mjd is None or all(x == "box" for x in seg_src)
                else "ring" if all(x == "ring" for x in seg_src) else "mixed")
        if "kind" in d and str(d["kind"]) != kind:
            raise ValueError(f"kind {d['kind']!r} != segments ({kind})")
        if kind != "box" and schema < 2:
            raise ValueError("ring segments need schema 2")
        job = cls(job_id=str(d["job_id"]), psr=str(d.get("psr", d["job_id"])),
                  dm=float(d["dm"]), coarse_d=int(d["coarse_d"]),
                  fine_global=int(d.get("fine_global", -1)), priority=float(d.get("priority", 0.0)),
                  mjd_start=float(d["mjd_start"]), mjd_stop=float(d["mjd_stop"]), track=tr,
                  created_unix=float(d.get("created_unix", 0.0)),
                  spec={k: v for k, v in d.items() if k not in ("track", "segments")},
                  kind=kind, seg_mjd=seg_mjd, seg_src=seg_src)
        if not (job.mjd_stop > job.mjd_start):
            raise ValueError("mjd_stop <= mjd_start")
        if "/" in job.job_id or job.job_id in ("", ".", ".."):
            raise ValueError(f"bad job_id {job.job_id!r}")
        return job

    def src_at(self, mjd: float) -> str:
        """The tap source ("box" | "ring") of the segment covering ``mjd`` (the nearest
        segment outside them; "box" for a schema-1 job)."""
        if self.seg_mjd is None:
            return "box"
        i = int(np.searchsorted(self.seg_mjd[:, 0], mjd, side="right")) - 1
        return self.seg_src[min(max(i, 0), len(self.seg_src) - 1)]

    def covers(self, mjd: float, *, slack_s: float = 15.0, max_gap_s: float = 60.0) -> bool:
        """``lm_at(mjd) is not None`` without the interpolation."""
        t = self.track[:, 0]
        sl = slack_s / 86400.0
        if not (t[0] - sl <= mjd <= t[-1] + sl):
            return False
        if t.size > 1:
            i = int(np.searchsorted(t, mjd))
            if 0 < i < t.size and (t[i] - t[i - 1]) * 86400.0 > max_gap_s:
                return False
        return True

    def lm_at(self, mjd: float, *, slack_s: float = 15.0, max_gap_s: float = 60.0
              ) -> Optional[Tuple[float, float]]:
        """``(l_rad, m_rad)`` linearly interpolated in MJD, or None when no
        track point covers ``mjd`` (outside ``[first - slack, last + slack]``
        or inside a gap between points longer than ``max_gap_s``)."""
        t = self.track[:, 0]
        sl = slack_s / 86400.0
        if not (t[0] - sl <= mjd <= t[-1] + sl):
            return None
        if t.size > 1:
            i = int(np.searchsorted(t, mjd))
            if 0 < i < t.size and (t[i] - t[i - 1]) * 86400.0 > max_gap_s:
                return None
            return (float(np.interp(mjd, t, self.track[:, 1])),
                    float(np.interp(mjd, t, self.track[:, 2])))
        return float(self.track[0, 1]), float(self.track[0, 2])


def _parse_segments(segs) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """``[[mjd_from, mjd_to, "box"|"ring"], ...]`` -> (``[n, 2]`` float64, sources)."""
    if not isinstance(segs, (list, tuple)) or not segs:
        raise ValueError("segments must be a non-empty list")
    mj, src = [], []
    for sg in segs:
        if not isinstance(sg, (list, tuple)) or len(sg) != 3:
            raise ValueError(f"segment {sg!r}: want [mjd_from, mjd_to, src]")
        a, b, s_ = float(sg[0]), float(sg[1]), str(sg[2])
        if s_ not in SOURCES:
            raise ValueError(f"segment source {s_!r}: one of {SOURCES}")
        if not (math.isfinite(a) and math.isfinite(b) and b > a):
            raise ValueError(f"segment {sg!r}: bad mjd range")
        mj.append((a, b))
        src.append(s_)
    m = np.asarray(mj, dtype=np.float64)
    if np.any(m[1:, 0] < m[:-1, 1] - 1e-9):
        raise ValueError("segments overlap or are not ascending")
    return m, tuple(src)


def _decode(value) -> Optional[dict]:
    try:
        if isinstance(value, (bytes, bytearray)):
            value = json.loads(value.decode("utf-8"))
        elif isinstance(value, str):
            value = json.loads(value)
    except Exception:                                    # noqa: BLE001
        return None
    return value if isinstance(value, dict) else None


def parse_jobs(pairs: Iterable[Tuple[str, object]]) -> Tuple[Dict[str, TrackJob], int]:
    """``{job_id: TrackJob}`` from ``(key, value)`` pairs (value JSON bytes /
    str / dict); malformed entries are skipped and counted."""
    out: Dict[str, TrackJob] = {}
    bad = 0
    for key, value in pairs:
        d = _decode(value)
        if d is None:
            bad += 1
            continue
        try:
            if int(d.get("schema", 1)) not in SCHEMAS:
                raise ValueError(f"schema {d.get('schema')}")
            job = TrackJob.from_dict(d)
            kid = str(key).rstrip("/").rsplit("/", 1)[-1] if key else job.job_id
            if kid and kid != job.job_id:
                raise ValueError(f"key {key} != job_id {job.job_id}")
        except Exception as exc:                         # noqa: BLE001
            bad += 1
            _LOG.debug("psrtrack: bad job %s: %s", key, exc)
            continue
        out[job.job_id] = job
    return out, bad


@dataclass(frozen=True)
class JobSnapshot:
    jobs: Dict[str, TrackJob]
    seq: int                          # successful polls so far (0 = none yet)
    t_unix: float


def _sanitize(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else 0.0
    if isinstance(x, dict):
        return {k: _sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_sanitize(v) for v in x]
    if isinstance(x, (np.floating,)):
        return _sanitize(float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


class EtcdLink(threading.Thread):
    """Background etcd poll (job prefix) + coalesced status publisher.

    ``get_prefix() -> iterable of (key, value)`` and ``put(key, dict)`` default
    to a lazily created ``DsaStore``; tests pass fakes.
    """

    def __init__(self, *, poll_s: float = 5.0, flush_s: float = 1.0,
                 get_prefix: Optional[Callable[[], Iterable]] = None,
                 put: Optional[Callable[[str, dict], None]] = None,
                 prefix: str = CMD_PREFIX) -> None:
        super().__init__(daemon=True, name="x2-psrtrack-etcd")
        self.poll_s = max(0.5, float(poll_s))
        self.flush_s = max(0.1, float(flush_s))
        self.prefix = prefix
        self._get_prefix = get_prefix
        self._put = put
        self._store = None
        self._snap = JobSnapshot({}, 0, 0.0)
        self._pending: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._wake = threading.Event()
        self.counters = dict(polls=0, poll_fail=0, bad_jobs=0, puts=0, put_fail=0)

    # -- non-blocking API (cycle thread / writer thread) -------------------
    def snapshot(self) -> JobSnapshot:
        return self._snap

    def publish(self, key: str, payload: dict) -> None:
        with self._lock:
            self._pending[key] = dict(payload)

    def flush_now(self) -> None:
        self._wake.set()

    # -- etcd side ---------------------------------------------------------
    def _store_obj(self):
        if self._store is None:
            from dsautils.dsa_store import DsaStore
            self._store = DsaStore()
        return self._store

    def poll_once(self) -> bool:
        try:
            if self._get_prefix is not None:
                pairs = list(self._get_prefix())
            else:
                client = self._store_obj().get_etcd()
                pairs = [(getattr(meta, "key", b"").decode("utf-8", "replace")
                          if isinstance(getattr(meta, "key", None), (bytes, bytearray))
                          else "", value) for value, meta in client.get_prefix(self.prefix)]
        except Exception as exc:                         # noqa: BLE001
            self.counters["poll_fail"] += 1
            if self.counters["poll_fail"] in (1, 10, 100) or self.counters["poll_fail"] % 1000 == 0:
                _LOG.warning("psrtrack: etcd poll of %s failed (%d): %s", self.prefix,
                             self.counters["poll_fail"], exc)
            return False
        jobs, bad = parse_jobs(pairs)
        self.counters["bad_jobs"] = bad
        self.counters["polls"] += 1
        self._snap = JobSnapshot(jobs, self._snap.seq + 1, time.time())
        return True

    def flush_once(self) -> None:
        with self._lock:
            items, self._pending = self._pending, {}
        for key, payload in items.items():
            try:
                if self._put is not None:
                    self._put(key, _sanitize(payload))
                else:
                    self._store_obj().put_dict(key, _sanitize(payload))
                self.counters["puts"] += 1
            except Exception as exc:                     # noqa: BLE001
                self.counters["put_fail"] += 1
                if self.counters["put_fail"] in (1, 10, 100):
                    _LOG.warning("psrtrack: etcd put %s failed: %s", key, exc)

    def run(self) -> None:
        next_poll = 0.0
        while not self._stop_ev.is_set():
            now = time.monotonic()
            if now >= next_poll:
                self.poll_once()
                next_poll = now + self.poll_s
            self.flush_once()
            self._wake.wait(self.flush_s)
            self._wake.clear()
        self.flush_once()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop_ev.set()
        self._wake.set()
        if self.is_alive():
            self.join(timeout_s)


def jobs_from_list(jobs: List[dict]) -> Dict[str, TrackJob]:
    """Test helper: ``{job_id: TrackJob}`` from job dicts."""
    return {j["job_id"]: TrackJob.from_dict(j) for j in jobs}
