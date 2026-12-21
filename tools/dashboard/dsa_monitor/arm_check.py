"""Post-arm verification for the Control tab (2026-12-05).

At the 10:57 UTC 2026-12-05 arm both captures on corr node n10 missed the
``UTC_START`` poke. Every search DM then ran on 60/64 streams for 16 min and
nothing alarmed: the readiness signals (corr_fast "ready sentinel", search
"engine primed") cannot see an unarmed capture (docs/x2/gridkern/RESULTS.md
§6.1, §9 item 5). This module is the check the operator used to run by hand
(``verify_arm.sh``), read from etcd only:

1. **Captures.** Every corr node runs two captures (UDP ports 4011/4012).
   Each must report, at ``/mon/corr_rt/<cn>/capture/<port>`` (capture_control
   sidecar, 2 s cadence), that it is writing voltages
   (:func:`control_store._capture_is_writing`), from a fresh mon tick, armed
   for the current arm seq (``/mon/snap/1/utc_start_rt``, compared modulo the
   2^35 wrap). The orchestrator's own poke confirmation
   (``/mon/corr_rt/<cn>/arm_verify``) is reported alongside.
2. **Search streams.** Every search DM publishes ``fanin_streams_present`` /
   ``fanin_streams_expected`` at ``/mon/search_rt/<sid>/dm/<d>`` (2 s
   cadence). A single sample is noisy: one late row in one stream drops the
   count for that cycle, and n01's lossy input link keeps its DMs at 56-63
   most cycles (§9 items 8 and 12). So the check takes several samples and
   calls a DM *short* only if it is below expected in every one of them.
   A dead corr node (an unarmed capture) removes its streams from EVERY DM on
   EVERY search node, whereas a lossy link touches one search node: so the
   streams check **fails** only when every DM on every reporting search node
   is short (a corr-side loss) or a search node is not reporting, and it
   **warns** when some DMs are short on some nodes.

3. **Data disk** (user request 2026-12-21). ``/dataz`` on the dashboard
   host (h23) holds the candidates, voltage dumps, calibration MSs, C1/C2
   cluster output, HI zoom and slow-transient products. It is checked on
   every poll, armed or not. At or above :data:`DISK_MAJOR_PCT` used (``df``'s
   rounded-up Use%), or if it is unmounted or read-only, the result carries a
   **major warning** (``major_warnings``) that the banner shows in red. That
   does not change the arm verdict beyond lifting ``pass`` to ``warn``: the arm
   itself is fine, but the data has nowhere to go.

Verdicts: ``pass`` / ``warn`` / ``fail``; ``pending`` while the arm is younger
than ``settle_s`` and not yet passing; ``idle`` when the corr fleet is not
running or has not been armed since its last start. Read-only: nothing here
writes etcd or sends a verb.
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Iterable, Optional

from control_store import (
    CAPTURE_UDP_PORTS,
    CORR_CN_IDS,
    SEARCH_CN_IDS,
    ControlStore,
    _capture_is_writing,
)

#: SNAP wire-sequence wrap (35-bit counter); capture arm values may be lifted
#: into the capture's unwrapped era by whole wraps.
SEQ_WRAP: int = 1 << 35

#: A capture / DM mon doc older than this is "not reporting" (s).
FRESH_S: float = 15.0
#: Before this many seconds after the arm verb, failures read ``pending``.
DEFAULT_SETTLE_S: float = 45.0
#: Search-DM samples and spacing (the DM docs are republished every 2 s).
DEFAULT_SAMPLES: int = 3
DEFAULT_INTERVAL_S: float = 2.0
#: Corr orchestrator heartbeat older than this == node not reporting (s).
CORR_STALE_S: float = 25.0
#: The h23 data disk (one ZFS dataset, no children, so statvfs == df).
DATA_DISK_PATH: str = "/dataz"
#: Major warning at or above this Use% (user 2026-12-21: ">= 95% full").
DISK_MAJOR_PCT: int = 95


def _tib(nbytes: int) -> str:
    return f"{nbytes / float(1 << 40):.1f} TiB"


def check_data_disk(
    path: str = DATA_DISK_PATH,
    *,
    major_pct: float = DISK_MAJOR_PCT,
    statvfs: Callable[[str], Any] = os.statvfs,
    ismount: Callable[[str], bool] = os.path.ismount,
) -> dict[str, Any]:
    """Use% / free space of the data disk, as ``df`` reports them.

    ``level`` is ``ok``, ``major`` (>= ``major_pct`` used, read-only, or not
    mounted) or ``error`` (could not stat it). ``label`` is the short form for
    the banner chip and ``summary`` the long form. Never raises.
    """
    out: dict[str, Any] = {
        "path": path, "major_pct": major_pct, "level": "ok", "used_pct": None,
        "free_bytes": None, "size_bytes": None, "read_only": None,
    }
    try:
        if not ismount(path):
            out.update(level="major", label=f"{path} NOT MOUNTED",
                       summary=f"{path} is not mounted: anything written there "
                               "lands on the root disk")
            return out
        s = statvfs(path)
    except OSError as exc:
        out.update(level="error", label=f"{path} unreadable",
                   summary=f"{path}: cannot read disk usage ({exc})")
        return out
    frsize = int(s.f_frsize or s.f_bsize)
    used = (int(s.f_blocks) - int(s.f_bfree)) * frsize
    free = int(s.f_bavail) * frsize
    denom = used + free
    pct = -(-used * 100 // denom) if denom > 0 else 100   # df's Use%, rounded up
    ro = bool(int(s.f_flag) & os.ST_RDONLY)
    out.update(used_pct=int(pct), free_bytes=free,
               size_bytes=int(s.f_blocks) * frsize, read_only=ro)
    problems = []
    if pct >= major_pct:
        problems.append(f"{pct}% FULL")
    if ro:
        problems.append("READ-ONLY")
    if problems:
        out.update(
            level="major", label=f"{path} " + ", ".join(problems),
            summary=(f"{path} " + ", ".join(problems) + f": {_tib(free)} free "
                     "(candidates, voltage dumps and calibration are written here)"))
    else:
        out.update(label=f"{path} {pct}%",
                   summary=f"{path} {pct}% used, {_tib(free)} free")
    return out


def _node(cn: int) -> str:
    """corr cn_id -> short host name used in messages (cn 10 -> n10)."""
    return f"n{int(cn):02d}"


def _get(store: ControlStore, key: str) -> Any:
    try:
        return store.get_dict(key)
    except Exception:                                              # noqa: BLE001
        return None


def _arm_reference(store: ControlStore) -> dict[str, Any]:
    """The current arm: seq (``/mon/snap/1/utc_start_rt``) and the verb's
    wall time (``/mon/snap/1/armed_mjd.verb_wall_mjd``), both written by
    every corr orchestrator on ``utc_start``."""
    seq: Optional[int] = None
    rt = _get(store, "/mon/snap/1/utc_start_rt")
    if isinstance(rt, dict) and isinstance(rt.get("val"), int):
        seq = int(rt["val"])
    arm_unix: Optional[float] = None
    am = _get(store, "/mon/snap/1/armed_mjd")
    if isinstance(am, dict):
        if seq is None and isinstance(am.get("arm_seq"), int):
            seq = int(am["arm_seq"])
        v = am.get("verb_wall_mjd")
        if isinstance(v, (int, float)):
            arm_unix = (float(v) - 40587.0) * 86400.0
    return {"seq": seq, "arm_unix": arm_unix}


def check_captures(
    store: ControlStore,
    *,
    arm_seq: Optional[int],
    now_unix: float,
    cn_ids: Iterable[int] = CORR_CN_IDS,
    ports: Iterable[int] = CAPTURE_UDP_PORTS,
) -> dict[str, Any]:
    """One pass over the 32 capture mon keys (+ each node's arm_verify)."""
    ports = tuple(ports)
    rows: list[dict[str, Any]] = []
    bad: list[dict[str, Any]] = []
    notes: list[str] = []
    for cn in cn_ids:
        av = _get(store, f"/mon/corr_rt/{cn}/arm_verify")
        if isinstance(av, dict) and (arm_seq is None or av.get("seq") == arm_seq):
            for cport, lane in sorted((av.get("lanes") or {}).items()):
                if isinstance(lane, dict) and int(lane.get("sends") or 1) > 1:
                    notes.append(
                        f"{_node(cn)} ctl {cport}: poke needed {lane.get('sends')} sends"
                        + ("" if lane.get("confirmed") else " and never confirmed"))
            if av.get("ok") is False and not av.get("lanes"):
                notes.append(f"{_node(cn)}: orchestrator could not verify its arm "
                             f"({av.get('n_unverifiable')} capture(s) without mon shm)")
        for p in ports:
            d = _get(store, f"/mon/corr_rt/{cn}/capture/{p}")
            row: dict[str, Any] = {"cn": cn, "node": _node(cn), "port": p, "ok": False}
            if not isinstance(d, dict):
                row["reason"] = "no capture mon key"
            else:
                state = str(d.get("arm_state", "?"))
                row["arm_state"] = state
                row["utc_start_specnum"] = d.get("utc_start_specnum")
                last_ns = d.get("last_update_utc_ns")
                age_s = (now_unix - last_ns / 1e9) if isinstance(last_ns, int) else None
                row["age_s"] = None if age_s is None else round(age_s, 1)
                start = d.get("utc_start_specnum")
                if d.get("shm_status") == "missing" or state == "UNAVAILABLE":
                    row["reason"] = f"capture not running ({d.get('reason', 'shm missing')})"
                elif age_s is None or age_s > FRESH_S:
                    row["reason"] = f"capture mon stale ({row['age_s']} s)"
                elif (arm_seq is not None and isinstance(start, int)
                      and (start - arm_seq) % SEQ_WRAP != 0):
                    row["reason"] = (f"armed for {start}, not the current arm {arm_seq}"
                                     if state in ("ARMED", "WRITING")
                                     else f"{state} (never received UTC_START-{arm_seq})")
                elif not _capture_is_writing(d):
                    row["reason"] = (f"{state} (window not open yet)" if state == "ARMED"
                                     else state)
                else:
                    row["ok"] = True
            rows.append(row)
            if not row["ok"]:
                bad.append(row)
    return {
        "ok": not bad,
        "n_total": len(rows),
        "n_writing": len(rows) - len(bad),
        "bad": bad,
        "notes": notes,
        "rows": rows,
    }


def check_search_streams(
    store: ControlStore,
    *,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    samples: int = DEFAULT_SAMPLES,
    interval_s: float = DEFAULT_INTERVAL_S,
    search_cn_ids: Iterable[int] = SEARCH_CN_IDS,
) -> dict[str, Any]:
    """Sample every search DM ``samples`` times; classify short DMs."""
    search_cn_ids = tuple(search_cn_ids)
    # key -> list of (ts_wall_unix, present, expected); dedupe on ts.
    seen: dict[str, dict[float, tuple[int, int]]] = {}
    sid_of: dict[str, int] = {}
    errors: list[str] = []
    for i in range(max(1, int(samples))):
        if i:
            sleep(interval_s)
        t = now()
        for sid in search_cn_ids:
            try:
                docs = store.get_prefix_dicts(f"/mon/search_rt/{sid}/dm/")
            except Exception as exc:                               # noqa: BLE001
                errors.append(f"search {sid}: {type(exc).__name__}: {exc}")
                continue
            for key, d in docs.items():
                if not isinstance(d, dict):
                    continue
                ts = d.get("ts_wall_unix")
                p, e = d.get("fanin_streams_present"), d.get("fanin_streams_expected")
                if not isinstance(ts, (int, float)) or t - ts > FRESH_S:
                    continue
                if not isinstance(p, int) or not isinstance(e, int) or e <= 0:
                    continue
                seen.setdefault(key, {})[float(ts)] = (p, e)
                sid_of[key] = sid
    dms: list[dict[str, Any]] = []
    for key in sorted(seen, key=lambda k: (sid_of[k], int(k.rsplit("/", 1)[1])
                                           if k.rsplit("/", 1)[1].isdigit() else 0)):
        vals = [seen[key][ts] for ts in sorted(seen[key])]
        pres = [p for p, _ in vals]
        exp = vals[-1][1]
        dms.append({
            "key": key, "sid": sid_of[key], "dm": key.rsplit("/", 1)[1],
            "n": len(vals), "min": min(pres), "max": max(pres), "expected": exp,
            "short": all(p < e for p, e in vals),
            "deficit": exp - max(pres),
        })
    reporting = sorted({d["sid"] for d in dms})
    silent = [sid for sid in search_cn_ids if sid not in reporting]
    short = [d for d in dms if d["short"]]
    short_sids = sorted({d["sid"] for d in short})
    # Corr-side loss: every DM on every reporting node short.
    common_deficit = min((d["deficit"] for d in dms), default=0) if dms else 0
    corr_side = bool(dms) and all(d["short"] for d in dms) and common_deficit > 0
    if silent or corr_side:
        verdict = "fail"
    elif short:
        verdict = "warn"
    else:
        verdict = "pass"
    return {
        "verdict": verdict,
        "n_dms": len(dms),
        "n_short": len(short),
        "reporting_search_nodes": reporting,
        "silent_search_nodes": silent,
        "short_search_nodes": short_sids,
        "corr_side_loss": corr_side,
        "common_deficit": int(common_deficit) if corr_side else 0,
        "samples": int(samples),
        "short": short,
        "dms": dms,
        "errors": errors,
    }


def _corr_running(store: ControlStore, now_unix: float,
                  cn_ids: Iterable[int]) -> dict[int, float]:
    """``{cn: start_unix}`` for every fresh corr orchestrator in state running."""
    now_mjd = now_unix / 86400.0 + 40587.0
    out: dict[int, float] = {}
    for cn in cn_ids:
        d = _get(store, f"/mon/corr_rt/{cn}")
        if not isinstance(d, dict) or str(d.get("state")) != "running":
            continue
        try:
            age = (now_mjd - float(d["time_mjd"])) * 86400.0
        except (KeyError, TypeError, ValueError):
            continue
        if not -5.0 <= age <= CORR_STALE_S:
            continue
        try:
            out[cn] = now_unix - float(d.get("uptime_s") or 0.0)
        except (TypeError, ValueError):
            out[cn] = now_unix
    return out


def check_post_arm(
    store: ControlStore,
    *,
    samples: int = DEFAULT_SAMPLES,
    interval_s: float = DEFAULT_INTERVAL_S,
    settle_s: float = DEFAULT_SETTLE_S,
    corr_cn_ids: Iterable[int] = CORR_CN_IDS,
    search_cn_ids: Iterable[int] = SEARCH_CN_IDS,
    ports: Iterable[int] = CAPTURE_UDP_PORTS,
    now: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    disk_check: Optional[Callable[[], dict[str, Any]]] = None,
) -> dict[str, Any]:
    """The full post-arm check plus the data-disk check; JSON-ready."""
    disk = (disk_check or check_data_disk)()
    out = _check_arm(store, samples=samples, interval_s=interval_s,
                     settle_s=settle_s, corr_cn_ids=corr_cn_ids,
                     search_cn_ids=search_cn_ids, ports=ports, now=now, sleep=sleep)
    out["disk"] = disk
    major = disk.get("level") == "major"
    out["major_warnings"] = [disk.get("label", disk.get("path", "disk"))] if major else []
    parts = [p for p in (out.get("summary"), disk.get("summary")) if p]
    if major:
        parts.reverse()                     # the disk problem leads
    out["summary"] = "; ".join(parts)
    if disk.get("level") in ("major", "error") and out.get("verdict") == "pass":
        out["verdict"] = "warn"
    return out


def _check_arm(
    store: ControlStore,
    *,
    samples: int,
    interval_s: float,
    settle_s: float,
    corr_cn_ids: Iterable[int],
    search_cn_ids: Iterable[int],
    ports: Iterable[int],
    now: Callable[[], float],
    sleep: Callable[[float], None],
) -> dict[str, Any]:
    """Captures + search fan-in (items 1-2 of the module docstring)."""
    corr_cn_ids = tuple(corr_cn_ids)
    t0 = now()
    arm = _arm_reference(store)
    running = _corr_running(store, t0, corr_cn_ids)
    out: dict[str, Any] = {
        "ok": True,
        "t_unix": t0,
        "arm_seq": arm["seq"],
        "arm_unix": arm["arm_unix"],
        "arm_age_s": (None if arm["arm_unix"] is None
                      else round(t0 - arm["arm_unix"], 1)),
        "corr_running": len(running),
        "corr_total": len(corr_cn_ids),
    }
    if not running:
        out.update(verdict="idle", summary="corr fleet not running; nothing to verify")
        return out
    # Idle only if the whole running fleet was (re)started after the last
    # arm. A single node restarted after the arm is checked, and fails:
    # its captures are waiting for a UTC_START that will not come again.
    first_start = min(running.values())
    if arm["arm_unix"] is None or arm["arm_unix"] < first_start - 5.0:
        out.update(verdict="idle",
                   summary="not armed since the last start (no utc_start yet)")
        return out

    caps = check_captures(store, arm_seq=arm["seq"], now_unix=t0,
                          cn_ids=corr_cn_ids, ports=ports)
    streams = check_search_streams(store, now=now, sleep=sleep, samples=samples,
                                   interval_s=interval_s, search_cn_ids=search_cn_ids)
    out["captures"] = caps
    out["streams"] = streams
    not_running = [_node(cn) for cn in corr_cn_ids if cn not in running]

    parts: list[str] = []
    if caps["ok"]:
        parts.append(f"captures {caps['n_writing']}/{caps['n_total']} writing")
    else:
        lst = ", ".join(f"{r['node']}:{r['port']} {r.get('reason', '')}"
                        for r in caps["bad"][:6])
        more = "" if len(caps["bad"]) <= 6 else f" (+{len(caps['bad']) - 6} more)"
        parts.append(f"captures {caps['n_writing']}/{caps['n_total']} writing: {lst}{more}")
    if streams["verdict"] == "pass":
        parts.append(f"search {streams['n_dms']} DMs at full fan-in")
    elif streams["corr_side_loss"]:
        parts.append(
            f"search: all {streams['n_dms']} DMs on every node short by >= "
            f"{streams['common_deficit']} stream(s) (a corr node is not delivering)")
    else:
        if streams["silent_search_nodes"]:
            parts.append("search node(s) not reporting: "
                         + ", ".join(f"n{s:02d}" for s in streams["silent_search_nodes"]))
        if streams["n_short"]:
            parts.append(
                f"search: {streams['n_short']}/{streams['n_dms']} DMs short in all "
                f"{streams['samples']} samples on "
                + ", ".join(f"n{s:02d}" for s in streams["short_search_nodes"])
                + " only (input loss on that node, not the arm)")
    if not_running:
        parts.append("corr not running: " + ", ".join(not_running))
    if caps["notes"]:
        parts.append("; ".join(caps["notes"]))

    failing = (not caps["ok"]) or streams["verdict"] == "fail" or bool(not_running)
    if failing:
        verdict = "fail"
        age = out["arm_age_s"]
        if age is not None and age < settle_s:
            verdict = "pending"
    elif streams["verdict"] == "warn" or caps["notes"]:
        verdict = "warn"
    else:
        verdict = "pass"
    out["verdict"] = verdict
    out["summary"] = "; ".join(parts)
    out["elapsed_s"] = round(now() - t0, 2)
    return out
