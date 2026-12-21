#!/usr/bin/env python
"""HI-zoom etcd helper: the /cnf/hizoom on/off switch and the `hizoom_writer` routine in the live pipeline keys.

Run on h23 with an env that has etcd3 (e.g. /home/ubuntu/anaconda3/envs/dsart_h23/bin/python).

usage: python hizoom_etcd.py show
       python hizoom_etcd.py enable  [--note TEXT] [--write]
       python hizoom_etcd.py disable [--note TEXT] [--write]
       python hizoom_etcd.py add-routine    [--include-gridded] [--write]
       python hizoom_etcd.py remove-routine [--include-gridded] [--write]

Without --write: dry run (prints the structural diff, writes nothing).

enable / disable write /cnf/hizoom = {"mode": "enabled"|"disabled", "updated_utc", "updated_by": "operator", "note"}.
corr_slow on n10 polls it (~10 s) and starts / stops the zoom without a restart. Missing / unparseable = disabled.

add-routine STRUCTURALLY appends the `hizoom_writer` routine (ROUTINE below; tests pin it equal to the entries in
configs/dsart_pipeline_rt.yaml and configs/opoints/2x/dsart_pipeline_rt.yaml) to /cnf/pipeline_rt AND
/cnf/opoints/2x-baselines-ns4-cint4/pipeline_rt (the op-point switch copies the latter over the former), plus
/cnf/opoints/2x-gridded-ns4-cint4/pipeline_rt with --include-gridded. Idempotent: an identical entry is left alone,
a differing one is replaced in place. It never pushes the repo yaml (which has drifted from etcd). Takes effect at
the next `start`. Appending at the END keeps every existing routine index (xpol_etcd.py's prechecks are
index-based). Backups of every key's old value go to _inspect/etcd_backup_20261221/ before any write.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import sys
from pathlib import Path

ETCD_HOST = "lxd110h20.pro.pvt"
ETCD_PORT = 2379
HIZOOM_KEY = "/cnf/hizoom"
PIPELINE_KEYS = ["/cnf/pipeline_rt", "/cnf/opoints/2x-baselines-ns4-cint4/pipeline_rt"]
GRIDDED_KEY = "/cnf/opoints/2x-gridded-ns4-cint4/pipeline_rt"
BACKUP = Path("/home/ubuntu/vikram/dev/_inspect/etcd_backup_20261221")

#: the routine (identical in both repo yamls; tests/test_hizoom_pipeline_cfg.py pins it)
ROUTINE = {
    "name": "hizoom_writer",
    "cmd": "taskset",
    "args": "-c 4,24 python -u -m dsart.services.hizoom_writer --chgroup CHGROUP --log-level INFO",
}


def flat(x, pre=""):
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            out.update(flat(v, f"{pre}.{k}" if pre else str(k)))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out.update(flat(v, f"{pre}[{i}]"))
    else:
        out[pre] = x
    return out


def diff(a, b):
    fa, fb = flat(a), flat(b)
    return [(k, fa.get(k, "<absent>"), fb.get(k, "<absent>")) for k in sorted(set(fa) | set(fb))
            if fa.get(k, "<absent>") != fb.get(k, "<absent>")]


def with_routine(doc: dict, routine: dict = ROUTINE) -> tuple:
    """(new doc, action) with exactly one `routine` entry: appended, replaced in place, or unchanged."""
    new = copy.deepcopy(doc)
    rs = new.setdefault("routines", [])
    idx = [i for i, r in enumerate(rs) if isinstance(r, dict) and r.get("name") == routine["name"]]
    if not idx:
        rs.append(copy.deepcopy(routine))
        return new, "append"
    if len(idx) > 1:
        raise SystemExit(f"{routine['name']} appears {len(idx)} times: fix by hand")
    if rs[idx[0]] == routine:
        return new, "unchanged"
    rs[idx[0]] = copy.deepcopy(routine)
    return new, "replace"


def without_routine(doc: dict, name: str = ROUTINE["name"]) -> tuple:
    new = copy.deepcopy(doc)
    before = len(new.get("routines") or [])
    new["routines"] = [r for r in (new.get("routines") or []) if not (isinstance(r, dict) and r.get("name") == name)]
    return new, ("remove" if len(new["routines"]) != before else "unchanged")


def mode_doc(mode: str, note: str) -> dict:
    return {"mode": mode, "updated_utc": dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "updated_by": "operator", "note": note}


def parse_mode(raw) -> str:
    if raw is None:
        return "disabled (key absent)"
    try:
        d = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
        m = d.get("mode")
        return m if m in ("enabled", "disabled") else f"disabled (unrecognised mode {m!r})"
    except Exception:                                             # noqa: BLE001
        return "disabled (unparseable)"


def backup(key: str, raw, tag: str) -> Path:
    BACKUP.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    p = BACKUP / f"{key.strip('/').replace('/', '__')}.before_{tag}_{stamp}.json"
    p.write_text(raw.decode() if raw is not None else "null")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("show", "enable", "disable", "add-routine", "remove-routine"))
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--include-gridded", action="store_true", help=f"also patch {GRIDDED_KEY}")
    a = ap.parse_args(argv)
    import etcd3                                                  # noqa: WPS433 - h23 env only
    c = etcd3.client(host=ETCD_HOST, port=ETCD_PORT)
    keys = PIPELINE_KEYS + ([GRIDDED_KEY] if a.include_gridded else [])

    raw_mode, _ = c.get(HIZOOM_KEY)
    print(f"{HIZOOM_KEY}: {parse_mode(raw_mode)}" + (f"  raw={raw_mode.decode()}" if raw_mode else ""))
    docs, raws = {}, {}
    for k in keys:
        v, _ = c.get(k)
        if v is None:
            print(f"{k}: ABSENT")
            continue
        raws[k] = v
        docs[k] = json.loads(v.decode())
        rs = [r for r in docs[k].get("routines", []) if r.get("name") == ROUTINE["name"]]
        print(f"{k}: {len(docs[k].get('routines', []))} routines; hizoom_writer "
              + ("ABSENT" if not rs else ("== ROUTINE" if rs == [ROUTINE] else f"DIFFERS: {rs}")))

    if a.step == "show":
        return 0

    if a.step in ("enable", "disable"):
        new = mode_doc(a.step + "d", a.note)
        old = json.loads(raw_mode.decode()) if raw_mode else None
        for row in diff(old or {}, new):
            print("   ", row[0], ":", row[1], "->", row[2])
        if not a.write:
            print("DRY RUN (no --write)")
            return 0
        print("backup:", backup(HIZOOM_KEY, raw_mode, a.step))
        c.put(HIZOOM_KEY, json.dumps(new))
        assert json.loads(c.get(HIZOOM_KEY)[0].decode()) == new
        print("wrote + verified", HIZOOM_KEY)
        return 0

    missing = [k for k in keys if k not in docs]
    if missing:
        print(f"refusing: {missing} absent")
        return 2
    new_docs, changed = {}, []
    for k in keys:
        new_docs[k], action = (with_routine if a.step == "add-routine" else without_routine)(docs[k])
        rows = diff(docs[k], new_docs[k])
        print(f"{k}: {action}, {len(rows)} changed leaves")
        for row in rows:
            print("    ", row[0], ":", str(row[1])[:100], "->", str(row[2])[:100])
        # only the routine list may change
        assert {kk: vv for kk, vv in docs[k].items() if kk != "routines"} == \
               {kk: vv for kk, vv in new_docs[k].items() if kk != "routines"}
        if action != "unchanged":
            changed.append(k)
    if not changed:
        print("nothing to do")
        return 0
    if not a.write:
        print("DRY RUN (no --write)")
        return 0
    for k in changed:
        print("backup:", backup(k, raws[k], a.step))
    for k in changed:
        c.put(k, json.dumps(new_docs[k]))
        back = json.loads(c.get(k)[0].decode())
        assert back == new_docs[k], k
        print("wrote + verified", k)
    print("takes effect at the next `start`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
