"""Apply one named step of the xpol RFC-6902 patch (xpol_etcd_patch.json) to BOTH live pipeline_rt keys.

Run on h23 with an env that has etcd3 + yaml (e.g. /home/ubuntu/anaconda3/envs/dsart_h23/bin/python). Takes effect at the
next `start`. Index-based ops: the prechecks refuse to apply them to a document whose routines have moved.

usage: python xpol_etcd.py <step> [--write]
  step: install | test_h03 | parallel | cross | enabled | off | show   (live since 2026-12-12: enabled)
Without --write: dry run (prints the structural diff, writes nothing).
Backups (before every write) go to _inspect/etcd_backup_20261212/.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import sys
from pathlib import Path

import etcd3
import yaml

PATCH = json.load(open(Path(__file__).with_name("xpol_etcd_patch.json")))
KEYS = PATCH["targets"]
REPO = Path("/home/ubuntu/vikram/dev/dsa110-rt")
BACKUP = Path("/home/ubuntu/vikram/dev/_inspect/etcd_backup_20261212")
SW = PATCH["switch"]
STEPS = {
    "install": PATCH["install"],
    "test_h03": SW["test_h03"],
    "parallel": SW["test_h03_parallel_products (apply after test_h03)"],
    "cross": SW["test_h03_back_to_cross"],
    "enabled": SW["enabled_fleet (from test_h03)"],
    "off": SW["off (from test or enabled)"],
    "show": [],
}


def _ptr(path):
    return [p.replace("~1", "/").replace("~0", "~") for p in path.lstrip("/").split("/")]


def apply_ops(doc, ops):
    doc = copy.deepcopy(doc)
    for op in ops:
        parts = _ptr(op["path"])
        parent = doc
        for p in parts[:-1]:
            parent = parent[int(p)] if isinstance(parent, list) else parent[p]
        last = parts[-1]
        if op["op"] == "add":
            if isinstance(parent, list):
                if last == "-":
                    parent.append(copy.deepcopy(op["value"]))
                else:
                    i = int(last)
                    assert 0 <= i <= len(parent), op["path"]
                    parent.insert(i, copy.deepcopy(op["value"]))
            else:
                parent[last] = copy.deepcopy(op["value"])
        elif op["op"] == "replace":
            if isinstance(parent, list):
                parent[int(last)] = copy.deepcopy(op["value"])
            else:
                assert last in parent, op["path"]
                parent[last] = copy.deepcopy(op["value"])
        elif op["op"] == "remove":
            if isinstance(parent, list):
                del parent[int(last)]
            else:
                del parent[last]
        else:
            raise ValueError(op)
    return doc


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
    rows = []
    for k in sorted(set(fa) | set(fb)):
        if fa.get(k, "<absent>") != fb.get(k, "<absent>"):
            rows.append((k, fa.get(k, "<absent>"), fb.get(k, "<absent>")))
    return rows


def precheck(step, doc):
    names = [r["name"] for r in doc["routines"]]
    xp = doc.get("xpol")
    bufk = [b["k"] for b in doc["buffers"]]
    if step == "install":
        assert xp is None, "xpol already installed"
        assert len(doc["routines"]) == 16 and len(doc["buffers"]) == 4, (len(names), bufk)
        r9 = doc["routines"][9]
        assert r9["name"] == "corr_slow" and "when" not in r9, r9
        # the patch's corr_slow copies must carry today's live args
        for i in (2, 3):
            new = STEPS["install"][i]["value"]
            assert new["args"].startswith(r9["args"]), (new["args"], r9["args"])
            assert new.get("env") == r9.get("env"), (new.get("env"), r9.get("env"))
    else:
        assert xp is not None, "install first"
        assert names.count("corr_slow") == 3 and names.count("meridian_fringestop_xpol") == 2, names
        assert doc["routines"][10]["when"] == "xpol.mode == test"
        if step == "test_h03":
            assert xp["mode"] == "disabled" and "cada" not in bufk, (xp, bufk)
        if step in ("parallel", "cross", "enabled"):
            assert xp["mode"] in ("test", "enabled") and bufk[-1] == "cada" and len(bufk) == 5, (xp, bufk)
        if step == "off":
            assert bufk == ["dada", "eada", "fada", "bada", "cada"], bufk


def main():
    step = sys.argv[1]
    write = "--write" in sys.argv
    c = etcd3.client(host="lxd110h20.pro.pvt", port=2379)
    docs = {}
    for k in KEYS:
        v, _ = c.get(k)
        docs[k] = json.loads(v.decode())
    a, b = docs[KEYS[0]], docs[KEYS[1]]
    d0 = diff(a, b)
    print(f"live keys differ in {len(d0)} leaves" + (f": {d0[:5]}" if d0 else " (identical)"))
    for r in a["routines"]:
        print(f"  {r['name']:28s} when={r.get('when')!s:28s} hostargs={list((r.get('hostargs') or {}).keys())}")
    print("  buffers:", [x["k"] for x in a["buffers"]], " xpol:", a.get("xpol"))
    if step == "show":
        return 0
    new = {}
    for k in KEYS:
        precheck(step, docs[k])
        new[k] = apply_ops(docs[k], STEPS[step])
        rows = diff(docs[k], new[k])
        print(f"{k}: {len(rows)} changed leaves")
    for row in diff(docs[KEYS[0]], new[KEYS[0]])[:200]:
        print("   ", row[0], ":", str(row[1])[:90], "->", str(row[2])[:90])
    if step == "install":
        rep = yaml.safe_load(open(REPO / "configs/opoints/2x/dsart_pipeline_rt.yaml"))
        for part in ("routines", "xpol", "buffers"):
            dd = diff(rep[part], new[KEYS[0]][part])
            print(f"repo opoint yaml vs installed live [{part}]: {len(dd)} leaves differ")
            for row in dd[:20]:
                print("     ", row)
    if not write:
        print("DRY RUN (no --write)")
        return 0
    BACKUP.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    for k in KEYS:
        tag = k.strip("/").replace("/", "__")
        (BACKUP / f"{tag}.before_{step}_{stamp}.json").write_text(json.dumps(docs[k], indent=1))
    for k in KEYS:
        c.put(k, json.dumps(new[k]))
        back = json.loads(c.get(k)[0].decode())
        assert back == new[k], k
        print("wrote + verified", k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
