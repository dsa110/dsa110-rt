#!/usr/bin/env python3
"""Switch the active op-point from THIS checkout, without the h23 live-checkout pull.

docs/x2/gridkern/PLAN.md §8 step 2. The live dashboard runs the h23 live checkout, whose
web-UI Start control offers only ``2x-gridded-ns4-cint4`` until the user pulls. This
script runs the dashboard's own switch, ``opoint_switch.switch_opoint``, imported from
THIS checkout (``tools/dashboard/dsa_monitor``, ``src/``). That switch:

1. checks that the fleet is stopped (READY, no search orchestrator running);
2. checks that ``systemctl --user`` works;
3. validates ``/cnf/opoints/<op>/{pipeline_rt,search_rt}`` (stored by
   ``push_dsart_to_etcd.py --opoint <op> --plan <npz> --write``), the h23 config files
   the restarted services read (``--configs-dir``, default the h23 live checkout's
   ``configs/``), and the plan file on h23;
4. backs up the live ``/cnf/pipeline_rt``, ``/cnf/search_rt`` and ``/cnf/opoint``
   to ``/cnf/opoints/_previous/*``;
5. stops ``dsart_inject_bot``;
6. writes the two live configs, the ``/cnf/opoint`` record and any injection-K
   moves in one etcd transaction (none between two 2x op-points: same K family);
7. restarts dsart_c2, dsart_c3, dsart_inject_bot, hiplot_c1 and hiplot_c2
   (``systemctl --user``) and waits until each runs on a new, stable PID.

A failure in 6-7 writes every touched key back and restarts the units again.

**Dry run (the default).** Everything is read for real (etcd, the fleet state, the h23
files, ``systemctl --user show``), and the whole switch runs against an in-memory overlay
of etcd with simulated stops and restarts. Nothing is written to etcd (not even the
audit rows) and no unit is touched. The printout lists every key the switch would write,
a structural diff of the live configs against the target set, the K moves and the units.

``--assume-pushed --plan <npz>`` (dry run only) first puts the set this checkout's
``push_dsart_to_etcd.py --opoint <op> --plan <npz> --write`` would store into the overlay,
so the whole switch can be rehearsed before anything is pushed.

**--write** runs the real switch. It must run on h23, as the user that owns the
``systemctl --user`` units, with the fleet stopped.

**Afterwards, start WITHOUT ``opoint``** (today's start with the live keys)::

    curl -s -X POST -F obs_dec_deg=<DEC> -F user=<name> http://localhost:5778/control/start

Until the h23 pull, do NOT press the web-UI Start button. Its form always sends
``opoint=2x-gridded-ns4-cint4`` (its only choice), and a Start whose ``opoint`` differs
from ``/cnf/opoint`` switches back to gridded. Rollback = this script with
``--opoint 2x-gridded-ns4-cint4 --write``, or the web UI's Start (which does exactly that).

Usage (h23, dsart_h23 env)::

    /home/ubuntu/anaconda3/envs/dsart_h23/bin/python tools/x2/kbring_switch_opoint.py \\
        --opoint 2x-baselines-ns4-cint4                  # dry run
    /home/ubuntu/anaconda3/envs/dsart_h23/bin/python tools/x2/kbring_switch_opoint.py \\
        --opoint 2x-baselines-ns4-cint4 --write          # the switch

Exit codes: 0 = ok (dry run: the switch would succeed), 1 = refused / failed, 2 = usage.
"""
from __future__ import annotations

import argparse
import copy
import getpass
import json
import socket
import sys
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[2]
DSA_MONITOR_DIR = REPO / "tools" / "dashboard" / "dsa_monitor"
#: The h23 live checkout's configs: what C2 / C3 / the bot read after the restart.
LIVE_CONFIGS_DIR = Path("/home/ubuntu/vikram/dev/dsa110-rt/configs")
for _p in (str(DSA_MONITOR_DIR), str(REPO / "src")):         # THIS checkout first
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

_DELETED = object()


class OverlayStore:
    """etcd read-through with an in-memory write overlay (the dry run): reads see the
    overlay first, then etcd; writes and deletes land only in the overlay and the log."""

    def __init__(self, base: Any) -> None:
        self.base = base
        self.kv: dict[str, Any] = {}
        self.log: list[tuple[str, str]] = []

    def get_dict(self, key: str) -> Any:
        if key in self.kv:
            v = self.kv[key]
            return None if v is _DELETED else copy.deepcopy(v)
        return self.base.get_dict(key)

    def put_dict(self, key: str, payload: Any) -> None:
        json.dumps(payload, allow_nan=False)                  # what the real put would refuse
        self.log.append(("put", key))
        self.kv[key] = copy.deepcopy(payload)

    def delete(self, key: str) -> None:
        self.log.append(("delete", key))
        self.kv[key] = _DELETED

    def get_prefix_dicts(self, prefix: str) -> dict[str, Any]:
        out = dict(self.base.get_prefix_dicts(prefix))
        for k, v in self.kv.items():
            if k.startswith(prefix):
                if v is _DELETED:
                    out.pop(k, None)
                else:
                    out[k] = copy.deepcopy(v)
        return out

    def apply_atomic(self, puts, deletes=()) -> str:
        for k, v in puts:
            self.put_dict(k, v)
        for k in deletes:
            self.delete(k)
        return "dry-run (one etcd transaction when --write)"


class DryRunSystemd:
    """``systemctl --user``: reads are real (``available``, ``environment`` and the
    initial ``show``); ``stop`` / ``restart`` are recorded and simulated (a restarted unit
    reports active/running on a new PID)."""

    def __init__(self, real: Any) -> None:
        self.real = real
        self.calls: list[tuple[str, str]] = []
        self._sim: dict[str, dict[str, str]] = {}
        self._next_pid = 10_000_000

    def available(self, timeout: float = 5.0) -> dict[str, Any]:
        return self.real.available(timeout=timeout)

    def environment(self, unit: str, timeout: float = 5.0) -> str:
        return self.real.environment(unit, timeout=timeout)

    def show(self, unit: str, timeout: float = 5.0) -> dict[str, str]:
        if unit in self._sim:
            return dict(self._sim[unit])
        return self.real.show(unit, timeout=timeout)

    def stop(self, unit: str, timeout: float = 60.0) -> dict[str, Any]:
        self.calls.append(("stop", unit))
        self._sim[unit] = {"ActiveState": "inactive", "SubState": "dead", "MainPID": "0",
                           "NRestarts": "0"}
        return {"unit": unit, "ok": True, "err": "", "dry_run": True}

    def restart(self, unit: str, timeout: float = 60.0) -> dict[str, Any]:
        self.calls.append(("restart", unit))
        self._next_pid += 1
        self._sim[unit] = {"ActiveState": "active", "SubState": "running",
                           "MainPID": str(self._next_pid), "NRestarts": "0"}
        return {"unit": unit, "ok": True, "err": "", "dry_run": True}


def _modules():
    import control_store as cs                               # noqa: E402 -- THIS checkout
    import opoint_switch as osw                              # noqa: E402

    from dsart.x2 import config_diff as cdiff
    from dsart.x2 import opoint_runtime as opr
    return cs, osw, opr, cdiff


def unit_states(sd: Any, units) -> dict[str, str]:
    out = {}
    for u in units:
        p = sd.show(u)
        out[u] = (f"{p.get('ActiveState', '?')}/{p.get('SubState', '?')} pid "
                  f"{p.get('MainPID', '?')}" + (f" ({p['_err']})" if p.get("_err") else ""))
    return out


def preview(store: Any, target: str, *, out: Callable[[str], None] = print) -> dict[str, Any]:
    """Read-only facts printed before the switch: active op-point, live stamps, the stored
    target set (meta, plan) and the structural diff live -> target per instance."""
    _cs, _osw, opr, cdiff = _modules()
    act = opr.resolve_active_opoint(store, retries=2, use_cache=False)
    out(f"active op-point: {act.selection} (source {act.source}"
        + (f", plan {act.plan_id}" if act.plan_id else "") + ")"
        + (f"  WARNING {act.warning}" if act.warning else ""))
    facts: dict[str, Any] = {"active": act.selection, "target": target, "diff": {}}
    meta = store.get_dict(opr.meta_key(target))
    if isinstance(meta, dict):
        out(f"target set /cnf/opoints/{target}: pushed {meta.get('pushed_utc')} by "
            f"{meta.get('user')}@{meta.get('host')} git {str(meta.get('git_sha'))[:12]}"
            f"{' (dirty)' if meta.get('git_dirty') else ''}, plan {meta.get('plan_id')} "
            f"at {meta.get('plan_path')}")
    else:
        out(f"target set /cnf/opoints/{target}: NO meta (not pushed?)")
    for inst in opr.INSTANCES:
        live = store.get_dict(opr.LIVE_KEYS[inst])
        new = store.get_dict(opr.set_key(target, inst))
        out(f"  live {opr.LIVE_KEYS[inst]}: rendered for {opr.rendered_selection(live)!r}, "
            f"sha256 {cdiff.canonical_sha256(live)[:16] if live is not None else '-'}")
        if new is None:
            out(f"  {opr.set_key(target, inst)}: ABSENT")
            continue
        ent = cdiff.structural_diff(live, new)
        s = cdiff.summarize(ent)
        facts["diff"][inst] = s
        out(f"  {opr.LIVE_KEYS[inst]} -> {opr.set_key(target, inst)} (sha256 "
            f"{cdiff.canonical_sha256(new)[:16]}): +{s['added']} -{s['removed']} "
            f"~{s['changed']}")
        for line in cdiff.format_diff(ent):
            out("    " + line)
    return facts


def assume_pushed(overlay: "OverlayStore", target: str, plan_path: str, *,
                  plan_node_path: str | None = None,
                  out: Callable[[str], None] = print) -> None:
    """Put the set ``push_dsart_to_etcd.py --opoint <target> --plan <plan_path> --write``
    would store (rendered from THIS checkout's configs/) into the dry-run overlay."""
    _cs, _osw, opr, cdiff = _modules()
    from dsart.x2.plan import TieredDmPlan

    plan = TieredDmPlan.from_npz(plan_path, verify=True)
    bad = opr.check_plan_for(target, plan)
    if bad:
        raise opr.OpPointError(f"--plan {plan_path}: " + "; ".join(bad))
    sets = opr.render_repo_set(target, REPO / "configs", plan=plan,
                               plan_path=plan_node_path or plan_path)
    rep = opr.validate_set(sets, target)
    if not rep.ok:
        raise opr.OpPointError(f"rendered set: {rep.summary()}")
    for inst in opr.INSTANCES:
        overlay.kv[opr.set_key(target, inst)] = sets[inst]
    overlay.kv[opr.meta_key(target)] = {
        "opoint": opr.op_of(target).opoint_id, "selection": target,
        "plan_id": sets["search_rt"].get(opr.PLAN_ID_KEY),
        "plan_path": sets["search_rt"].get(opr.PLAN_PATH_KEY), "pushed_utc": "(assumed)",
        "user": getpass.getuser(), "host": socket.gethostname(), "source": "yaml",
        "git_sha": "(this checkout)"}
    out(f"assumed pushed (overlay only): /cnf/opoints/{target}/* rendered from "
        f"{REPO / 'configs'} with plan {sets['search_rt'].get(opr.PLAN_ID_KEY)} "
        f"({', '.join(f'{i} {cdiff.canonical_sha256(sets[i])[:16]}' for i in opr.INSTANCES)})")


def run(target: str, *, write: bool, store: Any = None, systemd: Any = None,
        configs_dir: Path = LIVE_CONFIGS_DIR, user: str | None = None, reapply: bool = False,
        health_timeout_s: float | None = None, settle_s: float | None = None,
        compute_state: Callable | None = None, assume_pushed_plan: str | None = None,
        plan_node_path: str | None = None,
        out: Callable[[str], None] = print) -> int:
    cs, osw, opr, _cdiff = _modules()
    try:
        target = opr.validate_selection(target)
    except opr.OpPointError as exc:
        out(f"[ERROR] {exc}")
        return 2
    if write and assume_pushed_plan:
        out("[ERROR] --assume-pushed is for the dry run only (push the set for real first)")
        return 2
    store = store if store is not None else cs.ControlStore()
    real_sd = systemd if systemd is not None else osw.SystemdUser()
    if assume_pushed_plan:
        store = OverlayStore(store)
        try:
            assume_pushed(store, target, assume_pushed_plan, plan_node_path=plan_node_path,
                          out=out)
        except Exception as exc:                              # noqa: BLE001
            out(f"[ERROR] --assume-pushed: {exc}")
            return 2
    user = user or f"{getpass.getuser()}@{socket.gethostname()}:kbring_switch_opoint"
    mode = "WRITE" if write else "DRY RUN (nothing written, no unit touched; add --write)"
    out(f"op-point switch -> {target}: {mode}")
    out(f"code: {REPO} (opoint_switch from {DSA_MONITOR_DIR}); h23 configs checked: "
        f"{configs_dir}")
    preview(store, target, out=out)
    units = list(osw.OPOINT_RESTART_UNITS)
    out("units now: " + "; ".join(f"{u} {s}" for u, s in unit_states(real_sd, units).items()))
    if write:
        sw_store, sd = store, real_sd
    else:
        sw_store, sd = OverlayStore(store), DryRunSystemd(real_sd)
    kw: dict[str, Any] = dict(user=user, reapply=reapply, systemd=sd,
                              configs_dir=Path(configs_dir))
    if compute_state is not None:
        kw["compute_state"] = compute_state
    if not write:                                            # simulated units settle at once
        kw.update(settle_s=0.0, poll_s=0.01, health_timeout_s=5.0)
    else:
        if health_timeout_s is not None:
            kw["health_timeout_s"] = float(health_timeout_s)
        if settle_s is not None:
            kw["settle_s"] = float(settle_s)
    res = osw.switch_opoint(sw_store, target, **kw)
    out("")
    out("switch steps:")
    for st in res.get("steps", []):
        out(f"  {'ok  ' if st['ok'] else 'FAIL'} {st['step']}: "
            f"{json.dumps(st.get('val'), default=str)[:300]}"
            + (f"  ({st['note']})" if st.get("note") else ""))
    for w in res.get("warnings", []):
        out(f"  WARNING {w}")
    if "k_park" in res:
        out(f"  injection K: {res['k_park']}")
    if not write:
        writes = [(op, k) for op, k in sw_store.log if not k.startswith("/mon/audit/")]
        audits = [k for op, k in sw_store.log if k.startswith("/mon/audit/")]
        out(f"etcd writes the switch would make ({len(writes)}; plus {len(audits)} audit "
            "rows under /mon/audit/control/):")
        for op, k in writes:
            out(f"  {op} {k}")
        out("systemctl --user calls it would make: "
            + (", ".join(f"{c} {u}" for c, u in sd.calls) or "none"))
    out("")
    if res.get("ok"):
        if res.get("switched"):
            out(f"{'WOULD SWITCH' if not write else 'SWITCHED'} {res.get('from')} -> "
                f"{res.get('to')}.")
        else:
            out(f"no switch needed: {target} is already active and the live keys carry its "
                "stamp (--reapply rewrites them).")
        out("Next: start WITHOUT opoint (NOT the web-UI Start button until the h23 pull):")
        out("  curl -s -X POST -F obs_dec_deg=<DEC> -F user=<name> "
            "http://localhost:5778/control/start")
        return 0
    out(f"REFUSED / FAILED: {res.get('error')}")
    if res.get("rollback"):
        out(f"rollback: {res['rollback']}")
    return 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--opoint", required=True,
                   help="target selection, e.g. 2x-baselines-ns4-cint4 (rollback: "
                        "2x-gridded-ns4-cint4)")
    p.add_argument("--write", action="store_true", help="really switch (default: dry run)")
    p.add_argument("--dry-run", action="store_true", help="the default; for explicitness")
    p.add_argument("--reapply", action="store_true",
                   help="rewrite the live keys even when the op-point is already active")
    p.add_argument("--configs-dir", type=Path, default=LIVE_CONFIGS_DIR,
                   help="the h23 configs the restarted services read (default: the h23 live "
                        "checkout's)")
    p.add_argument("--user", default=None, help="audit label (default user@host:script)")
    p.add_argument("--assume-pushed", action="store_true",
                   help="dry run only: rehearse as if push_dsart_to_etcd.py --opoint <op> "
                        "--plan <npz> --write had stored the set (needs --plan)")
    p.add_argument("--plan", default=None, help="with --assume-pushed: the v3 plan npz")
    p.add_argument("--plan-node-path", default=None,
                   help="with --assume-pushed: the plan's path on the nodes if it differs")
    p.add_argument("--health-timeout-s", type=float, default=None)
    p.add_argument("--settle-s", type=float, default=None)
    a = p.parse_args(argv)
    if a.write and a.dry_run:
        p.error("--write and --dry-run are exclusive")
    if a.assume_pushed and not a.plan:
        p.error("--assume-pushed needs --plan")
    return run(a.opoint, write=a.write, configs_dir=a.configs_dir, user=a.user,
               reapply=a.reapply, health_timeout_s=a.health_timeout_s, settle_s=a.settle_s,
               assume_pushed_plan=a.plan if a.assume_pushed else None,
               plan_node_path=a.plan_node_path)


if __name__ == "__main__":
    sys.exit(main())
