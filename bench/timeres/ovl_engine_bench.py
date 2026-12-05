#!/usr/bin/env python
"""Phase O overlap bench (docs/x2/gridkern/PLAN.md §2): the 2x owner engine at production
load, real-time paced, overlap variants back to back, one process per (half, GPU).

    python bench/timeres/ovl_engine_bench.py --opoint 2x-gridded-ns4-cint4 \\
        --plan /home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz --gpus 0,1 --halves 0,1 \\
        --seconds 120 --variants off,o1,o1o3,all --out ovl_out

Input ``--input pread`` (default): b8's ClockedRing pacing (rows released at the real-time
rate), with every window copied the way ``RingV4Source`` (access="pread") copies a ring v4
window: per stream a ``preadv`` of the tags, of the rows and of the tags again from a
private /dev/shm file (``/dev/shm/ovlbench-*``, removed at exit), then the validity
classification -- so the copy costs what production's does (2.1 GB/s per thread on n13).
``--input memcpy``: b8's ClockedRing as is (numpy copy).

Variants (``EngineConfig`` Phase O flags):
  off   today's defaults
  o1    fetch_chunks=4, fetch_threads=12
  o1o3  o1 + dm_order="ready"
  o2    prefetch_next (fetch_threads=3)
  all   o1 + o2 + o3
  custom: ``name:fetch_chunks=4,fetch_threads=8,prefetch_next=1,dm_order=ready``

Per variant and half: wall p50/p99, GPU ms + duty, host phases (p50/p99), lag, seeks,
overlap_status (prefetch hit fraction, copy GB/s). JSON: ``<out>/ovl_bench.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

CYCLE_S = 6144 * 32.768e-6
VARIANTS = {
    "off": {},
    "o1": dict(fetch_chunks=4, fetch_threads=12),
    "o1o3": dict(fetch_chunks=4, fetch_threads=12, dm_order="ready"),
    "o2": dict(prefetch_next=True),
    "all": dict(fetch_chunks=4, fetch_threads=12, dm_order="ready", prefetch_next=True),
    "all_c2": dict(fetch_chunks=2, fetch_threads=12, dm_order="ready", prefetch_next=True),
    "all_c1": dict(fetch_chunks=1, fetch_threads=12, dm_order="ready", prefetch_next=True),
}


def _parse_variant(tok: str) -> tuple:
    if tok in VARIANTS:
        return tok, dict(VARIANTS[tok])
    name, _, rest = tok.partition(":")
    kw = {}
    for kv in [x for x in rest.split(",") if x]:
        k, _, v = kv.partition("=")
        if k == "dm_order":
            kw[k] = v
        elif k == "prefetch_next":
            kw[k] = v not in ("0", "false", "False", "")
        else:
            kw[k] = int(v)
    return name, kw


def _pread_ring(base_cls, plan, formats, t_buf: int, tag: str, dead: int = 0):
    """``base_cls`` (b8.ClockedRing) whose copies are per-stream preads from /dev/shm."""
    import numpy as np

    class PreadClockedRing(base_cls):
        supports_stream_ranges = True

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.t_buf = int(t_buf)
            self.paths, self.fds, self.tag_fds = {}, {}, {}
            for spec in plan.dms:
                pool = self.pool[spec.d]
                S, P, rb = pool.shape
                path = f"/dev/shm/ovlbench-{tag}-{os.getpid()}-{spec.d}"
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
                os.ftruncate(fd, S * self.t_buf * rb)
                for s in range(S):
                    blk = np.ascontiguousarray(pool[s, np.arange(self.t_buf) % P])
                    os.pwrite(fd, blk.tobytes(), s * self.t_buf * rb)
                tpath = path + "-tags"
                tfd = os.open(tpath, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
                os.ftruncate(tfd, S * self.t_buf * 8)
                self.paths[spec.d] = (path, tpath)
                self.fds[spec.d], self.tag_fds[spec.d] = fd, tfd

        def close(self):
            for d, (p, tp) in self.paths.items():
                for fd in (self.fds[d], self.tag_fds[d]):
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                for x in (p, tp):
                    try:
                        os.remove(x)
                    except OSError:
                        pass

        def _runs(self, fd, out, item, t_first, n, s0):
            i0 = int(t_first) % self.t_buf
            n1 = min(n, self.t_buf - i0)
            for j in range(out.shape[0]):
                base = (s0 + j) * self.t_buf * item
                for dst, off in ((out[j, :n1], base + i0 * item),
                                 (out[j, n1:], base)) if n1 < n else ((out[j], base + i0 * item),):
                    mv = memoryview(dst).cast("B")
                    got = 0
                    while got < len(mv):
                        got += os.preadv(fd, [mv[got:]], off + got)

        def complete_through(self, d):
            """Per stream: final through the release edge, ``dead`` streams (the last
            ones, a corr node out) never (the release edge stands in for the ring's
            grace rule)."""
            ct = np.full(self.pool[d].shape[0], self.write_pos(d), np.int64)
            if dead:
                ct[-dead:] = 0
            return ct

        def wait_window_into(self, d, t_first, n_rows, *, out=None, timeout_s=None,
                             streams=None, streams_final=False):
            while self.write_pos(d) < t_first + n_rows:
                self.n_wait += 1
                time.sleep(0.0005)
            pool = self.pool[d]
            S, _P, rb = pool.shape
            s0, s1 = (0, S) if streams is None else (int(streams[0]), int(streams[1]))
            if out is None:
                out = np.empty((s1 - s0, n_rows, self.row_bytes), np.uint8)
            n = int(n_rows)
            t1 = np.empty((s1 - s0, n), "<u8")
            self._runs(self.tag_fds[d], t1, 8, t_first, n, s0)
            self._runs(self.fds[d], out[:, :, :rb] if out.shape[2] == rb else out, rb,
                       t_first, n, s0)
            t2 = np.empty((s1 - s0, n), "<u8")
            self._runs(self.tag_fds[d], t2, 8, t_first, n, s0)
            valid = (t1 == t2)                       # classification stand-in (all present)
            if self.loss > 0 or self.drop.any():
                v = self.valid_mask(d, t_first, n)[s0:s1]
                out[~v] = 0
                valid &= v
            return out, valid

    return PreadClockedRing


def run_half(a, half: int, vname: str, kw: dict, seconds: float) -> dict:
    import numpy as np
    import b8_owner2x as b8
    from dsart.x2.search.engine import EngineConfig, OwnerEngine
    from dsart.x2.search.geometry import owner_plan_from_tiered
    from dsart.x2.search.service import CycleScheduler, prime_engine
    from dsart.x2.search.valuemap import dm_inputs_from_value_map

    from dsart.x2.search.owner_kernel import parse_owner_kernel

    op, vm = b8._value_map(a.opoint, dec_deg=a.dec_deg)
    plan = b8._plan_for(op, a.plan)
    oplan = owner_plan_from_tiered(plan, half=half)
    sm, sh = b8._steps(op)
    okern = parse_owner_kernel(a.owner_kernel, a.owner_kernel_support, "auto")
    if okern.is_nearest:
        inp = dm_inputs_from_value_map(vm, s_main=sm, s_heavy=sh, bits_main=op.bits_main)
    else:
        inp = dm_inputs_from_value_map(vm, s_main=sm, s_heavy=sh, bits_main=op.bits_main,
                                       owner_kernel=okern)
    inputs = {s.d: inp for s in oplan.dms}
    fmts = {s.d: inp.fmt for s in oplan.dms}
    cls = b8.ClockedRing
    if a.input == "pread":
        cls = _pread_ring(b8.ClockedRing, oplan, fmts, a.t_buf, f"h{half}", dead=a.dead)
    cfg = EngineConfig(backend="gpu", fft_mode="fused", families=("b3x",), n_grid=256,
                       wait_timeout_s=5.0, k1_impl="staged", k3b_impl="reg", **kw)
    prime = prime_engine(oplan, inputs, cfg, cycles=2)
    ring = cls(oplan, fmts, loss=a.loss)
    try:
        eng = OwnerEngine(oplan, inputs, ring, cfg)
        sched = CycleScheduler(oplan, ring, max_lag_cycles=(1 << 30) if a.backlog else 8)
        eng.next_cycle_hint = sched.peek_next
        ring.t0 = time.monotonic()                    # pacing starts now (after the builds)
        if a.backlog:                                  # capacity: always behind, never seeks
            ring.t0 -= 1000.0 * CYCLE_S
        rec = []
        t_first = None
        while True:
            k = sched.next_cycle(timeout_s=10.0)
            t_a = time.monotonic()
            t_first = t_first or t_a
            r = eng.process_cycle(k)
            wall = 1e3 * (time.monotonic() - t_a)
            by = eng._gpu.pop_gpu_ms(by_stage=True)
            st_ms = {}
            for dct in by.values():
                for kk, v in dct.items():
                    st_ms[kk] = st_ms.get(kk, 0.0) + v
            gpu = float(sum(v for kk, v in st_ms.items() if kk != "h2d"))
            lag = max(sched.lag_ms(k).values(), default=0.0)
            rec.append(dict(k=k, wall=wall, gpu=gpu, lag=lag, n_cand=len(r.candidates),
                            phase=dict(r.phase_ms), h2d=st_ms.get("h2d", 0.0)))
            if t_a - t_first >= seconds:
                break
        ovl = eng.overlap_status()
        eng.close()
    finally:
        if hasattr(ring, "close"):
            ring.close()
    skip = min(10, len(rec) // 5)                    # start-up transient
    body = rec[skip:]
    wall = np.array([x["wall"] for x in body])
    gpu = np.array([x["gpu"] for x in body])
    phase = {}
    for x in body:
        for kk, v in x["phase"].items():
            phase.setdefault(kk, []).append(v)
    phase = {kk: dict(p50=round(float(np.percentile(v, 50)), 2),
                      p99=round(float(np.percentile(v, 99)), 2),
                      mean=round(float(np.mean(v)), 2)) for kk, v in phase.items()}
    return dict(half=half, variant=vname, cfg=kw, opoint=a.opoint, input=a.input,
                owner_kernel=okern.label(), dec_deg=a.dec_deg,
                n_cycles=len(rec), n_measured=len(body),
                wall_p50=round(float(np.percentile(wall, 50)), 2),
                wall_p99=round(float(np.percentile(wall, 99)), 2),
                wall_mean=round(float(wall.mean()), 2),
                gpu_ms_mean=round(float(gpu.mean()), 2),
                gpu_duty=round(float(gpu.mean() / (1e3 * CYCLE_S)), 4),
                h2d_ms_mean=round(float(np.mean([x["h2d"] for x in body])), 2),
                lag_ms_max=round(float(max(x["lag"] for x in body)), 1),
                lag_ms_last=round(float(body[-1]["lag"]), 1),
                seeks=int(sched.n_seeks), skipped=int(sched.n_skipped),
                startup_skipped=int(sched.n_startup_skipped), prime=prime,
                phase_ms=phase, overlap=ovl, n_cand_total=int(sum(x["n_cand"] for x in rec)))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--opoint", default="2x-gridded-ns4-cint4")
    p.add_argument("--plan", default="/home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz")
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--halves", default="0,1")
    p.add_argument("--seconds", type=float, default=90.0)
    p.add_argument("--variants", default="off,all")
    p.add_argument("--input", default="pread", choices=("pread", "memcpy"))
    p.add_argument("--t-buf", dest="t_buf", type=int, default=4096)
    p.add_argument("--loss", type=float, default=0.0)
    p.add_argument("--dead", type=int, default=0,
                   help="pread input: the last N streams never complete (per-stream "
                        "complete_through; a corr node out)")
    p.add_argument("--backlog", action="store_true",
                   help="capacity mode: the ring is 1000 cycles ahead (the engine is always "
                        "behind: every cycle's rows are released, no seeks)")
    p.add_argument("--owner-kernel", dest="owner_kernel", default="nearest",
                   choices=("nearest", "kb"), help="gridkern Phase K owner kernel")
    p.add_argument("--owner-kernel-support", dest="owner_kernel_support", default="1.5,1.5")
    p.add_argument("--dec-deg", dest="dec_deg", type=float, default=71.63,
                   help="value-map declination (b8 default 71.63; on-sky 16.27 since 11-27)")
    p.add_argument("--out", default="ovl_out")
    p.add_argument("--child", default=None, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.child is not None:
        half, vname, kwj = a.child.split("|", 2)
        res = run_half(a, int(half), vname, json.loads(kwj), a.seconds)
        (out / f"half{half}_{vname}.json").write_text(json.dumps(res, indent=1, default=str))
        return 0
    halves = [int(h) for h in a.halves.split(",") if h]
    gpus = [g for g in a.gpus.split(",") if g]
    summary = dict(opoint=a.opoint, input=a.input, seconds=a.seconds, backlog=a.backlog,
                   results=[])
    sep = ";" if ";" in a.variants else ","        # ';' when a custom name:k=v,k=v is given
    for tok in [t for t in a.variants.split(sep) if t]:
        vname, kw = _parse_variant(tok)
        procs = []
        for h, g in zip(halves, gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS="1")
            cmd = [sys.executable, __file__, "--child", f"{h}|{vname}|{json.dumps(kw)}",
                   "--opoint", a.opoint, "--plan", a.plan, "--seconds", str(a.seconds),
                   "--input", a.input, "--t-buf", str(a.t_buf), "--loss", str(a.loss),
                   "--dead", str(a.dead), "--owner-kernel", a.owner_kernel,
                   "--owner-kernel-support", a.owner_kernel_support, "--dec-deg", str(a.dec_deg),
                   "--out", str(out)] + (["--backlog"] if a.backlog else [])
            procs.append((h, subprocess.Popen(cmd, env=env)))
        for h, pr in procs:
            pr.wait()
            f = out / f"half{h}_{vname}.json"
            if f.exists():
                r = json.loads(f.read_text())
                summary["results"].append(r)
                print(json.dumps({k: r[k] for k in ("half", "variant", "wall_p50", "wall_p99",
                                                    "gpu_duty", "seeks", "lag_ms_max")}),
                      flush=True)
            else:
                summary["results"].append(dict(half=h, variant=vname, status="fail",
                                               rc=pr.returncode))
        (out / "ovl_bench.json").write_text(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
