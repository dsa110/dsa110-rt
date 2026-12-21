#!/usr/bin/env python
"""On-node timing benchmark for the HI zoom (dsart.hizoom.zoom_gpu) inside corr_slow's per-block path.

Run on a STOPPED corr node (by default it refuses a GPU that already has compute processes). It touches no
psrdada ring and no etcd; it writes spool files only under ``--spool-dir`` (removed at the end) and the optional
``--json``.

Per block, interleaved, two modes over the SAME random fada pages:

  prod   H2D unpack + slow-RFI flag (array-burst 'flag', HI guard, as configured in production) + mask
         + compute_split (XX,YY) + compute_cross_split (XY,YX; xpol is live) + pack_bada_block D2H + page copy
         + xada page copy                                                          (= corr_slow today on sb06)
  zoom   prod + HiZoom.on_block (always computing: watchdog disabled), with the real fringe-stopping table,
         96-block integrations, fp16 D2H on the side stream and the spool thread writing to --spool-dir

Reports p50 / p90 / p99 / max per mode, the zoom-mode integration-boundary blocks separately, the first zoom
block without warm-up (the cost of a live enable), and peak GPU memory. corr_slow's block budget is 134.2 ms.

    taskset -c 2-3,22-23 /home/ubuntu/miniforge3/envs/dsa110-rt/bin/python tools/ops/hizoom_node_bench.py \\
        --gpu 0 --n-blocks 300 --json /tmp/hizoom_bench.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

BUDGET_MS = 134.217728
ANTPOS = Path("/home/ubuntu/proj/dsa110-shell/dsa110-xengine/utils/antennas.out")


def _busy(gpu: int) -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20,
                             check=True).stdout
    except Exception as exc:  # noqa: BLE001
        return [f"(nvidia-smi failed: {exc}; assuming busy)"]
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--allow-busy-gpu", action="store_true")
    p.add_argument("--n-blocks", type=int, default=300, help="timed blocks per mode")
    p.add_argument("--n-random", type=int, default=4)
    p.add_argument("--no-rfi", action="store_true", help="leave the slow-RFI flagger out of both modes")
    p.add_argument("--no-cross", action="store_true", help="leave the xpol cross hands out of both modes")
    p.add_argument("--dec", type=float, default=16.273, help="pointing dec for the fringe-stopping table")
    p.add_argument("--spool-dir", default="/dev/shm/dsart-hizoom-bench")
    p.add_argument("--json", default=None)
    p.add_argument("--seed", type=int, default=20261221)
    args = p.parse_args(argv)

    apps = _busy(args.gpu)
    if apps and not args.allow_busy_gpu:
        print(f"GPU {args.gpu} has compute processes: {apps}. Stop the node first (or --allow-busy-gpu).")
        return 3
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import numpy as np
    import torch
    from dsart.hizoom import constants as C
    from dsart.hizoom.zoom_gpu import HiZoom, resolve_fstable
    from dsart.services.corr_slow_compute import (SkWarmup, apply_hi_guard_, apply_hi_guard_time_,
                                                  build_slow_flagger)
    from dsart.services.slow_corr_kernel import _FADA_VOLT_SHAPE, SlowCorrKernel, pack_bada_block, unpack_int4_split

    torch.set_num_threads(2)
    dev = torch.device("cuda:0")

    def sync():
        # corr_slow's only per-block sync is pack_bada_block's D2H on the CURRENT stream; the zoom's read-out runs
        # on a side stream and overlaps the following blocks (back-to-back here: pessimistic vs. the live ring,
        # where compute ~85 ms < the 134 ms cadence leaves an idle gap)
        torch.cuda.current_stream(dev).synchronize()

    rng = np.random.default_rng(args.seed)
    nbytes = int(np.prod(_FADA_VOLT_SHAPE))
    # realistic 4-bit levels (rms ~1.2 levels per component, as measured on sb06), not uniform bytes:
    # the flagger's statistics and the zoom's numbers then look like real data
    from math import erf, sqrt
    lev = np.arange(-7, 8)
    cdf = lambda x: 0.5 * (1 + erf(x / (1.21 * sqrt(2))))   # noqa: E731
    pl = np.array([cdf(v + 0.5) - cdf(v - 0.5) for v in lev])
    pl[0] += cdf(-7.5)
    pl[-1] += 1 - cdf(7.5)
    pl /= pl.sum()
    byte_vals = ((lev[:, None] & 0xF) | ((lev[None, :] & 0xF) << 4)).astype(np.uint8).ravel()
    byte_p = (pl[:, None] * pl[None, :]).ravel()

    def page():
        out = np.empty(nbytes, dtype=np.uint8)
        step = 1 << 24
        for s in range(0, nbytes, step):
            n = min(step, nbytes - s)
            out[s:s + n] = byte_vals[rng.choice(byte_vals.size, size=n, p=byte_p)]
        return out
    pages = [page() for _ in range(args.n_random)]
    kern = SlowCorrKernel(device=dev)

    flagger = guard = apply_mask = None
    if not args.no_rfi:
        flagger, guard = build_slow_flagger(device=dev, chgroup=C.HIZOOM_CHGROUP, flagants_path=None,
                                            array_burst_mode="flag", cal_path=ANTPOS if ANTPOS.exists() else None)
        from dsart.services.corr_fast_integration import apply_rfi_mask_to_voltages as apply_mask
        w = SkWarmup()
        w.ensure()
        w.wait()

    tab = resolve_fstable(args.dec, 58849.0)
    print(f"fstable: {tab.path or 'NONE'}")

    class _Ctl:
        enabled = True
        table = tab

        def start_time(self, fb):
            return (fb / 86400.0 + 40587.0, float("nan"), "bench")

        def stop(self):
            pass

    spool = Path(args.spool_dir)
    shutil.rmtree(spool, ignore_errors=True)
    hz = HiZoom(dev, control=_Ctl(), spool_dir=spool, skip_ms=1e9)

    page_bada = np.zeros(C.NBLS * 384 * 2 * 8, dtype=np.uint8)
    page_x = np.zeros_like(page_bada)
    zoom_idx = [0]

    def one(raw, mode):
        sync()
        t0 = time.perf_counter()
        rv, iv = unpack_int4_split(raw, device=dev, out_dtype=torch.float16)
        if flagger is not None:
            res = flagger.flag_block(rv, iv)
            cube = apply_hi_guard_(res.mask, guard)
            tmask = apply_hi_guard_time_(res.array_burst.time_chan_mask, guard) \
                if res.array_burst is not None else None
            rv, iv = apply_mask(rv, iv, cube, time_chan_mask=tmask)
        vis = kern.compute_split(rv, iv)
        vis_x = None if args.no_cross else kern.compute_cross_split(rv, iv)
        if mode == "zoom":
            hz.on_block(rv, iv, zoom_idx[0], None)
            zoom_idx[0] += 1
        del rv, iv
        np.copyto(page_bada, pack_bada_block(vis))
        if vis_x is not None:
            np.copyto(page_x, pack_bada_block(vis_x))
        sync()
        return (time.perf_counter() - t0) * 1e3

    # first zoom block with NO warm-up = what a live enable costs once
    for _ in range(3):
        one(pages[0], "prod")
    t_first = one(pages[0], "zoom")
    print(f"first zoom block (cold: cuFFT plan, buffers, phasor): {t_first:.1f} ms")
    for _ in range(3):
        one(pages[0], "zoom")
    mem = {}
    for m in ("prod", "zoom"):
        torch.cuda.reset_peak_memory_stats(dev)
        one(pages[0], m)
        mem[m] = torch.cuda.max_memory_allocated(dev) / 2 ** 30

    times = {"prod": [], "zoom": []}
    bnd = []
    for i in range(args.n_blocks):
        for m in ("prod", "zoom"):
            is_bnd = m == "zoom" and (zoom_idx[0] % C.NBLK_INT) == C.NBLK_INT - 1
            t = one(pages[i % len(pages)], m)
            times[m].append(t)
            if is_bnd:
                bnd.append(t)
    hz.close(timeout_s=30)

    def pc(x, q):
        return float(np.percentile(np.asarray(x), q))

    out = {"gpu": args.gpu, "device": torch.cuda.get_device_name(dev), "torch": torch.__version__,
           "rfi": flagger is not None, "cross": not args.no_cross, "fstable": tab.path,
           "first_zoom_block_ms": t_first, "boundary_blocks_ms": bnd, "zoom_summary": hz.summary(),
           "spool_files": sorted(f.name for f in spool.glob("*")), "timing": {}}
    print(f"timing over {args.n_blocks} blocks per mode, interleaved (budget {BUDGET_MS:.1f} ms):")
    for m in ("prod", "zoom"):
        t = times[m]
        row = {"p50": pc(t, 50), "p90": pc(t, 90), "p99": pc(t, 99), "max": float(max(t)),
               "mean": float(np.mean(t)), "peak_gpu_gib": mem[m]}
        out["timing"][m] = row
        print(f"  {m:5s} p50 {row['p50']:6.1f}  p90 {row['p90']:6.1f}  p99 {row['p99']:6.1f}  max {row['max']:6.1f} ms"
              f"  peak GPU {row['peak_gpu_gib']:.2f} GiB")
    d = {k: out["timing"]["zoom"][k] - out["timing"]["prod"][k] for k in ("p50", "p90", "p99", "max", "mean")}
    out["delta"] = d
    print("  delta " + "  ".join(f"{k} {v:+.1f}" for k, v in d.items()) + " ms")
    if bnd:
        print(f"  integration-boundary zoom blocks: {['%.1f' % b for b in bnd]} ms")
    print(f"  zoom summary: {hz.summary()}")
    # sanity: the spool integration looks like data (autos ~ 32 * 2 * 1.2^2 ~ 94 + floor)
    js = sorted(spool.glob("int_*.json"))
    if js:
        a = np.load(js[0].with_suffix(".npy"))
        autos = [i * (i + 1) // 2 + i for i in range(96)]
        aa = a[autos, :, :, 0].astype(np.float64)
        out["spool_auto_median"] = float(np.median(aa))
        out["spool_meta"] = json.loads(js[0].read_text())
        print(f"  spool: {len(js)} integrations; auto median {np.median(aa):.2f} (expect ~ 32*2*var + floor)")
    shutil.rmtree(spool, ignore_errors=True)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1, default=str)
        print("wrote", args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
