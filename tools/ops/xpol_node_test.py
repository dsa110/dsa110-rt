#!/usr/bin/env python
"""On-node check of the cross-hand (XY, YX) slow correlator before turning
on ``xpol`` (Stokes V search, 2026-12).

Runs in a corr node's dsa110-rt env (torch + CUDA). It touches NO psrdada
ring, NO etcd and writes nothing except the optional ``--json`` file. It
does use a GPU: by default it REFUSES to run on a GPU that already has a
compute process (on a live corr node GPU 0 is corr_slow's), because the
timing loop competes with it. Run it while the node is stopped, or pass
``--allow-busy-gpu`` knowingly.

1. Correctness: random int4 blocks in the real fada layout -> the
   production unpack (fp16 on the GPU) -> ``SlowCorrKernel.compute_split``
   + ``compute_cross_split`` vs ``correlate_reference_numpy`` (complex128)
   on a channel subset; plus the fp32 GPU path, the parallel hands being
   bit-identical with and without the cross hands, XY = conj(YX) on autos,
   and pack_bada_block accepting the cross block.
2. Timing: corr_slow's per-block path, interleaved block by block:
     par     H2D unpack + compute_split + pack_bada_block (D2H) + page copy
             (= today)
     cross   par + compute_cross_split + D2H into a host "xada page"
             (= --xada-key cada, the default products)
     parcopy par + D2H of the parallel block into a host "xada page"
             (= --xada-products parallel)
   p50 / p99 / max over ``--n-blocks`` blocks per mode and the peak GPU
   memory per mode. corr_slow's block budget is 134.2 ms.

Example (from a scratch overlay of the checkout; see the xpol report):

    taskset -c 2-3,22-23 /home/ubuntu/miniforge3/envs/dsa110-rt/bin/python \\
        tools/ops/xpol_node_test.py --gpu 0 --n-blocks 200 --json /tmp/xpol_node_test.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

# Keep numpy / torch CPU threads off the production cores (each spawned
# BLAS pool busy-waits; see the TX-worker MKL oversubscription incident).
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

BUDGET_MS = 134.217728


def _busy_gpu_apps(gpu: int) -> list[str]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=20, check=True,
        ).stdout
    except Exception as exc:  # noqa: BLE001
        return [f"(nvidia-smi failed: {exc}; assuming busy)"]
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def _pct(xs, q):
    import numpy as np
    return float(np.percentile(np.asarray(xs), q)) if xs else float("nan")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0, help="physical GPU index (nvidia-smi)")
    p.add_argument("--allow-busy-gpu", action="store_true",
                   help="run even if the GPU has compute processes (competes with them)")
    p.add_argument("--n-blocks", type=int, default=200, help="timed blocks per mode")
    p.add_argument("--n-random", type=int, default=3,
                   help="distinct random blocks (correctness on each; timing cycles them)")
    p.add_argument("--channels", default="0,1,95,191,192,287,383",
                   help="channels checked against the numpy reference")
    p.add_argument("--tol-fp16", type=float, default=5e-3,
                   help="max |got-ref| / max|ref| per product, fp16 path")
    p.add_argument("--tol-fp32", type=float, default=1e-5)
    p.add_argument("--skip-timing", action="store_true")
    p.add_argument("--seed", type=int, default=0x5701)
    p.add_argument("--json", default=None, help="also write the summary here")
    p.add_argument("--dry-run-cpu", action="store_true",
                   help="exercise this script on a CPU (fp32 only, no GPU checks); "
                        "slow, numbers meaningless")
    args = p.parse_args(argv)

    apps = [] if args.dry_run_cpu else _busy_gpu_apps(args.gpu)
    if apps and not args.allow_busy_gpu:
        print(f"REFUSING: GPU {args.gpu} has compute processes {apps}. Stop the node "
              f"(or use --allow-busy-gpu knowingly: the timing loop competes with them).")
        return 2
    if not args.dry_run_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import numpy as np
    import torch

    from dsart.services.slow_corr_kernel import (
        _FADA_VOLT_SHAPE,
        SlowCorrKernel,
        correlate_reference_numpy,
        fluff_int4_numpy,
        pack_bada_block,
        unpack_int4_split,
        upper_tri_indices,
    )

    torch.set_num_threads(2)
    if args.dry_run_cpu:
        dev = torch.device("cpu")
        work_dtype = torch.float32
        paths = ((torch.float32, args.tol_fp32),)
    else:
        if not torch.cuda.is_available():
            print("no CUDA device visible")
            return 2
        dev = torch.device("cuda:0")
        work_dtype = torch.float16
        paths = ((torch.float16, args.tol_fp16), (torch.float32, args.tol_fp32))

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    chans = [int(c) for c in args.channels.split(",")]
    rng = np.random.default_rng(args.seed)
    nbytes = int(np.prod(_FADA_VOLT_SHAPE))
    blocks = [rng.integers(0, 256, size=nbytes, dtype=np.uint8) for _ in range(args.n_random)]
    kern = SlowCorrKernel(device=dev)
    auto = np.flatnonzero(upper_tri_indices(96)[0] == upper_tri_indices(96)[1])
    summary: dict = {"gpu": args.gpu, "busy_gpu_apps": apps, "torch": torch.__version__,
                     "device_name": (torch.cuda.get_device_name(dev)
                                     if dev.type == "cuda" else "cpu"),
                     "channels": chans,
                     "checks": [], "ok": True}
    print(f"device {summary['device_name']} (physical GPU {args.gpu}); torch {torch.__version__}")

    def rel(got, ref):
        return float(np.abs(got - ref).max() / np.abs(ref).max())

    # ---- 1. correctness ---------------------------------------------------
    for bi, raw in enumerate(blocks):
        volts = fluff_int4_numpy(raw.reshape(_FADA_VOLT_SHAPE)[:, :, chans])
        par_ref, crs_ref = correlate_reference_numpy(volts)
        rec = {"block": bi}
        for dtype, tol in paths:
            rv, iv = unpack_int4_split(raw, device=dev, out_dtype=dtype)
            par1 = kern.compute_split(rv, iv)
            crs = kern.compute_cross_split(rv, iv)
            par2 = kern.compute_split(rv, iv)
            sync()
            tag = "fp16" if dtype == torch.float16 else "fp32"
            rec[f"{tag}_parallel_bit_identical"] = bool(torch.equal(par1, par2))
            par_np = par1.cpu().numpy()
            crs_np = crs.cpu().numpy()
            errs = {
                "XX": rel(par_np[:, chans, 0], par_ref[..., 0]),
                "YY": rel(par_np[:, chans, 1], par_ref[..., 1]),
                "XY": rel(crs_np[:, chans, 0], crs_ref[..., 0]),
                "YX": rel(crs_np[:, chans, 1], crs_ref[..., 1]),
            }
            rec[f"{tag}_max_rel_err"] = errs
            herm = float(np.abs(crs_np[auto, :, 0] - np.conj(crs_np[auto, :, 1])).max()
                         / np.abs(crs_np[auto]).max())
            rec[f"{tag}_auto_hermitian_rel"] = herm
            ok = (rec[f"{tag}_parallel_bit_identical"] and max(errs.values()) < tol
                  and herm < tol)
            if dtype == work_dtype:
                rec["pack_bytes"] = int(pack_bada_block(crs).nbytes)
                ok = ok and rec["pack_bytes"] == int(par_np.nbytes)
            rec[f"{tag}_ok"] = bool(ok)
            summary["ok"] &= bool(ok)
            print(f"block {bi} {tag}: max rel err " + " ".join(
                f"{k}={v:.2e}" for k, v in errs.items())
                + f" | autos XY-conj(YX) {herm:.1e} | parallel bit-identical "
                f"{rec[f'{tag}_parallel_bit_identical']} -> {'OK' if ok else 'FAIL'}")
            del rv, iv, par1, par2, crs
        summary["checks"].append(rec)

    # ---- 2. timing --------------------------------------------------------
    if not args.skip_timing:
        page_bada = np.zeros(par_np.nbytes, dtype=np.uint8)
        page_x = np.zeros(par_np.nbytes, dtype=np.uint8)
        x_view = torch.from_numpy(page_x.view(np.complex64).reshape(par_np.shape))

        def one(raw, mode):
            sync()
            t0 = time.perf_counter()
            rv, iv = unpack_int4_split(raw, device=dev, out_dtype=work_dtype)
            vis = kern.compute_split(rv, iv)
            vis_x = kern.compute_cross_split(rv, iv) if mode == "cross" else vis
            del rv, iv
            np.copyto(page_bada, pack_bada_block(vis))
            if mode != "par":
                x_view.copy_(vis_x)
            sync()
            return (time.perf_counter() - t0) * 1e3

        modes = ("par", "cross", "parcopy")
        mem = {}
        for m in modes:                                   # warm + peak memory
            for _ in range(1 if args.dry_run_cpu else 3):
                one(blocks[0], m)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
                one(blocks[0], m)
                mem[m] = torch.cuda.max_memory_allocated(dev) / 2**30
            else:
                mem[m] = float("nan")
        times = {m: [] for m in modes}
        for i in range(args.n_blocks):
            for m in modes:                               # interleaved
                times[m].append(one(blocks[i % len(blocks)], m))
        summary["timing"] = {}
        base50, base99 = _pct(times["par"], 50), _pct(times["par"], 99)
        print(f"timing over {args.n_blocks} blocks per mode (budget {BUDGET_MS:.1f} ms/block):")
        for m in modes:
            t = times[m]
            row = {"p50_ms": _pct(t, 50), "p99_ms": _pct(t, 99), "max_ms": float(max(t)),
                   "mean_ms": float(np.mean(t)), "peak_gpu_gib": mem[m],
                   "d_p50_ms": _pct(t, 50) - base50, "d_p99_ms": _pct(t, 99) - base99}
            summary["timing"][m] = row
            print(f"  {m:8s} p50 {row['p50_ms']:7.2f}  p99 {row['p99_ms']:7.2f}  max "
                  f"{row['max_ms']:7.2f} ms  (d p50 {row['d_p50_ms']:+6.2f}, d p99 "
                  f"{row['d_p99_ms']:+6.2f})  peak GPU {row['peak_gpu_gib']:.2f} GiB")
        # The production fp32 path (--cal-mode full) is not timed: corr_slow
        # runs uncalibrated / phase-only (fp16) everywhere.

    print("RESULT:", "PASS" if summary["ok"] else "FAIL")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(summary, fh, indent=1)
        print("wrote", args.json)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
