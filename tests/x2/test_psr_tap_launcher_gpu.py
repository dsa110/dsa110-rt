"""GPU tap launcher (x2/fu-psr) == the pre-fu-psr ``gpu_tap``; ring tap on the GPU == CPU.

* production-size box tables (nearest and KB 1.75, the op-point's value map from the
  fixture antenna positions) on a random device code ring, 1 / 3 / 8 / 11 jobs: the
  launcher's phasors ``q`` are BIT-identical to the old path's and its output equals the
  old output to the fp32 atomics order (the old path's own run-to-run spread);
* the ring tap (annulus fan beams of the baselines op-point): GPU phasors bit-identical to
  :func:`ring_phasors`, output == the CPU tap;
* host cost under GIL contention (a pure-Python thread spinning, switch interval 0.5 ms
  as live): the old and new per-call host ms over a few calls (printed; new < old).
  A timing loop, so opt-in only (``DSART_PSR_TAP_TIMING=1``, on an idle GPU).

Small (< 1 GB device memory, a few dozen tiny launches): ``CUDA_VISIBLE_DEVICES=<free GPU>``.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dsart.x2.psr.tap import (DmTapGeom, GPU_MAXJ, RingTapGeom, _gpu_module,  # noqa: E402
                              gpu_tap, phase_tables, ring_phasors, tap_launcher,
                              tap_phasors, tap_rows)

pytestmark = [pytest.mark.x2_gpu,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "x2" / "dsa110_antpos.npz"


def old_gpu_tap(codes, geom, yx, t0, n, *, vchunk=96, jscale=None):
    """The pre-x2/fu-psr ``dsart.x2.psr.tap.gpu_tap`` (frozen copy; the kernels it
    launches -- psr_q / psr_qm / psr_tap -- are unchanged in the module). Returns
    ``(out, [q per job chunk])``."""
    import cupy as cp

    from dsart.image.tiled_combine_cuda import _ptr

    mod = _gpu_module()
    dev = codes.device
    S, V, R, _ = (int(v) for v in codes.shape)
    J = int(yx.shape[0])
    N = int(geom.n_grid)
    ui, wi, amp = geom.gpu_tables(dev)
    M = int(geom.n_slots)
    tabs = torch.from_numpy(phase_tables(yx, N, jscale)).pin_memory().to(dev, non_blocking=True)
    out = torch.zeros((S, J, int(n)), dtype=torch.float32, device=dev)
    qs = []
    stream = torch.cuda.current_stream()
    with cp.cuda.ExternalStream(stream.cuda_stream):
        for j0 in range(0, J, GPU_MAXJ):
            jn = min(GPU_MAXJ, J - j0)
            q = torch.empty((S, jn, V, 2), dtype=torch.float32, device=dev)
            ey = tabs[0, j0:j0 + jn].contiguous()
            ex = tabs[1, j0:j0 + jn].contiguous()
            tot = S * jn * V
            if M == 1:
                mod.get_function("psr_q")(
                    ((tot + 255) // 256,), (256,),
                    (_ptr(ey), _ptr(ex), _ptr(ui), _ptr(wi), _ptr(amp), _ptr(q), np.int32(S),
                     np.int32(V), np.int32(jn), np.int32(N)))
            else:
                mod.get_function("psr_qm")(
                    ((tot + 255) // 256,), (256,),
                    (_ptr(ey), _ptr(ex), _ptr(ui), _ptr(wi), _ptr(amp), _ptr(q), np.int32(S),
                     np.int32(V), np.int32(jn), np.int32(N), np.int32(M)))
            mod.get_function("psr_tap")(
                ((int(n) + 127) // 128, S, (V + vchunk - 1) // vchunk), (128,),
                (_ptr(codes), _ptr(q), _ptr(out), np.int32(S), np.int32(V), np.int32(R),
                 np.int32(jn), np.int32(J), np.int32(j0), np.int64(t0), np.int32(n),
                 np.int32(vchunk)))
            qs.append(q)
    return out, qs


def _vm(opid, dec=16.27):
    from dsart.grid.baseline_grid import build_value_map_for_opoint
    from dsart.grid.sparsity_pattern import core_baseline_mask_from_station_numbers
    from dsart.x2.opoint import opoint_from_id

    z = np.load(FIX)
    kw = dict(antpos_u=z["antpos_u"]) if "baselines" in opid else {}
    return build_value_map_for_opoint(opoint_from_id(opid), z["antpos_e"], z["antpos_n"],
                                      is_core_baseline_mask=core_baseline_mask_from_station_numbers(
                                          z["station"]), dec_deg=dec, **kw)


class _St:
    def __init__(self, inp, scale=1.0 / 300.0):
        self.inp = inp
        self.image_scale = scale
        self.mask_scaled = None


def _geoms():
    try:                                          # pytest's rootdir import (tests/ on the path)
        from x2.test_psr_tap_kb import KERNELS, kb_csr
    except ImportError:                           # PYTHONPATH=src:. runs
        from tests.x2.test_psr_tap_kb import KERNELS, kb_csr
    from dsart.x2.search.valuemap import dm_inputs_from_value_map
    from types import SimpleNamespace

    vm = _vm("2x-gridded-ns4-cint4")
    inp = dm_inputs_from_value_map(vm, s_main=0.3534, s_heavy=0.0547, bits_main=8)
    S, Vn = inp.c_v.shape
    rng = np.random.default_rng(1)
    pos = []
    for sv in vm.streams:
        P = np.stack([np.asarray(sv.cell_row, np.float64), np.asarray(sv.cell_col, np.float64)], 1)
        P = P + rng.uniform(-0.5, 0.5, size=P.shape)
        pos.append(np.vstack([P, np.full((Vn - P.shape[0], 2), np.nan)]))
    out = {"nearest": DmTapGeom.build(_St(inp))}
    csr = kb_csr(pos, int(vm.n_grid), KERNELS["kb1.75"], fold="col")
    out["kb1.75"] = DmTapGeom.build(_St(SimpleNamespace(csr=csr, c_v=inp.c_v,
                                                         weights=inp.weights)))
    return out, S, Vn


YX = np.array([(100, 150), (148.3, 91.7), (60, 200), (200.5, 60.25), (128.0, 128.0),
               (130.4, 120.7), (175.5, 140.1), (110.8, 99.3), (90.1, 170.2), (64.5, 64.5),
               (190.0, 190.0)], np.float64)


def test_launcher_equals_old_gpu_tap_and_cpu():
    geoms, S, Vn = _geoms()
    dev = torch.device("cuda:0")
    n = 384
    R = n + 600
    codes = torch.randint(-8, 8, (S, Vn, R, 2), dtype=torch.int8, device=dev)
    codes_cpu = codes.cpu()
    t0 = 1550739 * n
    for kname, geom in geoms.items():
        geom.gpu_tables(dev)
        for nj in (1, 3, 8, 11):
            yx = YX[:nj]
            js = None if nj != 3 else np.array([1.0, 0.93, 1.07])
            old, qs = old_gpu_tap(codes, geom, yx, t0, n, jscale=js)
            new = gpu_tap(codes, geom, yx, t0, n, jscale=js, jcap=11)
            ln = tap_launcher(geom, codes, n, 11)
            torch.cuda.synchronize()
            # q of the LAST job chunk is what the launcher's q buffer holds now
            jn = qs[-1].shape[1]
            qn = ln.q_dev.view(-1)[:S * jn * Vn * 2].view(S, jn, Vn, 2)
            assert torch.equal(qn, qs[-1]), (kname, nj)
            o, w = old.cpu().numpy(), new.cpu().numpy()
            scale = float(np.abs(o).max())
            np.testing.assert_allclose(w, o, rtol=0, atol=2e-6 * scale)
            q = tap_phasors(*geom.tensors("cpu"), torch.from_numpy(yx), 256, jscale=js)
            ref = tap_rows(codes_cpu, q, t0, n).numpy()
            np.testing.assert_allclose(w, ref, rtol=1e-4, atol=1e-4 * scale)
    # the launcher never re-allocates once at capacity (same buffers call after call)
    ln = tap_launcher(geoms["nearest"], codes, n, 11)
    p = ln.out_dev.data_ptr()
    for nj in (2, 5, 11):
        gpu_tap(codes, geoms["nearest"], YX[:nj], t0, n, jcap=11)
    assert tap_launcher(geoms["nearest"], codes, n, 11).out_dev.data_ptr() == p
    assert ln.counters["staging_fallbacks"] == 0


def test_ring_tap_gpu_equals_cpu():
    from dataclasses import replace

    from dsart.x2.search.annulus import build_annulus_inputs
    from dsart.x2.search.valuemap import dm_inputs_from_value_map

    vm = _vm("2x-baselines-ns4-cint4", dec=16.0)
    inp = dm_inputs_from_value_map(vm, s_main=0.3534, s_heavy=0.0547, bits_main=8)
    ann = build_annulus_inputs(vm, inp)
    geom = RingTapGeom.build(_St(replace(inp, annulus=ann)))
    S, Vn = inp.c_v.shape
    dev = torch.device("cuda:0")
    n = 384
    codes = torch.randint(-8, 8, (S, Vn, n + 600, 2), dtype=torch.int8, device=dev)
    yx = np.array([(128.3, 340.7), (-90.25, 140.5), (300.9, 128.0), (20.0, 20.0),
                   (128.0, 128.0)], np.float64)
    t0 = 77 * n
    out = gpu_tap(codes, geom, yx, t0, n, jcap=8)
    ln = tap_launcher(geom, codes, n, 8)
    torch.cuda.synchronize()
    q = ring_phasors(geom, yx)
    qn = ln.q_dev.view(-1)[:S * len(yx) * Vn * 2].view(S, len(yx), Vn, 2)
    assert np.array_equal(qn.cpu().numpy(), q)
    ref = tap_rows(codes.cpu(), torch.from_numpy(q), t0, n).numpy()
    np.testing.assert_allclose(out.cpu().numpy(), ref, rtol=1e-4,
                               atol=1e-4 * float(np.abs(ref).max()))


def test_backend_psr_tap_on_the_compute_stream_back_to_back():
    """``GpuBackend.psr_tap`` (the engine's entry point; a stand-in backend with the real
    method): box then ring then box again on one non-default compute stream, host copies
    taken without a synchronize in between. Each host result equals the CPU tap: the
    shared launcher output buffer is reused only after the previous D2H in stream order,
    and the pinned staging slots are guarded by the caller's end event."""
    from dataclasses import replace
    from types import SimpleNamespace

    from dsart.x2.search.annulus import build_annulus_inputs
    from dsart.x2.search.gpu_backend import GpuBackend
    from dsart.x2.search.valuemap import dm_inputs_from_value_map

    geoms, S, Vn = _geoms()
    box = geoms["kb1.75"]
    vm = _vm("2x-baselines-ns4-cint4", dec=16.0)
    inp = dm_inputs_from_value_map(vm, s_main=0.3534, s_heavy=0.0547, bits_main=8)
    ring = RingTapGeom.build(_St(replace(inp, annulus=build_annulus_inputs(vm, inp))))
    dev = torch.device("cuda:0")
    n = 192
    cb = torch.randint(-8, 8, (S, Vn, n + 400, 2), dtype=torch.int8, device=dev)
    Sr, Vr = inp.c_v.shape
    cr = torch.randint(-8, 8, (Sr, Vr, n + 400, 2), dtype=torch.int8, device=dev)
    box.gpu_tables(dev)
    ring.gpu_tables(dev)
    fake = SimpleNamespace(dm={3: SimpleNamespace(codes=cb), 4: SimpleNamespace(codes=cr)},
                           compute=torch.cuda.Stream(device=dev), _ev=GpuBackend._ev)
    stb = SimpleNamespace(spec=SimpleNamespace(d=3))
    str_ = SimpleNamespace(spec=SimpleNamespace(d=4))
    yb, yr = YX[:5], np.array([(128.3, 340.7), (300.9, 128.0), (20.0, 20.0)], np.float64)
    t0 = 41 * n
    calls = [(stb, box, yb, t0), (str_, ring, yr, t0 + n), (stb, box, yb[:2], t0 + 2 * n)]
    res = [GpuBackend.psr_tap(fake, st, g, yx, tt, n, jcap=8) for st, g, yx, tt in calls]
    for (st, g, yx, tt), (host, (e0, e1)) in zip(calls, res):
        e1.synchronize()
        codes = (cb if st is stb else cr).cpu()
        q = (ring_phasors(g, yx) if g is ring
             else tap_phasors(*g.tensors("cpu"), torch.from_numpy(yx), 256).numpy())
        ref = tap_rows(codes, torch.from_numpy(np.asarray(q)), tt, n).numpy()
        assert host.device.type == "cpu" and tuple(host.shape) == (codes.shape[0], len(yx), n)
        np.testing.assert_allclose(host.numpy(), ref, rtol=1e-4,
                                   atol=1e-4 * float(np.abs(ref).max()))
        assert e0.elapsed_time(e1) >= 0.0
    for g in (box, ring):
        assert tap_launcher(g, fake.dm[3 if g is box else 4].codes, n, 8).counters[
            "staging_fallbacks"] == 0


@pytest.mark.skipif(os.environ.get("DSART_PSR_TAP_TIMING") != "1",
                    reason="timing loop: opt-in with DSART_PSR_TAP_TIMING=1 on an idle GPU")
def test_host_cost_under_gil_contention():
    """A pure-Python thread spins (the live engine's fetch / C1 / mon threads); the
    cycle thread's host ms per tap call, old path vs launcher, 8 jobs, KB 1.75 tables.
    A handful of calls each (no benchmark): printed, and the launcher must be cheaper."""
    geoms, S, Vn = _geoms()
    geom = geoms["kb1.75"]
    dev = torch.device("cuda:0")
    n = 384
    codes = torch.randint(-8, 8, (S, Vn, n + 600, 2), dtype=torch.int8, device=dev)
    geom.gpu_tables(dev)
    yx = YX[:8]
    t0 = 99 * n

    def old_call():
        out, _q = old_gpu_tap(codes, geom, yx, t0, n)
        h = out.to("cpu", non_blocking=True)
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return h, e

    def new_call():
        ln = tap_launcher(geom, codes, n, 8)
        out = ln.launch(yx, t0, n, guard_event="caller")
        h = out.to("cpu", non_blocking=True)
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        ln.set_guard(e)
        return h, e

    for f in (old_call, new_call):                      # warm (allocations, NVRTC)
        _h, e = f()
        e.synchronize()
    stop = threading.Event()

    def hog():
        x = 0
        while not stop.is_set():
            for i in range(200):
                x += i * i

    old_si = sys.getswitchinterval()
    sys.setswitchinterval(0.0005)
    res = {}
    th = threading.Thread(target=hog, daemon=True)
    th.start()
    try:
        for name, f in (("old", old_call), ("new", new_call), ("old2", old_call),
                        ("new2", new_call)):
            ms = []
            for _ in range(6):
                a = time.perf_counter()
                _h, e = f()
                ms.append(1e3 * (time.perf_counter() - a))
                e.synchronize()
            res[name] = ms
    finally:
        stop.set()
        th.join()
        sys.setswitchinterval(old_si)
    old_ms = np.median(res["old"] + res["old2"])
    new_ms = np.median(res["new"] + res["new2"])
    print(f"\npsrtap host ms per call under GIL contention (8 jobs, KB 1.75, switch 0.5 ms): "
          f"old median {old_ms:.2f} {np.round(res['old'] + res['old2'], 2).tolist()}; "
          f"launcher median {new_ms:.2f} {np.round(res['new'] + res['new2'], 2).tolist()}",
          flush=True)
    assert new_ms < old_ms
