"""Fan-beam annulus on the GPU (annulus.py; PLAN §4 R7 items 5 and 6).

* the CUDA detector == the numpy twin, bit for bit (annulus and full-disc tables);
* GPU engine (staged K1 + cuFFT beams + device Layer-1 + CUDA detector) vs the CPU engine
  (K1 twin + numpy FFT + twin): same beam ring to fp16 rounding, same candidates;
* noise only through the GPU engine: no candidate above threshold;
* cost per cycle at the production plan's DM shapes (dm_plan_tiered_ns4.npz), printed.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from .test_annulus import _ann, _engine, _inp, _vm  # noqa: E402

PLAN = os.environ.get("DSART_DM_PLAN", "/home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz")


def _gpu(fn):
    fn = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")(fn)
    return pytest.mark.x2_gpu(fn)


@_gpu
@pytest.mark.parametrize("full_disc", [False, True])
def test_cuda_detector_equals_twin(full_disc):
    from dsart.x2.search.annulus import annulus_detect_cuda, annulus_detect_twin
    from dsart.x2.search.filters import FilterBank
    ann = _ann(full_disc)
    bank = FilterBank.b3x()
    rng = np.random.default_rng(3)
    F, n_c, R = 3, 192, 400
    c_first = 1000
    ring = (rng.standard_normal((R, F, 2, ann.NB)) * 1.3).astype(np.float16)
    for (f, t, i, j, a) in [(0, 1050, 200, -40, 2.0), (2, 1100, -20, 180, 1.0), (1, 1150, 5, 7, 4.0)]:
        sl = np.mod(np.arange(t, t + 9), R)
        ring[sl, f, 0, ann.H + i] += np.float16(a)
        ring[sl, f, 1, ann.H + j] += np.float16(a)
    si = (0.7 + 0.1 * rng.random((F, 2))).astype(np.float32)
    sk = (1.0 / np.tile(bank.seeds, 2) * (0.9 + 0.2 * rng.random(16))).astype(np.float32).reshape(2, -1)
    taps_b = np.linspace(0, ann.NB - 1, 32).astype(np.int64)
    ref = annulus_detect_twin(ring, ring_row0=0, c_first=c_first, n_c=n_c, sigma_inv=si, s_inv=sk,
                              bank=bank, ann=ann, tap_beams=taps_b)
    dev = torch.device("cuda")
    tap_slot = np.full(2 * ann.NB, -1, dtype=np.int32)
    tap_slot[taps_b] = np.arange(32)
    tap_slot[ann.NB + taps_b] = np.arange(32)
    tabs = dict(r_tab=torch.as_tensor(ann.r_tab, dtype=torch.int32, device=dev),
                var_tab=torch.as_tensor(ann.var_tab.astype(np.int32), device=dev),
                tap_slot=torch.as_tensor(tap_slot, device=dev), n_tap=32)
    got = annulus_detect_cuda(torch.as_tensor(ring, device=dev), ring_row0=0, c_first=c_first,
                              n_c=n_c, sigma_inv=torch.as_tensor(si, device=dev),
                              s_inv=torch.as_tensor(sk, device=dev), bank=bank, ann=ann,
                              dev_tabs=tabs)
    torch.cuda.synchronize()
    for name, a, b in zip(("best", "pk", "beste", "taps"), ref, got):
        b = b.cpu().numpy()
        assert a.shape == b.shape, name
        assert np.array_equal(a, b), (name, np.argwhere(a != b)[:5])


@_gpu
@pytest.mark.slow
def test_gpu_engine_matches_cpu_engine(tmp_path):
    from dsart.x2.search.candidates import ANNULUS_FLAG
    col, row = 128 - 171, 128 + 132
    burst = (col, row, 2 * 384 + 210, 0.006)
    out = {}
    for be in ("cpu", "gpu"):
        eng, spec = _engine("shadow", tmp_path / be, backend=be, burst=burst)
        res = [eng.process_cycle(k) for k in (1, 2, 3)]
        x = eng.annulus.dm[spec.d]
        ring = x.ring if be == "cpu" else x.ring_dev.cpu().numpy()
        out[be] = (eng, res, ring.astype(np.float32), x)
        assert eng.annulus_status()["errors"] == 0, eng.annulus_status()
    rc, rg = out["cpu"][2], out["gpu"][2]
    assert np.max(np.abs(rc - rg)) < 0.02 * max(1.0, float(np.abs(rc).max())), np.max(np.abs(rc - rg))
    sc, sg = out["cpu"][3].sigma_last, out["gpu"][3].sigma_last
    assert np.allclose(sc, sg, rtol=2e-3), (sc, sg)

    def cands(be):
        import json
        p = tmp_path / be / "annulus_half0.jsonl"
        return {(r["cycle"], r["l"], r["m"], r["t_tier"], r["fdm_local"], r["filt"]): r["snr"]
                for r in map(json.loads, p.read_text().splitlines())}
    cc, cg = cands("cpu"), cands("gpu")
    assert set(cc) == set(cg), (sorted(cc)[:4], sorted(cg)[:4])
    assert all(abs(cc[k] - cg[k]) < 0.02 for k in cc)
    top = max(cg, key=cg.get)
    assert top[1:3] == (row, col), top
    # box path untouched: the GPU engine's box candidates carry no annulus flag and equal
    # those of the same engine with the annulus off
    assert not any(c.flags & ANNULUS_FLAG for r in out["gpu"][1] for c in r.candidates)
    eng_off, _spec = _engine("off", None, backend="gpu", burst=burst)
    res_off = [eng_off.process_cycle(k) for k in (1, 2, 3)]
    assert eng_off.annulus is None
    for a, b in zip(res_off, out["gpu"][1]):
        ka = [(c.l, c.m, c.t_tier, c.fdm_local, c.filt) for c in a.candidates]
        kb = [(c.l, c.m, c.t_tier, c.fdm_local, c.filt) for c in b.candidates]
        assert ka == kb
        assert all(abs(x.snr - y.snr) < 1e-4 for x, y in zip(a.candidates, b.candidates))


@_gpu
@pytest.mark.slow
def test_gpu_shadow_under_overlap_settings(tmp_path):
    """Phase O settings (chunked / prefetched copies, ready order, 12 fetch threads): the
    annulus hooks run inside the restructured phased cycle with no error, the box
    candidates equal annulus-off under the same settings, and the annulus candidates
    equal those of the default settings. Skipped on trees without Phase O."""
    import dataclasses
    import json

    from dsart.x2.search.engine import EngineConfig
    ovl = dict(fetch_chunks=4, prefetch_next=True, dm_order="ready", fetch_threads=12)
    if not set(ovl) <= {f.name for f in dataclasses.fields(EngineConfig)}:
        pytest.skip("no Phase O settings in this tree")
    col, row = 128 - 171, 128 + 132
    burst = (col, row, 2 * 384 + 210, 0.006)
    runs = {}
    for name, mode, kw in (("ref", "shadow", {}), ("ovl", "shadow", ovl), ("off", "off", ovl)):
        eng, _spec = _engine(mode, tmp_path / name if mode != "off" else None, backend="gpu",
                             burst=burst, cfg_kw=kw)
        res = [eng.process_cycle(k) for k in (1, 2, 3)]
        runs[name] = [[(c.l, c.m, c.t_tier, c.fdm_local, c.filt, round(float(c.snr), 4))
                       for c in r.candidates] for r in res]
        if mode != "off":
            assert eng.annulus_status()["errors"] == 0, eng.annulus_status()
        close = getattr(eng, "close", None)
        if close is not None:
            close()
    assert runs["ovl"] == runs["off"]                       # box untouched by the annulus

    def ann(name):
        p = tmp_path / name / "annulus_half0.jsonl"
        return sorted((r["cycle"], r["l"], r["m"], r["t_tier"], r["filt"], r["snr"])
                      for r in map(json.loads, p.read_text().splitlines()))
    a_ref, a_ovl = ann("ref"), ann("ovl")
    assert a_ref and a_ref == a_ovl


@_gpu
@pytest.mark.slow
def test_gpu_noise_only_no_false_alarms():
    eng, spec = _engine("shadow", None, backend="gpu", n_cycles=6, seed=17)
    mx = []
    for k in range(1, 7):
        eng.process_cycle(k)
        x = eng.annulus.dm[spec.d]
        mx.append(float(x.out["best"].max()))
    st = eng.annulus_status()
    assert st["errors"] == 0 and st["cands_total"] == 0, (st, mx)
    sig = eng.annulus.dm[spec.d].sigma_last
    assert np.all(np.abs(sig - 1.0) < 0.05), sig          # beams come out in sigma units
    print("noise-only max pair S per cycle:", np.round(mx, 2))


def _half_specs():
    from dsart.x2.opoint import opoint_from_id
    from dsart.x2.prod_inputs import load_plan
    from dsart.x2.search.geometry import owner_plan_from_tiered
    op = opoint_from_id("2x-baselines-ns4-cint4")
    plan = load_plan(PLAN, op)
    best = None
    for h in range(8):
        op_h = owner_plan_from_tiered(plan, half=h)
        imgs = sum(s.n_fdm * s.hop for s in op_h.dms)
        if best is None or imgs > best[0]:
            best = (imgs, h, op_h)
    return best


@_gpu
@pytest.mark.skipif(not os.path.exists(PLAN), reason="production DM plan not on this host")
def test_gpu_cost_production_shapes():
    """ms per cycle per DM of the annulus stages (K1 + GEMM + Layer-1; detector + top-k +
    Layer-2) on the worst half of the production plan; GPU events, warm, median of 10."""
    from dsart.x2.search.annulus import AnnulusEngine
    from dsart.x2.search.engine import EngineConfig
    from dsart.x2.search.filters import FilterBank

    imgs, half, oplan = _half_specs()
    ann = _ann()
    inp = _inp()
    cfg = EngineConfig(backend="gpu", annulus_mode="shadow", k1_impl="staged", k3b_impl="reg",
                       fft_mode="fused")
    bank = FilterBank.b3x()
    dev = torch.device("cuda")
    S = len(_vm().streams)
    V = int(inp.c_v.shape[1])

    class _St:                                     # the slice of DmState the annulus reads
        pass

    class _Eng:
        pass

    from dsart.x2.search.k1_staged import staged_geometry
    eng = _Eng()
    eng.cfg, eng.bank, eng.states = cfg, bank, {}
    eng.plan = oplan
    gpu = _Eng()
    gpu.dev = dev
    gpu.compute = torch.cuda.Stream(device=dev)
    gpu.dm = {}
    gpu.gpu_ms = {}
    gpu._ev = lambda s: (lambda e: (e.record(s), e)[1])(torch.cuda.Event(enable_timing=True))
    gpu._mark = lambda d, name, a, b: gpu.gpu_ms.setdefault(d, []).append((name, a, b))
    eng._gpu = gpu
    eng._n_top = lambda spec: int(round(cfg.n_top_per_192 * spec.hop / 192.0))
    from dataclasses import replace
    inp_a = replace(inp, annulus=ann)
    for spec in oplan.dms:
        st = _St()
        st.spec, st.inp = spec, inp_a
        st.delay = bank.max_d
        st.history = bank.history(st.delay)
        st.R_img = spec.hop + st.history
        st.R_s = spec.hop + st.history + spec.max_pos + spec.max_neg + 1
        eng.states[spec.d] = st
        bx = _Eng()
        bx.codes = torch.randint(-8, 8, (S, V, st.R_s, 2), dtype=torch.int8, device=dev)
        bx.c_v = torch.as_tensor(inp.c_v, device=dev)
        bx.w_v = torch.as_tensor(inp.weights(), device=dev)
        per = max(1, int(cfg.k1_fdm_per_pass))
        bnd = np.linspace(0, spec.n_fdm, -(-spec.n_fdm // per) + 1).astype(int)
        bx.k1passes = []
        for f0, f1 in zip(bnd[:-1], bnd[1:]):
            sh = np.ascontiguousarray(spec.shifts[int(f0):int(f1)])
            g = staged_geometry(sh, n_t=cfg.rows_per_batch)
            bx.k1passes.append((int(f0), int(f1), torch.as_tensor(sh, dtype=torch.int32, device=dev), g,
                                dict(smax=torch.as_tensor(g.smax, dtype=torch.int32, device=dev))))
        gpu.dm[spec.d] = bx
    an = AnnulusEngine(eng)

    class _Res:
        valid_fraction = 1.0
        candidates: list = []

    per_dm = {d: {"ann_img": [], "ann_det": []} for d in eng.states}
    host, hooks = [], []
    for k in range(1, 13):
        a = time.perf_counter()
        b_dev = {}
        for d, st in eng.states.items():
            an.gpu_image(st, k)
        ta = time.perf_counter()
        for d, st in eng.states.items():
            an.gpu_detect(st, k, b_dev)
        tb = time.perf_counter()
        gpu.compute.synchronize()                  # the engine's phase-B D2H wait
        tc = time.perf_counter()
        for d, st in eng.states.items():
            r = _Res()
            r.t0 = st.spec.cycle_rows(k)[0]
            an.finish(st, k, r)
        te = time.perf_counter()
        host.append(1e3 * (te - a))
        hooks.append((1e3 * (ta - a), 1e3 * (tb - ta), 1e3 * (tc - tb), 1e3 * (te - tc)))
        torch.cuda.synchronize()
        for d, evs in gpu.gpu_ms.items():
            for name, e0, e1 in evs:
                if k > 2:
                    per_dm[d][name].append(e0.elapsed_time(e1))
            evs.clear()
    assert an.totals["errors"] == 0, an.last_error
    rows, tot = [], 0.0
    for spec in oplan.dms:
        mi = float(np.median(per_dm[spec.d]["ann_img"]))
        md = float(np.median(per_dm[spec.d]["ann_det"]))
        tot += mi + md
        rows.append(f"  d={spec.d:3d} tier {spec.tier} F={spec.n_fdm:3d} hop={spec.hop}: "
                    f"img {mi:6.3f} ms  det {md:6.3f} ms  ({1e3 * (mi + md) / (spec.n_fdm * spec.hop):.3f} us/img)")
    print(f"\nannulus GPU cost, half {half} ({imgs} images/cycle), {torch.cuda.get_device_name()}:")
    print("\n".join(rows))
    print(f"  total {tot:.2f} ms/cycle = {1e3 * tot / imgs:.3f} us/image; host (all phases) "
          f"median {np.median(host[2:]):.2f} ms/cycle (incl. the D2H wait for the GPU)")
    hk = np.median(np.array(hooks[2:]), axis=0)
    print(f"  host per phase (median ms): A launches {hk[0]:.2f}  B launches {hk[1]:.2f}  "
          f"D2H wait {hk[2]:.2f}  C decode {hk[3]:.2f}")
    assert tot < 60.0
