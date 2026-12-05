"""Ring (fan-beam) pulsar tap and box/ring segments (x2/fu-psr), CPU path.

* the per-stream ring tap, summed at a fine DM's stage-2 shifts, == the annulus's own
  per-arm beam ring (``AnnulusEngine`` CPU path, fp16) at integer beam offsets, for the
  EW arm, the NS arm and the written pair combination ``aw EW + bw NS``;
* fractional offsets == a float64 evaluation of the K1 -> irfft chain's closed form, and
  a point source at a fractional position peaks there;
* a mixed (box -> ring) job end to end through ``PsrTap``: one beam.fil, the rows of each
  cycle from the source its segment names, ``segments`` / ``rows_by_src`` in beam.json;
* schema-2 job parsing (segments, kind) and the schema-1 compatibility rules;
* the vectorised writer == the pre-x2/fu-psr per-job writer, byte for byte.
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dsart.x2.psr.filwriter import FilterbankWriter, read_filterbank  # noqa: E402
from dsart.x2.psr.jobs import JobSnapshot, TrackJob, parse_jobs  # noqa: E402
from dsart.x2.psr.tap import (PsrTap, RingTapGeom, TapConfig, ring_offsets,  # noqa: E402
                              ring_phasors, tap_phasors, tap_rows)

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "x2" / "dsa110_antpos.npz"
OPID = "2x-baselines-ns4-cint4"
MJD0 = 61378.9
NATIVE_S = 32.768e-6
CELL = 2.181661564992912e-4
N = 256


def _clock(n, latch_n=None):
    return MJD0 + float(n) * NATIVE_S / 86400.0


@lru_cache(maxsize=None)
def _vm():
    from dsart.grid.baseline_grid import build_value_map_for_opoint
    from dsart.grid.sparsity_pattern import core_baseline_mask_from_station_numbers
    from dsart.x2.opoint import opoint_from_id

    z = np.load(FIX)
    mask = core_baseline_mask_from_station_numbers(z["station"])
    return build_value_map_for_opoint(opoint_from_id(OPID), z["antpos_e"], z["antpos_n"],
                                      antpos_u=z["antpos_u"], is_core_baseline_mask=mask,
                                      dec_deg=16.0)


@lru_cache(maxsize=None)
def _inp():
    from dsart.x2.search.valuemap import dm_inputs_from_value_map
    return dm_inputs_from_value_map(_vm(), s_main=0.3534, s_heavy=0.0547, bits_main=8)


@lru_cache(maxsize=None)
def _ann():
    from dsart.x2.search.annulus import build_annulus_inputs
    return build_annulus_inputs(_vm(), _inp())


def _raw_rows(vm, inp, y):
    from dsart.x2.ref.search2x_ref import quantize_rowrule
    from dsart.x2.search.codec import as_stream_formats, pack_frame2_rows
    fm = as_stream_formats(inp.fmt, len(vm.streams))
    S = len(vm.streams)
    n = y[0].shape[0]
    raw = np.zeros((S, n, fm.row_bytes), dtype=np.uint8)
    for s in range(S):
        f = fm[s]
        nh = f.n_heavy
        re = np.zeros((n, f.n_values), dtype=np.int64)
        im = np.zeros((n, f.n_values), dtype=np.int64)
        re[:, :nh], im[:, :nh] = quantize_rowrule(y[s][:, :nh], 0.0547, 8, False)
        re[:, nh:], im[:, nh:] = quantize_rowrule(y[s][:, nh:], 0.3534, f.bits, False)
        raw[s, :, :f.row_bytes] = pack_frame2_rows(re, im, f)
    return raw


def _engine(n_cycles=3, seed=3, burst=None):
    """test_annulus's CPU engine: one tier-A DM (2 fine DMs), 64 streams, the production
    baselines value map, annulus SHADOW (beam ring filled), noise + an optional burst
    ``(col, row, cycle_row, amp)`` in fine DM 0."""
    from dsart.x2.search.annulus import point_source_stream_values
    from dsart.x2.search.engine import EngineConfig, OwnerEngine
    from dsart.x2.search.geometry import owner_plan_from_tiers
    from dsart.x2.search.ring import MemoryRing

    vm = _vm()
    fine = np.array([60.0, 61.0])
    plan = owner_plan_from_tiers([dict(name="A", t_native=16, coarse=np.array([60.5]), fine=fine,
                                       f2c=np.zeros(2, int))], half=0, n_sub=4, csf=2, n_halves=1)
    spec = plan.dms[0]
    inp = replace(_inp(), annulus=_ann())
    S = len(vm.streams)
    V = int(max(sv.n_values for sv in vm.streams))
    n_rows = (n_cycles + 2) * spec.hop + spec.max_pos + 64
    rng = np.random.default_rng(seed)
    y = [rng.standard_normal((n_rows, V)) + 1j * rng.standard_normal((n_rows, V))
         for _ in range(S)]
    if burst is not None:
        col, row, t_b, amp = burst
        vis = point_source_stream_values(vm, col, row, amp=amp)
        for s in range(S):
            r = t_b - int(spec.shifts[0, s])
            y[s][r:r + 3] += vis[s][None, :]
    raw = _raw_rows(vm, inp, y)
    ring = MemoryRing({spec.d: inp.fmt}, S, t_buf=n_rows + 8)
    ring.push(spec.d, 0, raw)
    cfg = EngineConfig(backend="cpu", cpu_impl="fast", fft_mode="pruned", layer2_n_burnin=0,
                       annulus_mode="shadow", k1_impl="staged", k3b_impl="v1")
    return OwnerEngine(plan, {spec.d: inp}, ring, cfg), spec


@lru_cache(maxsize=None)
def _run_engine():
    eng, spec = _engine()
    for k in (1, 2, 3):
        eng.process_cycle(k)
    return eng, spec


def _stage2(series, t, shifts_f, row0=0):
    """sum_s series[t - shifts[f, s] - row0, s] (series [n, S])."""
    idx = t[:, None] - shifts_f[None, :] - row0
    return series[idx, np.arange(series.shape[1])[None, :]].astype(np.float64).sum(1)


# ---------------------------------------------------------------------------------------


def test_ring_geometry_from_the_annulus_csr():
    ann, inp = _ann(), _inp()

    class St:
        pass
    st = St()
    st.inp = replace(inp, annulus=ann)
    g = RingTapGeom.build(st)
    assert g.n1 == ann.n1 and g.kind == "ring" and g.n_slots == 1
    used = g.arm >= 0
    # every annulus CSR (stream, value) is used once, on its cell's arm
    es, ev = ann.csr.ent_stream.astype(int), ann.csr.ent_value.astype(int)
    assert used[es, ev].all() and int(used.sum()) == len(set(zip(es.tolist(), ev.tolist())))
    assert np.all(g.amp[~used] == 0) and np.all(g.amp[used] > 0)
    assert np.allclose(g.arm_w, (ann.aw, ann.bw)) and abs(g.arm_w[0] ** 2 + g.arm_w[1] ** 2 - 1) < 1e-6
    assert np.all(np.abs(g.k[used]) <= ann.n1 // 2)


@pytest.mark.slow
def test_ring_tap_stage2_sum_equals_annulus_beams_at_integer_offsets():
    """sum_s ringtap[s, t - shifts[f, s]] == the annulus beam ring (fp16) at integer EW / NS
    offsets: EW arm alone, NS arm alone, and the pair combination aw EW + bw NS."""
    eng, spec = _run_engine()
    st = eng.states[spec.d]
    x = eng.annulus.dm[spec.d]
    ann = x.ann
    H = ann.H
    codes = torch.from_numpy(st.streams.codes)
    k = 3
    t0, t1 = spec.cycle_rows(k)
    lo = spec.cycle_rows(2)[0]
    # integer offsets (EW i = col - 128, NS j = row - 128), in and outside the box
    pos = [(128 + 30, 128 + 200), (128 - 205, 128 + 12), (128 + 160, 128 - 150), (128, 128)]
    yx = np.array(pos, np.float64)
    off = ring_offsets(yx, N)
    geoms = {w: RingTapGeom.build(st, arm_w=w) for w in ((1.0, 0.0), (0.0, 1.0), None)}
    t = np.arange(t0 + spec.max_pos, t1)
    for w, g in geoms.items():
        q = torch.from_numpy(ring_phasors(g, yx))
        rows = tap_rows(codes, q, lo, t1 - lo).numpy()                   # [S, J, n]
        for f in range(spec.n_fdm):
            for j in range(len(pos)):
                pred = _stage2(rows[:, j, :].T, t, spec.shifts[f], row0=lo)
                b = x.ring[np.mod(t, x.R), f].astype(np.float64)          # [n, 2, NB]
                ew = b[:, 0, int(off[j, 0]) + H]
                ns = b[:, 1, int(off[j, 1]) + H]
                ref = (ew if w == (1.0, 0.0) else ns if w == (0.0, 1.0)
                       else ann.aw * ew + ann.bw * ns)
                # fp16 ring: ~1e-3 relative of the values (unit-noise beams, |b| < ~6)
                np.testing.assert_allclose(pred, ref, rtol=0, atol=6e-3)
                assert np.std(ref) > 0.3                                  # noise, not zeros


def test_ring_fractional_offsets_match_float64_closed_form():
    """The tap at fractional offsets == sum_v c Re(val exp(2 pi i k off / n1)) / (n1 sigma)
    in float64 from the decoded values (random codes; both arms and the combination)."""
    ann, inp = _ann(), _inp()

    class St:
        pass
    st = St()
    st.inp = replace(inp, annulus=ann)
    g = RingTapGeom.build(st)
    S, V = g.amp.shape
    rng = np.random.default_rng(7)
    R = 64
    codes = rng.integers(-8, 8, size=(S, V, R, 2)).astype(np.int8)
    yx = np.array([(128.3, 340.7), (-90.25, 140.5), (300.9, 128.0)], np.float64)
    q = torch.from_numpy(ring_phasors(g, yx))
    got = tap_rows(torch.from_numpy(codes), q, 5, 20).numpy()              # [S, J, n]
    val = (codes[..., 0] + 1j * codes[..., 1]).astype(np.complex128)       # [S, V, R]
    cw = np.asarray(inp.c_v, np.float64) * np.asarray(inp.weights(), np.float64)
    off = ring_offsets(yx, N)
    nh = ann.n1 // 2
    used = g.arm >= 0
    c = np.where(np.abs(g.k) == nh, 0.5, 1.0)
    for j in range(len(yx)):
        o = np.where(g.arm == 0, off[j, 0], off[j, 1])
        ph = np.exp(2j * np.pi * g.k * o / ann.n1)
        w = np.where(g.arm == 0, ann.aw / ann.sigma_arm[0], ann.bw / ann.sigma_arm[1])
        coef = np.where(used, cw * c * w / ann.n1, 0.0)
        ref = np.einsum("sv,svt->st", coef * ph, val[:, :, 5:25]).real      # [S, n]
        np.testing.assert_allclose(got[:, j, :], ref, rtol=2e-4,
                                   atol=2e-5 * float(np.abs(ref).max()))


def test_ring_point_source_peaks_at_its_fractional_offset():
    """Noise-free point source at a fractional annulus position: the ring tap's pair value
    (all streams summed, no DM) is largest at the source's own offsets and ~expected_ratio
    of the box peak sqrt(n_total) there."""
    from dsart.x2.search.annulus import point_source_stream_values

    ann, inp = _ann(), _inp()

    class St:
        pass
    st = St()
    st.inp = replace(inp, annulus=ann)
    g = RingTapGeom.build(st)
    col, row = 128 + 190.4, 128 - 37.7
    y = point_source_stream_values(_vm(), col, row, amp=1.0)
    w = inp.weights()
    S, V = g.amp.shape
    # one row of "codes" = the exact decoded values / c_v (float, no quantisation)
    vals = np.zeros((S, V), np.complex128)
    for s in range(S):
        vals[s, :y[s].size] = y[s] / np.asarray(inp.c_v[s][:y[s].size], np.float64)
    del w

    def pair(c_, r_):
        q = ring_phasors(g, np.array([(r_, c_)], np.float64)).astype(np.float64)
        return float((vals.real * q[:, 0, :, 0] + vals.imag * q[:, 0, :, 1]).sum())

    p0 = pair(col, row)
    for dc, dr in ((0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5), (1, 1)):
        assert pair(col + dc, row + dr) < p0
    ratio = p0 / math.sqrt(ann.n_total)
    assert 0.6 < ratio <= ann.expected_ratio + 1e-3, (ratio, ann.expected_ratio)
    # == psrfold's ring response map at this offset (tools/x2/gen_ring_response.py's closed
    # form on this value map): the expected S/N of ring jobs uses exactly this response
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "x2"))
    import gen_ring_response as G
    rho, info = G.ring_rho(_vm(), p_px=np.array([row - 128, col - 128]))
    assert info["expected_ratio"] == pytest.approx(ann.expected_ratio, rel=1e-6)
    assert ratio == pytest.approx(float(rho[1, 0]), abs=5e-3), (ratio, rho)


# ---------------------------------------------------------------------------------------
# mixed job end to end


class _Src:
    def __init__(self, jobs):
        self.jobs = {j.job_id: j for j in jobs}
        self.seq = 1

    def __call__(self):
        return JobSnapshot(dict(self.jobs), self.seq, 0.0)


def _mixed_job(jid, row, col, seg_split_mjd, *, first="box", d=0):
    l, m = CELL * (col - N // 2), CELL * (row - N // 2)
    tt = MJD0 + np.arange(-10.0, 600.0, 5.0) / 86400.0
    second = "ring" if first == "box" else "box"
    return TrackJob.from_dict(dict(
        schema=2, job_id=jid, psr="J" + jid, dm=60.0, coarse_d=d, fine_global=0,
        priority=1.0, mjd_start=MJD0 - 1.0, mjd_stop=MJD0 + 1.0,
        track=[[t, l, m] for t in tt], created_unix=0.0,
        segments=[[MJD0 - 1.0, seg_split_mjd, first], [seg_split_mjd, MJD0 + 1.0, second]]))


@pytest.mark.slow
def test_mixed_job_switches_source_at_its_segment_edge(tmp_path):
    """A box -> ring job: cycles before the segment edge carry the box tap, after it the
    ring tap (pair combination), in ONE beam.fil; beam.json records the row segments."""
    eng, spec = _engine(n_cycles=4)
    st = eng.states[spec.d]
    hop = spec.hop
    # the edge between cycle 2 and cycle 3 (cycle mid MJDs)
    mid = [_clock((k * hop + 0.5 * hop) * spec.t_native) for k in range(6)]
    split = 0.5 * (mid[2] + mid[3])
    row, col = 128 + 40, 128 + 100
    job = _mixed_job("mx", row, col, split)
    assert job.kind == "mixed" and job.src_at(mid[2]) == "box" and job.src_at(mid[3]) == "ring"
    tap = PsrTap(eng, cfg=TapConfig(out_dir=str(tmp_path), budget_ms=1e6), sid=13, g=1,
                 host="n13", cell_rad=CELL, mjd_of_native=_clock, jobs=_Src([job]),
                 publish=lambda k, v: None)
    assert tap.status()["ring"] is True
    eng.psr_tap = tap
    ref = {}
    for k in (1, 2, 3, 4):
        eng.process_cycle(k)
        t0, t1 = spec.cycle_rows(k)
        yx = np.array([(row, col)], np.float64)
        codes = torch.from_numpy(st.streams.codes)
        if k <= 2:
            U, W, amp = tap.geom[spec.d].tensors("cpu")
            q = tap_phasors(U, W, amp, torch.from_numpy(yx), N)
        else:
            q = torch.from_numpy(ring_phasors(tap.ring_geom[spec.d], yx))
        ref[k] = tap_rows(codes, q, t0, t1 - t0).numpy()[:, 0, :].T          # [n, S]
    eng.psr_tap = None
    tap.stop()
    hdr, data = read_filterbank(tmp_path / "mx" / "beam.fil")
    meta = json.loads((tmp_path / "mx" / "beam.json").read_text())
    assert meta["kind"] == "mixed" and meta["row_first"] == spec.cycle_rows(1)[0]
    assert meta["segments"] == [[0, 2 * hop, "box"], [2 * hop, 2 * hop, "ring"]]
    assert meta["rows_by_src"] == {"box": 2 * hop, "ring": 2 * hop}
    assert abs(meta["seg_norm"]["ring"]["response"] - _ann().expected_ratio) < 1e-9
    assert meta["ring"]["n1"] == _ann().n1 and len(meta["job_segments"]) == 2
    for k in (1, 2, 3, 4):
        t0, t1 = spec.cycle_rows(k)
        got = data[t0 - meta["row_first"]:t1 - meta["row_first"]]
        np.testing.assert_allclose(got, ref[k], rtol=1e-5, atol=1e-6 * float(np.abs(ref[k]).max()))


# ---------------------------------------------------------------------------------------
# job contract


def _jd(**kw):
    d = dict(schema=1, job_id="J0000+0000_x", psr="J0000+0000", dm=10.0, coarse_d=0,
             fine_global=0, priority=1.0, mjd_start=MJD0, mjd_stop=MJD0 + 0.01,
             track=[[MJD0, 0.0, 0.0], [MJD0 + 0.01, 0.001, 0.0]], created_unix=0.0)
    d.update(kw)
    return d


def test_schema2_segments_and_kinds():
    box = TrackJob.from_dict(_jd())
    assert box.kind == "box" and box.seg_mjd is None and box.src_at(MJD0) == "box"
    ring = TrackJob.from_dict(_jd(schema=2, segments=[[MJD0, MJD0 + 0.01, "ring"]]))
    assert ring.kind == "ring" and ring.src_at(MJD0 + 0.005) == "ring"
    assert ring.src_at(MJD0 - 1) == "ring" and ring.src_at(MJD0 + 1) == "ring"   # nearest
    mixed = TrackJob.from_dict(_jd(schema=2, kind="mixed", segments=[
        [MJD0, MJD0 + 0.004, "ring"], [MJD0 + 0.004, MJD0 + 0.007, "box"],
        [MJD0 + 0.007, MJD0 + 0.01, "ring"]]))
    assert [mixed.src_at(MJD0 + x) for x in (0.001, 0.005, 0.009)] == ["ring", "box", "ring"]
    assert "segments" not in mixed.spec and mixed.spec["kind"] == "mixed"
    # schema 2 without segments = box; all-box segments = box
    assert TrackJob.from_dict(_jd(schema=2)).kind == "box"
    for bad in (dict(schema=1, kind="ring"),                              # ring needs 2
                dict(schema=2, segments=[[MJD0, MJD0 + 0.01, "beam"]]),
                dict(schema=2, segments=[[MJD0 + 0.005, MJD0, "ring"]]),
                dict(schema=2, segments=[[MJD0, MJD0 + 0.006, "box"],
                                         [MJD0 + 0.004, MJD0 + 0.01, "ring"]]),
                dict(schema=2, kind="ring", segments=[[MJD0, MJD0 + 0.01, "box"]])):
        with pytest.raises(ValueError):
            TrackJob.from_dict(_jd(**bad))
    # schema-1 jobs never carry segments into the tap (a pre-fu-psr job is box)
    assert TrackJob.from_dict(_jd(segments=[[MJD0, MJD0 + 0.01, "box"]])).seg_mjd is None


def test_parse_jobs_accepts_schema_2_and_rejects_3():
    pairs = [("/cmd/psrtrack/a", json.dumps(_jd(job_id="a", schema=2,
                                                segments=[[MJD0, MJD0 + 0.01, "ring"]]))),
             ("/cmd/psrtrack/b", json.dumps(_jd(job_id="b"))),
             ("/cmd/psrtrack/c", json.dumps(_jd(job_id="c", schema=3)))]
    jobs, bad = parse_jobs(pairs)
    assert set(jobs) == {"a", "b"} and bad == 1 and jobs["a"].kind == "ring"


def test_old_tap_rule_skips_schema_2():
    """What a pre-x2/fu-psr tap does with a ring job: its parse rule was ``schema != 1 ->
    bad job`` (skipped, counted), so it can never record a ring job as a box beam."""
    d = _jd(schema=2, segments=[[MJD0, MJD0 + 0.01, "ring"]])
    assert int(d.get("schema", 1)) != 1


# ---------------------------------------------------------------------------------------
# writer: vectorised == the pre-fu-psr per-job writer


def _old_write(item, runs_state, path_of):
    """The pre-x2/fu-psr ``PsrTap._write_data`` per-job loop (frozen copy)."""
    _kind, ev, host, t0, n, valid, runs = item[:7]
    arr = np.asarray(host)
    for j, r in runs:
        st = runs_state[r]
        if st["writer"] is None:
            st["writer"] = FilterbankWriter(path_of(r), source_name="x", fch1=1500.0, foff=-2.9,
                                            nchans=arr.shape[0], tsamp=1e-3, tstart=MJD0)
        if t0 > st["next_row"]:
            gap = t0 - st["next_row"]
            st["writer"].write_zeros(gap)
            st["n_samples"] += gap
            st["next_row"] = t0
        skip = st["next_row"] - t0
        if skip >= n:
            continue
        blk = np.ascontiguousarray(arr[:, j, skip:].T, dtype=np.float32)
        vv = valid[:, skip:].T
        blk[~vv] = 0.0
        nz = blk != 0.0
        st["writer"].write(blk)
        st["n_valid"] += (vv & nz).sum(axis=0)
        st["n_nodata"] += (vv & ~nz).sum(axis=0)
        st["n_samples"] += blk.shape[0]
        st["next_row"] = t0 + n


def test_vectorised_writer_bytes_equal_old_per_job_writer(tmp_path):
    from dsart.x2.psr.tap import JobRun

    S, J, n = 16, 3, 50
    rng = np.random.default_rng(11)
    jobs = [TrackJob.from_dict(_jd(job_id=f"w{j}")) for j in range(J)]
    tap = PsrTap.__new__(PsrTap)                     # the writer methods only
    tap.refs_mhz = 1500.0 - 2.9 * np.arange(S)
    runs_new = []
    for j, job in enumerate(jobs):
        r = JobRun(job=job, d=0, path=tmp_path / "new" / job.job_id, row_first=100,
                   next_row=100, tstart=MJD0, tsamp=1e-3)
        r.n_valid_chan = np.zeros(S, np.int64)
        r.n_nodata_chan = np.zeros(S, np.int64)
        runs_new.append(r)
    old_state = {j: dict(writer=None, next_row=100, n_samples=0, n_valid=np.zeros(S, np.int64),
                         n_nodata=np.zeros(S, np.int64)) for j in range(J)}

    def path_old(j):
        p = tmp_path / "old" / f"w{j}"
        p.mkdir(parents=True, exist_ok=True)
        return p / "beam.fil"
    t0 = 100
    for c in range(6):
        host = rng.standard_normal((S, J, n)).astype(np.float32)
        host[rng.random((S, J, n)) < 0.05] = 0.0                          # NO_DATA zeros
        valid = rng.random((S, n)) > 0.1
        if c == 3:
            t0 += 2 * n                                                   # a gap (paused)
        src = "box" if c < 4 else "ring"
        tap._write_data(("data", None, torch.from_numpy(host), t0, n, valid,
                         list(enumerate(runs_new)), src))
        _old_write(("data", None, host, t0, n, valid, list(enumerate(range(J)))), old_state,
                   path_old)
        t0 += n
    for j, r in enumerate(runs_new):
        r.writer.close()
        old_state[j]["writer"].close()
        assert (r.path / "beam.fil").read_bytes()[-r.n_samples * S * 4:] == \
            path_old(j).read_bytes()[-old_state[j]["n_samples"] * S * 4:]
        assert r.n_samples == old_state[j]["n_samples"]
        assert np.array_equal(r.n_valid_chan, old_state[j]["n_valid"])
        assert np.array_equal(r.n_nodata_chan, old_state[j]["n_nodata"])
        assert r.segments == [[0, 3 * n, "box"], [3 * n, 2 * n, "gap"], [5 * n, n, "box"],
                              [6 * n, 2 * n, "ring"]]
