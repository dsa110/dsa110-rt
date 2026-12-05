"""Pulsar track tap with multi-cell owner kernels (gridkern PLAN.md K5).

* footprints from synthetic KB 1.5 / 1.75 owner CSRs (both folds, footprints
  straddling the fold line) vs an independent separable reference built from the
  exact (u, v) and the kernel, at centre / edge / corner / fractional pixels;
* the tap formula vs the engine's imaging convention (weighted half-plane, C2R,
  checkerboard) at every integer pixel;
* nearest: tables, phasors and GPU tables bit-identical to the pre-KB code;
* the per-pixel scale (noise-flattening map) against the CPU engine's own image;
* a KB PsrTap end to end on the CPU path vs a float64 reference;
* the loud set-up failure (``psrtrack.error`` in the mon payload);
* GPU: production-size KB tables (jittered production value cells) == the CPU tap,
  and the tap time per cycle against the 3 ms budget.
"""
from __future__ import annotations

import itertools
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dsart.x2.psr.filwriter import read_filterbank  # noqa: E402
from dsart.x2.psr.footprint import csr_footprints  # noqa: E402
from dsart.x2.psr.jobs import JobSnapshot, TrackJob  # noqa: E402
from dsart.x2.psr.tap import (DmTapGeom, FailedTap, PsrTap, TapConfig,  # noqa: E402
                              pixel_scale_map, tap_phasors, tap_rows)
from dsart.x2.search.csr import OwnerCsr, csr_from_value_cells  # noqa: E402
from dsart.x2.search.engine import EngineConfig, OwnerEngine  # noqa: E402
from dsart.x2.search.geometry import owner_plan_from_tiers  # noqa: E402
from dsart.x2.search.codec import RowFormat  # noqa: E402
from dsart.x2.search.ring import MemoryRing  # noqa: E402
from dsart.x2.search.synth import (Burst, SyntheticSky, make_dm_inputs,  # noqa: E402
                                   random_value_cells)

N = 32
V = 24
MJD0 = 61378.9
NATIVE_S = 32.768e-6
CELL = 1.0e-3
KERNELS = {"kb1.5": (1.5, 1.5, 2.35, 2.35), "kb1.75": (1.75, 1.75, 2.69, 3.06)}


# --------------------------------------------------------------------------- KB CSR builder
def _axis(x: float, W: float, beta: float):
    """Cells within W/2 of x and their normalised KB weights (PLAN K1-MAP)."""
    t = np.arange(int(np.floor(x - W / 2.0)) - 1, int(np.ceil(x + W / 2.0)) + 2)
    d = t - x
    keep = np.abs(d) < W / 2.0
    t, d = t[keep], d[keep]
    w = np.i0(beta * np.sqrt(np.clip(1.0 - (2.0 * d / W) ** 2, 0.0, None)))
    return t, w / w.sum()


def kb_csr(pos, n_grid: int, kern, fold: str = "col") -> OwnerCsr:
    """Synthetic KB owner CSR: ``pos`` per stream ``[V, 2]`` exact full-plane
    (row, col) of each value (DC at N/2; NaN = unused). Mirror fold as
    ``build_owner_csr``: a footprint cell on the fold's half (fold-axis coordinate
    <= N/2) is a direct entry, its mirror a conj entry when the mirror is on the
    half (self-mirror lines get both)."""
    wu, wv, bu, bv = kern
    Ng = int(n_grid)
    ents = []
    for s, P in enumerate(pos):
        for v, (r, c) in enumerate(np.asarray(P, np.float64)):
            if not np.isfinite(r):
                continue
            tr, wr = _axis(r, wv, bv)
            tc, wc = _axis(c, wu, bu)
            for a, b in itertools.product(range(tr.size), range(tc.size)):
                rr, cc, ww = int(tr[a]) % Ng, int(tc[b]) % Ng, wr[a] * wc[b]
                line = cc if fold == "col" else rr
                if line <= Ng // 2:
                    ents.append((rr, cc, s, v, 0, ww))
                mr, mc = (Ng - rr) % Ng, (Ng - cc) % Ng
                if (mc if fold == "col" else mr) <= Ng // 2:
                    ents.append((mr, mc, s, v, 1, ww))
    E = np.array(ents, dtype=np.float64)
    u, w = E[:, 0].astype(np.int64), E[:, 1].astype(np.int64)
    s, v, cj, wt = E[:, 2].astype(np.int64), E[:, 3].astype(np.int64), E[:, 4].astype(np.int64), E[:, 5]
    line, ps = (w, u) if fold == "col" else (u, w)
    order = np.lexsort((v, cj, s, ps, line))
    u, w, s, v, cj, wt, line, ps = (x[order] for x in (u, w, s, v, cj, wt, line, ps))
    key = line * Ng + ps
    starts = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1])
    return OwnerCsr(n_grid=Ng, n_stream=len(pos),
                    n_values=np.array([len(P) for P in pos], np.int32),
                    cell_u=u[starts].astype(np.int32), cell_w=w[starts].astype(np.int32),
                    cell_ptr=np.concatenate([starts, [key.size]]).astype(np.int32),
                    ent_stream=s.astype(np.int32), ent_value=v.astype(np.int32),
                    ent_conj=cj.astype(np.int8), pattern_id="kbtest", fold=fold,
                    ent_weight=wt.astype(np.float32), owner_id="kbtest-owner")


def ref_phasor(pos, kern, yx, n_grid: int) -> np.ndarray:
    """Independent float64 ``P [S, V, J]`` from the exact positions and the kernel:
    ``A_row(y') A_col(x')`` (separable), 0 for unused values."""
    wu, wv, bu, bv = kern
    Ng = int(n_grid)
    yx = np.asarray(yx, np.float64)
    yp, xp = yx[:, 0] - Ng / 2.0, yx[:, 1] - Ng / 2.0
    S = len(pos)
    out = np.zeros((S, len(pos[0]), yx.shape[0]), np.complex128)
    for s, P in enumerate(pos):
        for v, (r, c) in enumerate(np.asarray(P, np.float64)):
            if not np.isfinite(r):
                continue
            tr, wr = _axis(r, wv, bv)
            tc, wc = _axis(c, wu, bu)
            ar = (wr[:, None] * np.exp(2j * np.pi * np.outer(tr - Ng // 2, yp) / Ng)).sum(0)
            ac = (wc[:, None] * np.exp(2j * np.pi * np.outer(tc - Ng // 2, xp) / Ng)).sum(0)
            out[s, v] = ar * ac
    return out


def random_positions(S, Vn, n_grid, *, radius, seed, n_unused=2, straddle=True):
    rng = np.random.default_rng(seed)
    h = n_grid // 2
    pos = []
    for s in range(S):
        P = h + rng.uniform(-radius, radius, size=(Vn, 2))
        if straddle:                      # footprints across both fold lines (u = 0, v = 0)
            P[0] = (h + rng.uniform(-0.6, 0.6), h + rng.uniform(-6, 6))
            P[1] = (h + rng.uniform(-6, 6), h + rng.uniform(-0.6, 0.6))
            P[2] = (h + rng.uniform(-0.4, 0.4), h + rng.uniform(-0.4, 0.4))
        P[Vn - n_unused:] = np.nan
        pos.append(P)
    return pos


def _st(csr, *, Vn, scale=1.0, mask_scaled=None, c_v=None, w_v=None):
    S = csr.n_stream
    cv = np.ones((S, Vn), np.float32) if c_v is None else c_v
    inp = SimpleNamespace(csr=csr, c_v=cv, weights=lambda: (np.ones((S, Vn), np.float32)
                                                            if w_v is None else w_v))
    return SimpleNamespace(inp=inp, image_scale=scale, mask_scaled=mask_scaled)


def weighted_image(csr, val: np.ndarray) -> np.ndarray:
    """The engine's image of decoded values ``val [S, V]`` (scale 1, |mask| 1): K1
    ``0.5 * sum_e ent_weight * (val | conj val)`` per half-plane cell times the
    checkerboard, the C2R (numpy irfft2 on the fold axis), the mask's checkerboard."""
    Ng = csr.n_grid
    ne = np.diff(csr.cell_ptr.astype(np.int64))
    cell = np.repeat(np.arange(csr.n_active), ne)
    x = val[csr.ent_stream, csr.ent_value]
    x = np.where(csr.ent_conj.astype(bool), np.conj(x), x)
    if csr.ent_weight is not None:
        x = x * csr.ent_weight.astype(np.float64)
    uv = np.zeros(csr.n_active, np.complex128)
    np.add.at(uv, cell, 0.5 * x)
    uv *= csr.sign
    if csr.fold == "col":
        H = np.zeros((Ng, Ng // 2 + 1), np.complex128)
        H[csr.cell_u, csr.cell_w] = uv
        img = np.fft.irfft2(H, s=(Ng, Ng))
    else:
        H = np.zeros((Ng // 2 + 1, Ng), np.complex128)
        H[csr.cell_u, csr.cell_w] = uv
        img = np.fft.irfft2(H, s=(Ng, Ng), axes=(1, 0))
    yy, xx = np.meshgrid(np.arange(Ng), np.arange(Ng), indexing="ij")
    return img * np.where((yy + xx) % 2 == 1, -1.0, 1.0)


def tap_values(geom: DmTapGeom, val: np.ndarray, yx) -> np.ndarray:
    """``sum_v Re(val_v q-phasor)`` per stream at pixels yx: ``[S, J]`` (float64 math
    on the float32 q, as the tap kernels do in fp32)."""
    U, W, amp = geom.tensors("cpu")
    q = tap_phasors(U, W, amp, torch.from_numpy(np.asarray(yx, np.float64)), geom.n_grid,
                    jscale=geom.ratio_at(yx)).numpy().astype(np.float64)    # [S, J, V, 2]
    return (np.einsum("sv,sjv->sj", val.real, q[..., 0])
            + np.einsum("sv,sjv->sj", val.imag, q[..., 1]))


PIXELS = [(N / 2, N / 2), (N / 2, 3.4), (N - 3.6, N / 2), (3.3, N - 3.7), (2.0, 2.0),
          (11.37, 20.81), (16.5, 15.25)]


# --------------------------------------------------------------------------- footprints
@pytest.mark.parametrize("fold", ["col", "row"])
def test_nearest_footprints_are_the_value_cells_with_unit_weight(fold):
    cells = random_value_cells(64, V, N, radius=8, seed=3, n_unused=2)
    # values on both self-mirror lines and the DC cell
    cells[0][0] = (N // 2) * N + 5
    cells[1][0] = 7 * N + N // 2
    cells[2][0] = (N // 2) * N + N // 2
    csr = csr_from_value_cells(cells, n_grid=N, fold=fold)
    fp = csr_footprints(csr, V)
    assert fp.n_slots == 1 and fp.unit_single
    for s in range(64):
        ce = np.asarray(cells[s])
        use = ce >= 0
        assert np.array_equal(fp.has[s], use)
        assert np.array_equal(fp.U[s, use, 0], ce[use] // N - N // 2)
        assert np.array_equal(fp.W[s, use, 0], ce[use] % N - N // 2)
        assert np.all(fp.a[s, use, 0] == 1.0) and np.all(fp.a[s, ~use] == 0.0)


@pytest.mark.parametrize("fold", ["col", "row"])
@pytest.mark.parametrize("kname", sorted(KERNELS))
def test_kb_footprints_are_separable_and_sum_to_one(kname, fold):
    kern = KERNELS[kname]
    pos = random_positions(8, V, N, radius=9, seed=11)
    csr = kb_csr(pos, N, kern, fold=fold)
    fp = csr_footprints(csr, V)
    assert fp.n_slots <= 4 and fp.n_slots >= 3          # <= 2 x 2 cells for W < 2
    used = fp.has
    np.testing.assert_allclose(fp.a.sum(-1)[used], 1.0, rtol=1e-6)
    assert np.all(fp.a.sum(-1)[~used] == 0)
    # every value's cells are within W/2 of its exact position, per axis
    for s, P in enumerate(pos):
        for v in np.nonzero(used[s])[0]:
            m = fp.a[s, v] > 0
            assert np.all(np.abs(fp.U[s, v, m] + N // 2 - P[v, 0]) < kern[1] / 2)
            assert np.all(np.abs(fp.W[s, v, m] + N // 2 - P[v, 1]) < kern[0] / 2)


@pytest.mark.parametrize("fold", ["col", "row"])
@pytest.mark.parametrize("kname", sorted(KERNELS))
def test_kb_tap_phasors_match_separable_reference(kname, fold):
    """q from the CSR entries == the kernel's separable phasor at the exact (u, v),
    at centre / edge / corner / fractional pixels (footprints straddle the folds)."""
    kern = KERNELS[kname]
    pos = random_positions(8, V, N, radius=9, seed=21)
    csr = kb_csr(pos, N, kern, fold=fold)
    geom = DmTapGeom.build(_st(csr, Vn=V))
    assert geom.n_slots > 1 and geom.ratio is None
    U, W, amp = geom.tensors("cpu")
    q = tap_phasors(U, W, amp, torch.tensor(PIXELS, dtype=torch.float64), N).numpy()
    P = ref_phasor(pos, kern, PIXELS, N) / N ** 2                    # [S, V, J]
    np.testing.assert_allclose(q[..., 0], np.transpose(P.real, (0, 2, 1)), atol=2e-9, rtol=3e-6)
    np.testing.assert_allclose(q[..., 1], -np.transpose(P.imag, (0, 2, 1)), atol=2e-9, rtol=3e-6)


@pytest.mark.parametrize("fold", ["col", "row"])
@pytest.mark.parametrize("kname", ["nearest"] + sorted(KERNELS))
def test_tap_equals_engine_imaging_convention_at_every_pixel(kname, fold):
    """The tap formula reproduces the weighted half-plane + C2R image (the engine's
    convention, including the self-mirror lines' real part) at all N^2 pixels."""
    rng = np.random.default_rng(7)
    pos = random_positions(6, V, N, radius=10, seed=31)
    if kname == "nearest":
        cells = [np.where(np.isfinite(P[:, 0]), np.rint(P[:, 0]) * N + np.rint(P[:, 1]), -1)
                 .astype(np.int64) for P in pos]
        csr = csr_from_value_cells(cells, n_grid=N, fold=fold)
    else:
        csr = kb_csr(pos, N, KERNELS[kname], fold=fold)
    val = rng.normal(size=(6, V)) + 1j * rng.normal(size=(6, V))
    img = weighted_image(csr, val)
    geom = DmTapGeom.build(_st(csr, Vn=V))
    yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    yx = np.stack([yy.ravel(), xx.ravel()], axis=1).astype(np.float64)
    tv = tap_values(geom, val, yx).sum(0).reshape(N, N)
    np.testing.assert_allclose(tv, img, atol=2e-6 * np.abs(img).max())


# --------------------------------------------------------------------------- nearest identity
def _legacy_build(st):
    """The pre-KB DmTapGeom.build (cab5504), verbatim numerics."""
    inp = st.inp
    csr = inp.csr
    Ng = int(csr.n_grid)
    S = int(csr.n_stream)
    Vn = int(np.asarray(inp.c_v).shape[1])
    ne = np.diff(np.asarray(csr.cell_ptr, dtype=np.int64))
    cell = np.repeat(np.arange(csr.n_active), ne)
    u = np.asarray(csr.cell_u, np.int64)[cell]
    w = np.asarray(csr.cell_w, np.int64)[cell]
    cj = np.asarray(csr.ent_conj).astype(bool)
    u = np.where(cj, (Ng - u) % Ng, u)
    w = np.where(cj, (Ng - w) % Ng, w)
    s = np.asarray(csr.ent_stream, np.int64)
    v = np.asarray(csr.ent_value, np.int64)
    U = np.zeros((S, Vn))
    W = np.zeros((S, Vn))
    has = np.zeros((S, Vn), dtype=bool)
    U[s, v] = u - Ng // 2
    W[s, v] = w - Ng // 2
    has[s, v] = True
    cw = np.asarray(inp.c_v, np.float64) * np.asarray(inp.weights(), np.float64)
    scale = float(st.image_scale)
    amp = np.where(has, cw * (scale / float(Ng * Ng)), 0.0)
    return U, W, amp


def _setup(bursts=(), *, seed=5, n_sub=4, fine=(50.0, 52.0, 54.0, 56.0), csr=None):
    fa = np.asarray(fine, dtype=np.float64)
    plan = owner_plan_from_tiers([dict(name="A", t_native=16, coarse=np.array([53.0]), fine=fa,
                                       f2c=np.zeros(fa.size, int))],
                                 half=0, n_sub=n_sub, csf=2, n_halves=1)
    spec = plan.dms[0]
    fmt = RowFormat("frame2", n_values=V, n_heavy=2, bits=4)
    cells = random_value_cells(spec.n_stream, V, N, radius=6, seed=seed, n_unused=2)
    inp = make_dm_inputs(cells, n_grid=N, fmt=fmt, step_main=0.3534, step_heavy=0.1)
    if csr is not None:
        import dataclasses
        inp = dataclasses.replace(inp, csr=csr(cells))
    ring = MemoryRing({0: fmt}, spec.n_stream, t_buf=4096)
    sky = SyntheticSky(plan=plan, cells={0: cells}, formats={0: fmt}, n_grid=N,
                       bursts=list(bursts), seed=seed)
    cfg = EngineConfig(n_grid=N, widths=(1, 2, 4, 8), families=("b",), layer2_n_burnin=0,
                       fft_mode="pruned", n_tap_pixels=64)
    eng = OwnerEngine(plan, {0: inp}, ring, cfg)
    return plan, ring, sky, eng, cells


def test_nearest_tables_and_phasors_bit_identical_to_pre_kb():
    plan, ring, sky, eng, cells = _setup()
    st = eng.states[0]
    U0, W0, a0 = _legacy_build(st)
    g = DmTapGeom.build(st)
    assert g.n_slots == 1 and g.ratio is None and g.image_scale == float(st.image_scale)
    assert np.array_equal(g.U, U0) and np.array_equal(g.W, W0) and np.array_equal(g.amp, a0)
    assert g.U.dtype == U0.dtype and g.amp.dtype == a0.dtype
    yx = torch.tensor([[5.0, 20.0], [17.3, 9.8], [16.0, 16.0]], dtype=torch.float64)
    q_new = tap_phasors(*g.tensors("cpu"), yx, N, jscale=g.ratio_at(yx.numpy()))
    q_old = tap_phasors(*(torch.as_tensor(a, dtype=torch.float64) for a in (U0, W0, a0)), yx, N)
    assert torch.equal(q_new, q_old)
    assert g.ratio_at(yx.numpy()) is None


# --------------------------------------------------------------------------- per-pixel scale
class _Src:
    def __init__(self, jobs):
        self.jobs = {j.job_id: j for j in jobs}
        self.seq = 1

    def __call__(self):
        return JobSnapshot(dict(self.jobs), self.seq, 0.0)


def _clock(n, latch_n=None):
    return MJD0 + float(n) * NATIVE_S / 86400.0


def _job(jid, row, col, *, prio=1.0, d=0, mjd_start=MJD0 - 1.0, mjd_stop=MJD0 + 1.0, track_t=None,
         n_grid=N):
    l, m = CELL * (col - n_grid // 2), CELL * (row - n_grid // 2)
    tt = (MJD0 + np.arange(-10.0, 600.0, 5.0) / 86400.0) if track_t is None else track_t
    return TrackJob.from_dict(dict(
        schema=1, job_id=jid, psr="J" + jid, dm=53.0, coarse_d=d, fine_global=1,
        priority=prio, mjd_start=mjd_start, mjd_stop=mjd_stop,
        track=[[t, l, m] for t in tt], created_unix=0.0))


def _tap(eng, tmp_path, src, **kw):
    kw.setdefault("budget_ms", 1e6)
    puts = {}
    tap = PsrTap(eng, cfg=TapConfig(out_dir=str(tmp_path), **kw), sid=13, g=1, host="n13",
                 cell_rad=CELL, mjd_of_native=_clock, jobs=src,
                 publish=lambda k, v: puts.__setitem__(k, v))
    eng.psr_tap = tap
    return tap, puts


def _beam(tmp_path, jid):
    hdr, data = read_filterbank(tmp_path / jid / "beam.fil")
    meta = json.loads((tmp_path / jid / "beam.json").read_text())
    return hdr, data, meta


def _noise_map(n_grid):
    yy, xx = np.meshgrid(np.arange(n_grid), np.arange(n_grid), indexing="ij")
    return 1.0 + 0.3 * np.cos(2 * np.pi * (yy - n_grid / 2) / n_grid) \
        * np.cos(2 * np.pi * (xx - n_grid / 2) / (1.3 * n_grid)) + 0.05 * (xx - n_grid / 2) / n_grid


def test_pixel_scale_map_forms():
    mask = np.ones((N, N))
    mask[:3] = mask[-3:] = mask[:, :3] = mask[:, -3:] = 0
    mask[N // 2, N // 2] = 0
    yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    mask = mask * np.where((yy + xx) % 2, -1.0, 1.0)
    sc = 0.0123456789
    st = SimpleNamespace(image_scale=sc, mask_scaled=(mask * sc).astype(np.float32))
    assert pixel_scale_map(st, N) == (sc, None)                      # uniform: today
    f = _noise_map(N)
    st.mask_scaled = (mask * sc * f).astype(np.float32)
    ref, r = pixel_scale_map(st, N)
    assert ref == sc and r.shape == (N, N)
    act = mask != 0
    np.testing.assert_allclose(r[act], f[act], rtol=1e-6)
    assert np.all(np.isfinite(r)) and abs(r[N // 2, N // 2] - f[N // 2, N // 2]) < 0.02
    st.mask_scaled = st.mask_scaled.reshape(-1)                      # flat form
    assert np.array_equal(pixel_scale_map(st, N)[1], r)
    st2 = SimpleNamespace(image_scale=sc * f, mask_scaled=None)      # per-pixel image_scale
    ref2, r2 = pixel_scale_map(st2, N)
    np.testing.assert_allclose(ref2 * r2, sc * f, rtol=1e-12)
    g = DmTapGeom(U=np.zeros((1, 1)), W=np.zeros((1, 1)), amp=np.zeros((1, 1)), n_grid=N,
                  image_scale=sc, ratio=r)
    assert np.array_equal(g.ratio_at(np.array([[7.0, 9.0], [20.0, 11.0]])), r[[7, 20], [9, 11]])
    mid = g.ratio_at(np.array([[7.5, 9.25]]))[0]
    assert min(r[7:9, 9:11].ravel()) <= mid <= max(r[7:9, 9:11].ravel())


def test_noise_map_tap_sum_reproduces_engine_image(tmp_path):
    """A non-uniform per-pixel scale (the K4 noise-flattening map in mask_scaled): the
    tap's sum at the stage-2 shifts == the CPU engine's image at integer pixels."""
    pix = [(5, 20), (17, 9), (12, 23)]
    plan, ring, sky, eng, cells = _setup([Burst(d=0, f=1, t=2 * 384 + 100, l=5, m=20, amp=2.0)])
    st = eng.states[0]
    f = _noise_map(N)
    st.mask_scaled = (eng.mask * st.image_scale * f).astype(np.float32)
    src = _Src([_job(f"n{i}", r, c, prio=10 - i) for i, (r, c) in enumerate(pix)])
    tap, puts = _tap(eng, tmp_path, src)
    assert tap.geom[0].ratio is not None
    spec = st.spec
    sky.fill(ring, spec, 0, 3 * spec.hop + spec.max_neg)
    for k in range(3):
        eng.process_cycle(k)
    tap.stop()
    t0, t1 = spec.cycle_rows(2)
    t = np.arange(t0, t1)
    for i, (row, col) in enumerate(pix):
        _h, fil, meta = _beam(tmp_path, f"n{i}")
        assert meta["pix_scale_ratio"][0] == pytest.approx(f[row, col], rel=1e-6)
        assert meta["owner_kernel"] == "nearest" and meta["n_slots"] == 1
        for fd in range(spec.n_fdm):
            idx = t[:, None] - spec.shifts[fd][None, :] - meta["row_first"]
            pred = fil[idx, np.arange(spec.n_stream)[None, :]].astype(np.float64).sum(axis=1)
            img = st.image[np.mod(t, st.R_img), fd, row * N + col].astype(np.float64)
            np.testing.assert_allclose(pred, img, rtol=2e-3, atol=3e-3 * f[row, col])


# --------------------------------------------------------------------------- KB end to end
def _jitter_pos(cells, seed):
    rng = np.random.default_rng(seed)
    pos = []
    for ce in cells:
        ce = np.asarray(ce)
        P = np.stack([ce // N, ce % N], axis=1).astype(np.float64)
        P += rng.uniform(-0.5, 0.5, size=P.shape)
        P[ce < 0] = np.nan
        pos.append(P)
    return pos


@pytest.mark.parametrize("kname", sorted(KERNELS))
def test_kb_psrtap_cpu_rows_match_float64_reference(tmp_path, kname):
    """A KB owner CSR in the engine (CPU path): every stream's tap series at a
    fractional pixel == the float64 sum of the exact decoded values times the kernel's
    separable phasor at their exact (u, v); the status / beam.json carry the kernel."""
    kern = KERNELS[kname]
    holder = {}

    def mk(cells):
        holder["pos"] = _jitter_pos(cells, 99)
        return kb_csr(holder["pos"], N, kern, fold="col")

    plan, ring, sky, eng, cells = _setup(csr=mk)
    pos = holder["pos"]
    spec = plan.dms[0]
    r, c = 12.37, 19.81
    src = _Src([_job("kb", r, c)])
    tap, puts = _tap(eng, tmp_path, src)
    assert tap.n_slots > 1 and tap.status()["n_slots"] == tap.n_slots
    assert tap.status()["error"] == "" and tap.owner_kernel.startswith("kb?")
    sky.fill(ring, spec, 0, 3 * spec.hop + spec.max_neg)
    for k in range(3):
        eng.process_cycle(k)
    tap.stop()
    _h, fil, meta = _beam(tmp_path, "kb")
    assert meta["n_slots"] == tap.n_slots and meta["owner_id"] == "kbtest-owner"
    dec = sky.decoded_block(0, 0, 3 * spec.hop, spec.n_stream, V)
    P = ref_phasor(pos, kern, [(r, c)], N)[:, :, 0]                   # [S, V]
    # a weighted CSR gives the engine a per-pixel noise-flattening scale (K4-MAP:
    # mask_scaled = mask * pix); the tap uses it at the job pixel (bilinear), and
    # test_kb_tap_sum_reproduces_engine_image pins that against the engine image
    from dsart.x2.psr.tap import DmTapGeom
    g = DmTapGeom.build(eng.states[0])
    rat = g.ratio_at(np.array([[r, c]]))
    scale = g.image_scale * (1.0 if rat is None else float(rat[0]))
    for s in (0, 9, 31, 63):
        ref = (dec[s] * P[s][None, :]).real.sum(axis=1) * scale / N ** 2
        np.testing.assert_allclose(fil[:, s], ref, rtol=1e-4, atol=2e-5 * np.abs(ref).max())


def _k1_applies_entry_weights() -> bool:
    import inspect

    from dsart.x2.search import combine
    return "ent_weight" in inspect.getsource(combine.k1_twin)


@pytest.mark.skipif(not _k1_applies_entry_weights(),
                    reason="K1 twin does not apply OwnerCsr.ent_weight yet (K2/K3 item)")
@pytest.mark.parametrize("kname", sorted(KERNELS))
def test_kb_tap_sum_reproduces_engine_image(tmp_path, kname):
    """Integration (activates once K1 applies ent_weight): with a KB CSR the tap's
    stage-2 sum == the CPU engine's image at integer pixels."""
    kern = KERNELS[kname]
    pix = [(5, 20), (17, 9), (12, 23)]
    plan, ring, sky, eng, cells = _setup(csr=lambda ce: kb_csr(_jitter_pos(ce, 5), N, kern))
    src = _Src([_job(f"e{i}", r, c, prio=10 - i) for i, (r, c) in enumerate(pix)])
    tap, _ = _tap(eng, tmp_path, src)
    st = eng.states[0]
    spec = st.spec
    sky.fill(ring, spec, 0, 3 * spec.hop + spec.max_neg)
    for k in range(3):
        eng.process_cycle(k)
    tap.stop()
    t0, t1 = spec.cycle_rows(2)
    t = np.arange(t0, t1)
    for i, (row, col) in enumerate(pix):
        _h, fil, meta = _beam(tmp_path, f"e{i}")
        for fd in range(spec.n_fdm):
            idx = t[:, None] - spec.shifts[fd][None, :] - meta["row_first"]
            pred = fil[idx, np.arange(spec.n_stream)[None, :]].astype(np.float64).sum(axis=1)
            img = st.image[np.mod(t, st.R_img), fd, row * N + col].astype(np.float64)
            np.testing.assert_allclose(pred, img, rtol=2e-3, atol=3e-3)


# --------------------------------------------------------------------------- loud failure
def test_failed_setup_is_loud_in_the_mon_payload(caplog):
    from dsart.x2.search import service as S

    plan, ring, sky, eng, cells = _setup()
    eng.states[0].inp = SimpleNamespace(csr=None, c_v=None)          # broken tables
    svc = S.OwnerService(eng, search_node_id=13, gpu_half=1, c1_pool=None, emit=None,
                         cutout=None, geom=None, max_lag_cycles=8)
    a = SimpleNamespace(psrtrack_poll_s=5.0, psrtrack_dir="/nonexistent", psrtrack_budget_ms=3.0,
                        psrtrack_max_jobs=8, psrtrack_budget_lag_ms=600.0,
                        psrtrack_resume_lag_ms=400.0, opoint="2x-test")
    clock = SimpleNamespace(mjd_of_native=_clock)
    with caplog.at_level("ERROR"):
        tap, link = S.start_psr_tap(svc, a, node="n13", geom={"cell_l_rad": CELL}, clock=clock)
    assert isinstance(tap, FailedTap) and link is None and eng.psr_tap is tap
    assert "set-up failed" in tap.status()["error"] and tap.status()["enabled"] is False
    assert any("FAILED" in r.getMessage() for r in caplog.records)
    tap.on_cycle(eng, 0)                                             # a no-op, never raises
    ps = S.mon_payloads(svc, opoint="2x-test")["/mon/search_rt/13/compute/1"]["psrtrack"]
    assert ps["enabled"] is False and "set-up failed" in ps["error"]


def test_dm_table_failure_fails_its_jobs_loudly(tmp_path):
    plan, ring, sky, eng, cells = _setup()
    good = DmTapGeom.build(eng.states[0])
    # a second, broken DM state beside the good one
    bad = SimpleNamespace(inp=SimpleNamespace(csr=None, c_v=None), spec=eng.states[0].spec)
    eng.states[7] = bad
    tap, puts = _tap(eng, tmp_path, _Src([_job("b7", 5, 20, d=7)]))
    st = tap.status()
    assert "DM 7 tap tables" in st["error"] and 7 not in tap.geom and 0 in tap.geom
    assert np.array_equal(tap.geom[0].amp, good.amp)
    del eng.states[7]


# --------------------------------------------------------------------------- GPU
def _gpu(fn):
    fn = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")(fn)
    return pytest.mark.x2_gpu(fn)


@_gpu
def test_gpu_tap_kb_production_size_equals_cpu_and_fits_budget():
    """Production-size tables (the op-point's value map from the fixture antenna
    positions; KB footprints from its cells jittered by U(-0.5, 0.5)), on a random
    device code ring: the GPU tap (``psr_qm`` + ``psr_tap``) == the torch tap on the
    CPU for nearest / KB 1.5 / KB 1.75 at 1 / 3 / 8 jobs; prints the GPU ms per call
    and asserts the 3 ms budget."""
    import os
    from pathlib import Path

    from dsart.grid.baseline_grid import build_value_map_for_opoint
    from dsart.grid.sparsity_pattern import core_baseline_mask_from_station_numbers
    from dsart.x2.opoint import opoint_from_id
    from dsart.x2.plan import build_tiered_plan_for_opoint
    from dsart.x2.psr.tap import gpu_tap
    from dsart.x2.search.geometry import owner_plan_from_tiered
    from dsart.x2.search.valuemap import dm_inputs_from_value_map

    fid = os.environ.get("DSART_PSRTAP_OPOINT", "2x-gridded-ns4-cint4")
    fix = Path(__file__).resolve().parents[1] / "fixtures" / "x2" / "dsa110_antpos.npz"
    z = np.load(fix)
    op = opoint_from_id(fid)
    vm = build_value_map_for_opoint(op, z["antpos_e"], z["antpos_n"],
                                    is_core_baseline_mask=core_baseline_mask_from_station_numbers(
                                        z["station"]), dec_deg=16.27)
    inp = dm_inputs_from_value_map(vm, s_main=0.3534, s_heavy=0.0547, bits_main=op.bits_main)
    plan = build_tiered_plan_for_opoint(op)
    oplan = owner_plan_from_tiered(plan, half=0)
    spec = oplan.dms[0]
    Ng = int(vm.n_grid)
    S, Vn = inp.c_v.shape
    rng = np.random.default_rng(1)
    pos = []
    for sv in vm.streams:
        P = np.stack([np.asarray(sv.cell_row, np.float64), np.asarray(sv.cell_col, np.float64)], 1)
        P = P + rng.uniform(-0.5, 0.5, size=P.shape)
        P = np.vstack([P, np.full((Vn - P.shape[0], 2), np.nan)])
        pos.append(P)
    dev = torch.device("cuda:0")
    R = spec.hop + 600
    codes = torch.randint(-8, 8, (S, Vn, R, 2), dtype=torch.int8, device=dev)
    codes_cpu = codes.cpu()
    scale = 1.0 / 300.0
    geoms = {"nearest": DmTapGeom.build(_st(inp.csr, Vn=Vn, scale=scale, c_v=inp.c_v, w_v=inp.weights()))}
    for kname, kern in KERNELS.items():
        csr = kb_csr(pos, Ng, kern, fold="col")
        geoms[kname] = DmTapGeom.build(_st(csr, Vn=Vn, scale=scale, c_v=inp.c_v, w_v=inp.weights()))
        assert geoms[kname].n_slots == 4
    yx_all = np.array([(100, 150), (148.3, 91.7), (60, 200), (200.5, 60.25), (128.0, 128.0),
                       (130.4, 120.7), (175.5, 140.1), (110.8, 99.3)], np.float64)
    t0, n = 1550739 * spec.hop, int(spec.hop)
    report = {}
    for kname, geom in geoms.items():
        geom.gpu_tables(dev)
        for nj in (1, 3, 8):
            yx = yx_all[:nj]
            out = gpu_tap(codes, geom, yx, t0, n)
            torch.cuda.synchronize()
            q = tap_phasors(*geom.tensors("cpu"), torch.from_numpy(yx), Ng)
            ref = tap_rows(codes_cpu, q, t0, n).numpy()
            np.testing.assert_allclose(out.cpu().numpy(), ref, rtol=1e-4,
                                       atol=1e-4 * float(np.abs(ref).max()))
            ms = []
            for _ in range(15):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                gpu_tap(codes, geom, yx, t0, n)
                e1.record()
                e1.synchronize()
                ms.append(float(e0.elapsed_time(e1)))
            report[(kname, nj)] = round(float(np.median(ms[3:])), 3)
    print(f"\npsrtap GPU ms per call (S={S}, V={Vn}, hop={n}): "
          + ", ".join(f"{k}/{j}j {v}" for (k, j), v in report.items()), flush=True)
    assert max(report.values()) < 3.0


@pytest.mark.parametrize("kname", ["nearest"] + sorted(KERNELS))
def test_tap_phasors_equal_beam_ref_reference_beam(kname):
    """The tap's per-value phasors == beam_ref's reference-beam phasors (the value map
    with the CSR's footprints) at centre / edge / corner / fractional pixels."""
    from dsart.x2.psr import beam_ref as B

    pos = random_positions(8, V, N, radius=9, seed=41)
    cells = [np.where(np.isfinite(P[:, 0]), np.rint(P[:, 0]) * N + np.rint(P[:, 1]), -1)
             .astype(np.int64) for P in pos]
    csr = (csr_from_value_cells(cells, n_grid=N, fold="col") if kname == "nearest"
           else kb_csr(pos, N, KERNELS[kname], fold="col"))
    streams = tuple(B.VMStream(cell_row=np.where(c >= 0, c // N, -1),
                               cell_col=np.where(c >= 0, c % N, -1),
                               n_contrib=np.ones(V, np.int64), n_heavy=2) for c in cells)
    vm = B.VMLite(n_grid=N, cell_lambda=1.0, normalise=False, heavy_threshold=None,
                  pattern_id=1, n_sub=4, streams=streams)
    vmf = B.with_footprints(vm, csr)
    geom = DmTapGeom.build(_st(csr, Vn=V))
    U, W, amp = geom.tensors("cpu")
    q = tap_phasors(U, W, amp, torch.tensor(PIXELS, dtype=torch.float64), N).numpy() * N ** 2
    h = N // 2
    for s in range(8):
        fp = B.stream_footprint(vmf, s)
        for j, (r, c) in enumerate(PIXELS):
            ph = B._fp_phasor(fp, r - h, c - h, N)                     # [V]
            np.testing.assert_allclose(q[s, j, :, 0], ph.real, atol=3e-6)
            np.testing.assert_allclose(q[s, j, :, 1], -ph.imag, atol=3e-6)


@_gpu
def test_gpu_psrtap_kb_tables_in_the_engine_cycle(tmp_path):
    """The production-size GPU engine (staged K1, fused FFT, reg K3b) running cycles with
    a PsrTap whose tier-A tables are KB 1.75 (jittered production cells): the tap runs in
    the cycle (``gpu_backend.psr_tap`` -> ``psr_qm``), beam.fil rows == the CPU tap of the
    device code ring with the same KB tables, the per-cycle tap cost is within the 3 ms
    budget, and beam.json / status carry n_slots = 4."""
    import os
    import time as _time
    from pathlib import Path

    from dsart.grid.baseline_grid import build_value_map_for_opoint
    from dsart.grid.sparsity_pattern import core_baseline_mask_from_station_numbers
    from dsart.x2.opoint import opoint_from_id
    from dsart.x2.plan import build_tiered_plan_for_opoint
    from dsart.x2.search.geometry import owner_plan_from_tiered
    from dsart.x2.search.service import PrimeRing
    from dsart.x2.search.valuemap import dm_inputs_from_value_map

    fid = os.environ.get("DSART_PSRTAP_OPOINT", "2x-gridded-ns4-cint4")
    fix = Path(__file__).resolve().parents[1] / "fixtures" / "x2" / "dsa110_antpos.npz"
    z = np.load(fix)
    op = opoint_from_id(fid)
    vm = build_value_map_for_opoint(op, z["antpos_e"], z["antpos_n"],
                                    is_core_baseline_mask=core_baseline_mask_from_station_numbers(
                                        z["station"]), dec_deg=16.27)
    inp = dm_inputs_from_value_map(vm, s_main=0.3534, s_heavy=0.0547, bits_main=op.bits_main)
    plan = build_tiered_plan_for_opoint(op)
    oplan = owner_plan_from_tiered(plan, half=0)
    inputs = {s.d: inp for s in oplan.dms}
    ring = PrimeRing(oplan, {d: inputs[d].fmt for d in inputs})
    cfg = EngineConfig(backend="gpu", fft_mode="fused", families=("b3x",), k3b_impl="reg",
                       k1_impl="staged", wait_timeout_s=10.0)
    eng = OwnerEngine(oplan, inputs, ring, cfg)
    Ng = cfg.n_grid
    dA = oplan.dms[0].d
    st = eng.states[dA]
    spec = st.spec
    x = eng._gpu.dm[dA]
    S_, Vn = inp.c_v.shape
    rng = np.random.default_rng(3)
    pos = []
    for sv in vm.streams:
        P = np.stack([np.asarray(sv.cell_row, np.float64), np.asarray(sv.cell_col, np.float64)], 1)
        P = P + rng.uniform(-0.5, 0.5, size=P.shape)
        pos.append(np.vstack([P, np.full((Vn - P.shape[0], 2), np.nan)]))
    csr_kb = kb_csr(pos, Ng, KERNELS["kb1.75"], fold="col")
    st_kb = SimpleNamespace(inp=SimpleNamespace(csr=csr_kb, c_v=inp.c_v, weights=inp.weights),
                            image_scale=st.image_scale, mask_scaled=st.mask_scaled)
    geom_kb = DmTapGeom.build(st_kb)
    assert geom_kb.n_slots == 4 and geom_kb.ratio is None

    def cycle(k):
        a = _time.perf_counter()
        eng.process_cycle(k)
        eng._gpu.pop_gpu_ms()
        return 1e3 * (_time.perf_counter() - a)

    k = 1550739 - 4
    for _ in range(4):
        cycle(k)
        k += 1
    pos_j = [(100, 150), (148.3, 91.7), (60, 200), (200.5, 60.25), (130.4, 120.7),
             (175.5, 140.1), (110.8, 99.3), (128.0, 128.0)]
    mjd_c = _clock(k * 6144)
    jobs = [_job(f"k{i}", r, c, prio=100 - i, d=dA, n_grid=Ng, mjd_start=mjd_c - 1.0,
                 mjd_stop=mjd_c + 1.0, track_t=mjd_c + np.arange(-10.0, 3600.0, 5.0) / 86400.0)
            for i, (r, c) in enumerate(pos_j)]
    tap = PsrTap(eng, cfg=TapConfig(out_dir=str(tmp_path), budget_ms=3.0), sid=1, g=0, host="n01",
                 cell_rad=CELL, mjd_of_native=_clock, jobs=_Src(jobs), publish=lambda kk, v: None,
                 owner_kernel="kb1.75x1.75b2.69,3.06")
    tap.geom[dA] = geom_kb
    geom_kb.gpu_tables(eng._gpu.dev)
    tap.n_slots = 4
    tap.start()
    eng.psr_tap = tap
    q_cpu = tap_phasors(*geom_kb.tensors("cpu"), torch.tensor(pos_j, dtype=torch.float64), Ng)
    k_first = k
    host_ms, gpu_ms, ref_rows = [], [], {}
    for i in range(12):
        cycle(k)
        host_ms.append(tap.last_host_ms)
        gpu_ms.append(tap.last_gpu_ms)
        if i < 3:
            torch.cuda.synchronize()
            t0, t1 = spec.cycle_rows(k)
            ref_rows[k] = tap_rows(x.codes.cpu(), q_cpu, t0, t1 - t0).numpy()
        k += 1
    torch.cuda.synchronize()
    st_pub = tap.status()
    eng.psr_tap = None
    tap.stop()
    print(f"\npsrtap KB1.75 in-cycle, 8 jobs (S={S_}, V={Vn}, hop={spec.hop}): host ms "
          f"{np.round(host_ms[1:], 3).tolist()} gpu ms {np.round(gpu_ms[1:], 3).tolist()}", flush=True)
    assert st_pub["n_slots"] == 4 and st_pub["owner_kernel"] == "kb1.75x1.75b2.69,3.06"
    for j, job in enumerate(jobs):
        _h, fil, meta = _beam(tmp_path, job.job_id)
        assert meta["row_first"] == spec.cycle_rows(k_first)[0] and meta["n_slots"] == 4
        assert meta["owner_kernel"] == "kb1.75x1.75b2.69,3.06"
        for kk, ref in ref_rows.items():
            t0, t1 = spec.cycle_rows(kk)
            got = fil[t0 - meta["row_first"]:t1 - meta["row_first"]]
            np.testing.assert_allclose(got, ref[:, j, :].T, rtol=1e-4,
                                       atol=1e-4 * float(np.abs(ref).max()))
    assert not any(tap.counters[key] for key in ("errors", "dropped_rows", "dropped", "pauses"))
    assert float(np.median(host_ms[1:])) < 3.0 and float(np.max(gpu_ms[2:])) < 3.0
