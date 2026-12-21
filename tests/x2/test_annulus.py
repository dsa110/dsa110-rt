"""Fan-beam annulus (x2/search/annulus.py; docs/x2/gridkern/PLAN.md §4 R1-R5), CPU tests.

Production geometry: the ``2x-baselines-ns4-cint4`` value map of the fixture array
(tests/fixtures/x2/dsa110_antpos.npz). R7 items covered here:

1. point sources through the exact class geometry: beams peak at the right offsets, and in
   full-disc mode at the box image's own peak pixel (orientation / sign);
2. co-add S/N = 0.710 x image S/N at the phase centre; beam-centre and half-pixel
   (scalloping) responses equal the closed-form model of the 1-D nearest-cell grid;
3. prefix-max pair search == brute force over all (i, j) (annulus and full disc), and the
   twin detector == a brute-force filter + pair evaluation;
4. noise only: pair-statistic exceedances match the Gaussian expectation;
plus the CPU engine end to end (shadow vs emit, JSONL, mode off bit-identical).
GPU items (twin vs CUDA, GPU engine vs CPU, cost) are in test_annulus_gpu.py.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "x2" / "dsa110_antpos.npz"
OPID = "2x-baselines-ns4-cint4"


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
def _ann(full_disc=False):
    from dsart.x2.search.annulus import build_annulus_inputs
    return build_annulus_inputs(_vm(), _inp(), full_disc=full_disc)


def _direct_uv(csr, vals):
    """Noise-free K1 in float64: per cell ``0.5 sign sum(val or conj)`` with ``vals[s]
    [V]`` the decoded x weighted values."""
    es, ev, ec = csr.ent_stream, csr.ent_value, csr.ent_conj.astype(bool)
    x = np.array([vals[s][v] for s, v in zip(es, ev)])
    x = np.where(ec, np.conj(x), x)
    acc = np.add.reduceat(x, csr.cell_ptr[:-1].astype(np.int64))
    return 0.5 * csr.sign.astype(np.float64) * acc


def _weighted(y):
    w = _inp().weights()
    return [y[s] * w[s][:y[s].size] for s in range(len(y))]


def _beams(x_pix, y_pix, ann=None, amp=1.0):
    from dsart.x2.search.annulus import beams_from_uv_np, point_source_stream_values
    ann = ann or _ann()
    y = point_source_stream_values(_vm(), x_pix, y_pix, amp=amp)
    uv = _direct_uv(ann.csr, _weighted(y))
    return beams_from_uv_np(uv[None, :], ann)[0].astype(np.float64)        # [2, NB]


def _image(x_pix, y_pix, amp=1.0):
    """Box image (sigma units, the engine's image scale) of the same source."""
    from dsart.image.imager import compute_edge_mask
    from dsart.x2.search.annulus import point_source_stream_values
    from dsart.x2.search.csr import expected_image_sigma
    from dsart.x2.search.fft import FftPlan, image_from_uv_twin

    inp = _inp()
    N = 256
    y = point_source_stream_values(_vm(), x_pix, y_pix, amp=amp)
    uv = _direct_uv(inp.csr, _weighted(y))
    mask = compute_edge_mask(n_grid=N, kernel_support=1, dtype=np.float64)
    scale = 1.0 / expected_image_sigma(inp.csr, inp.value_sigma)
    img = image_from_uv_twin(uv[None, :].astype(np.complex64), FftPlan.build(inp.csr),
                             (mask * scale).astype(np.float32))
    return np.asarray(img, dtype=np.float64).reshape(N, N)


# ---------------------------------------------------------------------------------------
# R1 inputs
# ---------------------------------------------------------------------------------------
def test_inputs_geometry_and_weights():
    ann = _ann()
    s = ann.summary()
    assert ann.n_ant == (47, 35) and ann.n_class == (69, 34)
    assert ann.n_dropped == 0 and ann.H == 230 and ann.NB == 461
    assert (ann.box_lo, ann.box_hi, ann.jp0, ann.jn0) == (-125, 124, 125, 126)
    # one entry per (stream, intra-arm value): 64 x (69 + 34); no value at k = 0
    assert ann.csr.n_entries == 64 * 103 and np.all(ann.cell_k > 0)
    assert ann.csr.n_active <= 2 * ann.n_half and np.all(np.diff(ann.cell_flat) > 0)
    # natural weights: a^2, b^2 = summed contribution counts = baselines x channels
    per = 192 // 4
    assert ann.a2 == 47 * 46 / 2 * per * 64 and ann.b2 == 35 * 34 / 2 * per * 64
    assert abs(ann.expected_ratio - math.sqrt((47 * 46 + 35 * 34) / (82 * 81))) < 1e-9
    assert abs(ann.expected_ratio - 0.710) < 0.001
    assert abs(ann.aw ** 2 - 0.645) < 0.002 and abs(ann.bw ** 2 - 0.355) < 0.002
    # the annulus: disc minus the box, ~pi r^2 - 250^2 pixels
    npx = s["n_pixels"]
    assert abs(npx - (math.pi * 230.4 ** 2 - 250 ** 2)) < 0.01 * npx
    assert _ann(True).n_pixels() == int((np.abs(np.arange(-230, 231))[None, :]
                                         <= ann.r_tab[:, None]).sum())
    # expected beam noise matches a Monte Carlo of unit-noise values
    rng = np.random.default_rng(1)
    vs = _inp().value_sigma
    acc = []
    for _ in range(40):
        y = [(rng.standard_normal(v.size) + 1j * rng.standard_normal(v.size)) for v in vs]
        uv = _direct_uv(ann.csr, _weighted(y))
        from dsart.x2.search.annulus import beams_from_uv_np
        acc.append(beams_from_uv_np(uv[None, :], ann)[0])
    sd = np.std(np.stack(acc), axis=(0, 2))
    assert np.all(np.abs(sd - 1.0) < 0.03), sd


def test_with_annulus_and_off_is_default():
    from dsart.x2.search.annulus import with_annulus
    from dsart.x2.search.engine import EngineConfig
    inp2 = with_annulus(_inp(), _vm())
    assert inp2.annulus is not None and _inp().annulus is None
    assert inp2.csr is _inp().csr
    assert EngineConfig().annulus_mode == "off"


def test_ops_builder_hook():
    """OPS's service resolves AnnulusInputs.from_value_map first and passes the value map
    positionally plus the keywords it accepts (dm_inputs, n1, r_px)."""
    import inspect
    from dsart.x2.search.annulus import AnnulusInputs
    sig = inspect.signature(AnnulusInputs.from_value_map)
    assert {"dm_inputs", "n1", "r_px", "out_dir"} <= set(sig.parameters)
    a = AnnulusInputs.from_value_map(_vm(), dm_inputs=_inp(), n1=2048, out_dir="/tmp/annx")
    assert a.pattern_id == _ann().pattern_id and a.H == 230 and a.out_dir == "/tmp/annx"
    assert _ann().out_dir is None


def _cand(l_, m_, snr, flags, t=1000, f=0):
    from dsart.x2.search.candidates import Candidate2x
    return Candidate2x(half=0, d=0, tier="A", fdm_local=f, fine_global=f, dm=60.0, l=l_, m=m_,
                       t_tier=t, event_specnum=t * 16, width_ext=16, support_ext=16, filt="b1",
                       snr=snr, flags=flags)


def test_annulus_ghosts_rule():
    """Cross ghosts (symmetric since 2026-12-21): a box candidate within the merge radii,
    within +-1 px of the annulus candidate's column or row, with S/N >= 0.75x the
    annulus candidate's, and not within 4 px of it on both axes; annulus-flagged entries
    of the box list ignored."""
    from dsart.x2.search.annulus import GHOST_FRAC, GHOST_NEAR_PIX, GHOST_PIX, annulus_ghosts
    from dsart.x2.search.candidates import ANNULUS_FLAG as A
    assert (GHOST_FRAC, GHOST_PIX, GHOST_NEAR_PIX) == (0.75, 1, 4)
    box = [_cand(100, 50, 30.0, 0), _cand(330, 50, 99.0, A)]
    cands = [_cand(330, 50, 12.0, A),                      # column ghost
             _cand(330, 51, 22.0, A),                      # column +-1
             _cand(100, 300, 14.0, A),                     # row ghost
             _cand(330, 50, 23.0, A),                      # column, brighter than 0.75x:
             _cand(100, 300, 16.0, A),                     # row, brighter than 0.5x: ghosts now
             _cand(330, 50, 40.0, A),                      # 30 >= 0.75 x 40: still a ghost
             _cand(330, 50, 41.0, A),                      # 30 < 0.75 x 41: not
             _cand(330, 52, 12.0, A),                      # another column
             _cand(330, 50, 12.0, A, t=1000 + 129),        # outside radius_t
             _cand(330, 50, 12.0, A, f=6)]                 # outside radius_f
    g = annulus_ghosts(cands, box, radius_t=128, radius_f=5)
    assert g == [(100, 50, 30.0)] * 6 + [None] * 4
    assert annulus_ghosts(cands[:1], [], radius_t=128, radius_f=5) == [None]
    # 261220jqjc: annulus (319, 17) and box (201, 17), (82, 17), all ~19 sigma (RFI lobes)
    lobes = [_cand(201, 17, 19.1, 0), _cand(82, 17, 18.9, 0)]
    assert annulus_ghosts([_cand(319, 17, 19.4, A)], lobes, radius_t=128, radius_f=5,
                          n_grid=256) == [(201, 17, 19.1)]


def test_annulus_ghosts_near_pairs_and_the_fft_wrap_are_exempt():
    """A source just outside the box edge, seen at the box edge pixel and in the annulus,
    is not its own ghost (within 4 px on both axes), nor of its FFT alias at the opposite
    box edge (``n_grid``: distances modulo the box image size)."""
    from dsart.x2.search.annulus import annulus_ghosts
    from dsart.x2.search.candidates import ANNULUS_FLAG as A
    kw = dict(radius_t=128, radius_f=5)
    edge = _cand(253, 100, 20.0, 0)                        # box edge pixel
    assert annulus_ghosts([_cand(256, 100, 15.0, A)], [edge], **kw) == [None]
    assert annulus_ghosts([_cand(257, 101, 15.0, A)], [edge], **kw) == [None]
    assert annulus_ghosts([_cand(258, 100, 15.0, A)], [edge], **kw) == [(253, 100, 20.0)]
    alias = _cand(2, 100, 14.0, 0)                         # (258, 100) wrapped by 256
    ring = _cand(258, 100, 15.0, A)
    assert annulus_ghosts([ring], [alias], **kw) == [(2, 100, 14.0)]      # no n_grid: plain
    assert annulus_ghosts([ring], [alias], n_grid=256, **kw) == [None]
    assert annulus_ghosts([_cand(100, -110, 15.0, A)], [_cand(101, 144, 9.0, 0)],
                          n_grid=256, **kw) == [None]                     # m wraps too
    # a near (exempt) box candidate does not hide a far one in the same column
    far = _cand(120, 100, 12.0, 0)
    assert annulus_ghosts([_cand(256, 100, 15.0, A)], [edge, far], n_grid=256,
                          **kw) == [(120, 100, 12.0)]
    # a real annulus source's own box lobe in its column at 0.67x (the measured maximum,
    # test_real_annulus_source_is_not_its_own_ghost) is not a ghost partner
    assert annulus_ghosts([_cand(328, 87, 20.0, A)], [_cand(221, 87, 13.4, 0)],
                          n_grid=256, **kw) == [None]


@pytest.mark.slow
def test_real_annulus_source_is_not_its_own_ghost():
    """A point source in the annulus lights box pixels in its own row / column: its FFT
    wrap alias (up to ~1.1x its annulus S/N -- the near zone, taken modulo N, exempts it),
    the alias's and the edge pixel's wings and the arms' grating lobes (beyond the near
    zone, up to 0.67x measured over 88 positions). Pinned on the production chain (KB
    1.75, production map) at the worst positions found: every box pixel in the source's
    row / column (+-1) outside the near zone stays below GHOST_FRAC x the annulus S/N
    (0.711 of a perfect image at a beam centre), so the ghost rule cannot veto it."""
    from types import SimpleNamespace

    from dsart.x2.search.annulus import GHOST_FRAC, GHOST_NEAR_PIX, GHOST_PIX
    from dsart.x2.search.engine import EngineConfig, OwnerEngine
    from dsart.x2.search.owner_kernel import parse_owner_kernel

    from .owner_kernel_util import image_numpy, k1_matrices, point_source_flat, prod_inputs

    N, lo, hi, ann_snr = 256, 2, 253, 0.711
    vm, inp = prod_inputs(parse_owner_kernel("kb", "1.75,1.75"))
    chk = np.where((np.add.outer(np.arange(N), np.arange(N)) & 1) == 1, -1.0, 1.0)
    mult = chk * OwnerEngine._image_scale(SimpleNamespace(cfg=EngineConfig()), inp)
    mats = k1_matrices(inp.csr, vm.n_values)
    ntot = float(sum(int(st.n_contrib.sum()) for st in vm.streams))
    idx = np.arange(N)

    def cd(a, b):
        d = np.abs(a - b) % N
        return np.minimum(d, N - d)
    inbox = np.zeros((N, N), bool)
    inbox[lo:hi + 1, lo:hi + 1] = True
    worst_far, worst_alias = 0.0, 0.0
    for l_pix, m_pix in ((258, 87), (263, 87), (268, 87), (328, 87), (-2, 169), (-72, 169),
                         (87, 258), (263, 91), (-14, 132)):
        z = point_source_flat(vm, l_pix, m_pix)[None, :]
        uv = (mats[0] @ z.T + mats[1] @ np.conj(z.T)).T
        img = np.abs(image_numpy(inp.csr, uv)[0] * mult) / np.sqrt(ntot) / ann_snr
        rowcol = ((np.abs(idx - l_pix)[:, None] <= GHOST_PIX)
                  | (np.abs(idx - m_pix)[None, :] <= GHOST_PIX))
        near = ((cd(idx, l_pix)[:, None] <= GHOST_NEAR_PIX)
                & (cd(idx, m_pix)[None, :] <= GHOST_NEAR_PIX))
        far = float(np.max(np.where(inbox & rowcol & ~near, img, 0.0)))
        alias = float(np.max(np.where(inbox & near, img, 0.0)))
        worst_far, worst_alias = max(worst_far, far), max(worst_alias, alias)
        assert far < GHOST_FRAC - 0.05, ((l_pix, m_pix), far)
    print(f"\nreal annulus source: own row/col box response <= {worst_far:.2f} x its "
          f"annulus S/N; wrap alias up to {worst_alias:.2f}")
    assert worst_far > 0.6 and worst_alias > 1.0          # the reasons for 0.75 and the wrap


@pytest.mark.slow
def test_engine_bright_box_burst_ghosts_never_emitted(tmp_path):
    """A 37-sigma box burst lights its EW (column) and NS (row) fan beams: ~10 annulus
    pixels in its column / row cross threshold (measured 0.51x / 0.35x of the box S/N).
    All are marked ``ghost_of`` the box candidate, counted, and none reaches C1."""
    from dsart.x2.search.candidates import ANNULUS_FLAG
    col, row = 100, 150
    eng, _spec = _engine("emit", tmp_path, burst=(col, row, 2 * 384 + 150, 0.008))
    outs = [eng.process_cycle(k) for k in (1, 2, 3)]
    c1 = [c for o in outs for c in o.candidates]
    assert not any(c.flags & ANNULUS_FLAG for c in c1)
    top = max(c1, key=lambda c: c.snr)
    assert (top.l, top.m) == (row, col) and top.snr > 30, top
    lines = [json.loads(s) for s in (tmp_path / "annulus_half0.jsonl").read_text().splitlines()]
    assert len(lines) >= 5
    for r in lines:
        assert r["ghost_of"] is not None and r["ghost_of"][:2] == [row, col], r
        assert abs(r["m"] - col) <= 1 or abs(r["l"] - row) <= 1, r
    st = eng.annulus_status()
    assert st["ghosts_total"] == st["cands_total"] == len(lines) and st["errors"] == 0, st


def test_merge_c1_keeps_box_and_annulus_groups_apart():
    """merge_c1's OR-cross rule (same row OR same column) must not let a box candidate
    swallow an annulus candidate sharing its column (or vice versa)."""
    from dsart.x2.search.candidates import ANNULUS_FLAG, merge_c1
    from dsart.x2.search.engine import merge_c1_split
    box = _cand(100, 50, 20.0, 0)
    ann = _cand(330, 50, 12.0, ANNULUS_FLAG)                   # same column m = 50
    ann2 = _cand(331, 52, 11.0, ANNULUS_FLAG)                  # merges into ann (same group)
    box2 = _cand(102, 200, 10.0, 0, f=1)                       # merges into box (same row)
    assert merge_c1([box, ann]) == [box]                       # the bug the split avoids
    out = merge_c1_split([ann2, box, box2, ann])
    assert out == [box, ann]
    # no annulus candidates: exactly merge_c1
    assert merge_c1_split([box2, box]) == merge_c1([box2, box])


# ---------------------------------------------------------------------------------------
# R7 (1): positions
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("col,row", [(128 + 200, 128 + 30), (128 - 180, 128 + 120),
                                     (128 + 15, 128 - 210), (128 - 150, 128 - 160),
                                     (128 + 229, 128 - 5)])
def test_annulus_beams_peak_at_source(col, row):
    ann = _ann()
    b = _beams(col, row, ann)
    i = int(np.argmax(b[0])) - ann.H
    j = int(np.argmax(b[1])) - ann.H
    assert (i, j) == (col - 128, row - 128)
    assert ann.allowed()[i + ann.H, j + ann.H]


def test_gemm_weights_equal_irfft_twin():
    """The GPU's GEMM formulation of R2 (beam_gemm_weights) is the twin's irfft."""
    from dsart.x2.search.annulus import (beam_gemm_weights, beams_from_uv_np,
                                         point_source_stream_values)
    ann = _ann()
    rng = np.random.default_rng(3)
    A1 = ann.csr.n_active
    uv = rng.normal(size=(6, A1)) + 1j * rng.normal(size=(6, A1))
    uv[0] = _direct_uv(ann.csr, _weighted(point_source_stream_values(_vm(), 330.0, 70.0)))
    ref = beams_from_uv_np(uv, ann).astype(np.float64)
    sx = 1.0 / 16
    gw = beam_gemm_weights(ann, sx=sx)
    assert gw["pe"] % 8 == 0 and gw["pn"] % 8 == 0 and gw["nhp"] % 8 == 0
    assert gw["offs"] == (0, gw["pe"], 2 * gw["pe"], 2 * gw["pe"] + gw["pn"])
    ne, H = gw["n_ew"], ann.H
    re, im = uv.real * sx, uv.imag * sx
    got = []
    for a, sl in ((0, slice(0, ne)), (1, slice(ne, A1))):
        Cw, Sw = gw["W"][2 * a], gw["W"][2 * a + 1]
        n = sl.stop - sl.start
        assert Cw.shape == Sw.shape == ((gw["pe"], gw["pn"])[a], gw["nhp"])
        assert np.all(Cw[n:] == 0) and np.all(Sw[n:] == 0)
        assert np.all(Cw[:, H + 1:] == 0) and np.all(Sw[:, H + 1:] == 0)
        C, S = re[:, sl] @ Cw[:n, :H + 1], im[:, sl] @ Sw[:n, :H + 1]
        got.append(np.concatenate([(C - S)[:, :0:-1], C + S], axis=1))     # offsets -H..H
    got = np.stack(got, axis=1)
    np.testing.assert_allclose(got, ref, atol=2e-5 * np.abs(ref).max())


@pytest.mark.parametrize("col,row", [(90, 150), (128, 129), (40, 200), (230, 30)])
def test_full_disc_matches_image_pixel(col, row):
    """Full-disc mode in the box: the co-add peak pixel == the box image's peak pixel."""
    ann = _ann(True)
    img = _image(col, row)
    r_img, c_img = np.unravel_index(int(np.argmax(img)), img.shape)
    b = _beams(col, row, ann)
    from dsart.x2.search.annulus import pair_bruteforce
    S, q = pair_bruteforce(b[0][None].astype(np.float32), b[1][None].astype(np.float32), ann)
    i = int(np.argmax(S[0]))
    assert (int(q[0, i]) + 128 - ann.H, i + 128 - ann.H) == (r_img, c_img) == (row, col)


# ---------------------------------------------------------------------------------------
# R7 (2): S/N vs the image and the scalloping model
# ---------------------------------------------------------------------------------------
def _arm_model(x_pix, y_pix, beam):
    """Closed-form beam response (sigma units, unit amplitude) of each arm at beam offset
    ``beam = (i, j)`` from the exact class uv and the 1-D cell rounding."""
    from dsart.x2.search.annulus import _class_arms, _stream_lambda
    vm, ann = _vm(), _ann()
    arm, _ = _class_arms(vm, 3.0)
    cell1 = vm.cell_lambda * 256 / ann.n1
    num = np.zeros(2)
    den = np.zeros(2)
    for s, sv in enumerate(vm.streams):
        lam = _stream_lambda(vm, s)
        cid = sv.class_id.astype(np.int64)
        n = sv.n_contrib.astype(np.float64)
        u1 = -vm.classes.class_uvw_m[cid, 0] / lam / cell1
        v1 = -vm.classes.class_uvw_m[cid, 1] / lam / cell1
        for a, (crd, off) in enumerate(((u1, beam[0]), (v1, beam[1]))):
            sel = arm[cid] == a
            k = np.rint(crd[sel])
            ph = 2 * np.pi * (k * off - u1[sel] * (x_pix - 128) - v1[sel] * (y_pix - 128)) / ann.n1
            num[a] += np.sum(n[sel] * np.cos(ph))
            den[a] += np.sum(n[sel])
    return num / np.sqrt(den)


def test_snr_ratio_at_phase_centre_and_beam_model():
    ann = _ann()
    amp = 1e-3
    img = _image(128, 129, amp=amp)
    s_img = img[129, 128]
    b = _beams(128, 129, ann, amp=amp)
    S = ann.aw * b[0][ann.H] + ann.bw * b[1][ann.H + 1]
    ratio = S / s_img
    print(f"\nco-add / image S/N at the phase centre: {ratio:.4f} (expected {ann.expected_ratio:.4f})")
    assert abs(ratio - ann.expected_ratio) < 0.003, (ratio, ann.expected_ratio)
    assert abs(s_img - amp * math.sqrt(ann.n_total)) < 1e-3 * s_img
    # annulus beam centres and half-pixel offsets: pipeline == closed-form model
    for col, row in [(128 + 200, 128 + 30), (128 - 160.5, 128 + 150), (128 + 20.5, 128 - 205.5)]:
        b = _beams(col, row, ann, amp=amp)
        i, j = int(np.argmax(b[0])) - ann.H, int(np.argmax(b[1])) - ann.H
        mdl = amp * _arm_model(col, row, (i, j))
        assert np.allclose([b[0][i + ann.H], b[1][j + ann.H]], mdl, rtol=2e-4), (b.max(1), mdl)


def test_scalloping_mean_matches_model():
    """Mean co-add response over sub-pixel offsets (both axes) at an annulus position:
    pipeline vs model, and vs the ideal (no 1-D rounding) separable response."""
    ann = _ann()
    offs = np.linspace(-0.5, 0.5, 5)
    got, mdl = [], []
    for dx in offs:
        for dy in offs:
            col, row = 128 + 190 + dx, 128 - 40 + dy
            b = _beams(col, row, ann, amp=1.0)
            i, j = int(np.argmax(b[0])) - ann.H, int(np.argmax(b[1])) - ann.H
            got.append(ann.aw * b[0].max() + ann.bw * b[1].max())
            m = _arm_model(col, row, (i, j))
            mdl.append(ann.aw * m[0] + ann.bw * m[1])
    got, mdl = np.array(got), np.array(mdl)
    peak = math.sqrt(ann.a2 + ann.b2)
    assert np.allclose(got, mdl, rtol=2e-4)
    rel = got / peak
    print(f"\nscalloping (co-add / beam-centre peak) min {rel.min():.3f} mean {rel.mean():.3f} "
          f"max {rel.max():.3f}")
    # worst case at the pixel corner, mean ~0.9 (study7 <s^1.5> 0.925 over a uniform cell)
    assert 0.80 < rel.min() < rel.mean() < rel.max() <= 1.0 + 1e-6, rel


# ---------------------------------------------------------------------------------------
# R7 (3): pair search == brute force; twin detector == brute-force detector
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("full_disc", [False, True])
def test_prefix_pair_equals_bruteforce(full_disc):
    from dsart.x2.search.annulus import _PairTables, pair_bruteforce
    ann = _ann(full_disc)
    rng = np.random.default_rng(5)
    Eh = rng.standard_normal((40, ann.NB)).astype(np.float32)
    Nh = rng.standard_normal((40, ann.NB)).astype(np.float32)
    Nh[3, :] = 0.0                                            # ties: first occurrence
    tabs = _PairTables(ann)
    M, q = tabs.best_j(Nh)
    S = np.float32(ann.aw) * Eh + np.float32(ann.bw) * M
    Sb, qb = pair_bruteforce(Eh, Nh, ann)
    assert np.array_equal(S, Sb)
    rows = [r for r in range(40) if r != 3]
    assert np.array_equal(q[rows], qb[rows])
    al = ann.allowed()
    assert np.all(al[np.arange(ann.NB)[None, :].repeat(40, 0), q])


def _filtered(x, flt, c_first, n_c, row0=0):
    """Direct convolution reference: filter output at centres [c_first, c_first+n_c)."""
    h = flt.taps()
    out = np.zeros((n_c,) + x.shape[1:], dtype=np.float64)
    for ci in range(n_c):
        c = c_first + ci
        rows = np.arange(c - flt.a, c - flt.a + flt.length) - row0
        out[ci] = np.tensordot(h, x[rows].astype(np.float64), axes=(0, 0))
    return out


def test_twin_detector_equals_bruteforce():
    from dsart.x2.search.annulus import annulus_detect_twin, pair_bruteforce
    from dsart.x2.search.filters import FilterBank
    ann = _ann()
    bank = FilterBank.b3x()
    rng = np.random.default_rng(7)
    F, n_c, c_first = 1, 64, 160
    R = 512
    ring = rng.standard_normal((R, F, 2, ann.NB)).astype(np.float16)
    ring[c_first + 20: c_first + 26, 0, 0, ann.H + 190] += np.float16(3.0)   # a burst
    ring[c_first + 20: c_first + 26, 0, 1, ann.H - 60] += np.float16(3.0)
    si = np.full((F, 2), 0.9, dtype=np.float32)
    sk = (1.0 / np.tile(bank.seeds, 2)).astype(np.float32).reshape(2, -1)
    best, pk, beste, taps = annulus_detect_twin(ring, ring_row0=0, c_first=c_first, n_c=n_c,
                                                sigma_inv=si, s_inv=sk, bank=bank, ann=ann,
                                                tap_beams=np.array([0, 100, 460]))
    # the detector's input: fp16(clip(x * sigma_inv)); its scores: fp16(score * s_inv)
    xs = np.clip(ring.astype(np.float32) * si[None, :, :, None], -250, 250)
    xs = xs.astype(np.float16).astype(np.float32)
    ref = np.full((F, ann.NB), -np.inf)
    for k, flt in enumerate(bank.filters):
        z = _filtered(xs, flt, c_first, n_c)                                # [n_c, F, 2, NB]
        # fp32 running sums (K3b's lag sets): error ~ eps x (state scale) x iterations
        tol = 1e-6 * float(np.abs(z).max()) * (flt.length + n_c)
        assert np.max(np.abs(taps[0, k, :, 1] - z[:, :, 0, 100].T)) < tol, (k, tol)
        S, _q = pair_bruteforce((z[:, :, 0] * sk[0, k]).astype(np.float16).astype(np.float32),
                                (z[:, :, 1] * sk[1, k]).astype(np.float16).astype(np.float32), ann)
        ref = np.maximum(ref, S.max(axis=0))
    # one fp16 ulp of a score (|z| < 16: 2^-7) can flip in the reference's rounding
    assert np.max(np.abs(best[0] - ref)) < 1e-2, np.max(np.abs(best[0] - ref))
    q = int(np.argmax(best[0]))
    assert q == ann.H + 190 and (int(pk[0, 0, q]) >> 16) == ann.H - 60


# ---------------------------------------------------------------------------------------
# R7 (4): noise-only false alarms
# ---------------------------------------------------------------------------------------
def test_noise_pair_exceedances_match_gaussian():
    """White unit-Gaussian beams, unit Layer-1, Layer-2 = the bank seeds: every pair
    statistic S_ij(t, k) is N(0, 1), so the expected number of exceedances over all
    allowed (i, j), centres and filters is n_trials * Q(T) (no excess)."""
    from dsart.x2.search.filters import FilterBank
    from scipy.stats import norm
    ann = _ann()
    bank = FilterBank.b3x()
    rng = np.random.default_rng(11)
    n_c, F = 64, 3
    pre = bank.max_length
    x = rng.standard_normal((n_c + pre, F, 2, ann.NB)).astype(np.float16).astype(np.float32)
    al = ann.allowed()
    n_pairs = int(al.sum())
    thr = (3.0, 3.5, 4.0)
    cnt = np.zeros(len(thr))
    for k, flt in enumerate(bank.filters):
        z = _filtered(x, flt, bank.max_a + 1, n_c) / flt.norm             # [n_c, F, 2, NB]
        E = z[:, :, 0].reshape(-1, ann.NB)
        Nn = z[:, :, 1].reshape(-1, ann.NB)
        assert abs(np.std(E) - 1.0) < 0.05 and abs(np.std(Nn) - 1.0) < 0.05
        # per (row, i): count of allowed j with aw E_i + bw N_j > T
        for ti, T in enumerate(thr):
            need = (T - ann.aw * E) / ann.bw                                # [rows, i]
            for r in range(E.shape[0]):
                ok = Nn[r][None, :] > need[r][:, None]
                cnt[ti] += np.count_nonzero(ok & al)
    n_trials = n_pairs * n_c * F * len(bank)
    exp = n_trials * norm.sf(np.array(thr))
    ratio = cnt / exp
    print(f"\nnoise exceedances / Gaussian at T={thr}: {np.round(ratio, 3)} (counts {cnt})")
    assert np.all(np.abs(ratio - 1.0) < 0.25), (cnt, exp, ratio)


# ---------------------------------------------------------------------------------------
# CPU engine end to end
# ---------------------------------------------------------------------------------------
def _raw_rows(vm, inp, y):
    """Per stream wire values ``y[s] [n, V]`` complex -> frame-v2 raw rows (quantised
    with the reference row rule, like synth.SyntheticSky)."""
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


def _engine(mode, tmp_path=None, backend="cpu", full_disc=False, n_cycles=3, burst=None,
            seed=3, noise=1.0, ann_out_dir=None, cfg_kw=None):
    """One tier-A DM (2 fine DMs), 64 streams, the production value map; noise + an
    optional burst ``(col, row, cycle_row, amp)`` in fine DM 0. ``cfg_kw``: extra
    EngineConfig fields."""
    from dataclasses import replace
    from dsart.x2.search.engine import EngineConfig, OwnerEngine
    from dsart.x2.search.geometry import owner_plan_from_tiers
    from dsart.x2.search.ring import MemoryRing
    from dsart.x2.search.annulus import point_source_stream_values

    vm = _vm()
    fine = np.array([60.0, 61.0])
    plan = owner_plan_from_tiers([dict(name="A", t_native=16, coarse=np.array([60.5]), fine=fine,
                                       f2c=np.zeros(2, int))], half=0, n_sub=4, csf=2, n_halves=1)
    spec = plan.dms[0]
    inp = _inp()
    if mode != "off":
        inp = replace(inp, annulus=replace(_ann(full_disc), out_dir=ann_out_dir))
    S = len(vm.streams)
    V = int(max(sv.n_values for sv in vm.streams))
    n_rows = (n_cycles + 2) * spec.hop + spec.max_pos + 64
    rng = np.random.default_rng(seed)
    y = [noise * (rng.standard_normal((n_rows, V)) + 1j * rng.standard_normal((n_rows, V)))
         for _ in range(S)]
    if burst is not None:
        col, row, t_b, amp = burst
        vis = point_source_stream_values(vm, col, row, amp=amp)
        for s in range(S):
            r = t_b - int(spec.shifts[0, s])
            y[s][r:r + 2] += vis[s][None, :]
    raw = _raw_rows(vm, inp, y)
    ring = MemoryRing({spec.d: inp.fmt}, S, t_buf=n_rows + 8)
    ring.push(spec.d, 0, raw)
    kw = dict(layer2_n_burnin=0)
    kw.update(cfg_kw or {})
    cfg = EngineConfig(backend=backend, cpu_impl="fast", fft_mode="pruned" if backend == "cpu" else "fused",
                       annulus_mode=mode,
                       annulus_dir=str(tmp_path) if tmp_path is not None else None,
                       k1_impl="staged", k3b_impl="reg" if backend == "gpu" else "v1", **kw)
    return OwnerEngine(plan, {spec.d: inp}, ring, cfg), spec


def test_annulus_setup_failure_keeps_the_box_search(tmp_path, monkeypatch):
    """A failing annulus set-up (e.g. device memory) leaves the engine running without it:
    annulus None, ``annulus_status`` = off + error, box candidates as with the annulus off."""
    from dsart.x2.search import annulus as ann_mod

    def boom(self, eng):
        raise MemoryError("no room for the beam ring")
    burst = (100, 150, 2 * 384 + 150, 0.004)
    off, _spec = _engine("off", None, n_cycles=2, burst=burst)
    monkeypatch.setattr(ann_mod.AnnulusEngine, "__init__", boom)
    eng, _spec = _engine("shadow", tmp_path, n_cycles=2, burst=burst)
    assert eng.annulus is None
    st = eng.annulus_status()
    assert st["mode"] == "off" and "no room for the beam ring" in st["error"], st
    for k in (1, 2):
        a, b = off.process_cycle(k), eng.process_cycle(k)
        assert a.candidates == b.candidates
    assert off.annulus_status() == {"mode": "off"}


def test_engine_jsonl_dir_from_inputs(tmp_path):
    """OPS passes --annulus-dir to the builder (AnnulusInputs.out_dir), not EngineConfig."""
    eng, _spec = _engine("shadow", None, n_cycles=1, ann_out_dir=str(tmp_path / "ann"))
    assert eng.annulus.dir == str(tmp_path / "ann")
    assert eng.annulus_status()["jsonl"] == str(tmp_path / "ann" / "annulus_half0.jsonl")
    eng2, _spec = _engine("shadow", tmp_path / "cfg", n_cycles=1, ann_out_dir=str(tmp_path / "ann"))
    assert eng2.annulus.dir == str(tmp_path / "cfg")              # EngineConfig wins


@pytest.mark.slow
def test_engine_cpu_shadow_emit_and_off(tmp_path):
    from dsart.x2.search.candidates import ANNULUS_FLAG
    col, row = 128 + 196, 128 - 41
    burst = (col, row, 2 * 384 + 150, 0.006)
    res = {}
    for mode in ("off", "shadow", "emit"):
        d = tmp_path / mode
        eng, spec = _engine(mode, d, burst=burst)
        outs = [eng.process_cycle(k) for k in (1, 2, 3)]
        res[mode] = (eng, outs)
    off, shadow, emit = (res[m][1] for m in ("off", "shadow", "emit"))
    # off and shadow: identical box candidates, nothing annulus-flagged in the output
    for a, b in zip(off, shadow):
        assert [c for c in a.candidates] == [c for c in b.candidates]
        assert not any(c.flags & ANNULUS_FLAG for c in b.candidates)
    st = res["shadow"][0].annulus_status()
    assert st["mode"] == "shadow" and st["errors"] == 0 and st["cands_total"] >= 1, st
    lines = [json.loads(s) for s in (tmp_path / "shadow" / "annulus_half0.jsonl").read_text().splitlines()]
    top = max(lines, key=lambda r: r["snr"])
    assert (top["l"], top["m"]) == (row, col) and top["fdm_local"] == 0, top
    assert top["snr"] > 9.55 and top["snr_ew"] > top["snr_ns"] > 0
    em = [c for c in emit[1].candidates if c.flags & ANNULUS_FLAG]
    assert em and (em[0].l, em[0].m) == (row, col)
    assert res["off"][0].annulus is None and res["off"][0].annulus_status() == {"mode": "off"}
