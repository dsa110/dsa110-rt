"""Compact per-pixel scale of the fused K2/K3a epilogue (gridkern follow-up).

The KB owner's noise-flattening map is not in ``{+c, -c, +0, -0}``, so the fused
FFT used to fall back from the 1-byte ``pcode`` table to the fp32 ``pix`` table
(32 B per 8 pixels instead of 8; +0.27 us/image at 2x). ``k23_tables`` now gives
such a map an fp16 ``pix / c`` table (``pixh``, 16 B per 8 pixels):

* table: per-pixel relative scale error <= 2e-3 (fp16: <= 2^-11) against the fp32
  map on the production KB 1.5 / 1.75 maps, every sign and signed zero intact;
  maps fp16 cannot carry (non-finite, ratios below fp16's normal range) and
  ``DSART_K23_PIX32=1`` keep the fp32 table; nearest keeps ``pcode``;
* GPU (``x2_gpu``): the three fused kernels (k23v2p / k23v2 / v1), col fold
  (non-transposed store) and row fold (transposed store): the ``pixh`` image ==
  the fp32-``pix`` image within the bound (same sign bit at every pixel, so the
  checkerboard and the masked +-0 survive), and nearest's ``pcode`` image ==
  the fp32-``pix`` image BIT FOR BIT (today's arithmetic, unchanged).
"""
from __future__ import annotations

import numpy as np
import pytest

from dsart.x2.search.engine import EngineConfig, OwnerEngine
from dsart.x2.search.kernels_cuda import PIXH_REL_TOL, k23_tables, pixh_table
from dsart.x2.search.owner_kernel import NEAREST, parse_owner_kernel

from .owner_kernel_util import prod_inputs

torch = pytest.importorskip("torch")

KB15 = parse_owner_kernel("kb", "1.5,1.5")
KB175 = parse_owner_kernel("kb", "1.75,1.75")
N = 256
DEC = 16.27
KNAMES = ("k23v2p_256", "k23v2_256", "k23_fused_256")


def _state(kernel, fold):
    from dsart.x2.search.geometry import owner_plan_from_tiers
    from dsart.x2.search.ring import MemoryRing

    _vm, inp = prod_inputs(kernel, fold=fold, dec_deg=DEC)
    fa = np.array([300.0, 303.0, 306.0])
    plan = owner_plan_from_tiers([dict(name="A", t_native=16, coarse=np.array([303.0]), fine=fa,
                                       f2c=np.zeros(3, int))], half=0, n_sub=4, csf=2, n_halves=1)
    ring = MemoryRing({0: inp.fmt}, plan.n_stream, t_buf=4096)
    eng = OwnerEngine(plan, {0: inp}, ring, EngineConfig(n_grid=N, backend="cpu",
                                                         fft_mode="pruned", layer2_n_burnin=0))
    return eng.states[0]


def _pix(st) -> np.ndarray:
    """gpu_backend's ``x.pix``: fl32(mask_scaled / N^2)."""
    return (st.mask_scaled.astype(np.float64) / (N * N)).astype(np.float32)


def _lines(fp, dev):
    sel = np.nonzero(fp.cell_line_slot >= 0)[0]
    order = sel[np.lexsort((fp.cell_pos[sel], fp.cell_line_slot[sel]))]
    cnt = np.bincount(fp.cell_line_slot[order], minlength=fp.fft_lines.size)
    csel = np.nonzero(fp.cell_const_slot >= 0)[0]

    def t(a):
        return torch.as_tensor(np.asarray(a).astype(np.int32), device=dev)
    return dict(line_ptr=t(np.concatenate([[0], np.cumsum(cnt)])), line_idx=t(order),
                line_pos=t(fp.cell_pos[order]), fl=t(fp.fft_lines), cc_idx=t(csel),
                cc_line=t(fp.cell_line[csel])), int(fp.fft_lines.size)


# ---------------------------------------------------------------- tables (CPU)

@pytest.mark.parametrize("kernel", [KB15, KB175])
@pytest.mark.parametrize("fold", ["col", "row"])
def test_pixh_table_within_bound_on_production_kb_maps(kernel, fold):
    st = _state(kernel, fold)
    pv = _pix(st).reshape(-1)
    lines, n_fl = _lines(st.fft, "cpu")
    tb = k23_tables(lines, n_fl, "cpu", pix=torch.as_tensor(pv.reshape(N, N)))
    assert tb["pcode"] is None and tb["pixh"] is not None
    assert tb["pixh"].dtype == torch.float16 and tb["pixh"].numel() == N * N
    c = np.float32(tb["pc"])
    assert c == np.abs(pv).max()
    h = tb["pixh"].numpy().astype(np.float32)
    assert np.all(np.abs(h) <= 1.0)
    back = c * h                                   # the kernel's scale: pc * fp16 ratio
    nz = pv != 0
    rel = np.abs(back[nz].astype(np.float64) / pv[nz] - 1.0)
    assert rel.max() <= 2.0 ** -11 + 1e-7 <= PIXH_REL_TOL
    assert np.array_equal(np.signbit(back), np.signbit(pv))      # checkerboard + signed zeros
    assert np.array_equal(back == 0, ~nz)
    assert (~nz).sum() > 0 and np.signbit(pv[~nz]).any() and (~np.signbit(pv[~nz])).any()


@pytest.mark.parametrize("fold", ["col", "row"])
def test_nearest_keeps_pcode(fold):
    st = _state(NEAREST, fold)
    lines, n_fl = _lines(st.fft, "cpu")
    tb = k23_tables(lines, n_fl, "cpu", pix=torch.as_tensor(_pix(st)))
    assert tb["pcode"] is not None and tb["pixh"] is None


def test_pix32_env_and_unrepresentable_maps_keep_fp32(monkeypatch):
    st = _state(KB15, "col")
    lines, n_fl = _lines(st.fft, "cpu")
    pix = torch.as_tensor(_pix(st))
    monkeypatch.setenv("DSART_K23_PIX32", "1")
    tb = k23_tables(lines, n_fl, "cpu", pix=pix)
    assert tb["pcode"] is None and tb["pixh"] is None
    monkeypatch.delenv("DSART_K23_PIX32")
    assert k23_tables(lines, n_fl, "cpu", pix=pix)["pixh"] is not None
    pv = _pix(st).reshape(-1).copy()
    c = float(np.abs(pv).max())
    tiny = pv.copy()
    tiny[np.flatnonzero(pv)[0]] = np.float32(c * 2.0 ** -16)     # below fp16 normal range
    assert pixh_table(tiny, c) is None
    bad = pv.copy()
    bad[5] = np.nan
    assert pixh_table(bad, c) is None
    assert pixh_table(pv, c) is not None


# ---------------------------------------------------------------- GPU kernels

def _run(kname, tb, st, uv, pix, B):
    from dsart.x2.search.fft import twiddles
    from dsart.x2.search.kernels_cuda import launch_k23

    dev = uv.device
    tw = torch.as_tensor(twiddles(N).view(np.float32).reshape(-1, 2), device=dev)
    ring = torch.full((B, 1, N * N), float("nan"), dtype=torch.float16, device=dev)
    launch_k23(uv, tb, tw, pix, ring, B=B, n_act=int(uv.shape[1]), n_t=B, F=1, t0=0, R_img=B,
               transpose=int(st.fft.fold == "row"), stream=torch.cuda.current_stream(),
               kname=kname)
    torch.cuda.synchronize()
    return ring.view(B, N, N)


def _gpu_pair(kernel, fold, B=6):
    dev = torch.device("cuda:0")
    st = _state(kernel, fold)
    lines, n_fl = _lines(st.fft, dev)
    pix = torch.as_tensor(_pix(st), device=dev)
    tb = k23_tables(lines, n_fl, dev, pix=pix)
    t32 = dict(tb, pcode=None, pixh=None, pc=0.0)
    g = torch.Generator(device=dev).manual_seed(7)
    uv = torch.randn((B, int(st.inp.csr.n_active), 2), device=dev, generator=g)
    return st, tb, t32, uv, pix, B


@pytest.mark.x2_gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("kernel", [KB15, KB175])
@pytest.mark.parametrize("fold", ["col", "row"])
def test_gpu_pixh_image_equals_fp32_pix_image(kernel, fold):
    st, tb, t32, uv, pix, B = _gpu_pair(kernel, fold)
    assert tb["pixh"] is not None and tb["pcode"] is None
    for kname in KNAMES:
        a = _run(kname, tb, st, uv, pix, B)
        b = _run(kname, t32, st, uv, pix, B)
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        assert torch.equal(torch.signbit(a), torch.signbit(b)), kname
        assert torch.equal(a == 0, b == 0), kname
        af, bf = a.double(), b.double()
        # scale error <= 2^-11, plus the two fp16 roundings of the output (<= 2^-11 each)
        err = (af - bf).abs() - (PIXH_REL_TOL * bf.abs() + 2.0 ** -24)
        assert float(err.max()) <= 0.0, (kname, float(err.max()))
        assert float(bf.abs().max()) > 1e-2                   # a real image, not zeros


@pytest.mark.x2_gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("fold", ["col", "row"])
def test_gpu_nearest_pcode_bit_identical_to_fp32_pix(fold):
    st, tb, t32, uv, pix, B = _gpu_pair(NEAREST, fold)
    assert tb["pcode"] is not None and tb["pixh"] is None
    for kname in KNAMES:
        a = _run(kname, tb, st, uv, pix, B)
        b = _run(kname, t32, st, uv, pix, B)
        assert torch.equal(a.view(torch.int16), b.view(torch.int16)), kname
