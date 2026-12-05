"""Fan-beam annulus search outside the imaged box (docs/x2/gridkern/PLAN.md §4, R1-R5).

The box image (256 x 256 pixels of 45", phase centre pixel 128, searched pixels 3..252)
covers 0.717 of the primary-beam FRB rate; the disc out to the 10 % point (r10 = 230.4
px = 2.88 deg at 1405 MHz) covers 0.968. This module searches the rest of that disc with
1-D fan beams of the two arms of the T, detected per arm and co-added per 2-D pixel
(README "Alternative: per-arm fan beams", study7/study8).

Geometry -- the annulus lives in the SAME pixel index space as the image:

* pixel ``p = n_grid/2 + i`` for beam offset ``i in [-H, H]``, ``H = floor(r10)`` (230);
* EW beam ``i`` (EW arm, resolves u) is image COLUMN offset ``i`` (candidate ``m``);
  NS beam ``j`` (NS arm, resolves v) is image ROW offset ``j`` (candidate ``l``) --
  ``decode_topk``'s ``(l, m) = divmod(pixel, N)`` = (row, column), checked against the
  box detector by tests/x2/test_annulus.py;
* annulus pixels: ``i^2 + j^2 <= r10^2`` and at least one axis outside the box
  (offsets ``box_lo..box_hi`` = -125..124). Candidates carry ordinary pixel numbers,
  which may be < 0 or >= n_grid, and :data:`~.candidates.ANNULUS_FLAG`.

R1 inputs (:func:`build_annulus_inputs`): the intra-arm redundancy classes of the
baselines value map (every member baseline has both antennas on the EW arm, resp. the NS
arm; 69 + 34 classes for the production array) per stream, each placed on a 1-D grid of
``n1`` = 2048 cells at the image's 45" output sampling (1-D cell = ``cell_lambda * N /
n1``) at the nearest cell to its exact u (EW) or v (NS) -- the ``_cells`` convention: F20
negation, class-mean E/N, sub-band centre frequency -- folded to the ``k >= 0`` half-line
(conj) for a c2r FFT. The result is an :class:`~.csr.OwnerCsr` whose "cells" are the
active 1-D cells of both arms (``cell_u = 0``, ``cell_w = k``), so the production staged
K1 runs it unchanged with the box's decode constants and natural weights (``c_v``,
``w_v``): per cell ``0.5 (-1)^k sum(value or conj)``. The ``(-1)^k`` checkerboard puts beam
offset ``i`` at irfft output index ``n1/2 + i`` (a contiguous slice).

R2 beams: K1 -> ``irfft(n=n1)`` of the half-line spectra -> offsets -H..H ->
``/ sigma_arm`` (expected per-arm beam noise from the value sigmas) -> fp16 beam ring
``[R_img, F, 2, NB]`` (``NB = 2H + 1``), the box image ring's rows and depth. Only NB of
the n1 outputs are kept, so the GPU computes them as one fp16 tensor-core GEMM per arm
(:func:`beam_gemm_weights`: the irfft rows of the kept offsets, ``1 / sigma_arm`` folded
in) instead of scatter + FFT; the twin (:func:`beams_from_uv_np`) is the fp64 irfft.

R3 normalisation: Layer-1 per (fine DM, arm) = clipped std of a fixed subsample of the
cycle's new rows (same_cycle, floored at ``layer1_floor``); Layer-2 per (arm, filter) =
:class:`~dsart.noise_norm.layer2.Layer2State` over ``2 K`` kernels (seeds / floors of the
production bank, EMA tau 30 s, burn-in -> NOISE_WARMUP_FLAG).

R4 detector (:func:`annulus_detect_twin` / :func:`annulus_detect_cuda`, bit-identical):
the production filter bank along time on every beam (K3b's lag-set running sums, per
64-centre chunk), ``E_i = filt(E beam i) / s_k(EW)``, ``N_j`` likewise, and the pair
statistic ``S_ij = (a E_i + b N_j) / sqrt(a^2 + b^2)`` with ``a^2``, ``b^2`` the arms'
summed contribution counts (natural weighting). For every (t, k, EW beam i) the best
allowed j is a prefix max over ``|j|`` per side (disc limit ``|j| <= r_i``; ``j`` outside
the box rows when ``i`` is inside the box columns). Output per (64-centre chunk, fine DM,
EW beam): the max with packed ``(j << 16) | (t << 8) | k``. Decode: the box's top-k /
threshold / merge-radius rules (:func:`.candidates.decode_topk`).

R5 modes (``EngineConfig.annulus_mode``): ``shadow`` detects, logs (node log + JSONL under
``EngineConfig.annulus_dir``) and counts (:meth:`AnnulusEngine.status`), never emitting;
``emit`` also appends the candidates to the DM's cycle result (C1).

Peak S/N of the co-add at a beam centre = ``sqrt(a^2 + b^2) / sqrt(sum n)`` = 0.710 of the
full image (natural weighting); a source lights its EW row at ``a^2/(a^2+b^2)`` = 0.64 and
its NS column at 0.36 of its peak (the cross response).
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .candidates import ANNULUS_FLAG, NOISE_WARMUP_FLAG, PARTIAL_FANIN_FLAG, Candidate2x, decode_topk
from .csr import OwnerCsr, _pid

__all__ = [
    "R10_PX",
    "AnnulusInputs",
    "build_annulus_inputs",
    "with_annulus",
    "point_source_stream_values",
    "beams_from_uv_np",
    "annulus_detect_twin",
    "annulus_detect_cuda",
    "pair_bruteforce",
    "decode_annulus",
    "AnnulusEngine",
]

_LOG = logging.getLogger(__name__)

#: 10 % point of the primary beam in 45" pixels: 0.5 * FWHM * sqrt(log2 10), FWHM = 1.2
#: lambda / D at 1405 MHz (study7: 2.88 deg).
R10_PX = 230.4
_CHUNK = 64
_SUB = 4                     # centres per pair phase in the CUDA kernel (shared memory)
_ARM_SPLIT_M = 3.0           # |N| < 3 m: EW arm (study7; the junction antenna counts as EW)


# ---------------------------------------------------------------------------------------
# R1: inputs
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class AnnulusInputs:
    """Static annulus inputs (one per value map; DM-independent).

    ``csr`` is K1-compatible (``n_grid`` = ``n1``; cells sorted (arm, k)); ``cell_arm`` /
    ``cell_k`` map each cell to its arm (0 EW, 1 NS) and half-line index. ``sigma_arm``:
    expected std of the raw irfft beam of each arm (value noise ``value_sigma``).
    ``r_tab[q]``: disc limit ``floor(sqrt(r^2 - i^2))`` of EW beam ``q = i + H``;
    ``var_tab[q]`` 1 when EW beam q is inside the box's columns (NS beams must then be
    outside the box rows: ``j >= jp0`` or ``j <= -jn0``)."""

    n_grid: int
    n1: int
    r_px: float
    H: int
    box_lo: int
    box_hi: int
    full_disc: bool
    csr: OwnerCsr
    cell_arm: np.ndarray
    cell_k: np.ndarray
    sigma_arm: np.ndarray
    a2: float
    b2: float
    n_total: float
    n_ant: tuple
    n_class: tuple
    n_dropped: int
    r_tab: np.ndarray
    var_tab: np.ndarray
    jp0: int
    jn0: int
    pattern_id: str

    @property
    def NB(self) -> int:
        return 2 * self.H + 1

    @property
    def n_half(self) -> int:
        return self.n1 // 2 + 1

    @property
    def aw(self) -> float:
        return float(np.float32(math.sqrt(self.a2) / math.sqrt(self.a2 + self.b2)))

    @property
    def bw(self) -> float:
        return float(np.float32(math.sqrt(self.b2) / math.sqrt(self.a2 + self.b2)))

    @property
    def expected_ratio(self) -> float:
        """Co-add peak S/N / full-image S/N at a beam centre (natural weighting)."""
        return math.sqrt((self.a2 + self.b2) / self.n_total)

    @property
    def cell_flat(self) -> np.ndarray:
        """``[A1]`` index into the ``[2, n1/2 + 1]`` half spectra."""
        return (self.cell_arm.astype(np.int64) * self.n_half + self.cell_k).astype(np.int64)

    def allowed(self) -> np.ndarray:
        """``[NB (EW i), NB (NS j)]`` bool: pixel (row j, column i) is searched."""
        o = np.arange(-self.H, self.H + 1)
        i, j = o[:, None], o[None, :]
        disc = np.abs(j) <= self.r_tab[:, None]
        if self.full_disc:
            return disc
        inbox = ((i >= self.box_lo) & (i <= self.box_hi) & (j >= self.box_lo) & (j <= self.box_hi))
        return disc & ~inbox

    def n_pixels(self) -> int:
        return int(self.allowed().sum())

    def summary(self) -> dict:
        return dict(n1=self.n1, r_px=self.r_px, H=self.H, box=(self.box_lo, self.box_hi),
                    full_disc=self.full_disc, n_active=self.csr.n_active,
                    n_entries=self.csr.n_entries, n_ant=self.n_ant, n_class=self.n_class,
                    a2=self.a2, b2=self.b2, expected_ratio=self.expected_ratio,
                    n_pixels=self.n_pixels(), n_dropped=self.n_dropped,
                    pattern_id=self.pattern_id)


def _stream_lambda(vmap, s: int) -> float:
    """Sub-band centre wavelength (m) of stream ``s`` -- build_value_map's ``nu_c``."""
    from dsart.grid.baseline_grid import _chgroup_nu_GHz
    from dsart.grid.sparsity_pattern import SPEED_OF_LIGHT_M_PER_S

    sv = vmap.streams[s]
    nu = _chgroup_nu_GHz(int(sv.chgroup), int(vmap.chan_sum_factor))
    per = vmap.nchan_eff // int(vmap.n_sub)
    sb = int(sv.sub_band)
    nu_c = float(np.array([nu[sb * per:(sb + 1) * per].mean()])[0])
    return SPEED_OF_LIGHT_M_PER_S / (nu_c * 1e9)


def _class_arms(vmap, arm_split_m: float) -> tuple:
    """Per redundancy class: 0 EW-EW, 1 NS-NS, -1 otherwise (any member off the arm);
    plus the antenna counts per arm."""
    c = vmap.classes
    e = np.asarray(vmap._inputs["antpos_e"], dtype=np.float64)
    n = np.asarray(vmap._inputs["antpos_n"], dtype=np.float64)
    core = np.zeros(e.shape[0], dtype=bool)
    core[np.unique(np.concatenate([c.ant_a, c.ant_b]))] = True
    ew = core & (np.abs(n) < float(arm_split_m))
    ns = core & ~ew
    ae, be = ew[c.ant_a], ew[c.ant_b]
    an, bn = ns[c.ant_a], ns[c.ant_b]
    arm_bl = np.where(ae & be, 0, np.where(an & bn, 1, -1))
    arm = np.full(c.n_class, -2, dtype=np.int64)
    for kk in range(c.n_kept):
        cl = int(c.bl_class[kk])
        a = int(arm_bl[kk])
        if arm[cl] == -2:
            arm[cl] = a
        elif arm[cl] != a:
            arm[cl] = -1
    arm[arm == -2] = -1
    return arm, (int(ew.sum()), int(ns.sum()))


def build_annulus_inputs(vmap, inp, *, n1: int = 2048, r_px: Optional[float] = None,
                         box: Optional[tuple] = None, full_disc: bool = False,
                         arm_split_m: float = _ARM_SPLIT_M) -> AnnulusInputs:
    """R1: the annulus inputs from the baselines value map ``vmap`` and the box's
    ``DmInputs`` ``inp`` (same streams / values / decode constants).

    ``box``: searched box in pixels (default ``(3, N - 4)``); ``full_disc`` (tests):
    search the whole disc, box included."""
    if getattr(vmap, "kind", None) != "baselines" or vmap.classes is None:
        raise ValueError("the annulus needs the baselines corner-turn format (exact class uv)")
    N = int(vmap.n_grid)
    n1 = int(n1)
    if n1 % 2 or n1 < 4:
        raise ValueError(f"n1={n1} must be even")
    r = float(R10_PX if r_px is None else r_px)
    H = int(math.floor(r + 1e-9))
    if not (1 <= H < n1 // 2) or 2 * (2 * H + 1) > 1024:
        raise ValueError(f"disc radius {r} px: need 1 <= H < n1/2 and 2(2H+1) <= 1024")
    lo_pix, hi_pix = (3, N - 4) if box is None else (int(box[0]), int(box[1]))
    box_lo, box_hi = lo_pix - N // 2, hi_pix - N // 2
    cell1 = float(vmap.cell_lambda) * N / n1
    arm_cls, n_ant = _class_arms(vmap, arm_split_m)
    uvw = vmap.classes.class_uvw_m
    nh = n1 // 2
    keys, sts, vals, cjs = [], [], [], []
    a2 = b2 = 0.0
    n_drop = 0
    S = len(vmap.streams)
    vsig = inp.value_sigma
    if vsig is None:
        w = inp.weights()
        vsig = [np.asarray(inp.c_v[s], dtype=np.float64) * w[s] for s in range(S)]
    for s, sv in enumerate(vmap.streams):
        lam = _stream_lambda(vmap, s)
        cid = np.asarray(sv.class_id, dtype=np.int64)
        arm = arm_cls[cid]
        nv = np.asarray(sv.n_contrib, dtype=np.float64)
        for a in (0, 1):
            vsel = np.nonzero(arm == a)[0]
            if vsel.size == 0:
                continue
            x = -uvw[cid[vsel], a] / lam / cell1       # F20 negation; a=0: E -> u, a=1: N -> v
            k = np.rint(x).astype(np.int64)
            ok = np.abs(k) <= nh
            n_drop += int((~ok).sum())
            vsel, k = vsel[ok], k[ok]
            if a == 0:
                a2 += float(nv[vsel].sum())
            else:
                b2 += float(nv[vsel].sum())
            d = k >= 0
            m = k <= 0
            for sel, kk, cj in ((d, k, 0), (m, -k, 1)):
                keys.append(a * (nh + 1) + kk[sel])
                sts.append(np.full(int(sel.sum()), s, dtype=np.int64))
                vals.append(vsel[sel])
                cjs.append(np.full(int(sel.sum()), cj, dtype=np.int64))
    if not keys:
        raise ValueError("no intra-arm classes in the value map")
    key = np.concatenate(keys)
    st = np.concatenate(sts)
    val = np.concatenate(vals)
    cj = np.concatenate(cjs)
    order = np.lexsort((val, cj, st, key))
    key, st, val, cj = key[order], st[order], val[order], cj[order]
    starts = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1])
    ptr = np.concatenate([starts, [key.size]]).astype(np.int32)
    ckey = key[starts]
    cell_arm = (ckey // (nh + 1)).astype(np.int8)
    cell_k = (ckey % (nh + 1)).astype(np.int32)
    n_values = np.array([int(sv.n_values) for sv in vmap.streams], dtype=np.int32)
    pid = _pid("annulus-v1", n1, r, lo_pix, hi_pix, bool(full_disc), float(arm_split_m),
               f"{int(vmap.pattern_id):016x}")
    csr = OwnerCsr(n_grid=n1, n_stream=S, n_values=n_values,
                   cell_u=np.zeros(ckey.size, dtype=np.int32), cell_w=cell_k.copy(),
                   cell_ptr=ptr, ent_stream=st.astype(np.int32), ent_value=val.astype(np.int32),
                   ent_conj=cj.astype(np.int8), pattern_id=pid, fold="col")
    # expected raw beam std per arm (expected_image_sigma's argument, 1-D)
    var = np.zeros(2)
    for c in range(ckey.size):
        acc = 0.0
        for e in range(ptr[c], ptr[c + 1]):
            sg = float(vsig[st[e]][val[e]])
            acc += 0.25 * sg * sg
        fac = 2.0 if cell_k[c] in (0, nh) else 4.0
        var[int(cell_arm[c])] += fac * acc
    sigma_arm = np.sqrt(var) / n1
    if not np.all(sigma_arm > 0):
        raise ValueError(f"an arm has no values (sigma {sigma_arm})")
    o = np.arange(-H, H + 1)
    r_tab = np.floor(np.sqrt(np.maximum(r * r - o.astype(np.float64) ** 2, 0.0)) + 1e-9).astype(np.int32)
    r_tab = np.minimum(r_tab, H)
    var_tab = (np.zeros(o.size, dtype=np.int8) if full_disc
               else ((o >= box_lo) & (o <= box_hi)).astype(np.int8))
    jp0, jn0 = box_hi + 1, -box_lo + 1
    if not full_disc and (jp0 > H or jn0 > H):
        raise ValueError(f"disc radius {r} px does not reach outside the box")
    n_cls = tuple(int(np.count_nonzero(arm_cls == a)) for a in (0, 1))
    return AnnulusInputs(
        n_grid=N, n1=n1, r_px=r, H=H, box_lo=int(box_lo), box_hi=int(box_hi),
        full_disc=bool(full_disc), csr=csr, cell_arm=cell_arm, cell_k=cell_k,
        sigma_arm=sigma_arm, a2=a2, b2=b2, n_total=float(sum(float(np.sum(sv.n_contrib))
                                                             for sv in vmap.streams)),
        n_ant=n_ant, n_class=n_cls, n_dropped=n_drop, r_tab=r_tab, var_tab=var_tab,
        jp0=int(jp0), jn0=int(jn0), pattern_id=pid)


def with_annulus(inp, vmap, *, n1: int = 2048, r_px: Optional[float] = None, **kw):
    """``inp`` (``DmInputs``) with ``annulus`` set (the wiring helper for the service:
    ``inp = with_annulus(inp, vm, n1=cfg.annulus_n1, r_px=cfg.annulus_r_px)``)."""
    return replace(inp, annulus=build_annulus_inputs(vmap, inp, n1=n1, r_px=r_px, **kw))


def point_source_stream_values(vmap, x_pix: float, y_pix: float, *, amp: float = 1.0) -> list:
    """Per stream ``[V]`` complex WIRE values (normalised by 1/sqrt(n), unit noise) of a
    point source imaging at column ``x_pix`` / row ``y_pix`` (fractional allowed), through
    the exact class geometry at the sub-band centre: ``amp sqrt(n) exp(-2 pi i (v_c y' +
    u_c x') / N)`` with ``(u_c, v_c)`` the class's F20-negated uv in box cells and
    ``(y', x')`` the offsets from pixel N/2 (``search2x_ref.point_source_values``' sign)."""
    N = int(vmap.n_grid)
    uvw = vmap.classes.class_uvw_m
    out = []
    for s, sv in enumerate(vmap.streams):
        lam = _stream_lambda(vmap, s)
        cid = np.asarray(sv.class_id, dtype=np.int64)
        uc = -uvw[cid, 0] / lam / float(vmap.cell_lambda)
        vc = -uvw[cid, 1] / lam / float(vmap.cell_lambda)
        ph = -2.0 * np.pi * (vc * (y_pix - N // 2) + uc * (x_pix - N // 2)) / N
        out.append(amp * np.sqrt(np.asarray(sv.n_contrib, dtype=np.float64)) * np.exp(1j * ph))
    return out


# ---------------------------------------------------------------------------------------
# R2: beams
# ---------------------------------------------------------------------------------------
def beams_from_uv_np(uv: np.ndarray, ann: AnnulusInputs) -> np.ndarray:
    """``uv [B, A1]`` complex (K1 output with the annulus CSR) -> ``[B, 2, NB]`` float32
    beams in sigma units (offsets -H..H; beam offset i at irfft index n1/2 + i)."""
    B = uv.shape[0]
    Hh = np.zeros((B, 2 * ann.n_half), dtype=np.complex128)
    Hh[:, ann.cell_flat] = uv
    x = np.fft.irfft(Hh.reshape(B, 2, ann.n_half), n=ann.n1, axis=-1).astype(np.float32)
    c = ann.n1 // 2
    inv = (1.0 / ann.sigma_arm).astype(np.float32)
    return x[:, :, c - ann.H:c + ann.H + 1] * inv[None, :, None]


_GEMM_SX = 1.0 / 16.0        # uv prescale before fp16 (headroom: |uv| up to ~1e6)
_ROWS_PER_GEMM = 192         # GPU imaging batch (rows; F * rows GEMM rows)


def _pad8(n: int) -> int:
    return -(-int(n) // 8) * 8


def beam_gemm_weights(ann: AnnulusInputs, *, sx: float = 1.0, nb_pad: Optional[int] = None) -> dict:
    """R2 as a GEMM: the real ``[2 A_arm, NB]`` matrices ``W_arm`` with
    ``beams[:, arm] = uv_arm @ W_arm / sx`` for ``uv_arm`` the arm's K1 cells as
    interleaved (re, im) columns -- exactly :func:`beams_from_uv_np` (irfft discards the
    imaginary part at k = 0 and n1/2). Rows are zero-padded to multiples of 8 and columns
    to ``nb_pad`` (tensor-core shapes). Returns ``W`` (two float64 arrays), ``e2`` (2
    A_ew: uv columns of the EW arm), ``k0p`` / ``k1p`` (padded row counts), ``nbp``."""
    N, nh, NB = ann.n1, ann.n1 // 2, ann.NB
    nbp = int(nb_pad if nb_pad is not None else _pad8(NB))
    if nbp < NB:
        raise ValueError(f"nb_pad={nbp} < NB={NB}")
    arm = ann.cell_arm.astype(np.int64)
    if np.any(np.diff(arm) < 0):
        raise ValueError("cells must be sorted by arm")
    i = np.arange(-ann.H, ann.H + 1, dtype=np.float64)
    Ws = []
    for a in (0, 1):
        k = ann.cell_k[arm == a].astype(np.float64)[:, None]
        edge = (k == 0) | (k == nh)
        w = np.where(edge, 1.0, 2.0) / (N * float(ann.sigma_arm[a]) * float(sx))
        th = 2.0 * np.pi * np.mod(k * (nh + i[None, :]), N) / N
        W = np.zeros((_pad8(2 * k.shape[0]), nbp))
        W[0:2 * k.shape[0]:2, :NB] = w * np.cos(th)
        W[1:2 * k.shape[0]:2, :NB] = np.where(edge, 0.0, -w * np.sin(th))
        Ws.append(W)
    return dict(W=Ws, e2=2 * int(np.count_nonzero(arm == 0)), k0p=Ws[0].shape[0],
                k1p=Ws[1].shape[0], nbp=nbp)


_IMG_SRC = r"""
#include <cuda_fp16.h>
extern "C" __global__ void ann_pack16(const float* __restrict__ uv, __half* __restrict__ u16,
                                      int A2, int E2, int K0p, int LDA, float sx)
{
    /* row b = blockIdx.y: u16[b, 0:E2] = uv[b, 0:E2]; u16[b, K0p:K0p + A2 - E2] =
       uv[b, E2:A2]; zero elsewhere; scaled by sx, round-to-nearest fp16 */
    const long long b = blockIdx.y;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < LDA; j += gridDim.x * blockDim.x) {
        int s = (j < E2) ? j : ((j >= K0p) ? j - K0p + E2 : -1);
        if (s >= A2) s = -1;
        const float v = (s >= 0) ? uv[b * A2 + s] : 0.0f;
        u16[b * LDA + j] = __float2half_rn(v * sx);
    }
}

extern "C" __global__ void ann_ring_write(const __half* __restrict__ g, __half* __restrict__ ring,
                                          int F, int n, int NB, int NBP, int R, int s0)
{
    /* g [2, F * n, NBP] (GEMM rows f * n + t) -> ring[(s0 + t) % R][f][arm][0:NB] */
    const int t = blockIdx.y, f = blockIdx.z;
    const int sl = (s0 + t) % R;
    const long long B = (long long)F * n;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < 2 * NB; e += gridDim.x * blockDim.x) {
        const int arm = e >= NB, q = e - arm * NB;
        ring[(((long long)sl * F + f) * 2 + arm) * NB + q] =
            g[((long long)arm * B + (long long)f * n + t) * NBP + q];
    }
}
"""
_IMG_MOD: dict = {}


def _img_kernels():
    if "k" not in _IMG_MOD:
        import cupy as cp
        mod = cp.RawModule(code=_IMG_SRC, backend="nvrtc", options=("--std=c++14",))
        _IMG_MOD["k"] = (mod.get_function("ann_pack16"), mod.get_function("ann_ring_write"))
    return _IMG_MOD["k"]


# ---------------------------------------------------------------------------------------
# R4: detector (numpy twin)
# ---------------------------------------------------------------------------------------
def _prefix_max(v: np.ndarray) -> tuple:
    """Running max along the last axis + index of its FIRST occurrence (strict >)."""
    if v.shape[-1] == 0:
        return v, np.zeros(v.shape, dtype=np.int64)
    pm = np.maximum.accumulate(v, axis=-1)
    new = np.ones(v.shape, dtype=bool)
    new[..., 1:] = pm[..., 1:] > pm[..., :-1]
    ar = np.broadcast_to(np.arange(v.shape[-1]), v.shape)
    idx = np.maximum.accumulate(np.where(new, ar, 0), axis=-1)
    return pm, idx


class _PairTables:
    """Gather tables of the prefix-max pair search (shared by twin and tests)."""

    def __init__(self, ann: AnnulusInputs) -> None:
        H, jp0, jn0 = ann.H, ann.jp0, ann.jn0
        n_pa, n_po = H + 1, max(0, H - jp0 + 1)
        n_na, n_no = H, max(0, H - jn0 + 1)
        self.off = np.cumsum([0, n_pa, n_po, n_na, n_no])        # [pa | po | na | no | -inf]
        self.sentinel = int(self.off[-1])
        # NS beam index q (0..2H) of every scan element
        self.q_of = np.concatenate([H + np.arange(0, H + 1), H + np.arange(jp0, H + 1),
                                    H - np.arange(1, H + 1), H - np.arange(jn0, H + 1),
                                    [-1]]).astype(np.int64)
        r = ann.r_tab.astype(np.int64)
        v = ann.var_tab.astype(bool)
        gp = np.where(v, np.where(r >= jp0, self.off[1] + r - jp0, self.sentinel), self.off[0] + r)
        gn = np.where(v, np.where(r >= jn0, self.off[3] + r - jn0, self.sentinel),
                      np.where(r >= 1, self.off[2] + r - 1, self.sentinel))
        self.gp, self.gn = gp.astype(np.int64), gn.astype(np.int64)
        self.H, self.jp0, self.jn0 = H, jp0, jn0

    def best_j(self, Nh: np.ndarray) -> tuple:
        """``Nh [..., NB]`` (NS beams, s_inv applied) -> per EW beam ``(M, q)``
        ``[..., NB]``: the max over allowed NS beams and its NS beam index (-1: none)."""
        H = self.H
        segs = [Nh[..., H:], Nh[..., H + self.jp0:], Nh[..., H - 1::-1] if H >= 1 else Nh[..., :0],
                Nh[..., H - self.jn0::-1] if H - self.jn0 >= 0 else Nh[..., :0]]
        pms, ids = [], []
        for k, sgm in enumerate(segs):
            pm, ix = _prefix_max(sgm)
            pms.append(pm)
            ids.append(ix + self.off[k])
        sh = Nh.shape[:-1]
        pms.append(np.full(sh + (1,), -np.inf, dtype=Nh.dtype))
        ids.append(np.full(sh + (1,), self.sentinel, dtype=np.int64))
        C = np.concatenate(pms, axis=-1)
        I = np.concatenate(ids, axis=-1)
        Mp, Mn = C[..., self.gp], C[..., self.gn]
        Ip, In = I[..., self.gp], I[..., self.gn]
        take_n = Mn > Mp
        M = np.where(take_n, Mn, Mp)
        q = self.q_of[np.where(take_n, In, Ip)]
        return M, q


def annulus_detect_twin(ring: np.ndarray, *, ring_row0: int, c_first: int, n_c: int,
                        sigma_inv: np.ndarray, s_inv: np.ndarray, bank, ann: AnnulusInputs,
                        clip: float = 250.0, chunk: int = _CHUNK,
                        tap_beams: Optional[np.ndarray] = None) -> tuple:
    """Numpy twin of the annulus detector (bit-identical to :func:`annulus_detect_cuda`).

    ``ring [R, F, 2, NB]`` float16 beams (absolute row ``r`` in slot ``(r - ring_row0) %
    R``); centres ``[c_first, c_first + n_c)``; ``sigma_inv [F, 2]`` Layer-1;
    ``s_inv [2, K]`` Layer-2. Per filter, per 64-centre chunk, K3b's lag-set running sums
    from a zero state ``L - 1`` centres before the chunk (rows before ``c_lo - a`` read 0:
    exact, no cross-chunk state). Returns ``(best [n_ch, F, NB] f32, pk [n_ch, F, NB] i32,
    beste [n_ch, F, NB] f32, taps [2, K, F, n_tap, n_c] f32 | None)``; ``pk = (q_ns << 16)
    | (t_in_chunk << 8) | k``."""
    R, F, two, NB = ring.shape
    if two != 2 or NB != ann.NB:
        raise ValueError(f"ring {ring.shape} vs NB {ann.NB}")
    if n_c % chunk:
        raise ValueError(f"n_c={n_c} not a multiple of chunk={chunk}")
    n_ch = n_c // chunk
    K = len(bank)
    si = np.repeat(np.asarray(sigma_inv, dtype=np.float32).reshape(F, 2), NB, axis=1)  # [F, 2NB]
    sk = np.asarray(s_inv, dtype=np.float32).reshape(2, K)
    clip32 = np.float32(clip)
    aw, bw = np.float32(ann.aw), np.float32(ann.bw)
    tabs = _PairTables(ann)
    best = np.full((n_ch, F, NB), -np.inf, dtype=np.float32)
    pk = np.zeros((n_ch, F, NB), dtype=np.int32)
    beste = np.zeros((n_ch, F, NB), dtype=np.float32)
    taps = None
    if tap_beams is not None:
        tap_beams = np.asarray(tap_beams, dtype=np.int64)
        taps = np.zeros((2, K, F, tap_beams.size, n_c), dtype=np.float32)
    c_lo = c_first + chunk * np.arange(n_ch, dtype=np.int64)            # [n_ch]
    flat = ring.reshape(R, F, 2 * NB)
    zero = np.zeros((n_ch, F, 2 * NB), dtype=np.float32)

    def xs_at(rows: np.ndarray, rs: np.ndarray) -> np.ndarray:
        x = flat[np.mod(rows - ring_row0, R)].astype(np.float32)          # [n_ch, F, 2NB]
        y = np.minimum(np.maximum(x * si[None], -clip32), clip32)
        return np.where((rows < rs)[:, None, None], zero, y)

    for k, flt in enumerate(bank.filters):
        ls = flt.lag_sets()
        state = {(jj, o): np.zeros((n_ch, F, 2 * NB), dtype=np.float32)
                 for jj in range(len(ls)) for o in ls[jj]}
        rs = c_lo - flt.a
        for tau in range(-(flt.length - 1), chunk):
            e = c_lo + tau + flt.d
            if not flt.stages:
                score = xs_at(e, rs)
            else:
                L1 = flt.stages[0]
                for o in ls[0]:
                    state[(0, o)] = (state[(0, o)] + xs_at(e - o, rs)) - xs_at(e - o - L1, rs)
                for jj in range(1, flt.order):
                    Lj = flt.stages[jj]
                    for o in ls[jj]:
                        state[(jj, o)] = (state[(jj, o)] + state[(jj - 1, o)]) - state[(jj - 1, o + Lj)]
                score = state[(flt.order - 1, 0)]
            if tau < 0:
                continue
            if taps is not None:
                for arm in (0, 1):
                    tv = taps[arm, k]                                     # [F, NT, n_c] view
                    tv[:, :, chunk * np.arange(n_ch) + tau] = \
                        np.moveaxis(score[:, :, arm * NB + tap_beams], 0, -1)
            Eh = score[:, :, :NB] * sk[0, k]
            Nh = score[:, :, NB:] * sk[1, k]
            M, q = tabs.best_j(Nh)
            S = aw * Eh + bw * M
            better = (S > best) & (q >= 0)
            best = np.where(better, S, best)
            pk = np.where(better, ((q << 16) | (tau << 8) | k).astype(np.int32), pk)
            beste = np.where(better, Eh, beste)
    return best, pk, beste, taps


def pair_bruteforce(Eh: np.ndarray, Nh: np.ndarray, ann: AnnulusInputs) -> tuple:
    """Reference for the pair search: ``Eh, Nh [..., NB]`` -> ``(S [..., NB], q [..., NB])``
    = max over ALL allowed (i, j) of ``aw E_i + bw N_j`` (first j on ties, positive side
    scanned first as in the prefix search is NOT assumed: ties broken by the larger S then
    the scan order of :class:`_PairTables`)."""
    allowed = ann.allowed()                                              # [i, j]
    aw, bw = np.float32(ann.aw), np.float32(ann.bw)
    S = aw * Eh[..., :, None] + bw * Nh[..., None, :]                     # [..., i, j]
    S = np.where(allowed, S, -np.inf)
    q = np.argmax(S, axis=-1)
    return np.max(S, axis=-1), np.where(np.isfinite(np.max(S, axis=-1)), q, -1)


# ---------------------------------------------------------------------------------------
# R4: detector (CUDA, NVRTC)
# ---------------------------------------------------------------------------------------
# Two kernels per DM-cycle:
#   ann_norm   -- the cycle's input rows, normalised and clipped exactly as the twin's
#                 ``xs`` (``clip(fl32(x16) * sigma_inv[f, arm])``), into a LINEAR fp32
#                 buffer (no ring wrap, no per-load scaling in the hot loop);
#   ann_detect -- one block per (64-centre chunk, fine DM), one thread per beam (both
#                 arms): per filter the lag-set running sums (each distinct row offset
#                 loaded once per centre), every SUB centres a pair phase (16 warps scan
#                 the NS prefix maxima conflict-free, the EW threads update their chunk max).
_CUDA_HEAD = r"""
#include <cuda_fp16.h>
#define NEG_INF __int_as_float(0xff800000)

extern "C" __global__ void ann_norm(const __half* __restrict__ ring, const float* __restrict__ sigma_inv,
                                    float* __restrict__ xn, int F, int R, long long row_lo, int n_rows,
                                    float clip)
{
    /* xn[(r * F + f) * 2NB + b] = clip(ring[slot(row_lo + r)][f][b] * sigma_inv[f][arm(b)]) */
    const long long n = (long long)n_rows * F * 2 * NB;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        const int b = (int)(i % (2 * NB));
        const long long rf = i / (2 * NB);
        const int f = (int)(rf % F);
        const long long r = rf / F;
        long long sl = (row_lo + r) % R; if (sl < 0) sl += R;
        const float x = __half2float(ring[(sl * F + f) * 2 * NB + b]);
        xn[i] = fminf(fmaxf(__fmul_rn(x, sigma_inv[f * 2 + (b >= NB)]), -clip), clip);
    }
}
"""

_CUDA_PAIR = r"""
__device__ __forceinline__ void ann_comb(float& m, int& j, float pm, int pj)
{
    /* (pm, pj) is EARLIER in scan order: it wins ties; j < 0 = empty */
    if (pj >= 0 && (j < 0 || !(m > pm))) { m = pm; j = pj; }
}

__device__ __forceinline__ void ann_scan(float (*Zs)[2 * NB], float (*Pv)[4][H + 1],
                                         short (*Pj)[4][H + 1], int tt, int var, int lane)
{
    /* var 0: j = 0..H; 1: j = JP0..H; 2: j = -1..-H; 3: j = -JN0..-H (NS beam q = H + j);
       rounds of 32 consecutive elements (conflict-free), warp max-scan + carry */
    int len, base, dir;
    if (var == 0) { len = H + 1; base = H; dir = 1; }
    else if (var == 1) { len = H - JP0 + 1; base = H + JP0; dir = 1; }
    else if (var == 2) { len = H; base = H - 1; dir = -1; }
    else { len = H - JN0 + 1; base = H - JN0; dir = -1; }
    float cm = NEG_INF; int cj = -1;
    for (int r0 = 0; r0 < len; r0 += 32) {
        const int e = r0 + lane;
        float m = NEG_INF; int j = -1;
        if (e < len) { j = base + dir * e; m = Zs[tt][NB + j]; }
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const float pm = __shfl_up_sync(0xffffffffu, m, o);
            const int pj = __shfl_up_sync(0xffffffffu, j, o);
            if (lane >= o) ann_comb(m, j, pm, pj);
        }
        ann_comb(m, j, cm, cj);
        if (e < len) { Pv[tt][var][e] = m; Pj[tt][var][e] = (short)j; }
        cm = __shfl_sync(0xffffffffu, m, 31);
        cj = __shfl_sync(0xffffffffu, j, 31);
    }
}

__device__ __forceinline__ void ann_pair(float (*Zs)[2 * NB], float (*Pv)[4][H + 1],
                                         short (*Pj)[4][H + 1], int b, int lane, int warp,
                                         int rr, int vv, float aw, float bw, int k, int tau0,
                                         float& bst, int& bpk, float& be)
{
    __syncthreads();
    if (warp >= NWARP - 4 * SUB) { const int w = warp - (NWARP - 4 * SUB);
                                   ann_scan(Zs, Pv, Pj, w >> 2, w & 3, lane); }
    __syncthreads();
    if (b < NB) {
#pragma unroll
        for (int tt = 0; tt < SUB; ++tt) {
            float M = NEG_INF; int q = -1;
            if (vv == 0) {
                M = Pv[tt][0][rr]; q = Pj[tt][0][rr];
                if (rr >= 1) { const float v = Pv[tt][2][rr - 1];
                               if (v > M) { M = v; q = Pj[tt][2][rr - 1]; } }
            } else {
                if (rr >= JP0) { M = Pv[tt][1][rr - JP0]; q = Pj[tt][1][rr - JP0]; }
                if (rr >= JN0) { const float v = Pv[tt][3][rr - JN0];
                                 if (q < 0 || v > M) { M = v; q = Pj[tt][3][rr - JN0]; } }
            }
            if (q >= 0) {
                const float E = Zs[tt][b];
                const float S = __fadd_rn(__fmul_rn(aw, E), __fmul_rn(bw, M));
                if (S > bst) { bst = S; bpk = (q << 16) | ((tau0 + tt) << 8) | k; be = E; }
            }
        }
    }
    __syncthreads();
}
"""

_CUDA_KERNEL = r"""
extern "C" __global__ void __launch_bounds__(NWARP * 32) ann_detect(
    const float* __restrict__ xn, const float* __restrict__ s_inv, const int* __restrict__ r_tab,
    const int* __restrict__ var_tab, const int* __restrict__ tap_slot, float* __restrict__ best,
    int* __restrict__ pk, float* __restrict__ beste, float* __restrict__ taps, int F, int n_c,
    float aw, float bw, int NT)
{
    __shared__ float Zs[SUB][2 * NB];
    __shared__ float Pv[SUB][4][H + 1];
    __shared__ short Pj[SUB][4][H + 1];
    const int b = threadIdx.x, lane = b & 31, warp = b >> 5;
    const int ch = blockIdx.x, f = blockIdx.y;
    const bool live = b < 2 * NB;
    const int arm = live ? (b >= NB) : 0;
    const int rstride = F * 2 * NB;                 /* xn row stride (floats) */
    /* xn row 0 is centre-chunk-0 row LO_OFF (c_first + LO_OFF) */
    const float* __restrict__ xb = xn + (long long)(ch * CHUNK - LO_OFF) * rstride + f * 2 * NB
                                   + (live ? b : 0);
    const int tslot = live ? tap_slot[b] : -1;
    float bst = NEG_INF, be = 0.0f;
    int bpk = 0;
    const int rr = (b < NB) ? r_tab[b] : 0;
    const int vv = (b < NB) ? var_tab[b] : 0;
#define XLD(p, tau, thr) (((tau) < (thr)) ? 0.0f : __ldg(p))
#define STORE(score, K_, tau) do { if (live) { \
        Zs[(tau) & (SUB - 1)][b] = __fmul_rn((score), s_inv[arm * KF + (K_)]); \
        if (tslot >= 0) taps[((((long long)(arm * KF + (K_)) * F + f) * NT + tslot) * n_c) \
                             + (long long)ch * CHUNK + (tau)] = (score); } } while (0)
#define PAIR(K_, tau0) ann_pair(Zs, Pv, Pj, b, lane, warp, rr, vv, aw, bw, (K_), (tau0), bst, bpk, be)
FILTERS
    if (b < NB) {
        const long long o = ((long long)ch * F + f) * NB + b;
        best[o] = bst; pk[o] = bpk; beste[o] = be;
    }
}
"""


def _filter_deltas(flt) -> list:
    """Distinct row offsets ``delta`` (row = c + delta, c the centre) read by stage 1."""
    if not flt.stages:
        return [flt.d]
    L1 = flt.stages[0]
    o1 = flt.lag_sets()[0]
    return sorted({flt.d - o for o in o1} | {flt.d - o - L1 for o in o1})


def _row_span(bank, chunk: int = _CHUNK) -> tuple:
    """``(lo_off, hi_off)``: rows ``[c_lo + lo_off, c_lo + chunk - 1 + hi_off]`` cover every
    row any filter of the chunk reads (warm-up included)."""
    lo = min(-(f.length - 1) + min(_filter_deltas(f)) for f in bank.filters)
    hi = max(max(_filter_deltas(f)) for f in bank.filters)
    return int(lo), int(hi)


def _filter_code(k: int, flt) -> str:
    """Unrolled lag-set running sums of one filter (k3b_twin's order, fp32 _rn ops)."""
    L = flt.length
    lines = [f"    {{  /* filter {k}: {flt.name} stages {flt.stages} */"]
    ls = flt.lag_sets()
    names = {}
    for jj, lags in enumerate(ls):
        for o in lags:
            names[(jj, o)] = f"s{jj}_{o}"
    if names:
        lines.append("        float " + ", ".join(f"{v} = 0.0f" for v in names.values()) + ";")
    deltas = _filter_deltas(flt)
    xv = {dl: f"x{'m' if dl < 0 else 'p'}{abs(dl)}" for dl in deltas}
    lines.append(f"        const float* p = xb - ({L - 1}) * rstride;")
    for dl in deltas:
        lines.append(f"        const int o{xv[dl]} = ({dl}) * rstride;")
    lines.append(f"        for (int tau = -{L - 1}; tau < CHUNK; ++tau, p += rstride) {{")
    lines.append("            float score = 0.0f;")
    lines.append("            if (live) {")
    for dl in deltas:
        lines.append(f"                const float {xv[dl]} = XLD(p + o{xv[dl]}, tau, {-flt.a - dl});")
    if not flt.stages:
        lines.append(f"                score = {xv[flt.d]};")
    else:
        L1 = flt.stages[0]
        for o in ls[0]:
            v = names[(0, o)]
            lines.append(f"                {v} = __fsub_rn(__fadd_rn({v}, {xv[flt.d - o]}), "
                         f"{xv[flt.d - o - L1]});")
        for jj in range(1, flt.order):
            Lj = flt.stages[jj]
            for o in ls[jj]:
                v = names[(jj, o)]
                lines.append(f"                {v} = __fsub_rn(__fadd_rn({v}, {names[(jj - 1, o)]}), "
                             f"{names[(jj - 1, o + Lj)]});")
        lines.append(f"                score = {names[(flt.order - 1, 0)]};")
    lines.append("            }")
    lines.append("            if (tau >= 0) {")
    lines.append(f"                STORE(score, {k}, tau);")
    lines.append(f"                if ((tau & (SUB - 1)) == SUB - 1) PAIR({k}, tau - (SUB - 1));")
    lines.append("            }")
    lines.append("        }")
    lines.append("    }")
    return "\n".join(lines)


def _nwarp(ann: AnnulusInputs) -> int:
    return max(4 * _SUB, -(-2 * ann.NB // 32))


def annulus_cuda_source(bank, ann: AnnulusInputs, chunk: int = _CHUNK) -> str:
    lo, _hi = _row_span(bank, chunk)
    defs = (f"#define NB {ann.NB}\n#define H {ann.H}\n#define JP0 {ann.jp0}\n#define JN0 {ann.jn0}\n"
            f"#define SUB {_SUB}\n#define CHUNK {int(chunk)}\n#define KF {len(bank)}\n"
            f"#define LO_OFF ({lo})\n#define NWARP {_nwarp(ann)}\n")
    filt = "\n".join(_filter_code(k, f) for k, f in enumerate(bank.filters))
    return defs + _CUDA_HEAD + _CUDA_PAIR + _CUDA_KERNEL.replace("FILTERS", filt)


_MODS: dict = {}


def _get_kernel(bank, ann: AnnulusInputs, chunk: int = _CHUNK):
    """``(ann_norm, ann_detect)`` compiled for this bank / geometry (NVRTC, cached)."""
    key = (tuple((f.name, f.stages) for f in bank.filters), ann.NB, ann.H, ann.jp0, ann.jn0, int(chunk))
    if key not in _MODS:
        import cupy as cp
        mod = cp.RawModule(code=annulus_cuda_source(bank, ann, chunk), backend="nvrtc",
                           options=("--std=c++14",))
        _MODS[key] = (mod.get_function("ann_norm"), mod.get_function("ann_detect"))
    return _MODS[key]


def annulus_detect_cuda(ring, *, ring_row0: int, c_first: int, n_c: int, sigma_inv, s_inv,
                        bank, ann: AnnulusInputs, dev_tabs: dict, clip: float = 250.0,
                        chunk: int = _CHUNK, stream=None, out: Optional[dict] = None) -> tuple:
    """CUDA launch of the annulus detector on ``ring [R, F, 2, NB]`` float16 (device):
    ``sigma_inv [F, 2]`` / ``s_inv [2, K]`` float32 device tensors; ``dev_tabs``:
    ``r_tab``, ``var_tab``, ``tap_slot`` (int32 device) and ``n_tap``. ``out`` caches the
    output / scratch tensors across calls. Returns ``(best, pk, beste, taps)`` device
    tensors (shapes as the twin)."""
    import cupy as cp
    import torch

    from ...image.tiled_combine_cuda import _ptr

    R, F, two, NB = (int(x) for x in ring.shape)
    if n_c % chunk:
        raise ValueError(f"n_c={n_c} not a multiple of chunk={chunk}")
    n_ch = n_c // chunk
    K = len(bank)
    NT = int(dev_tabs["n_tap"])
    dev = ring.device
    lo, hi = _row_span(bank, chunk)
    n_rows = n_c + hi - lo
    if n_rows * F * 2 * NB >= 2 ** 31:
        raise ValueError(f"normalised buffer {n_rows}x{F}x{2 * NB} too large for 32-bit indexing")
    o = out if out is not None else {}
    if o.get("best") is None or tuple(o["best"].shape) != (n_ch, F, NB):
        o["best"] = torch.empty((n_ch, F, NB), dtype=torch.float32, device=dev)
        o["pk"] = torch.empty((n_ch, F, NB), dtype=torch.int32, device=dev)
        o["beste"] = torch.empty((n_ch, F, NB), dtype=torch.float32, device=dev)
        o["taps"] = torch.empty((2, K, F, max(NT, 1), n_c), dtype=torch.float32, device=dev)
        o["xn"] = torch.empty((n_rows, F, 2 * NB), dtype=torch.float32, device=dev)
    knorm, kdet = _get_kernel(bank, ann, chunk)
    st = cp.cuda.ExternalStream((stream or torch.cuda.current_stream()).cuda_stream)
    with st:
        tot = n_rows * F * 2 * NB
        knorm((min(-(-tot // 256), 65535),), (256,),
              (_ptr(ring), _ptr(sigma_inv), _ptr(o["xn"]), np.int32(F), np.int32(R),
               np.int64(c_first + lo - ring_row0), np.int32(n_rows), np.float32(clip)))
        kdet((n_ch, F), (32 * _nwarp(ann),),
             (_ptr(o["xn"]), _ptr(s_inv), _ptr(dev_tabs["r_tab"]), _ptr(dev_tabs["var_tab"]),
              _ptr(dev_tabs["tap_slot"]), _ptr(o["best"]), _ptr(o["pk"]), _ptr(o["beste"]),
              _ptr(o["taps"]), np.int32(F), np.int32(n_c), np.float32(ann.aw),
              np.float32(ann.bw), np.int32(NT)))
    return o["best"], o["pk"], o["beste"], o["taps"]


# ---------------------------------------------------------------------------------------
# decode
# ---------------------------------------------------------------------------------------
def decode_annulus(vals, idx, pk, beste, *, shape: tuple, ann: AnnulusInputs, c_first: int,
                   chunk: int, bank, threshold: float, spec, half: int, ext_factor: int,
                   radius_t: int, radius_f: int, radius_lm: int, flags: int,
                   max_entries: Optional[int] = None) -> tuple:
    """Top-k of the per-(chunk, fine DM, EW beam) maxima -> ``(candidates, extra)``
    with the box's rules (``decode_topk``) on the (NS beam, EW beam) pixel; ``extra``
    maps ``(t_tier, fdm_local, l, m)`` of each candidate -> (E, N) per-arm S/N
    components. ``max_entries``: decode only the brightest that many above-threshold
    entries (host-time bound in RFI storms; the merge is quadratic in Python)."""
    n_ch, F, NB = shape
    vals = np.asarray(vals, dtype=np.float32).reshape(-1)
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    pk = np.asarray(pk, dtype=np.int64).reshape(-1)
    beste = np.asarray(beste, dtype=np.float32).reshape(-1)
    ok = np.isfinite(vals) & (vals > threshold)
    if not ok.any():
        return [], {}
    vals, idx, pk, beste = vals[ok], idx[ok], pk[ok], beste[ok]
    if max_entries is not None and vals.size > int(max_entries):
        sel = np.lexsort((idx, -vals))[:int(max_entries)]        # decode_topk's order
        vals, idx, pk, beste = vals[sel], idx[sel], pk[sel], beste[sel]
    ci, rem = np.divmod(idx, F * NB)
    f, q = np.divmod(rem, NB)
    qn = pk >> 16
    P = NB * NB
    flat = (ci * F + f) * P + qn * NB + q
    tk = (pk & 0xFFFF).astype(np.int32)
    cands = decode_topk(vals, flat, tk, shape=(n_ch, F, P), c_first=c_first, chunk=chunk,
                        n_grid=NB, bank=bank, threshold=threshold, spec=spec, half=half,
                        ext_factor=ext_factor, radius_t=radius_t, radius_f=radius_f,
                        radius_lm=radius_lm, flags=int(flags) | ANNULUS_FLAG)
    sh = ann.n_grid // 2 - ann.H
    comp = {}
    if cands:
        tt = c_first + ci * chunk + ((pk >> 8) & 0xFF)
        nn = (vals - np.float32(ann.aw) * beste) / np.float32(ann.bw)
        for c in cands:
            j = np.nonzero((tt == c.t_tier) & (f == c.fdm_local) & (qn == c.l) & (q == c.m))[0]
            if j.size:
                comp[(int(c.t_tier), int(c.fdm_local), int(c.l) + sh, int(c.m) + sh)] = (
                    float(beste[j[0]]), float(nn[j[0]]))
    out = [replace(c, l=int(c.l) + sh, m=int(c.m) + sh) for c in cands]
    return out, comp


# ---------------------------------------------------------------------------------------
# R3 + R5: the engine-side runner
# ---------------------------------------------------------------------------------------
class _AnnDm:
    """Per-DM annulus state."""

    def __init__(self, st, ann: AnnulusInputs, eng) -> None:
        import torch

        from ...noise_norm.layer2 import Layer2State
        from .geometry import CYCLE_NATIVE

        cfg = eng.cfg
        spec = st.spec
        self.ann = ann
        self.d = spec.d
        self.F = spec.n_fdm
        self.R = st.R_img
        self.hop = spec.hop
        bank = eng.bank
        self.K = len(bank)
        NB = ann.NB
        M = int(min(cfg.layer1_max_samples, spec.hop * NB))
        rng = np.random.default_rng(cfg.layer1_seed + 7919 * spec.d + 104729)
        self.l1_t = rng.integers(0, spec.hop, size=(self.F, 2, M))
        self.l1_b = rng.integers(0, NB, size=(self.F, 2, M))
        nt = int(min(32, NB))
        self.tap_beams = np.linspace(0, NB - 1, nt).astype(np.int64)
        cad = cfg.layer2_cadence_s or (CYCLE_NATIVE * 32.768e-6)
        floors = (np.tile(bank.layer2_floors, 2) if cfg.layer2_floor is None
                  else float(cfg.layer2_floor))
        self.layer2 = Layer2State(
            n_kernels=2 * self.K, cube_cadence_s=float(cad), tau_s=cfg.layer2_tau_s,
            n_burnin=cfg.layer2_n_burnin, n_kernel_max_t=1, sigma_floor=floors,
            sigma_max_ratio=cfg.layer2_max_ratio, clamp_escape_cubes=cfg.layer2_escape)
        self.layer2._s_k.copy_(torch.as_tensor(np.tile(bank.seeds, 2),
                                               dtype=self.layer2._s_k.dtype))
        self.image_hi: Optional[int] = None
        self.ring = (np.zeros((self.R, self.F, 2, NB), dtype=np.float16)
                     if cfg.backend == "cpu" else None)
        self.ok = False                       # this cycle's phases ran (GPU A -> B -> C)
        self.sigma_last = None
        self.s_k_last = None

    def rows(self, st, k: int) -> tuple:
        t0, t1 = st.spec.cycle_rows(k)
        lo = t0 - st.history
        if self.image_hi is not None and lo <= self.image_hi <= t1:
            lo = max(lo, self.image_hi)
        return t0, t1, lo

    def s_k(self) -> np.ndarray:
        return self.layer2._s_k.detach().cpu().numpy().astype(np.float64).reshape(2, self.K)


class AnnulusEngine:
    """The annulus runner owned by :class:`~.engine.OwnerEngine` (``eng.annulus``).

    Engine hooks (each guarded by ``annulus_mode != "off"`` and per-DM
    ``inp.annulus is not None``; none raises into the cycle):

    * CPU / twin path: :meth:`cpu_dm` after the box's DM-cycle (``_process_dm``);
    * GPU phased path: :meth:`gpu_image` (phase A, after the DM's image launches: K1 +
      FFT into the beam ring + Layer-1 on the device), :meth:`gpu_detect` (phase B, after
      K3b: detector + top-k + Layer-2 sigma, added to the phase-B D2H dict) and
      :meth:`finish` (phase C: Layer-2 update, decode, log / emit).
    """

    MAX_LOG_PER_CYCLE = 32           # JSONL records per cycle (all DMs)
    MAX_NODE_LOG_PER_CYCLE = 3       # node-log lines per cycle (the brightest)
    MAX_DECODE_PER_DM = 64           # above-threshold entries decoded per DM-cycle

    def __init__(self, eng) -> None:
        cfg = eng.cfg
        self.eng = eng
        self.mode = str(cfg.annulus_mode)
        if self.mode not in ("shadow", "emit"):
            raise ValueError(f"annulus_mode={self.mode!r} (off|shadow|emit)")
        self.dir = getattr(cfg, "annulus_dir", None)
        self.dm: Dict[int, _AnnDm] = {}
        for d, st in eng.states.items():
            if st.inp.annulus is not None:
                if st.inp.annulus.n_grid != cfg.n_grid:
                    raise ValueError(f"DM {d}: annulus n_grid {st.inp.annulus.n_grid} != {cfg.n_grid}")
                self.dm[d] = _AnnDm(st, st.inp.annulus, eng)
        self.cycle = None
        self.c_cycle = dict(cands=0, logged=0, max_snr=0.0, ms=0.0)
        self.totals = dict(cands=0, logged=0, errors=0, cycles=0)
        self.last_error: Optional[str] = None
        self.warming = True
        self._gpu = None
        if eng._gpu is not None and self.dm:
            self._gpu_init()

    @classmethod
    def maybe(cls, eng) -> Optional["AnnulusEngine"]:
        if eng.cfg.annulus_mode == "off" or not any(
                st.inp.annulus is not None for st in eng.states.values()):
            return None
        return cls(eng)

    # ------------------------------------------------------------------ bookkeeping
    def _new_cycle(self, k: int) -> None:
        if self.cycle != k:
            self.cycle = k
            self.c_cycle = dict(cands=0, logged=0, max_snr=0.0, ms=0.0)
            self.totals["cycles"] += 1

    def _err(self, where: str, d: int) -> None:
        self.totals["errors"] += 1
        self.last_error = f"{where} d={d}"
        if self.totals["errors"] <= 20 or self.totals["errors"] % 1000 == 0:
            _LOG.warning("annulus %s failed for DM %d (ignored; %d errors)", where, d,
                         self.totals["errors"], exc_info=True)

    def status(self) -> dict:
        """Counters for the mon payload (OPS wires it): mode, last cycle's candidate count
        above threshold / logged / max S/N, totals, warm-up, per-arm Layer-1 sigma
        medians, errors."""
        sig = [x.sigma_last for x in self.dm.values() if x.sigma_last is not None]
        any_ann = next(iter(self.dm.values())).ann if self.dm else None
        return dict(
            mode=self.mode, n_dm=len(self.dm), cycle=self.cycle,
            cands_cycle=int(self.c_cycle["cands"]), logged_cycle=int(self.c_cycle["logged"]),
            max_snr_cycle=float(self.c_cycle["max_snr"]), host_ms_cycle=float(self.c_cycle["ms"]),
            cands_total=int(self.totals["cands"]), logged_total=int(self.totals["logged"]),
            cycles=int(self.totals["cycles"]), errors=int(self.totals["errors"]),
            last_error=self.last_error, warming=bool(self.warming),
            sigma_l1_med=([float(np.median([s[:, a] for s in sig])) for a in (0, 1)]
                          if sig else None),
            expected_ratio=(any_ann.expected_ratio if any_ann else None),
            n_pixels=(any_ann.n_pixels() if any_ann else None),
            jsonl=self._jsonl_path(),
        )

    def _jsonl_path(self) -> Optional[str]:
        if not self.dir:
            return None
        return str(Path(self.dir) / f"annulus_half{int(self.eng.plan.half)}.jsonl")

    def _record(self, st, k: int, cands: List[Candidate2x], comp: dict, res) -> None:
        if not cands:
            return
        self.c_cycle["cands"] += len(cands)
        self.totals["cands"] += len(cands)
        self.c_cycle["max_snr"] = max(self.c_cycle["max_snr"], max(c.snr for c in cands))
        room = self.MAX_LOG_PER_CYCLE - self.c_cycle["logged"]
        keep = sorted(cands, key=lambda c: -c.snr)[:max(0, room)]
        if not keep:
            return
        self.c_cycle["logged"] += len(keep)
        self.totals["logged"] += len(keep)
        lines = []
        n_node = self.MAX_NODE_LOG_PER_CYCLE - (self.c_cycle["logged"] - len(keep))
        for ic, c in enumerate(keep):
            e, n = comp.get((c.t_tier, c.fdm_local, c.l, c.m), (None, None))
            rec = dict(utc=time.time(), mode=self.mode, half=int(c.half), cycle=int(k), d=int(c.d),
                       tier=c.tier, fdm_local=int(c.fdm_local), fine_global=int(c.fine_global),
                       dm=float(c.dm), l=int(c.l), m=int(c.m), t_tier=int(c.t_tier),
                       event_specnum=int(c.event_specnum), width_ext=int(c.width_ext),
                       filt=c.filt, snr=round(float(c.snr), 3), snr_ew=e, snr_ns=n,
                       flags=int(c.flags), valid_fraction=float(res.valid_fraction))
            lines.append(json.dumps(rec, separators=(",", ":")))
            if ic < n_node:
                _LOG.info("annulus cand d=%d f=%d l=%d m=%d t=%d %s snr=%.2f (ew %.2f ns %.2f) "
                          "flags=%#x", c.d, c.fdm_local, c.l, c.m, c.t_tier, c.filt, c.snr,
                          e if e is not None else float("nan"),
                          n if n is not None else float("nan"), c.flags)
        p = self._jsonl_path()
        if p:
            try:
                Path(p).parent.mkdir(parents=True, exist_ok=True)
                with open(p, "a") as fh:
                    fh.write("\n".join(lines) + "\n")
            except OSError:
                self._err("jsonl", st.spec.d)

    def _flags(self, warming: bool, vfrac: float) -> int:
        return (NOISE_WARMUP_FLAG if warming else 0) | (PARTIAL_FANIN_FLAG if vfrac < 1.0 else 0)

    def _decode(self, st, k: int, x: _AnnDm, vals, idx, pk, beste, warming: bool, res) -> list:
        eng, cfg, spec = self.eng, self.eng.cfg, st.spec
        n_ch = spec.hop // cfg.chunk
        cands, comp = decode_annulus(
            vals, idx, pk, beste, shape=(n_ch, x.F, x.ann.NB), ann=x.ann,
            c_first=res.t0 - st.delay, chunk=cfg.chunk, bank=eng.bank, threshold=cfg.threshold,
            spec=spec, half=eng.plan.half, ext_factor=eng.plan.ext_factor(spec),
            radius_t=cfg.radius_t, radius_f=cfg.radius_f, radius_lm=cfg.radius_lm,
            flags=self._flags(warming, res.valid_fraction), max_entries=self.MAX_DECODE_PER_DM)
        self._record(st, k, cands, comp, res)
        if self.mode == "emit" and cands:
            res.candidates.extend(cands)
        return cands

    # ------------------------------------------------------------------ CPU path
    def cpu_dm(self, st, k: int, res) -> list:
        """Serial annulus DM-cycle (twins): image the new rows, Layer-1, detect,
        Layer-2, decode. Returns the candidates (also emitted in ``emit`` mode)."""
        x = self.dm.get(st.spec.d)
        if x is None:
            return []
        a = time.perf_counter()
        self._new_cycle(k)
        try:
            out = self._cpu_dm(st, k, res, x)
        except Exception:                                   # noqa: BLE001 -- real time first
            self._err("cpu_dm", st.spec.d)
            out = []
        self.c_cycle["ms"] += 1e3 * (time.perf_counter() - a)
        return out

    def _cpu_dm(self, st, k: int, res, x: _AnnDm) -> list:
        import torch

        from ...noise_norm.layer1 import sigma_clipped_std_batched

        eng, cfg, spec, ann = self.eng, self.eng.cfg, st.spec, x.ann
        t0, t1, lo = x.rows(st, k)
        k1 = eng._cpu_kernels()[0]
        for r0 in range(lo, t1, cfg.rows_per_batch):
            n = min(cfg.rows_per_batch, t1 - r0)
            uv = k1(st.streams.codes, c_v=st.inp.c_v, offset=st.inp.offset, csr=ann.csr,
                    shifts=spec.shifts, t_lo=r0, n_t=n, w_v=st.inp.w_v)   # [F, n, A1]
            bm = beams_from_uv_np(np.ascontiguousarray(uv).reshape(x.F * n, -1), ann)
            x.ring[np.mod(np.arange(r0, r0 + n), x.R)] = \
                bm.reshape(x.F, n, 2, ann.NB).transpose(1, 0, 2, 3).astype(np.float16)
        x.image_hi = t1 if x.image_hi is None else max(x.image_hi, t1)
        smp = x.ring[np.mod(t0 + x.l1_t, x.R), np.arange(x.F)[:, None, None],
                     np.arange(2)[None, :, None], x.l1_b].astype(np.float32)   # [F, 2, M]
        sig = sigma_clipped_std_batched(torch.from_numpy(smp.reshape(2 * x.F, -1))).numpy()
        sig = np.maximum(sig.astype(np.float64), float(cfg.layer1_floor)).reshape(x.F, 2)
        x.sigma_last = sig
        sigma_inv = (1.0 / sig).astype(np.float32)
        s_k = x.s_k()
        x.s_k_last = s_k
        s_inv = (1.0 / np.maximum(s_k, 1e-30)).astype(np.float32)
        best, pk, beste, taps = annulus_detect_twin(
            x.ring, ring_row0=0, c_first=t0 - st.delay, n_c=spec.hop, sigma_inv=sigma_inv,
            s_inv=s_inv, bank=eng.bank, ann=ann, clip=cfg.clip_sigma, chunk=cfg.chunk,
            tap_beams=x.tap_beams)
        flat = taps.reshape(2 * x.K, -1)
        if flat.shape[1] > cfg.layer2_max_samples:
            flat = flat[:, np.linspace(0, flat.shape[1] - 1, cfg.layer2_max_samples).astype(np.int64)]
        sig_k = sigma_clipped_std_batched(torch.from_numpy(np.ascontiguousarray(flat)))
        _sk, warming = x.layer2.update_and_query(
            per_kernel_sigma=sig_k, valid=res.valid_fraction >= cfg.layer2_valid_min_fraction)
        self.warming = bool(warming)
        fb = best.reshape(-1)
        n_top = int(min(max(1, eng._n_top(spec)), fb.size))
        part = np.argpartition(-fb, n_top - 1)[:n_top] if n_top < fb.size else np.arange(fb.size)
        x.last_maps = (best, pk, beste)
        return self._decode(st, k, x, fb[part], part, pk.reshape(-1)[part],
                            beste.reshape(-1)[part], bool(warming), res)

    # ------------------------------------------------------------------ GPU path
    def _gpu_init(self) -> None:
        import torch

        from .kernels_triton import csr_tensors

        gpu = self.eng._gpu
        dev = gpu.dev
        self._gpu = gpu
        wcache: dict = {}
        for d, x in self.dm.items():
            st = self.eng.states[d]
            bx = gpu.dm[d]
            ann = x.ann
            x.ring_dev = torch.zeros((x.R, x.F, 2, ann.NB), dtype=torch.float16, device=dev)
            ct = csr_tensors(ann.csr, dev)
            x.passes = []
            for f0, f1, sh, g, c in bx.k1passes:
                cc = dict(ct)
                cc["smax"] = c["smax"]
                x.passes.append((f0, f1, sh, g, cc))
            x.n_act = int(ct["n_act"])
            key = id(ann)
            if key not in wcache:
                gw = beam_gemm_weights(ann, sx=_GEMM_SX, nb_pad=(512 if ann.NB <= 512 else None))
                gw["W16"] = [torch.as_tensor(W, dtype=torch.float16, device=dev) for W in gw["W"]]
                del gw["W"]
                wcache[key] = gw
            x.gw = wcache[key]
            x.l1_slot_rel = torch.as_tensor(x.l1_t, dtype=torch.long, device=dev)
            x.l1_f = torch.arange(x.F, device=dev).view(x.F, 1, 1)
            x.l1_a = torch.arange(2, device=dev).view(1, 2, 1)
            x.l1_bt = torch.as_tensor(x.l1_b, dtype=torch.long, device=dev)
            tap_slot = np.full(2 * ann.NB, -1, dtype=np.int32)
            for i, q in enumerate(x.tap_beams):
                tap_slot[q] = i
                tap_slot[ann.NB + q] = i
            x.tabs = dict(r_tab=torch.as_tensor(ann.r_tab, dtype=torch.int32, device=dev),
                          var_tab=torch.as_tensor(ann.var_tab.astype(np.int32), device=dev),
                          tap_slot=torch.as_tensor(tap_slot, device=dev),
                          n_tap=int(x.tap_beams.size))
            x.out = {}
            x.sig_inv_dev = None
            x.s_inv_pin = torch.empty((2, x.K), dtype=torch.float32).pin_memory()
            x.s_inv_dev = torch.empty((2, x.K), dtype=torch.float32, device=dev)
            x.s_inv_ev = None
        self._warmup()

    def _warmup(self) -> None:
        """Compile the detector (NVRTC) and the K1 FMAX variants before cycle 0."""
        from .k1_staged import get_module as k1_module

        _img_kernels()
        for x in self.dm.values():
            _get_kernel(self.eng.bank, x.ann, self.eng.cfg.chunk)
            for f0, f1, *_r in x.passes:
                k1_module(-(-(f1 - f0) // 8) * 8).get_function("k1_staged")

    def gpu_image(self, st, k: int) -> None:
        """Phase A (after the DM's box image launches): K1 with the annulus CSR + irfft
        into the device beam ring for the cycle's new rows, then Layer-1 per (fine DM,
        arm) on the device (no host round trip)."""
        x = self.dm.get(st.spec.d)
        if x is None:
            return
        a = time.perf_counter()
        self._new_cycle(k)
        x.ok = False
        try:
            self._gpu_image(st, k, x)
            x.ok = True
        except Exception:                                   # noqa: BLE001
            self._err("gpu_image", st.spec.d)
        self.c_cycle["ms"] += 1e3 * (time.perf_counter() - a)

    def _gpu_image(self, st, k: int, x: _AnnDm) -> None:
        import torch

        from .gpu_backend import _OnStream
        from .k1_staged import k1_staged
        from .kernels_cuda import launch_clipstd_rows

        import cupy as cp

        from ...image.tiled_combine_cuda import _ptr

        gpu, cfg, spec, ann = self._gpu, self.eng.cfg, st.spec, x.ann
        bx = gpu.dm[spec.d]
        t0, t1, lo = x.rows(st, k)
        stream = gpu.compute
        nb = max(cfg.rows_per_batch, _ROWS_PER_GEMM)
        gw = x.gw
        W0, W1 = gw["W16"]
        k0p, k1p, e2, nbp = gw["k0p"], gw["k1p"], gw["e2"], gw["nbp"]
        lda = k0p + k1p
        pack, ring_write = _img_kernels()
        cst = cp.cuda.ExternalStream(stream.cuda_stream)
        with _OnStream(stream):
            ea = gpu._ev(stream)
            for r0 in range(lo, t1, nb):
                n = min(nb, t1 - r0)
                B = x.F * n
                uv = torch.empty((x.F, n, x.n_act, 2), dtype=torch.float32, device=gpu.dev)
                for f0, f1, sh, g, cc in x.passes:
                    k1_staged(bx.codes, bx.c_v, cc, sh, t_lo=r0, n_t=n,
                              offset=float(st.inp.offset), w_v=bx.w_v, geom=g, out=uv[f0:f1],
                              stream=stream)
                u16 = torch.empty((B, lda), dtype=torch.float16, device=gpu.dev)
                gout = torch.empty((2, B, nbp), dtype=torch.float16, device=gpu.dev)
                with cst:
                    pack((-(-lda // 256), B), (256,),
                         (_ptr(uv), _ptr(u16), np.int32(2 * x.n_act), np.int32(e2),
                          np.int32(k0p), np.int32(lda), np.float32(_GEMM_SX)))
                torch.mm(u16[:, :k0p], W0, out=gout[0])
                torch.mm(u16[:, k0p:], W1, out=gout[1])
                with cst:
                    ring_write((-(-2 * ann.NB // 256), n, x.F), (256,),
                               (_ptr(gout), _ptr(x.ring_dev), np.int32(x.F), np.int32(n),
                                np.int32(ann.NB), np.int32(nbp), np.int32(x.R),
                                np.int32(r0 % x.R)))
            x.image_hi = t1 if x.image_hi is None else max(x.image_hi, t1)
            slots = torch.remainder(x.l1_slot_rel + int(t0), x.R)
            smp = x.ring_dev[slots, x.l1_f, x.l1_a, x.l1_bt].float().reshape(2 * x.F, -1)
            sig = torch.empty(2 * x.F, dtype=torch.float32, device=gpu.dev)
            launch_clipstd_rows(smp.contiguous(), sig, stream=stream)
            sig = torch.clamp_min(sig, float(cfg.layer1_floor))
            x.sig_dev = sig
            x.sig_inv_dev = (1.0 / sig).view(x.F, 2).contiguous()
            gpu._mark(spec.d, "ann_img", ea, gpu._ev(stream))

    def gpu_detect(self, st, k: int, b_dev: dict) -> None:
        """Phase B (after the DM's K3b launches): the detector + top-k + Layer-2 sigma on
        the device; adds ``b_dev[("ann", d)]`` so the engine's ONE phase-B D2H brings
        them back."""
        x = self.dm.get(st.spec.d)
        if x is None or not x.ok:
            return
        a = time.perf_counter()
        try:
            b_dev[("ann", st.spec.d)] = self._gpu_detect(st, k, x)
        except Exception:                                   # noqa: BLE001
            x.ok = False
            self._err("gpu_detect", st.spec.d)
        self.c_cycle["ms"] += 1e3 * (time.perf_counter() - a)

    def _gpu_detect(self, st, k: int, x: _AnnDm) -> tuple:
        import torch

        from .gpu_backend import _OnStream
        from .kernels_cuda import launch_clipstd_rows

        gpu, eng, cfg, spec = self._gpu, self.eng, self.eng.cfg, st.spec
        t0 = spec.cycle_rows(k)[0]
        s_k = x.s_k()
        x.s_k_last = s_k
        if x.s_inv_ev is not None:
            x.s_inv_ev.synchronize()                  # last cycle's H2D (long done)
        x.s_inv_pin.numpy()[...] = 1.0 / np.maximum(s_k, 1e-30)
        stream = gpu.compute
        with _OnStream(stream):
            ea = gpu._ev(stream)
            x.s_inv_dev.copy_(x.s_inv_pin, non_blocking=True)
            x.s_inv_ev = gpu._ev(stream)
            s_inv = x.s_inv_dev
            best, pk, beste, taps = annulus_detect_cuda(
                x.ring_dev, ring_row0=0, c_first=t0 - st.delay, n_c=spec.hop,
                sigma_inv=x.sig_inv_dev, s_inv=s_inv, bank=eng.bank, ann=x.ann, dev_tabs=x.tabs,
                clip=cfg.clip_sigma, chunk=cfg.chunk, stream=stream, out=x.out)
            flat = best.view(-1)
            kk = int(min(max(1, eng._n_top(spec)), flat.numel()))
            vals, idx = torch.topk(flat, kk)
            pks = pk.view(-1)[idx]
            es = beste.view(-1)[idx]
            K2 = 2 * x.K
            tf = taps.view(K2, -1)
            nsm = int(tf.shape[1])
            if nsm > cfg.layer2_max_samples:
                key = (nsm, int(cfg.layer2_max_samples))
                if getattr(x, "l2_idx", (None, None))[0] != key:
                    x.l2_idx = (key, torch.as_tensor(np.linspace(0, nsm - 1, cfg.layer2_max_samples)
                                                     .astype(np.int64), device=gpu.dev))
                work = tf[:, x.l2_idx[1]].contiguous()
            else:
                work = tf.clone()
            l2 = torch.empty(K2, dtype=torch.float32, device=gpu.dev)
            launch_clipstd_rows(work, l2, stream=stream)
            gpu._mark(spec.d, "ann_det", ea, gpu._ev(stream))
        return (vals, idx, pks, es, l2, x.sig_dev)

    def finish(self, st, k: int, b_host: dict, res) -> list:
        """Phase C: Layer-2 update (decode used the state before it), decode, log /
        emit. ``res`` is the DM's ``DmCycleResult`` (valid fraction; emit target)."""
        x = self.dm.get(st.spec.d)
        key = ("ann", st.spec.d)
        if x is None or not x.ok or key not in b_host:
            return []
        a = time.perf_counter()
        try:
            out = self._finish(st, k, b_host[key], res, x)
        except Exception:                                   # noqa: BLE001
            self._err("finish", st.spec.d)
            out = []
        self.c_cycle["ms"] += 1e3 * (time.perf_counter() - a)
        return out

    def _finish(self, st, k: int, h: tuple, res, x: _AnnDm) -> list:
        import torch

        cfg = self.eng.cfg
        vals, idx, pks, es, l2, sig = h
        x.sigma_last = np.asarray(sig, dtype=np.float64).reshape(x.F, 2)
        _sk, warming = x.layer2.update_and_query(
            per_kernel_sigma=torch.from_numpy(np.asarray(l2, dtype=np.float32)),
            valid=res.valid_fraction >= cfg.layer2_valid_min_fraction)
        self.warming = bool(warming)
        return self._decode(st, k, x, vals, idx, pks, es, bool(warming), res)
