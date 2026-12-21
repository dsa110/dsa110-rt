"""Fan-beam annulus search outside the imaged box (docs/x2/gridkern/PLAN.md §4, R1-R5).

The box image (256 x 256 pixels of 45", phase centre pixel 128, searched pixels 2..253:
edge-mask pad 2 at kernel support 1; the annulus excludes 3..252, so it overlaps the box
search by one pixel on each edge)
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
the n1 outputs are kept, so the GPU computes them as fp16 tensor-core GEMMs instead of
scatter + FFT (:func:`beam_gemm_weights`: the irfft rows of the kept offsets, ``1 /
sigma_arm`` folded in). The cosine part is even and the sine part odd in the offset, so per
arm ``C = Re(uv) @ Cw`` and ``S = Im(uv) @ Sw`` over offsets 0..H only and beam(+-j) = C
+- S (half the GEMM work of the full [2 A_arm, NB] matrix). The twin
(:func:`beams_from_uv_np`) is the fp64 irfft.

R3 normalisation: Layer-1 per (fine DM, arm) = clipped std of a fixed subsample of the
cycle's new rows (same_cycle, floored at ``layer1_floor``); Layer-2 per (arm, filter) =
:class:`~dsart.noise_norm.layer2.Layer2State` over ``2 K`` kernels (seeds / floors of the
production bank, EMA tau 30 s, burn-in -> NOISE_WARMUP_FLAG), each kernel's sigma the rms
of ``_L2_SPLIT`` clipped stds over consecutive slices of its (at most ``_L2_MAX``, and
``layer2_max_samples``) evenly spaced tap samples (one GPU block per slice; the EMA over
~150 cycles makes 25k samples per cycle ample).

R4 detector (:func:`annulus_detect_twin` / :func:`annulus_detect_cuda`, bit-identical):
the production filter bank along time on every beam (K3b's lag-set running sums over the
DM-cycle, on ``fp16(clip(beam * sigma_inv))``), ``E_i = fp16(filt(E beam i) / s_k(EW))``,
``N_j`` likewise, and the pair statistic ``S_ij = (a E_i + b N_j) / sqrt(a^2 + b^2)``
with ``a^2``, ``b^2`` the arms' summed contribution counts (natural weighting). For every (t, k, EW beam i) the best
allowed j is a prefix max over ``|j|`` per side (disc limit ``|j| <= r_i``; ``j`` outside
the box rows when ``i`` is inside the box columns). Output per (64-centre chunk, fine DM,
EW beam): the max with packed ``(j << 16) | (t << 8) | k``. Decode: the box's top-k /
threshold / merge-radius rules (:func:`.candidates.decode_topk`).

R5 modes (``EngineConfig.annulus_mode``): ``shadow`` detects, logs (node log + JSONL under
``EngineConfig.annulus_dir``) and counts (:meth:`AnnulusEngine.status`), never emitting;
``emit`` also appends the candidates that pass the emit gate to the DM's cycle result (C1;
the engine merges the box and annulus groups separately, ``engine.merge_c1_split``). Cross
ghosts (:func:`annulus_ghosts`: an annulus candidate in the column / row of a box
candidate of the same DM-cycle with >= 0.75x its S/N, not within 4 px of it on both axes)
are logged with ``ghost_of`` and never emitted. Host-time caps for RFI storms: 32 decoded entries per DM-cycle, 32 JSONL
records and 3 node-log lines per cycle.

Emit gate (:class:`AnnulusEmitRules`, :class:`AnnulusEmitGate`; evaluated in BOTH modes, so
the shadow JSONL carries ``emit`` / ``veto`` per record and :meth:`AnnulusEngine.status` the
would-emit counters). The decode / log threshold stays the C1 base (9.55); a candidate is
emitted only if it is not a ghost, not NOISE_WARMUP, not PARTIAL_FANIN (valid fraction below
``min_valid_fraction``), S >= 12, not the q64 filter and no wider than C1's width cap
(``max_width_ext`` 32 external samples = 16.8 ms: tier B's q32 is 33.5 ms), both arms carry >= 0.5 of their
point-source share (``E >= 0.5 aw S``, ``N >= 0.5 bw S``), and its DM-cycle / half-cycle /
column is not RFI-like: > 6 balanced entries within 0.5x of the DM-cycle's brightest
(``dense``), balanced entries within 0.5x of the brightest in >= 2 of the half's coarse DMs
(``multi_dm``: a half's DMs are >= 680 pc/cc apart, a real burst lights one), or a column
(+-1) with balanced entries in >= 4 earlier cycles spanning >= 60 s within 10 min
(``hot_column``). Numbers from the 2026-12-05 shadow JSONL (gridkern RESULTS / the x2/fu-annulus
report): 13,500 C1 rows/h fleet-wide without the gate -> ~35/h with it.

Layer-2 burn-in (:class:`AnnLayer2`, annulus only; the box's ``Layer2State`` is unchanged):
the burn-in divisor is the per-kernel median of the valid cubes' sigma (no ratio clamp) and
NOISE_WARMUP stays set until that median has converged, so a too-low first cube can no
longer lock the clamp for the 64-cube escape (the post-arm S/N 40-60 bursts of 2026-12-05).

Peak S/N of the co-add at a beam centre = ``sqrt(a^2 + b^2) / sqrt(sum n)`` = 0.710 of the
full image (natural weighting); a source lights its EW row at ``a^2/(a^2+b^2)`` = 0.64 and
its NS column at 0.36 of its peak (the cross response).
"""
from __future__ import annotations

import collections
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, replace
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
    "AnnLayer2",
    "AnnulusEmitRules",
    "AnnulusEmitGate",
    "AnnulusEngine",
]

_LOG = logging.getLogger(__name__)

#: 10 % point of the primary beam in 45" pixels: 0.5 * FWHM * sqrt(log2 10), FWHM = 1.2
#: lambda / D at 1405 MHz (study7: 2.88 deg).
R10_PX = 230.4
_CHUNK = 64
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
    out_dir: Optional[str] = None     # shadow/emit JSONL directory (OPS --annulus-dir)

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

    @classmethod
    def from_value_map(cls, vmap, *, dm_inputs, n1: int = 2048, r_px: Optional[float] = None,
                       out_dir: Optional[str] = None) -> "AnnulusInputs":
        """The service's builder hook (OPS ``build_annulus_inputs`` looks this up first):
        :func:`build_annulus_inputs` with the box's ``DmInputs`` as ``dm_inputs``;
        ``out_dir`` (``--annulus-dir``) is where the engine writes the candidate JSONL
        unless ``EngineConfig.annulus_dir`` is set."""
        a = build_annulus_inputs(vmap, dm_inputs, n1=n1, r_px=r_px)
        return replace(a, out_dir=(str(out_dir) if out_dir else None))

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
_L2_SPLIT = 8                # Layer-2: clipped-std slices per (arm, filter), rms-combined
_L2_MAX = 25000              # Layer-2: tap samples per (arm, filter) per cycle (bandwidth)


def _l2_plan(nsm: int, cap: int) -> tuple:
    """Columns of the ``[2 K, nsm]`` tap matrix the annulus Layer-2 reads (``None``: all,
    else evenly spaced) and the number of slices per row (each slice's clipped std runs in
    its own GPU block; the kernel's sigma is their rms)."""
    m = min(int(nsm), int(cap), _L2_MAX)
    sp = _L2_SPLIT if m >= 64 * _L2_SPLIT else 1
    m -= m % sp
    idx = None if m == nsm else np.linspace(0, nsm - 1, m).astype(np.int64)
    return idx, sp


def _clipstd(x, out, *, stream) -> None:
    """``kernels_cuda.clipstd_rows`` (per-row clipped sigma of ``x [R, M]`` float32,
    MUTATED) launched with 256 threads per row when rows are short (more resident blocks;
    the kernel is block-size generic)."""
    if int(x.shape[1]) > 4096:
        from .kernels_cuda import launch_clipstd_rows
        launch_clipstd_rows(x, out, stream=stream)
        return
    import cupy as cp

    from ...image.tiled_combine_cuda import _ptr
    from .kernels_cuda import get_module

    with cp.cuda.ExternalStream(stream.cuda_stream):
        get_module().get_function("clipstd_rows")(
            (int(x.shape[0]),), (256,), (_ptr(x), _ptr(out), np.int32(x.shape[1]),
                                         np.float32(3.0), np.int32(3)))


def _pad8(n: int) -> int:
    return -(-int(n) // 8) * 8


def beam_gemm_weights(ann: AnnulusInputs, *, sx: float = 1.0, nh_pad: Optional[int] = None) -> dict:
    """R2 as GEMMs on the symmetric halves: per arm ``Cw [A_arm, H + 1]`` (cosine rows)
    and ``Sw`` (minus sine rows; zero at k = 0 and n1/2, where irfft drops the imaginary
    part) with ``C = Re(uv_arm) @ Cw / sx``, ``S = Im(uv_arm) @ Sw / sx`` and beam offset
    ``+-j = C[j] +- S[j]`` -- exactly :func:`beams_from_uv_np`. Rows are zero-padded to
    multiples of 8 and columns to ``nh_pad`` (tensor-core shapes). Returns ``W`` = [Cw_ew,
    Sw_ew, Cw_ns, Sw_ns] (float64), ``offs`` (column offsets of Re_ew, Im_ew, Re_ns, Im_ns
    in the packed fp16 row), ``lda``, ``n_ew`` (EW cells), ``pe`` / ``pn`` (padded cell
    counts), ``nhp``."""
    N, nh, H = ann.n1, ann.n1 // 2, ann.H
    nhp = int(nh_pad if nh_pad is not None else _pad8(H + 1))
    if nhp < H + 1:
        raise ValueError(f"nh_pad={nhp} < H + 1={H + 1}")
    arm = ann.cell_arm.astype(np.int64)
    if np.any(np.diff(arm) < 0):
        raise ValueError("cells must be sorted by arm")
    j = np.arange(H + 1, dtype=np.float64)
    Ws, pads = [], []
    for a in (0, 1):
        k = ann.cell_k[arm == a].astype(np.float64)[:, None]
        edge = (k == 0) | (k == nh)
        w = np.where(edge, 1.0, 2.0) / (N * float(ann.sigma_arm[a]) * float(sx))
        th = 2.0 * np.pi * np.mod(k * (nh + j[None, :]), N) / N
        pa = _pad8(k.shape[0])
        C = np.zeros((pa, nhp))
        S = np.zeros((pa, nhp))
        C[:k.shape[0], :H + 1] = w * np.cos(th)
        S[:k.shape[0], :H + 1] = np.where(edge, 0.0, -w * np.sin(th))
        Ws += [C, S]
        pads.append(pa)
    pe, pn = pads
    return dict(W=Ws, offs=(0, pe, 2 * pe, 2 * pe + pn), lda=2 * (pe + pn),
                n_ew=int(np.count_nonzero(arm == 0)), pe=pe, pn=pn, nhp=nhp)


_IMG_SRC = r"""
#include <cuda_fp16.h>
extern "C" __global__ void ann_pack16(const float2* __restrict__ uv, __half* __restrict__ u16,
                                      int NA, int NE, int PE, int PN, int LDA, float sx)
{
    /* row b = blockIdx.y, cell slot c in [0, PE + PN): uv [B, NA] (re, im), cells sorted
       by arm (NE EW cells first) -> planar fp16 row [Re_ew PE | Im_ew PE | Re_ns PN |
       Im_ns PN], zero-padded, scaled by sx, round-to-nearest */
    const long long b = blockIdx.y;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < PE + PN; c += gridDim.x * blockDim.x) {
        const int arm = c >= PE;
        const int cl = c - (arm ? PE : 0);
        const bool ok = arm ? (cl < NA - NE) : (cl < NE);
        const float2 v = ok ? uv[b * NA + (arm ? NE + cl : cl)] : make_float2(0.0f, 0.0f);
        const long long o = b * LDA + (arm ? 2 * PE : 0) + cl;
        u16[o] = __float2half_rn(v.x * sx);
        u16[o + (arm ? PN : PE)] = __float2half_rn(v.y * sx);
    }
}

extern "C" __global__ void ann_ring_write(const __half* __restrict__ g, __half* __restrict__ ring,
                                          int F, int n, int H, int NHP, int R, int s0)
{
    /* g [4, F * n, NHP] = (C_ew, S_ew, C_ns, S_ns) (GEMM rows f * n + t) ->
       ring[(s0 + t) % R][f][arm][H + i] = fp16(C[|i|] + sign(i) S[|i|]) */
    const int t = blockIdx.y, f = blockIdx.z;
    const int sl = (s0 + t) % R;
    const int NB = 2 * H + 1;
    const long long B = (long long)F * n, row = (long long)f * n + t;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < 2 * NB; e += gridDim.x * blockDim.x) {
        const int arm = e >= NB, i = e - arm * NB - H;
        const int j = i < 0 ? -i : i;
        const float c = __half2float(g[((2 * arm) * B + row) * NHP + j]);
        const float sv = __half2float(g[((2 * arm + 1) * B + row) * NHP + j]);
        ring[(((long long)sl * F + f) * 2 + arm) * NB + H + i] =
            __float2half_rn(i < 0 ? c - sv : c + sv);
    }
}

extern "C" __global__ void ann_l1_gather(const __half* __restrict__ ring, const int* __restrict__ l1_t,
                                         const int* __restrict__ l1_b, float* __restrict__ out,
                                         int F, int NB, int M, int R, int t0m)
{
    /* Layer-1 sample: out[(f * 2 + a) * M + m] = ring[(t0 + l1_t) % R][f][a][l1_b] */
    const int n = 2 * F * M;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int fa = i / M;
        const int sl = (t0m + l1_t[i]) % R;
        out[i] = __half2float(ring[((long long)sl * 2 * F + fa) * NB + l1_b[i]]);
    }
}
"""
_IMG_MOD: dict = {}


def _img_kernels():
    if "k" not in _IMG_MOD:
        import cupy as cp
        mod = cp.RawModule(code=_IMG_SRC, backend="nvrtc", options=("--std=c++14",))
        names = ("ann_pack16", "ann_ring_write", "ann_l1_gather")
        _IMG_MOD["k"] = tuple(mod.get_function(n) for n in names)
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


_GEO: dict = {}


def _bank_geometry(bank) -> dict:
    """Cached :func:`_bank_geometry_build` (per filter definition)."""
    key = tuple((f.name, f.stages, f.a, f.d) for f in bank.filters)
    g = _GEO.get(key)
    if g is None:
        g = _GEO[key] = _bank_geometry_build(bank)
    return g


def _bank_geometry_build(bank) -> dict:
    """Row geometry of the continuous detector: every filter starts from a zero state at
    ``ts = -(max_length - 1)`` (exact: a filter's reads before its own start ``-(L - 1)``
    are all below ``-a`` and read zero, so its state stays +0); rows ``g >= g0 = ts +
    dmax`` (relative to the first centre) are read, row ``tau + dmax`` is the newest at
    centre ``tau``; ``span = dmax - dmin + 1`` rows are live at once."""
    deltas = {k: _filter_deltas(f) for k, f in enumerate(bank.filters)}
    dmax = max(max(v) for v in deltas.values())
    dmin = min(min(v) for v in deltas.values())
    ts = -(int(bank.max_length) - 1)
    g0 = ts + dmax
    if g0 > -int(bank.max_a):
        raise ValueError("filter bank geometry: rows below the newest-row start are read")
    # masked reads: row tau + delta < -a_k reads zero; none once tau >= ta
    ta = max(0, max(-f.a - dl for k, f in enumerate(bank.filters) for dl in deltas[k]))
    return dict(deltas=deltas, dmax=int(dmax), dmin=int(dmin), ts=int(ts), g0=int(g0),
                span=int(dmax - dmin + 1), ta=int(ta))


def _filter_deltas(flt) -> list:
    """Distinct row offsets ``delta`` (row = c + delta, c the centre) read by stage 1."""
    if not flt.stages:
        return [int(flt.d)]
    L1 = flt.stages[0]
    o1 = flt.lag_sets()[0]
    return sorted({int(flt.d - o) for o in o1} | {int(flt.d - o - L1) for o in o1})


def _f16(x: np.ndarray) -> np.ndarray:
    """Round to fp16 (round-to-nearest-even) and back; -0 -> +0."""
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32) + np.float32(0.0)


def annulus_detect_twin(ring: np.ndarray, *, ring_row0: int, c_first: int, n_c: int,
                        sigma_inv: np.ndarray, s_inv: np.ndarray, bank, ann: AnnulusInputs,
                        clip: float = 250.0, chunk: int = _CHUNK,
                        tap_beams: Optional[np.ndarray] = None) -> tuple:
    """Numpy twin of the annulus detector (bit-identical to :func:`annulus_detect_cuda`).

    ``ring [R, F, 2, NB]`` float16 beams (absolute row ``r`` in slot ``(r - ring_row0) %
    R``); centres ``[c_first, c_first + n_c)``; ``sigma_inv [F, 2]`` Layer-1;
    ``s_inv [2, K]`` Layer-2. Input ``x = fp16(clip(x16 * sigma_inv))``; per filter K3b's
    lag-set running sums (fp32, K3b's order) over the whole DM-cycle from a zero state
    ``L - 1`` centres before ``c_first`` (rows before ``c_first - a`` read 0); scores
    ``z = fp16(score * s_inv)``; per centre the pair search of :class:`_PairTables`
    (``S = aw E + bw N`` in fp32), best per (64-centre chunk, fine DM, EW beam) over (filter,
    centre) in that order (first wins ties). Returns ``(best [n_ch, F, NB] f32, pk [n_ch,
    F, NB] i32, beste [n_ch, F, NB] f32, taps [2, K, F, n_tap, n_c] f32 (raw scores) |
    None)``; ``pk = (q_ns << 16) | (t_in_chunk << 8) | k``."""
    R, F, two, NB = ring.shape
    if two != 2 or NB != ann.NB:
        raise ValueError(f"ring {ring.shape} vs NB {ann.NB}")
    if n_c % chunk:
        raise ValueError(f"n_c={n_c} not a multiple of chunk={chunk}")
    n_ch = n_c // chunk
    K = len(bank)
    geo = _bank_geometry(bank)
    g0, dmax = geo["g0"], geo["dmax"]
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
    rows = c_first + np.arange(g0, n_c + dmax)
    x16 = ring.reshape(R, F, 2 * NB)[np.mod(rows - ring_row0, R)].astype(np.float32)
    X = _f16(np.minimum(np.maximum(x16 * si[None], -clip32), clip32))    # [n_rows, F, 2NB]
    zero = np.zeros((F, 2 * NB), dtype=np.float32)

    for k, flt in enumerate(bank.filters):
        ls = flt.lag_sets()
        state = {(jj, o): np.zeros((F, 2 * NB), dtype=np.float32)
                 for jj in range(len(ls)) for o in ls[jj]}

        def xs(g: int) -> np.ndarray:
            return zero if g < -flt.a else X[g - g0]

        for tau in range(-(flt.length - 1), n_c):
            e = tau + flt.d
            if not flt.stages:
                score = xs(e)
            else:
                L1 = flt.stages[0]
                for o in ls[0]:
                    state[(0, o)] = (state[(0, o)] + xs(e - o)) - xs(e - o - L1)
                for jj in range(1, flt.order):
                    Lj = flt.stages[jj]
                    for o in ls[jj]:
                        state[(jj, o)] = (state[(jj, o)] + state[(jj - 1, o)]) - state[(jj - 1, o + Lj)]
                score = state[(flt.order - 1, 0)]
            if tau < 0:
                continue
            if taps is not None:
                for arm in (0, 1):
                    taps[arm, k, :, :, tau] = score[:, arm * NB + tap_beams]
            Eh = _f16(score[:, :NB] * sk[0, k])
            Nh = _f16(score[:, NB:] * sk[1, k])
            M, q = tabs.best_j(Nh)
            S = aw * Eh + bw * M
            ci, tin = divmod(tau, chunk)
            better = (S > best[ci]) & (q >= 0)
            best[ci] = np.where(better, S, best[ci])
            pk[ci] = np.where(better, ((q << 16) | (tin << 8) | k).astype(np.int32), pk[ci])
            beste[ci] = np.where(better, Eh, beste[ci])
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
# Three kernels per DM-cycle:
#   ann_filt -- one thread per (fine DM, beam), both arms: streams its beam through the
#               whole DM-cycle, keeping the live rows in a THREAD-PRIVATE shared-memory
#               history (written twice, so every read is a constant offset; rows staged
#               PF at a time so their global loads overlap); all filters' lag-set running
#               sums per centre; ``z = fp16(score * s_inv)`` -> Z [F, K, n_c, ZS] (row
#               layout: EW beams | NS j >= 0 | NS j < 0, 8-aligned), raw scores of the tap
#               beams -> taps. No block synchronisation.
#   ann_pair -- one block per (64-centre chunk, fine DM, filter group), one WARP per
#               (filter, centre) problem: the four NS prefix maxima as packed (fp16 order
#               key, scan position) words (segmented warp scan over 16-byte loads,
#               conflict-free padded rows), the branch-free EW gather into a per-lane
#               64-bit running max of (S, -order, q); block max in shared memory, then a
#               global atomicMax per (chunk, fine DM, EW beam).
#   ann_fin  -- keys -> (best, pk, beste) (E read back from Z).
_FW = 1                      # warps per ann_filt block (history is per thread)
_PF = 4                      # ann_filt rows staged per burst (power of 2; smem: 3 blocks/SM)
_PW = 8                      # warps per ann_pair block
_KSPLIT = 4                  # ann_pair blocks per (chunk, fine DM): filter groups
_ZHS = 256                   # Z row: slots per NS side (32 lanes x 8)

_CUDA_HEAD = r"""
#include <cuda_fp16.h>
#define NEG_INF __int_as_float(0xff800000)
#define KEY_NONE ((long long)0x8000000000000000ull)
#define ZP (((NB) + 7) / 8 * 8)
#define ZN (ZP + ZHS)
#define XR(c) __half2float(hp[-(c) * (FW * 32)])
"""

_CUDA_FILT = r"""
extern "C" __global__ void __launch_bounds__(FW * 32) ann_filt(
    const __half* __restrict__ ring, const float* __restrict__ sigma_inv,
    const float* __restrict__ s_inv, const int* __restrict__ tap_slot, __half* __restrict__ Z,
    float* __restrict__ taps, long long* __restrict__ kres, int F, int R, int s_lo, int n_c,
    float clip, int NT)
{
    __shared__ __half hist[2 * SP][FW * 32];
    const int tid = threadIdx.x;
    const int b = blockIdx.x * (FW * 32) + tid;
    const int f = blockIdx.y;
    if (b >= 2 * NB) return;                     /* no block-level synchronisation below */
    if (b < NB)                                  /* ann_pair's keys (it runs after us) */
        for (int ch = 0; ch < n_c / CHUNK; ++ch) kres[((long long)ch * F + f) * NB + b] = KEY_NONE;
    const int arm = b >= NB;
    const float sig = sigma_inv[f * 2 + arm];
    const int tslot = tap_slot[b];
    const int rstride = F * 2 * NB;              /* R * rstride < 2^31 (host check) */
    const __half* __restrict__ rp = ring + f * 2 * NB + b;
    int zc = b;                                  /* Z column of this beam */
    if (arm) { const int j = b - NB - H; zc = (j >= 0) ? ZP + j : ZN - 1 - j; }
    __half* __restrict__ zp = Z + (long long)f * KF * n_c * ZS + zc;
    float* __restrict__ tp = taps + ((long long)(arm * KF) * F + f) * NT * n_c
                             + (long long)(tslot >= 0 ? tslot : 0) * n_c;
    const long long tks = (long long)F * NT * n_c;   /* taps stride between filters */
SINV
STATE
    int sl = s_lo, hcur = 0;                     /* ring slot of the next row to stage;
                                                    history slot of row tau + DMAX */
    /* every PF centres: stage rows tau + DMAX .. + PF - 1 (independent loads) */
#define STAGE() do { \
        float v[PF]; \
        _Pragma("unroll") for (int u = 0; u < PF; ++u) { \
            int s = sl + u; if (s >= R) s -= R; \
            v[u] = (tau + u < n_c) ? __half2float(rp[s * rstride]) : 0.0f; } \
        _Pragma("unroll") for (int u = 0; u < PF; ++u) { \
            int h = hcur + u; if (h >= SP) h -= SP; \
            const __half hv = __float2half_rn(fminf(fmaxf(__fmul_rn(v[u], sig), -clip), clip)); \
            hist[h][tid] = hv; hist[h + SP][tid] = hv; } \
        sl += PF; if (sl >= R) sl -= R; } while (0)
    int tau = TS;
    for (; tau < TA; ++tau) {
        if (((tau - TS) & (PF - 1)) == 0) STAGE();
        const __half* hp = &hist[hcur + SP][tid];
BODY_MASKED
        hcur = (hcur + 1 == SP) ? 0 : hcur + 1;
    }
    for (; tau < n_c; ++tau) {
        if (((tau - TS) & (PF - 1)) == 0) STAGE();
        const __half* hp = &hist[hcur + SP][tid];
BODY_PLAIN
        hcur = (hcur + 1 == SP) ? 0 : hcur + 1;
    }
}
"""

_CUDA_PAIR3 = r"""
#define PI(e) ((e) + ((e) >> 3))                 /* padded scan row index (conflict-free) */
#define PROW (256 + 32)

__device__ __forceinline__ unsigned ann_key(unsigned short h, int e)
{
    /* (order key of the fp16 value, -0 == +0) << 16 | (0xFFFF - scan position):
       max = largest value, FIRST position among equal values; 0 = empty */
    if (h == 0x8000u) h = 0;
    const unsigned o = (h & 0x8000u) ? ((~(unsigned)h) & 0xFFFFu) : ((unsigned)h | 0x8000u);
    return (o << 16) | (0xFFFFu - (unsigned)e);
}

__device__ __forceinline__ float ann_unkey(unsigned key)
{
    const unsigned o = key >> 16;
    const unsigned short h = (o & 0x8000u) ? (unsigned short)(o & 0x7FFFu)
                                           : (unsigned short)((~o) & 0xFFFFu);
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ unsigned ann_excl_max(unsigned v, int lane)
{
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned p = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v = max(v, p);
    }
    const unsigned e = __shfl_up_sync(0xffffffffu, v, 1);
    return lane ? e : 0u;
}

__device__ __forceinline__ int ann_ords(float s)
{
    /* float -> int32 with the same order (-0 == +0) */
    const unsigned u = __float_as_uint(__fadd_rn(s, 0.0f));
    const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (int)(o ^ 0x80000000u);
}

__device__ __forceinline__ float ann_unords(int x)
{
    const unsigned o = (unsigned)x ^ 0x80000000u;
    return __uint_as_float((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o);
}

__device__ __forceinline__ void ann_side(const uint4 w, int lane, int lim, int m0,
                                         unsigned* __restrict__ Pa, unsigned* __restrict__ Pm)
{
    /* one NS side: elements e = 8 lane + s (valid e < lim), the masked variant keeps
       e >= m0; inclusive prefix maxima into Pa / Pm (padded rows) */
    const unsigned short hs[8] = {
        (unsigned short)(w.x & 0xFFFFu), (unsigned short)(w.x >> 16),
        (unsigned short)(w.y & 0xFFFFu), (unsigned short)(w.y >> 16),
        (unsigned short)(w.z & 0xFFFFu), (unsigned short)(w.z >> 16),
        (unsigned short)(w.w & 0xFFFFu), (unsigned short)(w.w >> 16)};
    unsigned la[8], lm[8], ra = 0u, rm = 0u;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int e = lane * 8 + s;
        const unsigned key = (e < lim) ? ann_key(hs[s], e) : 0u;
        ra = max(ra, key);
        rm = max(rm, (e >= m0) ? key : 0u);
        la[s] = ra; lm[s] = rm;
    }
    const unsigned xa = ann_excl_max(ra, lane), xm = ann_excl_max(rm, lane);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int e = lane * 8 + s;
        Pa[PI(e)] = max(xa, la[s]); Pm[PI(e)] = max(xm, lm[s]);
    }
}

extern "C" __global__ void __launch_bounds__(PW * 32) ann_pair(
    const __half* __restrict__ Z, const int* __restrict__ r_tab, const int* __restrict__ var_tab,
    long long* __restrict__ kres, int F, int n_c, float aw, float bw)
{
    __shared__ unsigned P[PW][4][PROW];          /* 0: j >= 0, 1: j >= JP0, 2: j < 0, 3: j <= -JN0 */
    __shared__ long long red[NB];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ch = blockIdx.x, f = blockIdx.y;
    const int p_lo = blockIdx.z * PPB, p_hi = min(KF * CHUNK, p_lo + PPB);
    for (int i = threadIdx.x; i < NB; i += PW * 32) red[i] = KEY_NONE;
    /* EW beams of this lane: i = 64 s + 2 lane + h (s < 8, h < 2) */
    int rt[16];
    long long kb[16];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = 64 * s + 2 * lane + h;
            rt[2 * s + h] = (i < NB) ? (r_tab[i] | (var_tab[i] << 16)) : (1 << 17);
            kb[2 * s + h] = KEY_NONE;
        }
    }
    unsigned* Pw = &P[warp][0][0];
    const long long rowZ = (long long)ch * CHUNK;
    uint4 wp, wn;
    __half2 ew[8];
    int p = p_lo + warp;
    if (p < p_hi) {
        const int k = p / CHUNK, t = p - k * CHUNK;
        const __half* zr = Z + ((long long)(f * KF + k) * n_c + rowZ + t) * ZS;
        wp = *reinterpret_cast<const uint4*>(zr + ZP + 8 * lane);
        wn = *reinterpret_cast<const uint4*>(zr + ZN + 8 * lane);
#pragma unroll
        for (int s = 0; s < 8; ++s) ew[s] = reinterpret_cast<const __half2*>(zr)[32 * s + lane];
    }
    for (; p < p_hi; p += PW) {
        const int k = p / CHUNK, t = p - k * CHUNK;
        /* prefetch the next problem (latency overlaps this one) */
        uint4 wp2 = wp, wn2 = wn;
        __half2 ew2[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) ew2[s] = ew[s];
        const int pn = p + PW;
        if (pn < p_hi) {
            const int k2 = pn / CHUNK, t2 = pn - k2 * CHUNK;
            const __half* z2 = Z + ((long long)(f * KF + k2) * n_c + rowZ + t2) * ZS;
            wp2 = *reinterpret_cast<const uint4*>(z2 + ZP + 8 * lane);
            wn2 = *reinterpret_cast<const uint4*>(z2 + ZN + 8 * lane);
#pragma unroll
            for (int s = 0; s < 8; ++s) ew2[s] = reinterpret_cast<const __half2*>(z2)[32 * s + lane];
        }
        ann_side(wp, lane, H + 1, JP0, Pw, Pw + PROW);
        ann_side(wn, lane, H, JN0 - 1, Pw + 2 * PROW, Pw + 3 * PROW);
        __syncwarp();
        const unsigned lowp = (unsigned)(0xFFFF - p) << 16;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 E2 = __half22float2(ew[s]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int rv = rt[2 * s + h];
                const int r = rv & 0xFFFF;
                const int box = (rv >> 16) & 1;
                const unsigned a = Pw[box * PROW + PI(r)];
                const int r1 = r >= 1 ? r - 1 : 0;
                const unsigned c = (r >= 1) ? Pw[(2 + box) * PROW + PI(r1)] : 0u;
                const bool neg = (c >> 16) > (a >> 16);      /* the positive side wins ties */
                const unsigned key = neg ? c : a;
                const int e = 0xFFFF - (int)(key & 0xFFFFu);
                const int q = neg ? (H - 1 - e) : (H + e);
                const float E = h ? E2.y : E2.x;
                const float S = __fadd_rn(__fmul_rn(aw, E), __fmul_rn(bw, ann_unkey(key)));
                const long long kk = (long long)(((unsigned long long)(unsigned)ann_ords(S) << 32)
                                                 | (unsigned long long)(lowp | (unsigned)q));
                const bool ok = (key != 0u) && !(rv >> 17);
                kb[2 * s + h] = (ok && kk > kb[2 * s + h]) ? kk : kb[2 * s + h];
            }
        }
        __syncwarp();
        wp = wp2; wn = wn2;
#pragma unroll
        for (int s = 0; s < 8; ++s) ew[s] = ew2[s];
    }
    __syncthreads();                             /* red[] initialised */
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int i = 64 * (s >> 1) + 2 * lane + (s & 1);
        if (i < NB && kb[s] != KEY_NONE) atomicMax(&red[i], kb[s]);
    }
    __syncthreads();
    long long* kr = kres + ((long long)ch * F + f) * NB;
    for (int i = threadIdx.x; i < NB; i += PW * 32)
        if (red[i] != KEY_NONE) atomicMax(&kr[i], red[i]);
}

extern "C" __global__ void ann_fin(const long long* __restrict__ kres, const __half* __restrict__ Z,
                                   float* __restrict__ best, int* __restrict__ pk,
                                   float* __restrict__ beste, int F, int n_c, int n_ch)
{
    const int n = n_ch * F * NB;
    for (int o = blockIdx.x * blockDim.x + threadIdx.x; o < n; o += gridDim.x * blockDim.x) {
        const long long key = kres[o];
        if (key == KEY_NONE) { best[o] = NEG_INF; pk[o] = 0; beste[o] = 0.0f; continue; }
        const int i = o % NB, cf = o / NB, f = cf % F, ch = cf / F;
        const unsigned low = (unsigned)(key & 0xFFFFFFFFll);
        const int p = 0xFFFF - (int)(low >> 16), q = (int)(low & 0xFFFFu);
        const int k = p / CHUNK, t = p - k * CHUNK;
        best[o] = ann_unords((int)(key >> 32));
        pk[o] = (q << 16) | (t << 8) | k;
        beste[o] = __half2float(Z[((long long)(f * KF + k) * n_c + (long long)ch * CHUNK + t) * ZS + i]);
    }
}
"""


def _filt_body(bank, geo: dict, masked: bool) -> str:
    """One centre of every filter: stage-1 reads (each distinct row once; masked rows
    ``< -a_k`` read 0 in the warm-up centres), lag-set running sums in K3b's order, stores."""
    dmax = geo["dmax"]
    pad = "        "
    lines = []
    alld = sorted({dl for v in geo["deltas"].values() for dl in v})
    xn = {dl: f"x{'m' if dl < 0 else 'p'}{abs(dl)}" for dl in alld}
    for dl in alld:
        lines.append(f"const float {xn[dl]} = XR({dmax - dl});")
    for k, flt in enumerate(bank.filters):
        ls = flt.lag_sets()

        def xv(dl):
            if masked:
                return f"((tau < {-flt.a - dl}) ? 0.0f : {xn[dl]})"
            return xn[dl]
        if not flt.stages:
            lines.append(f"const float sc{k} = {xv(flt.d)};")
        else:
            L1 = flt.stages[0]
            for o in ls[0]:
                v = f"s{k}_0_{o}"
                lines.append(f"{v} = __fsub_rn(__fadd_rn({v}, {xv(flt.d - o)}), {xv(flt.d - o - L1)});")
            for jj in range(1, flt.order):
                Lj = flt.stages[jj]
                for o in ls[jj]:
                    v = f"s{k}_{jj}_{o}"
                    lines.append(f"{v} = __fsub_rn(__fadd_rn({v}, s{k}_{jj - 1}_{o}), s{k}_{jj - 1}_{o + Lj});")
            lines.append(f"const float sc{k} = s{k}_{flt.order - 1}_0;")
    st = []
    for k in range(len(bank)):
        st.append(f"zp[({k} * n_c + tau) * ZS] = __float2half_rn(__fmul_rn(sc{k}, sk{k}));")
        st.append(f"if (tslot >= 0) tp[{k} * tks + tau] = sc{k};")
    if masked:
        lines.append("if (tau >= 0) {")
        lines += ["    " + x for x in st]
        lines.append("}")
    else:
        lines += st
    return "\n".join(pad + x for x in lines)


def _zs(ann: AnnulusInputs) -> int:
    """Z row length: EW beams (8-padded) | NS j >= 0 | NS j < 0 (``_ZHS`` slots each)."""
    return _pad8(ann.NB) + 2 * _ZHS


def annulus_cuda_source(bank, ann: AnnulusInputs, chunk: int = _CHUNK) -> str:
    geo = _bank_geometry(bank)
    K = len(bank)
    if _PF & (_PF - 1):
        raise ValueError("_PF must be a power of two")
    if ann.H + 1 > _ZHS or chunk > 256 or K * chunk > 0xFFFF or ann.NB > 64 * 8:
        raise ValueError("pair kernel limits: H + 1 <= 256, chunk <= 256, K * chunk < 65536, NB <= 512")
    ppb = -(-K * int(chunk) // _KSPLIT)
    defs = (f"#define NB {ann.NB}\n#define H {ann.H}\n#define JP0 {ann.jp0}\n#define JN0 {ann.jn0}\n"
            f"#define CHUNK {int(chunk)}\n#define KF {K}\n#define ZS {_zs(ann)}\n#define ZHS {_ZHS}\n"
            f"#define SP {geo['span'] + _PF}\n#define PF {_PF}\n#define TS ({geo['ts']})\n"
            f"#define TA ({geo['ta']})\n#define DMAX {geo['dmax']}\n"
            f"#define FW {_FW}\n#define PW {_PW}\n#define PPB {ppb}\n")
    sinv = "\n".join(f"    const float sk{k} = s_inv[arm * KF + {k}];" for k in range(K))
    names = [f"s{k}_{jj}_{o}" for k, f in enumerate(bank.filters) for jj, lags in enumerate(f.lag_sets())
             for o in lags]
    state = ("    float " + ", ".join(f"{v} = 0.0f" for v in names) + ";") if names else ""
    filt = (_CUDA_FILT.replace("SINV", sinv).replace("STATE", state)
            .replace("BODY_MASKED", _filt_body(bank, geo, True))
            .replace("BODY_PLAIN", _filt_body(bank, geo, False)))
    return defs + _CUDA_HEAD + filt + _CUDA_PAIR3


_MODS: dict = {}


def _get_kernel(bank, ann: AnnulusInputs, chunk: int = _CHUNK):
    """``(ann_filt, ann_pair, ann_fin)`` for this bank / geometry (NVRTC, cached)."""
    key = (tuple((f.name, f.stages) for f in bank.filters), ann.NB, ann.H, ann.jp0, ann.jn0, int(chunk))
    if key not in _MODS:
        import cupy as cp
        mod = cp.RawModule(code=annulus_cuda_source(bank, ann, chunk), backend="nvrtc",
                           options=("--std=c++14",))
        _MODS[key] = tuple(mod.get_function(n) for n in ("ann_filt", "ann_pair", "ann_fin"))
    return _MODS[key]


def annulus_detect_cuda(ring, *, ring_row0: int, c_first: int, n_c: int, sigma_inv, s_inv,
                        bank, ann: AnnulusInputs, dev_tabs: dict, clip: float = 250.0,
                        chunk: int = _CHUNK, stream=None, out: Optional[dict] = None,
                        scratch: Optional[dict] = None) -> tuple:
    """CUDA launch of the annulus detector on ``ring [R, F, 2, NB]`` float16 (device):
    ``sigma_inv [F, 2]`` / ``s_inv [2, K]`` float32 device tensors; ``dev_tabs``:
    ``r_tab``, ``var_tab``, ``tap_slot`` (int32 device) and ``n_tap``. ``out`` caches the
    output tensors across calls; ``scratch`` (default ``out``) the fp16 score buffer Z
    ``[F, K, n_c, ZS]`` (grown as needed; one per engine serves every DM, the stream
    orders them). Returns ``(best, pk, beste, taps)`` device tensors (shapes as the twin)."""
    import cupy as cp
    import torch

    from ...image.tiled_combine_cuda import _ptr

    R, F, two, NB = (int(x) for x in ring.shape)
    if n_c % chunk:
        raise ValueError(f"n_c={n_c} not a multiple of chunk={chunk}")
    if R * F * 2 * NB >= 2 ** 31 or R < _PF:
        raise ValueError(f"beam ring {tuple(ring.shape)}: need R >= {_PF}, 32-bit indexing")
    n_ch = n_c // chunk
    K = len(bank)
    NT = int(dev_tabs["n_tap"])
    dev = ring.device
    geo = _bank_geometry(bank)
    ZS = _zs(ann)
    o = out if out is not None else {}
    sc = scratch if scratch is not None else o
    if o.get("best") is None or tuple(o["best"].shape) != (n_ch, F, NB) \
            or tuple(o["taps"].shape) != (2, K, F, max(NT, 1), n_c):
        o["best"] = torch.empty((n_ch, F, NB), dtype=torch.float32, device=dev)
        o["pk"] = torch.empty((n_ch, F, NB), dtype=torch.int32, device=dev)
        o["beste"] = torch.empty((n_ch, F, NB), dtype=torch.float32, device=dev)
        o["kres"] = torch.empty((n_ch, F, NB), dtype=torch.int64, device=dev)
        o["taps"] = torch.empty((2, K, F, max(NT, 1), n_c), dtype=torch.float32, device=dev)
    nz = F * K * n_c * ZS
    if sc.get("Z") is None or sc["Z"].numel() < nz or sc["Z"].device != dev:
        sc["Z"] = torch.empty(nz, dtype=torch.float16, device=dev)
    Z = sc["Z"]
    kfilt, kpair, kfin = _get_kernel(bank, ann, chunk)
    s_lo = (c_first + geo["g0"] - ring_row0) % R
    stream = stream or torch.cuda.current_stream()
    st = cp.cuda.ExternalStream(stream.cuda_stream)
    with st:
        kfilt((-(-2 * NB // (32 * _FW)), F), (32 * _FW,),
              (_ptr(ring), _ptr(sigma_inv), _ptr(s_inv), _ptr(dev_tabs["tap_slot"]), _ptr(Z),
               _ptr(o["taps"]), _ptr(o["kres"]), np.int32(F), np.int32(R), np.int32(s_lo),
               np.int32(n_c), np.float32(clip), np.int32(NT)))
        kpair((n_ch, F, _KSPLIT), (32 * _PW,),
              (_ptr(Z), _ptr(dev_tabs["r_tab"]), _ptr(dev_tabs["var_tab"]), _ptr(o["kres"]),
               np.int32(F), np.int32(n_c), np.float32(ann.aw), np.float32(ann.bw)))
        n = n_ch * F * NB
        kfin((min(-(-n // 256), 4096),), (256,),
             (_ptr(o["kres"]), _ptr(Z), _ptr(o["best"]), _ptr(o["pk"]), _ptr(o["beste"]),
              np.int32(F), np.int32(n_c), np.int32(n_ch)))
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


#: Cross ghosts. A box source of image S/N I lights EW fan beam = its column (arm S/N
#: ~0.57 I) and NS fan beam = its row (~0.42 I), so every annulus pixel in that column
#: scores ~aw * 0.57 I = 0.46 I and in that row ~bw * 0.42 I = 0.25 I. Rows / columns lit
#: by RFI (grating-lobe patterns) put box and annulus entries of comparable S/N along one
#: row or column, e.g. 261220jqjc: annulus (319, 17), box (201, 17) and (82, 17), all ~19
#: sigma, one DM -- the old one-sided rule (annulus <= 0.75x a box candidate in its
#: column, <= 0.5x in its row) let such lobes through as ring triggers (81 mixed dumps
#: 12-06..12-21, all C3-REJECTed). Symmetric since 2026-12-21: an annulus candidate is a
#: ghost if a box candidate within the merge radii (t, fine DM) lies within GHOST_PIX of
#: its column or row with S/N >= GHOST_FRAC x the annulus candidate's -- unless the two are
#: NEAR (within GHOST_NEAR_PIX on both axes, distances modulo the box image size N): a
#: source just outside the box edge shows at the box edge pixel AND in the annulus, and
#: the box image is an N-point FFT, so the same source also wraps to the opposite edge
#: (its alias: the gridding taper barely separates a source a few px outside one edge
#: from its alias just inside the other, so the alias can match its annulus S/N).
#: GHOST_FRAC: a REAL annulus source lights box pixels in its own row / column too -- the
#: wing of its wrap alias, the box edge pixel, the arms' grating lobes (~107 px in l) --
#: at up to 0.67 x its annulus S/N beyond the near zone (KB 1.75 production chain, 88
#: annulus positions, noise-free; median 0.46, 44 % >= 0.5: tests/x2/test_annulus.py),
#: so 0.5 would veto almost half of the bright real ones (whose lobes clear the box
#: threshold). 0.75 keeps them and still vetoes 31 of the 34 RFI ring-led mixed dumps of
#: 12-06..12-21 that 0.5 would (their box partners sit at a median 0.87 x).
GHOST_FRAC = 0.75
GHOST_PIX = 1
GHOST_NEAR_PIX = 4


def _near_wrapped(d: int, n_grid: Optional[int]) -> int:
    """``|d|``, or its distance to the nearest multiple of ``n_grid`` (the box image's
    FFT period) when given."""
    d = abs(int(d))
    if n_grid:
        n = int(n_grid)
        d %= n
        d = min(d, n - d)
    return d


def annulus_ghosts(cands: List[Candidate2x], box: List[Candidate2x], *, radius_t: int,
                   radius_f: int, n_grid: Optional[int] = None) -> list:
    """Per annulus candidate: ``None`` or ``(l, m, snr)`` of the box candidate (same
    DM-cycle; ``ANNULUS_FLAG`` ones are ignored) it is a cross ghost of (the brightest):
    one within ``radius_t`` / ``radius_f`` (t, fine DM), within :data:`GHOST_PIX` of the
    annulus candidate's row or column, with S/N >= :data:`GHOST_FRAC` x its S/N and not
    within :data:`GHOST_NEAR_PIX` of it on both axes (``n_grid``: the box image size;
    the near test then also takes the box image's FFT wrap, so the alias of a source
    just outside one box edge, at the opposite edge, does not veto it)."""
    box = [b for b in box if not (int(b.flags) & ANNULUS_FLAG)]
    out = []
    for c in cands:
        best = None
        cl, cm, cs = int(c.l), int(c.m), float(c.snr)
        for b in box:
            if abs(int(c.t_tier) - int(b.t_tier)) > radius_t or \
                    abs(int(c.fdm_local) - int(b.fdm_local)) > radius_f:
                continue
            bl, bm = int(b.l), int(b.m)
            if abs(cm - bm) > GHOST_PIX and abs(cl - bl) > GHOST_PIX:
                continue                                    # neither its column nor row
            if float(b.snr) < GHOST_FRAC * cs:
                continue
            if (_near_wrapped(cl - bl, n_grid) <= GHOST_NEAR_PIX
                    and _near_wrapped(cm - bm, n_grid) <= GHOST_NEAR_PIX):
                continue                                    # the source itself / its alias
            if best is None or b.snr > best[2]:
                best = (bl, bm, round(float(b.snr), 2))
        out.append(best)
    return out


# ---------------------------------------------------------------------------------------
# R3b: Layer-2 burn-in (annulus only) and the emit gate
# ---------------------------------------------------------------------------------------
class AnnLayer2:
    """Annulus Layer-2 normaliser: a convergence-gated robust burn-in in front of the
    production :class:`~dsart.noise_norm.layer2.Layer2State` (unchanged; the box keeps its
    own).

    Why (2026-12-05 shadow JSONL, e.g. half 0 d16 q32 at the 16:43:40 arm): Layer2State's
    burn-in is a Welford mean whose FIRST cube replaces the seed, and its ``sigma_max_ratio``
    clamp is armed from cube 1. A too-low first-cube sigma (cause unconfirmed) therefore
    drops ``s_k`` to the per-kernel floor, every later (normal) cube is > 4x it and rejected
    until the 64-cube escape (~13 s), NOISE_WARMUP is cleared after 30 cubes, and the annulus
    logs S/N 40-60 entries (~16x inflated) for ~7 s after every such arm.

    Here, while burning in: the divisor is the per-kernel MEDIAN of the buffered valid
    cubes' sigma (the last ``2 n_burnin``; the seed until the first; floored like the EMA),
    with no ratio clamp; burn-in
    ends once >= ``n_burnin`` valid cubes are in AND the median of the last ``n_conv`` of
    them agrees with the median of the buffer (the last ``2 n_burnin``) within ``conv_tol``
    for every kernel -- or, failing that, after ``max_burnin`` cubes (``forced``). The
    Layer2State then takes over with ``s_k`` = that median and its burn-in done (EMA + clamp
    from there). ``n_burnin == 0`` is the Layer2State alone (the twins' tests).
    """

    N_CONV = 10
    CONV_TOL = 0.10
    MAX_BURNIN = 300                  # cubes (~60 s at 0.2 s): then hand over regardless

    def __init__(self, base, *, seeds, floors, n_burnin: int, n_conv: Optional[int] = None,
                 conv_tol: Optional[float] = None, max_burnin: Optional[int] = None) -> None:
        self.base = base
        self.n_burnin = max(0, int(n_burnin))
        self.n_conv = max(1, min(int(n_conv or self.N_CONV), max(1, self.n_burnin)))
        self.conv_tol = float(self.CONV_TOL if conv_tol is None else conv_tol)
        self.max_burnin = max(int(self.MAX_BURNIN if max_burnin is None else max_burnin),
                              self.n_burnin)
        self.seeds = np.asarray(seeds, dtype=np.float64).reshape(-1)
        self.floors = np.broadcast_to(np.asarray(floors, dtype=np.float64),
                                      self.seeds.shape).copy()
        self.div = np.maximum(self.seeds, self.floors)
        self.buf: collections.deque = collections.deque(maxlen=max(2 * self.n_burnin,
                                                                   self.n_conv))
        self.cubes = 0
        self.n_valid = 0
        self.done = self.n_burnin == 0
        self.forced = False
        self.burnin_cubes: Optional[int] = 0 if self.done else None

    @property
    def warming(self) -> bool:
        return not self.done

    def s_k_np(self) -> np.ndarray:
        """The divisor the detector uses now (``[2 K]`` float64)."""
        if self.done:
            return self.base._s_k.detach().cpu().numpy().astype(np.float64).reshape(-1)
        return self.div.copy()

    def _converged(self) -> bool:
        b = np.asarray(self.buf)
        if b.shape[0] < max(self.n_burnin, self.n_conv):
            return False
        full = np.median(b, axis=0)
        recent = np.median(b[-self.n_conv:], axis=0)
        return bool(np.all(np.abs(recent / np.maximum(full, 1e-30) - 1.0) <= self.conv_tol))

    def _handover(self, forced: bool) -> None:
        import torch

        b = self.base
        b._s_k = torch.as_tensor(self.div, dtype=b._s_k.dtype, device=b._s_k.device).clone()
        b._cube_count = max(int(b.n_burnin), 1)             # EMA + clamp from here
        b._per_kernel_clamp_streak.zero_()
        self.done, self.forced, self.burnin_cubes = True, bool(forced), int(self.cubes)

    def update_and_query(self, *, per_kernel_sigma, valid: bool = True) -> tuple:
        """Same contract as ``Layer2State.update_and_query(per_kernel_sigma=...)``:
        ``(s_k after this cube, warming)``."""
        import torch

        if self.done:
            sig = per_kernel_sigma
            if not torch.is_tensor(sig):
                sig = torch.as_tensor(np.asarray(sig, dtype=np.float32))
            s, w = self.base.update_and_query(per_kernel_sigma=sig, valid=valid)
            return s, bool(w)
        self.cubes += 1
        if valid:
            sig = per_kernel_sigma
            if hasattr(sig, "detach"):
                sig = sig.detach().cpu().numpy()
            sig = np.asarray(sig, dtype=np.float64).reshape(-1)
            sig = np.where(np.isfinite(sig) & (sig > 0), sig, self.div)   # degenerate kernel
            self.buf.append(sig)
            self.n_valid += 1
            self.div = np.maximum(np.median(np.asarray(self.buf), axis=0), self.floors)
        conv = self.n_valid >= self.n_burnin and self._converged()
        if conv or self.cubes >= self.max_burnin:
            self._handover(forced=not conv)
        return torch.as_tensor(self.div, dtype=torch.float32), not self.done


@dataclass(frozen=True)
class AnnulusEmitRules:
    """What an annulus candidate needs to reach C1 (see the module docstring, "Emit gate").
    Measured on the 2026-12-05 shadow JSONL (3.57 fleet-hours, 11:00-17:03 UTC)."""

    threshold: float = 12.0              # annulus emit S/N (decode / log stay at the C1 base)
    min_valid_fraction: float = 1.0      # PARTIAL_FANIN below this -> never emitted
    exclude_filters: tuple = ("q64",)    # 33.5 / 67 ms: wider than any extragalactic C2 class
    #: widest emitted filter in EXTERNAL samples (2x: 524.288 us) = C1's width cap
    #: (``C1CycleConfig.max_width_ext``, 32 = 16.8 ms). Filter names are tier-relative: tier B
    #: (1.048576 ms) q32 is 64 external samples = 33.5 ms, which the q64-only exclusion let
    #: through. On 12-06 05:40-16:43 those were 316 of the 490 emitted ring rows (64 %); C1
    #: dropped them (or, >= 20 sigma, escaped them to C2 where no extragalactic class takes
    #: > 16.8 ms) after they had taken the cycle's 2 annulus slots. None = no width rule.
    max_width_ext: Optional[int] = 32
    arm_min_share: float = 0.5           # E >= f aw S and N >= f bw S ("balanced")
    dense_max: int = 6                   # > this many balanced entries in a DM-cycle ...
    dense_frac: float = 0.5              # ... counting those >= frac x its brightest
    multi_dm: int = 2                    # balanced entries in >= this many coarse DMs ...
    multi_frac: float = 0.5              # ... whose brightest is >= frac x the cycle's
    hot_cycles: int = 4                  # column +-hot_col_pix seen in >= this many cycles
    hot_span_s: float = 60.0             # ... spanning >= this
    hot_window_s: float = 600.0          # ... within this
    hot_col_pix: int = 1

    def as_dict(self) -> dict:
        d = asdict(self)
        d["exclude_filters"] = list(self.exclude_filters)
        return d


#: veto reasons, in the order they are tested
VETO_REASONS = ("ghost", "warmup", "partial", "threshold", "wide", "arm_balance", "dense",
                "multi_dm", "hot_column")


class AnnulusEmitGate:
    """Per-half emit verdicts for one cycle's decoded annulus candidates (all DMs).

    The RFI rules (``dense``, ``multi_dm``, ``hot_column``) count only BALANCED non-ghost
    entries: a real source's own cross response (its NS row at high N / noise E, its EW
    column) is unbalanced, and 1-D fan-beam sidelobes sit below ``dense_frac`` of it, so a
    bright real annulus burst does not veto itself. ``hot_column`` state is kept per EW
    beam (candidate ``m``) as the distinct cycles with a balanced entry, newest last."""

    def __init__(self, rules: AnnulusEmitRules, *, aw: float, bw: float, cycle_s: float) -> None:
        self.rules = rules
        self.aw = float(aw)
        self.bw = float(bw)
        self.cycle_s = float(cycle_s)
        self._cols: Dict[int, collections.deque] = {}
        # a full deque holds >= maxlen distinct cycles, i.e. spans >= hot_span_s: still hot
        self._maxlen = max(64, int(rules.hot_span_s / max(self.cycle_s, 1e-6)) + 2 * rules.hot_cycles)
        self._last_k: Optional[int] = None
        self._n_sweep = 0

    def balanced(self, snr: float, e, n) -> bool:
        if e is None or n is None:
            return False
        f = self.rules.arm_min_share
        return e >= f * self.aw * snr and n >= f * self.bw * snr

    def _hot(self, m: int, t: float) -> bool:
        r = self.rules
        dqs = []
        for mm in range(m - r.hot_col_pix, m + r.hot_col_pix + 1):
            dq = self._cols.get(mm)
            if not dq:
                continue
            while dq and t - dq[0][0] > r.hot_window_s:
                dq.popleft()
            if dq:
                dqs.append(dq)
        if not dqs:
            return False
        if any(len(dq) >= r.hot_cycles and t - dq[0][0] >= r.hot_span_s for dq in dqs):
            return True                       # one column alone (deques hold distinct cycles)
        seen = {kk for dq in dqs for _, kk in dq}
        t0 = min(dq[0][0] for dq in dqs)
        return len(seen) >= r.hot_cycles and t - t0 >= r.hot_span_s

    def _add(self, m: int, k: int, t: float) -> None:
        dq = self._cols.get(m)
        if dq is None:
            dq = self._cols[m] = collections.deque(maxlen=self._maxlen)
        if not dq or dq[-1][1] != k:
            dq.append((t, k))

    def _sweep(self, t: float) -> None:
        w = self.rules.hot_window_s
        for m in [m for m, dq in self._cols.items() if not dq or t - dq[-1][0] > w]:
            del self._cols[m]

    def verdicts(self, k: int, items: Sequence[tuple]) -> List[Optional[str]]:
        """``items``: ``(cand, e, n, ghost, valid_fraction)`` per decoded candidate of
        cycle ``k`` (every DM of the half). Returns the veto reason per item (None = emit)
        and records the cycle's balanced entries for ``hot_column``."""
        r = self.rules
        k = int(k)
        t = k * self.cycle_s
        if self._last_k is not None and k < self._last_k:
            self._cols.clear()                # cycle numbering restarted (re-anchor)
        self._last_k = k
        bal = [g is None and self.balanced(float(c.snr), e, n) for c, e, n, g, _v in items]
        dmax: Dict[int, float] = {}
        for (c, *_r), b in zip(items, bal):
            if b:
                dmax[int(c.d)] = max(dmax.get(int(c.d), 0.0), float(c.snr))
        cmax = max(dmax.values()) if dmax else 0.0
        dcount = collections.Counter(
            int(c.d) for (c, *_r), b in zip(items, bal)
            if b and float(c.snr) >= r.dense_frac * dmax[int(c.d)])
        multi = sum(1 for v in dmax.values() if v >= r.multi_frac * cmax) >= r.multi_dm
        out: List[Optional[str]] = []
        for (c, e, n, g, vf), b in zip(items, bal):
            fl = int(c.flags)
            if g is not None:
                why = "ghost"
            elif fl & NOISE_WARMUP_FLAG:
                why = "warmup"
            elif (fl & PARTIAL_FANIN_FLAG) and float(vf) < r.min_valid_fraction:
                why = "partial"
            elif float(c.snr) < r.threshold:
                why = "threshold"
            elif c.filt in r.exclude_filters or (
                    r.max_width_ext is not None and int(c.width_ext) > int(r.max_width_ext)):
                why = "wide"
            elif not b:
                why = "arm_balance"
            elif dcount.get(int(c.d), 0) > r.dense_max:
                why = "dense"
            elif multi:
                why = "multi_dm"
            elif self._hot(int(c.m), t):
                why = "hot_column"
            else:
                why = None
            out.append(why)
        for (c, *_r), b in zip(items, bal):
            if b:
                self._add(int(c.m), k, t)
        self._n_sweep += 1
        if self._n_sweep % 256 == 0:
            self._sweep(t)
        return out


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
        base = Layer2State(
            n_kernels=2 * self.K, cube_cadence_s=float(cad), tau_s=cfg.layer2_tau_s,
            n_burnin=cfg.layer2_n_burnin, n_kernel_max_t=1, sigma_floor=floors,
            sigma_max_ratio=cfg.layer2_max_ratio, clamp_escape_cubes=cfg.layer2_escape)
        base._s_k.copy_(torch.as_tensor(np.tile(bank.seeds, 2), dtype=base._s_k.dtype))
        self.seeds = np.tile(np.asarray(bank.seeds, dtype=np.float64), 2)
        self.layer2 = AnnLayer2(base, seeds=self.seeds, floors=floors,
                                n_burnin=cfg.layer2_n_burnin)
        self.image_hi: Optional[int] = None
        self.ring = (np.zeros((self.R, self.F, 2, NB), dtype=np.float16)
                     if cfg.backend == "cpu" else None)
        self.ok = False                       # this cycle's phases ran (GPU A -> B -> C)
        self.h = None                         # GPU: phase B's pinned D2H (host tensors)
        self.h_ev = None
        self.sigma_last = None
        self.s_k_last = None

    def rows(self, st, k: int) -> tuple:
        t0, t1 = st.spec.cycle_rows(k)
        lo = t0 - st.history
        if self.image_hi is not None and lo <= self.image_hi <= t1:
            lo = max(lo, self.image_hi)
        return t0, t1, lo

    def s_k(self) -> np.ndarray:
        return self.layer2.s_k_np().reshape(2, self.K)


class AnnulusEngine:
    """The annulus runner owned by :class:`~.engine.OwnerEngine` (``eng.annulus``).

    Engine hooks (each guarded by ``annulus_mode != "off"`` and per-DM
    ``inp.annulus is not None``; none raises into the cycle):

    * CPU / twin path: :meth:`cpu_dm` after the box's DM-cycle (``_process_dm``);
    * GPU phased path (``_process_cycle_phased``): :meth:`gpu_image` for every annulus
      DM at the start of phase B, right after the Layer-1 D2H (K1 + beam GEMMs into the
      beam ring + Layer-1 on the device: the GPU runs it while the host does the box's
      Layer-1 updates), :meth:`gpu_detect` per DM after its K3b launch (detector + top-k +
      Layer-2 sigma + their D2H into pinned memory, covered by the engine's phase-B wait),
      and :meth:`finish_cycle` from ``process_cycle`` after the phased cycle, before the
      C1 merge (Layer-2 update, decode, log / emit).

    These positions leave every line that the Phase O rewrite of the phased cycle
    (x2/kbring) changed untouched.
    """

    MAX_LOG_PER_CYCLE = 32           # JSONL records per cycle (all DMs)
    MAX_NODE_LOG_PER_CYCLE = 3       # node-log lines per cycle (the brightest)
    MAX_DECODE_PER_DM = 32           # above-threshold entries decoded per DM-cycle
    MAX_JSONL_BYTES = 256 << 20      # JSONL rotated to .1 beyond this (one generation kept)
    RULES = AnnulusEmitRules()       # the emit gate (shadow: evaluated and logged only)

    def __init__(self, eng) -> None:
        cfg = eng.cfg
        self.eng = eng
        self.mode = str(cfg.annulus_mode)
        if self.mode not in ("shadow", "emit"):
            raise ValueError(f"annulus_mode={self.mode!r} (off|shadow|emit)")
        self.dm: Dict[int, _AnnDm] = {}
        for d, st in eng.states.items():
            if st.inp.annulus is not None:
                if st.inp.annulus.n_grid != cfg.n_grid:
                    raise ValueError(f"DM {d}: annulus n_grid {st.inp.annulus.n_grid} != {cfg.n_grid}")
                self.dm[d] = _AnnDm(st, st.inp.annulus, eng)
        self.dir = getattr(cfg, "annulus_dir", None) or next(
            (x.ann.out_dir for x in self.dm.values() if x.ann.out_dir), None)
        self.cycle = None
        self.c_cycle = dict(cands=0, logged=0, ghosts=0, max_snr=0.0, ms=0.0, would_emit=0)
        self.totals = dict(cands=0, logged=0, ghosts=0, errors=0, cycles=0, would_emit=0,
                           emitted=0)
        self.vetoes = collections.Counter()
        self.last_error: Optional[str] = None
        self.warming = True
        from .geometry import CYCLE_NATIVE
        any_ann = next(iter(self.dm.values())).ann if self.dm else None
        self.rules = replace(self.RULES, min_valid_fraction=float(
            getattr(cfg, "annulus_emit_min_vf", self.RULES.min_valid_fraction)))
        self.gate = AnnulusEmitGate(self.rules, aw=(any_ann.aw if any_ann else 0.8),
                                    bw=(any_ann.bw if any_ann else 0.6),
                                    cycle_s=CYCLE_NATIVE * 32.768e-6)
        self._pend: list = []                 # this cycle's decoded DMs, concluded together
        self._pend_k: Optional[int] = None
        self._visited: set = set()            # CPU path: annulus DMs done this cycle
        self._visited_k: Optional[int] = None
        self._gpu = None
        if eng._gpu is not None and self.dm:
            self._gpu_init()

    @classmethod
    def maybe(cls, eng) -> Optional["AnnulusEngine"]:
        """The runner, or None when off / no DM carries AnnulusInputs. A set-up failure
        (device memory, NVRTC, a bad table) never stops the box search: it is logged,
        kept in ``eng.annulus_error`` (published by ``annulus_status``) and the engine runs
        without the annulus."""
        if eng.cfg.annulus_mode == "off" or not any(
                st.inp.annulus is not None for st in eng.states.values()):
            return None
        try:
            return cls(eng)
        except Exception as exc:                            # noqa: BLE001 -- box search first
            _LOG.exception("annulus set-up failed: the box search runs without the annulus")
            eng.annulus_error = f"set-up failed: {exc!r}"[:300]
            return None

    # ------------------------------------------------------------------ bookkeeping
    def _new_cycle(self, k: int) -> None:
        if self.cycle != k:
            self.cycle = k
            self.c_cycle = dict(cands=0, logged=0, ghosts=0, max_snr=0.0, ms=0.0, would_emit=0)
            self.totals["cycles"] += 1

    def _err(self, where: str, d: int) -> None:
        self.totals["errors"] += 1
        self.last_error = f"{where} d={d}"
        if self.totals["errors"] <= 20 or self.totals["errors"] % 1000 == 0:
            _LOG.warning("annulus %s failed for DM %d (ignored; %d errors)", where, d,
                         self.totals["errors"], exc_info=True)

    def status(self) -> dict:
        """Counters for the mon payload (OPS wires it): mode, last cycle's candidate count
        above threshold / logged / cross ghosts / max S/N (ghosts excluded), totals,
        warm-up, per-arm Layer-1 sigma medians, errors."""
        sig = [x.sigma_last for x in self.dm.values() if x.sigma_last is not None]
        any_ann = next(iter(self.dm.values())).ann if self.dm else None
        return dict(
            mode=self.mode, n_dm=len(self.dm), cycle=self.cycle,
            cands_cycle=int(self.c_cycle["cands"]), logged_cycle=int(self.c_cycle["logged"]),
            ghosts_cycle=int(self.c_cycle["ghosts"]),
            max_snr_cycle=float(self.c_cycle["max_snr"]), host_ms_cycle=float(self.c_cycle["ms"]),
            cands_total=int(self.totals["cands"]), logged_total=int(self.totals["logged"]),
            ghosts_total=int(self.totals["ghosts"]),
            cycles=int(self.totals["cycles"]), errors=int(self.totals["errors"]),
            last_error=self.last_error, warming=bool(self.warming),
            # per-DM sigma arrays have different row counts (fine DMs per tier: 35 / 30):
            # concatenate, never np.median of a ragged list
            sigma_l1_med=([float(np.median(np.concatenate([np.asarray(s)[:, a].ravel()
                                                           for s in sig]))) for a in (0, 1)]
                          if sig else None),
            expected_ratio=(any_ann.expected_ratio if any_ann else None),
            n_pixels=(any_ann.n_pixels() if any_ann else None),
            jsonl=self._jsonl_path(),
            # emit gate: would-emit counts are evaluated in shadow too
            would_emit_cycle=int(self.c_cycle["would_emit"]),
            would_emit_total=int(self.totals["would_emit"]),
            emitted_total=int(self.totals["emitted"]),
            vetoes_total={k: int(v) for k, v in self.vetoes.items()},
            rules=self.rules.as_dict(),
            layer2=self._layer2_status(),
        )

    def _layer2_status(self) -> Optional[dict]:
        """Burn-in progress and the annulus-own noise level: ``s_rel[arm][filter]`` =
        median over DMs of the current divisor / the seed (the box bank's ||h||_2) -- the
        measurement an annulus-own seed table would be built from."""
        if not self.dm:
            return None
        xs = list(self.dm.values())
        rel = np.median(np.stack([x.layer2.s_k_np() / np.maximum(x.seeds, 1e-30) for x in xs]),
                        axis=0).reshape(2, -1)
        cubes = [x.layer2.burnin_cubes for x in xs if x.layer2.burnin_cubes is not None]
        return dict(burnin_done=sum(x.layer2.done for x in xs), n_dm=len(xs),
                    burnin_cubes_max=(max(cubes) if cubes else None),
                    burnin_forced=sum(x.layer2.forced for x in xs),
                    s_rel=[[round(float(v), 4) for v in row] for row in rel])

    def _jsonl_path(self) -> Optional[str]:
        if not self.dir:
            return None
        return str(Path(self.dir) / f"annulus_half{int(self.eng.plan.half)}.jsonl")

    def _record(self, k: int, recs: list) -> None:
        """Count, JSONL-log and node-log one cycle's decoded candidates (all DMs).
        ``recs``: ``(st, res, cand, e, n, ghost, veto)``. Logged first: would-emit, then
        non-ghosts by S/N, then ghosts (``MAX_LOG_PER_CYCLE`` records per cycle)."""
        if not recs:
            return
        n_g = sum(r[5] is not None for r in recs)
        self.c_cycle["cands"] += len(recs)
        self.totals["cands"] += len(recs)
        self.c_cycle["ghosts"] += n_g
        self.totals["ghosts"] += n_g
        real = [r[2].snr for r in recs if r[5] is None]
        if real:
            self.c_cycle["max_snr"] = max(self.c_cycle["max_snr"], max(real))
        room = self.MAX_LOG_PER_CYCLE - self.c_cycle["logged"]
        order = sorted(range(len(recs)), key=lambda i: (recs[i][6] is not None,
                                                        recs[i][5] is not None, -recs[i][2].snr))
        keep = [recs[i] for i in order[:max(0, room)]]
        if not keep:
            return
        self.c_cycle["logged"] += len(keep)
        self.totals["logged"] += len(keep)
        lines = []
        n_node = self.MAX_NODE_LOG_PER_CYCLE - (self.c_cycle["logged"] - len(keep))
        for ic, (st, res, c, e, n, g, why) in enumerate(keep):
            rec = dict(utc=time.time(), mode=self.mode, half=int(c.half), cycle=int(k), d=int(c.d),
                       tier=c.tier, fdm_local=int(c.fdm_local), fine_global=int(c.fine_global),
                       dm=float(c.dm), l=int(c.l), m=int(c.m), t_tier=int(c.t_tier),
                       event_specnum=int(c.event_specnum), width_ext=int(c.width_ext),
                       filt=c.filt, snr=round(float(c.snr), 3), snr_ew=e, snr_ns=n,
                       flags=int(c.flags), valid_fraction=float(res.valid_fraction),
                       ghost_of=(list(g) if g is not None else None),
                       emit=why is None, veto=why)
            lines.append(json.dumps(rec, separators=(",", ":")))
            if ic < n_node and g is None:
                _LOG.info("annulus cand d=%d f=%d l=%d m=%d t=%d %s snr=%.2f (ew %.2f ns %.2f) "
                          "flags=%#x %s", c.d, c.fdm_local, c.l, c.m, c.t_tier, c.filt, c.snr,
                          e if e is not None else float("nan"),
                          n if n is not None else float("nan"), c.flags,
                          "EMIT" if why is None else f"veto={why}")
        p = self._jsonl_path()
        if p:
            try:
                Path(p).parent.mkdir(parents=True, exist_ok=True)
                try:
                    if os.path.getsize(p) > self.MAX_JSONL_BYTES:      # bounded: <= 2x per half
                        os.replace(p, p + ".1")
                except FileNotFoundError:
                    pass
                with open(p, "a") as fh:
                    fh.write("\n".join(lines) + "\n")
            except OSError:
                self._err("jsonl", keep[0][0].spec.d)

    def _flags(self, warming: bool, vfrac: float) -> int:
        return (NOISE_WARMUP_FLAG if warming else 0) | (PARTIAL_FANIN_FLAG if vfrac < 1.0 else 0)

    def _decode(self, st, k: int, x: _AnnDm, vals, idx, pk, beste, warming: bool, res) -> list:
        """Decode one DM-cycle; the candidates wait in ``_pend`` for :meth:`_conclude`
        (the emit gate needs every DM of the half-cycle)."""
        eng, cfg, spec = self.eng, self.eng.cfg, st.spec
        n_ch = spec.hop // cfg.chunk
        cands, comp = decode_annulus(
            vals, idx, pk, beste, shape=(n_ch, x.F, x.ann.NB), ann=x.ann,
            c_first=res.t0 - st.delay, chunk=cfg.chunk, bank=eng.bank, threshold=cfg.threshold,
            spec=spec, half=eng.plan.half, ext_factor=eng.plan.ext_factor(spec),
            radius_t=cfg.radius_t, radius_f=cfg.radius_f, radius_lm=cfg.radius_lm,
            flags=self._flags(warming, res.valid_fraction), max_entries=self.MAX_DECODE_PER_DM)
        if cands:
            ghost = annulus_ghosts(cands, res.candidates, radius_t=cfg.radius_t,
                                   radius_f=cfg.radius_f, n_grid=cfg.n_grid)
            if self._pend and self._pend_k != k:
                self._conclude(self._pend_k)      # a stale cycle (an earlier DM failed)
            self._pend_k = k
            self._pend.append((st, res, cands, comp, ghost))
        return cands

    def _conclude(self, k: Optional[int]) -> list:
        """The emit gate over the pending DM-cycles of cycle ``k``; logs everything and
        (``emit``) appends the passing candidates to their DM's cycle result. Returns the
        passing candidates (would-emit in shadow)."""
        pend, self._pend, self._pend_k = self._pend, [], None
        if not pend or k is None:
            return []
        try:
            items, owners = [], []
            for st, res, cands, comp, ghost in pend:
                for c, g in zip(cands, ghost):
                    e, n = comp.get((c.t_tier, c.fdm_local, c.l, c.m), (None, None))
                    items.append((c, e, n, g, float(res.valid_fraction)))
                    owners.append((st, res))
            why = self.gate.verdicts(int(k), items)
        except Exception:                                   # noqa: BLE001 -- real time first
            self._err("emit_gate", int(pend[0][0].spec.d))
            return []
        passed = []
        recs = []
        for (c, e, n, g, _v), w, (st, res) in zip(items, why, owners):
            recs.append((st, res, c, e, n, g, w))
            if w is None:
                passed.append(c)
                if self.mode == "emit":
                    res.candidates.append(c)
            else:
                self.vetoes[w] += 1
        self.c_cycle["would_emit"] += len(passed)
        self.totals["would_emit"] += len(passed)
        if self.mode == "emit":
            self.totals["emitted"] += len(passed)
        self._record(int(k), recs)
        return passed

    # ------------------------------------------------------------------ CPU path
    def cpu_dm(self, st, k: int, res) -> list:
        """Serial annulus DM-cycle (twins): image the new rows, Layer-1, detect,
        Layer-2, decode. Returns the decoded candidates; after the cycle's last annulus DM
        the emit gate runs (:meth:`_conclude`; ``emit`` appends the passing ones)."""
        x = self.dm.get(st.spec.d)
        if x is None:
            return []
        a = time.perf_counter()
        self._new_cycle(k)
        if self._visited_k != k:
            self._visited, self._visited_k = set(), k
        try:
            out = self._cpu_dm(st, k, res, x)
        except Exception:                                   # noqa: BLE001 -- real time first
            self._err("cpu_dm", st.spec.d)
            out = []
        self._visited.add(st.spec.d)
        if self._visited >= set(self.dm):
            self._conclude(self._pend_k)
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
        l2i, sp = _l2_plan(flat.shape[1], cfg.layer2_max_samples)
        if l2i is not None:
            flat = flat[:, l2i]
        sg = sigma_clipped_std_batched(
            torch.from_numpy(np.ascontiguousarray(flat).reshape(2 * x.K * sp, -1)))
        sig_k = torch.sqrt(torch.square(sg).reshape(2 * x.K, sp).mean(dim=1))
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
        self._zscratch: dict = {}             # fp16 detector scores, shared by the DMs
        for d, x in self.dm.items():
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
                gw = beam_gemm_weights(ann, sx=_GEMM_SX)
                gw["W16"] = [torch.as_tensor(W, dtype=torch.float16, device=dev) for W in gw["W"]]
                del gw["W"]
                wcache[key] = gw
            x.gw = wcache[key]
            x.l1_tt = torch.as_tensor(x.l1_t, dtype=torch.int32, device=dev).contiguous()
            x.l1_bt = torch.as_tensor(x.l1_b, dtype=torch.int32, device=dev).contiguous()
            x.l1_smp = torch.empty((2 * x.F, x.l1_t.shape[-1]), dtype=torch.float32, device=dev)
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
        # the detector's fp16 score buffer, sized for the largest DM (not inside a cycle)
        nz = max(x.F * x.K * x.hop * _zs(x.ann) for x in self.dm.values())
        self._zscratch["Z"] = torch.empty(nz, dtype=torch.float16, device=dev)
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
        """Start of phase B (after the box's phase A): K1 with the annulus CSR + the beam
        GEMMs into the device beam ring for the cycle's new rows, then Layer-1 per (fine
        DM, arm) on the device (no host round trip)."""
        x = self.dm.get(st.spec.d)
        if x is None:
            return
        a = time.perf_counter()
        self._new_cycle(k)
        x.ok = False
        x.h = None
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
        Ws, offs, lda, nhp = gw["W16"], gw["offs"], gw["lda"], gw["nhp"]
        pe, pn = gw["pe"], gw["pn"]
        pack, ring_write, l1_gather = _img_kernels()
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
                gout = torch.empty((4, B, nhp), dtype=torch.float16, device=gpu.dev)
                with cst:
                    pack((-(-(pe + pn) // 256), B), (256,),
                         (_ptr(uv), _ptr(u16), np.int32(x.n_act), np.int32(gw["n_ew"]),
                          np.int32(pe), np.int32(pn), np.int32(lda), np.float32(_GEMM_SX)))
                for q in range(4):
                    torch.mm(u16[:, offs[q]:offs[q] + Ws[q].shape[0]], Ws[q], out=gout[q])
                with cst:
                    ring_write((-(-2 * ann.NB // 256), n, x.F), (256,),
                               (_ptr(gout), _ptr(x.ring_dev), np.int32(x.F), np.int32(n),
                                np.int32(ann.H), np.int32(nhp), np.int32(x.R),
                                np.int32(r0 % x.R)))
            x.image_hi = t1 if x.image_hi is None else max(x.image_hi, t1)
            M = int(x.l1_smp.shape[1])
            with cst:
                l1_gather((min(-(-2 * x.F * M // 256), 4096),), (256,),
                          (_ptr(x.ring_dev), _ptr(x.l1_tt), _ptr(x.l1_bt), _ptr(x.l1_smp),
                           np.int32(x.F), np.int32(ann.NB), np.int32(M), np.int32(x.R),
                           np.int32(int(t0) % x.R)))
            smp = x.l1_smp
            sig = torch.empty(2 * x.F, dtype=torch.float32, device=gpu.dev)
            launch_clipstd_rows(smp.contiguous(), sig, stream=stream)
            sig = torch.clamp_min(sig, float(cfg.layer1_floor))
            x.sig_dev = sig
            x.sig_inv_dev = (1.0 / sig).view(x.F, 2).contiguous()
            gpu._mark(spec.d, "ann_img", ea, gpu._ev(stream))

    def gpu_detect(self, st, k: int, b_dev: Optional[dict] = None) -> None:
        """Phase B (after the DM's K3b launches): the detector + top-k + Layer-2 sigma on
        the device, then their (small) D2H into pinned memory on the compute stream --
        before the engine's phase-B D2H, whose one wait therefore covers it. ``b_dev``
        (the engine's dict) is not touched."""
        x = self.dm.get(st.spec.d)
        if x is None or not x.ok:
            return
        a = time.perf_counter()
        try:
            self._gpu_detect(st, k, x)
        except Exception:                                   # noqa: BLE001
            x.ok = False
            self._err("gpu_detect", st.spec.d)
        self.c_cycle["ms"] += 1e3 * (time.perf_counter() - a)

    def _gpu_detect(self, st, k: int, x: _AnnDm) -> tuple:
        import torch

        from .gpu_backend import _OnStream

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
                clip=cfg.clip_sigma, chunk=cfg.chunk, stream=stream, out=x.out,
                scratch=self._zscratch)
            flat = best.view(-1)
            kk = int(min(max(1, eng._n_top(spec)), flat.numel()))
            vals, idx = torch.topk(flat, kk)
            pks = pk.view(-1)[idx]
            es = beste.view(-1)[idx]
            K2 = 2 * x.K
            tf = taps.view(K2, -1)
            key = (int(tf.shape[1]), int(cfg.layer2_max_samples))
            if getattr(x, "l2_plan", (None,))[0] != key:
                l2i, sp = _l2_plan(*key)
                x.l2_plan = (key, None if l2i is None else torch.as_tensor(l2i, device=gpu.dev), sp)
            _key, l2i, sp = x.l2_plan
            work = tf[:, l2i].contiguous() if l2i is not None else tf.clone()
            l2s = torch.empty(K2 * sp, dtype=torch.float32, device=gpu.dev)
            _clipstd(work.view(K2 * sp, -1), l2s, stream=stream)
            l2 = torch.sqrt(torch.square(l2s).view(K2, sp).mean(dim=1))
            gpu._mark(spec.d, "ann_det", ea, gpu._ev(stream))
            x.h = tuple(v.to("cpu", non_blocking=True) for v in (vals, idx, pks, es, l2, x.sig_dev))
            x.h_ev = torch.cuda.Event()
            x.h_ev.record(stream)

    def finish_cycle(self, k: int, per_dm: dict) -> list:
        """After the phased cycle (``OwnerEngine.process_cycle``, before the C1 merge):
        :meth:`finish` (decode) for every annulus DM with a result, then the emit gate
        (:meth:`_conclude`). Returns the passing candidates."""
        for d in self.dm:
            if d in per_dm:
                self.finish(self.eng.states[d], k, per_dm[d])
        a = time.perf_counter()
        out = self._conclude(self._pend_k)
        self.c_cycle["ms"] += 1e3 * (time.perf_counter() - a)
        return out

    def finish(self, st, k: int, res) -> list:
        """Phase C: Layer-2 update (decode used the state before it), decode (log / emit
        follow in :meth:`finish_cycle`). ``res`` is the DM's ``DmCycleResult`` (valid
        fraction; emit target)."""
        x = self.dm.get(st.spec.d)
        if x is None or not x.ok or x.h is None:
            return []
        a = time.perf_counter()
        try:
            x.h_ev.synchronize()                   # done: the engine's phase-B wait covered it
            h = tuple(t.numpy() for t in x.h)
            x.h = None
            out = self._finish(st, k, h, res, x)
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
