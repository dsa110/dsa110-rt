"""Owner engine: one search half, all its owned coarse DMs (plan "Search").

Per owned DM, per cycle (201.326592 ms, aligned to absolute native sample
``k * 6144``; ``hop`` = 384 tier-A / 192 tier-B / 192 1x samples):

1. **K0** fetch the stream rows the cycle needs that are not yet resident
   (``ring.wait_window``) into the DM's time-minor code ring; flagged rows
   are zero-filled;
2. **K1** CSR combine every fine DM of the DM at its stage-2 shifts
   (variable ``n_fdm`` per DM, straight from the plan);
3. **K2/K3a** column/row inverse FFT -> masked, scaled fp16 rows of the
   DM's image ring (``hop`` + the widest filter's support; the first cycle
   also images the history -- no re-imaged overlap afterwards);
4. **Layer-1** per fine DM on this cycle's new rows; the sigma the detector
   divides by travels in the cycle's work record (``same_cycle``: this
   cycle's own estimate; ``lagged``: the previous cycle's, today's fused
   1-cube lag) -- never a shared "previous" variable another in-flight
   cycle could overwrite (the 2026-09-23 sigma-feedback flood class);
5. **K3b** streaming detector: per (pixel, 64-centre chunk) max over
   (centre, filter) + packed ``(t, k)``, plus Layer-2 taps;
6. **Layer-2** per DM (``noise_norm.layer2.Layer2State``): decode with
   the state before this cycle, update after (today's single-pass order);
7. **decode** today's top-k + merge-radius selection on the chunk maxima
   -> :class:`Candidate2x` in external-clock units with global fine-DM
   indices; optional C1 cross-kernel merge across the half's DMs.

Amplitude regime (Phase 0 study 2, option B): the image scale defaults to
``1 / expected_image_sigma`` = ``N^2 / sqrt(sum n V)`` on top of irfft2's
1/N^2, so the raw image is in sigma (1.00); Layer-1 floor 0.078 in those
image units (today's 5e-3/256 relative to the live sigma); Layer-2 floor
0.5 in post-Layer-1 units for boxcars, ``0.5 * seed / sqrt(w)`` per filter
otherwise, NEVER rescaled with image units; input clip 250; fp32
accumulation; the 2x wire is linear to the clip (no emulation of today's
compression, ledger S3). In 1x-compat the image scale is today's uv
prescale (1/256) and the floors today's ``5e-3 / 256`` and 0.5.

Backends: ``"cpu"`` runs the numpy twins (bit-exact with the kernels
where the kernels are exact: K0, K1, K3b); ``"gpu"`` dispatches to
``kernels_triton`` / ``kernels_cuda`` / the cuFFT fallback on one compute
stream (+ a copy stream for H2D and a low-priority stream for cutouts).
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .candidates import (ANNULUS_FLAG, NOISE_WARMUP_FLAG, PARTIAL_FANIN_FLAG, Candidate2x,
                         decode_chunkmax, decode_topk, merge_c1)
from .combine import StreamRing, k0_rows_to_ring, k1_twin
from .csr import OwnerCsr, expected_image_sigma
from .fft import FftPlan, image_from_uv_torch, image_from_uv_twin
from .filters import FilterBank, k3b_twin
from .geometry import CYCLE_NATIVE, DmSpec, OwnerPlan
from .overlap import FetchJob, OverlapStats, StagingSlots, chunk_bounds, wait_first_done

__all__ = ["EngineConfig", "DmInputs", "DmState", "DmCycleResult", "CycleResult",
           "OwnerEngine"]


def merge_c1_split(cands: List[Candidate2x], **kw) -> List[Candidate2x]:
    """``merge_c1`` run separately on the box candidates and the annulus candidates
    (``ANNULUS_FLAG``), concatenated: its OR-cross rule (same row OR same column) would
    let an unrelated box candidate swallow an annulus one. No annulus candidates ->
    exactly ``merge_c1(cands)``."""
    ann = [c for c in cands if c.flags & ANNULUS_FLAG]
    if not ann:
        return merge_c1(cands, **kw)
    box = [c for c in cands if not c.flags & ANNULUS_FLAG]
    return (merge_c1(box, **kw) if box else []) + merge_c1(ann, **kw)


_LOG = logging.getLogger(__name__)


class _InlinePool:
    """``submit`` that runs the call now on the calling thread (a completed future)."""

    @staticmethod
    def submit(fn, *args, **kw):
        from concurrent.futures import Future
        f = Future()
        try:
            f.set_result(fn(*args, **kw))
        except BaseException as e:                     # noqa: BLE001 -- re-raised by result()
            f.set_exception(e)
        return f


@dataclass
class EngineConfig:
    n_grid: int = 256
    widths: tuple = (1, 2, 4, 8, 16, 32, 64)
    families: tuple = ("b3x",)            # Phase 0 bank; ("b",) = today's boxcars
    clip_sigma: float = 250.0
    chunk: int = 64
    delay: Optional[int] = None
    image_scale: Optional[float] = None
    edge_kernel_support: int = 1
    layer1_mode: str = "same_cycle"
    layer1_floor: float = 0.078           # image units (Phase 0 study 2, option B)
    layer1_max_samples: int = 10000
    layer1_n_burnin: int = 1
    layer1_seed: int = 0
    layer2_floor: Optional[float] = None  # None: per filter 0.5 * seed / sqrt(w)
    layer2_max_ratio: float = 4.0
    layer2_escape: int = 64
    layer2_valid_min_fraction: float = 0.9
    layer2_tau_s: float = 30.0
    layer2_n_burnin: int = 30
    layer2_cadence_s: Optional[float] = None
    layer2_max_samples: int = 100000
    n_tap_pixels: int = 256
    threshold: float = 9.55
    n_top_per_192: int = 224
    radius_t: int = 128
    radius_f: int = 5
    radius_lm: int = 3
    c1_merge: bool = True
    c1_lm_max_cells: int = 5
    c1_dm_max_trials: int = 2
    c1_t_frac: float = 1.0
    c1_sample_period_specnum: int = 16
    dm_index_mode: str = "global"
    fft_mode: str = "twin"
    backend: str = "cpu"
    k3b_impl: str = "v1"                     # GPU K3b: "v1" | "fused" (Triton) | "cuda" | "reg"
    k1_impl: str = "triton"                  # GPU K1: "triton" | "staged" (CUDA smem windows)
    rows_per_batch: int = 64
    k1_fdm_per_pass: int = 24               # staged K1: fine DMs per launch (register accumulators)
    fetch_threads: int = 3                   # GPU path: ring copies ahead of the launches
    cpu_impl: str = "twin"                   # CPU path: "twin" (exactness refs) | "fast" (cpu_fast)
    wait_timeout_s: Optional[float] = 0.0
    sigma_history_cycles: int = 160          # >= 30 s of 201 ms cycles
    # ---- Phase O (gridkern/PLAN.md §2): host/GPU overlap; defaults = today's behaviour
    fetch_chunks: int = 1                    # O1: copy each DM window in this many stream ranges
    prefetch_next: bool = False              # O2: copy cycle k+1's rows while cycle k runs
    dm_order: str = "tier"                   # O3: "tier" (tier A first) | "ready" (copy landed first)
    layer1_device: bool = False              # O4: Layer-1 update on the device (no A->B D2H)
    # O2 streaming prefetch: the lead chunk's ring-poll sleep bounds (ms). Every poll and
    # copy increment is numpy under the GIL, which the cycle thread then waits for
    # (RESULTS §6.3); slower polling = fewer, larger increments, same bytes.
    stream_poll_ms: float = 1.0
    stream_max_sleep_ms: float = 4.0
    # ---- Phase R (gridkern/PLAN.md §4): fan-beam annulus outside the box
    annulus_mode: str = "off"                # "off" | "shadow" (detect + log) | "emit" (to C1)
    annulus_n1: int = 2048                   # 1-D grid cells at 45" output sampling
    annulus_r_px: Optional[float] = None     # disc radius in pixels (None: 10 % PB point, 230.4)
    annulus_dir: Optional[str] = None        # shadow/emit candidate JSONL directory (None: log only)
    annulus_emit_min_vf: float = 1.0         # emit gate: PARTIAL_FANIN cycles below this valid
                                             # fraction are not emitted (1.0 = any missing row)

    @classmethod
    def compat_1x(cls, **kw) -> "EngineConfig":
        """Today's search at today's parameters (``configs/dsart_search_rt.yaml``)."""
        base = dict(widths=(1, 2, 4, 8, 16, 32, 64), families=("b",), delay=32,
                    image_scale=1.0 / 256.0, layer1_floor=5e-3 / 256.0, layer2_floor=0.5,
                    layer1_mode="lagged", layer2_cadence_s=0.134217728,
                    dm_index_mode="local", threshold=9.55)
        base.update(kw)
        return cls(**base)


@dataclass
class DmInputs:
    """Static per-DM inputs: row format, owner CSR and decode constants."""

    fmt: object                  # RowFormat or codec.StreamFormats (per stream)
    csr: OwnerCsr
    c_v: np.ndarray              # [S, V] float32 decode step s (SPEC §4.5)
    offset: float = 0.0
    value_sigma: Optional[list] = None   # per stream [V] decoded per-component std
    pattern_id: Optional[int] = None     # value-map pattern_id (SPEC §3)
    w_v: Optional[np.ndarray] = None     # [S, V] float32 f32(sqrt(n_v)); None = 1
    annulus: Optional[object] = None     # annulus.AnnulusInputs (PLAN §4 R1); None = no annulus

    def weights(self) -> np.ndarray:
        """``w_v`` (ones when absent: 1x and unit-weight tests)."""
        if self.w_v is None:
            return np.ones_like(np.asarray(self.c_v, dtype=np.float32))
        return np.asarray(self.w_v, dtype=np.float32)


@dataclass
class DmCycleResult:
    d: int
    cycle: int
    t0: int
    sigma_applied: np.ndarray
    s_k_applied: np.ndarray
    sigma_new: np.ndarray
    valid_fraction: float
    warming_up: bool
    candidates: List[Candidate2x]
    best: Optional[np.ndarray] = None
    tk: Optional[np.ndarray] = None
    timings_ms: dict = field(default_factory=dict)


@dataclass
class CycleResult:
    cycle: int
    per_dm: Dict[int, DmCycleResult]
    candidates: List[Candidate2x]
    wall_ms: float
    phase_ms: dict = field(default_factory=dict)    # GPU path: host ms per phase / sync


class DmState:
    """Everything one owned DM carries across cycles."""

    def __init__(self, spec: DmSpec, inputs: DmInputs, cfg: EngineConfig, bank: FilterBank,
                 mask: np.ndarray, image_scale) -> None:
        from ...noise_norm.layer1 import Layer1State
        from ...noise_norm.layer2 import Layer2State
        import torch

        self.spec = spec
        self.inp = inputs
        self.cfg = cfg
        self.bank = bank
        N = cfg.n_grid
        if inputs.csr.n_grid != N:
            raise ValueError(f"DM {spec.d}: CSR n_grid {inputs.csr.n_grid} != {N}")
        if inputs.csr.n_stream != spec.n_stream:
            raise ValueError(f"DM {spec.d}: CSR has {inputs.csr.n_stream} streams, "
                             f"plan {spec.n_stream}")
        if float(inputs.offset) != 0.0:
            raise ValueError(f"DM {spec.d}: mid-rise decode is not supported -- flagged / "
                             "zero-filled rows must decode to 0 (SPEC §4, Phase 0 study 1)")
        self.fft = FftPlan.build(inputs.csr)
        self.delay = bank.max_d if cfg.delay is None else int(cfg.delay)
        self.history = bank.history(self.delay)
        if spec.hop % cfg.chunk:
            raise ValueError(f"DM {spec.d}: hop {spec.hop} not a multiple of chunk {cfg.chunk}")
        self.R_img = spec.hop + self.history
        self.R_s = spec.hop + self.history + spec.max_pos + spec.max_neg + 1
        V = int(inputs.c_v.shape[1])
        on_host = cfg.backend == "cpu"            # the GPU backend owns device rings
        self.streams = StreamRing(spec.n_stream, V, self.R_s, with_codes=on_host)
        self.image = (np.zeros((self.R_img, spec.n_fdm, N * N), dtype=np.float16) if on_host
                      else None)
        self.image_hi: Optional[int] = None          # exclusive absolute row imaged
        self.image_lo: Optional[int] = None
        if np.ndim(image_scale) == 0:
            # nearest (scalar image scale): today's expression, bit-identical
            self.mask_scaled = (mask * image_scale).astype(np.float32)
            self.image_scale = float(image_scale)
            self.noise_flat: Optional[np.ndarray] = None
        else:
            # owner kernel with a per-pixel noise-flattening map (gridkern K4):
            # image_scale [N, N] = 1 / sqrt(V(x)) puts every pixel in sigma
            # units. The scalar part is 1 / sqrt(<V>) = 1 / sqrt(mean(scale^-2))
            # (the mean of V over the N x N image is its C_0 term), and
            # noise_flat = sqrt(<V> / V(x)) the relative map (tap, cutouts).
            pix = np.asarray(image_scale, dtype=np.float64)
            if pix.shape != (N, N) or not np.all(np.isfinite(pix)) or np.any(pix <= 0):
                raise ValueError(f"DM {spec.d}: per-pixel image scale must be finite, > 0, "
                                 f"[{N}, {N}]")
            self.image_scale = float(1.0 / np.sqrt(np.mean(pix ** -2.0)))
            self.noise_flat = pix / self.image_scale
            self.mask_scaled = (mask * pix).astype(np.float32)
        self.active = (mask != 0).reshape(-1)
        act_idx = np.nonzero(self.active)[0]
        # Layer-1: fixed per-fine-DM subsample of (t_rel, pixel) over the hop
        M = int(min(cfg.layer1_max_samples, spec.hop * act_idx.size))
        rng = np.random.default_rng(cfg.layer1_seed + 7919 * spec.d)
        self.l1_t = rng.integers(0, spec.hop, size=(spec.n_fdm, M))
        self.l1_p = act_idx[rng.integers(0, act_idx.size, size=(spec.n_fdm, M))]
        self.layer1 = Layer1State(spec.n_fdm, n_burnin_cubes=cfg.layer1_n_burnin,
                                  sigma_floor=float(cfg.layer1_floor))
        # Layer-2 taps: a fixed, spread set of active pixels
        n_tap = int(min(cfg.n_tap_pixels, act_idx.size))
        self.tap_pixels = act_idx[np.linspace(0, act_idx.size - 1, n_tap).astype(np.int64)]
        cad = cfg.layer2_cadence_s or (CYCLE_NATIVE * 32.768e-6)
        self.layer2 = Layer2State(
            n_kernels=len(bank), cube_cadence_s=float(cad), tau_s=cfg.layer2_tau_s,
            n_burnin=cfg.layer2_n_burnin, n_kernel_max_t=1,
            sigma_floor=(bank.layer2_floors if cfg.layer2_floor is None
                         else float(cfg.layer2_floor)),
            sigma_max_ratio=cfg.layer2_max_ratio,
            clamp_escape_cubes=cfg.layer2_escape,
        )
        self.layer2._s_k.copy_(torch.as_tensor(bank.seeds, dtype=self.layer2._s_k.dtype))
        self.sigma_prev: Optional[np.ndarray] = None
        self.cycles = 0
        # applied Layer-1 sigma per detected centre range, >= 30 s (cutouts
        # are normalised with the sigma used at detection, SPEC §9)
        self.sigma_history: "deque" = deque(maxlen=int(cfg.sigma_history_cycles))

    # ------------------------------------------------------------------
    def stream_rows_needed(self, img_lo: int, img_hi: int) -> tuple:
        return img_lo - self.spec.max_pos, img_hi + self.spec.max_neg

    def summary(self) -> dict:
        return dict(d=self.spec.d, tier=self.spec.tier, n_fdm=self.spec.n_fdm,
                    hop=self.spec.hop, delay=self.delay, history=self.history,
                    R_img=self.R_img, R_s=self.R_s, csr=self.inp.csr.summary(),
                    image_scale=self.image_scale)


class OwnerEngine:
    """All owned DMs of one half. ``process_cycle(k)`` runs one cycle."""

    def __init__(self, plan: OwnerPlan, inputs: Dict[int, DmInputs], ring,
                 cfg: Optional[EngineConfig] = None) -> None:
        from ...image.imager import compute_edge_mask

        self.plan = plan
        self.cfg = cfg or EngineConfig()
        self.ring = ring
        self.bank = FilterBank.build(self.cfg.widths, self.cfg.families)
        mask = compute_edge_mask(n_grid=self.cfg.n_grid,
                                 kernel_support=self.cfg.edge_kernel_support,
                                 dtype=np.float64)
        self.mask = mask
        self.states: Dict[int, DmState] = {}
        self.build_status: Dict[int, dict] = {}
        for spec in plan.dms:
            if spec.d not in inputs:
                self.build_status[spec.d] = dict(ok=False, error="no CSR/format for this DM")
                continue
            inp = inputs[spec.d]
            scale = self._image_scale(inp)
            st = DmState(spec, inp, self.cfg, self.bank, mask, scale)
            self.states[spec.d] = st
            pid = inp.pattern_id if inp.pattern_id is not None else inp.csr.pattern_id
            self.build_status[spec.d] = dict(ok=True, pattern_id=pid, **st.summary())
        missing = [d for d, s in self.build_status.items() if not s["ok"]]
        if missing:
            # Fail loudly: a half must never run deaf to part of its DMs
            # (the n01 "deaf below DM 600" trap).
            raise RuntimeError(f"half {plan.half}: CSR/pattern build failed for DMs {missing}")
        self._overlap_init()
        self._gpu = None
        if self.cfg.backend == "gpu":
            from .gpu_backend import GpuBackend
            self._gpu = GpuBackend(self)
        # Phase R fan-beam annulus (annulus.py, gridkern/PLAN.md §4): None when off or no
        # DM carries AnnulusInputs; its hooks below never raise into the cycle
        self.annulus = None
        if self.cfg.annulus_mode != "off":
            from .annulus import AnnulusEngine
            self.annulus = AnnulusEngine.maybe(self)
        # optional pulsar track tap (dsart.x2.psr.tap.PsrTap): run at the end
        # of every cycle, after the cycle's last host<->device sync; it never
        # raises into the cycle
        self.psr_tap = None

    def _image_scale(self, inp: DmInputs):
        """Scalar image scale (nearest CSR: ``1 / expected_image_sigma``, today) or,
        for an owner-kernel CSR (``csr.ent_weight`` set, gridkern K4), the per-pixel
        ``[N, N]`` float64 ``image_scale * sqrt(<V> / V(x))`` that flattens the
        image noise to 1 at every pixel (``owner_kernel.noise_flat_map``)."""
        kb = getattr(inp.csr, "ent_weight", None) is not None
        if self.cfg.image_scale is not None and not kb:
            return float(self.cfg.image_scale)
        vs = inp.value_sigma
        if vs is None:
            w = inp.weights()
            vs = [np.asarray(inp.c_v[s], dtype=np.float64) * w[s]
                  for s in range(inp.csr.n_stream)]
        if kb:
            from .owner_kernel import noise_flat_map
            # one map per DmInputs object (the service shares one across a half's DMs)
            cache = getattr(self, "_noise_map_cache", None)
            if cache is None:
                cache = {}
                setattr(self, "_noise_map_cache", cache)
            hit = cache.get(id(inp))
            if hit is None or hit[0] is not inp:
                hit = (inp, noise_flat_map(inp.csr, vs))
                cache[id(inp)] = hit
            scale, flat = hit[1]
            if self.cfg.image_scale is not None:
                scale = float(self.cfg.image_scale)
            return scale * flat
        sig = expected_image_sigma(inp.csr, vs)
        if not sig > 0:
            raise ValueError("expected image sigma is zero (empty CSR?)")
        return 1.0 / sig

    # ------------------------------------------------------------------
    def annulus_status(self) -> dict:
        """Annulus counters for the mon payload (``AnnulusEngine.status``); off with
        ``error`` when its set-up failed (the box search runs alone)."""
        if self.annulus is not None:
            return self.annulus.status()
        err = getattr(self, "annulus_error", None)
        return dict(mode="off", error=err) if err else dict(mode="off")

    def status(self) -> dict:
        """Published at start (plan "Fail loudly"): per-DM pattern/CSR build."""
        return dict(half=self.plan.half, opoint=self.plan.opoint, plan_id=self.plan.plan_id,
                    filters=self.bank.kernel_ids(), dms=self.build_status)

    def process_cycle(self, k: int, *, keep_maps: bool = False) -> CycleResult:
        t_start = time.perf_counter()
        per_dm: Dict[int, DmCycleResult] = {}
        cands: List[Candidate2x] = []
        phase_ms: dict = {}
        if self._gpu is not None:
            per_dm = self._process_cycle_phased(int(k), keep_maps=keep_maps, phase_ms=phase_ms)
        elif self._overlap_on:
            per_dm = self._process_cycle_serial_overlap(int(k), keep_maps=keep_maps,
                                                        phase_ms=phase_ms)
        else:
            for spec in self.order_dms():
                per_dm[spec.d] = self._process_dm(self.states[spec.d], int(k),
                                                  keep_maps=keep_maps)
        if self.psr_tap is not None:
            self._run_psr_tap(int(k), phase_ms)
        if self.annulus is not None and self._gpu is not None:      # ANN hook C: decode
            self.annulus.finish_cycle(int(k), per_dm)
        a = time.perf_counter()
        for spec in self.order_dms():
            cands.extend(per_dm[spec.d].candidates)
        if self.cfg.c1_merge and cands:
            cands = merge_c1_split(cands, lm_max_cells=self.cfg.c1_lm_max_cells,
                                   dm_max_trials=self.cfg.c1_dm_max_trials,
                                   t_frac=self.cfg.c1_t_frac,
                                   sample_period_specnum=self.cfg.c1_sample_period_specnum,
                                   dm_index_mode=self.cfg.dm_index_mode)
            cands = [c for c in cands if c.snr >= self.cfg.threshold]
        out = CycleResult(cycle=int(k), per_dm=per_dm, candidates=cands,
                          wall_ms=1e3 * (time.perf_counter() - t_start), phase_ms=phase_ms)
        phase_ms["merge"] = 1e3 * (time.perf_counter() - a)
        if self._overlap_on:
            self.ovl.phase.append(dict(phase_ms, wall=out.wall_ms))
        return out

    def _run_psr_tap(self, k: int, phase_ms: dict) -> None:
        """The pulsar track tap of cycle ``k`` (codes of the cycle's stream rows
        are resident). Timed into ``phase_ms["psr_tap"]``; never raises."""
        a = time.perf_counter()
        try:
            self.psr_tap.on_cycle(self, k)
        except Exception:                                    # noqa: BLE001 -- real time first
            _LOG.warning("psr tap raised (ignored)", exc_info=True)
        phase_ms["psr_tap"] = 1e3 * (time.perf_counter() - a)

    def order_dms(self) -> List[DmSpec]:
        """Tier A (finest sample, most work) first, then by global index."""
        return sorted((s for s in self.plan.dms), key=lambda s: (s.t_native, s.d))

    # ------------------------------------------------------------------
    def _fetch_window(self, st: DmState, lo: int, hi: int) -> Optional[tuple]:
        """The ring rows ``(start, n)`` that make stream rows ``[lo, hi)``
        resident (append when contiguous with what is loaded, reload on a
        gap), or None when they already are. Pure: :meth:`_fetch` commits."""
        sr = st.streams
        if sr.loaded_hi is not None and sr.loaded_lo <= lo and hi <= sr.loaded_hi:
            return None
        if sr.loaded_hi is None or lo < sr.loaded_lo or lo > sr.loaded_hi:
            start = lo
        else:
            start = sr.loaded_hi
        n = hi - start
        if n > sr.n_slots:
            raise ValueError(f"DM {st.spec.d}: {n} rows > stream ring {sr.n_slots}")
        return int(start), int(n)

    # ------------------------------------------------------------------
    # ring copies (PLAN §2 Phase O: O1 stream chunks, O2 cross-cycle prefetch,
    # O3 ready order; overlap.py). Defaults (fetch_chunks=1, prefetch_next
    # off, dm_order="tier") are today's: one copy per DM window on the pool,
    # submitted at the cycle start, tier A first.
    # ------------------------------------------------------------------
    def _overlap_init(self) -> None:
        cfg = self.cfg
        if cfg.dm_order not in ("tier", "ready"):
            raise ValueError(f"dm_order={cfg.dm_order!r} (tier|ready)")
        if int(cfg.fetch_chunks) < 1:
            raise ValueError(f"fetch_chunks={cfg.fetch_chunks} must be >= 1")
        if cfg.layer1_device:
            raise ValueError("layer1_device (PLAN §2 O4) is not implemented")
        self._overlap_on = bool(cfg.prefetch_next or int(cfg.fetch_chunks) > 1
                                or cfg.dm_order != "tier")
        self._pending: Dict[int, FetchJob] = {}       # O2: prefetched jobs by DM
        self._cpu_stage: Dict[int, StagingSlots] = {}
        self.ovl = OverlapStats()
        # callable(k_done) -> the cycle the scheduler would hand out next
        # (CycleScheduler.peek_next; OwnerService wires it). None: k_done + 1.
        self.next_cycle_hint = None

    def _staging(self, st: DmState) -> Optional[StagingSlots]:
        """Staging slots of ``st`` when the ring copies into caller memory
        (``wait_window_into``): pinned on the GPU path; on the CPU path only
        with Phase O on (otherwise ``wait_window``'s fresh arrays, as before)."""
        if getattr(self.ring, "wait_window_into", None) is None:
            return None
        if self._gpu is not None:
            return self._gpu.staging_slots(st)
        if not self._overlap_on:
            return None
        stage = self._cpu_stage.get(st.spec.d)
        if stage is None:
            def alloc(nbytes):
                a = np.empty(int(nbytes), dtype=np.uint8)
                return a, a
            stage = StagingSlots(alloc, n_slots=2 if self.cfg.prefetch_next else 1)
            for i, nb in enumerate(self.staging_sizes(st)[:stage.n]):
                stage.ensure(i, nb)
            self._cpu_stage[st.spec.d] = stage
        return stage

    def _row_bytes(self, st: DmState) -> int:
        """Bytes per (stream, row) of the staging: the ring's, else the DM format's."""
        rb = getattr(self.ring, "row_bytes", None)
        if not rb:
            from .codec import as_stream_formats
            rb = as_stream_formats(st.inp.fmt, st.spec.n_stream).row_bytes
        return int(rb)

    def staging_sizes(self, st: DmState) -> tuple:
        """Staging slot sizes (bytes): slot 0 holds the largest window (the first
        cycle's / a reload's ``R_s - 1`` rows), slot 1 (prefetch) one hop -- the
        steady-state window; a reload always fits slot 0."""
        S, rb = st.spec.n_stream, self._row_bytes(st)
        return S * int(st.R_s) * rb, S * int(st.spec.hop) * rb

    def _ring_streams(self) -> bool:
        """The ring copies stream ranges (``wait_window_into(..., streams=)``) into
        per-stream-contiguous ``out`` (a row range of a staging window)."""
        return bool(getattr(self.ring, "supports_stream_ranges", False))

    def _ring_kw(self, name: str) -> bool:
        """``wait_window_into`` takes keyword ``name`` (RingV4Source: ``count_window``,
        its fan-in window counter; ``streams_final``, rows final on the requested streams
        may be taken before the DM-wide release)."""
        kws = self.__dict__.setdefault("_ring_kws", {})
        if name not in kws:
            import inspect
            try:
                kws[name] = name in inspect.signature(self.ring.wait_window_into).parameters
            except (TypeError, ValueError, AttributeError):
                kws[name] = False
        return kws[name]

    def _submit_fetch(self, st: DmState, k: int, win: tuple, *, prefetched: bool = False,
                      inline: bool = False, streaming: bool = False) -> FetchJob:
        """Submit the copy of ring rows ``win = (start, n)`` of ``st`` (cycle ``k``) to the
        pool: into a staging slot, in ``fetch_chunks`` stream ranges when the ring can.
        ``inline``: run it on this thread now (the serial path's own fetch).
        ``streaming`` (prefetch of a window not yet released; needs stream-range
        support): each chunk copies rows as the ring releases them."""
        start, n = int(win[0]), int(win[1])
        d, S = st.spec.d, st.spec.n_stream
        pool = _InlinePool if inline else self._prefetch_pool()
        stage = self._staging(st)
        if stage is None:
            job = FetchJob(d, k, start, n, slot=None, staging=None, nbytes=0, shape=(),
                           prefetched=prefetched)
            job.futs.append(pool.submit(self._copy_plain, job))
            return job
        rb = self._row_bytes(st)
        nbytes = S * n * rb
        job = FetchJob(d, k, start, n, slot=stage.pick(nbytes), staging=stage, nbytes=nbytes,
                       shape=(S, n, rb), prefetched=prefetched)
        parts = (chunk_bounds(S, self.cfg.fetch_chunks)
                 if int(self.cfg.fetch_chunks) > 1 and self._ring_streams() else [(0, S)])
        ranged = len(parts) > 1
        if streaming:
            job.streaming = True
            job.valid = np.zeros((S, n), dtype=bool)
            job.cond = threading.Condition()
            job.avail = np.zeros(S, dtype=np.int64)
            job.sdone = np.zeros(S, dtype=np.int64)
            row_s = float(st.spec.t_native) * 32.768e-6
            for ci in range(len(parts)):
                job.futs.append(pool.submit(self._stream_chunk, job, ci, parts, row_s))
            return job
        for s0, s1 in parts:
            job.futs.append(pool.submit(self._copy_chunk, job, s0, s1, ranged))
        return job

    # streaming prefetch: smallest increment, give-up bound (polling cadence: EngineConfig
    # stream_poll_ms / stream_max_sleep_ms)
    STREAM_MIN_FRAC = 1.0 / 16.0
    STREAM_GIVE_UP_S = 10.0

    def _stream_avail(self, job: FetchJob) -> np.ndarray:
        """Per stream, rows of the job's window that may be taken now: all of them once
        the window is released (``write_pos``); before that, the rows final on THAT
        stream (``complete_through``, copied with ``streams_final``; else the ring's
        ``complete_pos``; else ``write_pos``: a ring whose released rows are final) -- a
        lagging or dead stream holds back only its own rows."""
        n, start, d, S = job.n, job.start, job.d, job.shape[0]
        tk = getattr(self.ring, "takeable", None)
        if tk is not None:                     # RingV4Source: the same, from one heads read
            return tk(d, start, n)
        if int(self.ring.write_pos(d)) - start >= n:
            return np.full(S, n, dtype=np.int64)
        ctf = getattr(self.ring, "complete_through", None)
        if ctf is not None and self._ring_kw("streams_final"):
            return np.clip(np.asarray(ctf(d), dtype=np.int64) - start, 0, n)
        cpf = getattr(self.ring, "complete_pos", None) or self.ring.write_pos
        return np.full(S, max(0, min(int(cpf(d)) - start, n)), dtype=np.int64)

    def _stream_step(self, done: np.ndarray, n: int) -> np.ndarray:
        """Geometric increments: half of what is left, >= ``STREAM_MIN_FRAC`` of the
        window -- ~5 calls per stream run with a 1/16 tail."""
        return np.maximum(max(1, int(n * self.STREAM_MIN_FRAC)), (n - done) // 2)

    def _stream_chunk(self, job: FetchJob, ci: int, parts: list, row_s: float) -> tuple:
        """One pool task of a streaming prefetch: streams ``parts[ci]`` of the job's
        window, copied as the ring makes rows takeable (:meth:`_stream_avail`, per
        stream) in geometric increments (:meth:`_stream_step`; each call costs
        per-stream preads under the GIL). Once a stream of the chunk is a step ahead,
        the streams at least a quarter step ahead are copied: with a ring that
        :attr:`supports_ranges` in ONE ``copy_ranges`` call, every such stream its rows
        ``[done, avail)``; otherwise one ``wait_window_into`` per contiguous run of them
        at the same row, rows ``[done, min avail of the run)`` into the slot (same
        bytes either way: each row is copied once, once takeable) -- a dead or lagging
        stream is left behind on its own and
        copied once the release rule releases its rows (the grace / deadline rows come with that last increment, as a
        whole-window copy would take them). Chunk 0 polls the ring (non-blocking;
        sleeping until the next increment's rows are due at ``row_s`` per row, 1-4 ms)
        for every chunk until all are done, and publishes; the others wait on the
        job's condition (no GIL traffic from idle copy threads). Stops when the job is
        drained; a failure or the ``STREAM_GIVE_UP_S`` bound aborts the job
        (``job.incomplete``: the cycle copies afresh) -- never raises a timeout into a
        cycle it may not belong to."""
        s0, s1 = parts[ci]
        buf = job.staging.view(job.slot, job.nbytes).reshape(job.shape)
        n, start, d = job.n, job.start, job.d
        lead = ci == 0
        cond = job.cond
        done = np.zeros(s1 - s0, dtype=np.int64)
        t_end = time.monotonic() + self.STREAM_GIVE_UP_S
        busy = 0.0
        kw = {k: v for k, v in (("count_window", False), ("streams_final", True),
                                ("takeable", True))
              if self._ring_kw(k)}
        ranged = bool(getattr(self.ring, "supports_ranges", False))
        while True:
            if job.cancel.is_set():
                job.incomplete = True
                return buf[s0:s1], job.valid[s0:s1]
            if lead:
                try:
                    av_all = self._stream_avail(job)
                except Exception:              # noqa: BLE001 -- the cycle copies afresh
                    _LOG.warning("streamed prefetch of dm %d: ring poll failed", d,
                                 exc_info=True)
                    self._stream_abort(job)
                    return buf[s0:s1], job.valid[s0:s1]
                with cond:
                    if (av_all > job.avail).any():
                        job.avail = np.maximum(av_all, job.avail)
                        cond.notify_all()
                    av_all = job.avail
                    sdone = job.sdone.copy()
                if (sdone >= n).all():
                    note = getattr(self.ring, "note_window", None)
                    if note is not None:       # the window's fan-in status, counted once
                        try:
                            note(d, start, n)
                        except Exception:          # noqa: BLE001 -- telemetry only
                            pass
                    break
            av = job.avail[s0:s1]              # the lead swaps in a new array: a snapshot
            left = done < n
            new_rows = left & (av > done)
            stp = self._stream_step(done, n)
            # a step ready on some stream, or every remaining row takeable (released)
            due = new_rows & (av - done >= stp)
            if due.any() or (left.any() and (av[left] == n).all()):
                # with every stream within 3/4 of a step (frame jitter between streams
                # must not split a chunk into runs); a stream further behind waits
                due = new_rows & ((av == n) | (av - done >= np.maximum(1, stp // 4)))
                a = time.perf_counter()
                i = m = 0
                if ranged:                     # the whole increment in one ring call
                    hi_ = np.where(due, av, done)
                    try:
                        self.ring.copy_ranges(d, start, n, done, hi_, out=buf[s0:s1],
                                              valid=job.valid[s0:s1], s0=s0)
                    except Exception:          # noqa: BLE001 -- the cycle copies afresh
                        _LOG.warning("streamed copy of dm %d window [%d, %d) streams [%d, "
                                     "%d) failed (the cycle copies afresh)", d, start,
                                     start + n, s0, s1, exc_info=True)
                        self._stream_abort(job)
                        return buf[s0:s1], job.valid[s0:s1]
                    done = hi_
                else:
                    m = s1 - s0
                while i < m:                   # runs of due streams at the same row
                    if not due[i]:
                        i += 1
                        continue
                    j = i + 1
                    while j < m and due[j] and done[j] == done[i]:
                        j += 1
                    lo, hi = int(done[i]), int(av[i:j].min())
                    try:
                        _o, v = self.ring.wait_window_into(
                            d, start + lo, hi - lo, out=buf[s0 + i:s0 + j, lo:hi],
                            timeout_s=0.0, streams=(s0 + i, s0 + j), **kw)
                    except Exception:          # noqa: BLE001 -- the cycle copies afresh
                        _LOG.warning("streamed copy of dm %d rows [%d, %d) streams [%d, %d) "
                                     "failed (the cycle copies afresh)", d, start + lo,
                                     start + hi, s0 + i, s0 + j, exc_info=True)
                        self._stream_abort(job)
                        return buf[s0:s1], job.valid[s0:s1]
                    job.valid[s0 + i:s0 + j, lo:hi] = v
                    done[i:j] = hi
                    i = j
                busy += time.perf_counter() - a
                with cond:
                    job.sdone[s0:s1] = done
                    if (done >= n).all():
                        cond.notify_all()
                if (done >= n).all() and not lead:
                    break
                continue
            if time.monotonic() >= t_end:
                self._stream_abort(job)
                return buf[s0:s1], job.valid[s0:s1]
            if lead:
                # rows until the next step is due on a stream still short of the end (a
                # stream at the end waits for the others or the release: no busy polling)
                w = (sdone < n) & (av_all < n)
                need = (int((np.minimum(n, sdone + self._stream_step(sdone, n)) - av_all)[w].min())
                        if w.any() else 1)
                time.sleep(min(max(1e-3 * self.cfg.stream_poll_ms, need * row_s),
                               1e-3 * self.cfg.stream_max_sleep_ms))
            else:
                with cond:
                    if job.avail is not None and np.array_equal(job.avail[s0:s1], av) \
                            and not job.cancel.is_set():
                        cond.wait(timeout=0.05)
        b = time.perf_counter()
        self.ovl.chunk_done((s1 - s0) * n * job.shape[2], busy)
        job.t_done = b if job.t_done is None else max(job.t_done, b)
        return buf[s0:s1], job.valid[s0:s1]

    @staticmethod
    def _stream_abort(job: FetchJob) -> None:
        """A streaming chunk failed or gave up: stop every chunk of the job now (the
        cycle sees ``incomplete`` and copies afresh) -- none waits out its give-up."""
        job.incomplete = True
        job.cancel.set()
        with job.cond:
            job.cond.notify_all()

    def _copy_plain(self, job: FetchJob) -> tuple:
        a = time.perf_counter()
        out = self.ring.wait_window(job.d, job.start, job.n, timeout_s=self.cfg.wait_timeout_s)
        b = time.perf_counter()
        self.ovl.chunk_done(np.asarray(out[0]).nbytes, b - a)
        job.t_done = b
        return out

    def _copy_chunk(self, job: FetchJob, s0: int, s1: int, ranged: bool) -> tuple:
        """One pool task: streams ``[s0, s1)`` of the job's window into its slot."""
        buf = job.staging.view(job.slot, job.nbytes).reshape(job.shape)
        a = time.perf_counter()
        if ranged:
            out = self.ring.wait_window_into(job.d, job.start, job.n, out=buf[s0:s1],
                                             timeout_s=self.cfg.wait_timeout_s,
                                             streams=(s0, s1))
        else:
            out = self.ring.wait_window_into(job.d, job.start, job.n, out=buf,
                                             timeout_s=self.cfg.wait_timeout_s)
        b = time.perf_counter()
        self.ovl.chunk_done((s1 - s0) * job.n * job.shape[2], b - a)
        job.t_done = b if job.t_done is None else max(job.t_done, b)
        return out

    def _discard(self, job: FetchJob, why: str) -> None:
        """Drop a job this cycle will not use (seek, gap, mismatch): drain it so no
        copy is left writing into its slot, then free the slot."""
        job.drain()
        if job.slot is not None:
            job.staging.release(job.slot, job.h2d_event())   # an enqueued H2D still reads it
        job.dev = None
        self.ovl.add(why)
        self.ovl.add("drained")

    def discard_prefetch(self) -> int:
        """Drain and drop every prefetched job (lag-recovery seek, teardown)."""
        n = 0
        for d in list(self._pending):
            self._discard(self._pending.pop(d), "seek_discard")
            n += 1
        return n

    def _consume(self, job: FetchJob) -> tuple:
        """The job's ``(raw, valid)``; on failure the job is drained and its slot freed."""
        try:
            out = job.result()
        except BaseException:
            job.drain()
            if job.slot is not None:
                job.staging.release(job.slot)
            raise
        if job.t_done is not None:
            self.ovl.job_done(job.t_done - job.t_submit, job.d,
                              job.t_done - getattr(self, "_t_cycle0", job.t_done))
        return out

    def _fetch_copy(self, st: DmState, start: int, n: int) -> tuple:
        """The ring copy of rows ``[start, start + n)`` (``(raw, valid)``), synchronous
        (pre-Phase-O API; the cycle paths submit :class:`FetchJob` s instead). On the GPU
        path the rows land in a staging slot that stays reserved until :meth:`_fetch`'s
        K0 releases it -- use :meth:`_fetch` for live state."""
        job = self._submit_fetch(st, -1, (start, n), inline=True)
        return self._consume(job)

    def _fetch(self, st: DmState, lo: int, hi: int, copied=None) -> None:
        """K0: make stream rows ``[lo, hi)`` resident. ``copied``: a
        :class:`FetchJob` submitted ahead (used iff its window is the one needed,
        otherwise drained), or a legacy ``(start, n, future)``."""
        sr = st.streams
        win = self._fetch_window(st, lo, hi)
        job = copied if isinstance(copied, FetchJob) else None
        if win is None:
            if job is not None:
                self._discard(job, "mismatch")
            return
        start, n = win
        if sr.loaded_hi is None or start != sr.loaded_hi:
            sr.loaded_lo = sr.loaded_hi = start
        if job is not None and job.window != (start, n):
            self._discard(job, "mismatch")
            job = None
        if job is None and copied is not None and not isinstance(copied, FetchJob) \
                and (copied[0], copied[1]) == (start, n):
            raw, valid = copied[2].result()
        else:
            if job is not None:
                raw, valid = self._consume(job)
                if job.incomplete:                     # a streaming prefetch gave up
                    self._discard(job, "stale")
                    job = None
            if job is None:
                job = self._submit_fetch(st, -1, (start, n), inline=True)
                raw, valid = self._consume(job)
        ev = None
        try:
            if self._gpu is not None:                      # codes live on the device
                ev = self._gpu.k0(st, raw, valid, start,
                                  pre=job.dev if job is not None else None)
                sr.valid[:, sr.slots(np.arange(start, start + n))] = np.asarray(valid, bool)
            else:
                k0_rows_to_ring(sr, raw, valid, row0=int(start), fmt=st.inp.fmt)
        finally:
            if job is not None:
                job.consumed = True
                if job.slot is not None:                       # next writer waits for the H2D
                    job.staging.release(job.slot, ev if ev is not None else job.h2d_event())
                job.dev = None
        sr.loaded_hi = hi
        sr.loaded_lo = max(sr.loaded_lo, hi - sr.n_slots)

    def _cycle_window(self, st: DmState, k: int) -> Optional[tuple]:
        """The ring window ``(start, n)`` cycle ``k`` would fetch for ``st`` given its
        state now (None: nothing to fetch). Pure."""
        t0, t1, img_lo = self._dm_rows(st, k)
        if img_lo >= t1:
            return None
        return self._fetch_window(st, *st.stream_rows_needed(img_lo, t1))

    def _collect_jobs(self, k: int, order: List[DmState]) -> Dict[int, FetchJob]:
        """Cycle ``k``'s copy per DM: the prefetched job when its ``(k, start, n)`` is
        what the cycle needs (a hit), else a fresh submission (a prefetched job for
        another cycle or window is drained: seek, gap, re-anchor)."""
        jobs: Dict[int, FetchJob] = {}
        hits = fetched = 0
        for st in order:
            d = st.spec.d
            win = self._cycle_window(st, k)
            pend = self._pending.pop(d, None)
            if pend is not None and (win is None or pend.k != k or pend.window != win):
                self._discard(pend, "seek_discard" if pend.k != k else "mismatch")
                pend = None
            if win is None:
                continue
            fetched += 1
            if pend is not None:
                jobs[d] = pend
                hits += 1
                self.ovl.add("hit")
                continue
            if self.cfg.prefetch_next:
                self.ovl.add("miss")
            jobs[d] = self._submit_fetch(st, k, win)
        self.ovl.cycle_hits.append((hits, fetched))
        return jobs

    def _prefetch(self, k_done: int, order: List[DmState], *, final: bool = False) -> int:
        """O2: submit cycle ``k_done + 1``'s copies whose rows the ring has ALREADY
        released (non-blocking ``write_pos``; nothing waits). Call only after every
        DM's cycle-``k_done`` fetch is committed (phase A done): the windows come from
        the DM states. Only for exactly ``k_done + 1``; ``process_cycle`` verifies
        ``(k, start, n)`` at use. Returns the number submitted."""
        if not self.cfg.prefetch_next:
            return 0
        wp = getattr(self.ring, "write_pos", None)
        if wp is None:
            return 0
        kn = int(k_done) + 1
        hint = self.next_cycle_hint
        if hint is not None:
            try:
                if int(hint(int(k_done))) != kn:
                    return 0                       # the scheduler is about to seek
            except Exception:                      # noqa: BLE001 -- a hint never breaks a cycle
                _LOG.debug("next_cycle_hint raised", exc_info=True)
        n = 0
        for st in order:
            d = st.spec.d
            if d in self._pending:
                continue
            try:
                win = self._cycle_window(st, kn)
                if win is None:
                    continue
                if int(wp(d)) < win[0] + win[1]:
                    if self._can_stream() and self._staging(st) is not None:
                        # caught up: copy the rows as they are released
                        self._pending[d] = self._submit_fetch(st, kn, win, prefetched=True,
                                                              streaming=True)
                        self.ovl.add("streamed")
                    elif final:
                        self.ovl.add("not_ready")
                    continue
                self._pending[d] = self._submit_fetch(st, kn, win, prefetched=True)
            except Exception:                      # noqa: BLE001 -- a prefetch never breaks a cycle
                _LOG.warning("prefetch of dm %d cycle %d failed (ignored)", d, kn, exc_info=True)
                continue
            self.ovl.add("submitted")
            n += 1
        return n

    def _can_stream(self) -> bool:
        """A streamed prefetch holds one pool thread per stream chunk until its rows
        arrive (chunk 0 waits for the others): only with stream ranges and a pool
        holding every DM's chunks at once (``fetch_threads >= n_dm * chunks``), else a
        queued chunk would stall its job."""
        c = self.__dict__.get("_can_stream_v")
        if c is None:
            chunks = int(self.cfg.fetch_chunks) if self._ring_streams() else 1
            c = self._ring_streams() and int(self.cfg.fetch_threads) >= len(self.states) * chunks
            if self._ring_streams() and not c:
                _LOG.warning("streamed prefetch off: fetch_threads=%d < %d DMs x %d chunks",
                             int(self.cfg.fetch_threads), len(self.states), chunks)
            self._can_stream_v = c
        return c

    def _upload_landed(self) -> int:
        """GPU, O2: enqueue the H2D of every prefetched window that has landed (cycle
        ``k + 1``'s rows while cycle ``k`` decodes; the copy stream is idle then), so
        the next cycle's K0 does not wait for it. Returns the number enqueued."""
        if self._gpu is None or not self._pending:
            return 0
        n = 0
        for d, job in self._pending.items():
            if job.dev is not None or job.slot is None or not job.done() or job.incomplete:
                continue
            if any(f.exception() is not None for f in job.futs):
                continue                                  # the cycle's consume raises it
            try:
                raw, valid = job.result()
                job.dev = self._gpu.h2d_ahead(self.states[d], raw, valid)
            except Exception:                             # noqa: BLE001 -- k0 does it later
                _LOG.warning("h2d ahead of dm %d failed (ignored)", d, exc_info=True)
                job.dev = None
                continue
            n += job.dev is not None
        return n

    def _next_dm(self, todo: List[DmState], jobs: Dict[int, FetchJob]) -> DmState:
        """O3: a DM of ``todo`` whose copy has landed (one with nothing to fetch is
        ready) -- of several, the smallest window first (its H2D, the GPU's first wait,
        is shortest), ties in tier order; blocks until one has. ``dm_order="tier"``:
        ``todo[0]``."""
        if self.cfg.dm_order != "ready":
            return todo[0]
        while True:
            done = [st for st in todo
                    if st.spec.d not in jobs or jobs[st.spec.d].done()]
            if done:
                return min(done, key=lambda st: (jobs[st.spec.d].nbytes
                                                 if st.spec.d in jobs else -1))
            wait_first_done([jobs[st.spec.d] for st in todo])

    def _drain_jobs(self, jobs: Dict[int, FetchJob]) -> None:
        for d in list(jobs):
            j = jobs.pop(d)
            if not j.consumed:
                self._discard(j, "mismatch")

    def close(self) -> None:
        """Drain prefetched copies and stop the copy pool (idempotent)."""
        self.discard_prefetch()
        pool = getattr(self, "_pool", None)
        if pool is not None:
            pool.shutdown(wait=True)
            self._pool = None

    def overlap_status(self) -> dict:
        """O5 telemetry for the mon payload / bench: Phase O settings, prefetch
        hit/miss/discard counts, copy GB/s per thread and per window, and p50/p99 of
        every per-cycle phase time (``CycleResult.phase_ms`` keys, ms)."""
        cfg = self.cfg
        out = dict(fetch_threads=int(cfg.fetch_threads), fetch_chunks=int(cfg.fetch_chunks),
                   prefetch_next=bool(cfg.prefetch_next), dm_order=str(cfg.dm_order),
                   layer1_device=bool(cfg.layer1_device),
                   stream_poll_ms=float(cfg.stream_poll_ms),
                   stream_max_sleep_ms=float(cfg.stream_max_sleep_ms),
                   ring_stream_ranges=self._ring_streams(),
                   prefetch_streaming=bool(cfg.prefetch_next and self._can_stream()),
                   prefetch_pending=len(self._pending))
        out.update(self.ovl.status())
        return out

    def _cpu_kernels(self) -> tuple:
        """``(k1, k3b)`` of the CPU path: the numpy twins (exactness
        references, ``cpu_impl="twin"``) or ``cpu_fast`` (``"fast"``: K1 bit
        for bit, K3b to fp32 summation order -- offline replays / CPU e2e)."""
        if self.cfg.cpu_impl == "twin":
            return k1_twin, k3b_twin
        if self.cfg.cpu_impl == "fast":
            from .cpu_fast import k1_fast, k3b_fast
            return k1_fast, k3b_fast
        raise ValueError(f"cpu_impl={self.cfg.cpu_impl!r} (twin|fast)")

    def _image_rows(self, st: DmState, lo: int, hi: int) -> None:
        """K1 + K2/K3a for absolute rows ``[lo, hi)`` into the image ring."""
        spec = st.spec
        N = self.cfg.n_grid
        if self._gpu is not None:
            self._gpu.image_rows(st, lo, hi)
            return
        k1 = self._cpu_kernels()[0]
        for r0 in range(lo, hi, self.cfg.rows_per_batch):
            n = min(self.cfg.rows_per_batch, hi - r0)
            uv = k1(st.streams.codes, c_v=st.inp.c_v, offset=st.inp.offset, csr=st.inp.csr,
                    shifts=spec.shifts, t_lo=r0, n_t=n, w_v=st.inp.w_v)   # [F, n, n_act]
            uvb = np.ascontiguousarray(np.swapaxes(uv, 0, 1)).reshape(n * spec.n_fdm, -1)
            if self.cfg.fft_mode == "twin":
                img = image_from_uv_twin(uvb, st.fft, st.mask_scaled)
            else:
                import torch
                img = image_from_uv_torch(torch.from_numpy(uvb), st.fft,
                                          torch.from_numpy(st.mask_scaled),
                                          mode=self.cfg.fft_mode).numpy().astype(np.float16)
            slots = np.mod(np.arange(r0, r0 + n), st.R_img)
            st.image[slots] = img.reshape(n, spec.n_fdm, N * N)
        st.image_hi = hi if st.image_hi is None else max(st.image_hi, hi)
        st.image_lo = lo if st.image_lo is None else max(st.image_lo, hi - st.R_img)

    def _layer1(self, st: DmState, t0: int) -> np.ndarray:
        """Per-fine-DM sigma of this cycle's new rows (image units)."""
        import torch
        from ...noise_norm.layer1 import sigma_clipped_std_batched

        if self._gpu is not None:
            sig = self._gpu.layer1_sigma(st, t0)
        else:
            slots = np.mod(t0 + st.l1_t, st.R_img)                         # [F, M]
            f_idx = np.arange(st.spec.n_fdm)[:, None]
            samples = st.image[slots, f_idx, st.l1_p].astype(np.float32)
            sig = sigma_clipped_std_batched(torch.from_numpy(samples)).numpy()
        return self._layer1_update(st, sig)

    def _layer1_update(self, st: DmState, sig) -> np.ndarray:
        import torch

        out = st.layer1.update_and_query(per_fdm_sigma=torch.as_tensor(sig, dtype=torch.float32))
        return out.detach().cpu().numpy().astype(np.float64)

    def _valid_fraction(self, st: DmState, t0: int) -> float:
        """Fraction of (fine DM, row) images of the cycle whose every stream
        row is valid: ``ok[f, t] = all_s valid[s, t0 + t - shifts[f, s]]``.
        Computed from the INVALID (stream, row) entries only (each spoils the
        images ``t = row + shifts[f, s] - t0`` of every f): datagram loss makes
        a few per window, and the dense [F, hop, S] gather cost ~13 ms per DM
        at ns4 -- 40 ms per cycle of host time on a lossy node (G1 seeks)."""
        sh = st.spec.shifts
        F, hop = int(sh.shape[0]), int(st.spec.hop)
        lo, hi = t0 - int(sh.max()), t0 + hop - int(sh.min())       # rows any (f, s) reads
        if hi - lo <= st.R_s:
            rows = np.arange(lo, hi)
            bad_s, bad_w = np.nonzero(~st.streams.valid[:, np.mod(rows, st.R_s)])
            if bad_s.size == 0:
                return 1.0                 # every row read is valid (the common case)
            rel = rows[bad_w][:, None] + sh[:, bad_s].T - t0          # [n_bad, F]
            hit = (rel >= 0) & (rel < hop)
            bad = np.zeros((F, hop), dtype=bool)
            bad[np.nonzero(hit)[1], rel[hit]] = True
            return float(F * hop - int(bad.sum())) / float(F * hop)   # == ok.mean()
        rows = t0 + np.arange(st.spec.hop)
        sl = np.mod(rows[None, :, None] - st.spec.shifts[:, None, :], st.R_s)  # [F, hop, S]
        ok = st.streams.valid[np.arange(st.spec.n_stream)[None, None, :], sl].all(axis=2)
        return float(ok.mean())

    # ------------------------------------------------------------------
    # one DM-cycle, as steps shared by the serial (CPU) and phased (GPU) paths
    # ------------------------------------------------------------------
    def _dm_rows(self, st: DmState, k: int) -> tuple:
        """``(t0, t1, img_lo)``: the cycle's rows and the first row to image."""
        t0, t1 = st.spec.cycle_rows(k)
        img_lo = t0 - st.history
        if st.image_hi is not None and st.image_hi >= img_lo and st.image_hi <= t1:
            img_lo = max(img_lo, st.image_hi)
        return t0, t1, img_lo

    def _dm_image(self, st: DmState, k: int, tm: dict, copied=None) -> tuple:
        """K0 + K1 + K2/K3a for this cycle's new rows; ``(t0, t1)``."""
        t0, t1, img_lo = self._dm_rows(st, k)
        if img_lo < t1:
            s_lo, s_hi = st.stream_rows_needed(img_lo, t1)
            a = time.perf_counter()
            self._fetch(st, s_lo, s_hi, copied=copied)
            tm["k0_ms"] = 1e3 * (time.perf_counter() - a)
            a = time.perf_counter()
            self._image_rows(st, img_lo, t1)
            tm["image_ms"] = 1e3 * (time.perf_counter() - a)
        return t0, t1

    def _dm_sigma(self, st: DmState, t0: int, t1: int, sigma_new: np.ndarray) -> tuple:
        """Layer-1 bookkeeping + the detector's inputs: ``(sigma_applied,
        s_k_applied, sigma_inv, s_inv)``."""
        cfg = self.cfg
        if cfg.layer1_mode == "same_cycle" or st.sigma_prev is None:
            sigma_applied = sigma_new
        elif cfg.layer1_mode == "lagged":
            sigma_applied = st.sigma_prev
        else:
            raise ValueError(f"layer1_mode={cfg.layer1_mode!r}")
        st.sigma_prev = sigma_new
        st.sigma_history.append((t0 - st.delay, t1 - st.delay, np.asarray(sigma_applied).copy()))
        s_k_applied = st.layer2._s_k.detach().cpu().numpy().astype(np.float64)
        sigma_inv = (1.0 / np.maximum(sigma_applied, np.finfo(np.float32).tiny)).astype(np.float32)
        s_inv = (1.0 / np.maximum(s_k_applied, 1e-30)).astype(np.float32)
        return sigma_applied, s_k_applied, sigma_inv, s_inv

    def _n_top(self, spec: DmSpec) -> int:
        return int(round(self.cfg.n_top_per_192 * spec.hop / 192.0))

    def _dm_finish(self, st: DmState, k: int, t0: int, sig_k, topk, best, tk, *, sigma_new,
                   sigma_applied, s_k_applied, keep_maps: bool, tm: dict) -> DmCycleResult:
        """Layer-2 update (decode used the state BEFORE it) + decode."""
        spec, cfg = st.spec, self.cfg
        c_first = t0 - st.delay
        vfrac = self._valid_fraction(st, t0)
        cube_valid = vfrac >= cfg.layer2_valid_min_fraction
        _sk, warming = st.layer2.update_and_query(per_kernel_sigma=sig_k, valid=cube_valid)
        flags = (NOISE_WARMUP_FLAG if warming else 0) | (PARTIAL_FANIN_FLAG if vfrac < 1.0 else 0)
        a = time.perf_counter()
        dkw = dict(c_first=c_first, chunk=cfg.chunk, n_grid=cfg.n_grid, bank=self.bank,
                   threshold=cfg.threshold, spec=spec, half=self.plan.half,
                   ext_factor=self.plan.ext_factor(spec), radius_t=cfg.radius_t,
                   radius_f=cfg.radius_f, radius_lm=cfg.radius_lm, flags=flags)
        if topk is not None:
            cands = decode_topk(topk[0], topk[1], topk[2], shape=topk[3], **dkw)
        else:
            cands = decode_chunkmax(best, tk, n_top=self._n_top(spec), **dkw)
        tm["decode_ms"] = 1e3 * (time.perf_counter() - a)
        st.cycles += 1
        return DmCycleResult(d=spec.d, cycle=k, t0=t0, sigma_applied=sigma_applied,
                             s_k_applied=s_k_applied, sigma_new=sigma_new,
                             valid_fraction=vfrac, warming_up=bool(warming), candidates=cands,
                             best=best if keep_maps else None, tk=tk if keep_maps else None,
                             timings_ms=tm)

    def _process_dm(self, st: DmState, k: int, *, keep_maps: bool,
                    copied=None) -> DmCycleResult:
        """Serial DM-cycle (the CPU twins). ``copied``: this cycle's
        :class:`FetchJob` for the DM (Phase O), else the fetch runs inline."""
        import torch
        from ...noise_norm.layer1 import sigma_clipped_std_batched

        spec, cfg = st.spec, self.cfg
        tm = {}
        t0, t1 = self._dm_image(st, k, tm, copied=copied)
        a = time.perf_counter()
        sigma_new = self._layer1(st, t0)
        sigma_applied, s_k_applied, sigma_inv, s_inv = self._dm_sigma(st, t0, t1, sigma_new)
        tm["layer1_ms"] = 1e3 * (time.perf_counter() - a)
        a = time.perf_counter()
        best, tk, taps = self._cpu_kernels()[1](
            st.image, ring_row0=0, c_first=t0 - st.delay, n_c=spec.hop, sigma_inv=sigma_inv,
            s_inv=s_inv, bank=self.bank, clip=cfg.clip_sigma, chunk=cfg.chunk,
            tap_pixels=st.tap_pixels)
        tm["k3b_ms"] = 1e3 * (time.perf_counter() - a)
        K = len(self.bank)
        flat = taps.reshape(K, -1)
        if flat.shape[1] > cfg.layer2_max_samples:
            idx = np.linspace(0, flat.shape[1] - 1, cfg.layer2_max_samples).astype(np.int64)
            flat = flat[:, idx]
        sig_k = sigma_clipped_std_batched(torch.from_numpy(np.ascontiguousarray(flat)))
        res = self._dm_finish(st, k, t0, sig_k, None, best, tk, sigma_new=sigma_new,
                              sigma_applied=sigma_applied, s_k_applied=s_k_applied,
                              keep_maps=keep_maps, tm=tm)
        if self.annulus is not None and st.inp.annulus is not None:     # ANN hook (CPU twins)
            self.annulus.cpu_dm(st, k, res)
        return res

    def _process_cycle_serial_overlap(self, k: int, *, keep_maps: bool,
                                      phase_ms: dict) -> Dict[int, DmCycleResult]:
        """The CPU path with Phase O on: the copies of every DM are pool jobs
        (chunks, prefetch, ready order) exactly as on the GPU path; each DM-cycle is
        :meth:`_process_dm`. (The exactness twin of the GPU path's fetch logic.)"""
        order = [self.states[s.d] for s in self.order_dms()]
        t_a = time.perf_counter()
        jobs = self._collect_jobs(k, order)
        out = {}
        wait_ms = 0.0
        try:
            todo = list(order)
            while todo:
                a = time.perf_counter()
                st = self._next_dm(todo, jobs)
                wait_ms += 1e3 * (time.perf_counter() - a)
                todo.remove(st)
                out[st.spec.d] = self._process_dm(st, k, keep_maps=keep_maps,
                                                  copied=jobs.pop(st.spec.d, None))
        except BaseException:
            self._drain_jobs(jobs)
            self.discard_prefetch()
            raise
        phase_ms["fetch_wait"] = wait_ms
        a = time.perf_counter()
        self._prefetch(k, order, final=True)
        phase_ms["prefetch"] = 1e3 * (time.perf_counter() - a)
        phase_ms["serial"] = 1e3 * (time.perf_counter() - t_a)
        return {s.d: out[s.d] for s in self.order_dms()}

    def _prefetch_pool(self):
        if getattr(self, "_pool", None) is None:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=max(1, int(self.cfg.fetch_threads)),
                                            thread_name_prefix="x2-fetch")
        return self._pool

    def _process_cycle_phased(self, k: int, *, keep_maps: bool,
                              phase_ms: Optional[dict] = None) -> Dict[int, DmCycleResult]:
        """The GPU cycle in three phases over ALL owned DMs, so the host
        never waits on the device per DM (two syncs per cycle, not three
        per DM): (A) fetch + K0 + image + Layer-1 kernel of every DM, one
        D2H of all the sigmas; host Layer-1 updates; (B) K3b + top-k +
        Layer-2 kernel of every DM, one D2H; (C) host Layer-2 updates +
        decode. Per DM the operations and the state each sees are those of
        :meth:`_process_dm` (DM states are independent).

        Phase O (PLAN §2): the ring copies are :class:`FetchJob` s on the
        pool (``fetch_chunks`` stream ranges each); with ``prefetch_next``
        cycle ``k + 1``'s windows are submitted once phase B's kernels are
        launched (and re-checked after the B sync and at the end) -- a
        released window as one copy, one not yet released STREAMED (each
        chunk copies its rows as they become final, :meth:`_stream_chunk`)
        -- landed ones are H2D'd ahead while this cycle decodes, and the next
        cycle takes a job iff ``(k, start, n)`` match; with
        ``dm_order="ready"`` phase A launches whichever DM's copy landed
        first (smallest first). Phases B and C keep tier order (outputs are
        per DM, so no order changes a result).

        Extension points (ANN, PLAN §4), each guarded by
        ``st.inp.annulus is not None``: [hook A] after a DM's image + Layer-1
        launch in phase A; [hook B] after its K3b launch in phase B; [hook C]
        its decode in phase C."""
        import torch

        gpu = self._gpu
        ph = phase_ms if phase_ms is not None else {}
        t_ph = time.perf_counter()
        order = [self.states[s.d] for s in self.order_dms()]
        tms = {st.spec.d: {} for st in order}
        rows, l1_dev = {}, {}
        # the ring copies (host memcpy / pread into each DM's pinned staging)
        # run on the prefetch pool, ahead of the main thread's launches
        self._t_cycle0 = t_ph
        jobs = self._collect_jobs(k, order)
        try:
            todo = list(order)
            wait_ms = 0.0
            while todo:                                          # phase A
                a = time.perf_counter()
                st = self._next_dm(todo, jobs)
                wait_ms += 1e3 * (time.perf_counter() - a)
                todo.remove(st)
                d = st.spec.d
                t0, t1 = self._dm_image(st, k, tms[d], copied=jobs.pop(d, None))
                rows[d] = (t0, t1)
                l1_dev[d] = gpu.layer1_launch(st, t0)
                # [hook A] annulus: after DM d's image launches (ANN)
        except BaseException:
            self._drain_jobs(jobs)
            self.discard_prefetch()
            raise
        ph["fetch_wait"] = wait_ms
        a = time.perf_counter()
        ph["a_host"] = 1e3 * (a - t_ph)
        l1_host = gpu.to_host(l1_dev)
        t_ph = time.perf_counter()
        sync_ms = ph["a_sync"] = 1e3 * (t_ph - a)
        if self.annulus is not None:          # ANN hook A: the GPU images the beams while
            for st in order:                  # the host runs the Layer-1 updates below
                if st.inp.annulus is not None:
                    self.annulus.gpu_image(st, k)
        sig, b_dev, shapes = {}, {}, {}
        for st in order:                                         # phase B
            d = st.spec.d
            t0, t1 = rows[d]
            a = time.perf_counter()
            sigma_new = self._layer1_update(st, l1_host[d])
            sig[d] = (sigma_new,) + self._dm_sigma(st, t0, t1, sigma_new)
            tms[d]["layer1_ms"] = 1e3 * (time.perf_counter() - a)
            a = time.perf_counter()
            vals, idx, tkv, shapes[d], taps = gpu.k3b_topk_launch(
                st, t0 - st.delay, sig[d][3], sig[d][4], self._n_top(st.spec))
            b_dev[d] = (vals, idx, tkv, gpu.layer2_launch(st, taps, self.cfg.layer2_max_samples))
            if self.annulus is not None and st.inp.annulus is not None:  # ANN hook B
                self.annulus.gpu_detect(st, k, b_dev)
            tms[d]["k3b_ms"] = 1e3 * (time.perf_counter() - a)
            # [hook B] annulus: after DM d's K3b launch (ANN)
        a = time.perf_counter()
        pf_ms = 0.0
        if self.cfg.prefetch_next:                    # O2: cycle k + 1's copies, if released
            self._prefetch(k, order)
            pf_ms = 1e3 * (time.perf_counter() - a)
        ph["b_host"] = 1e3 * (a - t_ph)
        a = time.perf_counter()
        b_host = gpu.to_host(b_dev)
        t_ph = time.perf_counter()
        ph["b_sync"] = 1e3 * (t_ph - a)
        sync_ms += ph["b_sync"]
        if self.cfg.prefetch_next:
            self._prefetch(k, order)
            self._upload_landed()
            pf_ms += 1e3 * (time.perf_counter() - t_ph)
            t_ph = time.perf_counter()
        out = {}
        for st in order:                                         # phase C
            d = st.spec.d
            vals, idx, tkv, l2 = b_host[d]
            sigma_new, sigma_applied, s_k_applied, _si, _sk = sig[d]
            tms[d]["sync_ms"] = sync_ms / len(order)
            out[d] = self._dm_finish(st, k, rows[d][0], torch.from_numpy(l2),
                                     (vals, idx, tkv, shapes[d]), None, None,
                                     sigma_new=sigma_new, sigma_applied=sigma_applied,
                                     s_k_applied=s_k_applied, keep_maps=keep_maps, tm=tms[d])
            # [hook C] annulus: decode DM d's annulus maxima (ANN)
        ph["c_host"] = 1e3 * (time.perf_counter() - t_ph)
        if self.cfg.prefetch_next:
            a = time.perf_counter()
            self._prefetch(k, order, final=True)
            self._upload_landed()
            pf_ms += 1e3 * (time.perf_counter() - a)
            ph["prefetch"] = pf_ms
        for key in ("k0_ms", "image_ms", "layer1_ms", "k3b_ms", "decode_ms"):
            ph[key] = float(sum(t.get(key, 0.0) for t in tms.values()))
        return out

    # ------------------------------------------------------------------
    # on-demand re-imaging (cutouts, SPEC §9) -- never touches live state
    # ------------------------------------------------------------------
    def sigma_at(self, d: int, rows: np.ndarray) -> tuple:
        """Layer-1 sigma applied at detection for tier rows ``rows``:
        ``(sigma [len(rows), F], found bool [len(rows)])``; rows outside the
        kept history take the nearest cycle's sigma (``found`` False)."""
        st = self.states[d]
        rows = np.asarray(rows, dtype=np.int64)
        hist = list(st.sigma_history)
        F = st.spec.n_fdm
        out = np.ones((rows.size, F))
        found = np.zeros(rows.size, dtype=bool)
        if not hist:
            return out, found
        lo = np.array([h[0] for h in hist])
        hi = np.array([h[1] for h in hist])
        for i, r in enumerate(rows):
            j = np.nonzero((lo <= r) & (r < hi))[0]
            if j.size:
                out[i] = hist[int(j[-1])][2]
                found[i] = True
            else:
                out[i] = hist[int(np.argmin(np.minimum(np.abs(lo - r), np.abs(hi - 1 - r))))][2]
        return out, found

    def reimage_iter(self, d: int, t_lo: int, t_hi: int, *, raw: Optional[np.ndarray] = None,
                     valid: Optional[np.ndarray] = None, raw_row0: Optional[int] = None,
                     batch_rows: int = 32, normalise: bool = True,
                     reduce_pix: Optional[tuple] = None, centre_pix: Optional[tuple] = None,
                     value_uv: Optional[list] = None):
        """Re-image tier rows ``[t_lo, t_hi)`` of DM ``d`` for every fine DM,
        from a raw snapshot (``raw [S, n, row_bytes]`` covering stream rows
        ``[t_lo - max_pos, t_hi + max_neg)``) or the ring, into a private
        scratch stream ring (the live DM state is untouched; on the GPU this
        runs on the low-priority stream). Yields ``(rows, images, valid_frac)``
        batches, ``images [n, F, N, N]`` float32, divided by the Layer-1
        sigma applied at detection when ``normalise``.

        ``reduce_pix=(l_pix, m_pix)`` (cutouts; ``(-1, -1)`` = no pixel): yields
        ``(rows, images, valid_frac, red)`` with ``images`` float16 and ``red`` =
        ``cutout.schema.reduce_images`` of exactly those float16 values
        (``peak [n, F]``, ``pix [n, F]``, ``lc [n | 0, F]``), computed on the GPU
        by the GPU backend (G2 2026-11-09: the host-side reductions and float32
        copies made cutouts arrive after C2's 120 s wait).

        ``centre_pix=(l_pix, m_pix)`` with ``value_uv`` (per stream the exact
        value positions, ``search2x_ref.value_uv_cells``): annulus re-centring
        (gridkern R6, :mod:`.recentre`) -- every value phase-rotated so a source
        at that pixel (possibly outside the image) lands on the centre pixel,
        which is kept. The owner kernel (``ent_weight``) and the per-pixel
        scale are the live DM's (gridkern K6): same kernels, same tables."""
        st = self.states[d]
        if centre_pix is not None and value_uv is None:
            raise ValueError("centre_pix needs value_uv (exact value positions)")
        spec = st.spec
        s_lo, s_hi = t_lo - spec.max_pos, t_hi + spec.max_neg
        if raw is None:
            raw, valid = self.ring.wait_window(d, s_lo, s_hi - s_lo,
                                               timeout_s=self.cfg.wait_timeout_s)
        else:
            if valid is None:
                valid = np.ones(raw.shape[:2], dtype=bool)
            if raw_row0 is not None and (raw_row0 != s_lo or raw.shape[1] != s_hi - s_lo):
                # cut the needed rows out of a larger snapshot (zero / invalid outside)
                sub = np.zeros((raw.shape[0], s_hi - s_lo, raw.shape[2]), dtype=raw.dtype)
                vsub = np.zeros((raw.shape[0], s_hi - s_lo), dtype=bool)
                a = max(s_lo, raw_row0)
                b = min(s_hi, raw_row0 + raw.shape[1])
                if b > a:
                    sub[:, a - s_lo:b - s_lo] = raw[:, a - raw_row0:b - raw_row0]
                    vsub[:, a - s_lo:b - s_lo] = valid[:, a - raw_row0:b - raw_row0]
                raw, valid = sub, vsub
        if valid is None:
            valid = np.ones(raw.shape[:2], dtype=bool)
        if self._gpu is not None and hasattr(self._gpu, "reimage_iter"):
            yield from self._gpu.reimage_iter(st, t_lo, t_hi, raw, valid, s_lo, batch_rows,
                                              normalise, reduce_pix=reduce_pix,
                                              centre_pix=centre_pix, value_uv=value_uv)
            return
        scratch = StreamRing(spec.n_stream, int(st.inp.c_v.shape[1]), s_hi - s_lo + 1)
        k0_rows_to_ring(scratch, raw, valid, row0=int(s_lo), fmt=st.inp.fmt)
        N = self.cfg.n_grid
        k1 = self._cpu_kernels()[0]
        mask_scaled, rc = st.mask_scaled, None
        if centre_pix is not None:
            from .recentre import combine_uv, dc_restored, recentred_inputs
            rc = recentred_inputs(st.inp.c_v, st.inp.csr, value_uv, centre_pix, N)
            mask_scaled = dc_restored(st.mask_scaled)
        for r0 in range(t_lo, t_hi, batch_rows):
            n = min(batch_rows, t_hi - r0)
            kw = dict(offset=st.inp.offset, shifts=spec.shifts, t_lo=r0, n_t=n, w_v=st.inp.w_v)
            if rc is None:
                uv = k1(scratch.codes, c_v=st.inp.c_v, csr=st.inp.csr, **kw)
            else:                                    # re-centred: three K1 runs (recentre.py)
                uv = combine_uv(k1(scratch.codes, c_v=rc["c_a"], csr=st.inp.csr, **kw),
                                k1(scratch.codes, c_v=rc["c_b"], csr=rc["csr_d"], **kw),
                                k1(scratch.codes, c_v=rc["c_b"], csr=rc["csr_c"], **kw))
            uvb = np.ascontiguousarray(np.swapaxes(uv, 0, 1)).reshape(n * spec.n_fdm, -1)
            if self.cfg.fft_mode == "twin":
                img = image_from_uv_twin(uvb, st.fft, mask_scaled, out_dtype=np.float16)
            else:
                import torch
                img = image_from_uv_torch(torch.from_numpy(uvb), st.fft,
                                          torch.from_numpy(mask_scaled),
                                          mode=self.cfg.fft_mode).numpy().astype(np.float16)
            img = img.astype(np.float32).reshape(n, spec.n_fdm, N, N)
            rows = np.arange(r0, r0 + n)
            if normalise:
                sig, _found = self.sigma_at(d, rows)
                img = img / sig[:, :, None, None]
            sl = scratch.slots(rows[None, :, None] - spec.shifts[:, None, :])  # [F, n, S]
            vf = float(scratch.valid[np.arange(spec.n_stream)[None, None, :], sl].mean())
            if reduce_pix is None:
                yield rows, img, vf
            else:
                from ..cutout.schema import reduce_images
                img16 = img.astype(np.float16)
                yield rows, img16, vf, reduce_images(img16, *reduce_pix)

    # ------------------------------------------------------------------
    def detector_input(self, d: int, t_lo: int, t_hi: int, sigma: np.ndarray) -> np.ndarray:
        """Diagnostic: ``clip(image / sigma)`` rows ``[t_lo, t_hi)`` as float32
        ``[T, F, N, N]`` (what K3b consumed for those rows)."""
        st = self.states[d]
        slots = np.mod(np.arange(t_lo, t_hi), st.R_img)
        x = st.image[slots].astype(np.float32) * (1.0 / np.asarray(sigma, np.float32))[None, :, None]
        x = np.clip(x, -self.cfg.clip_sigma, self.cfg.clip_sigma)
        N = self.cfg.n_grid
        return x.reshape(len(slots), st.spec.n_fdm, N, N)
