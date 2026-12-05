"""Top-level RFI flagger integrator (M3 chunk 3c; plan §4.2 steps 6-7).

Pulls together the four per-cube detectors plus the static
``flagants.dat`` overlay, OR-folds them into one
``[NANTS, NCHAN, NPOL]`` boolean mask, and emits a
``[NANTS, NCHAN, NPOL] uint8`` "flag-source" tag tensor where each bit
records which detector fired in that cell:

.. table:: Source-tag bit layout

    ===============   =====
    bit               1<<n
    ===============   =====
    SK                0
    bandpass-outlier  1
    group-outlier     2
    sum-threshold     3
    flagants.dat      4
    persistence       5
    array-burst       6
    SK-high           7
    ===============   =====

``SK_HIGH`` (bit 7) is a **qualifier on bit 0, not a separate
detector**: it marks the subset of SK-flagged cells whose excursion
was on the HIGH side of the two-sided test at some M. SK below the
lower bound means a *continuous* emitter (the channel power becomes
deterministic); SK above the upper bound means an *intermittent* one
occupying less than half the accumulation. So ``SK`` set with
``SK_HIGH`` clear reads "carrier", and both set reads "bursty". The
distinction is free — both comparisons are already computed — and it
is the only duty-cycle information the flagger produces. See
:mod:`dsart.rfi.sk`.

.. note::
   Bit 7 is the last one. ``source_tags`` is ``uint8``, so a ninth
   provenance flag needs a wider dtype, not another bit.

``ARRAY_BURST`` (bit 6) does not mean the same thing as the others.
The array-burst detector (:mod:`dsart.rfi.array_burst`) works at
2.097 ms, not at cube cadence, so its verdict cannot be folded into
the cube-wide ``[NANTS, NCHAN, NPOL]`` mask without throwing away the
time resolution that is the whole point of it. Bit 6 therefore marks
``(ant, ch, pol)`` cells in which **at least one** 2.097 ms sample of
the cube was excised; the time-resolved mask itself travels
separately in :attr:`FlagBlockResult.array_burst`, and the caller
applies it. The bit is set only when the detector runs in ``flag``
mode.

The numeric values are exposed as :class:`FlagSourceBit` for
downstream diagnostic logging.

Time persistence
================

The four detectors are memoryless — each cube is judged on its own
statistics. :mod:`dsart.rfi.persistence` adds an optional latch on top:
a cell the detectors flag for a whole 30 s window stays flagged for
15 min afterwards (bit 5). The latch is fed the *detector* OR only, so
it can expire; see that module's docstring for the recurrences and the
cost analysis. Off unless ``persistence=`` is passed to
:class:`RFIFlagger`.

Cold-start state machine
========================

Plan §4.2 step "Cold start" requires that during the first ``5·τ_B``
cubes after pipeline start (``τ_B`` = bandpass-outlier MAD warmup
window, default 30 s ≈ ~224 cubes at 134 ms cadence), the
bandpass-outlier detector be **bypassed** while SK + group-outlier
remain active, and that the cube's transport header carry
``flags.bit4 = rfi_warming_up = 1``.

For chunk 3c we expose this behaviour via a counter-driven state
machine inside :class:`RFIFlagger` plus a small
:class:`MockTransportHeader` adapter for the
:mod:`bench.rfi_warmup` test. The parent M3 agent wires the live
``corr_fast_compute`` service to call ``flag_block`` and propagate
``result.warmup`` into the real transport header (see plan §4.3
``flags.bit4``).

Usage::

    flagger = RFIFlagger(
        flagants_path="/.../flagants.dat",
        sk_far=1e-4, bandpass_far=1e-4, group_far=1e-4,
    )
    result = flagger.flag_block(real, imag)
    mask, tags, warmup = result.mask, result.source_tags, result.warmup
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from dsart.common.constants import (
    NANTS,
    NCHAN_PER_CHGROUP,
    NPOL,
    RFI_BANDPASS_WARMUP_CUBES_DEFAULT,
)
from dsart.rfi.array_burst import (
    ArrayBurstDetector,
    ArrayBurstResult,
    excision_mask,
)
from dsart.rfi.autos import DEFAULT_M_VALUES, AutoSpectra, compute_autos
from dsart.rfi.bandpass_outlier import (
    bandpass_outlier_mask,
)
from dsart.rfi.flagants_loader import load_flagants_torch
from dsart.rfi.group_outlier import group_outlier_mask
from dsart.rfi.persistence import (
    FlagPersistence,
    PerDetectorPersistence,
    PersistenceStats,
)
from dsart.rfi.far_calibration import DEFAULT_OUTLIER_FAR
from dsart.rfi.sk import DEFAULT_SK_FAR, sk_combined_masks
from dsart.rfi.sum_threshold import (
    DEFAULT_ETA,
    DEFAULT_MAX_M,
    sum_threshold_1d,
)


# ---------------------------------------------------------------------------
# Source-tag bit layout
# ---------------------------------------------------------------------------


#: Accepted values of ``RFIFlagger(array_burst_mode=...)``.
_ARRAY_BURST_MODES: frozenset[str] = frozenset({"off", "monitor", "flag"})

#: The base accumulation depth the array-burst detector requires.
ARRAY_BURST_M_FINE: int = 64


class FlagSourceBit(enum.IntFlag):
    """Per-cell flag-source tag bits (uint8)."""

    NONE = 0
    SK = 1 << 0                  # value 1
    BANDPASS_OUTLIER = 1 << 1    # value 2
    GROUP_OUTLIER = 1 << 2       # value 4
    SUM_THRESHOLD = 1 << 3       # value 8
    FLAGANTS_DAT = 1 << 4        # value 16
    PERSISTENCE = 1 << 5         # value 32
    ARRAY_BURST = 1 << 6         # value 64
    #: Qualifier on SK (bit 0), not a detector: the excursion was on
    #: the HIGH side => intermittent emitter. SK set and this clear
    #: => continuous carrier. uint8 is now full.
    SK_HIGH = 1 << 7             # value 128


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FlagBlockResult:
    """Per-cube output of :meth:`RFIFlagger.flag_block`.

    Args:
        mask: bool tensor ``[NANTS, NCHAN, NPOL]`` — final OR-folded
            cube mask.
        source_tags: uint8 tensor ``[NANTS, NCHAN, NPOL]`` —
            per-cell bitfield of :class:`FlagSourceBit` flags.
        warmup: True iff this cube is inside the cold-start window
            (``5·τ_B`` cubes since RFIFlagger init); transports
            should set ``flags.bit4 = rfi_warming_up`` for these
            cubes.
        flag_fraction_total: scalar fraction of cells flagged
            (``mask.float().mean()``). Convenience for monitoring.
        array_burst: per-cube output of the array-common broadband
            burst detector, or ``None`` when it is not configured.
            **Its mask is NOT folded into** ``mask`` — it is
            time-resolved (``[n_acc, NCHAN, NPOL]``, 2.097 ms per
            row) while ``mask`` is cube-wide, so the caller applies
            it separately via ``apply_rfi_mask_to_voltages(...,
            time_chan_mask=...)``. In ``monitor`` mode the field is
            populated for the RFI page but nothing is excised.
        s1_full: fp32 ``S1_4096`` per (ant, ch, pol). Same shape as
            ``mask``. The full-cube auto-power that the flagger
            computed internally from
            :func:`dsart.rfi.compute_autos` (and that bandpass-outlier
            / group-outlier consumed). Exposed here so monitoring
            (M7.6 :class:`dsart.services.rfi_window.RFIWindowAggregator`)
            can build a per-ant pre-flag bandpass without
            recomputing the autos. ``None`` for callers that pass an
            ``autos_override`` whose ``s1`` does not contain the
            full-block M; only set on the production code path that
            calls ``compute_autos`` itself.
        n_persist_latched: number of cells currently held flagged by
            the :mod:`dsart.rfi.persistence` latch (0 when persistence
            is disabled). Read off the same host sync that produces
            ``flag_fraction_total``, so it costs nothing extra.
        n_persist_new: number of cells that latched on *this* cube.
    """

    mask: torch.Tensor
    source_tags: torch.Tensor
    warmup: bool
    flag_fraction_total: float
    s1_full: torch.Tensor | None = None
    n_persist_latched: int = 0
    n_persist_new: int = 0
    array_burst: ArrayBurstResult | None = None


# ---------------------------------------------------------------------------
# Mock transport header (chunk-3c testing convenience; bench/rfi_warmup.py
# uses this to exercise the warmup state machine)
# ---------------------------------------------------------------------------


@dataclass
class MockTransportHeader:
    """Stand-in for the live transport header used by chunk 3c benches.

    Mirrors the relevant subset of plan §4.3 ``flags`` semantics:
    ``bit4 = rfi_warming_up``. The parent M3 agent's transport spec
    (M4a) replaces this with the real header dataclass.
    """

    flags: int = 0

    BIT_RFI_WARMING_UP: int = field(default=1 << 4, init=False, repr=False)

    def set_rfi_warmup(self, warming_up: bool) -> None:
        """Set / clear the ``rfi_warming_up`` bit (bit 4)."""
        if warming_up:
            self.flags |= self.BIT_RFI_WARMING_UP
        else:
            self.flags &= ~self.BIT_RFI_WARMING_UP

    def is_rfi_warming_up(self) -> bool:
        return bool(self.flags & self.BIT_RFI_WARMING_UP)


# ---------------------------------------------------------------------------
# Top-level flagger
# ---------------------------------------------------------------------------


def _flagants_to_cube(
    flagants_mask: torch.Tensor,
    *,
    n_ant: int = NANTS,
    n_ch: int = NCHAN_PER_CHGROUP,
    n_pol: int = NPOL,
) -> torch.Tensor:
    """Broadcast a flagants ant mask to ``[n_ant, n_ch, n_pol]``.

    Args:
        flagants_mask: bool tensor of length ≥ ``n_ant``. Production
            uses :data:`NANTS`; tests pass a shorter reduced mask.
        n_ant, n_ch, n_pol: target cube dims. Defaults are the
            canonical voltage cube dims.
    """
    if flagants_mask.shape[0] < n_ant:
        raise ValueError(
            f"flagants_mask length {flagants_mask.shape[0]} < n_ant {n_ant}"
        )
    return (
        flagants_mask[:n_ant].view(n_ant, 1, 1)
        .expand(n_ant, n_ch, n_pol)
        .contiguous()
    )


class RFIFlagger:
    """Top-level cube-cadence RFI flagger.

    Wires SK + bandpass-outlier + group-outlier + sum-threshold +
    flagants.dat into a single ``flag_block(real, imag)`` call. Holds
    the warmup-counter state used to suppress bandpass-outlier during
    the cold-start window.

    Args:
        flagants_path: path to legacy ``flagants.dat`` (or ``None``
            to skip the static-ant overlay; useful for tests).
        device: torch device for the static flagants mask. Detector
            tensors are placed on the same device as the input
            voltages at flag time.
        sk_far: per-(ant, ch, pol, M) two-sided false-alarm rate for
            SK.
        bandpass_far, group_far: per-cell false-alarm rates for the
            two MAD-outlier detectors, solved into a threshold under
            an explicit thermal null by
            :mod:`dsart.rfi.far_calibration`. Default matches
            ``sk_far`` so every detector is stated on one scale.
        bandpass_k: LEGACY explicit outlier-σ threshold for the
            bandpass-outlier
            detector.
        group_k: outlier-σ threshold for the group-outlier detector.
        sum_threshold_max_m: max sliding-window length for the
            SumThreshold post-pass.
        sum_threshold_eta: threshold-shape parameter for SumThreshold.
        m_values: SK accumulation depths. Default
            :data:`dsart.rfi.autos.DEFAULT_M_VALUES`.
        warmup_cubes: number of cubes during which to bypass the
            bandpass-outlier and assert ``flags.bit4 = rfi_warming_up``.
            Default :data:`RFI_BANDPASS_WARMUP_CUBES_DEFAULT`. Tests
            override to small integers (1-5).
        run_sum_threshold: include the SumThreshold post-pass
            (default True). Tests can disable to inspect raw
            per-detector flags.
        persistence: optional :class:`dsart.rfi.FlagPersistence` latch.
            When given, cells the detectors flag for a whole trailing
            window stay flagged for the configured hold time and carry
            :attr:`FlagSourceBit.PERSISTENCE`. ``None`` (default) keeps
            the pre-existing memoryless behaviour exactly.
        array_burst: optional :class:`dsart.rfi.array_burst.ArrayBurstDetector`
            for array-common broadband bursts. ``None`` disables it.
        array_burst_mode: ``"off"``, ``"monitor"`` or ``"flag"``.
            ``monitor`` computes and returns everything but excises
            nothing and sets no tag bit — this is how it ships on the
            fast path, where the measured p50 block time is 127 ms
            against a 134.218 ms budget and a new detector that can
            flag every antenna at once deserves a night of looking at
            before it is armed. ``flag`` additionally populates
            ``array_burst.time_chan_mask`` and sets tag bit 6.

    Notes
    -----
    The flagger is *stateful* across cubes via ``self._cubes_seen`` (the
    warmup counter), the array-burst detector's baselines and, when
    configured, the persistence latch. All other state — thresholds,
    configs — is immutable after construction. The instance is safe to
    reuse across a long run; call :meth:`reset_warmup` to re-arm the
    warmup window and re-seed the array-burst baselines (e.g. after a
    re-cal or pipeline restart), :meth:`reset_persistence` to drop
    every latch, and :meth:`reset_state` for both (after a dummy-block
    kernel warm-up).
    """

    def __init__(
        self,
        *,
        flagants_path: str | Path | None,
        device: torch.device | str = "cpu",
        sk_far: float = DEFAULT_SK_FAR,
        bandpass_k: float | None = None,
        group_k: float | None = None,
        bandpass_far: float = DEFAULT_OUTLIER_FAR,
        group_far: float = DEFAULT_OUTLIER_FAR,
        sum_threshold_max_m: int = DEFAULT_MAX_M,
        sum_threshold_eta: float = DEFAULT_ETA,
        m_values: tuple[int, ...] = DEFAULT_M_VALUES,
        warmup_cubes: int = RFI_BANDPASS_WARMUP_CUBES_DEFAULT,
        run_sum_threshold: bool = True,
        persistence: FlagPersistence | PerDetectorPersistence | None = None,
        array_burst: ArrayBurstDetector | None = None,
        array_burst_mode: str = "off",
    ) -> None:
        if array_burst_mode not in _ARRAY_BURST_MODES:
            raise ValueError(
                f"array_burst_mode={array_burst_mode!r}, expected one "
                f"of {sorted(_ARRAY_BURST_MODES)}"
            )
        if array_burst is not None and (
            array_burst_mode != "off" or array_burst.bin_mode != "off"
        ):
            m_fine = min(m_values)
            if m_fine != ARRAY_BURST_M_FINE:
                raise ValueError(
                    f"array-burst needs the base accumulation to be "
                    f"M={ARRAY_BURST_M_FINE} (2.097 ms); m_values="
                    f"{tuple(m_values)} has base M={m_fine}. Add 64 to "
                    f"--rfi-m-values or the detector would run at the "
                    f"wrong time scale."
                )
        if warmup_cubes < 0:
            raise ValueError(
                f"warmup_cubes={warmup_cubes}, expected >= 0"
            )
        self._device = torch.device(device)
        self._sk_far = sk_far
        # R3 (2026-09-13): thresholds are stated as a FAR, like SK.
        # k= is still honoured as an explicit override; when both are
        # None the FAR route runs. "k = 5" was never 5 sigma — at the
        # live geometry it buys FAR 1.7e-6 (bandpass) and 1.4e-5
        # (group) under the thermal null.
        self._bandpass_k = bandpass_k
        self._group_k = group_k
        self._bandpass_far = bandpass_far
        self._group_far = group_far
        self._st_max_m = sum_threshold_max_m
        self._st_eta = sum_threshold_eta
        self._m_values = tuple(m_values)
        self._warmup_cubes = warmup_cubes
        self._run_sum_threshold = run_sum_threshold
        self._persistence = persistence
        self._array_burst = array_burst
        self._array_burst_mode = (
            array_burst_mode if array_burst is not None else "off"
        )

        if flagants_path is None:
            self._flagants_mask = torch.zeros(
                NANTS, dtype=torch.bool, device=self._device,
            )
        else:
            self._flagants_mask = load_flagants_torch(
                flagants_path, device=self._device,
            )

        self._cubes_seen = 0

    # ------------------------------------------------------------------
    # Properties / state-machine controls
    # ------------------------------------------------------------------

    @property
    def cubes_seen(self) -> int:
        """Number of cubes processed since construction / last reset."""
        return self._cubes_seen

    @property
    def in_warmup(self) -> bool:
        """``True`` during the cold-start ``warmup_cubes`` window."""
        return self._cubes_seen < self._warmup_cubes

    @property
    def warmup_cubes(self) -> int:
        return self._warmup_cubes

    @property
    def flagants_mask(self) -> torch.Tensor:
        return self._flagants_mask

    @property
    def persistence(self) -> FlagPersistence | None:
        """The configured time-persistence latch, or ``None``."""
        return self._persistence

    @property
    def array_burst_mode(self) -> str:
        return self._array_burst_mode

    @property
    def array_burst(self) -> ArrayBurstDetector | None:
        return self._array_burst

    def set_array_burst_mode(self, mode: str) -> None:
        """Switch the array-burst detector between off / monitor / flag.

        Exposed so the slow correlator can be toggled live from the
        dashboard's Control tab without restarting the process. A
        no-op when no detector was constructed.
        """
        if mode not in _ARRAY_BURST_MODES:
            raise ValueError(
                f"mode={mode!r}, expected one of "
                f"{sorted(_ARRAY_BURST_MODES)}"
            )
        if self._array_burst is None:
            return
        self._array_burst_mode = mode

    def reset_warmup(self) -> None:
        """Re-arm the cold-start window (e.g. after a pipeline restart).

        Resets the bandpass warmup counter AND the array-burst detector
        (:meth:`ArrayBurstDetector.reset`: its per-antenna gain
        reference, band / bin baselines, band-limited arming ring and
        its own warmup counter). The detector seeds those baselines from
        the first cubes it sees, so re-arming the window without
        re-seeding them leaves them describing whatever came before.

        2026-12-05: that was the post-arm transient. corr_fast's kernel
        warm-up pushes 4-5 dummy pages of uniform random int4 voltages
        (~17x the sky's auto-power) through the flagger before the real
        stream; this method used to reset only the counter, so the
        detector's gain reference started 17x high. After every arm the
        normalised band power then rose through its lagging baseline:
        from ~57 s to ~242 s the core group fired in every 2.097 ms
        sample on every corr node (whole sub-band excised, the search
        blind), then flickered off, and the search's Layer-1 / detector
        turned that edge into faint low-DM candidates (261205syul/mbpa
        ...). See :meth:`reset_state` for the full reset the warm-up
        paths use.
        """
        self._cubes_seen = 0
        if self._array_burst is not None:
            self._array_burst.reset()

    def reset_state(self) -> None:
        """Drop every per-cube state: :meth:`reset_warmup` (warmup
        counter + array-burst baselines) and :meth:`reset_persistence`
        (latches / run counters). What a dummy-block kernel warm-up must
        call so real block 1 starts exactly as on a fresh flagger."""
        self.reset_warmup()
        self.reset_persistence()

    def reset_persistence(self) -> None:
        """Drop every persistence latch (no-op when not configured)."""
        if self._persistence is not None:
            self._persistence.reset()

    # ------------------------------------------------------------------
    # Top-level call
    # ------------------------------------------------------------------

    def flag_block(
        self,
        real: torch.Tensor,
        imag: torch.Tensor,
        *,
        n_packets: int = 2048,
        n_times_per_packet: int = 2,
        autos_override: AutoSpectra | None = None,
        update_header: MockTransportHeader | None = None,
    ) -> FlagBlockResult:
        """Run the full per-cube flagging pipeline on one voltage block.

        Args:
            real, imag: voltage tensors in M2 GEMM layout
                (see :func:`dsart.rfi.autos.compute_autos`). Ignored
                if ``autos_override`` is provided.
            n_packets, n_times_per_packet: passed through to
                :func:`compute_autos`. Tests use smaller blocks; the
                production path uses the canonical
                ``(2048, 2)``.
            autos_override: pre-computed :class:`AutoSpectra` (e.g.
                from :func:`compute_autos_from_complex` for synthetic
                tests). When set, ``real``/``imag`` may be ``None``.
            update_header: optional :class:`MockTransportHeader` to
                update with the warmup bit. Passed by reference; the
                method calls ``set_rfi_warmup(self.in_warmup)`` on it
                **before** advancing the cube counter.

        Returns:
            :class:`FlagBlockResult` with the OR-folded mask, per-cell
            source tags, warmup indicator, total flag fraction, and —
            when the array-burst detector is configured — its
            time-resolved verdict in ``array_burst``. That verdict is
            NOT included in ``mask``; apply it separately.

        Raises:
            ValueError: invalid input shapes (delegated to underlying
                detectors).
        """
        if autos_override is None:
            autos = compute_autos(
                real, imag,
                m_values=self._m_values,
                n_packets=n_packets,
                n_times_per_packet=n_times_per_packet,
            )
        else:
            autos = autos_override

        warmup_flag = self.in_warmup

        # ---- SK over all M's --------------------------------------
        # Both sides of the two-sided test, so the duty-cycle
        # direction survives into the source tags (bit 7).
        sk_m, sk_high_m = sk_combined_masks(
            autos.s1, autos.s2, far=self._sk_far,
        )                                                   # (NANTS, NCHAN, NPOL) bool

        # ---- Bandpass-outlier (bypassed during cold-start) --------
        # The full-cube auto-power is the M = 4096 entry's only
        # accumulation; squeeze its leading axis.
        full_m = max(self._m_values)
        s1_full = autos.s1[full_m].squeeze(0)               # (NANTS, NCHAN, NPOL)
        if warmup_flag:
            bp_m = torch.zeros_like(sk_m)
        else:
            bp_m = bandpass_outlier_mask(
                s1_full,
                k=self._bandpass_k,
                far=None if self._bandpass_k is not None
                else self._bandpass_far,
                m_acc=full_m,
            )

        # ---- Group-outlier (always active) ------------------------
        gr_m = group_outlier_mask(
            s1_full,
            k=self._group_k,
            far=None if self._group_k is not None else self._group_far,
            m_acc=full_m,
        )

        # ---- Array-burst (2.097 ms, array-common; see array_burst) -
        # Runs on the BASE accumulation the SK detector already built,
        # so this is a reduction over a resident tensor rather than a
        # second pass over the voltages. Its mask is time-resolved and
        # deliberately NOT folded into `final`.
        ab_result: ArrayBurstResult | None = None
        # EITHER gate being on is enough to need the detector: the
        # band-limited one has its own mode, so `array_burst_mode=off`
        # with `bin_mode=flag` is a legitimate configuration and must
        # not silently do nothing.
        if self._array_burst is not None and (
            self._array_burst_mode != "off"
            or self._array_burst.bin_mode != "off"
        ):
            ab_result = self._array_burst.detect(
                autos.s1[min(self._m_values)], s1_full,
            )

        # ---- Sum-threshold post-pass (along channel axis only at
        #      this cube-level granularity; the (ch, t) 2D form lives
        #      on the SK n_acc plane and is exposed separately for
        #      tests / future per-sub-cube extension). The OR'd
        #      sk + bandpass mask is the natural input — group-outlier
        #      flags are already cube-wide so dilation is a no-op).
        if self._run_sum_threshold:
            base = sk_m | bp_m
            # Move ch to last axis: (NANTS, NPOL, NCHAN). The detector
            # operates per (ant, pol).
            base_t = base.permute(0, 2, 1).contiguous()
            dilated_t = sum_threshold_1d(
                base_t, max_m=self._st_max_m, eta=self._st_eta,
            )
            dilated = dilated_t.permute(0, 2, 1).contiguous()
            # Sum-threshold's "added" cells are the difference.
            st_added = dilated & ~base
            sum_m = st_added
        else:
            sum_m = torch.zeros_like(sk_m)

        # ---- flagants.dat (broadcast [NANTS] → cube shape) -------
        device = sk_m.device
        if self._flagants_mask.device != device:
            self._flagants_mask = self._flagants_mask.to(device)
        n_ant_actual, n_ch_actual, n_pol_actual = sk_m.shape
        fa_m = _flagants_to_cube(
            self._flagants_mask,
            n_ant=n_ant_actual,
            n_ch=n_ch_actual,
            n_pol=n_pol_actual,
        )

        # ---- Detector OR-fold -------------------------------------
        detector_m = sk_m | bp_m | gr_m | sum_m

        # ---- Time persistence (M8.1) ------------------------------
        # Fed the DETECTOR mask only: including the latch's own output
        # would keep every latched cell's run alive forever, and
        # including flagants would latch antennas that are already
        # unconditionally flagged.
        # R5: a PerDetectorPersistence latches each detector on its own
        # window (a sick antenna stays sick far longer than a blinking
        # carrier, and sum-threshold is already a dilation so it is not
        # latched at all); a plain FlagPersistence keeps the original
        # single latch over the OR. Either is accepted.
        if self._persistence is None:
            pe_m, pe_stats = None, None
        elif isinstance(self._persistence, PerDetectorPersistence):
            pe_m, per_det_stats = self._persistence.update({
                "sk": sk_m,
                "bandpass": bp_m,
                "group": gr_m,
                "sumthr": sum_m,
            })
            # Fold the per-detector stats back into the single
            # PersistenceStats the header path expects, WITHOUT a host
            # sync: n_latched is taken from the OR'd mask so cells held
            # by two detectors are not double-counted, while n_new is
            # the sum over detectors (an upper bound on distinct new
            # cells, which is what the counter is used for).
            pe_stats = PersistenceStats(
                n_latched=pe_m.sum(dtype=torch.int64),
                n_new_latched=(
                    torch.stack([
                        st.n_new_latched for st in per_det_stats.values()
                    ]).sum()
                    if per_det_stats else
                    torch.zeros((), dtype=torch.int64, device=pe_m.device)
                ),
            )
        else:
            pe_m, pe_stats = self._persistence.update(detector_m)

        final = detector_m | fa_m
        if pe_m is not None:
            final = final | pe_m

        # ---- Source-tag uint8 -------------------------------------
        tags = torch.zeros_like(final, dtype=torch.uint8)
        tags |= sk_m.to(torch.uint8) * int(FlagSourceBit.SK)
        tags |= sk_high_m.to(torch.uint8) * int(FlagSourceBit.SK_HIGH)
        tags |= bp_m.to(torch.uint8) * int(FlagSourceBit.BANDPASS_OUTLIER)
        tags |= gr_m.to(torch.uint8) * int(FlagSourceBit.GROUP_OUTLIER)
        tags |= sum_m.to(torch.uint8) * int(FlagSourceBit.SUM_THRESHOLD)
        tags |= fa_m.to(torch.uint8) * int(FlagSourceBit.FLAGANTS_DAT)
        if pe_m is not None:
            tags |= pe_m.to(torch.uint8) * int(FlagSourceBit.PERSISTENCE)

        # Bit 6 marks the (ant, ch, pol) cells in which at least one
        # 2.097 ms sample was excised. Only meaningful in flag mode;
        # see the module docstring for why it is not the same kind of
        # statement as bits 0-4. Built here, with the other tags, so
        # everything is in place before the single host sync below.
        # Both array-burst gates land on the same bit: bit 6 says "at
        # least one 2.097 ms sample of this cell was excised", which is
        # equally true of a broadband firing and a band-limited one.
        # uint8 is full, so there is no room to separate them here —
        # `FlagBlockResult.array_burst` carries which gate it was.
        ab_excised = (
            excision_mask(
                ab_result,
                broadband=self._array_burst_mode == "flag",
                band_limited=(
                    self._array_burst is not None
                    and self._array_burst.bin_mode == "flag"
                ),
            )
            if ab_result is not None
            else None
        )
        if ab_excised is not None:
            touched = ab_excised.any(dim=0)                 # (NCHAN, NPOL)
            tags |= (
                touched.unsqueeze(0)
                .expand(n_ant_actual, n_ch_actual, n_pol_actual)
                .to(torch.uint8)
                * int(FlagSourceBit.ARRAY_BURST)
            )

        # One host sync per cube, shared by the flag fraction and the
        # persistence counters (the latch itself never syncs).
        if pe_stats is None:
            flag_frac = float(final.float().mean().item())
            n_latched = n_new = 0
        else:
            frac_t = final.float().mean().to(torch.float64)
            packed = torch.stack((
                frac_t,
                pe_stats.n_latched.to(torch.float64),
                pe_stats.n_new_latched.to(torch.float64),
            )).tolist()
            flag_frac = float(packed[0])
            n_latched, n_new = int(packed[1]), int(packed[2])

        if update_header is not None:
            update_header.set_rfi_warmup(warmup_flag)

        # Advance the cube counter AFTER computing the mask but
        # BEFORE returning — so the caller's `result.warmup` reflects
        # the state DURING this cube, while subsequent cubes count up.
        self._cubes_seen += 1

        return FlagBlockResult(
            mask=final,
            source_tags=tags,
            warmup=warmup_flag,
            flag_fraction_total=flag_frac,
            s1_full=s1_full,
            n_persist_latched=n_latched,
            n_persist_new=n_new,
            array_burst=ab_result,
        )


# ---------------------------------------------------------------------------
# Functional one-shot entry (no warmup state)
# ---------------------------------------------------------------------------


def flag_block(
    real: torch.Tensor,
    imag: torch.Tensor,
    flagants_dat_path: str | Path | None,
    *,
    sk_far: float = DEFAULT_SK_FAR,
    bandpass_k: float | None = None,
    group_k: float | None = None,
    n_packets: int = 2048,
    n_times_per_packet: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stateless one-shot flag pass.

    Convenience wrapper for code that wants to flag a single cube
    without instantiating :class:`RFIFlagger` (e.g. unit tests). Every
    call starts with a fresh warmup counter so the bandpass-outlier
    is **bypassed**; callers that want bandpass-outlier active should
    use :class:`RFIFlagger` with ``warmup_cubes=0``.

    Args:
        real, imag: voltage tensors in M2 GEMM layout.
        flagants_dat_path: path to legacy ``flagants.dat`` (or
            ``None`` for no static overlay).
        sk_far, bandpass_k, group_k: detector thresholds. See
            :class:`RFIFlagger` for details.
        n_packets, n_times_per_packet: voltage block dimensions.

    Returns:
        ``(mask, source_tags)`` — same dtypes / shapes as
        :class:`FlagBlockResult` fields of the same name.
    """
    flagger = RFIFlagger(
        flagants_path=flagants_dat_path,
        device=real.device,
        sk_far=sk_far,
        bandpass_k=bandpass_k,
        group_k=group_k,
        warmup_cubes=0,
    )
    result = flagger.flag_block(
        real, imag,
        n_packets=n_packets,
        n_times_per_packet=n_times_per_packet,
    )
    return result.mask, result.source_tags
