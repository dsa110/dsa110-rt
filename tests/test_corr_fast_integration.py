"""corr_fast_integration acceptance tests (M3 chunk 4).

Exercises the chunk-4 integration pipeline:

    unpack → RFI flag → voltage zero-fill → cal apply (F21) → fast-corr
    GEMM → Stokes I → grid → static-sky EMA → coarse-DM stub → FIFO stub
    → transport-TX stub

Without PSRDADA — uses synthetic raw fada bytes + synthetic antpos so
the gridder pattern matches. The full-fixture replay (real fada pages
through the full 16-chgroup pipeline) lives in chunk 5/6.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dsart.common.constants import (
    FADA_BYTES_PER_BLOCK,
    NANTS,
    NCHAN_PER_CHGROUP,
    NPOL,
)
from dsart.services.slow_corr_kernel import (
    NPACKETS_PER_BLOCK,
    NTIMES_PER_PACKET,
)
from dsart.rfi import FlagBlockResult, FlagSourceBit
from dsart.services.corr_fast_integration import (
    BlockPipeliner,
    FastIntegrationConfig,
    IntegrationContext,
    IntegrationOutput,
    NoOpCoarseDM,
    NoOpStage2Fifo,
    NoOpTransportTx,
    Stage1MultiDMCoarseDM,
    StaticSkyMean,
    apply_rfi_mask_to_voltages,
    build_context,
    process_block,
    process_blocks_pipelined,
    _build_core_baseline_mask,
    _warmup_pipeline_jit,
)
import dsart.services.corr_fast_integration as _cfi


# ---------------------------------------------------------------------------
# Synthetic helpers (mirror chunk-2b + chunk-3a test helpers so no
# dependency on h01-only data)
# ---------------------------------------------------------------------------


def _synthetic_fada_block(seed: int = 20260505) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    return rng.integers(0, 256, size=FADA_BYTES_PER_BLOCK, dtype=np.uint8)


def _synth_antpos(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Mirror :func:`tests.test_sparsity_pattern._synth_antpos`."""
    rng = np.random.default_rng(seed)
    e = np.zeros(NANTS, dtype=np.float32)
    n = np.zeros(NANTS, dtype=np.float32)
    e[:82] = rng.uniform(-300.0, 300.0, size=82).astype(np.float32)
    n[:82] = rng.uniform(-300.0, 300.0, size=82).astype(np.float32)
    e[82:] = rng.uniform(-5000.0, 5000.0, size=NANTS - 82).astype(np.float32)
    n[82:] = rng.uniform(-2000.0, 2000.0, size=NANTS - 82).astype(np.float32)
    return e, n


def _make_cfg(**overrides) -> FastIntegrationConfig:
    """Default test config: no cal (synthetic antpos doesn't match any
    real cal blob), no flagants, no static-sky warmup so subtraction
    starts immediately, RFI disabled by default to keep raw GEMM
    contributions visible.
    """
    base = dict(
        chgroup=0,
        obs_dec_rad=math.radians(53.85),
        n_grid=64,                                                   # small for speed
        kernel_support=1,
        t_int_fast_native=NPACKETS_PER_BLOCK * NTIMES_PER_PACKET,    # 1 tile
        cal_path=None,
        rfi_enabled=False,
        static_sky_disabled=True,
        static_sky_warmup_cubes=0,
    )
    base.update(overrides)
    return FastIntegrationConfig(**base)


def _build_test_context(
    cfg: FastIntegrationConfig,
    *,
    seed: int = 42,
) -> IntegrationContext:
    e, n = _synth_antpos(seed=seed)
    core_mask = _build_core_baseline_mask(n_core=82)
    return build_context(
        cfg, device=torch.device("cpu"),
        antpos_e=e, antpos_n=n,
        is_core_baseline_mask=core_mask,
    )


# ---------------------------------------------------------------------------
# apply_rfi_mask_to_voltages
# ---------------------------------------------------------------------------


def _make_voltages(*, dtype=torch.float16) -> tuple[torch.Tensor, torch.Tensor]:
    """One block of synthetic voltages in M2 GEMM layout. Filled with a
    constant (1.0) so we can detect zero-fill by inspecting the cube
    after masking.
    """
    shape = (NCHAN_PER_CHGROUP, NTIMES_PER_PACKET, NPOL,
             NPACKETS_PER_BLOCK, NANTS)
    real = torch.ones(shape, dtype=dtype)
    imag = torch.ones(shape, dtype=dtype)
    return real, imag


def test_apply_rfi_mask_zeros_only_flagged_cells() -> None:
    real, imag = _make_voltages()
    mask = torch.zeros(NANTS, NCHAN_PER_CHGROUP, NPOL, dtype=torch.bool)
    mask[5, 100, 0] = True                                                  # ant 5, ch 100, pol 0
    apply_rfi_mask_to_voltages(real, imag, mask)
    # Flagged cell across all (NTIMES, NPACKETS) is now 0.
    assert torch.all(real[100, :, 0, :, 5] == 0)
    assert torch.all(imag[100, :, 0, :, 5] == 0)
    # Same antenna, same channel, OTHER pol → untouched.
    assert torch.all(real[100, :, 1, :, 5] == 1)
    # Other ants/chs untouched.
    assert torch.all(real[200, :, :, :, 6] == 1)


def test_apply_rfi_mask_shape_validation() -> None:
    real, imag = _make_voltages()
    bad_mask = torch.zeros(NANTS, NCHAN_PER_CHGROUP - 1, NPOL, dtype=torch.bool)
    with pytest.raises(ValueError, match="rfi_mask shape"):
        apply_rfi_mask_to_voltages(real, imag, bad_mask)


def test_apply_rfi_mask_dtype_must_be_bool() -> None:
    real, imag = _make_voltages()
    int_mask = torch.zeros(NANTS, NCHAN_PER_CHGROUP, NPOL, dtype=torch.int8)
    with pytest.raises(TypeError, match="rfi_mask must be bool"):
        apply_rfi_mask_to_voltages(real, imag, int_mask)


def test_apply_rfi_mask_all_flagged_zeros_everything() -> None:
    real, imag = _make_voltages()
    mask = torch.ones(NANTS, NCHAN_PER_CHGROUP, NPOL, dtype=torch.bool)
    apply_rfi_mask_to_voltages(real, imag, mask)
    assert torch.all(real == 0)
    assert torch.all(imag == 0)


# ---------------------------------------------------------------------------
# StaticSkyMean
# ---------------------------------------------------------------------------


def test_static_sky_cold_start_passthrough() -> None:
    """First cube goes through unchanged; the window is seeded from it."""
    ssm = StaticSkyMean(window_blocks=4, warmup_cubes=0)
    cube = torch.complex(torch.ones(2, 5), torch.zeros(2, 5))            # (n_fv=2, N_filled=5)
    out = ssm.apply(cube)
    assert torch.allclose(out, cube)
    assert ssm.cubes_seen == 1


def test_static_sky_warmup_no_subtract() -> None:
    """During warmup, the window is built but the cube is NOT subtracted."""
    ssm = StaticSkyMean(window_blocks=4, warmup_cubes=3)
    for i in range(3):
        cube = torch.complex(
            torch.full((1, 4), float(i + 1)),
            torch.zeros(1, 4),
        )
        out = ssm.apply(cube)
        # In warmup → output equals input (modulo cold-start clone).
        assert torch.allclose(out, cube)
    assert ssm.cubes_seen == 3
    assert not ssm.in_warmup


def test_static_sky_subtracts_after_warmup() -> None:
    """After warmup, the past-window mean is subtracted from each new cube."""
    ssm = StaticSkyMean(window_blocks=4, warmup_cubes=2)
    constant_value = 5.0 + 3.0j
    constant = torch.full((1, 4), constant_value, dtype=torch.complex64)
    for _ in range(2):
        ssm.apply(constant)
    # Now in subtract mode. Past-window mean = 5+3j → subtraction ~0.
    out = ssm.apply(constant)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-4)


def test_static_sky_window_is_strictly_bounded() -> None:
    """The subtracted mean covers ONLY the past ``window_blocks`` cubes —
    older history is fully evicted (this is the 2026-06-09 fringe-rate
    fix: the old EMA never forgot)."""
    ssm = StaticSkyMean(window_blocks=2, warmup_cubes=0)
    def cube(v: float) -> torch.Tensor:
        return torch.full((1, 3), v, dtype=torch.complex64)
    ssm.apply(cube(100.0))                    # cold seed (will be evicted)
    ssm.apply(cube(2.0))
    ssm.apply(cube(4.0))                      # evicts the 100.0 cube
    # Window now holds {2.0, 4.0} → mean 3.0; the 100.0 must be gone.
    out = ssm.apply(cube(10.0))
    assert torch.allclose(out, cube(10.0 - 3.0), atol=1e-5)


def test_static_sky_subtraction_is_causal() -> None:
    """The current cube is excluded from its own subtracted mean — a
    burst arriving now must not subtract itself."""
    ssm = StaticSkyMean(window_blocks=4, warmup_cubes=1)
    base = torch.full((1, 3), 1.0 + 0.0j, dtype=torch.complex64)
    ssm.apply(base)
    burst = torch.full((1, 3), 11.0 + 0.0j, dtype=torch.complex64)
    out = ssm.apply(burst)
    # Past mean is 1.0 (the burst itself contributes nothing).
    assert torch.allclose(out, burst - base, atol=1e-5)


def test_static_sky_running_mean_accessor() -> None:
    """``running_mean_for`` (the sky-export feed) is the boxcar mean of
    the cubes pushed so far, capped at window_blocks."""
    ssm = StaticSkyMean(window_blocks=2, warmup_cubes=0)
    assert ssm.running_mean_for(0) is None
    for v in (2.0, 4.0, 6.0):
        ssm.apply(torch.full((1, 3), v, dtype=torch.complex64))
    # Window holds {4.0, 6.0} → mean 5.0.
    mean = ssm.running_mean_for(0)
    assert torch.allclose(
        mean, torch.full((3,), 5.0 + 0.0j, dtype=torch.complex64),
        atol=1e-5,
    )


def test_static_sky_constructor_validation() -> None:
    with pytest.raises(ValueError, match="window_blocks"):
        StaticSkyMean(window_blocks=0)
    with pytest.raises(ValueError, match="warmup_cubes"):
        StaticSkyMean(warmup_cubes=-1)
    with pytest.raises(ValueError, match="n_dm"):
        StaticSkyMean(n_dm=0)


def test_static_sky_input_validation() -> None:
    ssm = StaticSkyMean()
    real_cube = torch.zeros(2, 4)
    with pytest.raises(TypeError, match="must be complex"):
        ssm.apply(real_cube)
    bad_shape = torch.complex(torch.zeros(2, 4, 5), torch.zeros(2, 4, 5))
    with pytest.raises(ValueError, match="must be 2D"):
        ssm.apply(bad_shape)


# ---------------------------------------------------------------------------
# build_context — defaults
# ---------------------------------------------------------------------------


def test_build_context_default_stages_are_noop() -> None:
    cfg = _make_cfg()
    ctx = _build_test_context(cfg)
    assert isinstance(ctx.coarse_dm, NoOpCoarseDM)
    assert isinstance(ctx.stage2_fifo, NoOpStage2Fifo)
    assert isinstance(ctx.transport_tx, NoOpTransportTx)
    # rfi/static_sky disabled in default test cfg
    assert ctx.rfi_flagger is None
    assert ctx.static_sky is None


def test_build_context_rfi_and_static_sky_enabled() -> None:
    cfg = _make_cfg(rfi_enabled=True, static_sky_disabled=False)
    ctx = _build_test_context(cfg)
    assert ctx.rfi_flagger is not None
    assert ctx.static_sky is not None
    # window_s → whole blocks (134.218 ms each), min 1.
    expected_blocks = max(
        1, round(cfg.static_sky_window_s / 0.134217728),
    )
    assert ctx.static_sky.window_blocks == expected_blocks
    assert ctx.static_sky.warmup_cubes == cfg.static_sky_warmup_cubes


def test_build_context_pattern_filled_cells_positive() -> None:
    cfg = _make_cfg()
    ctx = _build_test_context(cfg)
    pattern = ctx.gridder.pattern
    assert pattern.n_filled > 0
    assert pattern.n_grid == cfg.n_grid


# ---------------------------------------------------------------------------
# process_block — happy paths
# ---------------------------------------------------------------------------


def test_process_block_smoke_returns_grid_with_expected_shape() -> None:
    cfg = _make_cfg()
    ctx = _build_test_context(cfg)
    raw = _synthetic_fada_block()
    out = process_block(raw, ctx=ctx, block_n=1)
    assert isinstance(out, IntegrationOutput)
    assert out.gridded_minus_sky is not None
    n_fv = ctx.kernel.n_fast_vis_per_full_block
    n_filled = ctx.gridder.pattern.n_filled
    assert out.gridded_minus_sky.shape == (n_fv, n_filled)
    assert out.gridded_minus_sky.dtype == torch.complex64
    assert out.rfi is None                                                  # rfi_enabled=False
    assert out.n_tx == 0                                                    # NoOpTransportTx
    assert out.block_n == 1


def test_process_block_static_sky_disabled_passes_grid_through() -> None:
    """static_sky_disabled=True → gridded == gridded_minus_sky (object id)."""
    cfg = _make_cfg(static_sky_disabled=True)
    ctx = _build_test_context(cfg)
    raw = _synthetic_fada_block()
    out = process_block(raw, ctx=ctx, block_n=1)
    # Sanity: grid is finite, complex64, has at least one nonzero cell.
    assert torch.all(torch.isfinite(out.gridded_minus_sky.real))
    assert torch.all(torch.isfinite(out.gridded_minus_sky.imag))
    nz = torch.abs(out.gridded_minus_sky).sum().item()
    assert nz > 0.0


def test_process_block_with_rfi_enabled_returns_flag_result() -> None:
    """Verify RFI wiring: flagger fires, returns shape-correct result,
    warmup bit set on cube 1.

    NOTE: we deliberately do not assert a small FAR here — the
    synthetic raw is ``randint(0, 256)`` int4 fluff (uniform
    distribution), not Gaussian, so the SK detector legitimately
    flags everything. The FAR-on-thermal-noise contract is pinned
    by ``tests/test_rfi_flagger.py::test_sk_thermal_noise_far`` (M3
    chunk 3c, F23). This test only validates the orchestrator's
    RFI-stage wiring + the flag_fraction_total field is populated.
    """
    cfg = _make_cfg(rfi_enabled=True, static_sky_disabled=True)
    ctx = _build_test_context(cfg)
    raw = _synthetic_fada_block()
    out = process_block(raw, ctx=ctx, block_n=1)
    assert isinstance(out.rfi, FlagBlockResult)
    assert out.rfi.mask.shape == (NANTS, NCHAN_PER_CHGROUP, NPOL)
    assert out.rfi.mask.dtype == torch.bool
    assert out.rfi.source_tags.shape == (NANTS, NCHAN_PER_CHGROUP, NPOL)
    assert out.rfi.source_tags.dtype == torch.uint8
    assert out.rfi.warmup is True                                           # cube #1 of warmup
    assert 0.0 <= out.rfi.flag_fraction_total <= 1.0
    assert out.gridded_minus_sky is not None
    # When everything is flagged the voltage cube zeros out → grid is
    # exactly zero. This is the expected behaviour for the synthetic
    # full-flag case here; chunk-5 will exercise the partial-flag
    # path on real fada data.
    assert torch.all(out.gridded_minus_sky == 0)


def test_process_block_static_sky_subtracts_continuum() -> None:
    """Run several blocks of the SAME synthetic raw → static-sky mean
    learns the per-cell mean and subtracts it. The 4th cube (after
    warmup_cubes=3) should have magnitude << the 1st cube.
    """
    cfg = _make_cfg(
        static_sky_disabled=False,
        static_sky_window_s=1.0,
        static_sky_warmup_cubes=3,
    )
    ctx = _build_test_context(cfg)
    raw = _synthetic_fada_block()
    out_first = process_block(raw, ctx=ctx, block_n=1)
    mag_first = torch.abs(out_first.gridded_minus_sky).sum().item()
    # Run 2 more warmup cubes + 1 subtract cube.
    for n in (2, 3, 4):
        out_last = process_block(raw, ctx=ctx, block_n=n)
    mag_last = torch.abs(out_last.gridded_minus_sky).sum().item()
    assert mag_last < 0.2 * mag_first, (
        f"static-sky should suppress repeated continuum; mag_first={mag_first:.3e}, "
        f"mag_last={mag_last:.3e}"
    )


# ---------------------------------------------------------------------------
# process_block — RFI mask → voltage zero-fill semantics
# ---------------------------------------------------------------------------


def test_process_block_rfi_mask_zero_fill_kills_flagged_baselines() -> None:
    """Manually inject a flag for ant 5 across all chans/pols via a
    custom flagger; verify the gridded magnitude drops vs the same
    block run with rfi disabled.
    """
    # First run: rfi disabled → reference magnitude.
    cfg_ref = _make_cfg(rfi_enabled=False, static_sky_disabled=True)
    ctx_ref = _build_test_context(cfg_ref)
    raw = _synthetic_fada_block()
    out_ref = process_block(raw, ctx=ctx_ref, block_n=1)
    mag_ref = torch.abs(out_ref.gridded_minus_sky).sum().item()

    # Second run: rfi enabled with a flagger that flags ant 5 always.
    cfg_rfi = _make_cfg(rfi_enabled=True, static_sky_disabled=True)
    ctx_rfi = _build_test_context(cfg_rfi)

    class _FixedAntFlagger:
        warmup_cubes = 0
        in_warmup = False
        _sk_far = 0.0
        _bandpass_k = 0.0
        _group_k = 0.0

        def flag_block(self, real, imag, **kw) -> FlagBlockResult:
            mask = torch.zeros(
                NANTS, NCHAN_PER_CHGROUP, NPOL, dtype=torch.bool,
                device=real.device,
            )
            mask[5, :, :] = True                                            # flag ant 5
            tags = mask.to(torch.uint8) * int(FlagSourceBit.FLAGANTS_DAT)
            ff = float(mask.float().mean().item())
            return FlagBlockResult(
                mask=mask, source_tags=tags, warmup=False,
                flag_fraction_total=ff,
            )

    ctx_rfi.rfi_flagger = _FixedAntFlagger()                                # type: ignore[assignment]
    out_rfi = process_block(raw, ctx=ctx_rfi, block_n=1)
    mag_rfi = torch.abs(out_rfi.gridded_minus_sky).sum().item()
    # Ant 5 is in the core (idx < 82) → killing it removes 81 cross-bls
    # × NCHAN cells; expect a ~5-10% reduction in total grid magnitude.
    assert mag_rfi < mag_ref, (
        f"flagged-ant zero-fill should reduce grid magnitude; "
        f"mag_ref={mag_ref:.3e}, mag_rfi={mag_rfi:.3e}"
    )
    assert (mag_ref - mag_rfi) / mag_ref > 0.005, (
        "flagged ant should reduce grid magnitude by >0.5%"
    )


# ---------------------------------------------------------------------------
# Pluggable stages — no-op contract
# ---------------------------------------------------------------------------


def test_noop_coarse_dm_adds_unit_dm_axis() -> None:
    stub = NoOpCoarseDM()
    cube = torch.complex(torch.ones(2, 8), torch.zeros(2, 8))
    out = stub.dedisperse(cube, block_n=1, chgroup=0)
    assert out.shape == (1, 2, 8)
    assert torch.allclose(out[0], cube)


def test_noop_stage2_fifo_evicts_immediately() -> None:
    stub = NoOpStage2Fifo()
    cube = torch.zeros(1, 2, 4)
    evicted = stub.push(cube, block_n=1)
    assert len(evicted) == 1
    assert evicted[0] is cube


def test_noop_transport_tx_returns_zero() -> None:
    stub = NoOpTransportTx()
    n = stub.transmit([torch.zeros(1)], block_n=1, rfi_warming_up=False)
    assert n == 0


# ---------------------------------------------------------------------------
# Wiring sanity — pluggable stages chained via process_block
# ---------------------------------------------------------------------------


def test_process_block_calls_pluggable_stages_with_expected_shapes() -> None:
    """Verify the orchestrator passes the gridded cube through each
    stage with shapes the protocols promise.
    """
    seen: dict[str, object] = {}

    class _RecordingDedisp:
        def dedisperse(self, gridded, *, block_n, chgroup):
            seen["dedisp_in"] = tuple(gridded.shape)
            seen["dedisp_block_n"] = block_n
            seen["dedisp_chgroup"] = chgroup
            return gridded.unsqueeze(0)

    class _RecordingFifo:
        def push(self, dedispersed, *, block_n):
            seen["fifo_in"] = tuple(dedispersed.shape)
            seen["fifo_block_n"] = block_n
            return [dedispersed]

    class _RecordingTx:
        def transmit(self, cubes_for_tx, *, block_n, rfi_warming_up):
            seen["tx_n_cubes"] = len(cubes_for_tx)
            seen["tx_block_n"] = block_n
            seen["tx_rfi_warmup"] = rfi_warming_up
            return len(cubes_for_tx)

    cfg = _make_cfg()
    e, n = _synth_antpos()
    core_mask = _build_core_baseline_mask(n_core=82)
    ctx = build_context(
        cfg, device=torch.device("cpu"),
        antpos_e=e, antpos_n=n,
        is_core_baseline_mask=core_mask,
        coarse_dm=_RecordingDedisp(),
        stage2_fifo=_RecordingFifo(),
        transport_tx=_RecordingTx(),
    )
    raw = _synthetic_fada_block()
    out = process_block(raw, ctx=ctx, block_n=42)

    n_fv = ctx.kernel.n_fast_vis_per_full_block
    n_filled = ctx.gridder.pattern.n_filled
    assert seen["dedisp_in"] == (n_fv, n_filled)
    assert seen["dedisp_block_n"] == 42
    assert seen["dedisp_chgroup"] == cfg.chgroup
    assert seen["fifo_in"] == (1, n_fv, n_filled)                           # +DM axis
    assert seen["fifo_block_n"] == 42
    assert seen["tx_n_cubes"] == 1
    assert seen["tx_block_n"] == 42
    assert seen["tx_rfi_warmup"] is False                                   # RFI disabled in cfg
    assert out.n_tx == 1


# ---------------------------------------------------------------------------
# F18 + F20 + F21 composition (point-source recovery in dirty image)
# ---------------------------------------------------------------------------


def test_F24_pipeline_composes_grid_consistent_with_chunk2b_spine() -> None:
    """Same synthetic raw + same cal=None + same kernel cadence → the
    pre-grid Stokes-I tensor produced by the chunk-2b spine must be
    bit-identical to what chunk-4 feeds into the gridder. Pinning this
    cross-module composition prevents future drift in the
    spine-vs-integration agreement.

    Implementation: re-import the chunk-2b ``compute_block`` and run
    it with the same kernel; chunk-4's process_block exposes its
    pre-grid result indirectly by routing through a recording
    gridder stub that captures the Stokes-I tensor (via wrapping the
    real ``compute`` method).
    """
    from dsart.services.corr_fast_compute import compute_block as cb_2b

    cfg = _make_cfg()
    ctx = _build_test_context(cfg)
    raw = _synthetic_fada_block()

    # Spine reference.
    vis_2b = cb_2b(raw, kernel=ctx.kernel, cal=None,
                   voltage_dtype=ctx.voltage_dtype)

    # Chunk-4 path: capture the pre-grid Stokes-I tensor.
    captured: dict[str, torch.Tensor] = {}
    real_compute = ctx.gridder.compute

    def _recording(vis_stokes_i):
        captured["pre_grid"] = vis_stokes_i.clone()
        return real_compute(vis_stokes_i)

    ctx.gridder.compute = _recording                                        # type: ignore[assignment]

    process_block(raw, ctx=ctx, block_n=1)

    assert "pre_grid" in captured
    assert captured["pre_grid"].shape == vis_2b.shape
    assert torch.allclose(captured["pre_grid"], vis_2b, atol=1e-3, rtol=1e-3), (
        "chunk-4 integration pre-grid Stokes-I tensor must match the "
        "chunk-2b spine output for the same raw input + kernel + no-cal "
        "config — drift here means F18/F21 sign-conventions are at risk."
    )


# ---------------------------------------------------------------------------
# F31b: streamed kernel + Stokes-I chunking inside process_block
# ---------------------------------------------------------------------------


class TestF31bStreaming:
    """F31b: per-block kernel + Stokes-I streaming is bit-identical to un-chunked.

    F31b adds an inner ``n_fv_chunk`` slab loop in :func:`process_block`
    so the cfp32 ``(n_fv_slab, NBASE, NCHAN, NPOL)`` ``compute_split``
    intermediate stays bounded (~256 MB target) instead of growing to
    ~14 GB at the production ``t_int_fast_native=8`` cadence. The fp16
    matmuls per slab use the same inputs as the un-chunked path so the
    end-to-end gridded output must be bit-identical between
    ``cfg.n_fv_chunk=None`` (auto), explicit chunk sizes, and the
    legacy "all in one slab" behaviour.
    """

    @pytest.mark.parametrize("n_fv_chunk", [1, 2, 4, 8, 16])
    def test_chunked_equals_unchunked(self, n_fv_chunk):
        # t_int_fast_native=32 → packets_per_fast_vis=16 →
        # 2048 / 16 = 128 fast-vis tiles per block.
        cfg_full = _make_cfg(t_int_fast_native=32, n_fv_chunk=128)
        ctx_full = _build_test_context(cfg_full)
        raw = _synthetic_fada_block()
        out_full = process_block(raw, ctx=ctx_full, block_n=1)

        cfg_ch = _make_cfg(t_int_fast_native=32, n_fv_chunk=n_fv_chunk)
        ctx_ch = _build_test_context(cfg_ch)
        out_ch = process_block(raw, ctx=ctx_ch, block_n=1)

        assert out_full.gridded_minus_sky.shape == out_ch.gridded_minus_sky.shape
        torch.testing.assert_close(
            out_ch.gridded_minus_sky,
            out_full.gridded_minus_sky,
            rtol=0,
            atol=0,
        )

    def test_default_n_fv_chunk_auto_yields_valid_output(self):
        """``cfg.n_fv_chunk=None`` ⇒ auto-pick streams the block end-to-end."""
        cfg = _make_cfg(t_int_fast_native=32)
        ctx = _build_test_context(cfg)
        raw = _synthetic_fada_block()
        out_auto = process_block(raw, ctx=ctx, block_n=1)
        assert out_auto.gridded_minus_sky is not None
        assert out_auto.gridded_minus_sky.shape == (
            ctx.kernel.n_fast_vis_per_full_block,
            ctx.gridder.pattern.n_filled,
        )
        assert out_auto.gridded_minus_sky.dtype == torch.complex64

    def test_auto_matches_explicit_full_block(self):
        """``n_fv_chunk=None`` (auto) ≡ ``n_fv_chunk=n_fv_total``."""
        cfg_auto = _make_cfg(t_int_fast_native=32)
        ctx_auto = _build_test_context(cfg_auto)
        raw = _synthetic_fada_block()
        out_auto = process_block(raw, ctx=ctx_auto, block_n=1)

        cfg_full = _make_cfg(t_int_fast_native=32, n_fv_chunk=128)
        ctx_full = _build_test_context(cfg_full)
        out_full = process_block(raw, ctx=ctx_full, block_n=1)

        torch.testing.assert_close(
            out_auto.gridded_minus_sky,
            out_full.gridded_minus_sky,
            rtol=0,
            atol=0,
        )

    def test_rejects_zero_chunk(self):
        cfg = _make_cfg(t_int_fast_native=32, n_fv_chunk=0)
        ctx = _build_test_context(cfg)
        raw = _synthetic_fada_block()
        with pytest.raises(ValueError, match="n_fv_chunk"):
            process_block(raw, ctx=ctx, block_n=1)

    def test_chunk_larger_than_total_clamped(self):
        """``n_fv_chunk > n_fv_total`` is clamped to ``n_fv_total`` (no error)."""
        # 128 fast-vis tiles total; ask for a slab of 256 → clamped to 128.
        cfg = _make_cfg(t_int_fast_native=32, n_fv_chunk=256)
        ctx = _build_test_context(cfg)
        raw = _synthetic_fada_block()
        out = process_block(raw, ctx=ctx, block_n=1)
        assert out.gridded_minus_sky is not None


# ---------------------------------------------------------------------------
# RT Phase 3: fused Stokes-I + chan-sum compute_split in process_block
# ---------------------------------------------------------------------------


class TestRTPhase3FusedComputeSplit:
    """RT Phase 3: when ``cfg.chan_sum_factor > 1`` and ``cfg.n_fv_chunk
    is None``, ``process_block`` calls ``compute_split(fuse_stokes_i=True,
    chan_sum_factor=K)`` once per block and skips the F31b OUTER chunk
    loop. The resulting summed-channel Stokes-I cube must be bit-
    identical to the legacy F31b path that pins ``cfg.n_fv_chunk`` and
    runs the per-slab ``stokes_i_pol_sum`` + ``reshape().sum()`` pipeline.

    F31a's INTERNAL slab chunking (inside ``compute_split``) is gated on
    the same fp16 V_real budget in either path, so the per-slab fp16
    matmul inputs are byte-identical.
    """

    @pytest.mark.parametrize(
        ("t_int", "chan_sum_factor", "legacy_n_fv_chunk"),
        [
            (32, 8, 128),     # 128 fv tiles, K=8 (production-like)
            (32, 4, 128),
            (32, 2, 128),
            (32, 8, 16),      # legacy path with explicit small chunks
            # Note: heavier rows (n_fv_chunk=1 with 128-tile blocks, or
            # the production t_int_fast_native=8 cadence with 512 tiles)
            # are exercised at the kernel level by
            # tests/test_fast_corr_kernel.py::TestComputeSplitFusedStokesI;
            # running both legacy + fused process_block on CPU at those
            # shapes adds no coverage beyond the per-kernel test.
        ],
    )
    def test_fused_path_bit_identical_to_legacy_streaming(
        self, t_int, chan_sum_factor, legacy_n_fv_chunk,
    ) -> None:
        # Fused path: cfg.n_fv_chunk=None ⇒ uses use_fused_path=True
        cfg_fused = _make_cfg(
            t_int_fast_native=t_int,
            chan_sum_factor=chan_sum_factor,
            n_fv_chunk=None,
        )
        ctx_fused = _build_test_context(cfg_fused)
        raw = _synthetic_fada_block()
        out_fused = process_block(raw, ctx=ctx_fused, block_n=1)

        # Legacy path: cfg.n_fv_chunk is pinned ⇒ takes the F31b loop.
        cfg_legacy = _make_cfg(
            t_int_fast_native=t_int,
            chan_sum_factor=chan_sum_factor,
            n_fv_chunk=legacy_n_fv_chunk,
        )
        ctx_legacy = _build_test_context(cfg_legacy)
        out_legacy = process_block(raw, ctx=ctx_legacy, block_n=1)

        assert out_fused.gridded_minus_sky.shape == out_legacy.gridded_minus_sky.shape
        assert out_fused.gridded_minus_sky.dtype == out_legacy.gridded_minus_sky.dtype
        # RT Phase 6 (fold t_sub into K + delay fp32 cast in compute_split)
        # changed where the fp32 cast lands in compute_split, so the fused
        # path is no longer bit-identical to the F31b legacy path; it is
        # fp16-ULP-equivalent (atol ≈ 1 fp16 ULP, rtol ≈ 1e-6).
        # Same tolerance relaxation already applied in commits 8ccf41f /
        # 984eab5 to the slow-vs-fast tolerance test; mirroring here.
        torch.testing.assert_close(
            out_fused.gridded_minus_sky,
            out_legacy.gridded_minus_sky,
            rtol=1e-5,
            atol=1e-4,
            msg=lambda m: (
                f"Phase 3 fused (cfp32, fused) != F31b legacy (pinned "
                f"n_fv_chunk={legacy_n_fv_chunk}, K={chan_sum_factor}, "
                f"t_int={t_int}): {m}"
            ),
        )

    def test_fused_path_disabled_when_chan_sum_is_one(self) -> None:
        """Phase-3 fast path only fires when chan_sum_factor > 1."""
        cfg = _make_cfg(t_int_fast_native=32, chan_sum_factor=1)
        ctx = _build_test_context(cfg)
        raw = _synthetic_fada_block()
        out = process_block(raw, ctx=ctx, block_n=1)
        # Pinned-chunk legacy path equivalence (F31b regression).
        cfg_pin = _make_cfg(
            t_int_fast_native=32, chan_sum_factor=1, n_fv_chunk=128,
        )
        ctx_pin = _build_test_context(cfg_pin)
        out_pin = process_block(raw, ctx=ctx_pin, block_n=1)
        torch.testing.assert_close(
            out.gridded_minus_sky, out_pin.gridded_minus_sky,
            rtol=0, atol=0,
        )

    def test_fused_path_disabled_when_n_fv_chunk_pinned(self) -> None:
        """User pinning ``cfg.n_fv_chunk`` keeps the legacy F31b path
        even when ``chan_sum_factor > 1`` (bench overrides honored)."""
        cfg = _make_cfg(
            t_int_fast_native=32, chan_sum_factor=8, n_fv_chunk=8,
        )
        ctx = _build_test_context(cfg)
        raw = _synthetic_fada_block()
        out = process_block(raw, ctx=ctx, block_n=1)
        # The fused path with no pin has to be bit-identical to this.
        cfg_auto = _make_cfg(
            t_int_fast_native=32, chan_sum_factor=8, n_fv_chunk=None,
        )
        ctx_auto = _build_test_context(cfg_auto)
        out_auto = process_block(raw, ctx=ctx_auto, block_n=1)
        # See test_fused_path_bit_identical_to_legacy_streaming above for
        # the RT Phase 6 fp16-ULP tolerance rationale.
        torch.testing.assert_close(
            out.gridded_minus_sky, out_auto.gridded_minus_sky,
            rtol=1e-5, atol=1e-4,
        )


# ---------------------------------------------------------------------------
# RT Phase 4: 2-stream / 2-slot ring-buffer pipeliner bit-identity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="BlockPipeliner requires a CUDA device (h01 GPU)",
)
class TestRTPhase4Pipeliner:
    @pytest.fixture(autouse=True)
    def _clear_host_pin_registry(self):
        # RT Phase 7 (host_pin.py) caches cudaHostRegister bindings via
        # weakref.finalize on the numpy base buffer. Under pytest the
        # parametrised cases mint a fresh ~288 MB buffer per call and
        # rely on Python GC to fire the finalizer; pytest holds enough
        # frame references that the finalizers don't run promptly, so
        # by the 4th parametrisation (~3 GB pinned cumulative) the
        # next torch.as_tensor(arr, device=cuda) hits
        # cudaErrorInvalidArgument. Force-clear the registry between
        # tests so each case starts from a clean pinning state.
        import gc
        from dsart.services import host_pin
        host_pin.unregister_all()
        gc.collect()
        torch.cuda.empty_cache()
        yield
        host_pin.unregister_all()
        gc.collect()
        torch.cuda.empty_cache()

    """RT Phase 4: ``BlockPipeliner`` is numerically equivalent to a
    sequential loop over :func:`process_block` on the GPU.

    The pipeline issues per-block stream-A (corr) work and stream-B
    (dedisp + gridder) work back-to-back; cross-stream events ensure
    stream B reads the same vis_stokes_i bytes that the default-
    stream sequential path would. The static-sky EMA, stage2 fifo,
    and ``Stage1MultiDMCoarseDM`` sliding window are all updated in
    block order on stream B's serialized queue, so stateful subsystems
    see the same per-block update sequence.

    Tolerance
    =========

    The gridder uses ``torch.index_add_`` which is implemented as
    atomic float32 adds on CUDA; the per-cell reduction order is
    determined by GPU thread scheduling, which is **not** deterministic
    across stream contexts (sequential default-stream vs pipelined
    non-default streams). Per the existing Phase 2 contract (kernel
    test ``test_chunked_equals_unchunked`` is bit-identical only on
    CPU), we test for ULP-level numerical agreement (``rtol=1e-5,
    atol=1e-4``) on GPU rather than byte-identity.

    Skipped on CPU because :class:`BlockPipeliner` requires CUDA
    (multiple stream usage). The full integration test on h01 GPU
    pins both per-block ``gridded_minus_sky`` (within tolerance)
    and the ``n_tx`` counter against the sequential path.
    """

    @pytest.mark.parametrize("n_blocks", [1, 2, 3, 4])
    def test_pipelined_equals_sequential(self, n_blocks: int) -> None:
        device = torch.device("cuda")
        cfg = _make_cfg(t_int_fast_native=32, chan_sum_factor=8)
        antpos_e, antpos_n = _synth_antpos(seed=42)
        core_mask = _build_core_baseline_mask(n_core=82)

        raws = [
            _synthetic_fada_block(seed=20260505 + i)
            for i in range(n_blocks)
        ]

        # Sequential reference. Run on a fresh ctx; tear down + empty
        # the allocator cache before building the pipelined ctx so
        # we don't keep two ctx-worth of working memory live (the
        # 2080Ti's 11 GB budget can't fit two simultaneous compute_split
        # working sets).
        ctx_seq = build_context(
            cfg, device=device,
            antpos_e=antpos_e, antpos_n=antpos_n,
            is_core_baseline_mask=core_mask,
        )
        outs_seq: list[IntegrationOutput] = []
        for i, raw in enumerate(raws):
            out = process_block(raw, ctx=ctx_seq, block_n=i + 1)
            # Move the result to CPU so we can free the GPU ctx without
            # losing the per-block reference for comparison.
            outs_seq.append(
                IntegrationOutput(
                    gridded_minus_sky=out.gridded_minus_sky.detach().cpu(),
                    rfi=out.rfi,
                    n_tx=out.n_tx,
                    block_n=out.block_n,
                )
            )
        del ctx_seq, out
        torch.cuda.empty_cache()

        # Pipelined run on a fresh ctx (n_buffers=2 → 2-block latency)
        ctx_pip = build_context(
            cfg, device=device,
            antpos_e=antpos_e, antpos_n=antpos_n,
            is_core_baseline_mask=core_mask,
        )
        outs_pip = process_blocks_pipelined(
            raws, ctx=ctx_pip, n_buffers=2, block_n_start=1,
        )

        assert len(outs_pip) == len(outs_seq) == n_blocks

        for i in range(n_blocks):
            seq = outs_seq[i]
            pip = outs_pip[i]
            assert pip.block_n == seq.block_n, (
                f"block {i}: pipelined block_n={pip.block_n} != "
                f"seq block_n={seq.block_n}"
            )
            assert pip.n_tx == seq.n_tx, (
                f"block {i}: pipelined n_tx={pip.n_tx} != seq "
                f"n_tx={seq.n_tx}"
            )
            assert pip.gridded_minus_sky.shape == seq.gridded_minus_sky.shape
            assert pip.gridded_minus_sky.dtype == seq.gridded_minus_sky.dtype
            # ULP-level equivalence: index_add_ atomic-add reduction
            # order is non-deterministic across GPU stream contexts.
            torch.testing.assert_close(
                pip.gridded_minus_sky.cpu(),
                seq.gridded_minus_sky,
                rtol=1e-5, atol=1e-4,
                msg=lambda m: (
                    f"Phase-4 pipelined != Phase-3 sequential for "
                    f"block {i}: {m}"
                ),
            )

    def test_rejects_cpu_context(self) -> None:
        cfg = _make_cfg()
        ctx = _build_test_context(cfg)              # CPU context
        with pytest.raises(ValueError, match="CUDA"):
            BlockPipeliner(ctx)

    def test_rejects_n_buffers_lt_2(self) -> None:
        device = torch.device("cuda")
        cfg = _make_cfg()
        antpos_e, antpos_n = _synth_antpos(seed=42)
        core_mask = _build_core_baseline_mask(n_core=82)
        ctx = build_context(
            cfg, device=device,
            antpos_e=antpos_e, antpos_n=antpos_n,
            is_core_baseline_mask=core_mask,
        )
        with pytest.raises(ValueError, match="n_buffers"):
            BlockPipeliner(ctx, n_buffers=1)


class TestRTPhase5DedispLayout:
    """RT Phase 5: layout-aware fused gather + per-channel scatter is
    numerically equivalent to the legacy uncoalesced gather +
    ``gridder.compute`` scatter (Phase 2).

    The new ``_dedisperse_one_window`` permutes ``vis_stokes_i`` to
    ``(NCHAN_eff, n_fv, NBASE)`` so the per-(c, t') gather reads
    ``NBASE`` contiguous bytes per memory transaction (vs the legacy
    ``(T, B, C)`` layout's stride-NBASE*NCHAN_eff time access). The
    scatter then runs as a per-channel ``index_add_`` into a fused
    ``(T_chunk, n_filled+1, 2)`` fp32 buffer (using
    :func:`torch.view_as_real`), eliminating the per-iteration
    ``.real.contiguous() / .imag.contiguous()`` copies.

    The atomic-add scatter work is unchanged — same source values,
    same target cells — only regrouped by channel. On CPU the
    per-channel reduction order differs from the legacy
    flatten-then-scatter order, so we expect ULP-level (not
    bit-identical) agreement even on the deterministic CPU backend.
    On GPU the index_add is non-deterministic across kernel-launch
    boundaries; same ULP tolerance applies.

    Tested cases:

    * ``test_layout_equals_legacy_cpu`` (single window, chan_sum=1)
    * ``test_layout_equals_legacy_chan_sum_cpu`` (chan_sum=8 — the
      production op-point's reduced-channel pipeline)
    * ``test_layout_equals_legacy_gpu`` (CUDA-only; production op-
      point at small n_grid for fast test runtime)
    * ``test_layout_equals_legacy_through_sliding_window`` (full
      F34 path: emit prev-block slice after a cold-start + a
      block-1 push)
    """

    def _build_stage1_with_dm_plan(
        self,
        *,
        chan_sum_factor: int = 1,
        n_grid: int = 64,
        n_coarse_dm: int = 4,
        sliding_window: bool = False,
        device: torch.device,
    ) -> "Stage1MultiDMCoarseDM":
        """Synthetic Stage1MultiDMCoarseDM with N_coarse_dm trials so
        the dm_chunk_size loop iterates more than once (default
        dm_chunk_size=2 ⇒ ceil(N/2) chunks).

        Uses the same antpos / core-mask as the rest of the test
        module so the gridder pattern matches across builders.
        """
        from dsart.coarse_dm.dm_plan import (
            DMPlan,
            build_chgroup_freq_table_GHz,
            compute_delay_native_samples_table,
        )
        from dsart.grid.kernel import FastVisGridder
        from dsart.grid.sparsity_pattern import build_pattern
        from dsart.common.constants import T_INT_FAST_US_DEFAULT

        e, n = _synth_antpos(seed=42)
        core_mask = _build_core_baseline_mask(n_core=82)
        pattern = build_pattern(
            antpos_e=e, antpos_n=n,
            chgroup=0, dec_deg=53.85, n_grid=n_grid,
            kernel_support=1,
            chan_sum_factor=chan_sum_factor,
            is_core_baseline_mask=core_mask,
        )
        gridder = FastVisGridder.from_pattern(
            pattern, e, n,
            is_core_baseline_mask=core_mask,
            device=device,
        )
        dm_pc_cc = np.linspace(0.0, 200.0, n_coarse_dm, dtype=np.float64)
        chgroup_freqs = build_chgroup_freq_table_GHz()
        table = compute_delay_native_samples_table(dm_pc_cc, chgroup_freqs)
        plan = DMPlan(
            dm_pc_cc=dm_pc_cc,
            n_fine_per_coarse=1,
            t_int_fast_us=float(T_INT_FAST_US_DEFAULT),
            chgroup_freqs_GHz=chgroup_freqs,
            _delay_native_samples_table=table,
        )
        return Stage1MultiDMCoarseDM(
            plan=plan, gridder=gridder, chgroup=0,
            sliding_window=sliding_window,
        )

    def _make_random_vis(
        self,
        *,
        n_fv: int, nch: int, device: torch.device, seed: int,
    ) -> torch.Tensor:
        """Random Stokes-I vis tensor (n_fv, NBASE, nch) cfp32."""
        from dsart.common.constants import NBASE
        torch.manual_seed(seed)
        vis = torch.complex(
            torch.randn(n_fv, NBASE, nch),
            torch.randn(n_fv, NBASE, nch),
        )
        return vis.to(device)

    # Tolerances:
    # The legacy path scatter-adds in flat (b * NCHAN_eff + c) order
    # within each chunk; the new path scatter-adds per channel,
    # accumulating contributions in a different order. For sums of
    # ~10^3 - 10^5 unit-stddev values, fp32 reduction-order produces
    # absolute differences on the order of 1e-4 to 1e-3. We pin
    # rtol=1e-4 atol=1e-3 — large enough to absorb the reorder, small
    # enough that any real algorithm bug (sign flip, off-by-one in
    # bin shifts, wrong cell index) produces O(1)-scale failures.
    _DEDISP_RTOL = 1e-4
    _DEDISP_ATOL = 1e-3

    @pytest.mark.parametrize(
        "n_fv,n_coarse_dm",
        [(64, 4), (96, 6), (128, 8)],
    )
    def test_layout_equals_legacy_cpu(
        self, n_fv: int, n_coarse_dm: int,
    ) -> None:
        """Layout-aware path matches legacy on CPU at chan_sum_factor=1."""
        from dsart.common.constants import NCHAN_PER_CHGROUP
        device = torch.device("cpu")
        stage1 = self._build_stage1_with_dm_plan(
            chan_sum_factor=1, n_grid=64,
            n_coarse_dm=n_coarse_dm, device=device,
        )
        vis = self._make_random_vis(
            n_fv=n_fv, nch=NCHAN_PER_CHGROUP,
            device=device, seed=20260507 + n_fv,
        )
        out_new = stage1._dedisperse_one_window(vis)
        out_legacy = stage1._dedisperse_one_window_legacy(vis)
        torch.testing.assert_close(
            out_new, out_legacy,
            rtol=self._DEDISP_RTOL, atol=self._DEDISP_ATOL,
            msg=lambda m: (
                f"Phase-5 layout dedisp != legacy on CPU "
                f"(n_fv={n_fv}, n_dm={n_coarse_dm}): {m}"
            ),
        )

    def test_layout_equals_legacy_chan_sum_cpu(self) -> None:
        """Layout path matches legacy at chan_sum_factor=8 (production)."""
        from dsart.common.constants import NCHAN_PER_CHGROUP
        device = torch.device("cpu")
        stage1 = self._build_stage1_with_dm_plan(
            chan_sum_factor=8, n_grid=64,
            n_coarse_dm=4, device=device,
        )
        nch_eff = NCHAN_PER_CHGROUP // 8
        vis = self._make_random_vis(
            n_fv=96, nch=nch_eff,
            device=device, seed=20260507,
        )
        out_new = stage1._dedisperse_one_window(vis)
        out_legacy = stage1._dedisperse_one_window_legacy(vis)
        torch.testing.assert_close(
            out_new, out_legacy,
            rtol=self._DEDISP_RTOL, atol=self._DEDISP_ATOL,
            msg=lambda m: (
                f"Phase-5 layout dedisp != legacy "
                f"(chan_sum=8, CPU): {m}"
            ),
        )

    @pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA-only",
    )
    def test_layout_equals_legacy_gpu(self) -> None:
        """Layout path matches legacy on GPU at chan_sum=8 (production)."""
        from dsart.common.constants import NCHAN_PER_CHGROUP
        device = torch.device("cuda")
        stage1 = self._build_stage1_with_dm_plan(
            chan_sum_factor=8, n_grid=64,
            n_coarse_dm=4, device=device,
        )
        nch_eff = NCHAN_PER_CHGROUP // 8
        vis = self._make_random_vis(
            n_fv=96, nch=nch_eff,
            device=device, seed=20260507,
        )
        out_new = stage1._dedisperse_one_window(vis)
        out_legacy = stage1._dedisperse_one_window_legacy(vis)
        torch.testing.assert_close(
            out_new.cpu(), out_legacy.cpu(),
            rtol=self._DEDISP_RTOL, atol=self._DEDISP_ATOL,
            msg=lambda m: (
                f"Phase-5 layout dedisp != legacy on GPU: {m}"
            ),
        )

    def test_layout_equals_legacy_through_sliding_window(self) -> None:
        """Full F34 sliding-window path: emit prev-block slice after
        cold-start + push, layout-aware vs legacy must agree."""
        from dsart.common.constants import NCHAN_PER_CHGROUP
        device = torch.device("cpu")

        # Build TWO independent stage1 instances with identical config so
        # the sliding-window state evolves the same for both — but one
        # uses the new dedisp path, the other monkey-patched to the legacy.
        stage1_new = self._build_stage1_with_dm_plan(
            chan_sum_factor=8, n_grid=64,
            n_coarse_dm=4, sliding_window=True, device=device,
        )
        stage1_legacy = self._build_stage1_with_dm_plan(
            chan_sum_factor=8, n_grid=64,
            n_coarse_dm=4, sliding_window=True, device=device,
        )
        # Force stage1_legacy to use the legacy inner call so all of
        # dedisperse_from_vis (cat / clone / slice) runs identically.
        stage1_legacy._dedisperse_one_window = (
            stage1_legacy._dedisperse_one_window_legacy
        )

        nch_eff = NCHAN_PER_CHGROUP // 8
        n_fv = 64
        vis_0 = self._make_random_vis(
            n_fv=n_fv, nch=nch_eff, device=device, seed=20260507,
        )
        vis_1 = self._make_random_vis(
            n_fv=n_fv, nch=nch_eff, device=device, seed=20260508,
        )
        # Cold start: both should emit zeros.
        z_new = stage1_new.dedisperse_from_vis(vis_0, block_n=0)
        z_legacy = stage1_legacy.dedisperse_from_vis(vis_0, block_n=0)
        assert torch.all(z_new == 0)
        assert torch.all(z_legacy == 0)
        # Block 1: emits dedispersed slice corresponding to block 0.
        out_new = stage1_new.dedisperse_from_vis(vis_1, block_n=1)
        out_legacy = stage1_legacy.dedisperse_from_vis(vis_1, block_n=1)
        torch.testing.assert_close(
            out_new, out_legacy,
            rtol=self._DEDISP_RTOL, atol=self._DEDISP_ATOL,
            msg=lambda m: (
                f"Phase-5 sliding-window emit != legacy: {m}"
            ),
        )


# ---------------------------------------------------------------------------
# F33: chan_sum_factor pipeline
# ---------------------------------------------------------------------------


class TestF33ChanSumFactor:
    """F33: pre-dedispersion 8-channel sum reduces the post-Stokes-I
    cube by ``chan_sum_factor``, the gridder pattern is rebuilt
    against summed-channel band-CENTER frequencies, and the output
    shape stays ``(n_fv, N_filled)``.
    """

    def test_chan_sum_factor_default_is_one(self) -> None:
        """``cfg.chan_sum_factor`` defaults to 1 ⇒ legacy pipeline."""
        cfg = _make_cfg()
        assert cfg.chan_sum_factor == 1
        ctx = _build_test_context(cfg)
        assert ctx.gridder.pattern.chan_sum_factor == 1

    def test_chan_sum_factor_8_runs_end_to_end(self) -> None:
        """``cfg.chan_sum_factor = 8`` ⇒ the gridder pattern gets 48
        effective channels and process_block produces a valid
        ``(n_fv, N_filled)`` cube."""
        cfg = _make_cfg(chan_sum_factor=8)
        ctx = _build_test_context(cfg)
        assert ctx.gridder.pattern.chan_sum_factor == 8
        raw = _synthetic_fada_block()
        out = process_block(raw, ctx=ctx, block_n=1)
        assert out.gridded_minus_sky is not None
        assert out.gridded_minus_sky.dtype == torch.complex64
        n_fv = ctx.kernel.n_fast_vis_per_full_block
        n_filled = ctx.gridder.pattern.n_filled
        assert out.gridded_minus_sky.shape == (n_fv, n_filled)
        # Sanity: the summed pattern's n_filled is ≤ the per-fine
        # pattern's n_filled (fewer (u, v) cells when channels collapse).
        cfg_ref = _make_cfg(chan_sum_factor=1)
        ctx_ref = _build_test_context(cfg_ref)
        assert (
            ctx.gridder.pattern.n_filled <= ctx_ref.gridder.pattern.n_filled
        )

    def test_chan_sum_factor_invalid(self) -> None:
        """Non-divisor of NCHAN_PER_CHGROUP fails at build_pattern."""
        cfg = _make_cfg(chan_sum_factor=7)
        with pytest.raises(ValueError, match="does not divide"):
            _build_test_context(cfg)


# ---------------------------------------------------------------------------
# F34: 2-block sliding-window stage-1 dedispersion
# ---------------------------------------------------------------------------


class TestF34SlidingWindow:
    """F34: ``Stage1MultiDMCoarseDM.sliding_window=True`` keeps a K=2
    ring buffer so cross-block pulses are fully resolved at high DM
    (max intra-chgroup delay ~480 fast-vis bins at DM=3000 pc/cc,
    t_int_fast_native=8 ≈ 1 block).
    """

    def _make_stage1(
        self, sliding_window: bool, *, n_chan: int = 4,
    ) -> tuple[Stage1MultiDMCoarseDM, "FastVisGridder"]:
        """Build a tiny Stage1MultiDMCoarseDM with a synthetic 1-DM-trial
        plan + 4-ant gridder so the test runs in well under a second.
        """
        # Synthetic 4-ant pattern + gridder (mirrors test_fast_vis_gridder).
        from dsart.coarse_dm.dm_plan import (
            DMPlan,
            build_chgroup_freq_table_GHz,
            compute_delay_native_samples_table,
        )
        from dsart.grid.kernel import FastVisGridder
        from dsart.grid.sparsity_pattern import build_pattern
        from dsart.common.constants import T_INT_FAST_US_DEFAULT, NCHAN_PER_CHGROUP

        e, n = _synth_antpos()
        core_mask = _build_core_baseline_mask(n_core=82)
        pattern = build_pattern(
            antpos_e=e, antpos_n=n,
            chgroup=0, dec_deg=53.85, n_grid=64,
            kernel_support=1, is_core_baseline_mask=core_mask,
        )
        gridder = FastVisGridder.from_pattern(
            pattern, e, n,
            is_core_baseline_mask=core_mask,
            device=torch.device("cpu"),
        )
        # DMPlan with two trials (DM=0 + small) so n_dm > 1.
        coarse_dm = np.asarray([0.0, 50.0], dtype=np.float64)
        chgroup_freqs = build_chgroup_freq_table_GHz()
        table = compute_delay_native_samples_table(coarse_dm, chgroup_freqs)
        plan = DMPlan(
            dm_pc_cc=coarse_dm,
            n_fine_per_coarse=1,
            t_int_fast_us=float(T_INT_FAST_US_DEFAULT),
            chgroup_freqs_GHz=chgroup_freqs,
            _delay_native_samples_table=table,
        )
        stage1 = Stage1MultiDMCoarseDM(
            plan=plan, gridder=gridder, chgroup=0,
            sliding_window=sliding_window,
        )
        return stage1, gridder

    def test_sliding_window_off_is_legacy(self) -> None:
        """``sliding_window=False`` ⇒ bit-identical to pre-F34 path."""
        stage1, gridder = self._make_stage1(sliding_window=False)
        n_fv = 64
        n_filled = gridder.pattern.n_filled
        torch.manual_seed(20260507)
        vis = torch.complex(
            torch.randn(n_fv, NANTS * (NANTS + 1) // 2,
                        NCHAN_PER_CHGROUP),
            torch.randn(n_fv, NANTS * (NANTS + 1) // 2,
                        NCHAN_PER_CHGROUP),
        )
        out = stage1.dedisperse_from_vis(vis, block_n=0)
        assert out.shape == (
            stage1.n_dm, stage1.t_dedisp_for(n_fv), n_filled,
        )
        # Same call again with the same input → identical result
        # (no hidden state in the legacy path).
        out2 = stage1.dedisperse_from_vis(vis, block_n=1)
        torch.testing.assert_close(out, out2, rtol=0, atol=0)

    def test_sliding_window_first_call_emits_zeros(self) -> None:
        """First call (cold start) returns an all-zero cube of the
        prev-block shape ``(n_dm, n_fv, n_filled)``."""
        stage1, gridder = self._make_stage1(sliding_window=True)
        n_fv = 64
        n_filled = gridder.pattern.n_filled
        torch.manual_seed(20260508)
        vis = torch.complex(
            torch.randn(n_fv, NANTS * (NANTS + 1) // 2,
                        NCHAN_PER_CHGROUP),
            torch.randn(n_fv, NANTS * (NANTS + 1) // 2,
                        NCHAN_PER_CHGROUP),
        )
        out = stage1.dedisperse_from_vis(vis, block_n=0)
        assert out.shape == (stage1.n_dm, n_fv, n_filled)
        assert torch.all(out == 0)
        # State: prev is now `vis`.
        assert stage1._prev_vis_stokes_i is not None
        assert stage1._prev_block_n == 0

    def test_sliding_window_emits_prev_block(self) -> None:
        """After the cold start, dedisperse_from_vis emits the
        dedispersed PREVIOUS block. At DM=0 (no shift) and with
        ``vis_block_1`` ≠ 0, the emitted output should equal the
        legacy single-block dedispersion of ``vis_block_0`` (since
        DM=0 stage-1 shifts are all zero, so joining two blocks
        and slicing [0:n_fv] equals dedispersing block_0 alone).
        """
        sw_stage1, gridder = self._make_stage1(sliding_window=True)
        legacy_stage1, _ = self._make_stage1(sliding_window=False)
        # Pick the DM=0 trial only so the slicing collapses to a
        # block-aligned identity. The DM=50 trial has small bin
        # shifts that will differ between sliding+legacy by the
        # cross-block contribution from block_1.
        sw_stage1._dm_idx_iter = np.asarray([0], dtype=np.int64)
        legacy_stage1._dm_idx_iter = np.asarray([0], dtype=np.int64)
        # Reset the t_dedisp cache because we mutated _dm_idx_iter.
        sw_stage1._t_dedisp_cache.clear()
        legacy_stage1._t_dedisp_cache.clear()

        n_fv = 64
        torch.manual_seed(20260509)
        vis_0 = torch.complex(
            torch.randn(n_fv, NANTS * (NANTS + 1) // 2,
                        NCHAN_PER_CHGROUP),
            torch.randn(n_fv, NANTS * (NANTS + 1) // 2,
                        NCHAN_PER_CHGROUP),
        )
        vis_1 = torch.complex(
            torch.randn(n_fv, NANTS * (NANTS + 1) // 2,
                        NCHAN_PER_CHGROUP),
            torch.randn(n_fv, NANTS * (NANTS + 1) // 2,
                        NCHAN_PER_CHGROUP),
        )
        # Sliding-window: cold-start absorbs block 0, second call
        # emits block-0 dedispersed (because DM=0 → no shift).
        out_zero = sw_stage1.dedisperse_from_vis(vis_0, block_n=0)
        assert torch.all(out_zero == 0)
        out_block0 = sw_stage1.dedisperse_from_vis(vis_1, block_n=1)
        # Legacy: dedisperse vis_0 alone.
        legacy_out_block0 = legacy_stage1.dedisperse_from_vis(
            vis_0, block_n=0,
        )
        # Sliding-window output is shape (1, n_fv, n_filled);
        # legacy is (1, t_dedisp(n_fv), n_filled). At DM=0 the
        # max bin shift is 0, so t_dedisp(n_fv) = n_fv and the
        # slicing matches.
        assert out_block0.shape == legacy_out_block0.shape
        torch.testing.assert_close(
            out_block0, legacy_out_block0, rtol=0, atol=0,
        )

    def test_sliding_window_rejects_block_size_mismatch(self) -> None:
        """Variable block sizes break the sliding-window contract."""
        stage1, _ = self._make_stage1(sliding_window=True)
        n_fv_a = 64
        vis_a = torch.complex(
            torch.zeros(n_fv_a, NANTS * (NANTS + 1) // 2, NCHAN_PER_CHGROUP),
            torch.zeros(n_fv_a, NANTS * (NANTS + 1) // 2, NCHAN_PER_CHGROUP),
        )
        stage1.dedisperse_from_vis(vis_a, block_n=0)                   # cold start
        n_fv_b = 32
        vis_b = torch.complex(
            torch.zeros(n_fv_b, NANTS * (NANTS + 1) // 2, NCHAN_PER_CHGROUP),
            torch.zeros(n_fv_b, NANTS * (NANTS + 1) // 2, NCHAN_PER_CHGROUP),
        )
        with pytest.raises(ValueError, match="prev block n_fv"):
            stage1.dedisperse_from_vis(vis_b, block_n=1)


# ---------------------------------------------------------------------------
# F28: cell_lambda_mode plumbing
# ---------------------------------------------------------------------------


class TestF28CellLambdaMode:
    """F28: ``cfg.cell_lambda_mode`` controls how :func:`build_pattern`
    picks the per-cell λ-extent. ``"common"`` (new default) shares one
    cell scale across all chgroups so a fixed (l, m) source lands at
    the same image pixel everywhere; ``"per_chgroup"`` (legacy)
    auto-fits per chgroup and drifts as the column-offset bench shows.
    """

    def test_common_mode_yields_same_cell_lambda_across_chgroups(self) -> None:
        """The whole point of F28: common cell_lambda is identical
        for every chgroup."""
        e, n = _synth_antpos(seed=42)
        core_mask = _build_core_baseline_mask(n_core=82)
        cell_lambdas = []
        for cg in (0, 7, 15):
            cfg = _make_cfg(
                chgroup=cg, cell_lambda_mode="common",
            )
            ctx = build_context(
                cfg, device=torch.device("cpu"),
                antpos_e=e, antpos_n=n,
                is_core_baseline_mask=core_mask,
            )
            cell_lambdas.append(float(ctx.gridder.pattern.cell_lambda))
        # Bit-equal across chgroups (top-of-band reference is
        # chgroup-independent + the antpos/mask are shared).
        assert cell_lambdas[0] == cell_lambdas[1] == cell_lambdas[2]

    def test_per_chgroup_mode_yields_distinct_cell_lambdas(self) -> None:
        """Legacy ``per_chgroup`` mode: each chgroup's ``cell_lambda``
        is auto-fit to its own band, so they differ."""
        e, n = _synth_antpos(seed=42)
        core_mask = _build_core_baseline_mask(n_core=82)
        cl_chg0 = float(build_context(
            _make_cfg(chgroup=0, cell_lambda_mode="per_chgroup"),
            device=torch.device("cpu"),
            antpos_e=e, antpos_n=n,
            is_core_baseline_mask=core_mask,
        ).gridder.pattern.cell_lambda)
        cl_chg15 = float(build_context(
            _make_cfg(chgroup=15, cell_lambda_mode="per_chgroup"),
            device=torch.device("cpu"),
            antpos_e=e, antpos_n=n,
            is_core_baseline_mask=core_mask,
        ).gridder.pattern.cell_lambda)
        # Top-of-band (chg 0) → larger cell_lambda; bottom-of-band
        # (chg 15) → smaller. Spread matches NU_TOP/NU_BOT ratio.
        assert cl_chg0 > cl_chg15
        assert cl_chg0 / cl_chg15 > 1.10                              # ≥ 10% spread

    def test_common_vs_per_chgroup_differ_for_non_top_chgroup(self) -> None:
        """For chgroup 0 the two modes should give the same cell_lambda
        (the auto-fit IS the top-of-band value), but for chgroup 15
        the F28 common mode is LARGER than the per-chgroup auto-fit."""
        e, n = _synth_antpos(seed=42)
        core_mask = _build_core_baseline_mask(n_core=82)

        def cell_lambda(cg: int, mode: str) -> float:
            return float(build_context(
                _make_cfg(chgroup=cg, cell_lambda_mode=mode),
                device=torch.device("cpu"),
                antpos_e=e, antpos_n=n,
                is_core_baseline_mask=core_mask,
            ).gridder.pattern.cell_lambda)

        cl_chg0_common = cell_lambda(0, "common")
        cl_chg0_per = cell_lambda(0, "per_chgroup")
        # Top-of-chgroup-0 frequency = top-of-band ⇒ values match.
        assert cl_chg0_common == pytest.approx(cl_chg0_per, rel=1e-9)
        cl_chg15_common = cell_lambda(15, "common")
        cl_chg15_per = cell_lambda(15, "per_chgroup")
        # F28 common is sized to top-of-band (largest baseline-in-λ
        # of the band), so it's strictly larger than the chgroup-15
        # auto-fit (lower frequency ⇒ smaller |u|, |v| in λ).
        assert cl_chg15_common > cl_chg15_per

    def test_common_mode_is_default(self) -> None:
        cfg = FastIntegrationConfig(chgroup=0, obs_dec_rad=math.radians(53.85))
        assert cfg.cell_lambda_mode == "common"

    def test_invalid_mode_raises(self) -> None:
        e, n = _synth_antpos(seed=42)
        core_mask = _build_core_baseline_mask(n_core=82)
        cfg = _make_cfg(cell_lambda_mode="bogus")
        with pytest.raises(ValueError, match="cell_lambda_mode"):
            build_context(
                cfg, device=torch.device("cpu"),
                antpos_e=e, antpos_n=n,
                is_core_baseline_mask=core_mask,
            )

    def test_pattern_id_differs_between_modes_for_low_chgroup(self) -> None:
        """``pattern_id`` folds in the resolved ``cell_lambda`` (F28),
        so two patterns with different cell scales for the same
        chgroup must have different ``pattern_id``s."""
        e, n = _synth_antpos(seed=42)
        core_mask = _build_core_baseline_mask(n_core=82)
        ctx_common = build_context(
            _make_cfg(chgroup=15, cell_lambda_mode="common"),
            device=torch.device("cpu"),
            antpos_e=e, antpos_n=n,
            is_core_baseline_mask=core_mask,
        )
        ctx_per = build_context(
            _make_cfg(chgroup=15, cell_lambda_mode="per_chgroup"),
            device=torch.device("cpu"),
            antpos_e=e, antpos_n=n,
            is_core_baseline_mask=core_mask,
        )
        assert (
            int(ctx_common.gridder.pattern.pattern_id)
            != int(ctx_per.gridder.pattern.pattern_id)
        )


# ---------------------------------------------------------------------------
# M7.4 Phase 6: voltage-domain online signal injection wiring
#
# These tests pin the corr_fast → OnlineInjector hook itself. The
# physics-grade dispersion / phasor / fluence tests live in
# tests/test_online_injector.py; here we only assert that the wiring
# from FastIntegrationConfig → IntegrationContext → _process_block_corr_phase
# is correct.
# ---------------------------------------------------------------------------


from dsart.inject.online import InjectionConfig
from dsart.services.corr_fast_integration import _process_block_corr_phase


def _phase6_inject_cfg(*, inj_id: str = "phase6_test_v1") -> InjectionConfig:
    """One sensible injection config for the wiring tests.

    Mid-band DM (200 pc/cc), boresight (l=m=0) so phasor=1 across the
    band (the gridder still uses the synthetic antpos for the cell-λ
    pin), 1 ms width (~30 native samples), fluence 50 Jy·ms, peak at
    specnum=4096 (= block 2 if NPACKETS_PER_BLOCK=2048).
    """
    return InjectionConfig(
        inj_id=inj_id,
        l_rad=0.0,
        m_rad=0.0,
        dm_pc_cm3=200.0,
        fluence_jy_ms=50.0,
        width_samples=32,
        profile="gaussian",
        apply_at_specnum=4096,
    )


def test_phase6_build_context_no_injector_when_configs_empty() -> None:
    """Default cfg ⇒ ctx.injector is None ⇒ zero hot-path overhead.

    Sanity-pins the M7.4 Phase 6 default-off behaviour: gate-soak runs
    that don't pass --inject-spec must not pay the OnlineInjector
    construction or per-block apply cost.
    """
    cfg = _make_cfg()
    assert cfg.inject_configs == ()
    ctx = _build_test_context(cfg)
    assert ctx.injector is None


def test_phase6_build_context_builds_injector_from_configs() -> None:
    """Non-empty inject_configs ⇒ injector built, pending queue
    populated, dtype/device match the integration context.
    """
    inj = _phase6_inject_cfg()
    cfg = _make_cfg(inject_configs=(inj,))
    ctx = _build_test_context(cfg)

    assert ctx.injector is not None
    assert list(ctx.injector.pending.keys()) == [inj.inj_id]
    assert ctx.injector.chgroup == int(cfg.chgroup)
    assert ctx.injector.dtype == ctx.voltage_dtype
    assert torch.device(ctx.injector.device) == torch.device("cpu")


def test_phase6_build_context_accepts_multiple_configs() -> None:
    """Phase 6 supports >1 simultaneous injection (multiple
    --inject-spec). Tests that all are queued."""
    a = _phase6_inject_cfg(inj_id="phase6_test_a")
    b = _phase6_inject_cfg(inj_id="phase6_test_b")
    cfg = _make_cfg(inject_configs=(a, b))
    ctx = _build_test_context(cfg)
    assert ctx.injector is not None
    assert set(ctx.injector.pending.keys()) == {a.inj_id, b.inj_id}


def test_phase6_inject_modifies_voltages_in_corr_phase() -> None:
    """End-to-end wiring pin: at the block whose native window
    overlaps the injection peak, ``_process_block_corr_phase`` adds a
    non-zero contribution to the voltages (M7.4 Phase 8: now applied
    AFTER RFI excision + calibration; see
    ``test_phase8_injection_is_applied_after_cal`` for the ordering
    assertion).

    Strategy: build two identical contexts (same seed, same raw bytes,
    static-sky disabled, RFI disabled). The injection-on context
    should produce a meaningfully different Stokes-I cube at the
    target block; the injection-off context returns the baseline.
    """
    inj = _phase6_inject_cfg()
    cfg_inj = _make_cfg(inject_configs=(inj,))
    cfg_no_inj = _make_cfg()

    ctx_inj = _build_test_context(cfg_inj)
    ctx_no_inj = _build_test_context(cfg_no_inj)

    raw = _synthetic_fada_block(seed=20260605)

    # The injection peak lands at specnum=4096 ⇒ block_n = 2 (since 1
    # block = 2048 specnums). Process block 2 and verify voltage delta.
    target_block_n = 2

    vis_inj, _ = _process_block_corr_phase(
        raw, ctx=ctx_inj, block_n=target_block_n,
    )
    vis_no_inj, _ = _process_block_corr_phase(
        raw, ctx=ctx_no_inj, block_n=target_block_n,
    )

    # The Stokes-I cube on the injection-on path must differ from the
    # no-inject baseline (≥ a few quanta of fp16 in some bin).
    delta = (vis_inj - vis_no_inj).abs().to(torch.float32)
    assert delta.max().item() > 0.0, (
        "Phase 6 wiring did not modify the Stokes-I cube at the "
        "target block (injector hook not firing?)"
    )


def test_phase6_inject_no_op_outside_target_block() -> None:
    """At blocks far before the injection's footprint, the cube is
    bit-identical to the no-injection baseline (the OnlineInjector
    footprint test correctly skips out-of-window blocks).
    """
    inj = _phase6_inject_cfg()
    cfg_inj = _make_cfg(inject_configs=(inj,))
    cfg_no_inj = _make_cfg()

    ctx_inj = _build_test_context(cfg_inj)
    ctx_no_inj = _build_test_context(cfg_no_inj)

    raw = _synthetic_fada_block(seed=20260606)

    # block_n=1 ⇒ specnum_start=2048 ⇒ block native window [4096, 8191).
    # apply_at_specnum=4096 ⇒ peak_native=8192. Width 32 samples puts
    # the earliest contributing native at 8192 - max_width_samples = ~4096,
    # which DOES brush the tail of block_n=1. So pick block_n=200 (far
    # past) for the strict no-touch assertion.
    far_block_n = 200

    vis_inj, _ = _process_block_corr_phase(
        raw, ctx=ctx_inj, block_n=far_block_n,
    )
    vis_no_inj, _ = _process_block_corr_phase(
        raw, ctx=ctx_no_inj, block_n=far_block_n,
    )

    assert torch.equal(vis_inj, vis_no_inj), (
        "Phase 6: injection contributed to a block outside its "
        "native footprint (auto-purge / footprint-skip broken?)"
    )


class _RecordingInjector:
    """Stub injector that records the magnitude of the voltages it is
    handed at ``apply_block`` time, without modifying them. Used to
    assert WHERE in the pipeline the injection hook fires relative to
    calibration."""

    def __init__(self) -> None:
        self.recorded_mean_abs: float | None = None
        self.n_calls = 0

    def apply_block(self, real_v, imag_v, block_specnum_start):  # noqa: ANN001
        self.n_calls += 1
        mag = (
            real_v.abs().to(torch.float64).mean().item()
            + imag_v.abs().to(torch.float64).mean().item()
        )
        self.recorded_mean_abs = mag
        # Mimic the real injector's log contract; empty so the caller's
        # ``if inject_log["active_inj_ids"]:`` branch is skipped.
        return {"active_inj_ids": [], "n_purged": 0}


def test_phase8_injection_is_applied_after_cal() -> None:
    """M7.4 Phase 8 ordering invariant: the online injector must see
    voltages that have ALREADY been calibrated.

    Method: drive ``_process_block_corr_phase`` twice with a recording
    stub injector that captures the mean |voltage| at the moment
    ``apply_block`` is called, but does not mutate the data.

      * Scenario A: ``ctx.cal is None`` (no cal) -> the injector sees
        the raw unpacked voltages; record mean_abs_A.
      * Scenario B: ``ctx.cal`` is a constant scalar gain k -> if (and
        only if) injection runs AFTER cal, the injector sees voltages
        scaled by k, so mean_abs_B == k * mean_abs_A.

    If the injection had remained pre-cal (the Phase 6/7 bug), the
    injector would see the same raw voltages in both scenarios and
    mean_abs_B would equal mean_abs_A. The k-scaling assertion fails
    closed against any regression that moves injection back upstream
    of cal.
    """
    k = 3.0
    raw = _synthetic_fada_block(seed=20260628)
    block_n = 2

    # Scenario A: no cal.
    ctx_a = _build_test_context(_make_cfg())
    assert ctx_a.cal is None
    rec_a = _RecordingInjector()
    ctx_a.injector = rec_a  # type: ignore[assignment]
    _process_block_corr_phase(raw, ctx=ctx_a, block_n=block_n)
    assert rec_a.n_calls == 1
    assert rec_a.recorded_mean_abs is not None
    assert rec_a.recorded_mean_abs > 0.0

    # Scenario B: constant scalar gain k applied to all (ant, pol).
    ctx_b = _build_test_context(_make_cfg())
    dtype = ctx_b.voltage_dtype
    device = ctx_b.device
    cal_shape = (1, 1, NPOL, 1, NANTS)
    cal_real = torch.full(cal_shape, float(k), dtype=dtype, device=device)
    cal_imag = torch.zeros(cal_shape, dtype=dtype, device=device)
    ctx_b.cal = SimpleNamespace(cal_real=cal_real, cal_imag=cal_imag)  # type: ignore[assignment]
    rec_b = _RecordingInjector()
    ctx_b.injector = rec_b  # type: ignore[assignment]
    _process_block_corr_phase(raw, ctx=ctx_b, block_n=block_n)
    assert rec_b.n_calls == 1
    assert rec_b.recorded_mean_abs is not None

    # The injector in scenario B must have seen k-scaled voltages,
    # proving injection runs after cal. Tolerance covers fp16 rounding
    # on the cal multiply (CPU debug dtype may be fp32; either is fine).
    ratio = rec_b.recorded_mean_abs / rec_a.recorded_mean_abs
    assert abs(ratio - k) < 0.05 * k, (
        f"injection appears to run BEFORE cal: scenario-B/scenario-A "
        f"voltage-magnitude ratio={ratio:.4f}, expected ~{k} (the "
        f"cal scalar). A ratio near 1.0 means the injector saw "
        f"pre-cal voltages -- the Phase 6/7 ordering bug."
    )


# ---------------------------------------------------------------------------
# Phase 8b: kernel warmup pass (fada cold-start / UDP-loss fix)
# ---------------------------------------------------------------------------


class _ResettableStaticSky:
    """Minimal StaticSkyMean stand-in recording reset() calls."""

    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1


class _ResettableRFI:
    def __init__(self) -> None:
        self.reset_warmup_calls = 0

    def reset_warmup(self) -> None:
        self.reset_warmup_calls += 1


class _FakeMultiDM:
    def __init__(self) -> None:
        # Simulate dirtied sliding-window state after warmup blocks.
        self._prev_vis_stokes_i = object()
        self._prev_block_n = 7


def _make_warmup_ctx() -> SimpleNamespace:
    """A duck-typed ctx that _warmup_pipeline_jit can drive without a GPU."""
    return SimpleNamespace(
        transport_tx=NoOpTransportTx(),
        stage2_fifo=NoOpStage2Fifo(),
        injector=object(),  # sentinel; must be restored, detached during pass
        static_sky=_ResettableStaticSky(),
        rfi_flagger=_ResettableRFI(),
        multi_dm_coarse_dm=_FakeMultiDM(),
        device=torch.device("cpu"),
    )


def test_warmup_runs_n_blocks_and_neutralizes_side_effects(monkeypatch) -> None:
    """The warmup pass must (a) call process_block exactly n_blocks times
    with sequential block_n, (b) swap TX + FIFO for no-ops AND detach the
    injector for the duration of the pass so no zero-cubes reach the search
    nodes, and (c) restore all three originals afterwards.
    """
    ctx = _make_warmup_ctx()
    orig_tx = ctx.transport_tx
    orig_fifo = ctx.stage2_fifo
    orig_injector = ctx.injector

    seen: list = []

    def _fake_process_block(page_arr, *, ctx, block_n):  # noqa: ANN001
        # Capture what the hot path would see mid-warmup.
        seen.append(
            (block_n, type(ctx.transport_tx), type(ctx.stage2_fifo),
             ctx.injector),
        )
        return None

    monkeypatch.setattr(_cfi, "process_block", _fake_process_block)

    _warmup_pipeline_jit(ctx, expected_fada_bytes=FADA_BYTES_PER_BLOCK,
                         n_blocks=4)

    # (a) exactly 4 calls, block_n 0,1,2,3
    assert [s[0] for s in seen] == [0, 1, 2, 3]
    # (b) during the pass: NoOp TX + FIFO, injector detached (None)
    for _, tx_type, fifo_type, inj in seen:
        assert tx_type is NoOpTransportTx
        assert fifo_type is NoOpStage2Fifo
        assert inj is None
    # (c) originals restored after the pass
    assert ctx.transport_tx is orig_tx
    assert ctx.stage2_fifo is orig_fifo
    assert ctx.injector is orig_injector


def test_warmup_resets_detector_state(monkeypatch) -> None:
    """After warming on dummy data the detector state must be reset so the
    first real block starts cold-clean (no zero-block residue in the EMA /
    RFI warmup counter / multi-DM sliding window)."""
    ctx = _make_warmup_ctx()
    monkeypatch.setattr(_cfi, "process_block",
                        lambda page_arr, *, ctx, block_n: None)

    _warmup_pipeline_jit(ctx, expected_fada_bytes=FADA_BYTES_PER_BLOCK,
                         n_blocks=3)

    assert ctx.static_sky.reset_calls == 1
    assert ctx.rfi_flagger.reset_warmup_calls == 1
    assert ctx.multi_dm_coarse_dm._prev_vis_stokes_i is None
    assert ctx.multi_dm_coarse_dm._prev_block_n == -1


class _FullResetRFI(_ResettableRFI):
    """Has RFIFlagger.reset_state (warmup counter + array-burst baselines +
    persistence) as well as reset_warmup."""

    def __init__(self) -> None:
        super().__init__()
        self.reset_state_calls = 0

    def reset_state(self) -> None:
        self.reset_state_calls += 1


def test_warmup_prefers_the_full_rfi_reset(monkeypatch) -> None:
    """2026-12-05 post-arm transient: the dummy blocks seed the array-burst
    detector (gain reference + band baselines, ~17x the sky's power for
    uniform random int4) and reset_warmup used to re-arm only the counter.
    The warm-up must call RFIFlagger.reset_state when it exists (once, after
    the last dummy block) and fall back to reset_warmup otherwise."""
    ctx = _make_warmup_ctx()
    ctx.rfi_flagger = _FullResetRFI()
    order: list = []

    def _fake(page_arr, *, ctx, block_n):  # noqa: ANN001
        order.append(("block", block_n, ctx.rfi_flagger.reset_state_calls))
        return None

    monkeypatch.setattr(_cfi, "process_block", _fake)
    _warmup_pipeline_jit(ctx, expected_fada_bytes=FADA_BYTES_PER_BLOCK,
                         n_blocks=3)
    assert ctx.rfi_flagger.reset_state_calls == 1
    assert ctx.rfi_flagger.reset_warmup_calls == 0
    # every dummy block ran BEFORE the reset
    assert [o[2] for o in order] == [0, 0, 0]

    # duck-typed flaggers without reset_state still get reset_warmup
    legacy = _ResettableRFI()
    _cfi.reset_rfi_state(legacy)
    assert legacy.reset_warmup_calls == 1


def test_warmup_zero_blocks_is_noop(monkeypatch) -> None:
    """n_blocks=0 (DSART_FAST_WARMUP_BLOCKS=0) disables the pass entirely:
    process_block is never called and state is left untouched."""
    ctx = _make_warmup_ctx()
    calls = []
    monkeypatch.setattr(
        _cfi, "process_block",
        lambda page_arr, *, ctx, block_n: calls.append(block_n),
    )

    _warmup_pipeline_jit(ctx, expected_fada_bytes=FADA_BYTES_PER_BLOCK,
                         n_blocks=0)

    assert calls == []
    assert ctx.static_sky.reset_calls == 0
    assert ctx.rfi_flagger.reset_warmup_calls == 0


def test_warmup_real_process_block_runs_and_resets_state() -> None:
    """End-to-end (CPU) smoke: drive the REAL process_block through the
    warmup pass on random dummy data and confirm (a) it does not raise on
    the constant/random fill, and (b) the real detector state is reset to
    cold afterwards (static-sky cubes_seen back to 0, RFI warmup counter
    back to 0). Guards the reset wiring against attribute drift."""
    ctx = _build_test_context(_make_cfg())
    # Pre-condition: fresh context, nothing seen yet.
    if ctx.static_sky is not None:
        assert int(ctx.static_sky.cubes_seen) == 0
    if ctx.rfi_flagger is not None:
        assert int(ctx.rfi_flagger.cubes_seen) == 0

    _warmup_pipeline_jit(ctx, expected_fada_bytes=FADA_BYTES_PER_BLOCK,
                         n_blocks=3)

    # Post-condition: warmup ran (would have advanced counters) but reset
    # put them back to cold, so the first real block starts clean.
    if ctx.static_sky is not None:
        assert int(ctx.static_sky.cubes_seen) == 0
    if ctx.rfi_flagger is not None:
        assert int(ctx.rfi_flagger.cubes_seen) == 0
    if ctx.multi_dm_coarse_dm is not None:
        assert ctx.multi_dm_coarse_dm._prev_vis_stokes_i is None
        assert ctx.multi_dm_coarse_dm._prev_block_n == -1


def test_warmup_restores_state_even_if_process_block_raises(monkeypatch) -> None:
    """A crash inside process_block during warmup must NOT leak the NoOp
    TX/FIFO into the live run -- the finally-block restores originals and
    still resets detector state."""
    ctx = _make_warmup_ctx()
    orig_tx = ctx.transport_tx
    orig_fifo = ctx.stage2_fifo
    orig_injector = ctx.injector

    def _boom(page_arr, *, ctx, block_n):  # noqa: ANN001
        raise RuntimeError("simulated JIT failure")

    monkeypatch.setattr(_cfi, "process_block", _boom)

    # Must not propagate (warmup never sinks startup).
    _warmup_pipeline_jit(ctx, expected_fada_bytes=FADA_BYTES_PER_BLOCK,
                         n_blocks=4)

    assert ctx.transport_tx is orig_tx
    assert ctx.stage2_fifo is orig_fifo
    assert ctx.injector is orig_injector
    assert ctx.static_sky.reset_calls == 1
    assert ctx.rfi_flagger.reset_warmup_calls == 1
