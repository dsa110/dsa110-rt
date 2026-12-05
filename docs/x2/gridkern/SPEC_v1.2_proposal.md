# SPEC v1.2 proposal: owner kernel, noise map, annulus, overlap

Status: **PROPOSED, not in force** (2026-12-05, OPS agent, for the user's signature). Until it
is signed, `docs/x2/SPEC.md` v1.1 governs. The FROZEN sections §3 (`OwnerCsr`: one cell per value,
`ent_weight = sqrt(n)`) and §7 ("edge mask unchanged") stay as written.

Source: `docs/x2/gridkern/PLAN.md` (plan v2, fa9db86) and the shared stubs on `x2/kbring`
(`owner_kernel.py`, `OwnerCsr.ent_weight / owner_id`, the `EngineConfig` Phase O / R fields,
`DmInputs.annulus`, `candidates.ANNULUS_FLAG`).

## What changes, in one paragraph

The wire does not change. The corr side, frame v2, ring v4, the value maps and their
`pattern_id` are untouched. On the search owner, a class value may now be spread over the 2-4
cells within W/2 of its exact (u, v) (Kaiser-Bessel, support W ∈ {1.5, 1.75}), instead of landing
on one cell. Two things follow:

- the image noise is no longer flat, so the owner divides by a per-pixel noise map;
- a second, one-dimensional search (the fan-beam annulus) covers the primary beam outside the
  imaged box.

Each change is behind a runtime flag. The defaults (`nearest`, overlap off, annulus off)
reproduce v1.1 bit for bit.

Section numbers below are those of `SPEC.md`. Text marked **replace** / **add** is the
proposed wording.

---

## §1 / §10: the production op-point

**replace** (§10, Start control): "The UI offers the production op-point
(`opoint_runtime.PRODUCTION_OPOINT`) and, after it, the 2x rollback op-points
(`ROLLBACK_OPOINTS`); 1x / 1x-legacy only with `DSA_MONITOR_OPOINT_FALLBACK=1`."

- `PRODUCTION_OPOINT = 2x-baselines-ns4-cint4`. It needs the exact (u, v) of each class value
  (KB and the annulus), and the wire is 19 % smaller.
- `ROLLBACK_OPOINTS = (2x-gridded-ns4-cint4,)`, the v1.1 production format. It uses the same
  v3 plan (kind and bits do not enter the plan), the same 2x template and the same injection-K
  family ("2x").

**add** (§10, writers of the live keys): "`tools/x2/kbring_switch_opoint.py` runs the Start
control's own `opoint_switch.switch_opoint` from a checkout other than the dashboard's. It has the
same checks, backup, single transaction, unit restarts and rollback, and is a dry run unless
`--write`. A start after it is sent without `opoint`."

**add** (§10, template): "On a gridded op-point the owner runs `nearest` and annulus `off`
whatever `--owner-kernel` / `--annulus` say (logged, and shown in mon). The rollback therefore
renders the same 2x template without edits."

## §3: value maps / `OwnerCsr` (the frozen text stays; this adds an owner-side layer)

**add** after the `OwnerCsr` definition:

> **Owner kernel (v1.2).** `OwnerKernel(name, wu, wv, beta_u, beta_v)` (`x2/search/owner_kernel.py`).
> The value map's `OwnerCsr` above is the wire contract and does not change. The search owner
> builds its CSR from it as follows.
>
> - **`nearest`** (default): the CSR above, one entry per (value, half-plane image of its cell).
>   `OwnerCsr.ent_weight = None` means 1 for every entry. The per-value natural weight
>   `w_v = f32(sqrt(n))` and the decode constants stay in `DmInputs`, so v1.1 is bit-identical.
> - **`kb`** (baselines kinds only):
>   - Each (stream, value) has its exact cell coordinates (u, v), in the `_cells` convention
>     (F20 negation, class-mean E/N, sub-band centre frequency, no rounding).
>   - Per axis, the entries are the cells c with |c − u| < W/2. Each gets weight
>     `I0(β·sqrt(1 − (2d/W)²))`, normalised so the weights sum to 1 per axis per value.
>   - The entry weight is `ent_weight = w_u · w_v` (f32).
>   - The mirror fold is exactly as above. A footprint that straddles u = 0 has entries in both
>     halves, with the conj flag.
>   - Entries within a cell are ordered (stream, conj, value), as above. One value may have up
>     to 2 × 2 (W ≤ 2) direct entries plus their mirrors.
>   - β defaults to `DEFAULT_BETA`: (2.35, 2.35) at 1.5; (2.69, 3.06) at 1.75. `--owner-kernel-beta`
>     overrides it.
> - The consumer writes `G_h[cell] = 0.5 × Σ ent_weight × w_v × c_v × (conj ? conj(x) : x)`. With
>   `ent_weight ≡ 1` this is the v1.1 formula.
> - **`owner_id`** = blake2b over (the wire `pattern_id`, the kernel name, Wu, Wv, β_u, β_v, the
>   normalisation). The exact digest and encoding are those of MAP's implementation in
>   `owner_kernel.py`, to be copied here at signing. It is None for `nearest`, where the owner id
>   is the CSR `pattern_id`.
>   - It is recorded in the half's status and mon (`owner_kernel`, `owner_id` in
>     `/mon/search_rt/<cn>/compute/<g>`), in the cutout npz and in the raw-window `meta.json`.
>   - The wire `_id_payload` and `pattern_id` NEVER include owner-side parameters. Corr,
>     search_rx and the engine still agree on `pattern_id` alone.
>   - The raw archive's statement that "value maps are referenced by `pattern_id`" is unchanged.
>     Re-imaging also needs `owner_id`, to rebuild the same CSR.

## §7: search engine contract

**replace** "Today's image orientation/fftshift/edge mask unchanged" with:

> Image orientation, fftshift and the edge mask are unchanged. **The pixel multiply is
> `mask × image_scale / sqrt(V(x) / ⟨V⟩)`** (v1.2). V(x) is the image-plane noise variance:
> `V(x) = Σ_Δ C_Δ e^{2πiΔ·x}`, with the 5 × 5 table C_Δ built from the owner CSR at prepare.
>
> - For `nearest`, V is flat. The multiply is then the v1.1 `mask × image_scale` (a scalar,
>   bit-identical).
> - For `kb`, `DmState.mask_scaled` is an `[N, N]` float32 array. The Layer-1 floor (0.078) and
>   the Layer-2 floors (0.5 per filter) stay in sigma units, which the map preserves.
> - The cutouts, `sigma_at`, the psr tap's `amp` and re-imaging apply the same map.
> - Validation: V(x) agrees with a Monte Carlo of noise images to 1 %.

**add** (host/GPU overlap, Phase O):

> The engine may overlap host and GPU work across cycles. `EngineConfig`: `fetch_threads`,
> `fetch_chunks`, `prefetch_next`, `dm_order` (`tier` | `ready`), `layer1_device`.
>
> - **Candidates are bit-identical with overlap on and off**, verified by deterministic replay.
> - `layer1_device` is held to fp32 tolerance instead, and is adopted only if that holds.
> - Prefetched copies are discarded on a lag-recovery seek. The `(start, n)` match check falls
>   back on any mismatch.
> - Mon adds `overlap = {settings…, eng.overlap_status()}` (prefetch hit fraction, copy GB/s) to
>   the compute key. The existing keys (`cycle_ms_p50/p99`, `host_ms_p99`) are unchanged.

**add** (fan-beam annulus, Phase R):

> **Annulus** (`--annulus off|shadow|emit`, default `off`; baselines kinds only).
>
> - **Region.** The disc r ≤ r10 = ½·FWHM·sqrt(log2 10) (230.4 px of 45" at 1405 MHz;
>   `annulus_r_px`), minus the searched box (pixels 3..252 on both axes). Pixels are in the image's
>   own index space p = 128 + i, so they can be < 0 or ≥ 256.
> - **Beams.**
>   - The intra-arm class values (EW-EW, NS-NS) are gridded on 1-D grids of N1 = 2048 cells
>     (`annulus_n1`) at 45" sampling, with the box's decode constants and natural weights.
>   - `DmInputs.annulus` is an `OwnerCsr`-compatible structure, so the staged K1 runs it
>     unchanged.
>   - Each arm grid goes through `irfft(n=N1)`, and offsets −230..230 are kept.
> - **Normalisation.** A Layer-1-like robust sigma per (fdm, arm), `same_cycle` with a floor,
>   then an annulus Layer-2 per (arm, filter): EMA τ 30 s, burn-in flagged `NOISE_WARMUP`.
> - **Detection.**
>   - The production bank runs along time on each beam.
>   - Pair statistic `S_ij = (a·Ê_i + b·N̂_j) / sqrt(a² + b²)`, with
>     a = sqrt(N_E(N_E−1)), b = sqrt(N_N(N_N−1)).
>   - For each EW beam i, the best allowed j satisfies |m| ≤ r_i and lies outside the box when i
>     is inside the box's l range.
>   - Decoding uses the box's top-k / threshold / merge rules.
> - **Candidates** are ordinary `Candidate2x` with `flags |= ANNULUS_FLAG` (bit 8), and (l, m)
>   in annulus pixels.
> - **Modes.**
>   - `shadow` detects and logs (node log, JSONL under `--annulus-dir`, mon counts) and sends
>     nothing to C1.
>   - `emit` also sends to C1. It needs the h23 side (§9 below).
>   - A set-up failure is logged and published as `annulus.error` in mon. The half then runs the
>     box search alone.
> - **Expected sensitivity.** Annulus S/N ≈ 0.71 × image S/N at a beam centre.

## §8 / C1 wire (no format change)

**add**:

> C1 rows are text, so bit 8 of `flags` (`ANNULUS_FLAG`) and pixel numbers outside 0..255 need no
> schema change.
>
> - `c1_rows_for_cycle` must not wrap annulus pixels modulo N. For `ANNULUS_FLAG` rows,
>   `l_rad / m_rad` come from the unwrapped offset (p − 128) × cell.
> - Consumers that index an image by `l_pix / m_pix` (C2 localisation, the sidereal veto, the
>   plotter, C3, the dashboard) must treat `ANNULUS_FLAG` rows as outside the image.
> - `CutoutRequest.l_pix / m_pix` are int16, so −230..485 fits. The MANUAL sentinel
>   (`l_pix = −1` AND `dm_peak < 0`) stays unambiguous because annulus candidates have dm > 0.

## §9: cutouts and raw windows

**add**:

> - The cutout npz scalars gain `owner_kernel` (label) and `owner_id`. `sigma_applied` and the
>   images are in noise-map sigma units (§7 v1.2). The raw-window `meta.json` gains
>   `owner_kernel`, `owner_id` and, for annulus candidates, the phase shift.
> - For an `ANNULUS_FLAG` request, the half re-images with the values phase-rotated to the
>   candidate's (l0, m0), so that it lands at the image centre. This uses all baselines (×1/0.71
>   in S/N). `l0_rad / m0_rad` in the npz carry the shift. Box requests keep l0 = m0 = 0.
> - `tools/x2/reimage_raw_window.py` / `reimage_from_raw` rebuild the CSR from (`pattern_id`,
>   `owner_id`). An `owner_id` they cannot rebuild is an error. They must never silently fall back
>   to nearest.

## Psr tap (docs/x2/psrfold/CONTRACT.md; noted here because it reads the CSR)

> The tap's phasors are `P = Σ_e ent_weight_e · e^{iθ(cell_e)}` over a value's CSR entries
> (separable, ≤ 2 × 2 cells). `amp` uses the noise map at the job pixel. A tap set-up failure is
> published as `psrtrack.error` in mon. psrfold's expected-S/N map is keyed by `owner_id`.

## Unchanged (for the avoidance of doubt)

- The op-point id and `opoint_from_id` (4-part parse); the wire value map, `_id_payload`,
  `pattern_id`; frame v2; ring v4; the plan file and `plan_id`.
- The FFT kernel (column fold), K3b for the box, the filter bank, the detection thresholds and
  the C1 chain.
- The 1x-compat path, and v1.1 at the defaults (nearest, overlap off, annulus off).

## Sign-off

| item | proposed by | signed |
|---|---|---|
| §1/§10 production = baselines ns4-cint4, gridded rollback, CLI switch helper | OPS | |
| §3 owner kernel layer + `owner_id` | OPS (for MAP/K1) | |
| §7 noise-map pixel multiply (replaces "unchanged" for kb) | OPS (for MAP) | |
| §7 overlap: bit-identical requirement | OPS (for OVL) | |
| §7 annulus + `ANNULUS_FLAG` | OPS (for ANN) | |
| §8/§9 downstream: unwrapped annulus pixels, centred cutouts, owner id in products | OPS (for DOWN) | |
