# Plan: host/GPU overlap, then KB x² gridding + fan-beam annulus on the search side

Rewritten 2026-12-05 07:30 UTC on the user's instruction:

> update the plan to KB x² + ring with overlap first, followed by KB and ring implementation.
> Please have the plan test x=1.5 and 1.75, and let's look at the results before making a
> decision. After writing the plan, please go ahead and implement. Feel free to stop the
> observing and use the corr/search nodes for tests. [...] We can use the pulsar transits
> tomorrow to test. [...] B1133+16 will be a good test pulsar.

Background:

- `README.md`, the gridding study (c1f5a1f), and its follow-ups `study6.py` (cost per class),
  `study7.py` (fan-beam co-add rate) and `study8.py` (search-side cost, wall-clock model).
- The 2026-12-04 plan (KB 1.75² only, d4cdd68) is superseded. Its Phase A items survive as
  Phase K below.

In code the fan-beam "ring" is called the **annulus**, because `x2/search/ring.py` is already the
RX ring reader.

## 0. Decision, targets, and why this order

**Target:** the KB kernel with support x × x on the search owner, plus a fan-beam annulus out to
the 10 % point of the primary beam. Both supports run from the same code (a runtime flag), and
**both x = 1.5 and x = 1.75 are measured; the user decides from `RESULTS.md`**.

Modelled rate is a fraction of a perfect image of the full primary beam, including the 45"
pixel scalloping (study7/8):

| configuration | rate | GPU duty | wall u today / with overlap |
|---|---|---|---|
| today (gridded, nearest) | 0.480 | 0.568 | 0.75 / 0.62 |
| KB 1.5² + annulus | 0.687 | 0.705 | 0.88 / 0.75 |
| KB 1.75² + annulus | 0.700 | 0.792 | 0.97 / 0.84 |

**Why overlap comes first.** The live halves are wall-clock bound: cycle p50 141–153 ms at GPU
duty 0.52–0.57. About 36 ms (p50) / 50 ms (p99) per cycle is host time with the GPU idle:

- the ring → pinned copy, ~27 ms, which lands before the first K0;
- ~10 ms of launches;
- the Layer-1 A→B round trip.

Without overlap neither KB support meets the 181 ms p99 gate (study8).

**Gates** (worst half, 31,872 images per 201.3 ms cycle):

- wall p99 ≤ 181 ms and wall p50 ≤ 0.85 × cycle (171 ms);
- 0 lag-recovery seeks in 60 min;
- cutouts complete;
- psr tap within budget;
- no new candidate classes.

## 1. What changes and what does not

**Changes:**

- the corner-turn format: gridded → baselines (`2x-baselines-ns4-cint4`, already in
  `FORMATS_2X`). This is required: KB and the annulus both need the exact (u, v) of each class
  value. It also cuts the wire by 19 %, which shortens the ring copy.
- the engine's cycle structure (Phase O)
- the owner CSR: per-entry KB weights, fractional footprints (Phase K)
- K1 and its twins
- the per-pixel noise-flattening map
- the psr tap
- re-imaging
- the annulus path (new), and annulus candidates downstream
- configs, the op-point selection, and psrfold's expected-S/N map

**Unchanged:**

- the wire value map and its `_id_payload` (**never hash owner-side parameters into it**)
- corr code
- the FFT kernel (col fold, 112 lines)
- K3b for the box
- the plan file / plan_id

## 2. Phase O: host/GPU overlap (first; no change to results)

**Requirement: candidates are bit-identical with overlap on and off** (deterministic replay).
Every item is behind an `EngineConfig` flag; the defaults keep today's behaviour until Phase B
picks settings.

- **O1. Faster ring copy.** Split each DM's window across more threads (by stream ranges, so
  the pinned slices stay contiguous): `fetch_threads` 3 → 8–12, new `fetch_chunks`. Measure
  memcpy GB/s on a search node and choose the split.
- **O2. Cross-cycle prefetch** (`prefetch_next`). Once cycle k's phase-B kernels are launched,
  compute cycle k+1's windows. If the ring already holds them (a non-blocking readiness check),
  submit their copies to the pool. `process_cycle(k+1)` then uses those futures, and the
  existing `(start, n)` match check falls back on any mismatch (seek, gap). Under load this hides
  the copy completely; when the engine is caught up, the data aren't there yet and nothing
  changes.
  - The pinned staging needs two buffers per DM (cycle k's H2D may still be reading).
  - Prefetched futures are cancelled or ignored on a lag-recovery seek.
- **O3. DM order by readiness** (`dm_order="ready"`). Launch K0/K1 for whichever DM's copy
  lands first (tier B, smaller, usually first), instead of always waiting for tier A. DM states
  are independent, so results do not change.
- **O4. A→B round trip** (`layer1_device`, optional). Keep `same_cycle` semantics, but run the
  Layer-1 update and the detector's sigma inputs on the device, so K3b is launched without a
  D2H. `sigma_history` is fed from an async D2H in phase C. Adopt only if candidates match to
  fp32 tolerance. If it is not ready in time, skip it: it is ~4 ms.
- **O5. Telemetry:** in mon/bench, per-cycle wall p50/p99, host phases, prefetch hit fraction,
  GPU duty and copy GB/s. The mon payload keys already exist: `cycle_ms_p50/p99`,
  `host_ms_p99`.

**Acceptance:**

- bit-identical candidates on a recorded or synthetic ring replay, overlap on vs off;
- a production-load bench (b8 engine, rx-v4 replay or synthetic ring) with wall p50 at least
  20 ms lower;
- no seeks.

## 3. Phase K: KB x² owner kernel (runtime support; x ∈ {1.5, 1.75})

These are the 2026-12-04 items A1–A10, kept and renamed K1–K10. File:line references are from
that survey.

**K1-MAP. Footprint builder** (new `src/dsart/x2/search/owner_kernel.py`; the
`OwnerKernel` spec is stubbed on x2/kbring):

- For each (stream, value), the exact (u, v) in cells uses the `_cells` convention
  (`grid/baseline_grid.py` 426-436: F20 negation, class-mean E/N, sub-band centre frequency),
  without `np.rint`.
- Per axis, take the cells with |c − u| < W/2 and the KB weight I0(β√(1 − (2d/W)²)). β defaults
  to 2.35 at 1.5 and β_u 2.69, β_v 3.06 at 1.75, or `auto` from the study.
- **Fixed kernel shape** (changed 2026-12-05, study9): divide by ONE constant per axis, the
  kernel integral K_int = ∫ KB(d) dd over |d| < W/2 (= the mean over f of Σ_t KB(t − f)), so the
  mean image scale matches nearest. NOT Σw = 1 per value: that equalises visibility weights
  (centre 1.000 vs 0.982–0.986) but loses at the edges, box rate ×0.983 (1.5²: 0.907 vs 0.922;
  1.75²: 0.926 vs 0.943). Intermediate (Σw)^−α is worse for every α > 0.
- Mirror fold (col) exactly as `build_owner_csr` (443-473). A footprint that straddles u = 0
  puts entries in both halves, with conj flags.
- Entry weight `ent_weight = w_u × w_v`. The per-value `w_v` = f32(sqrt(n)) and the codec
  constants stay where they are, so nearest gives `ent_weight ≡ 1` and stays bit-identical.
- Owner id = blake2b(wire pattern_id, kernel name, Wu, Wv, β_u, β_v, normalisation). Record it
  in status/mon, the cutout npz and raw-window metadata. `raw_archive.py:28-29` must stop
  claiming that the maps are a function of the wire `pattern_id` alone.

**K2-K1. `OwnerCsr.ent_weight`** (stubbed, default None):

- `csr_tensors` (kernels_triton.py:113-121) uploads it.
- `valuemap.dm_inputs_from_value_map` (36-97) keeps per-entry weights.
- `expected_image_sigma` (csr.py:339-359) is superseded by the K4 noise map whenever
  ent_weight is set.

**K3-K1. Kernels and twins:**

- Staged CUDA (`k1_staged.py`): the weight goes into the per-lane metadata, and the decode
  becomes `code·c_v·w_v·ent_w`.
- Triton `MAX_NE` 64 → 159; production runs `--k1 staged`.
- Twins: `combine.k1_twin`, `k1_staged_twin`, `cpu_fast.k1_fast`, kept bit-exact.
- **K3b (per-entry cost):** pack (value, conj, weight fp16) into 16 B of metadata; order
  entries so a value's 2–4 cells hit the same code row; optionally drop tail entries with w < ε,
  rate-checked first. Target ≥ 15 %.

**K4-MAP. Noise-flattening map:**

- V(x) = Σ_Δ C_Δ e^{2πiΔ·x}, with the 5 × 5 C_Δ table built from the CSR at prepare.
- The pixel multiply becomes `mask × image_scale / sqrt(V/⟨V⟩)`, in sigma units. The Layer-1
  floor 0.078 and the L2 floor 0.5 assume that.
- `DmState.mask_scaled` / `image_scale` (engine.py ~203-205) must accept an array.
  `gpu_backend` already takes any `x.pix`, and `k23_tables` falls back to the fp32 `pix`
  table.
- Cutouts and `sigma_at` use the same map.
- Validate V(x) against a Monte Carlo of noise images.

**K5-TAP. psr tap:**

- `DmTapGeom.build` (tap.py 249-283) raises on multi-cell values. Build phasors from the CSR
  entries: P = Σ_e w_e e^{iθ(cell_e)}, separable, ≤ 2 × 2 cells.
- `tap_phasors` and CUDA `psr_q` take the multi-cell form.
- `amp` uses the noise map at the job pixel.
- **Make set-up failure loud** (`start_psr_tap`, service.py ~731): publish `psrtrack.error` in
  mon.
- Also update `beam_ref.py` and `tools/x2/psr_p0_validate.py`.

**K6-OPS/DOWN. Re-imaging:** `search2x_ref.ref_grid_dedispersed` (118-157), `reimage_from_raw`
(518-569) and `tools/x2/reimage_raw_window.py` take multi-cell entries and the noise map.

**K7-OPS. Flags:**

- `--owner-kernel {nearest,kb}`, `--owner-kernel-support WU,WV`,
  `--owner-kernel-beta BU,BV|auto`.
- The default `nearest` is bit-identical to today.
- Do not change the op-point id; `opoint_from_id` is a 4-part parse.

**K8-TAP. psrfold expected S/N:**

- Replace the sinc·sinc `expected.gridding_taper` with the exact response map for the active
  kernel (npz keyed by owner id), production nearest first.
- This runs on h23 and needs the user's live-checkout pull to take effect.

**K9-OPS. Op-point selection:**

- `opoint_runtime.PRODUCTION_OPOINT` → `2x-baselines-ns4-cint4`, with gridded kept selectable
  as the rollback.
- Update tests `test_opoint_runtime.py`, `test_opoint_switch.py` and `test_g2_wiring.py`.
- Injection K family stays "2x"; re-measure K in Phase E.

**K10. Tests** (each agent for its own items; I own the integration suite):

- footprints, including the fold straddle;
- twins bit-exact at nearest, 1.5 and 1.75;
- CPU-chain point-source S/N vs `study3.rho_sb` (±1 %) at centre, half, edge and corner;
- noise map vs Monte Carlo;
- tap phasors vs the reference beam;
- baselines ns4-cint4 coverage.

SPEC §3 (one cell per value, `ent_weight = sqrt(n)`) and §7 ("edge mask unchanged") are FROZEN.
OPS writes the v1.2 revision text for the user to sign.

## 4. Phase R: fan-beam annulus (new)

**Geometry.** The annulus is the disc r ≤ r10 = ½·FWHM·√(log2 10) (2.88° at 1405 MHz, 230.4 px
of 45") minus the searched box. It uses the image's own pixel index space:

- pixel p = 128 + i for beam offset i ∈ [−230, 230];
- the box covers pixels 3..252 on both axes;
- annulus pixels are those inside the disc with at least one axis outside 3..252.

Downstream therefore sees ordinary (l, m) pixel numbers, which can be < 0 or ≥ 256.

**R1. Annulus inputs** (new `x2/search/annulus.py`, built next to the box CSR from the same
value map):

- The intra-arm class values per stream are EW-EW (|ΔN| < tol, resolve u) and NS-NS (|ΔE| < tol,
  resolve v): 83 + 41 classes, ~7.9k entries per image.
- A 1-D grid of N1 = 2048 cells at 45" output sampling (FoV 25.6°). With nearest gridding the
  taper is 0.991 over the annulus.
- Fold to the u ≥ 0 half-line (conj) for c2r, using the box's weights and decode constants, so
  the beams are natural-weighted like the image.
- It is expressed as an `OwnerCsr`-compatible structure (cells = 1-D active cells; host map
  cell → (arm, index)), so **the staged K1 runs it unchanged**. The arm geometry (antenna counts
  per arm from the value map) gives the pair weights a = √(N_E(N_E−1)) and b = √(N_N(N_N−1)).

**R2. Beams (GPU), per image batch, after the box K1/FFT on the same stream:**

- K1 with the annulus CSR gives `uv1 [F, n, A1, 2]`.
- Scatter that into `[F·n, 2, N1/2+1]` complex, then `irfft(n=N1)`.
- Take offsets −230..230 (with the image's sign/orientation convention, verified by test R7)
  into a beam ring `[R_img, F, 2, 461]` (fp16 or fp32), scaled to sigma units with the
  annulus's own expected sigma.

**R3. Normalisation:**

- Layer-1-like per (fdm, arm) robust sigma over the cycle's new rows, `same_cycle`, with a
  floor.
- Per-filter scale: the bank's noise gain (seeds), then an annulus Layer-2: per (arm, filter)
  robust std of filtered outputs, EMA τ = 30 s, burn-in flagged with NOISE_WARMUP.

**R4. Detector:**

- Apply the production bank (b3x) along time to each beam.
- Pair statistic S_ij(t, k) = (a·Ê_i + b·N̂_j)/√(a² + b²).
- For each (t, k, i), the best allowed j comes from a prefix max over |m|: the disc limit |m|
  ≤ r_i, and |m| > box when i is inside the box's l range.
- Output the per-(EW beam i, 64-centre chunk) max with packed (t, k, j). Decode with the box's
  top-k / threshold / merge rules.
- A torch implementation first (chunked over t and f); a fused kernel only if the bench needs
  it.
- Candidates are `Candidate2x` with l, m in annulus pixels and `ANNULUS_FLAG` (bit 8, stubbed).

**R5. Modes** (`--annulus {off,shadow,emit}`, default off):

- `shadow` computes and detects, logs candidates (node log + a JSONL under the psrtrack/annulus
  dir) and publishes counts in mon, but does not emit to C1.
- `emit` sends to C1. It needs R6 and the h23 side (R8), so it waits for the user's h23 pull.

**R6. Downstream of the node:**

- `c1_rows_for_cycle` (`centred_pix_offset` wraps modulo N) must take annulus pixels without
  wrapping.
- Cutouts for annulus candidates re-image with the values phase-rotated to the candidate
  (l0, m0), so it lands at the image centre. This gives all baselines, i.e. full sensitivity,
  for confirmation (×1/0.71 in S/N). The record carries (l0, m0).
- The raw-window metadata carries the shift.

**R7. Tests:**

- a synthetic point source in uv: the annulus beams peak at the right offsets (also inside the
  box, in a test mode that searches the full disc, where they must match the image detector's
  pixel);
- annulus S/N ≈ 0.71 × image S/N at a beam centre;
- the pair-max matches brute force over all (i, j);
- noise-only false-alarm rate per cycle against the Gaussian expectation;
- twins (CPU) vs GPU.

**R8. h23 side** (deploy needs the user's pull; implement and test now):

- C2 coincidence, sidereal veto and localisation with |l|, |m| beyond the box; the plotter
  (cutout centred at the shift); C3 dump position; dashboard sky/candidate pages.
- The injection bot can place injections in the annulus. Check the corr-side injector's (l, m)
  support.

## 5. Agents and file ownership (≤ 7; branches off `x2/kbring`)

Each agent works in its own worktree on `x2/kbring-<name>`, commits and pushes that branch, and
must not push x2/kbring or x2/main. I merge, integrate, run the suites, benchmark and deploy.

| agent | items | owns |
|---|---|---|
| OVL | O1–O5 | `engine.py` cycle/fetch code (`process_cycle`, `_process_cycle_phased`, `_fetch*`, `_prefetch_pool`), `gpu_backend.staging/k0`, the RX ring read side (`ring.py` `wait_window_into`), `OwnerService.step` |
| K1 | K2, K3, K3b | `csr.py`, `kernels_triton.py`, `k1_staged.py`, `combine.py`, `cpu_fast.py` |
| MAP | K1, K4 | `owner_kernel.py`, `grid/baseline_grid.py` (owner side), `valuemap.py`, `DmState` image-scale/mask code + `_image_scale` in `engine.py`, `gpu_backend._build` pix |
| TAP | K5, K8 | `x2/psr/*`, `services/psrfold.py`, psrfold `expected.py`, `beam_ref.py`, `tools/x2/psr_p0_validate.py`, `start_psr_tap` in `service.py` |
| ANN | R1–R5, R7 | `annulus.py` (new), its GPU code, a narrow engine hook (`annulus_launch/finish` calls in `_process_cycle_phased`, coordinated with OVL), the candidates decode reuse |
| DOWN | R6, R8, K6 re-imaging | `cutout_service.py`, `engine.reimage_iter`, `gpu_backend.reimage_iter`, `search2x_ref.py`, `c1_rows_for_cycle`, C2/C3/plot/dashboard/inject-bot code, `tools/x2/reimage_raw_window.py` |
| OPS | K7, K9, SPEC v1.2, bench | the CLI parser + wiring in `service.py` and `services/search_compute.py`, `configs/opoints/2x/*.yaml`, `opoint_runtime.py`, `bench/timeres/b8_owner2x.py` (variants: overlap flags, kernel, support, annulus), a deploy helper (CLI op-point switch without the h23 pull), the test wiring |

**Shared interfaces, stubbed on x2/kbring before dispatch** (code against these, change them
only via me):

- `OwnerCsr.ent_weight: Optional[np.ndarray]` (float32 per entry; None ≡ 1)
- `owner_kernel.OwnerKernel(name, wu, wv, beta_u, beta_v)` + `parse_owner_kernel()` +
  `NEAREST`
- `EngineConfig`:
  - `fetch_chunks`, `prefetch_next`, `dm_order`, `layer1_device` (OVL)
  - `annulus_mode`, `annulus_n1`, `annulus_r_px` (ANN)
- `DmInputs.annulus: Optional[object]` (ANN's `AnnulusInputs`)
- `candidates.ANNULUS_FLAG = 1 << 8`

**Nodes:** observing is stopped from ~07:45 UTC until the deploy. Each agent has its own GPU node
for tests:

- OVL n13, K1 n03, MAP n04, TAP n05, ANN n06, DOWN n07, OPS n08;
- I keep n01, n02 and n09 for integration and benchmarks.

Tests run in a scratch copy (memory `dsart-node-test-harness`):
`cp -a /home/ubuntu/proj/dsa110-rt /home/ubuntu/scratch_<name>`, rsync `src/ tests/ bench/
tools/` over it excluding `*.so`, then the miniforge env. **Never** touch
`/home/ubuntu/proj/dsa110-rt`, etcd `/cnf` or `/cmd`, systemd units, or the production RX
rings/shm.

## 6. Phase B: GPU benchmark matrix (observing stopped)

On a search node (production plan, baselines ns4-cint4 value map, rx-v4 replay or synthetic
ring at production load), `b8_owner2x engine` variants:

| variant | overlap | kernel | annulus |
|---|---|---|---|
| B0 | off | nearest (gridded) | off — today's reference |
| B1 | off | nearest (baselines) | off |
| B2 | on | nearest | off |
| B3 | on | KB 1.5² | off |
| B4 | on | KB 1.75² | off |
| B5 | on | KB 1.5² | shadow |
| B6 | on | KB 1.75² | shadow |

Per variant, record:

- per-stage µs/image, GPU duty, wall p50/p99, host phases, seeks;
- cutout build time;
- GPU memory peak.

Plus the CPU-chain S/N vs model at centre, edge and corner for nearest, 1.5 and 1.75, and the
annulus S/N at annulus positions.

## 7. Phase C: fleet replay (observing stopped)

- 20–60 min G1-style replay (`bench/fake_corr_to_search.py fleet-replay` from recorded
  voltages) on all 8 halves, with the baselines format and B5 and/or B6.
- Corr pack/TX and block p99; search ingress (~9 Gb/s expected); wall p50/p99; seeks; cutouts;
  psr tap.

## 8. Phase D: deploy for on-sky tests

1. `push_dsart_to_etcd.py --opoint 2x-baselines-ns4-cint4 --plan <prod plan>` (dry run, then
   `--write`).
2. Switch the active op-point to baselines with the CLI helper (the live dashboard offers
   gridded only until the h23 pull). Start with `/control/start` *without* `opoint` (today's
   start with the live keys).
3. `update_dsart` branch=x2/main force=true, after merging x2/kbring into x2/main.
4. Kernel support from Phase B. If both pass the gates, **1.75² runs first**. The user's
   decision comes after `RESULTS.md`, and the other support runs on a later transit for
   comparison.
5. Annulus in **shadow** until the user pulls h23. Then `emit`.
6. Arm only after every corr_fast sentinel and every half's "engine primed" line is newer than
   the Start. Avoid a psrfold window (4–7 min post-arm blind).
7. **Rollback:** `--owner-kernel nearest --annulus off` (same code), or the gridded op-point via
   the web UI, or `update_dsart` to the previous x2/main SHA.

## 9. Phase E: on-sky

- **B1133+16** transits 2026-12-05 14:31 UTC and 12-06 14:27 UTC (Dec +15.87; DM 4.84 is below
  the search grid, so it is folded by the psr tap at the nearest DM). Plus every psrfold transit
  that day.
- Fold S/N and efficiency vs the 12-04 history.
- Injection ladders at box edges/corners and at annulus positions, with (l, m) varied.
- C1/C2 rates and annulus shadow counts over 1–2 days.

## 10. Results and decision

`docs/x2/gridkern/RESULTS.md` holds:

- the Phase B matrix and the Phase C numbers;
- S/N vs position (model and measured);
- transit results;
- the 1.5 vs 1.75 comparison.

The user picks the support. Memory is updated.

## 11. Earlier follow-ups (psrfold; independent)

1. Tap lag-drop: DONE (cab5504, deployed 12-05 04:52).
2. Exact production response map in `expected.py` (= K8 first part).
3. Investigate the post-arm blind period (corr NO_DATA codes flagged present for 4–7 min).

## Appendix: asymmetric supports (`study6.py`, per-class entries)

| Wu | Wv | entries | chain µs | GPU duty | box rate (pixel centre) | gain |
|---|---|---|---|---|---|---|
| 1 | 1 | 114,048 | 3.34 | 0.528 | 0.806 | 1.000 |
| 1.25 | 1.25 | 173,787 | 3.70 | 0.586 | 0.881 | 1.092 |
| 1.5 | 1.5 | 250,920 | 4.17 | 0.660 | 0.922 | 1.144 |
| 1.75 | 1.5 | 294,565 | 4.44 | 0.702 | 0.935 | 1.160 |
| 1.5 | 1.75 | 291,013 | 4.42 | 0.699 | 0.931 | 1.155 |
| 1.75 | 1.75 | 341,654 | 4.72 | 0.748 | 0.943 | 1.171 |
| 2 | 2 | 456,192 | 5.42 | 0.861 | 0.959 | 1.190 |
