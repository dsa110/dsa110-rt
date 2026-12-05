# Plan: Kaiser–Bessel gridding on the search side (target support 1.75 × 1.75)

Written 2026-12-04 for implementation on request ("implement the KB gridding plan").
Background: `README.md` (study, c1f5a1f) and `study6.py` (cost per redundancy class).

## 0. Decision, targets, and the duty problem

**User decision (2026-12-04): aim for a Kaiser–Bessel kernel with support 1.75 × 1.75, applied
on the search side ("owner"), on the baselines corner-turn format.** Modelled rate inside the
searched box is ×1.171 (0.806 → 0.943); mean S/N ×1.11; edges ×1.08–1.10; corners ×1.22;
centre −1.4%.

**Cost (code survey 2026-12-04).** The owner CSR holds one entry set per redundancy class
(1748 values per stream), and those average 3.01 cells per value at 1.75. Short arm baselines
are redundant and sit on cell centres along one axis, so the per-baseline count (×2.42) used
in README.md understated it.

| support | owner-CSR entries | K1 µs/image | chain µs/image | worst-half duty |
|---|---|---|---|---|
| baselines, nearest | 114,048 | 0.70 | 3.34 | 0.53 |
| KB 1.5 × 1.5 | 253,893 (×2.23) | 1.55 | 4.19 | 0.665 |
| **KB 1.75 × 1.75** | **348,667 (×3.06)** | **2.13** | **4.77** | **0.755** |

The cost model is: rest of chain 2.64 µs (CP1-measured baselines ns4), K1 6.1e-6 µs per entry,
31,872 images per 201.3 ms cycle on the worst half. Gates: duty 0.75 (aim 0.6), chain
4.8 µs/image (`bench/timeres/b8_owner2x.py:336`), wall p99 ≤ 181 ms.

**1.75 × 1.75 sits on the duty gate as modelled.** The plan therefore:

- makes the support a runtime parameter, so the same code runs 1.5, 1.75 or asymmetric supports;
- makes K1 cheaper per entry (Phase A3b) before measuring;
- **decides from measured duty** (Phase B), using this ladder:

| step | choice | condition |
|---|---|---|
| 1 | 1.75 × 1.75 | measured full-load worst-half duty ≤ 0.70 (margin under 0.75 for cutout re-imaging and the psr tap) |
| 2 | 1.75 × 1.5 (×1.160, modelled duty 0.702) or 1.5 × 1.75 (×1.155, 0.699) | measured duty ≤ 0.70; §0a |
| 3 | 1.5 × 1.5 | ×1.144, modelled duty 0.665 |

> **Added 2026-12-05 (`study8.py`, README "Hybrid search-side cost"); the target choice is the
> user's and is unchanged here.**
>
> - **The duty column above is GPU-only.** The live halves are already busy 0.70–0.76 of the
>   cycle in wall-clock terms (p50 141–153 ms) at GPU duty 0.52–0.57. About 36 / 50 ms (p50 /
>   p99) per cycle is host time during which the GPU waits: the ring copy (~27 ms), ~10 ms of
>   launches, and the Layer-1 round trip.
> - **On today's engine (modelled):** 1.75² lands at wall u ≈ 0.92 with p99 ≈ 200 ms (gate
>   181), and 1.5² at p99 ≈ 183 ms.
> - **Before measuring KB in Phase B,** add overlap work: prefetch cycle k+1's ring copy during
>   cycle k, graph launches, lagged Layer-1 with no A→B host round trip. Modelled with it: 1.75²
>   at u ≈ 0.80, p99 ≈ 164 ms.
> - **A fan-beam ring outside the box** (README) adds rate 0.138 for GPU duty +0.03–0.06. That
>   is more than any kernel step: KB 1.5² + ring 0.687 vs 1.75² alone 0.562.

### 0a. Asymmetric options (per-class entries, `study6.py`)

Run 2026-12-04 with the h23 `dsart_h23` env. It found 1773 classes at 5 cm grouping
(production 1748). Entries are scaled so that baselines-nearest = 114,048. The results agree
with the code survey within 2% (1.5: 250,920 vs 253,893; 1.75: 341,654 vs 348,667).

| Wu | Wv | entries/value | entries | chain µs | duty | rate | gain |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 1.00 | 114,048 | 3.34 | 0.528 | 0.806 | 1.000 |
| 1.25 | 1.25 | 1.52 | 173,787 | 3.70 | 0.586 | 0.881 | 1.092 |
| 1.5 | 1 | 1.49 | 169,981 | 3.68 | 0.582 | 0.868 | 1.077 |
| 1 | 1.5 | 1.48 | 168,386 | 3.67 | 0.581 | 0.856 | 1.062 |
| 1.5 | 1.25 | 1.84 | 210,296 | 3.92 | 0.621 | 0.904 | 1.121 |
| 1.25 | 1.5 | 1.82 | 207,269 | 3.90 | 0.618 | 0.899 | 1.115 |
| **1.5** | **1.5** | 2.20 | 250,920 | 4.17 | **0.660** | 0.922 | **1.144** |
| 1.75 | 1.25 | 2.16 | 246,908 | 4.15 | 0.656 | 0.916 | 1.136 |
| 1.25 | 1.75 | 2.11 | 240,439 | 4.11 | 0.650 | 0.907 | 1.125 |
| **1.75** | **1.5** | 2.58 | 294,565 | 4.44 | **0.702** | 0.935 | **1.160** |
| **1.5** | **1.75** | 2.55 | 291,013 | 4.42 | **0.699** | 0.931 | **1.155** |
| **1.75** | **1.75** | 3.00 | 341,654 | 4.72 | **0.748** | 0.943 | **1.171** |
| 2 | 1 | 2.00 | 228,096 | 4.03 | 0.638 | 0.888 | 1.102 |
| 1 | 2 | 2.00 | 228,096 | 4.03 | 0.638 | 0.871 | 1.081 |

The final ladder, as entries drop:

| step | support | gain | entries | modelled duty |
|---|---|---|---|---|
| 1 | 1.75 × 1.75 | ×1.171 | ×3.00 | 0.748 |
| 2 | 1.75 × 1.5 (wider in u) | ×1.160 | ×2.58 | 0.702 |
| 2 | 1.5 × 1.75 | ×1.155 | ×2.55 | 0.699 |
| 3 | 1.5 × 1.5 | ×1.144 | ×2.20 | 0.660 |

- Choose between the two step-2 options on measured duty.
- 1.75 × 1.25 and 1.25 × 1.75 are dominated by 1.5 × 1.5, which has higher gain at the same
  cost, so skip them.
- From 1.75² to 1.5² the gain gives up only 0.027, while the entries drop from ×3.00 to ×2.20.
- **A3b's per-entry saving moves every row down.** A 15% saving on K1 brings 1.75² to
  ≈ 0.70, so measure A3b before choosing.

## 1. What changes and what does not

**Changes:**

- the corner-turn format: gridded → baselines (`2x-baselines-ns4-cint4`, already in
  `FORMATS_2X`, opoint.py:245-255)
- the search owner CSR (per-entry KB weights, fractional footprints)
- K1 and its twins
- the per-pixel image multiply (noise-flattening map)
- the psr tap
- the references / re-imaging
- the production op-point selection
- psrfold's expected-S/N response

**Unchanged:**

- the wire value map and its `_id_payload`
  - **do not hash owner-kernel parameters into it**: corr computes the same payload, so a
    mixed fleet would see PATTERN_MISMATCH on every frame
- corr code (kind-generic: class_reduce, gemm2x classes, stage1_csr `ring_rows="classes"`)
- the FFT (col fold, 112 lines, n_cl 0, smem 59.7 KB unchanged)
- the detector, C1 geometry, the cutout code path, and the plan file / plan_id

## 2. Phase A: code (branch off x2/main; no production impact)

Suggested split across ≤4 subagents, each with single-owner files (PARALLEL_AGENTS.md):

| agent | scope |
|---|---|
| **K1** | A2, A3 |
| **MAP** | A1, A4 |
| **TAP** | A5, A8 |
| **OPS** | A6, A7, A9, A10 wiring |

I integrate and own the tests.

**A1. Owner-kernel footprint builder** (new `src/dsart/x2/search/owner_kernel.py`, or in
`grid/baseline_grid.py` next to `build_owner_csr` 443-473):

- For each (stream, value), compute the exact (u, v) in cells with the same convention as
  `_cells` (426-436: F20 negation, class-mean E/N, sub-band centre frequency) but without
  `np.rint`.
- Per axis, take the cells with |c − u| < W/2 and the KB weight I0(β√(1 − (2d/W)²)).
  Default β from the study: β_u 2.69, β_v 3.06 at 1.75; 2.35 at 1.5. Store β so it is
  reproducible.
- Weight normalisation: Σw = 1 per axis per value. The absolute level is absorbed by the
  noise map.
- Mirror fold (col) exactly as `build_owner_csr`. When a footprint straddles the fold line
  u = 0, both halves get entries; conj flags follow the existing rule.
- Entry weight = sqrt(n) × w_u × w_v.
- Owner id = blake2b(wire pattern_id, kernel name, Wu, Wv, β_u, β_v, normalisation).
  Record it in status/mon, cutout npz and raw-window metadata. `raw_archive.py:28-29` must
  stop claiming that the maps are a function of the wire `pattern_id` alone.

**A2. OwnerCsr per-entry weights** (`x2/search/csr.py` 48-73; `csr_tensors`
kernels_triton.py:113-121; `valuemap.dm_inputs_from_value_map` 36-97):

- Add `ent_weight` float32.
- `valuemap` must keep per-entry weights instead of asserting that they equal the per-value
  sqrt(n) (88-93).
- Keep `w_v` (per value, codec decode constants) and put only the KB product into
  `ent_weight`, so the nearest case is `ent_weight ≡ 1` and stays bit-identical.
- Revise `expected_image_sigma` (csr.py:339-359), which assumes independent cells; replace it
  with the noise-map normalisation from A4.

**A3. K1 kernels and twins:**

- **Staged CUDA** (`k1_staged.py` 68-107): add the weight to the per-lane metadata
  (`_META_B` 16 → 20). The decode at 100-101 becomes `code · c_v · w_v · ent_w`. The launch
  smem (291) does not depend on entry count. No entry caps (max 159 entries per cell at 1.75).
- **Triton `_k1_kernel`** (kernels_triton.py:43-109): `MAX_NE` constexpr 64 → 159, which
  costs compile time. It is the `EngineConfig` default (engine.py:104), so either switch the
  default to staged or accept it.
- **Twins**: `combine.k1_twin` (96-145), `k1_staged_twin` (201-257), `cpu_fast.k1_fast`
  (57+). Keep the bit-exactness tests.
- **A3b, K1 per-entry cost reduction** (needed for 1.75):
  1. pack (value index, conj, weight-fp16) to keep 16 B of metadata per entry;
  2. order entries by (stream, value) so the 2–4 cells of one value hit the same code row in
     L1/L2;
  3. optionally drop KB tail entries with w < ε. Measure the rate cost with
     `study3.rho_sb` + truncation first.

  Target ≥ 15% lower per-entry cost. Benchmark on a node in Phase B.

**A4. Noise-flattening per-pixel map:**

- Image noise variance at pixel x is V(x) = Σ_values n_v |Σ_e w_e e^{2πi c_e·x}|²
  = Σ_Δ C_Δ e^{2πi Δ·x}, with Δ = c_e − c_e' ∈ [−2, 2]².
- Build the 5 × 5 coefficient table C_Δ from the CSR at prepare, then evaluate on the
  256 × 256 grid; this is cheap and deterministic.
- The pixel multiply becomes `mask × image_scale / sqrt(V/⟨V⟩)`, normalised so the image is
  in sigma units (the Layer-1 floor of 0.078 and the L2 floor of 0.5 assume this).
- `engine.py:203` (`mask_scaled = mask * image_scale`) and `DmState` `float(image_scale)`
  (205) must accept an array. `gpu_backend` already takes an arbitrary `x.pix` (139-141).
  `k23_tables` falls back from the 1-byte `pcode` table to the fp32 `pix` table, with no
  kernel change; measure the cost (L2-resident, 256 KB).
- Cutouts and `sigma_at` (653-674) use the same scale and stay consistent.
- Validate V(x) against a brute-force Monte Carlo of noise images (CPU).

**A5. psr tap** (`x2/psr/tap.py`):

- `DmTapGeom.build` (249-283) raises at 278 on multi-cell values. Take footprints from A1
  rather than reverse-engineering the CSR.
- Phasor per value: P = (Σ_a w_va · e^{iθ_y(v_a)}) · (Σ_b w_ub · e^{iθ_x(u_b)}). That is
  ≤ 2 × 2 cells and separable.
- Extend `tap_phasors` (100-113) and the CUDA `psr_q` (113-142) to two (u, w) pairs per axis.
- `amp` uses the noise map at the job's pixel, not the scalar `image_scale` (279-282, 613).
- **Make set-up failure loud.** `start_psr_tap` (service.py:731-733) currently logs and runs
  without the tap. Publish `psrtrack.error` in mon and have psrfold alarm on it (Slack).
- Also update `beam_ref.py` (88, 175, 188, 198) and `tools/x2/psr_p0_validate.py`.

**A6. References / re-imaging:**

- `search2x_ref.ref_grid_dedispersed` (118-157) and `reimage_from_raw` (518-569) need
  multi-cell entries and the noise map.
- Update `tools/x2/reimage_raw_window.py`.
- Bench `b8_owner2x.py` (479, 1015) inherits through `dm_inputs_from_value_map`.

**A7. Search CLI / config:**

- New flags `--owner-kernel {nearest,kb}`, `--owner-kernel-support WU,WV` and
  `--owner-kernel-beta BU,BV|auto` in the search service.
- Default `nearest` must be bit-identical to today.
- Set them in `configs/opoints/2x/dsart_search_rt.yaml` (both halves); comments at 101 and
  151 name gridded.
- Do not change the op-point id. `opoint_from_id` is a 4-part parse.

**A8. psrfold expected S/N:**

- Replace `expected.gridding_taper` (sinc·sinc) with the exact response map for the active
  kernel: a precomputed npz from the study code, keyed by owner id, interpolated at the image
  position.
- **Do the production nearest-cell version first.** It is independent and can ship before
  the switch; today's sinc·sinc overstates the loss by up to ~10% at the edges.
- Re-measure `astrometry.L_CORR_PX` / `M_CORR_PX` (−1.22, −2.15 px) after the switch.

**A9. Production op-point selection:**

- `opoint_runtime.PRODUCTION_OPOINT` (79) → `2x-baselines-ns4-cint4`; `ui_selections`
  (85-89).
- Keep gridded selectable as the rollback.
- Update `tests/x2/test_opoint_runtime.py:52-54`, `test_opoint_switch.py:621` and
  `test_g2_wiring.py:43` (render both sets).
- Format kind stays in K family "2x" (opoint_runtime.py:118-126), so injection K carries over
  even though S/N by position changes. Plan a K re-measure (Phase E).
- Sky-tab side effect: the exporter sums per-class values per cell (pipeline2x.py:301-310,
  sky_monitor.py:299-301). This is minor; note it.

**A10. Tests:**

- KB footprint/weights unit tests (including the fold straddle)
- twins bit-exact at nearest, 1.5 and 1.75
- point-source S/N of the CPU chain vs `study3.rho_sb` (±1%) at centre, half, edge and
  corner
- noise map vs Monte Carlo
- psr tap phasors vs the reference beam
- **baselines ns4-cint4** coverage (today only cint5)

Running them:

- CPU suites on h23 where torch-free.
- The full x2 suite on the node harness (n13 scratch copy, niced,
  `CUDA_VISIBLE_DEVICES=""`), see memory `dsart-node-test-harness`.
- **No GPU tests while observing** without the user's OK.

SPEC: §3 (OwnerCsr one cell per value, `ent_weight = sqrt(n)`) and §7 ("edge mask unchanged")
are FROZEN. Write the revision text (SPEC v1.2) for the user to sign.

## 3. Phase B: GPU benchmark and decision (observing stopped; ask the user first)

On one search node (n13), with the production plan and the baselines ns4-cint4 value map:

- `b8_owner2x` owner bench: K1 µs/image at nearest, 1.5, 1.75 and the §0a asymmetric
  candidates, with and without A3b; full chain µs/image; pix-table cost; GPU memory peak
  (code ring −23% with V; K1 scratch +9.6%).
- Model full-load duty. **Pick the support by the ladder in §0.** Record it in
  `docs/x2/gridkern/RESULTS.md`.

## 4. Phase C: fleet replay (observing stopped; ~1.5 h)

- G1-style 60-min fleet replay (`fake_corr_to_search.py fleet-replay` or a live-capture
  replay) with `2x-baselines-ns4-cint4` and the chosen kernel.
- Corr: pack/TX per block (expect smaller; V −19%) and block p99.
- Network: expect ~9 Gb/s per search node (from 11.1).
- Search: duty, wall p99 and seeks on all 8 halves.
- **Cutout build time**: K1 ×3 slows re-imaging on the low-priority stream; C2 waits
  120 s. Today's builds are 11–12 s GPU.
- psr tap on a test job.
- Gate: duty ≤ 0.70 worst half, p99 ≤ 181 ms, 0 seeks, cutouts complete.

## 5. Phase D: deploy (observing stopped briefly)

1. `push_dsart_to_etcd.py --opoint 2x-baselines-ns4-cint4 --plan /home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz`
   as a dry run, then `--write`. This is safe while observing (never touches live keys).
2. Dashboard Control → `update_dsart` with **branch=x2/main, force=true**. A blank branch
   resets the nodes to 1x code.
3. The user pulls the h23 live checkout (x2-live). Restart `dsa_monitor` (new
   PRODUCTION_OPOINT) and `dsart_psrfold`.
4. Web-UI Start with the baselines selection. `opoint_switch` validates, backs up live keys,
   writes the set and restarts c2, c3, the inject bot and hiplots.
5. Arm only after every corr_fast sentinel is newer than the Start.
6. Watch for 60 min with `rt_watch`-style checks (duty, cubes, seeks, ingress).
7. **Avoid a psrfold window** (post-arm blind period 4–7 min).

**Rollback:** web-UI Start with the gridded selection (kept in `ui_selections`); nodes keep
the same code because the default kernel is `nearest`.

## 6. Phase E: on-sky validation (days)

- Injection campaign with (l, m) varied to edges and corners (the sidereal veto needs
  varying positions). Expect S/N ×1.08–1.10 at edges and ×1.2 in corners vs gridded
  history. Refit K0 for the set.
- psrfold efficiency stable or better; B1933+16 S/N profile vs l.
- C1/C2 candidate rates over 2–3 days (no new storm classes); RFI flags unchanged.
- Update memory and `docs/x2/gridkern/RESULTS.md`.

## 7. Related follow-ups found tonight (psrfold; independent of KB)

1. **Tap lag-drop is too strict. IMPLEMENTED 12-04 (pause/resume + partial folding; see
   docs/x2/psrfold/CONTRACT.md); deploy pending.** B1842+14 (21:44) was dropped on s1g0 at
   3.05 s lag. B1916+14, J1935+1726 and B1933+16 (22:15–22:42) were then dropped as "tap
   over budget" during C2 cutout builds: the tap timer read ~100 ms and the lag was over
   600 ms, but there were 0 seeks and cubes were 1.0000. psrfold then deleted the partial
   data, including 832,896 samples of B1933+16.
2. Exact production response map in `expected.py` (A8, first part).
3. Deploy 525c97f (nodata accounting) with the next node update.
4. Investigate the post-arm blind period (corr NO_DATA codes flagged present for 4–7 min).
