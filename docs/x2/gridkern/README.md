# Gridding kernel / oversampling study (2026-12-04)

**Question (user):** the 2x search's nearest-cell gridding costs FRB rate relative to the antenna
primary beam. Find a fix that fits the corr + search compute, network and memory budgets. Larger
grids and wider kernels were both in scope. Truncation to the searched area is accepted: the
reference is the primary beam inside the searched box (pixels 3..252 of the 256 × 45" image,
±1.55°).

## Method

Point-source S/N of the gridded image relative to a perfect (direct-Fourier) image, from the real
core uv coverage: 82 antennas, 3321 baselines, 16 chgroups × 192 summed channels, n_sub 4. Each
visibility j lands at fractional cell offset (fu, fv) and contributes
`a_j(x,y) = A(fu,x) A(fv,y)`, where `A(f,x) = Σ_t C(t−f) e^{2πi(t−f)x}` for kernel C. Then

    rho(x,y) = Re Σ_j a_j / sqrt(N Σ_j |a_j|²)

This assumes the image noise is made uniform by a fixed per-pixel weight, which costs nothing
because it folds into the existing edge-mask × scale multiply. Euclidean rate in the box is
`Σ (g·rho)^1.5 / Σ g^1.5`, with g the Gaussian primary beam (FWHM 1.2 λ/D at 1405 MHz).
Occupancy is unique half-plane cells per (chgroup, sub-band) stream. Production check: 2123
modelled vs ~2112 measured.

Scripts: `study.py` (kernels × oversampling, gridded placement), `study2.py` (per-axis
variants), `study3.py` (baselines placement, i.e. sub-band centre frequency), `study4.py`
(fractional supports + cost), `study5.py` (per-position S/N, FFT lines). Antenna positions are in
`core_antpos.npz`. Run with the h23 `dsart_h23` env (numpy only, no torch).

## Results

**Production is better than the sinc·sinc model.** On the T-array, east–west baselines have
v ≈ 0 and north–south baselines u ≈ 0, so nearest-cell gridding decorrelates each class along one
axis only.

| | sinc·sinc model | exact, real uv |
|---|---|---|
| rate in box / PB in box | 0.752 | **0.806** |
| rho edge l / edge m / corner | 0.656 / 0.656 / 0.431 | 0.715 / 0.764 / 0.538 |
| rate vs full PB (× 0.717 box truncation) | 0.539 | **0.578** |

The maximum available gain in the box is therefore ×1.24.

**Options** (rate in box / PB in box; costs relative to production):

| option | rate | gain | wire (cells/stream) | other cost |
|---|---|---|---|---|
| production, gridded nearest | 0.806 | 1.00 | ×1.00 | — |
| corr-side Kaiser–Bessel (KB) W=2 / 3 | 0.959 / 0.992 | 1.19 / 1.23 | ×2.75 / ×3.20 | corr stage-1 ×W² (+38 ms/134 ms at W=2) |
| oversampled FFT 512², nearest | 0.945 | 1.17 | ×1.18 | FFT ×~4.5 (fused N=256 kernel does not port) |
| 512×256 (u) / 256×512 (v), nearest | 0.880 / 0.866 | 1.09 / 1.07 | ×1.06 / ×1.12 | new FFT kernel |
| **baselines format, nearest** | 0.806 | 1.00 | 1748 values (−19% wire) | chain 3.34 µs (CP1 measured) |
| baselines + owner KB 1.5×1.5 | **0.922** | **1.144** | unchanged | K1 entries ×2.20 (per class, study6) |
| baselines + owner KB 1.75×1.75 | 0.943 | 1.171 | unchanged | K1 entries ×3.00 (per class, study6) |
| baselines + owner KB 2×2 | 0.959 | 1.190 | unchanged | K1 entries ×4.00 |
| baselines + owner KB 2 (u) + 2× oversampling on v | 0.954 | 1.183 | unchanged | K1 ×2 + new FFT pass 1 |

**Budgets** (measured; agent read of G1/G2/CP1 runs):

- search worst half: 31,872 images/cycle; chain 3.61 µs/image gridded, 3.34 baselines; duty
  0.52–0.57 (gate 0.75, aim 0.6)
- K1 ∝ CSR entries (6.1e-6 µs/entry; 0.70 µs at 114k baselines entries)
- FFT = fused k23v2p_256, hard-coded N=256, 59.7 KB smem at 112 lines (limit ~123)
- search ingress 11.1 Gb/s/node; clean ≥17.08; production gate 80% → 13.6 Gb/s (gridded ×1.23
  headroom)
- corr block_gpu 47–51 ms/134; stage-1 is an unweighted CSR (gridding and dedispersion in one
  kernel)

**Search duty for the owner-kernel options** (baselines rest 2.64 µs + K1 0.70 × entries):

**Corrected 2026-12-04 (`study6.py`, PLAN.md §0a):** the first version of this table counted
entries per *baseline*. K1 loops over entries per *redundancy class*, and short redundant arm
baselines sit on cell centres along one axis, so the per-class growth is larger:

| kernel | entries (per class) | chain µs | duty |
|---|---|---|---|
| none | ×1.00 | 3.34 | 0.53 |
| KB 1.5×1.5 | ×2.20 | 4.17 | **0.66** |
| KB 1.75×1.5 / 1.5×1.75 | ×2.58 / ×2.55 | 4.44 / 4.42 | 0.70 |
| KB 1.75×1.75 | ×3.00 | 4.72 | 0.75 (at the gate) |
| KB 2×2 | ×4.00+ | ≥5.4 | ≥0.86 (fails) |

The superseded per-baseline figures were ×1.88 / 0.63 for KB 1.5 and ×2.42 / 0.69 for KB 1.75.

**KB 1.5×1.5, S/N by position** (Kaiser–Bessel shape parameter β = 2.35 per axis): centre
0.982 (−1.8%, unequal visibility weights); half-way l / m ×1.063 / ×1.049; edge l / m
×1.095 / ×1.075; corner ×1.20. Euclidean-weighted mean S/N ×1.096, rate ×1.144. FFT lines stay
at 112 and active cells go 7149 → 7731 (+8%), so the fused FFT is unaffected.

## Recommendation

1. **Switch the corner turn to the baselines format** (`2x-baselines-ns4-cint4`). It was built
   and benchmarked at CP1 and needs 11.4 vs 14.0 Gb/s. The search chain is 0.27 µs/image cheaper
   and there is no sensitivity change (0.806 either way; the extra bandwidth smearing at n_sub 4
   is 0.16%). The S1 choice of gridded was for continuity of imaging (0.994 of the model), not
   capacity.
2. **Apply a KB kernel with support 1.5 × 1.5 at the owner** (search side): per-entry weights in
   the owner CSR (K1 already reweights), plus a fixed noise-flattening per-pixel map folded into
   the edge mask. The result is rate ×1.144 (×1.10 mean S/N) at worst-half duty ~0.66 (per class, corrected). The wire,
   corr nodes, FFT, detector, C1 geometry and cutouts are unchanged.
3. Optional, if measured duty allows: support 1.75 (×1.171, duty ~0.75 per class; **the user chose
   this target 2026-12-04, see PLAN.md**), or 2× oversampling on v
   with a crop between FFT passes (needs a new FFT pass-1 kernel).

Work items:

- **owner value map** with KB weights and fractional footprints, plus the per-pixel noise map at
  prepare
- **psr tap:** values may map to more than one cell (it currently raises), and phasors take the
  kernel weights
- **psrfold `expected.gridding_taper`:** use the exact rho map (production now; KB after) instead
  of sinc·sinc
- **op-point plumbing:** `push_dsart_to_etcd --opoint 2x-baselines-ns4-cint4` and a fleet
  `update_dsart`
- **check the corr side** of the baselines format (pack/TX smaller with V −19%; stage-1 pairs
  unchanged)

Validation:

- K1 timing on a node at ×2.2–3.0 entries
- G1-style replay at full load (duty, wall p99, 0 seeks)
- edge-position injections (expect ×1.08–1.10 S/N at the edges, ×1.2 in the corners)
- the B1933+16 transit S/N profile vs l

Not measured here (estimates):

- K1 linear in entries for weighted multi-cell entries
- corr-side cost of the baselines pack (CP1 numbers not on h23)
- GPU memory (code ring −23% with V; K1 scratch +8%)
