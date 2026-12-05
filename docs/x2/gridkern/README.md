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

## Alternative: per-arm fan beams co-added in 2-D (`study7.py`, 2026-12-05)

**Question (user):** form delay beams across the whole primary beam from the EW arm (resolving l)
and the NS arm (resolving m), detect and dedisperse them, and co-add one EW and one NS beam per
pixel of a 2-D grid that is a circle out to the 10 % point of the primary beam. The arms add
incoherently, but there is no gridding taper and the field is bigger. How does the FRB rate
compare with the KB plan?

The model uses the same Euclidean rate and Gaussian primary beam as above, with matched arm
weights. Dropping the 1645 EW×NS cross baselines leaves S/N
`sqrt(47·46 + 35·34) / sqrt(82·81) = 0.710` at a beam peak, which is ×0.599 in rate. The circle
(r = 2.88°) holds 0.968 of the full-PB rate; the box holds 0.717. The positions are the design
positions; production imaging uses the same cal-blob E/N, so any real pad scatter hurts both
schemes alike and does not change the comparison.

**Pixel scalloping, which the gridding numbers above leave out.** Those numbers put the source on a
pixel centre. With the source anywhere inside a 45" pixel, the natural-weighted T PSF gives
<s^1.5> = **0.831** (worst corner 0.68). The fan co-add on the same 45" grid gives 0.554 / 0.599 =
0.925, because the arm terms add (there is no product of two sincs) and the fan beams are wider
(EW 1.37', NS 2.11').

Rate relative to a perfect image of the full primary beam, with both schemes charged the same 45"
sampling:

| scheme | rate |
| --- | --- |
| today, nearest-cell imaging in the box | 0.806 × 0.831 × 0.717 = **0.480** |
| KB 1.75 × 1.75 imaging in the box (the plan) | 0.943 × 0.831 × 0.717 = **0.562** |
| fan beams co-added, circle to the 10 % point | 0.554 × 0.968 = **0.536** (×0.95 of KB) |
| hybrid: KB in the box + fan co-add in the annulus | 0.562 + 0.554 × 0.251 = **0.701** (×1.25 of KB) |

Fan grid options: 45" spacing needs 461 + 461 beams and 166k co-add pixels (the image searches
62.5k). The legacy 1' spacing (256 + 256 beams there) gives 0.506, and half-FWHM spacing gives
0.534.

Takeaways: the fan co-add roughly breaks even with the KB plan. The FoV gain (×1.35) almost
exactly cancels the incoherent-arm loss (×0.599 vs ×0.943 × 0.831 = ×0.784). It wins only
outside the box, which is why the hybrid is ×1.25. The 45" pixel scalloping (×0.831) is an
uncosted term the same size as the gridding taper; finer pixels or peak interpolation would cut it
for any imaging scheme.

## Hybrid search-side cost, and 80–90 % load (`study8.py`, 2026-12-05)

**Ring path** (fan beams outside the box): the intra-arm values are 83 EW-EW + 41 NS-NS
redundancy classes, so 7,936 1-D entries per image (box K1: 114k–349k). The work is two c2r
2048-point FFTs at 45" output sampling (FoV 25.6°, nearest-cell taper 0.991 over the ring), a
boxcar over 922 beams, and a ring maximum that is separable: `boxcar(E_i + N_j) = boxcar(E_i) +
boxcar(N_j)`, so a prefix max over |m| answers each EW beam in O(1). This is estimated from the
measured G2 stage costs (K1 0.85, FFT 0.97, K3b 1.49 µs/image), not benchmarked: **+0.18–0.39
µs/image = +5.6–12.4 ms/cycle = GPU duty +0.03–0.06**. The ring adds 0.138 of the full-PB rate.

**The binding constraint is wall clock, not GPU duty.** The live halves (etcd, 06:49 UTC, psr tap
on) run at GPU duty 0.52–0.57, but cycle wall p50 is 141–153 ms and p99 150–165 ms. Each cycle
is therefore busy 0.70–0.76 of the 201.3 ms cycle. Per cycle, ~36 ms (p50) / ~50 ms (p99) is
host time during which the GPU waits:

- the ring → pinned copy (~27 ms), which must land before the first DM's K0/K1;
- ~10 ms of launches;
- the Layer-1 round trip between phases A and B.

Two engine structures are modelled:

- **S (today's):** wall = GPU + that host time.
- **O (target):** prefetch cycle k+1's ring copy during cycle k, graph launches, lagged Layer-1
  with no A→B host round trip. Wall = GPU + 10 / 14 ms (p50 / p99), including the ≤3 ms psr tap.

Worst half (31,872 images/cycle). `u` = wall p50 / cycle; "drain" = time to clear a 600 ms lag
excursion = 0.6 s · u/(1−u); ✗ = wall p99 over the 181 ms gate:

| option | rate | GPU duty | S: u / p99 / drain | O: u / p99 / drain |
| --- | --- | --- | --- | --- |
| today (gridded, nearest) | 0.480 | 0.568 | 0.75 / 164 / 1.8 s | 0.62 / 128 / 1.0 s |
| KB 1.5 × 1.5 | 0.549 | 0.660 | 0.84 / 183 ✗ / 3.1 s | 0.71 / 147 / 1.5 s |
| KB 1.75 × 1.75 (the plan) | 0.562 | 0.747 | 0.92 / 200 ✗ / 7.3 s | 0.80 / 164 / 2.4 s |
| KB 2 × 2 | 0.571 | 0.861 | 1.04 ✗ (falls behind) | 0.91 / 187 ✗ / 6.1 s |
| **baselines, nearest + ring** | **0.618** | 0.574 | 0.75 / 165 / 1.8 s | 0.62 / 130 / 1.0 s |
| KB 1.25 × 1.25 + ring | 0.663 | 0.631 | 0.81 / 177 / 2.5 s | 0.68 / 141 / 1.3 s |
| **KB 1.5 × 1.5 + ring** | **0.687** | 0.705 | 0.88 / 192 ✗ / 4.5 s | 0.75 / 156 / 1.8 s |
| KB 1.75 × 1.75 + ring | 0.700 | 0.792 | 0.97 / 209 ✗ / 19 s | 0.84 / 174 / 3.2 s |
| KB 2 × 2 + ring | 0.709 | 0.906 | 1.08 ✗ (falls behind) | 0.96 / 196 ✗ / 13 s |

Takeaways:

1. **The ring is the cheapest rate on the menu.** Baselines-nearest + ring reaches 0.618
   (×1.29 vs today) at today's load (u 0.75). That beats KB 1.75² alone (0.562) and KB 2² alone
   (0.571).
2. **The KB plan's duty model was GPU-only.** On today's engine, 1.75² lands at u ≈ 0.92 with
   p99 ≈ the cycle, and even 1.5² misses the 181 ms p99 gate. These are modelled; Phase B would
   measure them. The overlap work (structure O) is a prerequisite for anything beyond KB 1.25².
3. **80–90 % load:** the halves are already at 0.70–0.76 in wall-clock terms. The tap's
   pause counter shows 21–24 lag excursions over 600 ms per half in the 2 h since the 04:52
   restart at today's load, and cutout re-imaging runs on another thread outside this wall time.
   - 0.80 (structure O) is defensible: p99 ~165–175 ms, an excursion clears in ~2.5–3 s.
   - 0.90 is not: p99 at or over the gate, excursions take 6–13 s to clear, and floods or cutout
     bursts then end in lag-recovery seeks (lost sky).
   - The extra load buys little: KB 1.5² + ring (0.687 at u 0.75) → KB 1.75² + ring (0.700 at
     0.84) → KB 2² + ring (0.709 at 0.96).
4. **80 / 90 % of the ideal rate** is a different target. 0.8 needs the hybrid plus most of the
   45" scalloping recovered (KB box without scalloping 0.676 + ring 0.138 ≈ 0.81). 0.9 needs
   coherent imaging of the whole 10 % circle (0.968 × 0.94 ≈ 0.91): a ~4× bigger image, so
   roughly twice the search GPUs.
