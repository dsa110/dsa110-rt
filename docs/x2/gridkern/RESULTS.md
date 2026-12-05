# Results: overlap, KB x² owner gridding (x = 1.5, 1.75) and the fan-beam annulus

Written 2026-12-05 by Claude for the user, as asked in `PLAN.md` §10. Code: branch `x2/main`
(the `x2/kbring` integration of eight agent branches, plus the live fixes of §6; see §8).
**The user picks the support.**

At the end of the day (round 5, 15:27 UTC) the fleet runs overlap + KB on every half, in a
per-node A/B through `hostargs`:
- n01: KB 1.5², annulus off;
- n02: KB 1.75² + annulus (shadow);
- n09: KB 1.5² + annulus (shadow);
- n13: KB 1.75², annulus off.

Every half also has the C ring copy (§6.6); n01/n02/n09 add the GIL/poll knobs. Both
supports were folded on-sky through the KB psr tap (§7).

At steady state round 5 passes both latency gates on every half (p99 139–149 ms, p50 130–142).
A daily satellite flood at 15:31–15:43 pushed ~10 % of windows over the line, with no data
lost. The flood also hit yesterday, before any of this code was live (§6.7).

## 1. The decision in one table

| | nearest (today's engine) | **KB 1.5²** | **KB 1.75²** | 1.75 vs 1.5 |
|---|---|---|---|---|
| box rate (fraction of a perfect image, pixel-centre model) | 0.806 | 0.922 (×1.144) | 0.943 (×1.171) | ×1.023 |
| full-PB rate with the annulus (study7/8, incl. 45" scalloping) | 0.480 (no annulus) | 0.687 | 0.700 | ×1.019 |
| measured S/N, box edge (l / m) | 0.715 / 0.764 | 0.783 / 0.822 | 0.789 / 0.824 | +0.8 % / +0.3 % |
| measured S/N, box corner | 0.538 | 0.646 | 0.657 | +1.6 % |
| measured S/N, centre | 1.000 | 0.982 | 0.986 | +0.4 % |
| chain µs/image (b8, no overlap; fp32 pixel table) | 3.68 | 4.06 | 4.33 | +0.27 |
| bench wall p50 / p99, overlap on, fp16 pixel table (ms) | 119 / 123 | 123–125 / 128–129 | 130–132 / 134–135 | +7 / +6 |
| bench GPU duty, overlap on | 0.53 | 0.555–0.563 | 0.59–0.60 | +0.035 |
| + annulus shadow (bench, 1.75 measured) | — | ≈ +13 / +17 ms, +0.05 duty (by analogy) | +12.8 / +17.2 ms, +0.051 duty | — |
| **live**, same settings (annulus + knobs, numpy copy; round 3, 86 min): wall p50 / p99 per half (ms) | 141–153 / 150–165 (pre-change engine, no annulus) | 139 / 156, 190 (n09) | 143 / 175, 170 (n02) | +4 / ≈ 0 (half-mean 173 vs 172.5) |
| **live** GPU duty, with annulus (round 3) | 0.52–0.57 | 0.61 | 0.65 | +0.04 |
| **live** with the C ring copy (round 4, C half): p99 / host p99 | — | 144 / 23 (n09, annulus); 143 / 27 (n01, no annulus) | 157 / 27 (n02, annulus); 138 / 26 (n13, no annulus) | — (different DMs) |
| **live**, C copy on every half (round 5, steady state 15:44–16:00): p99 / p50 per half, h0, h1 (ms) | — | 143, 140 / 133, 130 (n01, no annulus); 145, 146 / 138, 139 (n09, annulus) | 148, 149 / 141, 142 (n02, annulus); 139, 142 / 129, 133 (n13, no annulus) | — (different DMs) |
| on-sky fold through the KB psr tap | — | B1133+16 S/N 117.3, 98.7 % valid | B0940+16 S/N 49.9, 95.8 % valid | not separable (≤ 1 %) |

Gates (worst half, PLAN §0): wall p99 ≤ 181 ms, wall p50 ≤ 171 ms, 0 seeks in 60 min, cutouts
complete, psr tap in budget.

**What 1.75 buys over 1.5:** +1.9–2.3 % in FRB rate (+0.4–1.6 % S/N, largest at the corners).

**What it costs, live:**
- +0.04 GPU duty;
- about +4 ms of p50;
- **no measurable p99:** n02 vs n09 in round 3, identical settings, similar loads.

On the bench it cost +7 ms and +0.035 duty. The live halves are bound by host time, not the GPU.

**The gate.** The p99 gate was decided by host time, not by the support:
- The first live deploy ran p99 ~240 ms with the annulus.
- Host time came from copy threads contending for the GIL (§6.3), plus per-half RFI candidate
  load.
- The fixes:
  - the GIL/poll knobs and the flag-byte LUT (round 3);
  - the ring copy in one GIL-free C call, `rx4_pread_copy` (§6.6).
- With them, **every half passes in ~98 % of 13-s windows** this afternoon (round 4, C halves,
  p99 138–157), including KB 1.75² + annulus.
- In round 5, with the C copy on every half, **all windows passed at steady state** (p99
  139–149, p50 130–142). During a recurring satellite flood, 89 % passed (§6.7).
- Caveats:
  - afternoon RFI load is lower than the morning's (§6.5);
  - the psr tap is still over its 3 ms budget while recording (§7);
  - cutouts on n01 are still all-invalid, a pre-existing bug (§9).

**So:** the choice is a rate decision, +2 % for 1.75² at ~0.04 of GPU headroom. Both supports
are live and tested. The annulus (+0.138 full-PB rate) is the bigger lever: it is in shadow on
n02/n09 and needs the emit prerequisites in §9 first.

## 2. Rate model

From `README.md` and `study6–9.py`. Box rate is the Euclidean FRB rate over the searched box,
relative to a perfect (direct-DFT) image. The full-PB rate also counts the primary beam
outside the box, which the annulus partly recovers.

- **Fixed-shape weights (study9, decided 2026-12-05).** Each value's weights are divided by one
  constant per axis, the kernel integral `K_int = W·sinh(β)/β`. They are *not* normalised to
  Σw = 1 per value: that costs 1.7 % of rate (1.5: 0.922 → 0.907; 1.75: 0.943 → 0.926). The
  default betas (1.5: 2.35; 1.75: 2.69, 3.06) are optimal under this normalisation.
- Centre S/N is 0.982 (1.5) and 0.986 (1.75): the price of taper at the phase centre,
  repaid ×1.08–1.10 at the edges and ×1.20–1.22 at the corners.
- Without the annulus, the box-only full-PB fractions would be 0.549 (1.5) and 0.562 (1.75).
  The annulus adds ≈ 0.138, at S/N 0.711 of the box image at a beam centre.

## 3. S/N vs position: production chain vs model (measured 2026-12-05, n03 CPU)

From `tests/x2/test_owner_kernel_snr.py` (all 6 pass). This is the production CPU chain: the
exact uv per value, the K1 reference with the owner CSR, the engine irfft2 layout, and the
per-pixel noise map. ρ is the S/N at the source pixel as a fraction of a perfect image.
"study" is the per-baseline histogram model (`study3.rho_sb`).

| kernel | centre | half l | half m | edge l | edge m | corner |
|---|---|---|---|---|---|---|
| nearest (chain / study) | 1.0000 / 1.0000 | 0.9222 / 0.9223 | 0.9358 / 0.9358 | 0.7148 / 0.7149 | 0.7644 / 0.7644 | 0.5380 / 0.5380 |
| KB 1.5² | 0.9823 / 0.9823 | 0.9805 / 0.9805 | 0.9813 / 0.9813 | 0.7827 / 0.7827 | 0.8216 / 0.8216 | 0.6463 / 0.6463 |
| KB 1.75² | 0.9856 / 0.9856 | 0.9917 / 0.9917 | 0.9882 / 0.9882 | 0.7886 / 0.7885 | 0.8241 / 0.8240 | 0.6568 / 0.6567 |
| (rejected) 1.5² Σw=1 | 1.0000 | 0.9790 | 0.9819 | 0.7771 | 0.8198 | 0.6257 |
| (rejected) 1.75² Σw=1 | 1.0000 | 0.9886 | 0.9894 | 0.7713 | 0.8204 | 0.6257 |

The chain matches the model to ≤ 1e-4 everywhere, and the exact per-value model to 1e-6. GPU
twins are bit-tested against the CPU chain:

- K1 KB: `test_search_kernels`;
- reimage: `test_reimage_kb`;
- psr tap: `test_psr_tap_kb`.

The on-sky check is the psrfold efficiency on B0940+16 (12:40 UTC) and B1133+16 (14:33 UTC)
today; §7.

## 4. Phase B: GPU bench matrix (n01/n02/n13, observing stopped)

`bench/timeres/ovl_engine_bench.py`: production plan, `2x-baselines-ns4-cint4` value map,
DEC 16.27, both halves, real ring preads paced to the cycle. Each cell is two halves.

| variant | overlap off: wall p50 / p99, duty | overlap on: wall p50 / p99, duty |
|---|---|---|
| nearest (B1/B2) | 131–137 / 138–146, 0.52–0.53 | 119 / 123, 0.53–0.54 |
| KB 1.5², fp32 pixel table | 147–148 / 153–158, 0.58 | 129–130 / 133–134, 0.58–0.59 |
| **KB 1.5², fp16 pixel table (B3)** | 138–143 / 149–150, 0.55 | **123–125 / 128–129, 0.555–0.563** |
| KB 1.75², fp32 pixel table | 149–150 / 154–157, 0.61 | 137 / 141 |
| **KB 1.75², fp16 pixel table (B4)** | 144–145 / 150–151, 0.58–0.59 | **130–132 / 134–135, 0.59–0.60** |
| KB 1.75² + annulus shadow (B6, ANN's A/B) | — | 148.6 / 156.4, 0.653 |

All runs had 0 seeks, prefetch hit 0.998, and bit-identical candidates with overlap on and off.

Per-stage costs, µs/image, b8 engine, no overlap (n01):

| | K1 | FFT (+ pixel multiply) | K3b | chain |
|---|---|---|---|---|
| gridded nearest (B0, today's live) | 0.86 | 0.98 | 1.50 | 3.95 |
| baselines nearest (B1) | 0.70 | 0.97 | 1.50 | 3.68 |
| KB 1.5² | 0.80 | 1.23 (fp32 pix) → ~1.05 (fp16) | 1.51 | 4.06 → ~3.9 |
| KB 1.75² | 1.06 | 1.25 (fp32 pix) → ~1.07 (fp16) | 1.51 | 4.33 → ~4.15 |

- **Overlap (Phase O) saves 12–18 ms of wall on the bench.** The settings are fetch_threads 12,
  chunks 1, streaming prefetch of cycle k+1, and "ready" DM order.
- **The fp16 per-pixel noise table** (`pixh`, ≤ 2e-3 relative error; `DSART_K23_PIX32=1` falls
  back to fp32) takes ~0.18 µs/image off the KB FFT stage.
- **GPU memory** (reserved): KB 1.75 + overlap 8.58 GiB; +annulus 9.18 GiB. Live
  nvidia-smi, with context and cutouts, reads 9.7–10.6 of 11.0 GiB.
- **Cutout re-image:** 7.1–7.8 s build for all three kernels on the bench. It is dominated
  by work outside K1, so the kernel choice doesn't matter for cutouts.
- **B5** (KB 1.5² + annulus) wasn't run separately; the annulus delta is kernel-independent
  (separate CSR and GEMM beams), so B5 ≈ B3 + B6 − B4 ≈ 141 / 150 ms.
- **Phase C** (fleet replay) was replaced by the live deploy (§6).

## 5. Annulus (Phase R), shadow mode

- **Beams:** 461 + 461 fan beams (EW and NS arms), imaged with an fp16 tensor-core GEMM.
- **Detection:** a pair statistic and a CUDA detector, flagged `ANNULUS_FLAG = 1 << 8`.
- **Downstream:** a cross-ghost veto against the box, and a cap of 32 decoded entries per DM.
- **Modes:** `off`, `shadow` (JSONL in `--annulus-dir` + node log + mon, never sent to C2) and
  `emit` (needs the h23 pull: C2 wire/plotter/inject support).
- **S/N:** 0.711 of the box image at a beam centre.

Live shadow output (KB 1.75 fleet):

| window | entries/min (fleet) | distinct (half, cycle) events/min | event-max S/N p50 / p90 | notes |
|---|---|---|---|---|
| 10:57–11:11 (n10 missing, §6.1) | 761 | 70.8 | 12.6 / 16.8 | every entry flagged partial (valid_fraction 0) |
| 11:13–11:14 (first minute after arm) | 1,912 | 264 | 89.7 / 101.4 | post-arm transient: S/N to 120, 95 % on halves 5–7; stopped within ~1 min |
| 11:15–11:27 (steady, 8 halves) | 1,057 | 86 | 12.9 / 18.5 | ≥ 20σ: 2.2 events/min; 55 % of entries flagged partial fan-in (0x80) |
| 11:27–11:34 (8 halves) | 3,883 | 662 | 10.4 / 13.2 | a burst spread evenly over all halves, 90 % on the widest filter (q64); cause not identified |
| 11:34–11:37 (after the 11:36 arm) | 2,049 | 371 | 10.2 / 128.6 | the post-arm burst again (S/N to 152), mostly half 5 |
| 11:37–11:48 (steady, 6 halves; n13 off) | 536 | 55 (≈ 9 per half) | 11.7 / 19.6 | ≥ 20σ: 4.9 events/min; 80 % flagged partial fan-in |
| 11:50 arm | 1,859 | 330 | 94.6 / 104.8 | the post-arm burst a third time, 96 % on half 5 (n09 h1) |

There's no post-arm or partial-fan-in veto on the annulus path yet. **Before `emit`**:
- drop entries flagged warm-up (0x08) or partial fan-in (0x80), as the box path already does
  through C1/C2;
- fix the post-arm burst. It recurs at every arm at S/N ~90–150. Diagnosed on half 5 after
  the 11:50 arm:
  - all 405 entries are on one DM slice (d 13, DM 1310–1400) and the widest filter (q64),
    scattered over the whole annulus;
  - it ends ~17 s after the arm, but the warm-up flag (0x08) clears at ~9 s.

  The annulus Layer 2 is an EMA (τ 30 s) seeded from the *box* bank's seeds. For q64 at high
  DM that seed is too low, and the burn-in ends before the EMA has climbed. Fix: annulus-own
  seeds (measured), or a burn-in that lasts until convergence;
- even in steady state, 2–5 events/min reach ≥ 20σ fleet-wide. That is far more than real
  sources could give, so the annulus detector needs its own threshold and vetoes (or a C2
  cap) before anything reaches C2.

## 6. Live (on-sky) results

### 6.1 First deploy, 10:57 UTC: a missed arm hid behind the gate

KB 1.75² + overlap + annulus shadow on all eight halves (`update_dsart` x2/main, the
baselines op-point switched with `tools/x2/kbring_switch_opoint.py`, Start, then Arm).

| | n01–n13 halves (11:00–11:04, 20 samples) |
|---|---|
| wall p50 | 158–164 ms (gate 171) |
| wall p99 (64-cycle window, ≈ 13-s max) | median 181.8, p90 188, max 213.8; 59 % of samples > 181 |
| host p99 (wall − GPU) | 42–61 ms (bench 25) |
| GPU duty | 0.60–0.68 |
| seeks / skipped | 0 / 0; ring lag ≤ 312 ms (seek threshold `--max-lag-cycles 25` ≈ 5 s) |

The gate failed on p99. The phase breakdown showed the extra host time in phase C: 23–25 ms
p50 and 48 ms p99, against 2.4 ms on the bench. Phase C is `_dm_finish`, where decode is only
0.7 ms.

The cause: **corr node n10 never armed.** Its two `dsart_capture_manythread` processes never
received the `UTC_START-6493796012` loopback poke. Their syslog has no "received buffer
string", although `dsart_rt` logged the send and n03's captures got the same poke in the same
millisecond. So every search DM saw 60/64 streams; chgroup 6 = 1/16 of the band was lost for
16 min.

With a stream dead for the whole window, `_valid_fraction` takes its sparse path over
thousands of invalid (stream, row) entries per DM (≈ 20 ms per cycle). It also returns 0
every cycle, which freezes Layer 2 (`cube_valid` False) and flags every candidate
PARTIAL_FANIN.

The readiness check I used (corr_fast "ready sentinel" + "engine primed") can't see this. The
fix is procedural for now: after every Arm, check that both capture ports on all 16 nodes say
`arm=WRITING` and every search DM has 64/64 streams (`verify_arm`, §9). Why the poke was lost
is open:

- the control thread closes and re-binds its UDP socket every 500 ms idle timeout, so a
  datagram landing in that gap is dropped;
- but both n10 captures missed it, which that race alone makes implausible.

### 6.2 Re-armed 11:13:25 UTC (1640fe0 deployed; all 16 nodes WRITING)

KB 1.75² + overlap + annulus shadow on all eight halves, every DM at 64/64 streams.
50 mon samples × 8 halves, 11:15:19–11:25:07:

| | per half | fleet |
|---|---|---|
| wall p50 | 154.6–161.3 ms | median 157.9 (gate 171 ✓) |
| wall p99 (64-cycle window ≈ 13-s max) | median 230.7–244.9 | median 236.4, p90 247.1, max 364.2; **100 % of samples > 181 ✗** |
| host p99 (wall − GPU) | 100–114 ms | median 106 |
| GPU duty | 0.60–0.68 | median 0.645 |
| seeks / skipped | 0 / 0 | ring lag ≤ 2.25 s (threshold ≈ 5 s) |

**The live engine fails the p99 gate, and by much more than the bench predicted** (bench p99
134–135 with no annulus, 156 with it). For reference, the pre-change engine ran live at p50
141–153 and p99 150–165 ms with host p99 ≈ 50 ms (study8, same mon statistic). So p50 rose only
~8 ms, but p99 rose ~75 ms, and almost all of that is host time.

The §6.1 window looked better (p99 182) only because the dead chgroup froze Layer 2 and took
1/16 of the copy away. It isn't a comparison point.

**Cutouts work under KB 1.75² + annulus.** 4 events in the window, 8/8 halves built and
uploaded, builds 10.1–14.5 s, no OOM, 0 seeks. The worst lag (2.25 s) came during a cutout
build and stayed under the threshold.

n01's two halves report every cutout as `partial`, but that is **pre-existing and
n01-specific**. In the last pre-KB run in its log, n01 h0 had 25/25 partial while n13 h0 had
24/25 done. n02 is partial about a third of the time; n09 and n13 almost never.

**Cause (read-only check of event 261205qtjg):** n01's cutout inputs are 99.92–99.96 % valid,
with every fine DM missing a few rows, consistent with steady packet loss on n01's link. n13's
inputs are 100 % valid. `CutoutImages.valid()` (`cutout_service.py:330`) then sets
`row_valid[:, k] = 0` for *all* 512 rows of a DM whenever its input `valid_frac < 1.0`. So a
handful of lost rows blanks n01's entire cutout.

It's intermittent by day (n01 complete on 12-04, all-invalid on 12-01 and today). It doesn't
depend on the kernel, and fan-in partial-window rates are similar on all four nodes
(4.5–6.9 %), so they don't see it. Two fixes:
- a per-row validity rule instead of per-DM all-or-nothing;
- n01/n02's PHY loss.

**GC is not the cause** (11:27 deploy, `DSART_X2_GC_FREEZE_HALVES=1`: half 1 frozen with
~205,300 objects, half 0 not). Over 10 samples the collector ran ≈ 0 times per minute on both
halves, and the 64-cycle p99 was 237.0 (not frozen) vs 241.1 (frozen). The freeze stays on as
harmless; the mon `gc` block remains for future checks.

> **Incident, fixed (0c564a5, deployed 11:56).** My first `gcmon` (f3f650e, live
> 11:27–11:55) could self-deadlock. `status()` held a plain lock while building a list. An
> allocation there ran a collection on the same thread, and the GC callback blocked on that
> lock forever.
>
> It happened on n01 h1 at ~11:51: its mon stopped publishing, and py-spy showed `x2-mon`
> parked in `_cb`. The cycle thread kept running, but the next collection completing on any
> thread would have hung that half.
>
> The callback now takes no lock. A regression test forces collections everywhere (threshold
> 1); it deadlocks the old code and passes the new.

### 6.3 Live per-node A/B, round 1 (fe96144, armed 11:36:01; 11:37:30–11:48:06)

Both halves of a node run the same settings, through per-host `hostargs` (argparse
last-one-wins). 53 mon samples per half:

| node | settings | wall p50 | wall p99 (64-cyc, median) | > 181 | GPU duty | host p99 | max lag |
|---|---|---|---|---|---|---|---|
| n01 | KB 1.75² + annulus | 158.0–158.6 | 239.6 / 256.4 | 100 % | 0.668–0.679 | 103–121 | 2.17 s |
| n02 | KB 1.75² + annulus | 156.6–160.1 | 243.2 / 245.2 | 100 % | 0.647–0.655 | 111–115 | 1.58 s |
| **n09** | **KB 1.5² + annulus** | 158.9–160.1 | 235.0 / 236.1 | 100 % | **0.603–0.611** | 112–114 | 1.11 s |
| **n13** | **KB 1.75², annulus off** | **146.6–147.6** | **184.0 / 196.2** | 53–72 % | **0.553–0.559** | 73–86 | 0.64 s |

Per-phase p50 (ms) from one mon snapshot, 11:37:
- a_sync (phase-A GPU, K1 included): n01/n02 52.7–58.2, n09 45.1–45.7, n13 47.5.
- b_host: 11–15 with the annulus, 4.7 without.
- b_sync: 49–54 with the annulus, 44.6 without.
- c_host: 13–20 everywhere, p99 47–75.

What this measures:
- **1.5² vs 1.75²: the GPU saving doesn't reach the wall.** KB 1.5² takes 0.05–0.07 duty off
  (phase A −8 to −12 ms, the K1 cost) but wall p50 doesn't move, and p99 moves by −7 to −20 ms,
  within the spread between n01 and n02. The live halves are bound by host time, not the GPU,
  so today the kernel choice is a rate decision, not a time decision.
- **The annulus costs live:** +0.10 duty, +10–13 ms p50, +45–60 ms p99 and +30 ms host p99.
  That is 3–4× its bench p99 cost, because its host work (b_host +7–10 ms, the finish) sits on
  the same contended GIL as everything else (below).
- **Without the annulus, KB 1.75² is close to the gate:** p99 184–196 against 181, with 28–47 %
  of the 13-s windows passing, p50 147 and lag ≤ 0.64 s.

**Why the host time is so long: GIL contention from the streaming prefetch.** I ran py-spy
(`--nonblocking`, 200 Hz, 20 s; it never pauses the process) on n01 h1 at 11:38:
- The GIL was held 48 % of the wall time: the three streaming fetch threads (one per owned DM)
  34 %, the cycle thread 13 %.
- The fetch threads' share is ring bookkeeping in numpy, on the `pread` path:
  `_classify_tags` (the numpy twin of the C `rx4_classify`), `_count_rows`, `_copy_streams`
  with per-stream `preadv`, `heads`, `_flows`.
- They copy cycle k+1 for ~90 ms while the cycle thread runs cycle k's host phases.

Every torch launch, `synchronize` and large numpy call in the cycle thread releases the GIL and
must take it back. With a fetch thread holding it a third of the time, each contended
reacquire can wait up to Python's 5 ms switch interval. That fits what we see:
- host phases inflated by tens of ms;
- tail cycles slow in every host phase at once (on n01 h1 the phase p99s sum exactly to the
  wall p99);
- the bench at 25 ms host p99. Presumably on its pre-landed ring each copy runs as one burst
  instead of streaming alongside the host phases (not verified);
- the pre-overlap engine at 50 ms, with no concurrent copies.

Knobs added in 6a0b289, inert unless set:
- `--gil-switch-ms`: `sys.setswitchinterval`;
- `--stream-poll-ms` / `--stream-max-sleep-ms`: the lead chunk's poll cadence.

The structural fix is to move the `pread`-path bookkeeping into C. The C helpers already exist
for the mmap path, and the GIL is released across a ctypes call.

### 6.4 Round 2 (0c564a5, armed 11:56:10): n01 annulus off, n02 GIL/poll knobs

Settings:
- n01: KB 1.75², annulus off;
- n02: KB 1.75² + annulus + `--gil-switch-ms 0.5 --stream-poll-ms 2 --stream-max-sleep-ms 8`;
- n09 and n13: unchanged from round 1.

Medians over 11:57:30–12:33 (178 mon samples, 71 phase samples). The window ends before the
B0940+16 recording on n01 h0.

| node | settings | wall p50 | p99 (64-cyc), h0 / h1 | host p99, h0 / h1 | c_host p50 / p99 | a_sync p50 | windows > 181 ms, h0 / h1 |
|---|---|---|---|---|---|---|---|
| n01 | KB 1.75², no annulus | 151 | 231 / 196 | 106 / 74 | 13.0 / 51.1 | 56.5 | 100 % / 81 % |
| n02 | KB 1.75² + ann + GIL/poll | 150 | 228 / 211 | 98 / 78 | **6.5 / 23.6** | 54.5 | 96 % / 93 % |
| n09 | KB 1.5² + ann (control) | 149 | 210 / 216 | 87 / 93 | 9.7 / 29.2 | 46.1 | 89 % / 98 % |
| n13 | KB 1.75², no annulus (control) | 142 | **160 / 167** | 48 / 56 | 15.6 / 33.7 | 47.8 | **10 % / 15 %** |

Over this window the fleet's 64-cycle p99 had median 206, 90th percentile 239 and max 377. Lag
peaked at 2.5 s (n02 h0) and there were 0 seeks on every half.

The preliminary 11:57–12:07 numbers (47 samples) were within ~5 ms of these, except n13, which
improved further, from 74–83 % to 85–90 % of windows under 181 ms.

**Most of the node-to-node spread is DM ownership, not hardware.** The halves owning the lowest
DMs carry the most (RFI) candidates:
- C1 rows since the arm: n01 h0 577, n02 270/212, n09 184/153, n13 139/144;
- metered drops: 2,777 down to 360.

The p99 ordering follows that load: decode, C1 emission and metering are all host work. All four
nodes have the same CPU (Xeon Silver 4210, `ondemand` governor) and GPU (RTX 2080 Ti). So
compare within a node across rounds, using the unchanged nodes for drift (−15 to −25 ms
between these two windows).

On that basis:
- **The GIL/poll knobs halve phase C's host time.** n02's c_host is the lowest of all eight
  halves. That is the phase spent mostly in numpy, where a 5 ms GIL handoff hurts most. The
  effect on the 13-s p99 is within the noise so far.
- **The annulus costs ~0–40 ms of p99 on n01** (drift-corrected) — less than round 1's
  n13-vs-n01/n02 comparison suggested, because that comparison mixed in DM load.
- **n13 without the annulus passes the gate in 74–83 % of 13-s windows** (p99 162–168, host p99
  49–58, lag ≤ 0.52 s). That is the best live result so far, on the lightest-loaded DMs.

### 6.5 Round 3 (ca573bf, armed 12:52:44): GIL knobs on n01/n02/n09, flag-byte LUT fleet-wide

Settings:
- n01: KB 1.5², annulus off, GIL/poll knobs;
- n02: KB 1.75² + annulus, GIL/poll knobs (unchanged);
- n09: KB 1.5² + annulus, GIL/poll knobs;
- n13: KB 1.75², annulus off, Python defaults (the control);
- everywhere: the flag-byte LUT `_classify_tags` (a659c4a).

Medians over 12:54–14:20 (86 min; 429 mon samples, 172 phase samples):

| node | wall p50 | p99 (64-cyc), h0 / h1 | host p99, h0 / h1 | c_host p50 / p99 | windows ≤ 181 ms, h0 / h1 | C1 rows/min, h0 / h1 |
|---|---|---|---|---|---|---|
| n01 | 133 | **150 / 192** | 33 / 77 | 7.8 / 31.7 | **96 %** / 32 % | 10.8 / 7.0 |
| n02 | 143 | 175 / 170 | 44 / 37 | 4.5 / 13.5 | 60 % / 68 % | 5.4 / 4.9 |
| n09 | 139 | 156 / 190 | 32 / 65 | 6.0 / 20.6 | 86 % / 41 % | 4.2 / 4.0 |
| n13 | 135 | 158 / 157 | 44 / 45 | 12.7 / 29.8 | 87 % / 90 % | 4.0 / 3.4 |

Over the round, the fleet's 64-cycle p99 had median 165, 90th percentile 213 and max 364; 70 %
of all 13-s windows passed. Lag peaked at 1.7 s and there were 0 seeks.

**n01 h1 and n09 h1 run ~35 ms slower than their h0** at equal or lower candidate load. On
n02 and n13 the halves match. That is structural: DM ownership, or the GPU-1 / NUMA placement.
It is not load, and not GC (no collections in steady state on any half).

**Read this round with care: the RFI load fell.** C1 rows per minute in the round's first 26
minutes, against round 2 (and the load kept falling: the table's whole-round rates are lower
still):
- n01 h0 52 → 29;
- n02 ~22 → 12.5;
- n09 ~15 → 10.5;
- n13 13 → 9.4.

n02 changed only by the fleet-wide LUT, and its p99 still fell 44 ms, so most of the round-2 →
round-3 gain on the loaded halves is load drift. The control n13, already lightly loaded, did
not move (p99 162 → 164). The GIL knobs cannot be separated from that drift. What the round
does show:
- **at this afternoon's load, with the knobs, every half's median 64-cycle p99 is within
  ~11 ms of the 181 gate;**
- p50 is 133–143 everywhere;
- n01 h0, the heaviest half, owning coarse DM 0, passes in 96 % of windows, on KB 1.5²
  without the annulus;
- **KB 1.5² vs 1.75² at identical settings** (annulus + knobs: n09 vs n02, similar loads):
  - p50 139 vs 143 (+4 ms for 1.75, as on the bench);
  - GPU duty 0.606 vs 0.648 (+0.04);
  - p99 per half 156 / 190 vs 175 / 170, which averages to 173 vs 172.5: no difference in the
    tail.

### 6.6 The structural fix: the ring copy in one C call (2972a69)

The fetch threads' GIL time is pread-path bookkeeping (§6.3). py-spy on n13 h1 in round 3, with
the LUT, still shows the three fetch threads holding the GIL 37 % of wall. `_classify_tags`
fell from ~2.5 % to ~1.3 % per thread. The rest is spread over many small calls:
- the per-stream `preadv` loop, each call dropping and retaking the GIL;
- `_copy_streams`, `_count_rows`, `heads`, `_flows`, `wait_window_into`.

`rx4_pread_copy` (recv_ring.c) does the whole pread copy of a stream range in one ctypes call,
with no GIL held. The steps are flows → tags → classify → rows (+ steps) → tags recheck →
zero-fill → per-bit counts → n_final.
- It returns exactly what the numpy path returns (`tests/x2/test_rx4_pread_copy.py`):
  - writer states;
  - every flag byte × seq relation, including WRITING tags with and without a lapping
    max_end;
  - stream ranges into strided views, with canary bytes around them;
  - row counters.
- The existing mmap-vs-pread equality test now runs through it too.

**Micro-bench** (h23; production dims 64 streams × 1840 B; 3 DMs streamed per 201 ms cycle in
geometric increments). The main thread timed batches of 200 GIL release/reacquire calls:

| fetchers | batch p50 | batch p99 | copy per window |
|---|---|---|---|
| none | 12.4 ms | 13.4 ms | — |
| numpy pread path | 13.7 ms | 19.6 ms (+6.1) | 36.5 ms |
| `rx4_pread_copy` | 12.9 ms | 14.4 ms (+1.0) | 18.9 ms |

The 0.5 ms switch interval changes nothing in this bench, because the fetchers release the GIL
at every pread anyway.

**Deploy.** `fleet_update` does not rebuild C extensions. So the `.so` is built on each search
node with `build_rr.sh`: the interpreter's flags plus setup.py's, then an atomic rename, so
processes that already loaded the old `.so` keep its inode.
- A node or `.so` without the symbol keeps the numpy path (`copy_impl` "pread-numpy"), so the
  code is safe to roll out first.
- `DSART_X2_RING_C_HALVES` (one value on both halves) selects which GPU halves use C.

**Round 4** (6a40b75, armed 14:43:50) runs C on GPU half 0 and numpy on half 1, with round 3's
hostargs. That gives a same-time, within-node A/B: the change in each node's h1 − h0 gap
against round 3. Every half logged the intended path (`ring copy pread-c` on h0,
`pread-numpy` on h1), with no errors and 0 seeks.

**Mechanism (py-spy, both halves profiled concurrently, 14:47–14:50):**

| | fetch threads' GIL share, C h0 / numpy h1 | main thread waiting for data (`next_cycle`), C h0 / numpy h1 |
|---|---|---|
| n13 (default 5 ms switch) | 31.5 % / 40.8 % | 27.4 % / 21.7 % |
| n02 (0.5 ms switch) | 23.5 % / 31.5 % | 23.6 % / 18.7 % |

The C copy cuts the fetch threads' GIL share by about a quarter. The cycle thread finishes ~5
points of wall earlier and waits for data instead: ~10 ms per 201 ms cycle.

The reduction is smaller than the micro-bench's because the copy is no longer the main cost.
On n13 h0, of the fetch threads' 29.7 % of wall:
- ~7 % is the `rx4_pread_copy` wrapper (ctypes argument marshalling, allocations, counters);
- ~11 % is `wait_window_into`'s per-call checks (`_ct` heads read + sort, validity sums, an
  `inspect.signature` per call);
- ~10 % is `_stream_chunk`'s own loop (`_stream_avail`, `_stream_step`, run splitting).

The streamed prefetch makes many small copy calls: geometric increments × runs of streams at
the same row, and jitter fragments the runs. **The next lever is fewer, larger calls:**
- a ragged per-stream `[lo, hi)` copy in one C call per increment;
- skipping the redundant heads read when the caller already knows the rows are takeable;
- caching `supports_stream_ranges`.

**Latency A/B, 14:45:30–15:25** (197 mon samples, 80 phase samples). At the same time, on the
same node, the C half beat the numpy half on all four nodes:

| node | p99 (64-cyc), C h0 / numpy h1 | host p99, C / numpy | p50, C / numpy | windows ≤ 181 ms, C / numpy |
|---|---|---|---|---|
| n01 (KB 1.5², no annulus, knobs) | **143** / 152 | 27 / 38 | 132 / 134 | 98 % / 98 % |
| n02 (KB 1.75² + annulus, knobs) | **157** / 192 | 27 / 60 | 141 / 148 | **98 %** / 15 % |
| n09 (KB 1.5² + annulus, knobs) | **144** / 160 | 23 / 38 | 136 / 141 | 98 % / 94 % |
| n13 (KB 1.75², no annulus, default GIL) | **138** / 157 | 26 / 46 | 129 / 137 | 98 % / 98 % |

The fleet's 64-cycle p99 had median 154 (round 3: 165), 90th percentile 187 and max 367; 87 %
of 13-s windows passed. Lag was ≤ 1.4 s and there were 0 seeks.

Against round 3, where both halves used numpy:
- **On n02 and n13,** whose halves matched in round 3 (gaps −3 and −3 ms), the C half is now 36
  and 18 ms ahead in p99, and 34 / 20 ms in host p99.
- **On n01 and n09,** round 3's ~35 ms h1 penalty shrank on its own in round 4 (h1 unchanged
  and numpy in both). So their difference in differences is negative and says nothing. Each
  half's absolute p99 still drifts ±30 ms between windows with nothing changed. Only the
  same-time comparison is robust.

**The verdict:** with the C copy, every half passes the p99 gate in 98 % of windows at this
afternoon's load. That includes KB 1.75² with the annulus (n02), the worst case of the matrix.
The numpy copy left n02 at 15 %.

### 6.7 Round 5 (5f5a269, armed 15:27:51): the C copy on every half, and a satellite flood

Same per-node KB / annulus / knob A/B as round 4, with `DSART_X2_RING_C_HALVES` removed. So
every half runs `pread-c`: all 8 halves logged it at start-up, and mon `overlap.ring_copy` shows
it too.

**Steady state, 15:44–16:00** (80 mon samples per half):

| half | setting | p99 (64-cyc) | p50 | host p99 | windows ≤ 181 ms |
|---|---|---|---|---|---|
| n01 h0 / h1 | KB 1.5², no annulus, knobs | 142.7 / 139.5 | 133.2 / 129.7 | 27.0 / 26.2 | 100 % / 100 % |
| n02 h0 / h1 | KB 1.75² + annulus, knobs | 147.7 / 148.9 | 140.5 / 142.1 | 18.1 / 16.4 | 100 % / 100 % |
| n09 h0 / h1 | KB 1.5² + annulus, knobs | 144.8 / 146.4 | 138.1 / 138.9 | 23.6 / 24.0 | 100 % / 100 % |
| n13 h0 / h1 | KB 1.75², no annulus, default GIL | 138.9 / 142.0 | 129.4 / 132.6 | 27.1 / 31.3 | 100 % / 100 % |

- Fleet 64-cycle p99: median 143.8, 90th percentile 150.3; every window passed.
- Ring lag stayed at the frontier (266 ms, i.e. ~1.3 cycles); 0 seeks.
- **Every half meets both gates with margin:**
  - worst p99 is 148.9 (n02 h1, KB 1.75² + annulus), against 181;
  - worst p50 is 142.1, against 171.

**The flood, 15:31–15:43.** Within minutes of the arm, C1 load jumped from the usual 4–36
rows/min per half:
- every half had 5.7–8.1 k C1 rows by 16:00 (1.7–3.1 k of them metered);
- in 15:30–15:50, C2 logged 19,010 `log_only` clusters, 89 DM-comb vetoes and 6 rate-limited
  dumps.

It was a recurring RFI flood, not the C copy:
- **It happened yesterday too.** C2's log has the same flood at the same time of day,
  12-04 15:30–15:50:
  - 7,360 `log_only` clusters, DM p10/p50/p90 ≈ 265/780/1495, SNR p50 ≈ 10;
  - today: DM p10/p50/p90 ≈ 185/720/1495.

  The C path did not exist then.
- **It recurs.** Floods of the same shape appear at ~03:10, 07:40, 09:20 and 21:30 UTC. The 03:10
  one came a few minutes earlier on 12-05 than on 12-04, i.e. a satellite (the memory note
  "floods = satellites").
- **It was bigger today:** 2.6× the clusters, SNR p90 28 against 11.
- **The size follows the node, not the support or the annulus.** C1 rows, h0 / h1:
  - n01 (KB 1.5², no annulus): 8.1 k / 7.8 k;
  - n02 (KB 1.75² + annulus): 7.4 k / 7.0 k;
  - n09 (KB 1.5² + annulus): 6.7 k / 6.1 k;
  - n13 (KB 1.75², no annulus): 5.9 k / 5.7 k.

  So neither KB nor the annulus drives it.
- A copy bug would show continuously and per node, not as a 12-minute fleet-wide burst lined up
  with yesterday's.

**C2's defences held, and there are no new candidate classes:**
- The rate limiter skipped 6 broadcasts at cluster rates of 3,240–5,279 per 60 s, against 400.
  The comb veto took 89.
- **Four clusters reached C3 voltage dumps:** two at the onset of each burst (15:31:54 and
  15:41:44), before the cluster rate crossed the limit. Yesterday's flood dumped none.
- Every class C2 decided in 11:00–16:10 also occurs in the 36 h before kbring (bright / faint /
  wide extragalactic, DM-comb-vetoed versions, `bright_pulsar` WOULD-FIRE).
  - The 89 `startup_grace` WOULD-FIRE lines are today's restart transients. The same thing
    shows after the restarts at 12-04 19:00 and 12-05 04:50.

**Latency under the flood:**
- Per-half median p99 was 144–157, with 87–92 % of windows passing; the fleet's 90th percentile
  was 237.
- Every half fell behind by 0.5–2.6 s of ring lag at worst, then caught up. 0 seeks, so no data
  was skipped.
- That is host-side candidate processing (C1 clustering and emit) and doesn't involve the copy
  path.
- Whether it is new can't be told: there are no latency samples for yesterday's flood.

**Fan-in completeness (16:10, two mon reads 30 s apart):**
- **34–45 % of windows are `fan_in` (partial):** 51–64 of ~152 per DM. At 11:13–11:27 (§6.2:
  numpy copy, slower engine) the rate was 4.5–6.9 % on every node.
- **Missing (zero-filled) rows are still small:** per DM, 0.11 % on n01 and ~0.06 % on n02,
  against 0.013 % on n09/n13. They follow the node, i.e. n01/n02's known link loss (§6.2), not the
  copy path.
- **The status doesn't come from the C copy.** `RingV4Source.wait_window_into` / `note_window`
  compute it in Python from each stream's `complete_through` at release.
  - Release rule: ≥ 60/64 streams final AND the lead stream is 0.1 s of data past the window's
    end.
  - The writer declares lost rows HOLE within 34–67 ms (or its 50 ms timeout).
- **Likely cause: timing.** The round-5 engine sits at the frontier (lag flat at 266 ms). So it
  takes windows within the grace of straggler streams that the slower engine waited past.
- **Not verified:**
  - mon doesn't publish the reader's split by row state (HOLE vs not-yet-written);
  - round 4's same-time C/numpy A/B wasn't sampled for fan-in.

  The check is in §9 item 12.

**The verdict:**
- **At steady state** the gates pass on every half with ≥ 32 ms of p99 margin, including
  KB 1.75² + annulus.
- **During a satellite flood,** ~10 % of 13-s windows exceed 181 ms. The search then runs up to
  2.6 s behind without losing data.

## 7. Transits

Both jobs land on n01 h0, which owns coarse DM 0. Both pulsars are below the 50 pc/cc fine
floor, so they're folded at the lowest searched DM (psrfold's `low_dm`). The plan from a
`psrfold --dry-run` at 12:04:

| pulsar | transit | recording | DM | n01 kernel | expected S/N |
|---|---|---|---|---|---|
| B0940+16 (J0943+1631) | 12:40:48 | 12:34:28–12:46:58 (posted 12:04:47) | 20.34 | KB 1.75² | 21.2 |
| B1133+16 (J1136+1551) | 14:32:57 | 14:26:37–14:39:07 | 4.84 | KB 1.5² (round 3) | 914 |

Each track crosses the whole field in l (+0.0263 → −0.0263 rad) at m ≈ 0.002, so it samples the
edge region where KB gains most.

The psrfold expected-S/N map on h23 is still the nearest/gridded one until the h23 pull. So
"efficiency" here is fold S/N over the old expectation. For comparison, psrfold's only history
is the 12-04 evening folds under the old engine: efficiencies 0.86, 1.24, 0.72 and 0.34, with 4
of 8 transits lost to the old v2 tap drop rules.

### 7.1 B0940+16 (J0943+1631_20261205T123428): folded, S/N 49.9

| | |
|---|---|
| psrfold state | **folded** (collected 12:48) |
| fold S/N / expected | **49.94 / 20.99, efficiency 2.38** |
| best DM | 25.84 pc/cc (catalogue 20.34; folded at `low_dm`, the 50 pc/cc floor's lowest trial) |
| tap kernel | `kb1.75x1.75b2.69,3.06` (n01 h0, round 2) |
| samples | 1,430,784 recorded, 1,370,005 valid (**95.75 %**), `nodata_frac` 4.8e-6 |
| gaps | 59,136 gap rows = 154 paused cycles (4.13 %); `dropped_rows` 0 |
| tap cost | `tap_ms_max` 146.7 ms; `tap_host_ms` 4–14 ms per cycle with one job vs the 3 ms budget |

**This is the first on-sky fold through the KB owner kernel, and it worked end to end.** The
chain ran psrfold post → tap on n01 h0 → KB-weighted pixel extraction along the track → fold →
collect.

The efficiency of 2.38 is relative to the old nearest/gridded expectation; h23 is not pulled
(see the intro to this section). It is not a calibrated KB gain:
- along this track (m ≈ 0, crossing l), §3 gives KB/nearest of ×0.98 at the centre, ×1.06 at
  half-l and ×1.10 at the l edge, so the kernel accounts for only ~×1.05 of the 2.38;
- B0940+16 scintillates strongly at 1.4 GHz, so a single transit can sit ×2 off its catalogue
  flux in either direction.

What it does show:
- the KB tap weights are sane;
- the fold is not diluted by the overlap engine's streaming order;
- gap handling is correct: paused cycles become gap rows, not zeros.

**The tap was over budget for the whole recording.** `over_budget_cycles` rose 6 → 1569.
`tap_host_ms` sat at 4–14 ms against the 3 ms budget. That host work lands on n01 h0, the
highest-loaded half, whose p99 was already 230 ms. So the lag crossed 600 ms three times, and
the tap paused for 154 cycles in total (pauses 9 → 12, all resumed).

Since cab5504, over-budget only counts, so nothing was lost beyond the 4 % of pause gaps. The
fix is the same as for the cycle p99 (§6.3): less pread-path host time on the half. A second
option is moving the tap's per-row host bookkeeping onto the GPU path; `tap_gpu_ms` was ~1–15
ms.

### 7.2 B1133+16 (J1136+1551_20261205T142637): folded, S/N 117.3

| | |
|---|---|
| psrfold state | **folded** (collected 14:40:50) |
| fold S/N / expected | **117.3 / 909.5, efficiency 0.13** |
| best DM | 5.84 (catalogue 4.84). S/N vs DM is flat, 112–117 over 0–15 pc/cc |
| tap kernel | `kb1.5x1.5b2.35,2.35` (n01 h0, round 3) |
| samples | 1,430,784 recorded, 1,411,613 valid (**98.66 %**) |
| gaps | 18,432 gap rows = 48 paused cycles (1.3 %); `dropped_rows` 0 |
| tap cost | `tap_ms_max` 100 ms; over-budget cycles 10 → 993 while recording |

**A clean detection through the KB 1.5² tap.** The fold shows:
- the two-component profile, resolved;
- the pulsar present across the whole 12.5 min track (l from +0.026 to −0.026 rad at
  m ≈ −0.0096);
- no smearing from the low-DM path (flat S/N vs DM).

The tap paused much less than for B0940+16 (1.3 % vs 4.1 % of rows), because n01 h0's p99 is
now ~150 ms (§6.5).

**The efficiency of 0.13 is not a kernel measurement.**
- The expected-S/N model takes the catalogue W50 of 5.9 ms as the pulse width. The fold uses
  256 bins of 4.6 ms, and its on-pulse window (both components) spans 6 bins, ~28 ms. That
  alone is a factor of ~0.46.
- B1133+16's flux was patchy over the transit. The phase–time panel concentrates the signal in
  a few sub-integrations (around −1.3 and −3 min), as expected from its known strong intensity
  variability and nulling.
- The model's flux (20 mJy) and the old nearest-map response are the remaining unknowns.
- KB vs nearest along this track is a ×1.0–1.1 effect, and 1.5 vs 1.75 is ≤ 1 % (§3).

So neither transit can separate the two supports. What they establish is that the KB tap
extraction, footprints, gap handling and fold chain work on-sky with both supports: 1.75²
(B0940+16) and 1.5² (B1133+16). The support decision rests on the rate model (§2), the measured
S/N chain (§3) and the live cost (§6).

## 8. What was built (x2/kbring → x2/main)

| branch | content |
|---|---|
| x2/kbring-ovl (4203416) | Phase O: `FetchJob` pool, streaming prefetch of k+1, ready order, `eng.close()`, O5 telemetry |
| x2/kbring-k1 (9270e5c) | `k1_staged_kb` (16-byte per-entry records, `kb_meta`), K1 twins |
| x2/kbring-map (a10f3d7) | `owner_kernel.py` (KB weights, footprints, betas), per-pixel noise map, `pixh` table |
| x2/kbring-pix (0daff87) | fp16 pixel table in the k23 epilogue |
| x2/kbring-down (2a848c4) | `recentre.py`, KB re-imaging for cutouts, `cutout_reimage_bench.py` |
| x2/kbring-tap (9c22a0a) | psr tap with KB footprints (`psr/footprint.py`), expected-response maps |
| x2/kbring-ann (981848f) | `annulus.py` (beams, GEMM, detector, veto, shadow/emit), downstream C2/plotter hooks |
| x2/kbring-ops (e0414ec) | flags, `kbring_switch_opoint.py`, `kbring_matrix.sh`, mon `owner_kernel`/`overlap`/`annulus` |
| integration fixes | fixed-shape normalisation (study9, 09068b9), low-stream allocations in `reimage_iter`, `kb_meta` cache isolation, `eng.close()` in the service, annulus status median (1640fe0) |
| live diagnosis (12-05) | `gcmon` (GC pause telemetry + optional `gc.freeze`, f3f650e; deadlock fixed 0c564a5); per-node A/B through `hostargs` (fe96144, e812872); `--gil-switch-ms`, `--stream-poll-ms`, `--stream-max-sleep-ms` (6a0b289); LUT `_classify_tags` for the pread path (a659c4a) |
| pread copy in C (12-05) | `rx4_pread_copy` + numpy fallback + `copy_impl` / mon `overlap.ring_copy` (2972a69); `DSART_X2_RING_C_HALVES` per-half switch, round-4 A/B config (2c0355f); C on every half, round 5 (5f5a269); `.so` built per search node (fleet_update does not rebuild C) |

Tests: the integrated `tests/x2` suite on n09 has two failures:

- `test_inject_2x`: a stale 20σ assertion, pre-existing;
- `test_kbring_ops`: since fixed.

The targeted KB/annulus/reimage/psr files pass on n03.

## 9. Open items and things the user has to do

1. **Pick the support** (§1). Then set `--owner-kernel-support` in
   `configs/opoints/2x/dsart_search_rt.yaml`, drop the per-node A/B flags from both halves'
   `hostargs`, push the op-point, switch, and restart.
2. **Annulus:** with the C ring copy, KB 1.75² + annulus (n02) passed the p99 gate in 98 % of
   windows (round 4, §6.6). So host time no longer rules it out. Keep it in **shadow** until
   item 6 is done, and recheck p99 under a morning RFI load: round 2's load was ~2–5× this
   afternoon's (§6.5).
   - Round 5 (§6.7) already gives one heavy-load data point: during the 15:31 satellite flood,
     n02 (annulus) passed 88–90 % of windows and lagged ≤ 2.6 s, with 0 seeks.
   - The flood's onset clusters reached C3 voltage dumps before C2's cluster-rate limiter
     tripped: 4 dumps, against 0 for the same flood yesterday. Worth a look at the C3 end.
3. **Host time (§6.3–6.6).** Live now:
   - the GIL/poll knobs (n01/n02/n09);
   - the flag-byte LUT;
   - `rx4_pread_copy` on every half.

   **`update_dsart` does not rebuild C.** `_recv_ring` was built on the four search nodes at
   14:42 with `build_rr.sh`:
   - flags: setup.py's plus the interpreter's;
   - install: atomic rename, while stopped.

   A search node re-imaged or rebuilt from an older tree silently falls back to the numpy
   copy. Its start-up log says `ring copy pread-numpy`, and mon has `overlap.ring_copy`.
   Commit the build step to the provisioning / sync tooling.

   Next levers, by the round-4 profile:
   - fewer, larger copy calls (a ragged per-stream copy per increment);
   - skip the redundant heads read in `wait_window_into`;
   - cache `supports_stream_ranges`;
   - the `ondemand` CPU governor on the search nodes (cores idle at 1.0–1.3 GHz; untested).
4. **Pull the h23 live checkout and restart `dsa_monitor`**:
   - so the web-UI Start offers the baselines/KB set. Until then a web-UI Start **silently
     reverts to the stored gridded set**, today's engine; use `/control/start` without
     `opoint`, as here.
   - for annulus `emit`;
   - for the psrfold KB expected-response maps.
5. Add a post-Arm check to the dashboard: capture `arm=WRITING` × 32, search 64/64 streams.
   Root-cause the lost poke (§6.1).
6. Annulus before `emit`:
   - drop warm-up and partial-fan-in entries;
   - set the C2 cap from the steady-state rate;
   - fix localisation accuracy at the annulus (small-angle astrometry);
   - mixed box/annulus clusters use the median position;
   - the (−1, −1) MANUAL sentinel collision.
7. Injections: K was calibrated on gridded/nearest. Recheck it under KB, using (l, m) ladders
   at the box edges and corners.
8. Pre-existing, found today: **n01's cutouts are marked entirely invalid** by a few lost
   input rows (§6.2). Every event's n01 halves, i.e. coarse DMs 0/1/8/9/16/17, ship
   `row_valid = 0`. Make `CutoutImages.valid()` per-row, and look at n01/n02's link loss.
9. Pre-existing:
   - `test_inject_2x` stale assertion;
   - `dsart_c2` has no `PYTHONHASHSEED`;
   - the C3 fired-log 0.002 rad tolerance.
   - `tests/transport/test_recv_ring_assemble_validity.py::TestParity::test_overrun_counter_bumped_on_lapped_slot`
     fails on unmodified ca573bf, the same as with the new `.so`.
10. **psr tap host budget.** While recording, the tap runs 4–14 ms host per cycle against its
    3 ms budget (§7):
    - over-budget cycles: 1569 for B0940+16, 993 for B1133+16;
    - lag pauses cost 4.1 % and 1.3 % of rows.

    Since cab5504 nothing is dropped. The fix is to move the tap's per-row host work onto its
    GPU path, or onto the C copy.
11. **psrfold expected S/N.** For narrow pulses folded below the fine-DM floor, the model takes
    the catalogue W50. B1133+16's on-pulse window was ~28 ms against W50 5.9 ms (§7.2). Use the
    fold's effective width (bins × bin width), or convolve with the 256-bin resolution, before
    comparing efficiencies across pulsars.
12. **Fan-in partial share 5 % → 34–45 %** (§6.7). Missing rows are still 0.01–0.11 %. Is it
    timing (the engine now at the frontier) or the copy path? To check:
    - at the next restart, put one half on numpy (`DSART_X2_RING_C_HALVES: "0"` keeps C on half 0
      only);
    - compare per-DM `fanin_windows_partial_total` and `fanin_rows_missing_total` between the two
      halves of one node;
    - publish the reader's per-state row counters (`counters()["reader"]`) in mon, so HOLE
      (lost) can be told from not-yet-written (taken early).

    If timing, a slightly later take (or a per-stream grace) would trade ~ms of latency for
    those rows.
14. **Restart transients reach Slack.** After every arm, a pair of faint (S/N 11–13), low-DM
    (117–240), n = 1–2 clusters is dumped at arm + 240–250 s, just after C2's 180 s
    `startup_grace` ends. C3 has `r12 = n/a (no data at the trigger)` for them, so nothing vetoes
    them.
    - 12-05: 8 of the 11 sky KEEPs posted between 11:14 and 14:58 were these (boyy, stbr, cazs,
      qtjg, emjg, vgvp, syul, mbpa), one pair per restart.
    - The pre-kbring 04:52 restart did the same (ibyi/qoly, arm + 246 s). C3 rejected that pair
      only because R1 fired.
    - So it's a restart artefact, multiplied by today's restarts, not KB.
    - Fix options: lengthen the grace to ~300 s, or have C3 not KEEP a no-data-at-trigger event
      within ~5 min of an arm.
13. **Flood latency** (§6.7). During the daily 15:31 satellite flood, ~10 % of windows exceeded
    181 ms, with ≤ 2.6 s lag and 0 seeks. It is host-side C1 load: metering / clustering of
    thousands of rows per minute.

## 10. Evening follow-ups (2026-12-05, after the 1.75 decision)

### 10.1 Decision and deploy

The user picked **KB 1.75²** (~16:30). fb53a1d (x2/main) runs it on every half with the annulus
in shadow and the GIL/poll knobs; the per-node A/B in `hostargs` is retired; armed 16:43:37.
`dsart_c2` now has `PYTHONHASHSEED=0` (systemd drop-in). Seven follow-up work packages ran in
parallel (§10.6) and were integrated on x2/kbring.

### 10.2 CPU governor: `ondemand` costs 17 ms of p99

Crossover A/B on the live fleet (`mon_sample_gc`, 12 s samples, medians per 11-min window):
B0 16:49–17:00 all `ondemand`; W1 17:01–17:12 n01 + n09 `performance`; W2 17:13–17:24 n02 + n13
`performance`.

| metric | effect of `performance` | drift W2 − W1 |
|---|---|---|
| p99 (64-cycle) | **−16.9 ms** | +2.5 |
| host p99 | −15.8 ms | +2.8 |
| p50 | −1.5 ms | −0.4 |
| GPU duty | 0.00 | 0.00 |

The worst half, n01 h0, went from 33 % to 95 % of samples within 181 ms. The gain is host time
(cores idle at 1.0–1.3 GHz under `ondemand` and ramp too slowly for the 134 ms cycle).
All four search nodes have run `performance` since 17:24. **That is runtime sysfs only:**
Ubuntu's `ondemand.service` (Type=idle) resets it late in every boot.
`tools/ops/cpu_governor.sh install` (0507f1f) disables that unit and installs a oneshot; it
has NOT been installed on the nodes (the user's call).

### 10.3 Injection ladder: the KB position response, measured on-sky

21 fixed-fluence Gaussian injections at DM 500 (`fire_ladder.py`, 17:28–17:54, inject bot paused),
at **pixel-centred** positions (5/3 px centre, 124 px edges as in `test_owner_kernel_snr`), three
sign patterns per position, matched to C2 Level3 events (20/21 matched; the 21st was detected at
S/N 26.4 and logged `log_only` by C2):

| position | w16 S/N (n=3) | w16 rel. centre | w128 rel. centre (n=2) | chain model (§3) |
|---|---|---|---|---|
| centre (5, 3 px) | 26.1 | 1.000 | 1.000 | 1.000 |
| cal probe (0.009, 0.009) | 23.4 | 0.898 | – | – |
| l edge (124 px) | 21.0 | **0.804** | 0.825 | 0.800 |
| m edge (124 px) | 21.1 | **0.811** | – | 0.836 |
| corner (124, 124 px) | 18.1 | **0.693** | 0.648 | 0.666 |

Per-shot scatter is ~±1 σ at S/N ~20, so the on-sky response matches the production-chain
model to within the noise everywhere in the box.

**Injection K under KB:** at the cal-probe position, where the bot's K is calibrated, w16 read
23.4 against 22.0 predicted (×1.06), and centre shots ×1.19 at both widths. The bot's hourly
re-calibration absorbs the ×1.06; nothing else needs changing.

### 10.4 Injection K: the recal guard had locked in a poisoned K

`dm0500@w0064` held K = 178 k (from a ~11-24 probe), ×4.3 below its neighbours (w32 747 k, w128
766 k). On 12-04 10:50 the bot measured the correct 783 k, but its recal guard rejected any
change > ×3 and **wrote the bad K back**. Every later recal would have been rejected the same
way. Its science shots since 11-29 fired **2.7–4.1× brighter than their target** (59–85 σ for
targets ~20; two more never reached C2).
- Data fix: re-calibrated by hand (`/control/inject_calibrate`, F = 2.6e-4, 17:55) → K 825 k.
- Code fix 46ef8e2: the restored entry records `rejected_K`; a later probe within 25 % of it is
  accepted. `test_inject_bot.py` 55 passed on n13.
- It was the only guard rejection in the bot journal since 11-20.

### 10.5 Every C2 cutout stalls the whole search fleet for 10–20 s

During the ladder, every injection (and the bot's 17:25 cal probe) was followed by **all 8
halves** going to p99 240–290 ms for 10–20 s, with ring lag up to 1.85 s, then recovering.
0 seeks, so latency only, no data loss. The trigger is C2's cutout request: every search half
re-images the cutout window (about 16 s per half), on the same GPU/host as the live search.
This is the main flood-latency mechanism of §6.7 / §9.13: the 15:31 flood's four cutouts cover
~9 % of windows against the ~10 % observed, while C1 itself cost only ~10 ms per cycle (§10.6).
**Next lever:** run the cutout re-imaging at low CUDA-stream priority and/or rate-limit it, so
it yields to the live cycle.

### 10.6 Work packages

| branch | result |
|---|---|
| x2/fu-arm (ab9a90d) | **Lost arm poke root-caused:** each capture's control thread re-binds its socket every 512 ms and the timer wheels align, so P(both captures deaf) = 0.83 per instant. The fix binds it for the process lifetime. `dsart_rt` now confirms UTC_START (re-poke every 0.25 s, up to 5) and writes `/mon/corr_rt/<n>/arm_verify`. Dashboard `/control/arm_check` + a Control-tab banner. |
| x2/fu-cutout (9a96668) | **Per-row `row_valid`:** a row is valid when every fine DM had ≥ 75 % of its 64 stream inputs. n01's cutouts are no longer all-invalid (`complete` on qtjg/syul/stbr replays). Plotter, C3 `cube_veto` and R12 mask rows instead of whole DMs; old cutouts read as before. |
| x2/fu-transient (ad20af3) | **Restart transients and post-arm blindness root-caused (§9.14):** corr_fast's warm-up dummies (~17× sky power) seeded the RFI array-burst detector, and `reset_warmup()` never cleared it. So the core group fired on every sample and zeroed the whole band from ~arm + 57 s to ~arm + 245 s on every corr node; the excision edge plus the Layer-1 sigma floor made the faint low-DM pair. The fix re-seeds the detector (and persistence) after the warm-up. The psrfold "post-arm blind period" is this, not quantiser NO_DATA. |
| x2/fu-c1flood (f7cf867) | Vectorised C1 decode/merge: flood host time per half 10.5 → 3.4 ms p50 (18 → 5 ms p99), scatter worst case 157 → 16 ms; emitted rows bit-identical (159 equivalence tests). C1 was never the flood p99 cause (§10.5). |
| x2/fu-ringcopy (ce69441, 81858c5) | `rx4_pread_copy_ragged`: one GIL-free call per increment, ~15–20 % less fetch-thread CPU. Per-DM row-state mon (`ring_rows_{present,hole,missing,…}`, late-stream fields) to separate loss from timing in partial windows. The `test_overrun_counter_bumped_on_lapped_slot` failure (§9.9) was a real 1x lap-rule bug, fixed. `tools/ops/rebuild_c_ext.sh` (content-stamped, atomic) + `fleet_update` step 7, closing the §9.3 `.so` trap once h23 is pulled. |
| x2/fu-psr (3598398, e51501a) | Tap launcher host path (one H2D, two launches per 8 jobs, one D2H). Expected S/N uses the effective width (log-efficiency scatter 0.405 → 0.320 dex over six folds). **Ring tap:** box / ring / mixed jobs (schema 2), 11 → 19 catalogue transits/day at DEC +16.27. The phase–time plot marks each sub-integration's source with a strip (box light, ring hatched dark, mixed dotted), labelled switch lines and a legend. Ring jobs only go out when every half reports `psrtrack.ring`. |
| x2/fu-annulus (272dc56, 9d96bfa) | Annulus emit gate + own burn-in, C2 annulus policy, peak-member position, sentinel fix, exact sky inverse (call sites held); see §10.7. |
| (mine) | 0507f1f `cpu_governor.sh`; 46ef8e2 recal guard. |

**n01/n02 link loss is in the switch fabric** (cutout agent, read-only):
- n01's data NIC sees CRC errors at 5.7e-4, equal to its cutout input loss; symbol errors equal
  CRC errors; there are no host drops.
- The losses hit all 4 sub-band streams of 1–3 corr chgroups. The set changes at every arm, and
  the same corr node's flows to n09/n13 are clean.
- That points to a corrupting inter-switch / LAG / ECMP member that only some flows hash onto,
  which needs switch port counters to confirm.
- Separately, n01's RX lane 1 is at −2.2 dBm.

**Running tests on a live corr node costs real-time data.** Partial-window bursts on all four
search nodes (10–15 % at 17:17–17:21) coincided with agents' pytest runs on n03, whose corr_fast
then went over its 67.1 ms block budget on 51 % of blocks. `tools/x2/prod_guard.sh` already
refuses x2 work on corr nodes while observing; use `node_cpu_tests.sh` on a search node (guarded)
or a stopped node.

Integrated tests on n13 (guarded, CPU), x2/kbring at f59e2f6 + 46ef8e2: 20 files touched by the
merged branches, about 403 passed, 3 skipped, 0 failed; `test_inject_bot.py` 55 passed.

### 10.7 Annulus emit prerequisites (x2/fu-annulus, 272dc56 / 9d96bfa), still in shadow

All seven §9.6 items are implemented; **emit stays off** (no config change).
- **Search side (`annulus.py`):** `AnnulusEmitGate` with its own rules, applied in order: ghost,
  warm-up, partial fan-in (0x80), 12σ, no q64, arm balance, dense, multi-DM, hot column. In shadow
  it logs exactly what emit would send. `AnnLayer2` replaces the box Layer-2 burn-in for the
  annulus: the post-arm S/N 40–60 burst came from Welford's first-cube seed.
- **C2 (`annulus_policy.py`):** annulus row cap of 60/min (burst 120), a 2.5 s hold so a box
  member can join, a broadband veto, its own 30 s holdoff and a fire cap of 2/h. Clusters with an
  annulus member take the peak member's (l, m). The (−1, −1) MANUAL sentinel is now decided by the
  flag.
- **Replay of today's shadow JSONL (3.57 fleet-hours)** through the gate and a C2 simulator:

  | | C1 annulus rows/h | fleet events/h | annulus-only fires/h |
  |---|---|---|---|
  | before (emit on) | 13,516 | 120.8 | 7.29 |
  | as shipped | 35.3 | 4.8 | 1.1 |

  The trade-off is the literal 0x80 drop: about 64 % of events are partial fan-in, 90 % of those
  with vf ≥ 0.9. `min_valid_fraction` 0.9 is the knob.
- **Held for the user: the exact (l, m) → sky inverse at the call sites.** `dsart.coinc.sky_position`
  inverts the instrument-frame model exactly (round trip < 0.05"). Against it, the old small-angle
  recipe is 3–7' off at the box edge and 8–16' at the annulus edge, mostly Dec, from the
  cos(lat − dec0) compression of the m axis.
  - Wiring it into the Slack card (`candidate_card.py`) and the dashboard (`event_astrometry.py`)
    would move **every** candidate's reported position, box included, by up to ~4–5' at the box
    edge.
  - The only on-sky check (B1933+16, 260709vmue, 1.3') sits at m ≈ 0.05°, which does not test the
    m axis.
  - So the call sites stay on the old recipe (6b8e9f6); the module and its model tests are merged.
  - Re-apply from 272dc56 once approved, ideally after a real source at |m| ≳ 1° checks it.

### 10.8 Second deploy (x2/main 6b8e9f6, armed 18:36:30)

Stop 18:14:01 → `update_dsart` (20/20 at 6b8e9f6) → `_recv_ring` rebuilt on the four search nodes
(`rx4_pread_copy_ragged` present) → GPU tests on stopped n13 → start → arm.
- **GPU tests on stopped n13**, all passing:
  - `test_psr_tap_launcher_gpu` 3 passed, 1 skipped;
  - `test_annulus_gpu` 6 passed;
  - `test_psr_tap` 23 passed, including production size;
  - `test_psr_tap_kb` 30 passed.
- **Incident, ~12 min.** `tools/ops/dsart-rt services restart` was meant to load the new
  `dsart_rt.py`. Instead it **started a second orchestrator on every corr node**: production
  orchestrators are session-launched, and the `dsart-rt` user unit is disabled. Both answered
  `start`, giving duplicate captures and corr_fast, and corr_fast was ready on only 3/16 nodes.
  Recovery: stop, stop the unit on the 16 nodes, check exactly one orchestrator per node, start.
  No data flowed (nothing armed). The original orchestrators were kept, so **the arm-confirm
  re-poke in `dsart_rt.py` is not loaded yet**. It needs `_orch_relaunch_cmd` after killing each
  orchestrator. The capture C fix also still needs a rebuild on the corr nodes. Arm was verified
  by hand: 32/32 captures WRITING.
- **Ready at 18:36:16:**
  - all 8 halves log `ring copy pread-c`, `ragged increments` and `annulus shadow`, with no
    tracebacks;
  - all 8 halves report mon `psrtrack.ring = true` and `psrtap-3`.
- **Restart-transient fix verified live:** the array-burst core `fired_fraction` was 0.000 on all
  16 corr nodes over arm + 51 … 292 s, where every earlier arm had 100 % from ~57 to ~245 s.
  - The two dumps at arm + 245 / 266 s (eeam DM 548, nnhd DM 360) had data at the trigger.
  - C3 rejected them on R12 (a 1355.3 MHz line) and R1, so neither reached Slack.
- **Latency, 18:40–19:10** (`mon_sample_gc`, 137 sample times; `performance` governor):

  | | p99 (64-cyc) | p50 | host p99 | windows ≤ 181 ms, excl. cutout spikes |
  |---|---|---|---|---|
  | 8 halves, range | 132.0–146.7 | 129.1–143.9 | **8.7–10.7** | 100 % (n13 h1 99 %) |
  | same fleet 17:26–17:42 (fb53a1d, `performance`) | 137.7–157.2 | 133–145 | 10.7–19.5 | 96–100 % |

  - Fleet p99 excluding spikes: median 141.1, 90th percentile 146.5.
  - Host p99 fell ~40 % from the ragged copy, C1 vectorisation and the tap launcher together.
  - 10 sample times were fleet-wide cutout spikes (§10.5), lag ≤ 1.6 s, 0 seeks on every half.
  - The worst half, n01 h0, sits at 146.7; it was 187 this afternoon under `ondemand`.
- **Fan-in diagnostics (new row-state mon, first 6 min):**
  - writer-declared HOLE rows appear only on n01 (6.4e-5), which is its link loss;
  - not-yet-written (MISSING) rows are 0.8–1.0 % on every node, i.e. timing;
  - partial share is ~24 %;
  - the late streams are structured: streams 0–3 lead (133–213 late windows per DM), then 12–15,
    and every stream ≡ 3 mod 4. That points at one corr chgroup's TX and the last-sent sub-band of
    each, and n03 is not loaded now. Mapping streams to corr nodes is the next step for §9.12.

### 10.9 What the user has to do

1. **Pull the h23 live checkout to x2/main (6b8e9f6)**, then restart:
   - `dsa_monitor`: Control-tab arm check; `fleet_update` step 7, which rebuilds stale C extensions
     on every node at the next `update_dsart` (~2.5 s per `.so`, three per node the first time);
   - `dsart_c2`: per-row cutout masking in the plotter, annulus policy (inert in shadow),
     cluster-position and sentinel fixes;
   - `dsart_c3`: per-row cutouts in `cube_veto` / R12;
   - `dsart_inject_bot`: the recal-guard fix;
   - `dsart_psrfold`: ring / mixed jobs, the effective width, and the plot's box/ring source strip.
     Ring jobs start once psrfold sees `psrtrack.ring` on every half, which they already report.
2. **Decide:**
   - persist the `performance` governor (`tools/ops/cpu_governor.sh install` on the 4 search
     nodes);
   - the held exact sky inverse (§10.7);
   - annulus emit, and its 0x80 / 0.9 setting;
   - whether to relaunch the corr orchestrators (arm confirm) and rebuild the capture binary
     (`setup.py build_ext`, while stopped).
3. **Network:** read the error counters on the ISL / LAG ports toward n01/n02's switch (§10.6).
4. **Next engineering lever:** run cutout re-imaging at low priority and rate-limit it (§10.5).
