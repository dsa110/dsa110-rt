# Slow-transient imaging search — design and contracts

Plan: `scratch/slowtrans/DSA110_slow_transient_plan_v2.pdf` (workspace). Prototype scripts that this package
productionises: `/home/ubuntu/vikram/dev/scratch/slowtrans/*.py` (fastvis, ms_writer, nvss_mask, peel_lite,
detect, products, cutout, inject_corr, selfcal_test, run_chunk.sh, masktest.sh). Config: `configs/slowtrans.yaml`.

Search 13 / 26 / 52-s windows (1 / 2 / 4 integrations of 12.885 s) in model-subtracted per-integration images of the
core baselines (|uv| > 50 m) of every 5.15-min slow-vis chunk, as the chunks arrive. Stokes I only.

## Hosts and flow

```
h23  correlator/*.hdf5 ──(feeder: discover, Sun check, pick bcal, rsync)──► h20 incoming/<key>/ + job.json
h20  worker x2: write MS ─ AOFlagger ─ NVSS-masked CLEAN ─ (selfcal) ─ peel-lite ─ residual images ─ carry ─
     detect ─ group ─ products ─► out/<date>/<key>/ (chunk.json, events.json, PNGs, npz, DONE)
h23  feeder pulls bundles ─► products/<date>/<key>/ ─► db.ingest_bundle ─► SQLite ─► web tab (port 5779 / dsa_monitor)
```

`<key>` = `common.stamp_key(stamp)` e.g. `2026-12-07T060152`; `stamp` = ISO `2026-12-07T06:01:52` = the earliest
sub-band file stamp of the chunk (`common.group_chunks`).

Control is MANUAL: the web page has Start / Stop. `db.pipeline_state()` is read by the feeder every poll; when
`stopped`, no new chunks are sent (in-flight chunks finish and are ingested). On Start, chunks newer than
`feeder.backfill_minutes` are queued. No SNAP-restart awareness (user decision 2026-12-07).

## Components and file ownership (one owner per file)

| File | Owner | Runs on |
|---|---|---|
| `configs/slowtrans.yaml`, `src/dsart/slowtrans/common.py`, `db.py`, `template.py`, this doc | lead | both |
| `src/dsart/slowtrans/msprep.py` (writer), `imaging.py`, `peel.py`, `selfcal.py`, `carry.py`, `inject.py`, `worker.py`, `systemd/dsart_slowtrans_worker.service`, `tools/ops/slowtrans_deploy_h20.sh` | proc agent | h20 |
| `src/dsart/slowtrans/detect.py`, `group.py`, `products.py`, `spectra.py`, `cutouts.py` | detect agent | h20 |
| `src/dsart/slowtrans/feeder.py`, `calsel.py`, `systemd/dsart_slowtrans_feeder.service` | feeder agent | h23 |
| `tools/dashboard/dsa_monitor/slowtrans_pages.py`, `slowtrans_app.py`, `templates/slowtrans*.html`, `src/dsart/slowtrans/saving.py`, `systemd/dsart_slowtrans_web.service`, the nav-tab line in `templates/base.html` | web agent | h23 |
| `tests/test_slowtrans_*.py` | each owner for its own modules | |

Agents do NOT commit; the lead commits. Do not edit files you do not own: ask the lead (SendMessage to main).

## Environments

* h23: `/home/ubuntu/anaconda3/envs/casa38/bin/python` (dsacalib, casatools, casacore, h5py, astropy, etcd3) for the
  feeder; `/home/ubuntu/anaconda3/envs/dsart_h23/bin/python` (Flask) for the web app. wsclean 2.5 at /usr/bin.
* h20 (`ssh lxd110h20.pro.pvt`, Ubuntu 18.04, 40 threads, also runs etcd + InfluxDB: be gentle): 
  `/home/ubuntu/anaconda3/envs/casa38/bin/python` (casatools, casatasks, casacore 3.4, h5py, astropy 5.0, scipy,
  matplotlib, yaml; NO dsacalib, NO flask). Do NOT pip/conda install into casa38 (etcd2db bridge uses it); if a
  package is missing, tell the lead. wsclean 2.5 + aoflagger 2.10 from apt at /usr/bin. Code is rsynced to
  `/home/ubuntu/proj/slowtrans-rt` (`src/` on PYTHONPATH, `configs/`); set `DSART_SLOWTRANS_CONFIG` and
  `DSART_SLOWTRANS_NVSS_DIR=/dataz/slowtrans/nvss`. Always `export MKL_INTERFACE_LAYER=GNU,LP64`; no `set -u`.

## h20 inputs (written by the feeder)

`/dataz/slowtrans/incoming/<key>/` holds the chunk's `*_sbNN.hdf5` files and, written LAST via rename,
`job.json`:

```json
{"stamp": "2026-12-07T06:01:52", "key": "2026-12-07T060152", "files": ["2026-12-07T06:01:52_sb00.hdf5", ...],
 "n_subbands": 16, "bcal": "2026-12-06_2253+161_2253+161_bcal", "bcal_dec_deg": 16.15,
 "template_sig": "08437d81da", "dec_pointing_deg": 16.25, "sun_sep_deg": 92.1,
 "prev_stamp": "2026-12-07T05:56:43" | null,
 "injection": null | {"id": "inj_2026-12-07T060152", "ra": 123.4, "dec": 16.9, "s_true_mjy": 55.0, "t0": 7, "nint": 3},
 "config_hash": "abc123", "queued_utc": "..."}
```

* bcal tables: `/dataz/slowtrans/cal/<bcal name>/` (CASA table dir copied from h23 `calibration.cal_dir`).
* templates: `/dataz/slowtrans/templates/<sig>/{core.ms, all.ms, antpos_itrf.npy, signature.json}` built on h23
  by `template.build()` (dsacalib) — cross-correlations only, NO uv cut, columns DATA/FLAG/WEIGHT/... (no MODEL /
  CORRECTED). `antpos_itrf.npy[a]` is the ITRF position of uvh5 antenna number `a` (as `fastvis._itrf_positions`).
  The writer flags |uv| < `imaging.minuv_m` per row & integration, so templates survive Dec changes. A chunk whose
  signature differs from every template waits until the feeder builds one (~10 min).
* NVSS: `/dataz/slowtrans/nvss/nvss_min{40,100}mJy_260201873_1652483594.npz` (copied from h23 sky_monitor).

## Worker (h20)

Claim: atomically rename `incoming/<key>/job.json` → `job.claimed.<host>.<pid>`; process oldest first. Per chunk a
fresh MS `work/<key>/core.ms` (copy of the template; kept with the raw for `retention.h20_raw_hours` so spectra /
cutouts of events detected in the NEXT chunk's carry region can still read it). Steps & budget (12 threads):
write 35 s, AOFlagger 12 s, NVSS mask + deep CLEAN 107 s, selfcal (bright fields only) ~140 s, peel 45-75 s, residual
images 35 s, carry + detect + products < 60 s. Phase centre = HADEC(0, pt_dec) at chunk mid → J2000 via casatools
measures. DATA holds bcal-calibrated visibilities (MS convention: conj(uvh5), −uvw); MODEL_DATA = deep-CLEAN model +
peel fits; residual = DATA − MODEL_DATA (or CORRECTED_DATA − MODEL_DATA after selfcal: record `data_column`).

Residual cube: `cubes/<key>.npy` float32 (24, 1200, 1200), Jy/beam image units, plus `cubes/<key>.json` with the FITS
header of the residual images (WCS, SIN, 20″ px) and per-integration mid-times (MJD). Retained 48 h.

Carry: before detection, the last `search.carry_ints` (11) integrations of the PREVIOUS chunk's cube are reprojected
onto this chunk's grid (image-plane, bilinear via WCS; pixels outside the previous footprint = NaN). If the previous
chunk is still processing, wait up to 10 min, else proceed without carry (record). A triplet/step test covering
indices [a, b) of the combined cube (carry first) is evaluated only if b − 1 ≥ n_carry (it touches new data) and
a ≥ 0, so every window position is tested exactly once across the chunk boundary.

Injection (job.injection non-null): after writing the MS and before flagging, add a point source of apparent flux
`s_true_mjy/1e3 × pb(r) × fluxscale_default` to DATA for integrations [t0, t0+nint) (raw files untouched).

Injection campaign (`injection.campaign`, user request 2026-12-09): for chunk stamps in [start_utc, until_utc) the
feeder injects into every chunk, nint from a list (1/2/4/8 = 13/26/52/103 s), the BEAM-ATTENUATED flux s_pb =
s_true × pb(r) log-uniform in `s_pb_mjy` (5-300 mJy; every radius samples the threshold equally), r uniform in area
≤ 2.5°; job.injection then also carries s_pb_mjy, pb, campaign. Outside the window the hourly settings apply again
with no change. Analysis (read-only on the DB/bundles): `scratch/slowtrans/completeness/completeness.py` - outcome
per injection = presented (own chunk `injection.recovered` or the NEXT chunk's `prev_injection.recovered`) /
rejected:<reasons> (rejected.json) / missed; per width a logistic in ln s_pb with a plateau, fitted on s_true ≥ 40
mJy (clear of `min_true_mjy`), and the survey curve vs intrinsic flux = 1[S ≥ min_true] × ⟨C(S pb(r))⟩ over the area.
First campaign: c48h-20261209, 2026-12-09 06:30 → 12-11 06:30 UTC. From 16:49 UTC 12-09 (user decision) `s_true_min_mjy`
40 keeps every injection clear of the 30 mJy floor: s_pb is drawn first (lower bound → 40 × pb(r_max) = 8.9 mJy) and
r uniform in area where pb(r) ≤ s_pb/40 (before, 32 % of draws only met the floor; ~3.5× more usable below 25 mJy). From
21:21 UTC 12-09 60: **injections are fainter than labelled** - inject_ms scales by `fluxscale_default` 0.46 but the
chunk's NVSS-bootstrapped fluxscale is ~0.63 (0.44-0.67), so to the pipeline an injection of s looks like a real
s × 0.46/fs (~0.73 s); recovered 13-52 s injections measure 0.72 of the label, 0.95 after that correction. Every
injection statistic quoted against the label (here and above) is ~27 % pessimistic; completeness.py uses the
effective flux. 60 nominal ≥ 41 effective up to fs 0.67.

**c48h-20261209 results** (final analysis 2026-12-11 07:23 UTC; 559 chunks: 520 injected and processed, 39 A-team
skips, 0 failed; effective flux; 68 % bootstrap intervals; out_c48h-20261209/ in the analysis dir):

| width | n (fit) | S50 s_pb [mJy] | S90 s_pb [mJy] | plateau | S/N at C=0.5 | survey S50 / S90 (intrinsic, r ≤ 2.5°) | flux measured / injected |
|---|---|---|---|---|---|---|---|
| 13 s | 117 (113) | 26.7 [25.1, 28.5] | 36.0 [32.3, 38.5] | 1.00 | 8.1 | 58 / 109 mJy | 0.94 |
| 26 s | 129 (116) | 22.8 [20.9, 25.5] | 33.9 [28.2, 50.7] | 0.94 [0.92, 1.00] | 8.6 | 51 / 109 mJy | 0.94 |
| 52 s | 126 (113) | 18.9 [17.0, 20.7] | 33.2 [25.5, 51.0] | 0.94 [0.92, 0.98] | 10.5 | 42 / 99 mJy | 0.91 |
| 103 s | 148 (134) | 18.6 [16.8, 20.4] | 34.5 [27.2, 42.4] | 0.98 [0.97, 1.00] | 9.9 | 40 / 96 mJy | 0.64 |

The fits describe the binned data (every bin |z| < 2; χ² 0.5/4, 7.8/8, 4.5/8, 6.1/9). C=0.5 lands at 8-10.5σ of the
window noise, not at nsig 7: the threshold is on the pipeline's own S/N, and the longer widths lose signal to the
detrend. 103-s events are searched with ≤ 52-s windows, so they gain little over 52 s and measure only 0.64 of their
flux. Above 40 mJy, 298/311 (95.8 %) were presented. Losses: structured_field 5 (1.6 %), moving-track 3 (1.0 %; a
stationary bright injection joined to a satellite track: 12-09 21:40 at 259 mJy, 12-11 01:46 at 105 mJy in a chunk with
9 moving + 18 narrowband rejections), narrowband 2 (0.6 %), missed 3 (1.0 %; one at the chunk edge, t0 22, not
recovered in the next window either; two in noisy chunks). 47 injections (9 %) were presented only through the next
chunk's window. RFI episode 12-10 20:41-22:25 UTC: six chunks with flag_frac 0.74-0.99 had NVSS-bootstrapped
fluxscale 0.04-0.31 (true gain unchanged, ~0.5), so event fluxes there are too high by up to ×13. completeness.py
replaces a fluxscale outside 0.3-0.9 with the campaign median; the pipeline has no such guard yet. Leak check: no
injection event entered the DB unflagged after fix 0b910fc (179 next-chunk matches flagged); the one leak is the
pre-fix 12-09 00:53 event (inside injection candidate 485).

The previous chunk's injection in this chunk's leading planes (re-injected into an overlapping window by
inject_prev; present in joint-carry planes, the injection being saved in the cube json) is matched too
(`worker.prev_injection_in_cube` → `group.match_injection(extra=…)`, 2026-12-09): its events are flagged
`injection: true` and kept beyond the event slots, and chunk.json `prev_injection` = {id, t0, nint (in this chunk's
planes), recovered, event_id, snr, rejected_match, rejected_reasons}. Before this, a test the previous window
deferred turned that injection into an ordinary event (12-08 19:44 from the 19:39 injection, missed in its own
chunk; 12-09 00:53 duplicating the recovered 00:48 one, merged into an injection candidate).

## Detection, grouping, vetoes (detect agent)

Statistics per window w ∈ {1,2,4}: `sym` D = S_w(t) − ½[S_w(t−w) + S_w(t+w)]; `step` = S_w(t) − S_w(t−w), both signs
(a negative step is a source that switched OFF: its bright side is the earlier window, report that). Local σ =
1.4826 × MAD in 40-px blocks (interpolated), floor = global MAD. Detection: local peak (9-px max filter) with
value > nsig·σ AND beam-corrected flux ≥ `min_true_mjy`, r ≤ `search_radius_deg`. Flux: s_true = s_app /
fluxscale / pb(r); per-chunk fluxscale from the deep image vs NVSS (≥ 8 sources) else 0.46.

Detrend. Each chunk has its own deep-CLEAN / drift model / peel / flux scale, so bright-source residuals (and
their cross-shaped PSF arms) JUMP at the chunk boundary, and the cross-boundary step statistic fired on them — 35 of
36 events of 08:57–09:12 UTC on 2026-12-07. First fix (`search.detrend: linear`, `detect.detrend_cube`): a robust
per-pixel line a + b·t removed from each chunk's 24 planes alone before the cube was saved. It removed the jumps,
but the free per-chunk slope tilts against a transient near either chunk edge. Current (`search.detrend: joint`,
`detect.detrend_joint`, `carry.detrend_for_search`, 2026-12-07 evening): cubes are saved RAW; the next chunk loads
all 24 previous raw planes (reprojected) and fits, per pixel, a + b·t + J·[t in this chunk] over all 48 planes (one
3σ clip pass). J absorbs the jump; the slope is pinned by both chunks. Pixels outside the previous footprint, a
missing previous chunk, or a previous cube saved detrended (by `linear`) fall back to the per-chunk line
(`chunk.detrended`, `carry_info.detrend_fallback`). Measured offline on the live raw cubes of 08:47–09:23 with the
real detector (7 passes; ~700 injections at ideal S/N 10, scored in both passes that see them):

| scheme | detections | injections ≥ 7σ | onsets t0 ≤ 2 | 6/9/12-int ending at chunk end (median S/N) |
|---|---|---|---|---|
| none | 846 | 0.99 | 0.97 | 10.5 / 9.4 / 9.8 |
| linear (per chunk) | 5 | 0.96 | 0.79 | 8.5 / 8.0 / 7.3 |
| joint (line + J, 48 planes) | 5 | 0.98 | 0.91 | 9.4 / 8.7 / 8.5 |
| joint without J | 859 | 1.00 | — | — |

(The 5 detections are the 09:02 test injection, kept at 7.6σ by both, plus for joint one 7.2σ boundary step.)
A quadratic term or fitting only the 11 carried planes was no better; harder clipping (3 passes at 2.5σ) gave 25
detections. A look-ahead fit over chunks N−1, N, N+1 (a half-chunk sliding window at the detrend stage, one chunk of
latency) recovered 0.99 vs 0.98 of 580 injections but made 40 detections vs 4 on the same cubes: rejected.

Boundary cusps (measured 2026-12-07 ~20:15). With joint, ~60 % of events still peaked within planes −3..+2 of a
boundary (25 % if uniform), nearly all step/step_off. Cause: a jump is absorbed by J, a change of CURVATURE is not.
The line-removed residual at the hottest pixels is a parabola in every chunk (mean |r| 1.24 at the chunk ends, 0.81
at planes 4–5 and 18–19 = the roots of P2), so adjacent chunks meet in a cusp. A fit of the drift model's beam to
6624 light curves of isolated unpeeled NVSS sources (133 cubes) showed the 3.4° Gaussian leaves a curvature of
−0.011 to +0.036 of the source flux at 2–3° from the beam centre (E–W asymmetric). `imaging.drift_beam` (exp(−4 ln2
(x/3.484)² − 0.0022 x⁴), x = r f/1405 MHz, centre 0.059° west) leaves ≤ 0.005 (χ² −2491; held-out halves −1130 /
−1342). Peeled sources are unaffected (peel fits a free amplitude per integration and sub-band). If the boundary
excess survives this, the fallback is overlapping imaging windows (each chunk imaged with the previous chunk's last
11 integrations, ~1.46x imaging), so every boundary test sits inside one consistently modelled window.

Overlapping imaging windows (`search.window.mode: overlap`, 2026-12-07 ~23:50). The drift beam did NOT remove the
boundary excess: at a 4.5σ replay the boundary/interior blob rate was 1.82 before and 1.86 after. The artefacts are
excursions in the first/last ~4 integrations of every IMAGED MS (e.g. −12.9, −8.9, −5.8, −2.2 mJy at a source-free
position; N–S stripes and 1.52° grating-lobe blobs), whatever its model, at both ends. So each chunk is now imaged
as ONE MS with the previous chunk's last carry_ints + edge_ints (11 + 4) integrations (39 in all; extended templates
`core_w39.ms` / `all_w39.ms` built on first use from the 24-integration ones). Phase centre = the meridian at the
WINDOW mid-time (`Geometry(phase_mjd_mid=...)`). One robust line per pixel is fitted on window planes 4..34 and
subtracted from all. `worker.window_tests` partitions the tests between windows so that each is evaluated once and
none on a window's first 4 planes; tests touching the last 4 are DEFERRED to the next window, which picks them up
(`lead` = n_carry − edge) where they are interior. Only sym w=4 tests (12 planes, longer than the interior overlap)
can still touch a trailing edge. The cube is saved as this chunk's 24 RAW planes (`window_n_carry` in its json), so
a chunk that cannot open a window (no previous raw on h20, a Dec or template change, a gap, or degrade ≥ 1) falls
back to the joint carry and, after a window, picks up the deferred tests from its carried planes. Injections: this
chunk's at MS offset 15, the previous chunk's at 15 − 24 (its last integrations fall inside the window).
Shadow test (h23, the 13 chunks 20:43–21:45, against the same chunks re-imaged in plain mode on h23 with the same
toolchain): boundary/interior 4.5σ blob rate 2.15 [1.94, 2.51] → 0.94 [0.84, 1.03]; raw ≥ 7σ detections 434 → 138,
of which at t −3..+2 284 → 19; interior ≥ 7σ 150 → 119. The injection in 21:19:17 was recovered at 13.2σ (production 13.3σ).
Imaging stages cost 1.4–1.8x (window of 39 vs 24 integrations); the previous chunk is read for its last 15
integrations only. Residual: small pile-ups of step w=4 blobs at the first/last allowed planes (window planes 4–8 and
27–31; a slow wave peaks where its tests are cut off). h23's wsclean 2.6 / aoflagger 2.13 leave much more slow-wave
structure than h20's 2.5 / 2.10 (plain mode ≥ 7σ detections 434 on h23 vs 31 in production on the same chunks), so the
shadow is a relative test only.

Within a chunk: (1) simultaneous detections within `sidelobe_merge_arcmin` → keep brightest (PSF sidelobes); (2)
same position (< `same_pos_arcmin`) at any time/width/statistic → one EVENT whose members list every detection.
Event flux & duration from the light curve at the peak pixel over the contiguous span ≥ 50 % of the in-window peak
(fixes S/2 step-halving of long events). Across chunks the DB groups events into CANDIDATES (db.ingest_event: same
position < 3′ and time gap ≤ 120 s), named after the max-S/N event: `ST<YYMMDD>_<HHMMSS>_J<HHMM><±DDMM>`
(`common.cand_name`, time = centre of the peak window, RA/Dec truncated).

No astrophysical vetoes (user decision 2026-12-07: "I don't want to throw out variable sources"): detections at
NVSS / bright-source positions remain candidates. `vetoes` stays an empty list on every stored event. Events carry
informational annotations: `nvss` (nearest NVSS source) and `near_bright` (a > 3 Jy apparent source within 15′).
Synthetic test injections are flagged `injection: true` (hidden from the default list, not vetoed).

### Auto-reject (instrumental tests, user decision 2026-12-07)

Events that fail either test are DROPPED on h20 (`products.run`): they never reach `events.json`, so never the DB;
`<bundle>/rejected.json` keeps each one with its test values, and chunk.json has `n_vetoed` + `rejected`
{n, narrowband, not_in_vis, moving, not_in_outriggers, rank}. Both tests use the residual visibilities phase-rotated to the event position
(`spectra.cube_spectra`, now for every event up to `products.max_plot_events`) and the SAME on/off planes as the
image step (`spectra.event_checks`); thresholds in `configs/slowtrans.yaml` `reject:` (deliberately conservative):

* `not_in_vis`: visibility S/N < 3 AND (visibility step / image step) < 0.4. The visibility light curve is NOT
  detrended. Measured 2026-12-07: both injections 0.97-0.98 (vis S/N 11-16), a GPS pass 0.83-0.97; the image-only
  artefacts were <= 0.43 with vis S/N <= 1.8. Mechanism: a smooth sidelobe / grating-lobe wave of a source drifting
  through the pattern is continuous in the visibilities, but the per-chunk linear detrend leaves a different residual
  at the end of one chunk and the start of the next, so the image steps at the chunk boundary. (Measured with
  `search.detrend: linear`; `joint` shares the slope across the boundary, so a wave that is close to linear over
  the two chunks no longer steps there, but a curved one can still leave a fitted J.)
* `narrowband`: inverse-variance S/N of the best window of <= 3 adjacent sub-bands (<= 35 MHz) / whole band >= 1.8,
  AND >= 7 sigma in the window (relaxed 2026-12-08 from 2.0 / 10 sigma, user decision: cands 402, 471, 332 were
  narrow-band 1.9-99 at 7.7-9.1 sigma; the 15 real events of 12-07/08 are <= 0.71). Originally 2.0 / 10 sigma: A flat spectrum gives 0.45-0.7 (injections 0.65); a ratio of 2 needs the signal
  confined to ~3 of the 16 sub-bands. Satellite and band-edge RFI gave 2.0-4.8 (24/27 and 11/11 at these
  thresholds). Chromatic far sidelobes of a distant source (low-band only) are caught too.
* `moving` (user decision 2026-12-07 evening): the event lies on a moving-source track (`group.moving_events` /
  `find_tracks`: >= 4 events within 6' of one constant-velocity line at >= 3 distinct times, 0.05-30 deg/min), with
  the previous chunk's events (kept and rejected, read from its bundle) as support so a pass crossing the boundary is
  caught whole. Needs no visibilities. On 2026-12-07 it found the GNSS passes at 09:28, 12:02-12:14 (the "band-bottom
  emitter") and 18:11-18:18 and nothing in any other chunk since the filters went live.
  Since 2026-12-13 (user decision, `reject.moving.iterate`): the union of the single-refit tracks and tracks refitted
  until their membership stops changing. The single refit decides membership from the line through the FIRST
  membership, so a member of a short, noisy track can stay out: V cand 973 (a satellite) was 4.3' from its final
  7-event line. Iterating alone also drops events (the line drifts; a grown track takes another track's members), so
  the union only ever adds. Over the December bundles: +4 events (973, two of the 12-07 18:11-18:18 pass, labelled
  sidelobe J2239+1712), 0 injections.
* `not_in_outriggers` (user request 2026-12-08; `spectra.outrigger_check`): run on every event that gets
  core+outrigger cutouts, so it needs no visibilities beyond those. fo = max of the outrigger diff
  (during - (before+after)/2, 3" pixels, tclean of the raw bcal-only all-antenna MS) within 30" of the core position;
  fc = core diff peak (central 3x3, the panel title value); same units (Jy/beam apparent). Rejected iff
  depth = fc/sigma_tot >= 4 AND fo + 1.5 sigma_tot < 0.6 fc, where sigma_tot^2 = sigma_outr^2 + (0.6 sigma_core)^2 +
  (0.15 B)^2 and B is the steady (mean before/after) outrigger flux at the position: the all-antenna MS is unpeeled,
  and a steady source leaves 5-11 % of its flux in the diff (13 field sources measured), so a flare of a bright
  source is never rejected on that residual. A rejected event keeps its panels/npz (listed with `files` in
  `rejected.json`), and its slot goes to the next-brightest event (`promote`: at most 1 per chunk, one more
  outrigger run). Measured on the 123 DB events of 2026-12-07/08 (scripts + per-event results in `scratch/slowtrans/outrigger_test/` of the workspace):
  - real point sources: 9/9 injections fo/fc 0.78-1.28 (<= 18" from the core position); steady NVSS sources within
    1.8 deg of the beam centre 0.61-1.44 of NVSS x PB x fluxscale (outrigger calibration is coherent);
  - candidates in the informative regime are not there: fc/sigma_outr >= 8 -> median fo/fc 0.32 (9 of 10 < 0.5),
    which is the noise bias of the 30" maximum;
  - point sources planted in the 113 non-injection outrigger diff images: lost ~0 / 0.1 / 1.3 % at a true fo/fc of
    1.0 / 0.75 / 0.6; observed 12/113 rejected (0/9 injections) - the 3C 454.3 field at 01:24-01:56, three events on
    the meridian at Jupiter's declination 12:34-12:50, events near the 8 Jy source at 05:47-06:19;
  - requiring an outrigger DETECTION instead (S/N >= 4 within 30") would reject 101/113 but also 49 % (65 % at 0.75)
    of real sources: most events' outrigger images are only 2-5 sigma deep at the core flux (median 3.9). The test is
    limited by that depth, not by the threshold; deeper outrigger images (natural weighting, steady-sky subtraction)
    would make it stronger.
  The test result is stored (`checks.outriggers`) for every event with outrigger cutouts, even with the test disabled,
  with `verdict` = are the outrigger images deep enough to judge the event (user request 2026-12-08): `useful` at
  depth >= min_depth (the test can reject), `marginal` at 2.5-4 (a real source would show, its absence proves
  nothing), `not useful` below (`spectra.outrigger_verdict`). The panels give sigma and the centre S/N in both diff
  panels plus a title line, and the web shows "core sigma, core+outr. sigma, the event would be N sigma in the
  outriggers, measured M sigma, depth -> verdict" (measured from the event npz for events processed before this).
* `structured_field` (user decision 2026-12-08, hard reject; `spectra.structure_check`): the event sits on bright
  steady structure that the outriggers do not confirm. The user classified 40 candidates of 12-07/08 (41 events) as
  bright EW sidelobe (17), bright NS sidelobe (14) and bright resolved / overlapping source (10) in the core+outrigger
  cutouts. With S = mean(outrigger before, after) - its median and fc the core flux: structured iff max |S| within 2'
  >= 2 fc (c2m) OR max(std of S's row means, std of its column means) >= 0.3 fc (stripe) OR the 90th percentile of
  |core diff row mean| (central 3 rows, beyond 9 px) >= 0.4 fc (core_line); confirmed iff outrigger fo/fc 0.6-2,
  outrigger S/N >= 5 and test depth >= 3. Rejected iff structured AND NOT confirmed: 39/41 of the user's artefact
  events (misses 350, 471), 0/15 real (11 injection, 4 PSR B1133+16) at their actual flux; a 7-sigma transient
  planted in each real-event field would be lost in 3/15 (~20 %, structured fields only), accepted by the user. Shares
  the outrigger test's slot promotion. Candidates of 12-07/08 failing it were deleted from the DB (backup
  `slowtrans-20261208-predelete8.db` + `-files.tar.gz` in /dataz/dsa110/database_human_annotations_backups).
A failed or impossible test (no visibilities for the planes, too few off planes, no outrigger cutouts) never rejects.

Field-wide gain label (user request 2026-12-08: a LABEL only, never hides or rejects; `spectra.field_gain_check`,
`products.field_gain_points`, `search.field_gain`): cand 358 (12-07 23:34, on the 368 mJy NVSS J204844+145446) was
that source riding a gain excursion: all 20 unpeeled NVSS sources > 30 mJy apparent in the field stepped +34 % (19
sigma) in the same three integrations, and the plane noise doubled. For every presented event: step (the panels'
during - mean(before, after)) at the unpeeled field sources (NVSS >= 100 mJy, > 30 mJy apparent, > 10' from the event,
at most 40), frac = sum(step a)/sum(a^2), its error sigma_step/sqrt(sum a^2) (sigma_step from 300 random pixels)
inflated by sqrt(reduced chi^2); pred = frac x the apparent flux of NVSS (40 mJy) sources within 1' of the event.
Labelled `field_gain.glitch` iff >= 3 sources, |frac| >= 0.05, >= 5 sigma and pred / observed >= 0.5. Prototype on the
saved raw cubes of 12-07/08 (`scratch/slowtrans/field_gain/`): 4/126 events (358, 454, 455, 456 - 456 also in the
user's 'resolved source' class), 0/11 injections; at random times in the same chunks |frac| reaches 5 sigma in 1 % of
windows. The outrigger tests cannot catch these (the outriggers see the same gain change).

`elongated` (user decision 2026-12-12, live on h20 since the ~16:45 UTC deploy): `checks.elongation` =
`group.event_elongation`, the second-moment axis ratio of the event's detection image (17×17 px) over the deep PSF's,
computed for every event (image-only, so also for events without spectra) before the rank cap; > `reject.elongated.max`
= 2.5 rejects. An unresolved transient cannot be elongated; a sidelobe spoke of a bright source is. On the DB at
12-12 15:00: 549 injection events ≤ 1.94, pulsar events ≤ 1.54, user-labelled real / known_variable / artefact ≤ 1.72;
16 of 28 user-labelled sidelobes, 2 of 8 rfi and 10 of 37 unreviewed at 2.5-5.1. Those 28 candidates (one event each)
were deleted retroactively 16:45 (backup `slowtrans-20261212-pre-elongdelete.db` + `-files.tar.gz`; script
`scratch/slowtrans/stokesv/del_elong_i.py` in the workspace). The visibility-S/N-only test that Stokes V uses
(`weak_in_vis`, STOKES_V.md) was NOT adopted for I: it would add 1 sidelobe and 2 unreviewed beyond `elongated` and
rejects PSR B1133+16 (vis S/N saturates at ~2 for a source variable outside the event; 4 of its 9 events < 3).

Known sources that the tests must keep (user decisions): planets / the Moon within `search.planet_annotate_arcmin`
(5′, `group.planet_near`, 2026-12-07) and known pulsars within `search.pulsar_annotate_arcmin` (3′,
`group.pulsar_near`, 2026-12-08: PSR B1133+16 scintillating through the beam gave cands 442-444) are labelled
(`planet` / `pulsar` on the event, chips on the web) and exempt from every auto-reject test (`checks.exempt`,
`group.exempt_reason`). The pulsar table `src/dsart/slowtrans/data/atnf_pulsars.json` is the bright subset of ATNF
psrcat v1.59 (571: S1400 >= 1 mJy, or S400 >= 10 mJy without S1400); regenerate it with psrcat on h23.

Only the brightest `products.max_events_per_chunk` (2, user decision 2026-12-07) surviving events of a chunk, by S/N,
are kept - the ones that get outrigger cutouts (`max_outrigger_events` 2, ~65 s each). The test injection is always
kept (so its recovery is measured). The others are listed in `rejected.json` with reason `rank` (chunk.json
`rejected.rank`).

Chunks with the Sun < 15° from the pointing centre are not processed (feeder: status `skipped_sun`).

## Bundle (h20 `out/<YYYY-MM-DD>/<key>/`, pulled to h23 `products/<YYYY-MM-DD>/<key>/`)

`DONE` is written last. `chunk.json`:

```json
{"stamp": "...", "key": "...", "status": "done"|"failed", "error": null, "config_hash": "...", "worker": "h20/1",
 "started_utc": "...", "finished_utc": "...", "n_subbands": 16, "ntimes": 24, "data_column": "DATA",
 "pointing": {"dec_deg": 16.25, "ra0_deg": 91.2, "dec0_deg": 16.21}, "mjd_start": 61381.25, "mjd_mid": ...,
 "bcal": "...", "bcal_dec_deg": 16.15, "template_sig": "...", "sun_sep_deg": 92.1, "flag_frac": 0.035,
 "fluxscale": {"value": 0.46, "n_src": 22, "used_default": false},
 "bright_sources": [{"name": "J2253+1608", "app_jy": 9.8, "r_deg": 0.5, "peeled": true}], "selfcal": false,
 "sigma_mjy": {"1": 1.17, "2": 0.83, "4": 0.64}, "sigma_true_centre_mjy": {"1": 2.5, "2": 1.8, "4": 1.35},
 "carry": {"from_stamp": "...", "n_ints": 11} | null, "n_detections": 3, "n_events": 1, "n_vetoed": 0,
 "injection": null | {... job.injection ..., "recovered": true, "event_id": "..."},
 "prev_injection": null | {"id": "inj_<prev key>", "t0": -4, "nint": 3, "recovered": true, "event_id": "...", "snr": 9.4,
                           "rejected_match": false, "rejected_reasons": null},
 "timings": {"write": 34, "aoflagger": 12, "deep": 107, "selfcal": 0, "peel": 50, "residual": 35, "detect": 8,
             "products": 20, "total": 270}}
```

`events.json`: list of

```json
{"event_id": "2026-12-07T060152_0", "stamp": "2026-12-07T06:01:52", "name": "ST261207_060412_J0603+1615",
 "utc_peak": "2026-12-07T06:04:12", "utc_start": "...", "utc_end": "...", "ra": 90.9, "dec": 16.26,
 "r_deg": 0.8, "pb": 0.85, "snr": 14.2, "s_app_mjy": 13.1, "s_true_mjy": 33.5, "duration_s": 51.5,
 "window_s": 51.5, "stat": "sym", "windows_fired": [25.8, 51.5], "n_det": 4,
 "members": [{"w": 4, "stat": "sym", "t": 10, "utc": "...", "snr": 14.2, "mjy": 13.1}, ...],
 "nvss": {"name": "...", "sep_arcmin": 12.0, "flux_mjy": 45.0}, "vetoes": [], "injection": false,
 "files": {"panels": "<event_id>_panels.png", "lc": "<event_id>_lc.png", "sblc": "<event_id>_sblc.png",
           "spec": "<event_id>_spec.png", "npz": "<event_id>_diag.npz", "outriggers": true}}
```

Products per event: core before/during/after (+ during − ½(before+after)) 96-px cutouts from the cube; core+outrigger
row via tclean on `all.ms` (written on demand from the raw) for non-vetoed events; beam-corrected light curve with
the span shaded (carry included); **16-sub-band light curves** and **time-integrated on / off spectra** from the
residual visibilities phase-rotated to the event position (Σ_bl w·Re[V_res e^{−2πi(ul+vm+w(n−1))/λ}]/Σw per channel — sign verified by injection; w = the residual images' Briggs-0 imaging weights (natural weighting was ~4× noisier)
and integration; on = event span, off = the before + after windows; channels binned by `spectra_bin_ch`; PB(f)
corrected), all arrays in `<event_id>_diag.npz`. Vetoed events: panels + light curve only.

## Bookkeeping (h23 SQLite, `db.py`)

Tables `chunk`, `event`, `candidate`, `label_log`, `save`, `control` — see db.py. Labels: unreviewed / real / rfi /
sidelobe / artefact / known_variable. Notes and labels are stored immediately (POST) with a timestamped history in
`label_log`; the DB is backed up daily with the other dashboard annotations (cron to add).

## Web (h23)

Blueprint `slowtrans` (`tools/dashboard/dsa_monitor/slowtrans_pages.py`), served standalone on port 5779 by
`slowtrans_app.py` (systemd --user `dsart_slowtrans_web.service`) until it is registered in dsa_monitor.
`/slowtrans`: status bar (pipeline state + Start/Stop, current bcal + age + Dec warning, last chunk + lag, today's
chunk counts by status, noise, injection recovery, saved GB) and the latest 10 non-vetoed, non-injection candidates
as cards. `/slowtrans/search`: date range, S/N range, timescale checkboxes (13/26/52 s), cone (RA, Dec, radius;
sexagesimal or deg), label, include vetoed / injections. `/slowtrans/cand/<id>`: full card + members + repeats.
`/slowtrans/chunks`: recent chunk table. POST label / note / save / unsave / control.

Save (`saving.py`): hard-link (`os.link`, same filesystem verified) the 16 sub-band files of every chunk the
candidate spans plus one chunk either side into `saved/<name>/raw/`, copy the bundles, the bcal table and write
`manifest.json`; the deletion deadline (`common.deletion_time`) is shown on each card; after it the button is
disabled. Unsave removes only the saved directory's links. Never touch `corr_dir`.
