# Pulsar transit folding (psrfold) -- shared contract (2026-12-04)

Goal: every catalogue pulsar with S1400 >= 0.5 mJy (any DM) that transits the 2x
field is folded automatically from the search's own data: a 64-channel
"pulsar beam" filterbank is formed on the GPU at the pulsar's exact position,
folded with its ephemeris, measured (S/N vs expected), stored in a database
and shown on the dashboard. First live targets (UTC, HA=0): B1842+14 21:43
(dress rehearsal); B1913+16 22:14, B1916+14 22:17, J1922+1733 22:21,
B1924+16 22:25, J1935+1726 22:33, **B1933+16 (J1935+1616) 22:34** (the
deadline). Everything deployed and running by **21:30 UTC**.

**Real time first.** The search must never be slowed: the tap is timed every
cycle, has a cap on concurrent jobs (drops the lowest expected S/N first),
**pauses** while the half's ring lag is above `--psrtrack-budget-lag-ms`
(600 ms; resumes under `--psrtrack-resume-lag-ms`, 400 ms) with the paused
rows zero-filled, and never blocks the cycle loop on I/O or etcd (background
threads + bounded queues; a full queue drops data and counts it, never
waits). Revised 2026-12-04: lag/budget used to DROP the job, and C2 cutout
builds on the same GPU (lag 1-3 s, tap timer ~100 ms, search in real time)
lost B1916+14, J1935+1726 and B1933+16. psrfold folds a dropped half's
partial beam.fil (>= `collect.min_partial_s`, 60 s; transit notes start
`PARTIAL`) instead of deleting it.

## Roles (single-owner files; nobody commits -- the integrator does)

| owner | files |
| --- | --- |
| TAP | `src/dsart/x2/psr/tap.py`, `src/dsart/x2/psr/filwriter.py`, `src/dsart/x2/psr/jobs.py` (node-side job polling + status), edits in `src/dsart/x2/search/engine.py`, `gpu_backend.py`, `service.py`, search args in `configs/opoints/2x/dsart_search_rt.yaml`, `tests/x2/test_psr_tap.py` |
| ASTRO | `src/dsart/x2/psr/astrometry.py`, `src/dsart/x2/psr/beam_ref.py`, `tools/x2/psr_p0_validate.py`, `tests/x2/test_psr_astrometry.py`, `tests/x2/test_psr_beam_ref.py`, `docs/x2/psrfold/P0.md` |
| FOLD | `src/dsart/x2/psr/catalog.py`, `schedule.py`, `fold.py`, `db.py`, `expected.py`, `src/dsart/services/psrfold.py`, `systemd/dsart_psrfold.service`, `configs/psrfold.yaml`, `tests/x2/test_psr_schedule.py`, `tests/x2/test_psr_fold.py` |
| WEB | `src/dsart/x2/psr/plot.py`, dashboard files for a Pulsars tab under `tools/dashboard/dsa_monitor/` (new module + template + nav link), `tests/x2/test_psr_plot.py`, dashboard test |

`src/dsart/x2/psr/__init__.py` exists (empty). Shared code goes only where its
owner puts it; ask the integrator before touching another owner's file.

## Positions: the C1 (l_rad, m_rad) convention

All positions are in the convention of the 2x C1 rows
(`src/dsart/x2/search/service.py::c1_rows_for_cycle`, `c1_geometry`):
the image is `img[row, col]` (flat `row*N + col`, N = 256), and

    l_rad = cell * centred_pix_offset(col, N)
    m_rad = cell * centred_pix_offset(row, N)
    cell  = 1 / (N * cell_lambda)      (~2.18e-4 rad, 45 arcsec)

So C2 clusters' `l_median`/`m_median` are in this convention (B1933+16
detections, class bright_galactic, DM ~152-185, give the empirical check).
The tap converts to a fractional (row, col) by inverting `centred_pix_offset`.
Tracks stay within |l|, |m| <= 0.48 * N * cell (inside the imaged field).

## Job spec -- etcd `/cmd/psrtrack/<job_id>` (JSON; h23 scheduler writes, every search half reads)

```json
{
  "schema": 1,
  "job_id": "J1935+1616_20261204T222700",
  "psr": "J1935+1616",
  "dm": 158.52,
  "coarse_d": 7,
  "fine_global": 123,
  "priority": 2300.0,
  "mjd_start": 61378.93542, "mjd_stop": 61378.94514,
  "track": [[61378.93542, -0.0251, 0.0001], [61378.93554, -0.0249, 0.0001]],
  "created_unix": 1796000000.0
}
```

* `coarse_d`: global coarse-DM index (TieredDmPlan) of the fine DM nearest
  `max(dm, plan.fine_dm.min())`; `fine_global` that fine DM's index.
* `track`: `[mjd, l_rad, m_rad]` every <= 10 s covering the window; the tap
  interpolates linearly in MJD. `priority`: expected S/N (drop order).
* A job is active on a half iff the half owns `coarse_d` and a cycle's rows
  overlap `[mjd_start, mjd_stop]`. Several jobs may be active at once, on the
  same or different halves. The scheduler deletes the key after collection.

**Schema 2 -- ring (fan-beam) and mixed jobs (x2/fu-psr, 2026-12-05).** A transit
outside the imaged box (|l| or |m| > 0.48 N cell) is folded from the annulus's fan
beams; one crossing the box edge is ONE job, box inside the box field and ring
outside. Schema 2 adds

```json
{"schema": 2, "kind": "ring|mixed",
 "segments": [[mjd_from, mjd_to, "box|ring"], ...]}
```

ascending, contiguous, covering `[mjd_start, mjd_stop]` (`kind` must match the
segments). A box job stays schema 1 with exactly the keys above. Taps before
x2/fu-psr skip schema 2 as bad jobs (never an aliased box beam), and psrfold posts
schema 2 only while EVERY search half's mon payload says `psrtrack.ring = true` (tap
code reads schema 2 AND the half has the annulus geometry, i.e. `--annulus` shadow /
emit); `psrtrack.ring_error` says why not. Ring windows: gain >= 0.10 (R10) and
`g * s_ring >= 0.375 x` the transit's best `g * s` (equal-weight fold optimum); a pure
ring transit needs expected S/N >= 5; ring stubs < 30 s at a box window's ends are
trimmed (`schedule.ring` in psrfold.yaml).

Ring WINGS (2026-12-06, user: "I would like to extend the recording for bright
pulsars"; `schedule.ring.wings_snr_min`, 50, null = off): a transit through the box
whose expected main-window S/N is >= that also records the ring on both sides out to
`gain_min` (0.10, ~2 x 5.4 min), below the 0.375 cut. It posts as a schema-2 `mixed`
job (ring / box / ring segments; the tap needs nothing new) with two extras the tap
ignores (carried into beam.json): `"main_window": [mjd_from, mjd_to]` (the window
the job would have had without wings) and `"snr_expected_wings"`. `priority` and the
DB `snr_expected` stay the main window's.

## h23 wings products

For a wings job psrfold folds `beam.fil` twice (`fold.fold_file(keep_mjd=...)`): the
MAIN fold keeps only `main_window` (the file is cut there and `tstart` moves, so it
folds exactly like a box job: `fold.npz`, `plot.png`, `ppdot.png`, `fold.ar`,
`result.json`, the DB row; `tobs_s` is the main window), and the WING fold keeps
everything outside it (the box window zeroed and named "gap"; zapping uses the kept
rows' valid fraction) into `wings/` (`fold.npz`, `plot.png`, `result.json`, no
archive), with the main fold's effective width (`fixed_w_eff_ms`, so the duty factor
cancels). The main `result.json` gets `main_window`, `job_kind` and a `wings` summary:
snr, snr_expected, efficiency, snr_expected_eqw, efficiency_eqw,
main_efficiency_eqw, `ring_over_box` (= wing / main equal-weight efficiency: the
ring response against its 0.71 model, relative to the box, on one transit),
duration_s, valid_frac, w_eff_ms, best_dm, result, plot (or `{"error": ...}`); the DB
notes get a `WINGS: ...` line. The dashboard shows the beam as "wings", the summary on
the transit page and the wing plot at `/pulsars/wings/<job_id>.png`.

**Box and ring on the same figures (2026-12-06).** With both `fold.npz` and
`wings/fold.npz` present, the transit page leads with the two folds joined
(`dsart.x2.psr.combine`, rendered by the dashboard from the two npz; nothing new is
written): `/pulsars/combined/<job_id>.png` is one fold page with the phase-time rows of
both in time order (box / ring strip and switches), the box and ring profiles, S/N vs DM
and S/N vs period overlaid (box blue, ring orange), phase-frequency combined
(sqrt(samples)-weighted), and the box fold's S/N / expected / efficiency as the headline
("box S/N") plus each fold's S/N (expected). `/pulsars/snr_time/<job_id>.png` spans the
whole transit (`snr_time.compute_combined`): per-row S/N and expected from each fold, one
cumulative per fold (box orange, ring aqua, broken across the box window) ending at its
fold's S/N. Phase: each fold counts phase from its first KEPT sample, so the wing arrays
are rolled by `-frac((tstart_main - tstart_wing) / P) * nbin` (P = `p_topo_ephem`) into
the main fold's frame. The separate box-only and ring-only fold pages stay on the transit
page (collapsed).

Every fold also reports `eqw_factor = sum(g v dt) / sqrt(sum(v dt) sum(g^2 v dt))`
over its normalisation blocks and `snr_expected_eqw` / `efficiency_eqw`: the expected
S/N of an EQUAL-weight fold (what the fold does) rather than the matched-weight
radiometer number (0.977 of it for a box window, 0.918 for ring wings).

**Detection verdict (2026-12-06).** psrfold passes `expected.detect_snr_min` (6) into the
fold's meta; every `result.json` then carries `detect_snr_min`, `detected` (S/N >= it;
null without a threshold) and, for a NON-detection, `efficiency_upper = detect_snr_min /
snr_expected` and `efficiency_eqw_upper` (against `snr_expected_eqw`). A non-detection's
S/N is the noise maximum over the DM / period / phase trials, so its `efficiency` (kept,
raw) means nothing; the DB notes get `NOT DETECTED: S/N x < 6 (efficiency < y); `, the
plot header says "not detected" with the upper limit, and the dashboard shows "n.d." and
"< y" (judged from the DB S/N, `psrfold_pages.DETECT_SNR_MIN`, so older folds are
classified too). A wings summary adds `detected`, `detect_snr_min`,
`efficiency_eqw_upper`, `main_detected` and `ring_over_box_upper` (wing upper limit /
main efficiency when the wings are not detected); `ring_over_box` is null whenever either
side is a non-detection.

## Node status -- etcd `/mon/psrtrack/<job_id>/s<sid>g<g>` (JSON; tap writes)

```json
{"state": "recording|done|failed|dropped|cancelled", "host": "n13",
 "path": "/home/ubuntu/data/psrtrack/<job_id>", "n_samples": 0, "n_valid": 0,
 "mjd_first": 0.0, "mjd_last": 0.0, "tap_ms_max": 0.0, "error": "", "t_unix": 0.0}
```

`sid` is the search node id (1, 2, 9, 13 -> hosts n01, n02, n09, n13 = `nNN.pro.pvt`), `g` the GPU half.
Since gridkern K5 (2026-12-05) the status also carries `owner_kernel` (`OwnerKernel.label()`,
e.g. `nearest`, `kb1.75x1.75b2.69,3.06`; `kb?...` when the tap could not name it) and
`opoint`. The half's own mon payload (`/mon/search_rt/<sid>/compute/<g>`) carries
`psrtrack = {enabled, error, owner_kernel, n_slots, ...}`; a failed tap set-up shows
`psrtrack.enabled = false` and `psrtrack.error` (the search runs on without the tap).

## Node output -- `/home/ubuntu/data/psrtrack/<job_id>/`

* `beam.fil`: sigproc filterbank, `nbits 32` (float32), `nifs 1`, `nchans 64`,
  channel `c` = stream `g*4+s` (descending frequency); `fch1` = reference
  frequency of stream 0 = `dsart.x2.plan.subband_ref_freqs_GHz(2, 4)[0, 0]*1e3`
  MHz, `foff` = (stream 1 ref - stream 0 ref) MHz (negative, ~-2.93);
  `tsamp` = tier sample (0.000524288 s tier A, 0.001048576 s tier B);
  `tstart` = MJD of row 0 (search `MjdClock` of its native index; times are
  arrival at each channel's reference frequency, so standard dedispersion at
  the catalogue DM with these channel frequencies reproduces the search's
  stage 2 exactly); `source_name` = psr. A row whose stream is invalid has
  that channel = 0.0 (counted in beam.json).
* `beam.json`: job copy (without `track`), `coarse_d`, `tier`, `t_native`,
  `n_samples`, `valid_frac_per_chan[64]`, `ref_freqs_mhz[64]`, `cell_rad`,
  `positions` (decimated `[mjd, row, col]`), `tap_ms_max`, `dropped_rows`,
  `code_version`; since gridkern K5 also `owner_kernel`, `opoint`, `owner_id`,
  `n_slots` (owner cells per value: 1 nearest, <= 4 KB) and `pix_scale_ratio`
  (`[min, max]` along the track of the per-pixel image scale / `image_scale`; null
  for a uniform map). psrfold's expected S/N uses the exact response map of
  `owner_kernel` on the op-point's format (gridkern K8,
  `configs/x2/gridkern_response/`). Since x2/fu-psr also `kind`, `segments`
  (per row: `[[first_sample, n, "box"|"ring"|"gap"], ...]`, gap = zero-filled rows),
  `rows_by_src`, `seg_norm` (`{box: {noise, response 1}, ring: {noise, response =
  expected_ratio}}`), `job_segments` (the spec's MJD segments) and, for ring / mixed
  jobs, `ring` (fan-beam geometry: n1, arm weights aw / bw, expected_ratio). Ring rows
  hold `aw*EW + bw*NS` of the per-arm fan beams in `sigma_arm` units (box rows: engine
  image units): normalise within one segment. The ring response map is
  `configs/x2/gridkern_response/baselines__ring.npz` (`tools/x2/gen_ring_response.py`).
* `DONE`: empty file written last, after beam.fil is closed.

## h23 products -- `/dataz/dsa110/operations/psrfold/<YYYYMMDD>/<job_id>/`

`beam.fil` + `beam.json` (pulled from the node; beam.fil deleted after 14 d),
`psr.par` (`psrcat -e`), `fold.ar` (PSRFITS), `fold.npz`, `plot.png`,
`ppdot.png` (P-Pdot optimisation, folds from 2026-12-05), `result.json`. Database
`/dataz/dsa110/operations/psrfold/psrfold.sqlite`. The dashboard shows `psr.par` on
the transit page and (latest fold) on the pulsar's history page, and serves
`ppdot.png` at `/pulsars/ppdot/<job_id>.png` and an S/N-vs-time figure (per
sub-integration + cumulative, measured from `fold.npz` and expected from the job's
gain x response track; `dsart.x2.psr.snr_time`) at `/pulsars/snr_time/<job_id>.png`.

`fold.npz` (FOLD writes, WEB reads; all float32 unless noted):

| key | shape | meaning |
| --- | --- | --- |
| `profile` | `[nbin]` | dedispersed at best DM, f+t scrunched, off-pulse median 0, off-pulse robust sigma 1 |
| `phase_time` | `[nsub, nbin]` | per sub-integration, same normalisation per row |
| `phase_freq` | `[nchan, nbin]` | per channel (dedispersed), zapped channels all-NaN |
| `sub_mjd` | `[nsub]` (f64) | sub-integration centres |
| `freqs_mhz` | `[nchan]` | channel reference frequencies |
| `dm_trials`, `dm_snr` | `[ndm]` | S/N vs trial DM |
| `p_trials_s`, `p_snr` | `[np]` | S/N vs trial (topocentric) period |
| `pd_trials` | `[npd]` (f64) | trial topocentric apparent Pdot (s/s); grid of +-1 turn of quadratic drift at the ends |
| `ppdot_snr` | `[npd, np]` | S/N over (Pdot, P); the row at the ephemeris Pdot equals `p_snr` |
| `sub_source` | `[nsub]` (str) | tap source per sub-integration: box / ring / mixed (minority > 10 %) / gap (x2/fu-psr; all "box" for products without segments) |
| `sub_frac` | `[nsub, 3]` | fraction of box / ring / gap rows per sub-integration |
| `seg_t`, `seg_src` | `[k, 2]` (f64), `[k]` (str) | source runs in seconds from the file start |
| `meta` | 0-d str | JSON: psr, job_id, mjd_transit, dm_cat, p0_cat, best_dm, best_p, snr, snr_expected, efficiency, nbin, nsub, nchan, tobs_s, valid_frac, s1400_mjy, w50_ms, dec_pointing, binary, low_dm; from 2026-12-05 also p_topo_ephem, pdot_topo_ephem, best_p_ppdot, best_pdot, snr_ppdot; from x2/fu-psr also kind, sources ({box, ring}: n_samples, duration_s, n_sub, snr at the global on-pulse window, snr_expected, efficiency), segments_s, w_meas_ms, w_model_ms, w_eff_ms, width_source (measured / model / caller), snr_expected_w50, efficiency_w50 |

`snr_expected` (x2/fu-psr, RESULTS 9.11) uses the EFFECTIVE width: the fold's measured
on-pulse width (boxcar bins x P / nbin) when S/N >= `expected.width_snr_min` (15), else
`W50 (+) P/nbin (+) tsamp (+) stage-1 smearing` in quadrature
(`expected.width_model_ms`); the catalogue-W50 number is kept as `snr_expected_w50`.
Ring segments use the ring response map, box segments the box map; the scheduler's
`snr_expected` / `priority` use the model width.

`result.json` = the `meta` dict plus `state`, `plot`, `archive`, `fil`.

SQLite table `transits` (FOLD owns writes; WEB reads only):
`job_id TEXT PRIMARY KEY, psr TEXT, mjd_transit REAL, utc TEXT, dec_pointing REAL,
dm_cat REAL, p0_cat REAL, s1400_mjy REAL, w50_ms REAL, binary INTEGER, low_dm INTEGER,
state TEXT, snr REAL, snr_expected REAL, efficiency REAL, best_dm REAL, best_p REAL,
tobs_s REAL, valid_frac REAL, plot_path TEXT, archive_path TEXT, fil_path TEXT,
result_path TEXT, notes TEXT, updated_unix REAL`.
`state`: scheduled | recording | collected | folded | failed | missing | cancelled.

`plan.json` (FOLD rewrites atomically every scheduler step, 30-60 s; WEB reads only;
2026-12-04, user: "the pulsars tab should show a table of planned pulsars"): strict
JSON (non-finite -> null) with `version` (1), `generated_unix`, `generated_utc`,
`pointing` {ok, known, dec_deg, dec_el_deg, n_fresh, reasons, stable_dec}, `posting`
(false while the pointing is not stable: planned at the current dec, nothing posted),
`dec_planned`, `lookahead_h`, `post_lead_min`, `s1400_min_mjy`, `dec_half_width_deg`,
`stable_min_s`, `n_catalog`, and `transits` (by window start): psr (J name), psr_name,
job_tag, mjd_transit, mjd_start, mjd_stop, mjd_post, utc_transit, utc_start,
utc_stop, duration_s, dm, p0_s, s1400_mjy, w50_ms, binary, low_dm, coarse_d, fine_dm,
gain_peak, min_sep_deg, snr_expected; since x2/fu-psr also kind, segments, snr_by_src,
w_model_ms, snr_expected_w50 per transit and a top-level `ring` {enabled, capable,
reason, n_halves}; since the ring wings also main_window and snr_wings (null for
jobs without wings). The dashboard joins a planned transit to its
DB row by psr + transit within 0.02 d (live row preferred over a cancelled one).

## Slews (user requirement: must work automatically at any new dec)

The scheduler plans only while the pointing is STABLE (dishes at their
commanded elevation and not driving, `/mon/array/dec` agreeing with the
dishes' elevations, no elevation calibration running) for >= 2 min, always
with the current dec. If the dec changes (> 0.05 deg) or the pointing goes
unstable, it cancels every affected job by deleting its etcd key (DB
`cancelled`, no fold) and re-plans at the new dec once stable. A tap whose
job key disappears mid-window closes its files and reports `cancelled`.

## Testing rules

* CPU tests on a search node: `tools/x2/node_cpu_tests.sh -n n13.pro.pvt -t <your tag> -- tests/...`
  (tags: psrtap, psrastro, psrfold, psrweb). Not on h23 (dsart GPU env unusable there);
  h23 is fine for scripts that only read /dataz and use numpy/astropy.
* GPU tests only when the integrator has stopped observing; never touch
  production shm with mmap; read-only on candidate dirs.
* No git commits, stashes, checkouts or resets. The integrator commits.
