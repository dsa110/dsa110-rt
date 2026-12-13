# Slow-transient Stokes V search

Live since 2026-12-12. Asked for on 2026-12-10, with the user's decisions on 2026-12-11. Plan history: `scratch/slowtrans/stokesv/STOKES_V_PLAN.md`.

A V search is a separate search for coherent emitters. It does **not** clean the I list: Stokes I artefacts and real unpolarised transients both have V ≈ 0. V/I measured at every I candidate is deferred (user, 12-11). For now V candidates are only **associated** with I candidates, and the reverse, within 2′.

## Data flow

```
corr node (x16)                                    h20                                   h23
corr_slow (GPU0) --bada--> meridian_fringestop --> <UTC>_sbNN.hdf5 --(/cmd/cal rsync)--> /dataz/.../correlator
   |  [XY,YX] behind a one-way fuse                                                          |
   +--cada--> meridian_fringestop_xpol --> ~/data/xpol/<UTC>_sbNN_xy.hdf5                    | feeder: job.json
                                             |                                                |  (+ job_v.json)
                       dsart_slowtrans_xpull <+ (rsync --remove-source-files, 30 s)            v
                       /dataz/slowtrans/xpol/<date>/  (24 h)          incoming/<key>/ <-------+
                       dsart_slowtrans_vworker: 4-pol MS -> V image/integration -> signed detect
                       out/<date>/<key>_V/ (DONE last) ---------------------------------------> feeder ingests
                                                                                               (SV names, DB, web)
```

- **Ring `cada`**: r=1, n=300 (40 s), c=0 (unbound; NUMA 1 is full), and the same block size as bada. psrdada keys are hex, so the planned name `xada` was invalid.
- **Fuse** (`corr_slow_compute.XadaOutput`): every place psrdada's writer could wait (writer lock, SODACK/EODACK, a free page) is probed through the ipcbuf sync shm and `semctl(GETVAL)` *before* the call.
  - The first time cada would block, xada stops for the rest of the run: one ERROR line, plus the sentinel `/tmp/dsart-corr-slow-xpol-fused-<cn>`.
  - Resuming is never attempted. dsamfs times data by counting frames, so skipped blocks would mis-time the files.
- **Reader**: `tools/ops/meridian_fringestop_rt.py --xpol` is unmodified dsamfs with in-process patches:
  - `polarization_array` is taken from the ring header (`DSART_XPOL_PRODUCTS`).
  - It has its own directory and never posts `/cmd/cal`.
  - It publishes the heartbeat `/mon/corr_rt/<cn>/meridian_xpol_ready`.
  - It keeps at most 24 GB locally as a backstop for the puller.
- **Switch**: `xpol.mode` in `/cnf/pipeline_rt` and `/cnf/opoints/<op>/pipeline_rt`, read at `start`.
  - `disabled`: the historical corr_slow, byte for byte.
  - `test`: the writer on lxd110h03 only.
  - `enabled`: all 16 nodes.
  - test/enabled also need `xpol.buffer` appended to `buffers`.

## Measured before the rollout (h03, 2026-12-12)

| check | result |
|---|---|
| GPU kernel vs numpy reference | fp16 rel. err ~7e-4 (same as XX/YY); autos XY = conj(YX) exactly |
| `--xada-products parallel` file vs production file | **bit-identical** (24 x 111744 rows, XX and YY, time offset 0) |
| cross-hand cost | +10 ms/block (corr_slow p50 72 -> 82 ms; budget 134 ms) |
| SIGKILL of the xpol reader | fused 40 s later (300 blocks); corr_slow n_drop 0 and back to 72 ms; corr_fast and the production file unaffected; dsart_rt does not respawn the reader |
| fleet (07:29 start) | 16/16 headers `XY,YX`, 16 readers, first 16 files on h20 within 30 s of closing |

## Conventions (`dsart.slowtrans.xyphase`)

- Pol 0 = X.
- V = −i(XY − YX)/2, U = (XY + YX)/2.
- XY_cal = XY / (g_x1 conj g_y2) · e^{−iφ}, YX_cal = YX / (g_y1 conj g_x2) · e^{+iφ}.
- Gains are re-referenced to the refant, so one array-wide φ(ν) works with any later bcal.
- File → MS: conjugate AND swap, because corr_slow puts x on ant_2. `ms_cross_from_file` handles this, and the solver checks it on every run (coherence "expected" ≈ 12 vs "swapped" ≈ 0).

## X–Y phase

Tool: `python -m dsart.slowtrans.xyphase_solve`. Run `--help` for the method and caveats.

1. **Field V-minimisation** (the user's suggestion).
   - Phase-rotate to the 10 brightest NVSS × PB sources and form P = U0 + iV0 per channel group.
   - Σw V(φ)² is minimal at φ = arg(Σ w P²)/2 (mod π).
   - Fit φ0 + 2πντ.
2. **3C138 confirmation** (`--calibrator 3C138`).
   - Subtract the field's leakage vector, then measure Δ, the extra rotation that puts 3C138's polarised flux into U.

Results for 2026-12-12, refant name 28 (index 27), bcal `2026-12-12_0318+164`. Outputs are in `/dataz/dsa110/stwin_shadow/xyphase_20261212/out/`.

| chunk (UTC) | kind | result |
|---|---|---|
| 07:29:42 | field (0.3 Jy brightest) | tau −1.83 ± 0.06 ns, φ(1405) −49.0 ± 1.0°, S/N 48 |
| 07:34:55 | field | tau −1.70 ± 0.04 ns, φ(1405) −44.3 ± 0.8°, S/N 62 |
| combined | field | **tau −1.764 ± 0.026 ns, φ(1405) −46.2 ± 0.4°**, χ²_red 1.37, field leakage 1.9 % |
| 07:40:08 | 3C138, ~1.7° off-axis | Δ −35.8° (S/N 181) |
| 07:45:21 | 3C138 transit | **Δ −29.0°** (S/N 445); per group ~flat (−33 / −27° below / above 1385 MHz) |
| 07:50:34 | 3C138 transit | **Δ −30.8°** (S/N 520); per group −32.6 / −32.9° |

**Findings**

- The calibrator rules out the φ + 90° branch.
- It also shows that the field minimum is offset from the true X–Y phase by a constant ~30° across the band.
- The field method aligns the instrumental leakage with U. A ~30° offset means the D-terms are complex: their imaginary part (ellipticity) is about tan 30° ≈ 0.6 of the real part.
- Raw 3C138 U/I ripples between +7 % and −3 % across the band (the leakage). After the per-group subtraction it is flat at ~3 %.

**Installed table**: `xyphase_20261212_refant28.json` = field model + (−30.04°), the S/N²-weighted mean of the two transit chunks. Method `field_vmin+3C138_rotation`, φ(1405) = −76.3°.

- With it, 3C138's spurious V/I is +0.10 % and −0.19 % on the transit chunks (was −1.7 % and −1.9 %), and its polarised flux (3.4–3.6 % of I) sits in U.
- The price is that the field's ~1.9 % leakage now puts ~0.9 % of I into V. The per-pixel detrend removes this for steady sources; variable sources leak < 1 % of their I variability.
- With the field-only table, a source's linear polarisation would leak sin 30° ≈ 50 % into V (pulsars!).
- The field-only table is `xyphase_20261212_refant28_fields.json` next to it on h23. On h20 the V worker loads the newest `xyphase_*.json` in `/dataz/slowtrans/cal/xyphase/`.

**Redo / refresh**

- `--rank-fields DATE` lists good chunks (CTA21 ~05:45 UTC mid-December, 3C454.3 ~01:20; avoid W51 ~21:50).
- 3C138 transits ~07:50 UTC on 12-12, 4 min earlier per day. Tau A (5.7° away) makes the I/V search skip ~07:40–08:25 UTC, but the solver reads the files directly.
- Rerun `--calibrator 3C138 --table <field table>` and rotate, as in `scratch/slowtrans/stokesv/final_table.py` (workspace scratch).

## V worker (h20, `dsart_slowtrans_vworker`, nice 15, 2 x 12 threads)

- Claims `incoming/<key>/job_v.json` (renamed to `job_v.claimed.<host>.<pid>`).
- Hard-links the 16 production files plus the 16 cross-hand files, matched on the first DATA time within 2 s (names are wall-clock at open and differ by up to ~5 s between nodes).
- Calibrates (bcal re-referenced to the table's refant, then φ) and writes a 4-pol MS. AOFlagger runs, and flags are restored if AOFlagger dropped them.
- Makes a dirty V image per integration and builds a cube with the same window/detrend as I.
- Two-sided detection at 13/26/52/103 s (103 s is V-only, user decision 12-11).
- Rejections (dropped before the DB; listed in the bundle's `rejected.json`):
  - from I, on the V visibilities: `narrowband`, `not_in_vis`, `moving` (planets and catalogue pulsars exempt)
  - `moving` support (since 2026-12-13, `stokes_v.moving_use_i`): the Stokes I events (kept and rejected) of the same and the previous chunk. When the V chunk has events, the worker waits up to `stokes_v.i_bundle_wait_s` = 600 s for the I bundle (I finishes a median 172 s, max 520 s after V). chunk.json `i_bundle` records it.
    - Why: GNSS satellites transmit circularly polarised signals and show up in V (cand 973: V/I ≈ 0.5, 0.51°/min, emission at the band edges). Their V tracks are short and noisy (7 events, 1–4′ scatter). The I track of the same pass had 20 events, and the V event was 1.3′ from its line.
  - opposite-sign twin (D < 0 beside a transient): `sign_twin`
  - `elongated` (since 12-12 15:00): elongation (detection-image axis ratio / PSF axis ratio) > `stokes_v.reject.elongation_max` = 2.5
  - `weak_in_vis` (since 12-12 15:00): visibility S/N < `stokes_v.reject.weak_in_vis_snr_max` = 3, whatever the flux ratio
  - top 2 per chunk: `rank`
- `leakage` label: NVSS within 1′ with |V|/I_app < 3 %.
- V injections in every 12th chunk (20–100 mJy).
- Status values: `done`, `failed`, `no_xpol` (cross-hand files missing after 600 s) and `skipped_lag` (> 90 min queued).

## False positives on day 1 and the two V-only rejects (2026-12-12)

The first 6 h on sky gave 5 sky V events: 4 candidates, deleted from the DB at 14:59 (backup: `slowtrans-20261212-pre-vdelete.db` + `-files.tar.gz`).

- **SV261212_122340_J0947+1501** (2 events, −V, S/N 8.6) is a sidelobe spoke of 3C228, 0.9° away. Elongation 3.8 and 4.6.
  - Cause: direction-dependent I→V leakage. The dishes do not track, so a source's leakage changes as it drifts through the beam, and the per-pixel detrend cannot remove it. The V image is dirty with no leakage subtraction, so a bright source's time-variable V sidelobes become transients.
  - The X–Y phase choice did not cause it. Re-imaged in U, the field-only phase would have given +9.1 mJy/beam there vs +7.4 with the installed table.
- **SV261212_103722_J0810+1415, _113403_J0907+1409, _114631_J0923+1848** (S/N 7.2–7.6): faint, band-limited at 1323–1358 MHz, visibility S/N 0.9–2.9.
  - The narrow-band test cannot fire this faint: it needs ≥ 7σ inside ≤ 35 MHz. It is unsafe to loosen, because noise alone gives a narrow-band ratio of ~1.2 at whole-band S/N ~3.
- The two rejects catch all 5 events and none of the 4 V injections (vis S/N ≥ 6.4, elongation ≤ 1.69).
  - On I history: 0 of 549 I injections in the DB would fail either test (elongation ≤ 1.94, vis S/N ≥ 3.26).
- **Caveat on `weak_in_vis`.** `vis_snr` is the visibility step over the first-difference scatter of the visibility light curve at the position (planes outside the event). It does not say whether the source is *in* the visibilities. The flux ratio does that, and it is ~1 for the V false positives (0.88–1.29) as well as for real sources.
  - A source whose own variability outside the event dominates that scatter levels off at vis S/N ~2 *however bright it is*. PSR B1133+16 in I: 4 of 9 events < 3 (1.84 three times) at image S/N 7–9, flux ratio 0.97–1.02.
  - Catalogue pulsars and planets are exempt. An unknown, repeatedly variable V source (a flare star with several flares in a chunk, a scintillating new pulsar) is rejected.
  - A better test would scale the event's roughness by that of nearby off-source positions: field confusion is rough everywhere, intrinsic variability only at the source.

## Web / DB

- Candidates `SV…`; columns `stokes` and `sign`; a `vchunk` table.
- "other Stokes ≤ 2′" column (overlapping in time = highlighted) and a Stokes filter on the search page.
- The migration is idempotent and ran 2026-12-12 07:43. Backup taken before it: `database_human_annotations_backups/slowtrans-20261212-pre-stokesv.db`.

## Operations

- **Turn the cross-hands off**: `xpol.mode: disabled` AND remove `cada` from `buffers` in both etcd keys (structural patch, never a whole-yaml push), then stop/start: `/home/ubuntu/anaconda3/envs/dsart_h23/bin/python tools/ops/xpol_etcd.py off --write` (dry run without `--write`; `show` prints the live state; `enabled` turns it back on). To stop only the V search, set `stokes_v.enabled: false` and restart the feeder.
- **Health**:
  - `ls /tmp/dsart-corr-slow-xpol-fused-*` on the corr nodes (should be empty).
  - The `xada: n_out=... fused=False` lines in the corr_slow child log.
  - `journalctl --user -u dsart_slowtrans_xpull` on h20 ("pulled 16 files" every ~5 min).
  - `/mon/corr_rt/<cn>/meridian_xpol_ready`.
- A fused node has no cross hands until the next `start`. The V worker then needs 12 sub-bands (`feeder.min_subbands`).
- The corr_slow child log is appended across runs: when waiting on a new run, compare timestamps rather than grep matches.
