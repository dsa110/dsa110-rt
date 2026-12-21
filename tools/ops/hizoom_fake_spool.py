#!/usr/bin/env python
"""Write synthetic HI-zoom spool pairs (what corr_slow on n10 produces) for an end-to-end writer -> file ->
spectrum test. Spec: scratch/hizoom/IMPLEMENTATION_SPEC.md + the producer's time fields (mjd_start, utc_start ISO,
armed_mjd, time_source, fada_header_utc_start).

Content per integration: autos = (smooth per-antenna bandpass x (1 + HI Gaussian)) pushed through the PFB response
model A (scalloping + +-1 channel images; dsart.hizoom.pfb) + the 4-bit floor + radiometer noise; cross-correlations
= small complex noise; a few dead inputs (zero autos). The HI line is placed at --line-v-lsrk-kms using the same
LSRK correction as dsart.hizoom.spectrum (meridian at the integration time, --dec-deg), so the spectrum stage
should find it there. Markers carry "fake": true (the writer copies it into the file attrs; the spectrum JSON
reports it).

--spool-dir is REQUIRED (no default) so that fake data never lands in the production spool by accident.

usage: PYTHONPATH=src python tools/ops/hizoom_fake_spool.py --spool-dir /tmp/x/spool --n-int 30 [--cadence-s 0]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from dsart.hizoom import constants as C
from dsart.hizoom import pfb

FADA_TEMPLATE_UTC_START = "2015-08-07-17:07:28"


def model_autos(rng, freq_hz, v_line_topo_kms, line_amp, line_fwhm_kms, nant, dead, A_unit):
    """(nant, nfine, 2) expected autos (stored units, floor NOT included) through the PFB model."""
    nfine = freq_hz.size
    s = np.linspace(-1.0, 1.0, nfine)                       # stored-order position
    v = C.radio_velocity_kms(freq_hz)
    line = line_amp * np.exp(-4 * np.log(2) * ((v - v_line_topo_kms) / line_fwhm_kms) ** 2)
    out = np.empty((nant, nfine, 2))
    for a in range(nant):
        for p in range(2):
            g = 94.0 * rng.uniform(0.8, 1.2)
            bp = 1.0 + 0.08 * rng.uniform(-1, 1) * s + 0.05 * rng.uniform(-1, 1) * s ** 2
            sky = g * bp * (1.0 + line)
            out[a, :, p] = A_unit @ sky if A_unit is not None else sky
    for a, p in dead:
        out[a, :, p] = 0.0
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--spool-dir", required=True)
    ap.add_argument("--n-int", type=int, default=30)
    ap.add_argument("--cadence-s", type=float, default=0.0, help="sleep between integrations (12.88 = real time)")
    ap.add_argument("--mjd-start", type=float, default=None, help="block-0 MJD (default: now - n_int x 12.88 s)")
    ap.add_argument("--block-first0", type=int, default=0)
    ap.add_argument("--dec-deg", type=float, default=71.6)
    ap.add_argument("--line-v-lsrk-kms", type=float, default=-10.0)
    ap.add_argument("--line-amp", type=float, default=0.5, help="peak / continuum")
    ap.add_argument("--line-fwhm-kms", type=float, default=15.0)
    ap.add_argument("--dead", default="5X,17Y,40X", help="dead inputs: <antidx><X|Y>,...")
    ap.add_argument("--noise", type=float, default=1.0, help="x radiometer noise (1/sqrt(n_spectra))")
    ap.add_argument("--no-pfb", action="store_true", help="skip the PFB response model (flat fine response)")
    ap.add_argument("--drop-every", type=int, default=0, help="skip every k-th integration (seq gap)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)

    rng = np.random.default_rng(a.seed)
    spool = Path(a.spool_dir)
    spool.mkdir(parents=True, exist_ok=True)
    nant, nbls, nfine = C.NANT, C.NBLS, C.NFINE
    tsamp = C.TSAMP_BLOCK_S
    mjd_start = a.mjd_start if a.mjd_start is not None else \
        time.time() / 86400.0 + 40587.0 - (a.block_first0 + a.n_int * C.NBLK_INT) * tsamp / 86400.0
    t0 = dt.datetime(1858, 11, 17) + dt.timedelta(days=mjd_start)
    run_id = a.run_id or "fake%s" % t0.strftime("%Y%m%dT%H%M%S")
    run_file = spool / ("run_%s.npz" % run_id)
    ant1, ant2 = C.baseline_antennas(nant)
    tmp = run_file.with_name(run_file.name + ".tmp.npz")
    np.savez(tmp, bw_mid_m=np.zeros(nbls), antenna_order=np.arange(1, nant + 1),       # zeros: fringestop "none"
             a_idx=ant2, b_idx=ant1, fake=True)
    os.replace(tmp, run_file)

    dead = []
    for tok in filter(None, a.dead.split(",")):
        dead.append((int(tok[:-1]), "XY".index(tok[-1].upper())))
    freq = C.fine_freq_hz()
    A_unit = None
    if not a.no_pfb:
        A = pfb.full_matrix(C.NCHAN)
        A_unit = A / A.sum(1).max()                         # unit gain at the coarse-channel centre
    from dsart.hizoom.spectrum import lsrk_correction        # same correction the spectrum stage uses
    autos_idx = C.auto_bls(nant)
    for k in range(a.n_int):
        if a.drop_every and (k + 1) % a.drop_every == 0:
            continue
        bf = a.block_first0 + k * C.NBLK_INT
        t_mid = mjd_start + (bf + C.NBLK_INT / 2) * tsamp / 86400.0
        v_corr = lsrk_correction(t_mid, a.dec_deg)["v_corr_kms"]
        P = model_autos(np.random.default_rng(a.seed), freq, a.line_v_lsrk_kms - v_corr, a.line_amp,
                        a.line_fwhm_kms, nant, dead, A_unit)
        n_spectra = C.NBLK_INT * C.SPECTRA_PER_BLOCK
        sig = a.noise / np.sqrt(n_spectra)
        vis = np.empty((nbls, nfine, C.NPOL, 2), np.float32)
        vis[...] = rng.standard_normal(vis.shape, dtype=np.float32) * np.float32(94.0 * sig / np.sqrt(2))
        Pn = P + C.QUANT_FLOOR_AUTO
        Pn = Pn * (1.0 + sig * rng.standard_normal(Pn.shape))
        for d_a, d_p in dead:
            Pn[d_a, :, d_p] = 0.0
        vis[autos_idx, :, :, 0] = Pn
        vis[autos_idx, :, :, 1] = 0.0
        unix_first = (mjd_start - 40587.0) * 86400.0 + bf * tsamp
        seq = int(np.floor(unix_first / C.T_INT_S))
        stem = "int_%08d" % seq
        with open(spool / (stem + ".npy.tmp"), "wb") as fh:
            np.save(fh, vis.astype(np.float16))
        os.replace(spool / (stem + ".npy.tmp"), spool / (stem + ".npy"))
        meta = {
            "seq": seq,
            "utc_start": t0.strftime("%Y-%m-%dT%H:%M:%S.%f"),
            "mjd_start": mjd_start,
            "armed_mjd": mjd_start,
            "time_source": "fake",
            "fada_header_utc_start": FADA_TEMPLATE_UTC_START,
            "fada_header": {"UTC_START": FADA_TEMPLATE_UTC_START, "FAKE": "1"},
            "block_first": bf,
            "n_blocks": C.NBLK_INT,
            "n_spectra": n_spectra,
            "tsamp_block_s": tsamp,
            "cn": C.HIZOOM_CN,
            "chgroup": C.HIZOOM_CHGROUP,
            "chan_lo": C.CHAN_LO,
            "nchan": C.NCHAN,
            "m": C.M,
            "fine_order": C.FINE_ORDER,
            "units": C.UNITS,
            "quant_floor_auto": C.QUANT_FLOOR_AUTO,
            "dec_deg": a.dec_deg,
            "dec_grid_deg": round(a.dec_deg * 4) / 4,
            "fstable": "",
            "run_file": str(run_file),
            "fringestop": "none",
            "producer_git": "fake",
            "fake": True,
            "fake_line_v_lsrk_kms": a.line_v_lsrk_kms,
        }
        tmpj = spool / (stem + ".json.tmp")
        tmpj.write_text(json.dumps(meta))
        os.replace(tmpj, spool / (stem + ".json"))
        print("wrote %s (block_first %d, v_corr %.3f km/s)" % (stem, bf, v_corr), flush=True)
        if a.cadence_s > 0 and k < a.n_int - 1:
            time.sleep(a.cadence_s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
