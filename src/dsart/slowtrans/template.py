"""MS templates for the slow-transient writer (h23 only: needs dsacalib).

A template is a dsacalib-converted chunk cut to cross-correlations only, NO uv cut (the |uv| > 50 m cut is applied
per integration as flags by the writer, so a template stays valid when the pointing declination changes):

    <outdir>/core.ms     core antennas (index < 102) cross-correlations, DATA (+FLAG, WEIGHT...) only
    <outdir>/all.ms      all antennas cross-correlations (for core+outrigger candidate cutouts)
    <outdir>/antpos_itrf.npy   dsacalib.utils.get_itrf positions, indexed by the uvh5 antenna number (as fastvis)
    <outdir>/signature.json    what the template is valid for (see signature())

The template depends only on the antenna set, the channel set and Ntimes of the chunk files: signature() hashes those.

    python -m dsart.slowtrans.template FILE_sb00.hdf5 [FILE_sb01.hdf5 ...] OUTDIR
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

CORE_MAX_ANT = 102


def signature(files):
    """Antenna set + channels + Ntimes of a chunk (16 uvh5 files) -> (sig_hex, dict)."""
    import h5py
    freqs = []
    for k, f in enumerate(sorted(files)):
        with h5py.File(f, "r") as h:
            H = h["Header"]
            if k == 0:
                nbl = int(H["Nbls"][()]); nt = int(H["Ntimes"][()])
                a1 = H["ant_1_array"][:nbl]; a2 = H["ant_2_array"][:nbl]
            freqs.append(np.round(H["freq_array"][()].ravel() / 1e3).astype(np.int64))   # kHz
    fr = np.sort(np.concatenate(freqs))
    cross = a1 != a2
    ants = sorted(set(a1[cross].tolist()) | set(a2[cross].tolist()))
    d = dict(ants=[int(a) for a in ants], nbl_cross=int(cross.sum()), ntimes=nt, nchan=int(fr.size),
             f_khz_min=int(fr[0]), f_khz_max=int(fr[-1]))
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:10], d


def build(files, outdir):
    import astropy.units as u
    from casacore.tables import table
    from dsacalib import constants as ct
    from dsacalib.utils import get_itrf
    from dsacalib.uvh5_to_ms import uvh5_to_ms
    t0 = time.time()
    sig, sd = signature(files)
    tmp = outdir.rstrip("/") + ".building"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    uvh5_to_ms(sorted(files), f"{tmp}/full", 58849.0)        # -> full.ms, meridian phase centre at chunk mid
    t = table(f"{tmp}/full.ms", ack=False)
    a1, a2 = t.getcol("ANTENNA1"), t.getcol("ANTENNA2")
    for tag, sel in (("core", (a1 < CORE_MAX_ANT) & (a2 < CORE_MAX_ANT)), ("all", np.ones(a1.size, bool))):
        rows = np.where(sel & (a1 != a2))[0]
        s = t.selectrows(rows); s.copy(f"{tmp}/{tag}.ms", deep=True, valuecopy=True); s.close()
        o = table(f"{tmp}/{tag}.ms", readonly=False, ack=False)
        drop = [c for c in ("CORRECTED_DATA", "MODEL_DATA") if c in o.colnames()]
        if drop:
            o.removecols(drop)
        o.close()
    t.close()
    shutil.rmtree(f"{tmp}/full.ms")
    df = get_itrf(latlon_center=(ct.OVRO_LAT * u.rad, ct.OVRO_LON * u.rad, ct.OVRO_ALT * u.m))
    np.save(f"{tmp}/antpos_itrf.npy", np.c_[df["x_m"], df["y_m"], df["z_m"]])
    sd.update(sig=sig, made_from=[os.path.basename(f) for f in sorted(files)], built_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(sd, open(f"{tmp}/signature.json", "w"), indent=1)
    if os.path.exists(outdir):
        shutil.rmtree(outdir)
    os.rename(tmp, outdir)
    print(f"template {sig} -> {outdir} in {time.time() - t0:.0f} s")
    return sig


if __name__ == "__main__":
    build(sys.argv[1:-1], sys.argv[-1])
