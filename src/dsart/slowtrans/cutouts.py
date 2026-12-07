"""Core + outrigger candidate cutouts (DESIGN.md §Bundle): dirty images of the all-antenna MS around an event,
before / during / after, via CASA tclean (3" px), as scratch/slowtrans/cutout.py.

The images run in one subprocess (python -m dsart.slowtrans.cutouts ...) inside a scratch directory next to the MS,
so CASA's logger files and global state never touch the worker process or the bundle.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np


def ms_times(ms: str) -> np.ndarray:
    """Unique TIME values (s, MJD seconds) of an MS."""
    from casacore.tables import table
    t = table(ms, ack=False)
    try:
        return np.unique(t.getcol("TIME"))
    finally:
        t.close()


def timerange(ut: np.ndarray, a: int, b: int) -> str | None:
    """CASA timerange selecting integrations [a, b) of the unique-time vector ut (half an interval of margin)."""
    a, b = max(int(a), 0), min(int(b), len(ut))
    if b <= a:
        return None
    dt = float(np.median(np.diff(ut))) if len(ut) > 1 else 12.885
    from astropy.time import Time
    f = lambda x: Time(x / 86400.0, format="mjd", scale="utc").datetime.strftime("%Y/%m/%d/%H:%M:%S.%f")[:-4]
    return f"{f(ut[a] - 0.45 * dt)}~{f(ut[b - 1] + 0.45 * dt)}"


def _datacolumn(ms: str) -> str:
    from casacore.tables import table
    t = table(ms, ack=False)
    try:
        return "corrected" if "CORRECTED_DATA" in t.colnames() else "data"
    finally:
        t.close()


def outrigger_images(all_ms: str, ra: float, dec: float, windows: dict, imsize: int = 160, cell_arcsec: float = 3.0,
                     n_threads: int = 12, timeout_s: float = 300.0, workdir: str | None = None) -> dict:
    """Dirty images (Jy/beam, (imsize, imsize), RA increasing to the left as in FITS) of all_ms around (ra, dec).

    windows: {name: (a, b)} integration index ranges in all_ms. Returns {name: array | None, '_timing_s': s,
    '_errors': {...}}. One subprocess runs the tclean calls sequentially (~15 s each; parallel tclean processes on
    one MS were measured to serialise, 3 in parallel = 48 s)."""
    t0 = time.time()
    ut = ms_times(all_ms)
    col = _datacolumn(all_ms)
    base = os.path.abspath(workdir) if workdir else os.path.dirname(os.path.abspath(all_ms.rstrip("/")))
    tmp = tempfile.mkdtemp(prefix="cutout_", dir=base)
    out, errs, jobs = {}, {}, []
    env = dict(os.environ, OMP_NUM_THREADS=str(max(1, n_threads)),
               MKL_INTERFACE_LAYER=os.environ.get("MKL_INTERFACE_LAYER", "GNU,LP64"))
    src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        for name, (a, b) in windows.items():
            tr = timerange(ut, a, b)
            if tr is None:
                out[name] = None
                continue
            jobs.append(dict(ms=os.path.abspath(all_ms), ra=float(ra), dec=float(dec), timerange=tr, imsize=int(imsize),
                             cell=f"{cell_arcsec}arcsec", datacolumn=col, name=os.path.join(tmp, name)))
        if jobs:
            p = subprocess.Popen([sys.executable, "-m", "dsart.slowtrans.cutouts", json.dumps(jobs)], cwd=tmp, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            try:
                log, _ = p.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                p.kill()
                log, _ = p.communicate()
                errs["tclean"] = "timeout"
            for j in jobs:
                name = os.path.basename(j["name"])
                fitsf = j["name"] + ".fits"
                if os.path.exists(fitsf):
                    from astropy.io import fits
                    out[name] = np.asarray(fits.getdata(fitsf), np.float32).squeeze()
                else:
                    out[name] = None
                    errs.setdefault(name, (log or b"").decode(errors="replace")[-400:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out["_timing_s"] = time.time() - t0
    out["_errors"] = errs
    return out


def _main(jobs: list) -> None:
    from casatasks import exportfits, tclean
    for spec in jobs:
        name = spec["name"]
        try:
            tclean(vis=spec["ms"], imagename=name, datacolumn=spec["datacolumn"],
                   phasecenter=f"J2000 {spec['ra']}deg {spec['dec']}deg", imsize=spec["imsize"], cell=spec["cell"],
                   timerange=spec["timerange"], specmode="mfs", gridder="standard", weighting="briggs", robust=0,
                   niter=0, stokes="I", pbcor=False,
                   pblimit=-1e-4)    # >0 masks pb < pblimit to NaN: events at r >~ 2 deg imaged all-NaN
            exportfits(f"{name}.image", f"{name}.fits", overwrite=True)
        except Exception as ex:                       # keep going: the other windows may still image
            print(f"tclean {os.path.basename(name)} failed: {ex}", flush=True)


if __name__ == "__main__":
    _main(json.loads(sys.argv[1]))
