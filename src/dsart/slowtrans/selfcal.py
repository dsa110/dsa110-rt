"""Phase-only per-integration self-calibration for chunks with a bright (> imaging.selfcal_above_app_jy apparent)
source in the beam (scratch/slowtrans/selfcal_test.py + selfcal_run.sh).

DATA already holds bcal-calibrated visibilities, so gaincal solves directly against the deep-CLEAN MODEL_DATA
(no pre-applied table) and applycal writes CORRECTED_DATA = DATA / gains. The caller then redoes the deep CLEAN on
CORRECTED_DATA (the tested order: deep -> selfcal -> deep again -> peel -> residuals, all on CORRECTED_DATA).
"""
from __future__ import annotations

import os
import time

import numpy as np


def choose_refant(ms: str, prefer: str = "25") -> str:
    """Antenna NAME for gaincal's refant: `prefer` if it has unflagged data, else the antenna with the most
    unflagged visibilities."""
    from casacore.tables import table
    t = table(ms, ack=False)
    try:
        a1 = t.getcol("ANTENNA1"); a2 = t.getcol("ANTENNA2"); fr = t.getcol("FLAG_ROW")
        F = t.getcol("FLAG")
    finally:
        t.close()
    good = (~F).mean(axis=(1, 2)) * (~fr)
    nant = int(max(a1.max(), a2.max())) + 1
    score = np.bincount(a1, good, nant) + np.bincount(a2, good, nant)
    an = table(ms + "/ANTENNA", ack=False); names = list(an.getcol("NAME")); an.close()
    if prefer in names and score[names.index(prefer)] > 0.5 * score.max():
        return prefer
    return str(names[int(np.argmax(score))])


def selfcal(ms: str, workdir: str, log=print) -> dict:
    """gaincal (solint='int', calmode='p') against MODEL_DATA, then applycal -> CORRECTED_DATA."""
    from casatasks import applycal, casalog, gaincal
    os.makedirs(workdir, exist_ok=True)
    casalog.setlogfile(os.path.join(workdir, "casa_selfcal.log"))
    tab = os.path.join(workdir, "selfcal_p.G")
    if os.path.exists(tab):
        import shutil
        shutil.rmtree(tab)
    t0 = time.time()
    refant = choose_refant(ms)
    gaincal(vis=ms, caltable=tab, solint="int", calmode="p", gaintype="G", refant=refant, minsnr=3, combine="")
    t1 = time.time()
    if not os.path.isdir(tab):
        raise RuntimeError("gaincal produced no table")
    applycal(vis=ms, gaintable=[tab], interp=["nearest"], calwt=False, flagbackup=False, applymode="calflag")
    t2 = time.time()
    from casacore.tables import table
    g = table(tab, ack=False)
    try:
        fl = g.getcol("FLAG"); ph = np.angle(g.getcol("CPARAM"))
    finally:
        g.close()
    rms = float(np.degrees(np.sqrt(np.mean(ph[~fl] ** 2)))) if (~fl).any() else float("nan")
    out = dict(refant=refant, gaincal_s=round(t1 - t0, 1), applycal_s=round(t2 - t1, 1), table=tab,
               flagged_solutions=float(fl.mean()), phase_rms_deg=round(rms, 2))
    log(f"selfcal: refant {refant}, gaincal {t1 - t0:.0f} s, applycal {t2 - t1:.0f} s, "
        f"{fl.mean():.3f} solutions flagged, phase rms {rms:.1f} deg")
    return out
