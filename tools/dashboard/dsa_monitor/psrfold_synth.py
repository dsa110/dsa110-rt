"""Synthetic psrfold tree for developing / testing the Pulsars tab.

Writes, under OUT (never the production psrfold root):

  OUT/psrfold.sqlite                       ``transits`` table (CONTRACT.md schema)
  OUT/<YYYYMMDD>/<job_id>/fold.npz         synthetic fold (dsart.x2.psr.plot)
  OUT/<YYYYMMDD>/<job_id>/plot.png         rendered diagnostic
  OUT/<YYYYMMDD>/<job_id>/ppdot.png        P-Pdot optimisation figure
  OUT/<YYYYMMDD>/<job_id>/psr.par          a minimal ephemeris
  OUT/<YYYYMMDD>/<job_id>/result.json      meta + state/plot/archive/fil

A mix of states (folded detections over several days, one non-detection,
one failed, one scheduled) so every table / detail / history branch renders.

    python psrfold_synth.py OUT            # then:
    DSA_PSRFOLD_ROOT=OUT python app.py     # (or the Flask test client)
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from typing import Optional

PRODUCTION_ROOT = "/dataz/dsa110/operations/psrfold"

SCHEMA = """CREATE TABLE IF NOT EXISTS transits (
    job_id TEXT PRIMARY KEY, psr TEXT, mjd_transit REAL, utc TEXT,
    dec_pointing REAL, dm_cat REAL, p0_cat REAL, s1400_mjy REAL, w50_ms REAL,
    binary INTEGER, low_dm INTEGER, state TEXT, snr REAL, snr_expected REAL,
    efficiency REAL, best_dm REAL, best_p REAL, tobs_s REAL, valid_frac REAL,
    plot_path TEXT, archive_path TEXT, fil_path TEXT, result_path TEXT,
    notes TEXT, updated_unix REAL)"""

COLUMNS = ("job_id", "psr", "mjd_transit", "utc", "dec_pointing", "dm_cat",
           "p0_cat", "s1400_mjy", "w50_ms", "binary", "low_dm", "state", "snr",
           "snr_expected", "efficiency", "best_dm", "best_p", "tobs_s",
           "valid_frac", "plot_path", "archive_path", "fil_path",
           "result_path", "notes", "updated_unix")


def _refuse_production(out: str) -> None:
    prod = os.path.realpath(PRODUCTION_ROOT)
    q = os.path.realpath(out)
    if q == prod or q.startswith(prod + os.sep):
        raise SystemExit(f"refusing to write synthetic data under {PRODUCTION_ROOT}")


def _nan_to_none(v):
    return None if isinstance(v, float) and v != v else v


def make_tree(out: str, *, n_days: int = 4, render: bool = True,
              mjd0: float = 61375.94042) -> list[dict]:
    """Build the synthetic tree; returns the DB rows written."""
    from dsart.x2.psr import plot as P

    _refuse_production(out)
    os.makedirs(out, exist_ok=True)
    specs = []
    for d in range(n_days):                     # B1933+16 every sidereal day
        specs.append(dict(psr="B1933+16", mjd=mjd0 + d * 0.99727, p0=0.358738,
                          dm=158.52, snr=38.0 + 6 * d, exp=70.0, state="folded",
                          detect=True, seed=d))
    last = mjd0 + (n_days - 1) * 0.99727
    specs += [
        dict(psr="J1922+1733", mjd=last - 0.0090, p0=0.236171, dm=239.0,
             snr=float("nan"), exp=6.0, state="folded", detect=False, seed=11,
             binary=1),
        dict(psr="B1916+14", mjd=last - 0.0120, p0=1.181021, dm=27.2,
             snr=float("nan"), exp=12.0, state="failed", detect=None, seed=12,
             low_dm=1, notes="node status failed: s13g0 no rows"),
        dict(psr="B1842+14", mjd=last + 0.99727, p0=0.375462, dm=41.5,
             snr=float("nan"), exp=25.0, state="scheduled", detect=None,
             seed=13),
    ]
    con = sqlite3.connect(os.path.join(out, "psrfold.sqlite"))
    con.execute(SCHEMA)
    rows = []
    for s in specs:
        arrays, meta = P.synthetic_fold(
            psr=s["psr"], mjd_transit=s["mjd"], p0=s["p0"], dm=s["dm"],
            snr=s["snr"] if s["detect"] else 30.0, snr_expected=s["exp"],
            detect=bool(s["detect"]), seed=s["seed"])
        meta["binary"] = bool(s.get("binary", 0))
        meta["low_dm"] = bool(s.get("low_dm", 0))
        job = meta["job_id"]
        utc = P.mjd_to_utc(s["mjd"])
        jdir = os.path.join(out, f"{utc:%Y%m%d}", job)
        plot_path = archive = fil = result_path = None
        if s["detect"] is not None:
            os.makedirs(jdir, exist_ok=True)
            npz = P.write_fold_npz(os.path.join(jdir, "fold.npz"), arrays, meta)
            plot_path = os.path.join(jdir, "plot.png")
            if render:
                P.render(npz, plot_path)
                P.render_ppdot_file(npz, os.path.join(jdir, "ppdot.png"))
            with open(os.path.join(jdir, "psr.par"), "w") as fh:
                fh.write(f"PSRJ {s['psr']}\nF0 {1.0 / s['p0']:.12f}\nF1 0\n"
                         f"PEPOCH 61000\nDM {s['dm']}\n")
            archive = os.path.join(jdir, "fold.ar")
            fil = os.path.join(jdir, "beam.fil")
            result_path = os.path.join(jdir, "result.json")
            res = dict(meta, state=s["state"], plot=plot_path, archive=archive,
                       fil=fil)
            with open(result_path, "w") as fh:
                fh.write(P.meta_json(res))
        row = {
            "job_id": job, "psr": s["psr"], "mjd_transit": s["mjd"],
            "utc": f"{utc:%Y-%m-%dT%H:%M:%S}", "dec_pointing": meta["dec_pointing"],
            "dm_cat": s["dm"], "p0_cat": s["p0"], "s1400_mjy": meta["s1400_mjy"],
            "w50_ms": meta["w50_ms"], "binary": int(meta["binary"]),
            "low_dm": int(meta["low_dm"]), "state": s["state"],
            "snr": _nan_to_none(meta["snr"]) if s["detect"] else None,
            "snr_expected": s["exp"],
            "efficiency": _nan_to_none(meta["efficiency"]) if s["detect"] else None,
            "best_dm": _nan_to_none(meta["best_dm"]) if s["detect"] else None,
            "best_p": _nan_to_none(meta["best_p"]) if s["detect"] else None,
            "tobs_s": meta["tobs_s"] if s["detect"] is not None else None,
            "valid_frac": meta["valid_frac"] if s["detect"] is not None else None,
            "plot_path": plot_path, "archive_path": archive, "fil_path": fil,
            "result_path": result_path, "notes": s.get("notes", ""),
            "updated_unix": time.time(),
        }
        con.execute(f"INSERT OR REPLACE INTO transits ({', '.join(COLUMNS)}) "
                    f"VALUES ({', '.join('?' * len(COLUMNS))})",
                    tuple(row[c] for c in COLUMNS))
        rows.append(row)
    con.commit()
    con.close()
    return rows


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", help="output directory (a temp dir, never production)")
    ap.add_argument("--days", type=int, default=4)
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args(argv)
    rows = make_tree(a.out, n_days=a.days, render=not a.no_render)
    print(json.dumps({"out": a.out, "n_rows": len(rows),
                      "jobs": [r["job_id"] for r in rows]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
