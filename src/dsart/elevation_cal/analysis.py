"""One elevation-calibration analysis: UVH5 (or a pre-read dataset) +
telemetry -> offsets, new cal tables, plots and the files of a run
directory. Used by the service and for offline re-analysis.

Files written to ``out_dir``: ``summary.json`` (decision + statistics +
per-antenna table), ``offsets.csv``, ``fits.json`` (every fit, every
band), ``reduced.npz`` (band-averaged reference baselines - a few MB, so
a run can be refitted without the correlator files), ``telemetry.npz``,
``summary.png``, ``transits.png``. No measurement set is ever written.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import data as D
from . import fit as F
from . import geometry as G
from . import offsets as O
from . import plots as P
from . import reduce as R
from .telemetry import FIELDS, to_fit_telemetry


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def analyse(*, out_dir: str, source: Dict, refs: Sequence[int], bp_window_mjd: Tuple[float, float],
            slew_window_mjd: Tuple[float, float], telemetry_arrays: Dict[int, np.ndarray],
            cal_tables: Dict[int, List[float]], collim_used: Dict[int, float], mode: str,
            corr_dir: Optional[str] = None, dataset: Optional[D.RefBaselineData] = None,
            phase: bool = True, meta: Optional[Dict] = None, workers: int = 8,
            qc: Optional[F.QC] = None, guards: Optional[O.Guards] = None,
            collim_fallback: Optional[Dict[int, float]] = None) -> Dict:
    """Run the whole analysis; returns the summary dict (also on disk)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(meta or {})
    refs = [int(r) for r in refs]
    ra, dec = float(source["ra_deg"]), float(source["dec_deg"])
    t_lo = min(bp_window_mjd[0], slew_window_mjd[0]) - 30.0 / 86400.0
    t_hi = slew_window_mjd[1] + 30.0 / 86400.0
    if dataset is None:
        sets = D.find_sets(corr_dir, t_lo, t_hi)
        dataset = D.read_reference_baselines(sets, refs, t_lo, t_hi, workers=workers)
    d = dataset
    red = R.reduce(d, refs, ra, dec, bp_window_mjd, phase=phase)
    _, dec_app = G.source_hadec(ra, dec, red.times_mjd, lat_deg=d.lat_deg, lon_deg=d.lon_deg)
    tel = to_fit_telemetry(telemetry_arrays)
    if qc is None:
        qc = F.QC(max_abs_delta=3.0 if mode == "reset" else 1.5)
    results, detail = F.fit_all(red, tel, refs, dec_app, d.lat_deg, slew_window_mjd, qc=qc)

    positions = d.antenna_positions or meta.get("antenna_positions") or {}
    enu = {int(a): G.ecef_to_enu(np.asarray(p)[None], d.lat_deg, d.lon_deg)[0]
           for a, p in positions.items()}
    antennas = sorted(set(int(a) for a in red.ant) | set(refs))
    decisions, summary = O.compute(results, refs, collim_used, enu, antennas, mode=mode,
                                   guards=guards, collim_fallback=collim_fallback)
    new_tables = O.new_cal_tables(decisions, cal_tables)
    transit_mjd = float(source.get("transit_mjd") or G.next_transit(ra, dec, red.times_mjd[0] - 0.4))
    source_el = G.transit_elevation(ra, dec, transit_mjd, lat_deg=d.lat_deg, lon_deg=d.lon_deg)

    rows = O.decisions_to_rows(decisions, cal_tables)
    for r in rows:
        res = results.get(r["ant"])
        r["fit_ok"] = bool(res.ok) if res else None
        r["fit_reason"] = res.reason if res else ("reference" if r["ant"] in refs else None)
        r["delta_err"] = None if res is None or not np.isfinite(res.delta_err) else round(res.delta_err, 4)
        r["bands_used"] = ",".join(res.bands_used) if res else ""
    summary.update({
        "source": source.get("name"), "transit_mjd": transit_mjd,
        "source_transit_el_deg": round(source_el, 4), "refs": refs,
        "n_fit_ok": sum(1 for r in results.values() if r.ok),
        "flag_frac": round(red.flag_frac, 4), "reduce_notes": red.notes,
        "band_contaminated_frac": detail.get("band_contaminated_frac"),
        "n_tables_changed": len(new_tables),
        "files_used": len(d.files_used), "missing_subbands": d.missing_subbands,
    })
    with open(out / "summary.json", "w") as fh:
        json.dump(_jsonable({"summary": summary, "meta": meta, "antennas": rows}), fh, indent=1)
    with open(out / "offsets.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ant", "source", "delta", "delta_err", "collim_used", "collim_before",
                    "collim_after", "fit_ok", "reason", "neighbours", "bands_used"])
        for r in rows:
            w.writerow([r["ant"], r["source"], None if r["delta"] is None else round(r["delta"], 4),
                        r["delta_err"], r["collim_used"], r["collim_before"], r["new"], r["fit_ok"],
                        r["reason"], " ".join(map(str, r["neighbours"])), r["bands_used"]])
    with open(out / "fits.json", "w") as fh:
        json.dump(_jsonable({"antennas": {a: res.to_dict() for a, res in results.items()},
                             "detail": detail}), fh)
    np.savez_compressed(out / "reduced.npz", vb=red.vb, sigma=red.sigma, times_mjd=red.times_mjd,
                        ha_deg=red.ha_deg, ant=red.ant, ref=red.ref, freqs_hz=red.freqs_hz,
                        chan_flag_frac=red.chan_flag_frac, pols=red.pols,
                        band_edges=np.array(red.band_edges))
    np.savez_compressed(out / "telemetry.npz", fields=np.array(("time",) + FIELDS),
                        **{str(a): v for a, v in telemetry_arrays.items()})
    plot_meta = dict(meta, transit_mjd=transit_mjd, source_el=source_el,
                     slew_start_mjd=slew_window_mjd[0], slew_end_mjd=slew_window_mjd[1],
                     collim_prior=meta.get("collim_prior") or {a: t[3] for a, t in cal_tables.items()})
    plot_meta.setdefault("title", f"elevation calibration — {source.get('name')} — "
                                  f"refs {refs} — mode {mode}")
    try:
        P.summary_figure(str(out / "summary.png"), results=results, decisions=decisions,
                         summary=summary, refs=refs, positions_enu=enu,
                         telemetry=telemetry_arrays, freqs_hz=red.freqs_hz,
                         chan_flag_frac=red.chan_flag_frac, detail=detail, meta=plot_meta)
        P.transits_figure(str(out / "transits.png"), results=results, detail=detail,
                          refs=refs, ants=antennas)
    except Exception as exc:                                      # noqa: BLE001
        summary["plot_error"] = repr(exc)
    return {"summary": summary, "new_tables": new_tables, "decisions": decisions,
            "results": results}
