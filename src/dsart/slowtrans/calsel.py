"""Calibration-table selection for the slow-transient feeder (h23; needs casacore).

The h20 writer applies ONE dsacalib bandpass table (``<date>_<CAL>_<CAL>_bcal``; bcal ALONE, kcal+bcal would
double-apply the delay) to every chunk. The feeder picks, per chunk, the newest GOOD bcal among the
SEFD-monitoring calibrators of the chunk's pointing Dec (user decision 2026-12-07).

Calibrator set: ``tools/dashboard/dsa_monitor/sefd_sources.py::resolve_sources_for_dec`` is IMPORTED (it has no
Flask side effects; it replicates dsacalib ``generate_caltable``: VLA manual sources within +/-2.5 deg of the
pointing, beam-weighted flux > 1 Jy, percent_flux > 0.15, plus flux > 2 Jy). ``calibration.sefd_calibrators`` in
the config, when non-empty, overrides it. When no table of the preferred set is good (e.g. right after a Dec
change) the newest good table of ANY calibrator in ``calibration.lookback_days`` is used and flagged
``fallback=True``; its calibrator Dec is recorded so the web page can warn (``warn_dec_offset_deg``).

GOOD (all of):
  * table older than ``calibration.min_age_s`` (dsacalib writes the set over ~10 min; bcal is written last);
  * bcal flagged fraction <= ``max_flag_frac``;
  * >= ``min_good_ants`` antennas with >= 50 % unflagged solutions and median |g| >= ``min_ant_gain_frac`` x the
    array median of the per-antenna medians;
  * the matching ``_gpcal`` table exists with median unflagged SNR >= ``min_gp_snr`` (50) and flagged fraction
    <= ``max_gp_flag_frac`` (0.35). (0020+156 typically has SNR 16-28 with 53-76 % flagged; 2253+161 on 12-04 had
    SNR 45 while its bcal looked normal.)

Each table is evaluated once (cache keyed by name + newest file mtime).

    python -m dsart.slowtrans.calsel [--days 4] [--dec 16.25]      # table of pass/fail + the current choice
"""
from __future__ import annotations

import datetime as _dt
import importlib.util
import logging
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

LOG = logging.getLogger("slowtrans.calsel")

_BCAL_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(.+)_(.+)_bcal$")
_NAME_DEC_RE = re.compile(r"(\d{4})([+-])(\d{2,3})")
MJD_UNIX0 = 40587.0

_DEFAULTS = dict(max_flag_frac=0.35, min_good_ants=60, min_age_s=300, min_gp_snr=50.0, max_gp_flag_frac=0.35,
                 min_ant_gain_frac=0.2, lookback_days=14, warn_dec_offset_deg=2.0)


# ----------------------------------------------------------------------------------------------- SEFD set
_SEFD_MOD = None


def _dsa_monitor_dir() -> Path:
    env = os.environ.get("DSART_DSA_MONITOR_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / "tools" / "dashboard" / "dsa_monitor"


def sefd_module():
    """Import dsa_monitor/sefd_sources.py (+ its sky_astrometry dependency) by file path, without putting the
    dashboard directory on sys.path permanently (its module names would shadow others)."""
    global _SEFD_MOD
    if _SEFD_MOD is not None:
        return _SEFD_MOD
    d = _dsa_monitor_dir()
    for name in ("sky_astrometry", "sefd_sources"):
        if name in sys.modules and getattr(sys.modules[name], "__file__", "").startswith(str(d)):
            continue
        spec = importlib.util.spec_from_file_location(name, str(d / f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod          # sefd_sources does `from sky_astrometry import pb_resp_power`
        spec.loader.exec_module(mod)
    _SEFD_MOD = sys.modules["sefd_sources"]
    return _SEFD_MOD


_SET_CACHE: dict = {}


def sefd_set(dec_deg: float) -> dict:
    """{vla_name: {flux_jy, dec_deg, ra_deg, weighted_flux_jy, code}} for a pointing Dec (cached per 0.01 deg)."""
    k = round(float(dec_deg), 2)
    if k not in _SET_CACHE:
        _SET_CACHE[k] = sefd_module().resolve_sources_for_dec(float(dec_deg))
    return _SET_CACHE[k]


_VLA = None


def cal_dec_deg(cal: str):
    """Declination (deg) of a calibrator name: VLA manual if listed, else parsed from 'HHMM+DDd' names."""
    global _VLA
    try:
        if _VLA is None:
            _VLA = sefd_module().read_vla_catalog()
        if cal in _VLA.index:
            return float(_VLA.loc[cal, "dec"])
    except Exception as e:  # noqa: BLE001
        LOG.warning("VLA catalogue unavailable: %s", e)
    m = _NAME_DEC_RE.search(cal)
    if m:
        dd = m.group(3)
        v = float(dd[:2]) + (float(dd[2:]) / 10.0 if len(dd) > 2 else 0.0)
        return -v if m.group(2) == "-" else v
    return None


# ----------------------------------------------------------------------------------------------- evaluation
def _newest_mtime(path: str) -> float:
    m = os.stat(path).st_mtime
    with os.scandir(path) as it:
        for e in it:
            try:
                m = max(m, e.stat(follow_symlinks=False).st_mtime)
            except OSError:
                pass
    return m


def parse_bcal_name(name: str):
    """'2026-12-07_2253+161_2253+161_bcal' -> ('2026-12-07', '2253+161') or None."""
    m = _BCAL_RE.match(name)
    if not m:
        return None
    return m.group(1), m.group(2)


def evaluate_tables(bcal_path: str, gpcal_path: str | None, p: dict) -> dict:
    """Quality metrics + verdict of one bcal (and its gpcal). Pure function of the table contents."""
    from casacore.tables import table
    out = dict(ok=False, reasons=[])
    t = table(bcal_path, ack=False)
    try:
        g = t.getcol("CPARAM")                      # (nant, nchan, npol)
        fl = t.getcol("FLAG")
        a1 = t.getcol("ANTENNA1")
        tt = t.getcol("TIME")
    finally:
        t.close()
    out["mjd"] = float(np.median(tt)) / 86400.0 if tt.size else None
    out["bcal_flag"] = float(fl.mean()) if fl.size else 1.0
    amp = np.abs(g).astype(float)
    amp[fl] = np.nan
    unfl = (~fl).reshape(fl.shape[0], -1).mean(axis=1)
    import warnings
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-flagged antennas -> NaN median
        med = np.nanmedian(amp.reshape(amp.shape[0], -1), axis=1)
    have = np.isfinite(med) & (unfl > 0)
    arr_med = float(np.median(med[have])) if have.any() else float("nan")
    good = have & (unfl >= 0.5) & (med >= p["min_ant_gain_frac"] * arr_med)
    out["n_ant"] = int(len(np.unique(a1)))
    out["n_good_ants"] = int(good.sum())
    out["array_med_amp"] = arr_med
    if out["bcal_flag"] > p["max_flag_frac"]:
        out["reasons"].append(f"bcal flagged {out['bcal_flag']:.2f} > {p['max_flag_frac']}")
    if out["n_good_ants"] < p["min_good_ants"]:
        out["reasons"].append(f"good ants {out['n_good_ants']} < {p['min_good_ants']}")
    if not gpcal_path or not os.path.isdir(gpcal_path):
        out["reasons"].append("no gpcal table")
        out["gp_snr_med"] = None; out["gp_flag"] = None
    else:
        t = table(gpcal_path, ack=False)
        try:
            snr = t.getcol("SNR"); gfl = t.getcol("FLAG")
        finally:
            t.close()
        out["gp_flag"] = float(gfl.mean()) if gfl.size else 1.0
        s = snr[~gfl]
        out["gp_snr_med"] = float(np.median(s)) if s.size else 0.0
        if out["gp_snr_med"] < p["min_gp_snr"]:
            out["reasons"].append(f"gpcal SNR {out['gp_snr_med']:.0f} < {p['min_gp_snr']:.0f}")
        if out["gp_flag"] > p["max_gp_flag_frac"]:
            out["reasons"].append(f"gpcal flagged {out['gp_flag']:.2f} > {p['max_gp_flag_frac']}")
    out["ok"] = not out["reasons"]
    return out


class CalSelector:
    """Per-chunk bcal choice with an evaluation cache. ``cfg`` is the full slowtrans config."""

    def __init__(self, cfg: dict):
        self.cal_dir = cfg["h23"]["cal_dir"]
        self.p = dict(_DEFAULTS)
        self.p.update({k: v for k, v in (cfg.get("calibration") or {}).items() if v is not None})
        self.override = list(self.p.get("sefd_calibrators") or [])
        self._cache: dict = {}          # name -> (mtime, result)
        self._listing = (0.0, [])

    # ------------------------------------------------------------------ listing
    def list_bcals(self, now: float | None = None, refresh_s: float = 120.0) -> list[dict]:
        """bcal tables within lookback_days, newest first: dicts(name, path, date, cal, mtime)."""
        now = now or time.time()
        if now - self._listing[0] < refresh_s and self._listing[1]:
            return self._listing[1]
        lo = (_dt.datetime.utcfromtimestamp(now) - _dt.timedelta(days=float(self.p["lookback_days"]) + 1)).strftime("%Y-%m-%d")
        out = []
        with os.scandir(self.cal_dir) as it:
            for e in it:
                if not e.name.endswith("_bcal") or e.name[:10] < lo:
                    continue
                pr = parse_bcal_name(e.name)
                if pr is None or not e.is_dir():
                    continue
                try:
                    mt = e.stat().st_mtime
                except OSError:
                    continue
                out.append(dict(name=e.name, path=e.path, date=pr[0], cal=pr[1], mtime=mt))
        out.sort(key=lambda r: (r["date"], r["mtime"]), reverse=True)
        self._listing = (now, out)
        return out

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, name: str, now: float | None = None) -> dict:
        """Verdict for one bcal name (cached once old enough). Never raises."""
        now = now or time.time()
        path = os.path.join(self.cal_dir, name)
        pr = parse_bcal_name(name)
        try:
            mt = _newest_mtime(path)
        except OSError as e:
            return dict(name=name, ok=False, reasons=[f"missing: {e}"])
        hit = self._cache.get(name)
        if hit and hit[0] == mt:
            r = dict(hit[1])
            r["age_s"] = now - mt
            return r
        if now - mt < self.p["min_age_s"]:
            return dict(name=name, ok=False, reasons=[f"younger than {self.p['min_age_s']} s"], age_s=now - mt,
                        cal=pr[1] if pr else None)
        gp = path[: -len("_bcal")] + "_gpcal"
        try:
            r = evaluate_tables(path, gp, self.p)
        except Exception as e:  # noqa: BLE001  (unreadable / half-written table)
            r = dict(ok=False, reasons=[f"unreadable: {type(e).__name__}: {e}"])
        r.update(name=name, path=path, cal=pr[1] if pr else None, date=pr[0] if pr else None, mtime=mt)
        r["cal_dec_deg"] = cal_dec_deg(r["cal"]) if r["cal"] else None
        self._cache[name] = (mt, dict(r))
        r["age_s"] = now - mt
        return r

    # ------------------------------------------------------------------ choice
    def preferred_set(self, dec_deg: float) -> list[str]:
        if self.override:
            return list(self.override)
        return sorted(sefd_set(dec_deg))

    def choose(self, dec_deg: float, now: float | None = None) -> dict | None:
        """Newest good bcal for a pointing Dec. Returns dict(name, path, cal, cal_dec_deg, mjd, age_h, fallback,
        metrics...) or None when nothing in the lookback is good."""
        now = now or time.time()
        pref = set(self.preferred_set(dec_deg))
        tabs = self.list_bcals(now)
        for fallback, sel in ((False, [t for t in tabs if t["cal"] in pref]), (True, tabs)):
            for t in sel:
                r = self.evaluate(t["name"], now)
                if r.get("ok"):
                    r = dict(r)
                    r["fallback"] = fallback
                    r["preferred_set"] = sorted(pref)
                    mjd = r.get("mjd")
                    r["age_h"] = ((now / 86400.0 + MJD_UNIX0) - mjd) * 24.0 if mjd else r["age_s"] / 3600.0
                    return r
        return None

    def report(self, days: float = 4.0, now: float | None = None) -> list[dict]:
        """Evaluate every bcal of the last `days` days (newest first)."""
        now = now or time.time()
        lo = (_dt.datetime.utcfromtimestamp(now) - _dt.timedelta(days=days)).strftime("%Y-%m-%d")
        return [self.evaluate(t["name"], now) for t in self.list_bcals(now, refresh_s=0) if t["date"] >= lo]


def format_report(rows: list[dict]) -> str:
    lines = [f"{'bcal':42s} {'ok':4s} {'bcal_fl':>7s} {'goodant':>7s} {'gpSNR':>6s} {'gp_fl':>5s}  reasons"]
    for r in rows:
        f = lambda k, fmt: (fmt % r[k]) if r.get(k) is not None and not (isinstance(r[k], float) and math.isnan(r[k])) else "-"
        lines.append(f"{r['name']:42s} {'PASS' if r.get('ok') else 'FAIL':4s} {f('bcal_flag', '%7.2f'):>7s} "
                     f"{f('n_good_ants', '%7d'):>7s} {f('gp_snr_med', '%6.0f'):>6s} {f('gp_flag', '%5.2f'):>5s}  "
                     f"{'; '.join(r.get('reasons') or [])}")
    return "\n".join(lines)


def main(argv=None):
    import argparse
    from .common import load_config
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", type=float, default=4.0)
    ap.add_argument("--dec", type=float, default=None, help="pointing Dec (deg) for the choice; default: skip")
    a = ap.parse_args(argv)
    sel = CalSelector(load_config())
    print(format_report(sel.report(a.days)))
    if a.dec is not None:
        print("SEFD set:", sel.preferred_set(a.dec))
        c = sel.choose(a.dec)
        print("choice:", None if c is None else
              f"{c['name']} (cal Dec {c['cal_dec_deg']:.2f}, age {c['age_h']:.1f} h, fallback={c['fallback']})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
