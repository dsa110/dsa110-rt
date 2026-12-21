#!/usr/bin/env python3
"""Re-make a candidate's coherent-beam filterbank from its voltage dump.

C3 (``dsart.coinc.filterbank``) beamforms every KEEP event's voltages
with the dsa110-bbproc ``toolkit`` at ``--tscrunch 8`` (262.144 us) and
writes the result into the candidate directory. This tool repeats that
exact recipe for ANY candidate -- same toolkit, same (l, m), same
archived pointing dec, same manifest tstart, same cal snapshot -- but
writes OUTSIDE the candidate directory, at the time resolution you ask
for (default: native 32.768 us, ``--tscrunch 1``).

"Coherent" here means a phased-array (voltage-sum) beam of the core
antennas toward the C2 position; channels are NOT coherently
dedispersed (pass ``--dm`` through to the toolkit after ``--`` for its
integer-shift intra-channel dedispersion if you want that).

Inputs, all read-only:
  <root>/<event>/Level3/<event>.json   c2: l_median, m_median, dm_median,
                                        width_median, t_peak_mjd,
                                        pointing_dec_deg
  <root>/<event>/Level2/voltages/       <event>_sbNN_data.out + manifests
  <root>/<event>/filterbank/cal/        C3's cal snapshot (preferred);
                                        else the newest complete set in the
                                        applied dir taken at or before the
                                        event (newest overall as a last
                                        resort, with a warning)

Outputs (in --outdir, default /media/ubuntu/ssd/vikram/scratch):
  <event>_native.fil (or _ts<N>.fil), optional _rfi variant, optional
  .png from bbproc's plot_fil.py, and <stem>.json provenance.

Usage (on h23, dsart_h23 env):
  /home/ubuntu/anaconda3/envs/dsart_h23/bin/python tools/candidate_fil.py 261215tdri
  ... 261215tdri --rfi both --plot          # plain + SK-flagged, with PNGs
  ... 261215tdri --tscrunch 2 --gpu 0       # 65.536 us, on GPU 0
  ... 261215tdri --dry-run                  # print the toolkit command only
  ... 261215tdri -- --iquv                  # extra args go to the toolkit

Default GPU is 1: C3's background filterbank worker uses GPU 0. A native
file is ~2.4 GB for a 24-block dump; the toolkit run takes ~5 min
(I/O-bound on the ~108 GiB of voltages).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Use the dsart package from THIS checkout, whatever the env has installed.
_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

from dsart.coinc.filterbank import (  # noqa: E402
    BLOCK_S, FIL_NCHAN, NATIVE_SAMPLE_US, T_INT_SEARCH_US, FilterbankConfig,
    _CAL_RE, _sweep_s, _tstart_from_manifest)
from dsart.coinc.units import period_from_mapping  # noqa: E402

DEFAULT_OUTDIR = "/media/ubuntu/ssd/vikram/scratch"
DEFAULT_ROOTS = ("/dataz/dsa110/candidates",
                 "/dataz/dsa110/candidates_rejected",
                 "/dataz/dsa110/candidates_recovery")
#: native samples per 134.217728 ms block (toolkit T_PER_BLOCK)
T_PER_BLOCK = 4096
_DEFAULTS = FilterbankConfig()


def die(msg: str) -> None:
    print(f"candidate_fil: error: {msg}", file=sys.stderr)
    sys.exit(2)


def warn(msg: str) -> None:
    print(f"candidate_fil: warning: {msg}", file=sys.stderr)


def find_event(name: str, roots: List[str]) -> Path:
    for r in roots:
        d = Path(r) / name
        if (d / "Level2" / "voltages").is_dir():
            return d
    die(f"no {name}/Level2/voltages under any of: {', '.join(roots)}")
    raise AssertionError  # unreachable


def load_manifests(volt_dir: Path, name: str) -> List[Dict[str, Any]]:
    out = []
    for p in sorted(volt_dir.glob(f"{name}_sb??.json")):
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            warn(f"unreadable manifest {p.name}")
    return out


def mjd_to_isot(mjd: float) -> str:
    unix = (mjd - 40587.0) * 86400.0
    return datetime.fromtimestamp(unix, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S")


def pick_cal(ev_dir: Path, applied_dir: str,
             t_mjd: Optional[float]) -> Optional[Path]:
    """C3's snapshot if present, else the newest complete applied set at
    or before the event (newest overall only as a last resort)."""
    snap = sorted((ev_dir / "filterbank" / "cal").glob(
        "beamformer_weights_sb00_*.dat"))
    if snap:
        return snap[0]
    by_isot: Dict[str, Dict[str, str]] = {}
    for p in Path(applied_dir).glob("beamformer_weights_sb??_*.dat"):
        m = _CAL_RE.search(p.name)
        if m:
            by_isot.setdefault(m.group("isot"), {})[m.group(1)] = str(p)
    complete = sorted(i for i, s in by_isot.items() if len(s) == 16)
    if not complete:
        return None
    if t_mjd is not None:
        ev_isot = mjd_to_isot(t_mjd)
        before = [i for i in complete if i <= ev_isot]
        if before:
            return Path(by_isot[before[-1]]["00"])
        warn(f"no complete cal set at or before {ev_isot}; using the "
             f"newest ({complete[-1]})")
    return Path(by_isot[complete[-1]]["00"])


def resolve_dec(c2: Dict[str, Any], ev_dir: Path) -> Optional[float]:
    """Archived pointing dec (what C3 uses), else C3's provenance."""
    for v in (c2.get("pointing_dec_deg"),):
        try:
            if v is not None and -90.0 <= float(v) <= 90.0:
                return float(v)
        except (TypeError, ValueError):
            pass
    fbj = ev_dir / "filterbank" / "filterbank.json"
    if fbj.is_file():
        try:
            v = json.loads(fbj.read_text()).get("dec_deg")
            if v is not None:
                return float(v)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass
    return None


def other_toolkits() -> List[str]:
    try:
        out = subprocess.run(["pgrep", "-af", "dsa110-bbproc/[t]oolkit"],
                             capture_output=True, text=True).stdout
    except OSError:
        return []
    return [ln for ln in out.splitlines() if ln.strip()]


def run(cmd: List[str]) -> Dict[str, Any]:
    print("+ " + " ".join(cmd), flush=True)
    t0 = time.monotonic()
    rc = subprocess.run(cmd).returncode
    dt = round(time.monotonic() - t0, 1)
    print(f"  rc={rc} in {dt} s", flush=True)
    return {"cmd": cmd, "rc": rc, "elapsed_s": dt}


def main() -> int:
    argv = sys.argv[1:]
    extra: List[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]

    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Arguments after `--` are passed to the toolkit verbatim.")
    ap.add_argument("event", help="candidate name, e.g. 261215tdri")
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR,
                    help=f"output directory [{DEFAULT_OUTDIR}]")
    ap.add_argument("--tscrunch", type=int, default=1,
                    help="time integration in native 32.768 us samples; "
                         "must divide 4096 [1 = native; C3 uses 8]")
    ap.add_argument("--rfi", choices=("off", "on", "both"), default="off",
                    help="SK RFI flagging variant(s) [off]")
    ap.add_argument("--gpu", type=int, default=1,
                    help="GPU index [1; C3's worker uses 0]")
    ap.add_argument("--plot", action="store_true",
                    help="also render bbproc plot_fil.py PNG(s) "
                         "(loads the whole .fil: ~10 GB RAM at native)")
    ap.add_argument("--root", action="append", default=None,
                    help="candidate root(s) to search "
                         f"[{', '.join(DEFAULT_ROOTS)}]")
    ap.add_argument("--dec-deg", type=float, default=None,
                    help="override the pointing dec (deg)")
    ap.add_argument("--l", dest="l_rad", type=float, default=None,
                    help="override l (rad)")
    ap.add_argument("--m", dest="m_rad", type=float, default=None,
                    help="override m (rad)")
    ap.add_argument("--cal", default=None,
                    help="override the cal blob (the sb00 .dat)")
    ap.add_argument("--toolkit", default=_DEFAULTS.toolkit_bin)
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing outputs")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the commands and exit")
    a = ap.parse_args(argv)

    if a.tscrunch < 1 or T_PER_BLOCK % a.tscrunch:
        die(f"--tscrunch must divide {T_PER_BLOCK}")
    name = a.event.strip().rstrip("/").split("/")[-1]
    roots = a.root or list(DEFAULT_ROOTS)
    ev_dir = find_event(name, roots)
    volt_dir = ev_dir / "Level2" / "voltages"
    outdir = Path(a.outdir).resolve()
    for r in roots:
        try:
            outdir.relative_to(Path(r).resolve())
            die(f"--outdir {outdir} is inside the candidate tree {r}; "
                "this tool never writes there")
        except ValueError:
            pass

    frags = sorted(volt_dir.glob(f"{name}_sb??_data.out"))
    if not frags:
        die(f"no voltage fragments in {volt_dir}")
    if len(frags) < 16:
        warn(f"only {len(frags)}/16 subband fragments; the missing "
             "subbands will be zero in the filterbank")
    man = load_manifests(volt_dir, name)

    l3 = ev_dir / "Level3" / f"{name}.json"
    try:
        c2 = json.loads(l3.read_text()).get("c2") or {}
    except (OSError, json.JSONDecodeError) as exc:
        die(f"cannot read {l3}: {exc}")
        raise AssertionError
    l = a.l_rad if a.l_rad is not None else float(c2.get("l_median") or 0.0)
    m = a.m_rad if a.m_rad is not None else float(c2.get("m_median") or 0.0)
    dm = float(c2.get("dm_median") or 0.0)
    t_peak = c2.get("t_peak_mjd")
    t_peak = float(t_peak) if t_peak else None
    dec = a.dec_deg if a.dec_deg is not None else resolve_dec(c2, ev_dir)
    if dec is None:
        die("no archived pointing dec for this event; pass --dec-deg "
            "(without it the beam is decorrelated)")

    tstart = _tstart_from_manifest(volt_dir, name)
    if tstart is None:
        die("no block_mjd_first in the voltage manifests; cannot set "
            "tstart (pass `-- --mjd <MJD>` and fix this tool if needed)")
    n_blocks = max((int(x.get("n_blocks_written") or 0) for x in man),
                   default=0) or 24
    tsamp_us = NATIVE_SAMPLE_US * a.tscrunch
    nsamp = n_blocks * T_PER_BLOCK // a.tscrunch
    fil_bytes = nsamp * FIL_NCHAN * 4

    cal = Path(a.cal) if a.cal else pick_cal(
        ev_dir, _DEFAULTS.cal_applied_dir, t_peak)
    if cal is None:
        warn("no cal blob found: beamforming WITHOUT cal phases")

    width_search = float(c2.get("width_median") or 1.0)
    search_us = period_from_mapping(c2, "sample_period_us",
                                    "peak_sample_period_us",
                                    default=T_INT_SEARCH_US)
    width_fil = max(1, round(width_search * search_us / tsamp_us))
    t0_s = ((t_peak - tstart) * 86400.0 - _sweep_s(dm)
            if t_peak is not None else None)

    stem = name + ("_native" if a.tscrunch == 1 else f"_ts{a.tscrunch}")
    variants = {"off": [False], "on": [True], "both": [False, True]}[a.rfi]
    jobs = []
    for rfi in variants:
        fil = outdir / f"{stem}{'_rfi' if rfi else ''}.fil"
        cmd = [a.toolkit, "-D", str(volt_dir), "-E", name, "-P", str(fil),
               "--l", repr(l), "--m", repr(m),
               "--core", _DEFAULTS.core_antennas,
               "--tscrunch", str(a.tscrunch), "--gpu", str(a.gpu),
               "--dec-deg", repr(dec), "--mjd", repr(tstart)]
        if cal is not None:
            cmd += ["-w", str(cal)]
            if _DEFAULTS.phase_only:
                cmd += ["--phase-only"]
        if rfi:
            cmd += ["--rfi"]
        cmd += extra
        plot = [sys.executable, _DEFAULTS.plot_script, str(fil),
                "--dm", repr(dm), "--width", str(width_fil),
                "--event", name, "--lm", repr(l), repr(m),
                "--out", str(fil.with_suffix(".png"))]
        if t0_s is not None and t0_s > 0.0:
            plot += ["--t0", repr(t0_s)]
        jobs.append((fil, cmd, plot))

    print(f"event      {name}  ({ev_dir})")
    print(f"position   l={l!r} m={m!r} rad   dec={dec!r} deg")
    print(f"dm/width   {dm} pc/cc, {width_search:g} x {search_us} us "
          f"-> {width_fil} fil samples")
    print(f"tstart     MJD {tstart!r} ({n_blocks} blocks, "
          f"{n_blocks * BLOCK_S:.3f} s)")
    if t0_s is not None:
        print(f"burst      t_peak at {(t_peak - tstart) * 86400.0:.4f} s "
              f"(bottom of band); {t0_s:.4f} s dedispersed to the top")
    print(f"cal        {cal}")
    print(f"output     {nsamp} x {FIL_NCHAN} ch x float32, tsamp "
          f"{tsamp_us:.3f} us, {fil_bytes / 1e9:.2f} GB per file")

    if a.dry_run:
        for fil, cmd, plot in jobs:
            print("+ " + " ".join(cmd))
            if a.plot:
                print("+ " + " ".join(plot))
        return 0

    if not shutil.which(a.toolkit) and not os.access(a.toolkit, os.X_OK):
        die(f"toolkit not executable: {a.toolkit}")
    for fil, _, _ in jobs:
        if fil.exists() and not a.force:
            die(f"{fil} exists (use --force to overwrite)")
    outdir.mkdir(parents=True, exist_ok=True)
    need = fil_bytes * len(jobs) * 1.05
    free = shutil.disk_usage(outdir).free
    if free < need:
        die(f"{outdir} has {free / 1e9:.1f} GB free, need "
            f"{need / 1e9:.1f} GB")
    busy = other_toolkits()
    if busy:
        warn("another toolkit is running (C3?) -- it will compete for "
             "disk bandwidth" + ("" if a.gpu != 0 else " and GPU 0") +
             ":\n  " + "\n  ".join(busy))

    prov: Dict[str, Any] = {
        "event": name, "event_dir": str(ev_dir), "l": l, "m": m, "dm": dm,
        "dec_deg": dec, "tstart_mjd": tstart, "t_peak_mjd": t_peak,
        "t0_s_dedispersed_top": t0_s, "tscrunch": a.tscrunch,
        "tsamp_us": tsamp_us, "nsamp": nsamp, "width_fil_samples": width_fil,
        "cal_sb00": str(cal) if cal else None, "n_fragments": len(frags),
        "made_unix": time.time(), "runs": []}
    ok = True
    for fil, cmd, plot in jobs:
        r = run(cmd)
        prov["runs"].append(r)
        if r["rc"] != 0 or not fil.is_file():
            ok = False
            continue
        if a.plot:
            pr = run(plot)
            prov["runs"].append(pr)
            ok = ok and pr["rc"] == 0
    (outdir / f"{stem}.json").write_text(
        json.dumps(prov, indent=2, default=str) + "\n")
    print(f"provenance {outdir / (stem + '.json')}")
    for fil, _, _ in jobs:
        if fil.is_file():
            print(f"wrote      {fil}  ({fil.stat().st_size / 1e9:.2f} GB)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
