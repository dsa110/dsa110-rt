#!/usr/bin/env python3
"""Freeze the ATNF pulsar catalogue into src/dsart/services/data/known_pulsars.json.

Offline, run by hand when the catalogue is updated; C3 never fetches or runs
psrcat at runtime (dsart.services.known_pulsars reads the frozen file). The
file feeds the "likely a pulsar" label on the C3 KEEP Slack card.

Selection: every catalogue pulsar with a DM and a J2000 position (psrcat
derives RAJ/DECJ for the few entries that only carry ecliptic coordinates).
Columns: name (B name if any, else J name: psrcat's NAME), jname, ra_deg,
dec_deg (J2000, degrees), dm (pc cm^-3), p0_s, s1400_mjy (null when the
catalogue has none).

    python tools/ops/gen_known_pulsars.py                     # h23 defaults
    python tools/ops/gen_known_pulsars.py --db /path/psrcat.db --out /tmp/k.json

Stdlib only.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import subprocess
import sys
from pathlib import Path

PSRCAT = "/usr/bin/psrcat"
PSRCAT_DB = "/usr/share/psrcat/psrcat.db"
OUT = Path(__file__).resolve().parents[2] / "src" / "dsart" / "services" / "data" / "known_pulsars.json"
FIELDS = ("name", "jname", "raj", "decj", "dm", "p0", "s1400")
COLUMNS = ["name", "jname", "ra_deg", "dec_deg", "dm", "p0_s", "s1400_mjy"]


def hms_to_deg(s: str) -> float:
    parts = [float(x) for x in s.strip().split(":")]
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"bad RA {s!r}")
    parts += [0.0] * (3 - len(parts))
    return 15.0 * (parts[0] + parts[1] / 60.0 + parts[2] / 3600.0)


def dms_to_deg(s: str) -> float:
    s = s.strip()
    sign = -1.0 if s.startswith("-") else 1.0
    parts = [float(x) for x in s.lstrip("+-").split(":")]
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"bad Dec {s!r}")
    parts += [0.0] * (3 - len(parts))
    return sign * (parts[0] + parts[1] / 60.0 + parts[2] / 3600.0)


def _num(tok: str) -> float | None:
    tok = tok.strip()
    if tok in ("", "*"):
        return None
    try:
        v = float(tok)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def catalogue_version(db: Path) -> str:
    """'1.59' from the db's '#CATALOGUE 1.59' header line ('unknown' if absent)."""
    with db.open("r", encoding="latin-1") as fh:
        for _ in range(50):
            line = fh.readline()
            if not line:
                break
            if line.startswith("#CATALOGUE"):
                return line.split()[1] if len(line.split()) > 1 else "unknown"
    return "unknown"


def parse_rows(text: str) -> tuple[list[list], int]:
    """psrcat short_csv output -> (rows, n_skipped). Rows without a DM or position are skipped."""
    rows: list[list] = []
    skipped = 0
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("WARNING"):
            continue
        tok = [t.strip() for t in line.split(";")]
        if len(tok) < len(FIELDS):
            skipped += 1
            continue
        name, jname, raj, decj, dm, p0, s14 = tok[:len(FIELDS)]
        try:
            ra, dec = hms_to_deg(raj), dms_to_deg(decj)
        except ValueError:
            skipped += 1
            continue
        dmv = _num(dm)
        if dmv is None or not (math.isfinite(ra) and math.isfinite(dec) and -90.0 <= dec <= 90.0):
            skipped += 1
            continue
        jname = jname if jname not in ("", "*") else name
        name = name if name not in ("", "*") else jname
        rows.append([name, jname, round(ra % 360.0, 6), round(dec, 6), dmv, _num(p0), _num(s14)])
    return rows, skipped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--psrcat", default=PSRCAT, help=f"psrcat binary (default {PSRCAT})")
    ap.add_argument("--db", type=Path, default=Path(PSRCAT_DB), help=f"psrcat.db (default {PSRCAT_DB})")
    ap.add_argument("--out", type=Path, default=OUT, help=f"output json (default {OUT})")
    ap.add_argument("--date", default=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d"),
                    help="generation date written to the header (default: today, UTC)")
    args = ap.parse_args(argv)

    proc = subprocess.run(
        [args.psrcat, "-db_file", str(args.db), "-c", " ".join(FIELDS),
         "-nohead", "-nonumber", "-o", "short_csv"],
        capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        print(f"psrcat failed rc={proc.returncode}: {proc.stderr.strip()[:300]}", file=sys.stderr)
        return 1
    rows, skipped = parse_rows(proc.stdout)
    if not rows:
        print("psrcat returned no usable rows", file=sys.stderr)
        return 1
    version = catalogue_version(args.db)
    header = {
        "catalogue": "ATNF pulsar catalogue",
        "catalogue_version": version,
        "generated_utc": args.date,
        "generator": "tools/ops/gen_known_pulsars.py",
        "source": (f"psrcat -db_file {args.db} -c '{' '.join(FIELDS)}' -o short_csv; every pulsar with a DM "
                   f"and a J2000 position ({len(rows)} of {len(rows) + skipped}); used by "
                   "dsart.services.known_pulsars for the C3 Slack card 'likely a pulsar' label"),
        "n_rows": len(rows),
        "columns": COLUMNS,
    }
    # One row per line: diffs between catalogue versions stay readable.
    body = ",\n".join("  " + json.dumps(r) for r in rows)
    head = json.dumps(header, indent=1)[:-2]          # drop the closing "\n}"
    text = f"{head},\n \"rows\": [\n{body}\n ]\n}}\n"
    json.loads(text)                                   # self-check
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(text)
    tmp.replace(args.out)
    print(f"{args.out}: {len(rows)} pulsars (skipped {skipped} without DM/position), "
          f"catalogue v{version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
