"""Catalogue pulsars for transit folding (docs/x2/psrfold/CONTRACT.md).

Thin wrapper around the ATNF ``psrcat`` binary (h23: ``/usr/bin/psrcat``, catalogue
v1.59): :func:`query` returns every pulsar with ``S1400 >= s1400_min`` (mJy) whose
J2000 declination lies within ``half_width_deg`` of the pointing declination (any DM);
:func:`par_text` returns ``psrcat -e <name>`` (the ephemeris used for folding).

Pure stdlib + numpy; no astropy (h23 dashboard / service env and search-node test env).
"""
from __future__ import annotations

import math
import subprocess
from dataclasses import asdict, dataclass
from typing import List, Optional

PSRCAT = "/usr/bin/psrcat"
_FIELDS = ("name", "jname", "raj", "decj", "p0", "dm", "s1400", "w50", "binary")


@dataclass(frozen=True)
class Pulsar:
    name: str           # preferred name (B name if any), what psrcat -e accepts
    jname: str          # J2000 name; the job_id prefix
    raj: str            # sexagesimal strings as in the catalogue
    decj: str
    ra_deg: float       # J2000 / ICRS
    dec_deg: float
    p0_s: float
    dm: float
    s1400_mjy: float
    w50_ms: float       # NaN when the catalogue has none
    binary: str         # binary model ('' if isolated)

    def to_dict(self) -> dict:
        return asdict(self)


def hms_to_deg(s: str) -> float:
    parts = [float(x) for x in s.strip().split(":")]
    while len(parts) < 3:
        parts.append(0.0)
    return 15.0 * (parts[0] + parts[1] / 60.0 + parts[2] / 3600.0)


def dms_to_deg(s: str) -> float:
    s = s.strip()
    sign = -1.0 if s.startswith("-") else 1.0
    parts = [float(x) for x in s.lstrip("+-").split(":")]
    while len(parts) < 3:
        parts.append(0.0)
    return sign * (parts[0] + parts[1] / 60.0 + parts[2] / 3600.0)


def _num(tok: str) -> float:
    tok = tok.strip()
    if tok in ("", "*"):
        return float("nan")
    try:
        return float(tok)
    except ValueError:
        return float("nan")


def parse_psrcat_csv(text: str) -> List[Pulsar]:
    """Parse ``psrcat -c "<_FIELDS>" -nohead -nonumber -o short_csv`` output."""
    out: List[Pulsar] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("WARNING"):
            continue
        tok = [t.strip() for t in line.split(";")]
        if len(tok) < len(_FIELDS):
            continue
        name, jname, raj, decj, p0, dm, s14, w50, binary = tok[:9]
        try:
            ra, dec = hms_to_deg(raj), dms_to_deg(decj)
        except ValueError:
            continue
        p0v, dmv, s14v = _num(p0), _num(dm), _num(s14)
        if not (math.isfinite(p0v) and p0v > 0 and math.isfinite(dmv) and math.isfinite(s14v)):
            continue
        out.append(Pulsar(
            name=name, jname=jname if jname not in ("", "*") else name, raj=raj, decj=decj,
            ra_deg=ra, dec_deg=dec, p0_s=p0v, dm=dmv, s1400_mjy=s14v, w50_ms=_num(w50),
            binary="" if binary in ("", "*") else binary,
        ))
    return out


def query(dec_deg: float, *, half_width_deg: float = 1.6, s1400_min: float = 0.5,
          psrcat: str = PSRCAT, timeout_s: float = 60.0) -> List[Pulsar]:
    """Pulsars with ``S1400 >= s1400_min`` and ``|DECJ - dec_deg| <= half_width_deg``."""
    lo, hi = float(dec_deg) - float(half_width_deg), float(dec_deg) + float(half_width_deg)
    cond = f"s1400 >= {float(s1400_min):g} && decj >= {lo:.6f} && decj <= {hi:.6f}"
    proc = subprocess.run(
        [psrcat, "-c", " ".join(_FIELDS), "-l", cond, "-nohead", "-nonumber", "-o", "short_csv"],
        capture_output=True, text=True, timeout=timeout_s, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"psrcat failed rc={proc.returncode}: {proc.stderr.strip()[:300]}")
    psrs = parse_psrcat_csv(proc.stdout)
    # psrcat's condition already filters; re-check (defensive against psrcat parse quirks)
    return [p for p in psrs if lo <= p.dec_deg <= hi and p.s1400_mjy >= s1400_min]


def par_text(name: str, *, psrcat: str = PSRCAT, timeout_s: float = 60.0) -> str:
    """``psrcat -e <name>`` (ephemeris in tempo2/PINT par format)."""
    proc = subprocess.run([psrcat, "-e", name], capture_output=True, text=True,
                          timeout=timeout_s, check=False)
    txt = proc.stdout
    if proc.returncode != 0 or "F0" not in txt and "P0" not in txt:
        raise RuntimeError(f"psrcat -e {name} failed: {proc.stderr.strip()[:300]}")
    return txt


def find(name: str, *, psrcat: str = PSRCAT) -> Optional[Pulsar]:
    """One pulsar by (B or J) name, or None."""
    proc = subprocess.run(
        [psrcat, "-c", " ".join(_FIELDS), "-nohead", "-nonumber", "-o", "short_csv", name],
        capture_output=True, text=True, timeout=60, check=False,
    )
    psrs = parse_psrcat_csv(proc.stdout)
    return psrs[0] if psrs else None
