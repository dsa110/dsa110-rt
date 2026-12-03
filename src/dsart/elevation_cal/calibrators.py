"""Which calibrator to use: the next transit of a source the SEFD page
uses at the current pointing dec (``sefd_sources.resolve_sources_for_dec``
- the calibration service's own selection, flux > 2 Jy) that is also
bright (``min_flux_jy``) and a usable calibrator at L band: VLA 20 cm
code "P" or "S" in the compact configurations (C and D letters). "S"
(slightly resolved) is fine here: each baseline is normalised to its own
pre-slew level and the slew changes only the pointing, so resolution
scales a baseline's amplitude by a constant and does not move the beam
peak (2026-12-03: admits 2253+161, 10 Jy, XXSS).
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from . import geometry

_DASH = Path(__file__).resolve().parents[3] / "tools" / "dashboard" / "dsa_monitor"
MIN_FLUX_JY = 5.0


@dataclass
class Candidate:
    name: str
    ra_deg: float
    dec_deg: float
    flux_jy: float
    code: str
    transit_mjd: float
    transit_el_deg: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def sources_for_dec(pt_dec_deg: float) -> Dict[str, Dict[str, object]]:
    if str(_DASH) not in sys.path:
        sys.path.insert(0, str(_DASH))
    import sefd_sources                                     # noqa: E402 (dashboard module)
    return sefd_sources.resolve_sources_for_dec(pt_dec_deg)


GOOD_CODES = ("P", "S")


def suitable(info: Dict[str, object], min_flux_jy: float = MIN_FLUX_JY) -> bool:
    code = str(info.get("code") or "")
    return float(info.get("flux_jy", 0.0)) >= min_flux_jy and len(code) >= 4 \
        and code[2] in GOOD_CODES and code[3] in GOOD_CODES


def upcoming(pt_dec_deg: float, after_mjd: float, *, min_flux_jy: float = MIN_FLUX_JY,
             min_lead_s: float = 900.0, horizon_days: float = 1.5,
             only: Optional[str] = None) -> List[Candidate]:
    """Suitable calibrator transits after ``after_mjd + min_lead_s``,
    soonest first (over ``horizon_days``)."""
    out: List[Candidate] = []
    start = after_mjd + min_lead_s / 86400.0
    for name, info in sources_for_dec(pt_dec_deg).items():
        if only and name != only:
            continue
        if not only and not suitable(info, min_flux_jy):
            continue
        ra, dec = float(info["ra_deg"]), float(info["dec_deg"])
        t = geometry.next_transit(ra, dec, start)
        while t < start + horizon_days:
            out.append(Candidate(name, ra, dec, float(info["flux_jy"]), str(info.get("code")),
                                 t, geometry.transit_elevation(ra, dec, t)))
            t = geometry.next_transit(ra, dec, t + 0.5)
    return sorted(out, key=lambda c: c.transit_mjd)
