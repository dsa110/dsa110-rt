"""Known-pulsar match for the C3 KEEP Slack card label (label only, pure).

:func:`match_known_pulsar` answers "is this KEEP probably a known pulsar?"
for the card's main message (``slack_notify.SlackNotifier``): the catalogue
pulsar within ``radius_arcmin`` of the candidate's sky position whose DM
agrees with the candidate's DETECTION DM (the one the card quotes) to within
``max(dm_tol_abs, dm_tol_frac * DM_psr)``. Several matches: the smallest
separation wins (then the smallest DM difference).

A label, nothing more: it never feeds triggering, the cube veto, decide(),
voltage collection, injection handling or annotations.

Catalogue: ``data/known_pulsars.json`` next to this module, the full ATNF
psrcat v1.59 list (every pulsar with a DM and a J2000 position) frozen into
the repo by ``tools/ops/gen_known_pulsars.py``; never fetched or regenerated
at runtime. Loaded once per path and cached. Catalogue positions are J2000 at
their epoch (FK5 ~ ICRS to << 1 arcsec); proper motions are ignored.

Best-effort: a missing/unreadable catalogue, a bad row, a missing position
or DM, or a non-finite input gives ``None`` (no label) and is never raised.

Stdlib only (``slack_notify`` imports it at module load).
"""

from __future__ import annotations

import functools
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

LOG = logging.getLogger("dsart.services.known_pulsars")

CATALOGUE_PATH = Path(__file__).resolve().parent / "data" / "known_pulsars.json"

DEFAULT_RADIUS_ARCMIN = 5.0
DEFAULT_DM_TOL_ABS = 15.0
DEFAULT_DM_TOL_FRAC = 0.05


@dataclass(frozen=True)
class _Psr:
    name: str           # B name if any, else J name
    jname: str
    ra_deg: float
    dec_deg: float
    dm: float
    sin_dec: float
    cos_dec: float


@dataclass(frozen=True)
class _Catalogue:
    pulsars: Tuple[_Psr, ...]
    label: str          # e.g. "ATNF pulsar catalogue v1.59 (frozen 2026-12-14)"


def _row_to_psr(row: Any, idx: Dict[str, int]) -> Optional[_Psr]:
    try:
        ra = float(row[idx["ra_deg"]])
        dec = float(row[idx["dec_deg"]])
        dm = float(row[idx["dm"]])
        jname = str(row[idx["jname"]] or "").strip()
        name = str(row[idx["name"]] or "").strip() or jname
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if not (name and math.isfinite(ra) and math.isfinite(dec) and math.isfinite(dm)
            and -90.0 <= dec <= 90.0):
        return None
    d = math.radians(dec)
    return _Psr(name, jname or name, ra % 360.0, dec, dm, math.sin(d), math.cos(d))


@functools.lru_cache(maxsize=4)
def _load(path: str) -> _Catalogue:
    """Parse the frozen catalogue (cached per path; a failure raises and is not cached)."""
    with open(path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    cols = list(doc["columns"])
    idx = {c: cols.index(c) for c in ("name", "jname", "ra_deg", "dec_deg", "dm")}
    pulsars = tuple(p for p in (_row_to_psr(r, idx) for r in doc["rows"]) if p is not None)
    if not pulsars:
        raise ValueError(f"{path}: no usable rows")
    label = (f"{doc.get('catalogue', 'ATNF pulsar catalogue')} "
             f"v{doc.get('catalogue_version', '?')} (frozen {doc.get('generated_utc', '?')})")
    return _Catalogue(pulsars, label)


def _sep_arcmin(ra_rad: float, sin_d: float, cos_d: float, p: _Psr) -> float:
    """Great-circle separation (Vincenty form, stable at all angles), arcmin."""
    dra = math.radians(p.ra_deg) - ra_rad
    sdra, cdra = math.sin(dra), math.cos(dra)
    num = math.hypot(p.cos_dec * sdra, cos_d * p.sin_dec - sin_d * p.cos_dec * cdra)
    den = sin_d * p.sin_dec + cos_d * p.cos_dec * cdra
    return math.degrees(math.atan2(num, den)) * 60.0


def _finite(*vals: Any) -> Optional[Tuple[float, ...]]:
    try:
        out = tuple(float(v) for v in vals)
    except (TypeError, ValueError):
        return None
    return out if all(math.isfinite(v) for v in out) else None


def match_known_pulsar(
    ra_deg: Any,
    dec_deg: Any,
    dm: Any,
    *,
    radius_arcmin: float = DEFAULT_RADIUS_ARCMIN,
    dm_tol_abs: float = DEFAULT_DM_TOL_ABS,
    dm_tol_frac: float = DEFAULT_DM_TOL_FRAC,
    catalogue_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Best catalogue pulsar matching (ra_deg, dec_deg) [ICRS, deg] and the
    detection ``dm`` [pc cm^-3], or ``None``.

    Match: separation <= ``radius_arcmin`` AND
    ``|dm - DM_psr| <= max(dm_tol_abs, dm_tol_frac * DM_psr)``; several
    matches -> smallest separation (then smallest |dDM|). Returns a
    JSON-serialisable dict (the C3_decision.json audit record): ``name``
    (B name if any, else J name), ``jname``, ``sep_arcmin``,
    ``dm_catalogue``, ``dm_detection``, ``dm_tol_eff``, ``radius_arcmin``,
    ``dm_tol_abs``, ``dm_tol_frac``, ``cand_ra_deg``, ``cand_dec_deg``,
    ``catalogue``. Never raises.
    """
    try:
        return _match(ra_deg, dec_deg, dm, radius_arcmin, dm_tol_abs, dm_tol_frac,
                      catalogue_path)
    except Exception as exc:  # noqa: BLE001 — label only, never break the card
        LOG.warning("known_pulsars: match failed (no label): %s", exc)
        return None


def _match(ra_deg: Any, dec_deg: Any, dm: Any, radius_arcmin: Any, dm_tol_abs: Any,
           dm_tol_frac: Any, catalogue_path: Optional[Path]) -> Optional[Dict[str, Any]]:
    vals = _finite(ra_deg, dec_deg, dm, radius_arcmin, dm_tol_abs, dm_tol_frac)
    if vals is None:
        return None
    ra, dec, dm_det, radius, tol_abs, tol_frac = vals
    if not -90.0 <= dec <= 90.0 or radius < 0 or tol_abs < 0 or tol_frac < 0:
        return None
    cat = _load(str(catalogue_path if catalogue_path is not None else CATALOGUE_PATH))

    ra_rad, d = math.radians(ra % 360.0), math.radians(dec)
    sin_d, cos_d = math.sin(d), math.cos(d)
    best: Optional[Tuple[float, float, _Psr, float]] = None
    for p in cat.pulsars:
        tol = max(tol_abs, tol_frac * p.dm)
        ddm = abs(dm_det - p.dm)
        if ddm > tol:
            continue
        sep = _sep_arcmin(ra_rad, sin_d, cos_d, p)
        if sep > radius:
            continue
        if best is None or (sep, ddm) < (best[0], best[1]):
            best = (sep, ddm, p, tol)
    if best is None:
        return None
    sep, _ddm, p, tol = best
    return {
        "name": p.name,
        "jname": p.jname,
        "sep_arcmin": round(sep, 3),
        "dm_catalogue": p.dm,
        "dm_detection": round(dm_det, 3),
        "dm_tol_eff": round(tol, 3),
        "radius_arcmin": radius,
        "dm_tol_abs": tol_abs,
        "dm_tol_frac": tol_frac,
        "cand_ra_deg": round(ra % 360.0, 5),
        "cand_dec_deg": round(dec, 5),
        "catalogue": cat.label,
    }
