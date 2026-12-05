"""Owner-side gridding kernel (docs/x2/gridkern/PLAN.md Phase K).

The search owner places each (stream, class value) of the baselines corner-turn
format into the uv grid. ``nearest`` is today's single cell per value (bit-identical);
``kb`` spreads it over the cells within W/2 of its exact (u, v) with separable
Kaiser-Bessel weights I0(beta * sqrt(1 - (2 d / W)^2)), normalised to sum 1 per axis.

INTERFACE STUB (x2/kbring): :class:`OwnerKernel`, :data:`NEAREST` and
:func:`parse_owner_kernel` are the shared contract; the footprint builder, the owner
id and the noise-flattening map are implemented by the MAP work item (K1, K4).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

__all__ = ["OwnerKernel", "NEAREST", "DEFAULT_BETA", "parse_owner_kernel"]

#: Study defaults (README / study.py): beta per axis for the two supports measured.
DEFAULT_BETA = {1.5: (2.35, 2.35), 1.75: (2.69, 3.06)}


@dataclass(frozen=True)
class OwnerKernel:
    """``name`` "nearest" | "kb"; support ``wu`` x ``wv`` in cells; ``beta_u`` /
    ``beta_v`` the KB shape (None = :data:`DEFAULT_BETA` for the support)."""

    name: str = "nearest"
    wu: float = 1.0
    wv: float = 1.0
    beta_u: Optional[float] = None
    beta_v: Optional[float] = None

    @property
    def is_nearest(self) -> bool:
        return self.name == "nearest"

    def betas(self) -> Tuple[float, float]:
        if self.is_nearest:
            return (0.0, 0.0)
        bu, bv = self.beta_u, self.beta_v
        if bu is None or bv is None:
            du = DEFAULT_BETA.get(float(self.wu), DEFAULT_BETA[1.5])
            dv = DEFAULT_BETA.get(float(self.wv), DEFAULT_BETA[1.5])
            bu = du[0] if bu is None else bu
            bv = dv[1] if bv is None else bv
        return (float(bu), float(bv))

    def label(self) -> str:
        if self.is_nearest:
            return "nearest"
        bu, bv = self.betas()
        return f"kb{self.wu:g}x{self.wv:g}b{bu:g},{bv:g}"


NEAREST = OwnerKernel()


def parse_owner_kernel(name: str = "nearest", support: Optional[str] = None,
                       beta: Optional[str] = None) -> OwnerKernel:
    """CLI form: ``--owner-kernel kb --owner-kernel-support 1.75,1.75
    --owner-kernel-beta auto|BU,BV``."""
    name = (name or "nearest").strip().lower()
    if name == "nearest":
        return NEAREST
    if name != "kb":
        raise ValueError(f"owner kernel {name!r}: nearest | kb")
    s = (support or "1.5,1.5").split(",")
    if len(s) == 1:
        s = s * 2
    wu, wv = float(s[0]), float(s[1])
    if not (1.0 <= wu <= 4.0 and 1.0 <= wv <= 4.0):
        raise ValueError(f"owner kernel support {wu}x{wv} outside [1, 4]")
    bu = bv = None
    if beta and beta.strip().lower() != "auto":
        b = beta.split(",")
        if len(b) == 1:
            b = b * 2
        bu, bv = float(b[0]), float(b[1])
    return OwnerKernel("kb", wu, wv, bu, bv)
