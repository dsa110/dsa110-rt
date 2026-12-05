"""Owner-side gridding kernel (docs/x2/gridkern/PLAN.md Phase K, items K1-MAP + K4-MAP).

The search owner places each (stream, class value) of the baselines corner-turn
format into the uv grid. ``nearest`` is today's single cell per value (bit-identical);
``kb`` spreads it over the cells within W/2 of its exact (u, v) with separable
Kaiser-Bessel weights I0(beta * sqrt(1 - (2 d / W)^2)).

Shared contract (x2/kbring): :class:`OwnerKernel`, :data:`NEAREST`,
:func:`parse_owner_kernel`. Implemented here (MAP work item):

* :func:`owner_value_uv` (in ``grid.baseline_grid``) -- the exact owner position of
  every value: the ``_cells`` convention (F20 negation, class-mean E/N, sub-band
  centre frequency) WITHOUT ``np.rint``;
* :func:`kb_axis` -- the per-axis footprint (cells with ``|c - x| < W/2``) and weights;
* :func:`build_kb_csr` -- the owner CSR (``csr.OwnerCsr``) of a KB kernel: every
  footprint cell of every value is folded exactly like ``build_owner_csr`` /
  ``csr_from_value_cells`` fold a nearest cell (direct entry when the cell lies in
  the kept half, conj entry at the mirror when the mirror does), so a footprint
  straddling the fold line has entries in both halves and the image is exactly
  ``Re(ifft2(G_full))`` of the full-plane KB gridding; ``ent_weight = w_u * w_v``;
* :func:`owner_csr` -- the one entry point (``NEAREST`` returns today's CSR, same
  arrays and ``pattern_id``, ``ent_weight`` None);
* :func:`owner_id` -- blake2b(wire pattern_id, kernel label, Wu, Wv, beta_u, beta_v,
  normalisation); never part of the wire value map's ``_id_payload``;
* K4: :func:`noise_table`, :func:`noise_variance_map`, :func:`noise_flat_map` --
  the per-pixel image noise variance ``V(x) = sum_Delta C_Delta e^{2 pi i Delta.x}``
  (``Delta = c_e - c_e'`` between two footprint cells of one value) and the
  noise-flattening multiply that puts every pixel in sigma units.

Normalisation (``OwnerKernel.norm``; integrator decision 2026-12-05, overriding the
PLAN K1 "sum w = 1" wording):

* ``"int"`` (default) -- FIXED SHAPE: per axis ``w(t) = KB(t - x) / K_int`` with ONE
  constant ``K_int = int_{-W/2}^{W/2} KB(d) dd = W sinh(beta) / beta`` (the mean over the
  fractional offset of ``sum_t KB``), so ``sum_t w`` is 1 on average over values and the
  mean image scale matches nearest. This is the study's kernel
  (``docs/x2/gridkern/study3.rho_sb`` / ``study9.py``).
* ``"sum"`` -- each value's per-axis weights divided by their own sum (sum w = 1 per
  value): reweights values by their fractional cell offset and loses rate.

Box rate (study model, which this chain reproduces to 1e-4 at centre/half/edge/corner --
``tests/x2/test_owner_kernel_snr.py``): nearest 0.806; "int" 0.922 (1.5) / 0.943 (1.75);
"sum" 0.907 / 0.926. "int" has centre S/N 0.982 (1.5) / 0.986 (1.75) of ideal (unequal
visibility weights -- expected) and gains at the edges and corners.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["OwnerKernel", "NEAREST", "DEFAULT_BETA", "NORMS", "parse_owner_kernel",
           "kb_integral", "kb_axis", "kb_footprints", "build_kb_csr", "owner_csr", "owner_id",
           "effective_owner_id", "csr_value_footprints", "noise_table", "noise_variance_map", "noise_flat_map"]

#: Study defaults (README / study.py): beta per axis for the two supports measured.
DEFAULT_BETA = {1.5: (2.35, 2.35), 1.75: (2.69, 3.06)}
#: per-axis weight normalisations (see module doc)
NORMS = ("int", "sum")
_PERSON = b"dsart-x2-owner"         # blake2b personalisation (<= 16 bytes)


@dataclass(frozen=True)
class OwnerKernel:
    """``name`` "nearest" | "kb"; support ``wu`` x ``wv`` in cells (``wu`` on the u =
    EW = grid column axis, ``wv`` on v = NS = row); ``beta_u`` / ``beta_v`` the KB
    shape (None = :data:`DEFAULT_BETA` for the support); ``norm`` the per-axis weight
    normalisation (:data:`NORMS`)."""

    name: str = "nearest"
    wu: float = 1.0
    wv: float = 1.0
    beta_u: Optional[float] = None
    beta_v: Optional[float] = None
    norm: str = "int"

    def __post_init__(self) -> None:
        if self.name not in ("nearest", "kb"):
            raise ValueError(f"owner kernel {self.name!r}: nearest | kb")
        if self.norm not in NORMS:
            raise ValueError(f"owner kernel norm {self.norm!r}: one of {NORMS}")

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
        s = f"kb{self.wu:g}x{self.wv:g}b{bu:g},{bv:g}"
        return s if self.norm == "int" else f"{s}n{self.norm}"


NEAREST = OwnerKernel()


def parse_owner_kernel(name: str = "nearest", support: Optional[str] = None,
                       beta: Optional[str] = None, norm: Optional[str] = None) -> OwnerKernel:
    """CLI form: ``--owner-kernel kb --owner-kernel-support 1.75,1.75
    --owner-kernel-beta auto|BU,BV`` (+ optional ``norm`` int (default) | sum)."""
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
    return OwnerKernel("kb", wu, wv, bu, bv, (norm or "int").strip().lower())


# ---------------------------------------------------------------------------------------
# K1-MAP: footprints and the KB owner CSR
# ---------------------------------------------------------------------------------------
def kb_integral(W: float, beta: float) -> float:
    """``K_int = int_{-W/2}^{W/2} I0(beta sqrt(1 - (2 d / W)^2)) dd = W sinh(beta) / beta``
    (``W`` at ``beta = 0``): the mean over the fractional offset of ``sum_t KB(t - x)``."""
    b = float(beta)
    return float(W) * (np.sinh(b) / b if b != 0.0 else 1.0)


def kb_axis(x: np.ndarray, W: float, beta: float, norm: str = "int") -> Tuple[np.ndarray, np.ndarray]:
    """Per-axis KB footprint of exact positions ``x`` (cells, any origin).

    Returns ``(cells int64 [n, K], w float64 [n, K])``: the candidate cells
    ``floor(x) + (-R .. R)`` and their weights ``I0(beta sqrt(1 - (2 d / W)^2))``,
    ``d = cell - x``, for ``|d| < W/2`` (strict, as the study) and 0 elsewhere;
    ``norm="int"``: divided by the constant :func:`kb_integral` (fixed shape, rows sum
    to 1 on average over x); ``"sum"``: each row divided by its own sum."""
    x = np.asarray(x, dtype=np.float64)
    if not W >= 1.0:
        raise ValueError(f"support {W} < 1")
    R = int(np.ceil(W / 2.0)) + 1
    t = np.floor(x)[:, None] + np.arange(-R, R + 1, dtype=np.float64)[None, :]
    d = t - x[:, None]
    ok = np.abs(d) < (W / 2.0)
    arg = np.clip(1.0 - (2.0 * d / W) ** 2, 0.0, None)
    w = np.where(ok, np.i0(beta * np.sqrt(arg)), 0.0)
    if norm == "int":
        w = w / kb_integral(W, beta)
    elif norm == "sum":
        w = w / w.sum(axis=1, keepdims=True)
    else:
        raise ValueError(f"norm={norm!r}")
    return t.astype(np.int64), w


def kb_footprints(vmap, kernel: OwnerKernel) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Per stream ``(value, row, col, w)`` of every footprint cell (full-plane grid
    coordinates mod N, ``w = w_u * w_v`` float64), values ascending, cells in
    (v-cell, u-cell) order within a value."""
    from ...grid.baseline_grid import owner_value_uv

    if kernel.is_nearest:
        raise ValueError("kb_footprints: nearest has no footprint (use the value cells)")
    N = int(vmap.n_grid)
    half = N // 2
    bu, bv = kernel.betas()
    out = []
    for roff, coff in owner_value_uv(vmap):
        cu, wu = kb_axis(coff, kernel.wu, bu, kernel.norm)          # u = column axis
        cv, wv = kb_axis(roff, kernel.wv, bv, kernel.norm)          # v = row axis
        n = cu.shape[0]
        w = wv[:, :, None] * wu[:, None, :]                          # [n, Kv, Ku]
        ok = (wv[:, :, None] > 0) & (wu[:, None, :] > 0)
        val = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None, None], w.shape)
        row = np.broadcast_to(cv[:, :, None] + half, w.shape)
        col = np.broadcast_to(cu[:, None, :] + half, w.shape)
        out.append((val[ok], np.mod(row[ok], N), np.mod(col[ok], N), w[ok]))
    return out


def _pid(*parts) -> str:
    h = hashlib.blake2b(digest_size=8)
    for p in parts:
        h.update(np.ascontiguousarray(p).tobytes() if isinstance(p, np.ndarray) else repr(p).encode())
    return h.hexdigest()


def owner_id(pattern_id: int, kernel: OwnerKernel) -> Optional[str]:
    """16-hex owner id = blake2b(wire pattern_id, kernel label, Wu, Wv, beta_u, beta_v,
    normalisation); None for nearest (the owner maps are then a function of the wire
    ``pattern_id`` alone). The fold is not hashed: both folds give the same image."""
    if kernel.is_nearest:
        return None
    bu, bv = kernel.betas()
    payload = (b"x2owner" + np.uint64(int(pattern_id) & 0xFFFFFFFFFFFFFFFF).tobytes()
               + kernel.name.encode() + b"|" + kernel.label().encode() + b"|"
               + np.array([kernel.wu, kernel.wv, bu, bv], dtype="<f8").tobytes()
               + kernel.norm.encode())
    return hashlib.blake2b(payload, digest_size=8, person=_PERSON).hexdigest()


def effective_owner_id(csr, pattern_id: Optional[int] = None) -> str:
    """What status / cutouts / raw-window metadata should record: the CSR's
    ``owner_id`` when set (KB), else the wire ``pattern_id`` (16 hex) or, without one,
    the CSR's own ``pattern_id``."""
    oid = getattr(csr, "owner_id", None)
    if oid:
        return str(oid)
    if pattern_id is not None:
        return f"{int(pattern_id) & 0xFFFFFFFFFFFFFFFF:016x}"
    return str(csr.pattern_id)


def _fold_entries(N: int, fold: str, st, val, row, col, wt):
    """Fold full-plane entries into the kept half exactly like
    ``csr.csr_from_value_cells`` (direct when the cell is in the half, conj at the
    mirror when the mirror is)."""
    mr, mc = (N - row) % N, (N - col) % N
    if fold == "col":
        d, m = col <= N // 2, mc <= N // 2
    else:
        d, m = row <= N // 2, mr <= N // 2
    u = np.concatenate([row[d], mr[m]])
    w = np.concatenate([col[d], mc[m]])
    s = np.concatenate([st[d], st[m]])
    v = np.concatenate([val[d], val[m]])
    c = np.concatenate([np.zeros(int(d.sum()), np.int64), np.ones(int(m.sum()), np.int64)])
    g = np.concatenate([wt[d], wt[m]])
    return u, w, s, v, c, g


def build_kb_csr(vmap, kernel: OwnerKernel, *, fold: str = "auto"):
    """The ``csr.OwnerCsr`` of a KB owner kernel for a baselines value map.

    Cells are line-major (col fold: by column, then row) and each cell's entries
    in the frozen ``(stream, conj, value)`` order, exactly as
    ``csr_from_value_cells``; ``ent_weight = f32(w_u * w_v)``; ``owner_id`` =
    :func:`owner_id`. ``fold="auto"`` picks the axis with fewer K2 lines for the
    footprint cells (``csr.choose_fold``)."""
    from .csr import OwnerCsr, choose_fold

    if kernel.is_nearest:
        raise ValueError("build_kb_csr: nearest -> owner_csr(vmap, NEAREST)")
    N = int(vmap.n_grid)
    if N % 2:
        raise ValueError("n_grid must be even")
    fps = kb_footprints(vmap, kernel)
    if fold == "auto":
        fold = choose_fold([r * N + c for _v, r, c, _w in fps], N)
    if fold not in ("col", "row"):
        raise ValueError(f"fold={fold!r}")
    n_values = np.array([int(sv.n_values) for sv in vmap.streams], dtype=np.int32)
    st = np.concatenate([np.full(fp[0].size, s, np.int64) for s, fp in enumerate(fps)])
    val = np.concatenate([fp[0] for fp in fps])
    row = np.concatenate([fp[1] for fp in fps])
    col = np.concatenate([fp[2] for fp in fps])
    wt = np.concatenate([fp[3] for fp in fps])
    u, w, s, v, c, g = _fold_entries(N, fold, st, val, row, col, wt)
    line, pos = (w, u) if fold == "col" else (u, w)
    order = np.lexsort((v, c, s, pos, line))           # line-major; entries (stream, conj, value)
    u, w, s, v, c, g = u[order], w[order], s[order], v[order], c[order], g[order]
    line, pos = (w, u) if fold == "col" else (u, w)
    key = line * N + pos
    ekey = ((key * vmap.n_streams + s) * 2 + c) * (int(n_values.max()) + 1) + v
    if np.any(np.diff(ekey) == 0):
        raise AssertionError("duplicate (cell, stream, conj, value) entry")
    starts = np.concatenate([[0], np.nonzero(np.diff(key))[0] + 1])
    cell_ptr = np.concatenate([starts, [key.size]]).astype(np.int32)
    ent_weight = g.astype(np.float32)
    cell_u = u[starts].astype(np.int32)
    cell_w = w[starts].astype(np.int32)
    return OwnerCsr(
        n_grid=N, n_stream=len(vmap.streams), n_values=n_values, cell_u=cell_u, cell_w=cell_w,
        cell_ptr=cell_ptr, ent_stream=s.astype(np.int32), ent_value=v.astype(np.int32),
        ent_conj=c.astype(np.int8),
        pattern_id=_pid(N, fold, cell_u, cell_w, cell_ptr, s.astype(np.int32),
                        v.astype(np.int32), c.astype(np.int8), ent_weight,
                        f"{int(vmap.pattern_id) & 0xFFFFFFFFFFFFFFFF:016x}", kernel.label()),
        fold=fold, ent_weight=ent_weight, owner_id=owner_id(int(vmap.pattern_id), kernel),
    )


def owner_csr(vmap, kernel: OwnerKernel = NEAREST, *, fold: str = "auto"):
    """``(csr, w_ent)``: the owner CSR for ``kernel``. ``NEAREST`` is today's code
    path verbatim (col fold: WS-P's ``OwnerCsr`` re-ordered by ``csr_from_owner``,
    ``w_ent`` its per-entry sqrt(n); row fold: ``csr_from_value_cells``, ``w_ent``
    None); KB: :func:`build_kb_csr` (``w_ent`` None -- the per-value sqrt(n) stays in
    ``DmInputs.w_v``, the kernel product is ``csr.ent_weight``)."""
    from .csr import choose_fold, csr_from_owner, csr_from_value_cells

    if not kernel.is_nearest:
        if vmap.kind != "baselines":
            raise ValueError(f"owner kernel {kernel.label()} needs the baselines value kind "
                             f"(exact class positions), not {vmap.kind!r}")
        return build_kb_csr(vmap, kernel, fold=fold), None
    cells_all = [np.asarray(sv.cell_row, np.int64) * int(vmap.n_grid)
                 + np.asarray(sv.cell_col, np.int64) for sv in vmap.streams]
    if fold == "auto":
        fold = choose_fold(cells_all, int(vmap.n_grid))
    if fold == "col":
        return csr_from_owner(vmap.owner)
    return csr_from_value_cells(cells_all, n_grid=int(vmap.n_grid), fold=fold,
                                extra_id=f"{int(vmap.pattern_id):016x}"), None


# ---------------------------------------------------------------------------------------
# K4-MAP: noise-flattening map
# ---------------------------------------------------------------------------------------
def _wrap(d: np.ndarray, N: int) -> np.ndarray:
    return np.mod(d + N // 2, N) - N // 2


def csr_value_footprints(csr) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """De-fold an owner CSR into per-value FULL-PLANE footprints -- the source of truth
    for anything that needs a value's cells (noise map, psr tap phasors, re-imaging).

    Returns ``(stream, value, row, col, weight)`` (int64 x4, float64), one row per
    (value, full-plane cell), sorted by (stream, value, row, col): a direct entry's
    full-plane cell is its half cell ``(cell_u, cell_w)``, a conj entry's the mirror
    ``((N - u) % N, (N - w) % N)``; on the self-mirror line a value's direct and conj
    entries are the SAME full-plane cell and appear once. ``weight`` = the entry's
    ``ent_weight`` (1 when None). Value ``z`` then images as
    ``Re(z sum_cells weight e^{2 pi i (row y + col x) / N}) / N^2`` (``row``, ``col``
    in today's DC-at-N/2 array layout; ``y, x`` the ifft2 output index, i.e. before
    the fftshift = the engine's checkerboard)."""
    N = int(csr.n_grid)
    ne = np.diff(np.asarray(csr.cell_ptr, dtype=np.int64))
    cu = np.repeat(np.asarray(csr.cell_u, np.int64), ne)
    cw = np.repeat(np.asarray(csr.cell_w, np.int64), ne)
    cj = np.asarray(csr.ent_conj).astype(bool)
    fr = np.where(cj, (N - cu) % N, cu)
    fc = np.where(cj, (N - cw) % N, cw)
    wt = (np.ones(cu.size) if getattr(csr, "ent_weight", None) is None
          else np.asarray(csr.ent_weight, dtype=np.float64))
    s = np.asarray(csr.ent_stream, np.int64)
    v = np.asarray(csr.ent_value, np.int64)
    V1 = int(v.max(initial=0)) + 1
    ckey = ((s * V1 + v) * N + fr) * N + fc
    order = np.argsort(ckey, kind="stable")
    ckey, s, v, fr, fc, wt = ckey[order], s[order], v[order], fr[order], fc[order], wt[order]
    first = np.concatenate([[True], np.diff(ckey) != 0])
    if not first.all():
        head = np.nonzero(first)[0][np.cumsum(first) - 1]       # each entry's group head
        if np.max(np.abs(wt - wt[head])) > 1e-6 * max(1.0, float(np.abs(wt).max())):
            raise AssertionError("direct/conj duplicates of one full-plane cell disagree in weight")
    return s[first], v[first], fr[first], fc[first], wt[first]


def noise_table(csr, value_sigma: Sequence[np.ndarray]) -> Tuple[np.ndarray, int]:
    """``(C, D)``: ``C [2D+1, 2D+1]`` float64 with ``C[D + dr, D + dc]`` =
    ``sum_values sigma_v^2 sum_{e, e'} w_e w_e'`` over pairs of the value's
    full-plane footprint cells with ``(row_e - row_e', col_e - col_e') = (dr, dc)``
    (:func:`csr_value_footprints`, i.e. from the CSR alone). ``value_sigma[s][v]`` =
    per-component std of the decoded value (as :func:`csr.expected_image_sigma`)."""
    N = int(csr.n_grid)
    s, v, fr, fc, wt = csr_value_footprints(csr)
    V1 = int(v.max(initial=0)) + 1
    vkey = s * V1 + v
    sig2 = np.zeros(vkey.size)
    for st_i in np.unique(s):
        sel = s == st_i
        sv = np.asarray(value_sigma[int(st_i)], dtype=np.float64)
        sig2[sel] = sv[v[sel]] ** 2
    # group per value, pad to K cells
    starts = np.concatenate([[0], np.nonzero(np.diff(vkey))[0] + 1])
    cnt = np.diff(np.concatenate([starts, [vkey.size]]))
    K = int(cnt.max(initial=0))
    G = starts.size
    slot = np.arange(vkey.size) - np.repeat(starts, cnt)
    R = np.zeros((G, K), np.int64)
    Cc = np.zeros((G, K), np.int64)
    Wp = np.zeros((G, K))
    gi = np.repeat(np.arange(G), cnt)
    R[gi, slot] = fr
    Cc[gi, slot] = fc
    Wp[gi, slot] = wt
    s2 = sig2[starts]
    dr = _wrap(R[:, :, None] - R[:, None, :], N)
    dc = _wrap(Cc[:, :, None] - Cc[:, None, :], N)
    pw = s2[:, None, None] * Wp[:, :, None] * Wp[:, None, :]
    nz = pw != 0
    D = int(max(np.abs(dr[nz]).max(initial=0), np.abs(dc[nz]).max(initial=0)))
    if D > 8:
        raise ValueError(f"footprint spans {D} cells: not a compact owner kernel")
    C = np.zeros((2 * D + 1, 2 * D + 1))
    np.add.at(C, (dr[nz] + D, dc[nz] + D), pw[nz])
    return C, D


def noise_variance_map(csr, value_sigma: Sequence[np.ndarray], yx=None) -> np.ndarray:
    """``V [N, N]`` float64: the per-pixel variance of the engine's raw image
    (``irfft2`` of the folded, checkerboarded K1 output, before the pixel multiply)
    for independent circular value noise:
    ``V(y, x) = N^-4 sum_Delta C_Delta cos(2 pi (dr (y - N/2) + dc (x - N/2)) / N)``
    (image row ``y`` is conjugate to the grid row, column ``x`` to the grid column;
    the ``(-1)^(dr + dc)`` of the checkerboard is the ``- N/2``). Its mean over the
    N x N image is ``C_0 / N^4`` = :func:`csr.expected_image_sigma` squared.

    ``yx [J, 2]`` (fractional (row, col) pixel coordinates, e.g. psr tap jobs):
    ``V [J]`` evaluated there instead (the same smooth trigonometric sum)."""
    N = int(csr.n_grid)
    C, D = noise_table(csr, value_sigma)
    if yx is None:
        y = (np.arange(N, dtype=np.float64) - N // 2)[:, None]
        x = (np.arange(N, dtype=np.float64) - N // 2)[None, :]
    else:
        p = np.asarray(yx, dtype=np.float64).reshape(-1, 2)
        y, x = p[:, 0] - N // 2, p[:, 1] - N // 2
    V = np.zeros(np.broadcast(y, x).shape)
    for i in range(2 * D + 1):
        for j in range(2 * D + 1):
            c = C[i, j]
            if c == 0.0:
                continue
            dr, dc = i - D, j - D
            V += c * np.cos(2.0 * np.pi * (dr * y + dc * x) / N)
    return V / float(N) ** 4


def noise_flat_map(csr, value_sigma: Sequence[np.ndarray], *,
                   min_rel: float = 1e-3) -> Tuple[float, np.ndarray]:
    """``(image_scale, flat)``: ``image_scale = 1 / sqrt(<V>)`` (the scalar that puts
    the mean noise at 1; = ``1 / expected_image_sigma``) and ``flat [N, N]`` =
    ``sqrt(<V> / V(x))`` (float64; ``V / <V>`` clipped at ``min_rel`` -- such pixels
    only exist at the masked image edge). The engine's pixel multiply is
    ``mask * image_scale * flat``: unit noise at every pixel."""
    V = noise_variance_map(csr, value_sigma)
    mean = float(V.mean())
    if not mean > 0:
        raise ValueError("image noise variance is zero (empty CSR?)")
    rel = np.maximum(V / mean, float(min_rel))
    return 1.0 / np.sqrt(mean), 1.0 / np.sqrt(rel)
