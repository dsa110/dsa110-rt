"""On-demand cutout producer of one search half (SPEC §9, frozen v1 by WS-D).

Flow per request (``docs/x2/downstream_inventory.md`` §3.4):

1. **Validate** the 128-B ``DSCQ`` request (size, magic, version,
   ``plan_id`` -- 0 means "no check", ``n_t <= 4096``, raw window <= 4 s);
   a 64-B DSRT v1 packet is counted (``c2_trigger_v1_ignored``) and ignored.
2. **Enqueue** (depth 8, FAILED/QUEUE_FULL beyond); MANUAL requests are
   served after triggered ones; send ACCEPTED (64-B ``DSCS`` to C2:11501).
3. **Copy at accept** (``capture``, on the socket thread): per owned coarse
   DM the ring-v4 rows of every stream covering the cutout window and, with
   RAW_ARCHIVE, ``[t_peak - raw_pre, t_peak + raw_post)``, plus the stage-2
   extents -- before they rotate out of the 20 s ring (a window not released
   by ``deadline_s``, or already rotated out, is TOO_LATE). A builder thread
   serves the queue: the raw window is written verbatim with WS-D's D4
   ``raw_archive`` (``write_raw_slab`` per DM, ``write_raw_meta``,
   ``mark_raw_ok`` last; nothing when no DM has rows).
4. **Cutout**: every owned fine re-imaged ONCE over ``[t0, t0 + n_t)`` on
   the low-priority stream (``OwnerEngine.reimage_iter``) from the copy (or
   the ring), with the per-fine reductions on the GPU, normalised with the
   Layer-1 sigma applied at detection; tier-B rows are EXACT duplicates on ext rows 2k and 2k+1 (one tier
   sample, one image, two references -- C3's apex lookup relies on it);
   assembled by WS-D's ``x2.cutout.schema.assemble_cutout`` (the reference)
   and written with ``write_cutout`` (npz, then the json manifest).
5. **Upload** (``make_uploaders``): the cutout first, then the raw window;
   each half purges only its own files. **Report** DONE / PARTIAL / FAILED.

Socket listener and status sender are thin wrappers (``CutoutListener``);
everything else is CPU-testable without sockets or a GPU.
"""
from __future__ import annotations

import heapq
import itertools
import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

_LOG = logging.getLogger(__name__)

__all__ = [
    "REQ_STRUCT", "STATUS_STRUCT", "CutoutRequest", "decode_request", "encode_status",
    "CutoutImages", "CutoutProducer", "CutoutListener", "make_uploaders", "fine_axis_for_owner",
    "owner_meta", "row_input_frac", "ROW_VALID_MIN_FRAC",
    "ACCEPTED", "DONE", "PARTIAL", "FAILED",
]

REQ_STRUCT = struct.Struct("<IHH16sIHHqqIIIHHffffihhhHfdQH14s")
STATUS_STRUCT = struct.Struct("<IHBB16sIBBBBfIQIh10s")
assert REQ_STRUCT.size == 128 and STATUS_STRUCT.size == 64
MAGIC_REQ = int.from_bytes(b"DSCQ", "little")
MAGIC_STATUS = int.from_bytes(b"DSCS", "little")
FLAG_CUTOUT, FLAG_RAW, FLAG_INJECTION, FLAG_MANUAL, FLAG_RESEND = 1, 2, 4, 8, 16
ACCEPTED, DONE, PARTIAL, FAILED = 1, 2, 3, 4
R_OK, R_TOO_LATE, R_WINDOW_TIMEOUT, R_QUEUE_FULL, R_PLAN_MISMATCH, R_BAD_REQUEST = 0, 1, 2, 3, 4, 5
R_GPU, R_IO, R_UPLOAD, R_SHUTDOWN = 6, 7, 8, 9

#: A cutout row of a coarse DM is valid when EVERY fine DM's image of that row
#: had at least this fraction of its stream inputs (``row_input_frac``).
#: Missing inputs are zero-filled (SPEC §6), so an image missing a few streams
#: is the same image at slightly lower S/N; only a row that lost a large part
#: of its band is blanked. 0.75 keeps a row through four dead chgroups
#: (4 streams each of 64). Until 2026-12-05 a whole DM was marked invalid when
#: ANY input of its window was missing: n01's ~0.05 % datagram loss (one
#: stream, 4-row runs) blanked every n01 cutout. On 261205qtjg the strict
#: per-row rule (every stream of every fine) would still blank 16-91 % of
#: n01's rows; this one blanks none (worst row 62/64 streams).
ROW_VALID_MIN_FRAC = 0.75


@dataclass(frozen=True)
class CutoutRequest:
    flags: int
    event_name: str
    request_id: int
    trigger_class_id: int
    t_peak_ext: int
    t0_ext: int
    n_t: int
    raw_pre_ext: int
    raw_post_ext: int
    width_ext: int
    stamp_half_px: int
    dm_peak_pc_cc: float
    snr_peak: float
    l_rad: float
    m_rad: float
    fine_global_peak: int
    coarse_global_peak: int
    l_pix: int
    m_pix: int
    n_stamp_t: int
    stamp_dm_halfwidth_pc_cc: float
    mjd_peak: float
    plan_id: int
    deadline_s: int

    @property
    def is_manual(self) -> bool:
        return bool(self.flags & FLAG_MANUAL)

    @property
    def key(self) -> tuple:
        return (self.event_name, self.request_id)


def decode_request(buf: bytes) -> CutoutRequest:
    """128-B DSCQ -> :class:`CutoutRequest`; ``ValueError`` on anything else.
    (WS-D's ``coinc/wire.py`` codec replaces this once merged -- same struct.)"""
    if len(buf) != REQ_STRUCT.size:
        raise ValueError(f"size {len(buf)}")
    f = REQ_STRUCT.unpack(buf)
    if f[0] != MAGIC_REQ or f[1] != 1:
        raise ValueError("magic/version")
    return CutoutRequest(
        flags=f[2], event_name=f[3].rstrip(b"\0").decode("ascii", "replace"), request_id=f[4],
        trigger_class_id=f[5], t_peak_ext=f[7], t0_ext=f[8], n_t=f[9], raw_pre_ext=f[10],
        raw_post_ext=f[11], width_ext=f[12], stamp_half_px=f[13], dm_peak_pc_cc=f[14],
        snr_peak=f[15], l_rad=f[16], m_rad=f[17], fine_global_peak=f[18],
        coarse_global_peak=f[19], l_pix=f[20], m_pix=f[21], n_stamp_t=f[22],
        stamp_dm_halfwidth_pc_cc=f[23], mjd_peak=f[24], plan_id=f[25], deadline_s=f[26])


def encode_request(r: CutoutRequest) -> bytes:
    """Test helper (C2 owns the sender)."""
    return REQ_STRUCT.pack(MAGIC_REQ, 1, r.flags, r.event_name.encode()[:16], r.request_id,
                           r.trigger_class_id, 0, r.t_peak_ext, r.t0_ext, r.n_t, r.raw_pre_ext,
                           r.raw_post_ext, r.width_ext, r.stamp_half_px, r.dm_peak_pc_cc,
                           r.snr_peak, r.l_rad, r.m_rad, r.fine_global_peak,
                           r.coarse_global_peak, r.l_pix, r.m_pix, r.n_stamp_t,
                           r.stamp_dm_halfwidth_pc_cc, r.mjd_peak, r.plan_id, r.deadline_s,
                           b"\0" * 14)


def encode_status(req: CutoutRequest, state: int, reason: int, *, sid: int, g: int, n_dm: int,
                  n_ok: int, valid_frac: float = 0.0, cutout_bytes: int = 0,
                  raw_bytes: int = 0, latency_ms: int = 0, upload_rc: int = -1) -> bytes:
    return STATUS_STRUCT.pack(MAGIC_STATUS, 1, state, reason, req.event_name.encode()[:16],
                              req.request_id, sid, g, n_dm, n_ok, float(valid_frac),
                              int(cutout_bytes), int(raw_bytes), int(latency_ms),
                              int(upload_rc), b"\0" * 10)


def validate_request(req: CutoutRequest, *, plan_id: int, t_ext_us: float) -> int:
    """Reason code (R_OK if acceptable)."""
    if int(req.plan_id) != 0 and int(req.plan_id) != int(plan_id):
        return R_PLAN_MISMATCH
    if req.n_t <= 0 or req.n_t > 4096 or req.n_t % 2 or req.t0_ext % 2:
        return R_BAD_REQUEST
    if (req.raw_pre_ext + req.raw_post_ext) * t_ext_us * 1e-6 > 4.0 + 1e-9:
        return R_BAD_REQUEST
    return R_OK


def owner_meta(inp, kernel=None) -> dict:
    """The owner-side gridding of a DM's inputs (gridkern PLAN K1/K6) for the
    cutout / raw-window metadata: ``owner_kernel`` label (``"nearest"`` for
    today's single-cell CSR), ``owner_id`` (``OwnerCsr.owner_id``, else the
    CSR's ``pattern_id``), and the KB support / beta / norm when known (the
    kernel is ``kernel`` -- the service's EFFECTIVE owner kernel -- else
    ``DmInputs.owner_kernel`` / ``OwnerCsr.owner_kernel``; a weighted CSR
    with none of these is labelled ``"weighted"`` and the offline re-imager
    then needs ``--owner-kernel``)."""
    csr = inp.csr
    kern = kernel or getattr(inp, "owner_kernel", None) or getattr(csr, "owner_kernel", None)
    weighted = getattr(csr, "ent_weight", None) is not None
    if kern is not None and hasattr(kern, "label"):
        label = str(kern.label())
    else:
        label = "weighted" if weighted else "nearest"
    out = dict(owner_kernel=label,
               owner_id=str(getattr(csr, "owner_id", None) or getattr(csr, "pattern_id", "")))
    if kern is not None and not getattr(kern, "is_nearest", True):
        bu, bv = kern.betas()
        out.update(owner_wu=float(kern.wu), owner_wv=float(kern.wv), owner_beta_u=float(bu),
                   owner_beta_v=float(bv), owner_norm=str(getattr(kern, "norm", "int") or "int"))
    return out


def fine_axis_for_owner(oplan, plan=None, *, t_ext_native: int) -> Dict[str, np.ndarray]:
    """The cutout's fine axis + D-axis CSR (WS-D ``schema.fine_axis_for_half``
    keys and dtypes) for the coarse DMs the ENGINE owns -- ``oplan.dms`` in
    ascending ``d``, each DM's fines in plan order: the same order
    :class:`CutoutImages` lays out its planes in, so the two can never
    disagree when an engine owns only some of its half's DMs.
    ``fine_dm`` / ``fine_local_idx`` / ``tier`` come from the tiered
    ``plan`` when given (checked against the owner plan), else from the
    DmSpecs (tier A -> 0, B -> 1; local index = position in the DM)."""
    from ..cutout.schema import CutoutError

    specs = sorted(oplan.dms, key=lambda s: s.d)
    fines = np.concatenate([np.asarray(s.fine_global, np.int64) for s in specs]
                           or [np.zeros(0, np.int64)])
    dms = np.array([s.d for s in specs], dtype=np.int64)
    f2c = np.concatenate([np.full(s.n_fdm, s.d, np.int64) for s in specs]
                         or [np.zeros(0, np.int64)])
    t_nat = np.concatenate([np.full(s.n_fdm, s.t_native, np.int64) for s in specs]
                           or [np.zeros(0, np.int64)])
    if np.any(t_nat % int(t_ext_native)):
        raise CutoutError(f"coarse sample {sorted(set(t_nat.tolist()))} not a multiple of "
                          f"the external sample {t_ext_native}")
    if plan is not None:
        if not np.array_equal(np.asarray(plan.fine_to_coarse)[fines], f2c):
            raise CutoutError("owner plan fines are not the tiered plan's fines of their DMs")
        fine_dm = np.asarray(plan.fine_dm)[fines]
        local = np.asarray(plan.fine_local_idx)[fines]
        tier = np.asarray(plan.fine_tier)[fines]
    else:
        fine_dm = np.concatenate([np.asarray(s.fine_dm) for s in specs] or [np.zeros(0)])
        local = np.concatenate([np.arange(s.n_fdm) for s in specs] or [np.zeros(0, np.int64)])
        tier = np.concatenate([np.full(s.n_fdm, 1 if s.tier == "B" else 0) for s in specs]
                              or [np.zeros(0, np.int64)])
    offset = np.zeros(len(specs) + 1, dtype=np.int32)
    offset[1:] = np.cumsum([s.n_fdm for s in specs])
    return {
        "fine_dm_pc_cc": np.asarray(fine_dm).astype(np.float32),
        "fine_global_idx": fines.astype(np.int32),
        "coarse_global_idx": f2c.astype(np.int16),
        "fine_local_idx": np.asarray(local).astype(np.int16),
        "tier": np.asarray(tier).astype(np.uint8),
        "t_step_ext": (t_nat // int(t_ext_native)).astype(np.uint8),
        "coarse_owned": dms.astype(np.int16),
        "fine_offset": offset,
    }


def row_input_frac(valid: np.ndarray, row0: int, shifts: np.ndarray, t_lo: int,
                   t_hi: int) -> np.ndarray:
    """``[t_hi - t_lo, F]`` float32: for tier row ``t`` and fine ``f`` the
    fraction of the ``S`` streams whose input row ``t - shifts[f, s]`` is valid
    (what the image of ``(t, f)`` was summed from; ``valid [S, n]`` covers
    stream rows ``row0 .. row0 + n - 1``, rows outside it count as missing).

    Built from the INVALID ``(stream, row)`` entries only (each spoils the
    images ``t = row + shifts[f, s]`` of every f), as the engine's
    ``_valid_fraction``: datagram loss leaves a few per window."""
    valid = np.asarray(valid, dtype=bool)
    sh = np.asarray(shifts, dtype=np.int64)
    F, S = sh.shape
    T = int(t_hi) - int(t_lo)
    if T <= 0:
        return np.ones((0, F), dtype=np.float32)
    if valid.shape[0] != S:
        raise ValueError(f"valid has {valid.shape[0]} streams, shifts {S}")
    lo, hi = int(t_lo) - int(sh.max()), int(t_hi) - int(sh.min())    # rows any (t, f, s) reads
    win = np.zeros((S, hi - lo), dtype=bool)
    a, b = max(lo, int(row0)), min(hi, int(row0) + valid.shape[1])
    if b > a:
        win[:, a - lo:b - lo] = valid[:, a - int(row0):b - int(row0)]
    bad_s, bad_w = np.nonzero(~win)
    if bad_s.size == 0:
        return np.ones((T, F), dtype=np.float32)
    if bad_s.size > T * S:                                    # mostly missing: gather densely
        src = np.arange(int(t_lo), int(t_hi))[:, None, None] - sh[None, :, :] - lo   # [T, F, S]
        ok = win[np.arange(S)[None, None, :], src]
        return (ok.sum(axis=2) / float(S)).astype(np.float32)
    rel = (lo + bad_w)[:, None] + sh[:, bad_s].T - int(t_lo)   # [n_bad, F] tier row - t_lo
    hit = (rel >= 0) & (rel < T)
    n_bad = np.zeros((T, F), dtype=np.int64)
    np.add.at(n_bad, (rel[hit], np.nonzero(hit)[1]), 1)
    return ((S - n_bad) / float(S)).astype(np.float32)


class CutoutImages:
    """Per-fine image source over EXTERNAL rows ``[t0_ext, t0_ext + n_t)``.

    Each owned DM is re-imaged ONCE (all its fines, tier rows covering the
    window) and kept for the request as float16, with the ``reduce_images``
    reductions at pixel ``pix`` computed alongside (on the GPU in
    production); a tier-B fine's ext rows 2k, 2k+1 reference the SAME tier
    image, so they are bit-identical. (G2 2026-11-09: an LRU of 2 DMs over a
    half's 3 re-imaged each DM ~12 times per request -- cutouts took
    150-190 s against C2's 120 s wait.)

    Row validity is per ROW (:meth:`valid`): ``row_input_frac`` of each DM's
    input window, ``row_valid[e, k]`` = every fine of DM k had at least
    ``min_row_frac`` of its streams at ext row e.
    """

    def __init__(self, engine, *, t0_ext: int, n_t: int,
                 raw: Optional[Dict[int, tuple]] = None, pix: tuple = (-1, -1),
                 batch_rows: int = 32, batch_pause_s: float = 0.0,
                 centre_pix: Optional[tuple] = None, value_uv=None,
                 min_row_frac: float = ROW_VALID_MIN_FRAC) -> None:
        self.eng = engine
        self.t0 = int(t0_ext)
        self.n_t = int(n_t)
        self.raw = raw or {}
        self.min_row_frac = float(min_row_frac)
        # annulus re-centring (gridkern R6): the source is imaged at the centre
        self.centre_pix = None if centre_pix is None else (int(centre_pix[0]),
                                                           int(centre_pix[1]))
        self.value_uv = value_uv
        if self.centre_pix is not None:
            h = engine.cfg.n_grid // 2
            pix = (h, h)
        self.pix = (int(pix[0]), int(pix[1]))
        self.cache: "Dict[int, dict]" = {}
        self.batch_rows = int(batch_rows)
        self.batch_pause_s = float(batch_pause_s)
        self.specs = [s for s in sorted(engine.plan.dms, key=lambda s: s.d)]
        self.offsets = np.concatenate([[0], np.cumsum([s.n_fdm for s in self.specs])])

    def _dm(self, k: int) -> dict:
        spec = self.specs[k]
        if spec.d in self.cache:
            return self.cache[spec.d]
        r = self.eng.plan.ext_factor(spec)
        e_rows = np.arange(self.t0, self.t0 + self.n_t)
        t_rows = e_rows // r
        tlo, thi = int(t_rows[0]), int(t_rows[-1]) + 1
        snap = self.raw.get(spec.d)
        if snap is None:
            # no copy (a TOO_LATE DM, or a direct build): read the window here, as
            # reimage_iter would, so its validity is in hand for the row rule
            s_lo = tlo - spec.max_pos
            raw, valid = self.eng.ring.wait_window(spec.d, s_lo, thi + spec.max_neg - s_lo,
                                                   timeout_s=self.eng.cfg.wait_timeout_s)
            snap = (raw, valid, s_lo)
        kw = dict(raw=snap[0], valid=snap[1], raw_row0=int(snap[2]))
        q = row_input_frac(snap[1], int(snap[2]), spec.shifts, tlo, thi)   # [tier rows, F]
        if self.centre_pix is not None:
            vuv = self.value_uv.get(spec.d) if isinstance(self.value_uv, dict) else self.value_uv
            kw.update(centre_pix=self.centre_pix, value_uv=vuv)
        N = self.eng.cfg.n_grid
        F = spec.n_fdm
        tier_img = np.empty((thi - tlo, F, N, N), dtype=np.float16)
        peak = np.empty((thi - tlo, F), dtype=np.float32)
        ppix = np.empty((thi - tlo, F), dtype=np.int32)
        in_img = 0 <= self.pix[0] < N and 0 <= self.pix[1] < N      # annulus: may be outside
        lc = np.empty((thi - tlo if in_img else 0, F), dtype=np.float32)
        sig = []
        for rows, img, _v, red in self.eng.reimage_iter(
                spec.d, tlo, thi, batch_rows=self.batch_rows, normalise=True,
                reduce_pix=self.pix, **kw):
            a, b = int(rows[0]) - tlo, int(rows[-1]) + 1 - tlo
            tier_img[a:b] = img
            peak[a:b], ppix[a:b] = red[0], red[1]
            if lc.shape[0]:
                lc[a:b] = red[2]
            s, _found = self.eng.sigma_at(spec.d, rows)
            sig.append(s)
            if self.batch_pause_s > 0:                           # let the live search breathe
                time.sleep(self.batch_pause_s)
        idx = t_rows - tlo                                       # ext row -> tier row
        q_ext = q[idx]                                           # [n_t, F]
        ent = dict(img=tier_img, idx=idx, sigma=np.concatenate(sig, axis=0)[idx],
                   peak=peak[idx], pix=ppix[idx], lc=lc[idx] if lc.shape[0] else lc,
                   row_frac=q_ext.min(axis=1),                   # worst fine per ext row
                   fine_frac=q_ext.mean(axis=0) if q_ext.size else np.ones(F, np.float32))
        self.cache[spec.d] = ent
        return ent

    def block_of(self, f: int) -> tuple:
        k = int(np.searchsorted(self.offsets, f, side="right") - 1)
        return k, int(f - self.offsets[k])

    def __call__(self, f: int) -> np.ndarray:
        """``[n_t, N, N]`` float16 Layer-1-normalised images of plane fine ``f``."""
        k, fl = self.block_of(f)
        ent = self._dm(k)
        return ent["img"][ent["idx"], fl]                       # tier-B: duplicated rows

    def reduced(self, f: int) -> tuple:
        """``reduce_images`` of plane fine ``f`` over the window rows:
        ``(peak [n_t], pix [n_t], lc [n_t] or [0])`` -- what
        ``assemble_cutout`` would compute from ``self(f)``, without it."""
        k, fl = self.block_of(f)
        ent = self._dm(k)
        return ent["peak"][:, fl], ent["pix"][:, fl], ent["lc"][:, fl]

    def sigma_applied(self) -> np.ndarray:
        out = np.zeros((self.n_t, int(self.offsets[-1])), dtype=np.float32)
        for k in range(len(self.specs)):
            ent = self._dm(k)
            out[:, self.offsets[k]:self.offsets[k + 1]] = ent["sigma"]
        return out

    def valid(self) -> tuple:
        """``(row_valid [n_t, D] uint8, input_valid_frac [F] float32)``.

        ``row_valid[e, k]`` = 1 when every fine of DM k had at least
        ``min_row_frac`` of its streams at ext row e (and any at all);
        ``input_valid_frac[f]`` = the fraction of fine f's (row, stream)
        inputs present over the window (0 = no input at all)."""
        D = len(self.specs)
        rv = np.ones((self.n_t, D), dtype=np.uint8)
        ivf = np.zeros(int(self.offsets[-1]), dtype=np.float32)
        for k in range(D):
            ent = self._dm(k)
            ivf[self.offsets[k]:self.offsets[k + 1]] = ent["fine_frac"]
            m = ent["row_frac"]
            rv[:, k] = ((m >= self.min_row_frac) & (m > 0.0)).astype(np.uint8)
        return rv, ivf

    def valid_detail(self) -> dict:
        """The row rule and its outcome for the cutout's ``status_json``
        (``products.ROW_VALID_RULE_KEY`` marks a per-row ``row_valid``)."""
        from ..cutout.products import ROW_VALID_RULE_KEY, ROW_VALID_RULE_PER_ROW

        rv, ivf = self.valid()
        return {ROW_VALID_RULE_KEY: ROW_VALID_RULE_PER_ROW,
                "row_valid_min_frac": round(self.min_row_frac, 4),
                "rows_invalid": [int(x) for x in (rv == 0).sum(axis=0)],
                "input_valid_frac_min": round(float(ivf.min()) if ivf.size else 1.0, 6)}


class CutoutProducer:
    """Request -> raw snapshot -> cutout arrays (WS-D schema) -> files."""

    def __init__(self, engine, *, search_node_id: int, gpu_half: int, out_root: Path,
                 plan=None, plan_id: int = 0, code_version: str = "", queue_depth: int = 8,
                 geometry: Optional[dict] = None, clock_mjd=None,
                 batch_pause_s: float = 0.0, value_uv=None, value_map=None,
                 recentre_annulus: bool = True, owner_kernel=None) -> None:
        self.eng = engine
        #: the service's effective owner kernel (``OwnerKernel``) for the
        #: cutout / raw metadata (gridkern K6); None = inferred from the CSR
        self.owner_kernel = owner_kernel
        # exact value positions for annulus re-centring (gridkern R6): given, or
        # from the value map on first use (search2x_ref.value_uv_cells)
        self._value_uv = value_uv
        self._value_map = value_map
        self.recentre_annulus = bool(recentre_annulus)
        self.sid = int(search_node_id)
        self.g = int(gpu_half)
        self.out_root = Path(out_root)
        self.plan = plan
        self.plan_id = int(plan_id)
        self.code_version = code_version
        self.queue_depth = int(queue_depth)
        self.geometry = dict(geometry or dict(n_grid=engine.cfg.n_grid))
        self.clock_mjd = clock_mjd
        self.batch_pause_s = float(batch_pause_s)
        self.uploaders: Optional[tuple] = None
        self.last_latency_ms = 0
        self._q: list = []
        self._seq = itertools.count()
        self._seen: Dict[tuple, int] = {}
        self._lock = threading.Lock()
        self._held: Dict[tuple, CutoutRequest] = {}            # accepted, rows not copied yet
        self._snaps: Dict[tuple, tuple] = {}                   # key -> copy_rows() result
        self.last_capture_ms = 0
        self.counters = dict(requests=0, accepted=0, done=0, partial=0, failed=0,
                             failed_queue_full=0, failed_plan_mismatch=0, failed_bad_request=0,
                             failed_too_late=0, c2_trigger_v1_ignored=0)

    @property
    def t_ext_us(self) -> float:
        return float(self.eng.plan.ext_period_us)

    @property
    def value_uv(self):
        if self._value_uv is None and self._value_map is not None:
            from ..ref.search2x_ref import value_uv_cells
            self._value_uv = value_uv_cells(self._value_map)
        return self._value_uv

    def centre_of(self, req: CutoutRequest) -> Optional[tuple]:
        """The re-centring pixel of an ANNULUS request -- a non-MANUAL request
        whose pixel lies outside the searched box (``recentre.box_lo`` of the
        engine's edge mask: 2 .. N - 3 in production) on either axis (gridkern R6:
        annulus candidates carry such pixels, box candidates never do) -- or
        None (box request: today's cutout). Without exact value positions the
        annulus cutout is built un-centred (logged)."""
        from .recentre import BOX_LO, box_contains, box_lo

        if not self.recentre_annulus or req.is_manual:
            return None
        cfg = self.eng.cfg
        eks = getattr(cfg, "edge_kernel_support", None)
        lo = BOX_LO if eks is None else box_lo(cfg.n_grid, eks)   # the engine's own mask pad
        if box_contains(int(req.l_pix), int(req.m_pix), cfg.n_grid, lo):
            return None
        if self.value_uv is None:
            _LOG.warning("cutout %s: annulus pixel (%d, %d) but no value positions -- "
                         "not re-centred", req.event_name, req.l_pix, req.m_pix)
            return None
        return int(req.l_pix), int(req.m_pix)

    def reimage_meta(self, req: CutoutRequest) -> dict:
        """What re-imaging this request needs beyond the raw codes: the owner
        kernel / owner id (gridkern K6) and an annulus request's re-centring
        pixel with its sky offset (R6) -- in the cutout's ``status_json`` and
        the raw window's ``meta.json``."""
        specs = sorted(self.eng.plan.dms, key=lambda s: s.d)
        out = owner_meta(self.eng.states[specs[0].d].inp, self.owner_kernel) if specs else {}
        c = self.centre_of(req)
        out["centre_pix"] = None if c is None else [int(c[0]), int(c[1])]
        out["req_l_pix"], out["req_m_pix"] = int(req.l_pix), int(req.m_pix)
        l0, m0 = self._centre_offset_rad(c)
        out["l0_rad"], out["m0_rad"] = l0, m0
        return out

    def _centre_offset_rad(self, c: Optional[tuple]) -> tuple:
        """Sky offset of the cutout's centre pixel: today's ``l0/m0``, plus the
        re-centring pixel's offset (row = sky m, col = sky l, as
        ``c1_rows_for_cycle``)."""
        g = self.geometry
        l0, m0 = float(g.get("l0_rad", 0.0)), float(g.get("m0_rad", 0.0))
        if c is None:
            return l0, m0
        h = self.eng.cfg.n_grid // 2
        return (l0 + float(g.get("cell_l_rad", 0.0)) * (int(c[1]) - h),
                m0 + float(g.get("cell_m_rad", 0.0)) * (int(c[0]) - h))

    def offer(self, buf: bytes, *, hold: bool = False) -> Optional[tuple]:
        """Packet in -> ``(request, state, reason)`` to report, or None.
        With ``hold`` an accepted request is queued only by :meth:`capture`
        (the listener copies its rows first)."""
        if len(buf) == 64:
            self.counters["c2_trigger_v1_ignored"] += 1
            return None
        try:
            req = decode_request(buf)
        except ValueError:
            return None
        self.counters["requests"] += 1
        if req.key in self._seen:                                   # duplicate / RESEND
            return req, self._seen[req.key], R_OK
        why = validate_request(req, plan_id=self.plan_id, t_ext_us=self.t_ext_us)
        if why != R_OK:
            self.counters["failed"] += 1
            self.counters["failed_plan_mismatch" if why == R_PLAN_MISMATCH
                          else "failed_bad_request"] += 1
            self._seen[req.key] = FAILED
            return req, FAILED, why
        with self._lock:
            if len(self._q) + len(self._held) >= self.queue_depth:
                self.counters["failed"] += 1
                self.counters["failed_queue_full"] += 1
                self._seen[req.key] = FAILED
                return req, FAILED, R_QUEUE_FULL
            if hold:
                self._held[req.key] = req
            else:
                heapq.heappush(self._q, (1 if req.is_manual else 0, next(self._seq), req))
            self._seen[req.key] = ACCEPTED
        self.counters["accepted"] += 1
        return req, ACCEPTED, R_OK

    def next_request(self) -> Optional[CutoutRequest]:
        with self._lock:
            return heapq.heappop(self._q)[2] if self._q else None

    def capture(self, req: CutoutRequest) -> bool:
        """At ACCEPT: copy the request's rows out of the ring before they
        rotate out (retention 20 s; C2's request arrives ~8 s after the
        burst), then queue it. False if ``req`` was not held (duplicate).
        (G2 2026-11-09: copying only when a request was served let a
        backlog of slow builds lap every later window -- empty cutouts and
        ~9 GB raw windows of invalid rows.)"""
        with self._lock:
            if self._held.pop(req.key, None) is None:
                return False
        t = time.monotonic()
        try:
            got = self.copy_rows(req)
        except Exception:                                       # noqa: BLE001
            got = None                                          # serve() copies (and fails) itself
        self.last_capture_ms = int(1e3 * (time.monotonic() - t))
        with self._lock:
            if got is not None:
                self._snaps[req.key] = got
            heapq.heappush(self._q, (1 if req.is_manual else 0, next(self._seq), req))
        return True

    # ------------------------------------------------------------------
    def _windows(self, req: CutoutRequest, spec) -> tuple:
        """``((s_lo, n) raw window or None, (s_lo, n) cutout window)`` in tier rows."""
        from ..cutout.raw_archive import stream_window

        kw = dict(ext_factor=self.eng.plan.ext_factor(spec), max_pos=spec.max_pos,
                  max_neg=spec.max_neg)
        cut = stream_window(req.t0_ext, 0, req.n_t, **kw)
        raw = (stream_window(req.t_peak_ext, req.raw_pre_ext, req.raw_post_ext, **kw)
               if req.flags & FLAG_RAW else None)
        return raw, cut

    def copy_rows(self, req: CutoutRequest) -> tuple:
        """Per owned DM ``(raw, valid, row0)`` covering the cutout window and,
        with RAW_ARCHIVE, the raw window (``raw_archive.stream_window``) ->
        ``(snaps, too_late, raw_bytes)``. A window not released by
        ``deadline_s``, or whose rows have all rotated out, is TOO_LATE."""
        snaps, too_late, raw_bytes = {}, [], 0
        for spec in self.eng.plan.dms:
            rw, cw = self._windows(req, spec)
            lo, hi = cw[0], cw[0] + cw[1]
            if rw is not None:
                lo, hi = min(lo, rw[0]), max(hi, rw[0] + rw[1])
            try:
                raw, valid = self.eng.ring.wait_window(spec.d, lo, hi - lo,
                                                       timeout_s=float(req.deadline_s))
            except TimeoutError:
                too_late.append(spec.d)
                continue
            if not np.asarray(valid).any():                        # lapped: nothing to keep
                too_late.append(spec.d)
                continue
            snaps[spec.d] = (raw, valid, lo)
            raw_bytes += raw.nbytes
        return snaps, too_late, raw_bytes

    def write_raw(self, req: CutoutRequest, snaps: dict, too_late: list, out_dir: Path) -> int:
        """The raw window of every snapshot DM with WS-D's D4 ``write_raw_slab``,
        then ``write_raw_meta``, then ``mark_raw_ok`` LAST (readers trust only
        RAW_OK dirs). Nothing is written when no DM has rows. Returns bytes."""
        from ..cutout.raw_archive import mark_raw_ok, write_raw_meta, write_raw_slab
        from .codec import as_stream_formats

        if not snaps:
            return 0
        n_bytes = 0
        for spec in self.eng.plan.dms:
            if spec.d not in snaps:
                continue
            raw, valid, row0 = snaps[spec.d]
            s_lo, n = self._windows(req, spec)[0]
            a = s_lo - int(row0)
            codes = np.ascontiguousarray(raw[:, a:a + n], dtype=np.uint8)
            inp = self.eng.states[spec.d].inp
            fm = as_stream_formats(inp.fmt, spec.n_stream)
            extra = dict(n_values=np.array([f.n_values for f in fm.per_stream], np.int32),
                         n_heavy=np.array([getattr(f, "n_heavy", 0) for f in fm.per_stream],
                                          np.int32),
                         bits_main=np.int32(2 * getattr(fm.per_stream[0], "bits", 8)),
                         n_grid=np.int32(self.eng.cfg.n_grid))
            if inp.pattern_id is not None:
                extra["pattern_id"] = np.uint64(int(inp.pattern_id))
            extra.update(owner_meta(inp, self.owner_kernel))    # K6: maps are not pattern-only
            write_raw_slab(out_dir, codes=codes,
                           valid=np.asarray(valid[:, a:a + n]).astype(np.uint8), row0=int(s_lo),
                           t_native=int(spec.t_native), d=int(spec.d), shifts=spec.shifts,
                           fine_global=spec.fine_global, **extra)
            n_bytes += codes.nbytes
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        write_raw_meta(out_dir, req, identity=dict(
            search_node_id=self.sid, gpu_half=self.g, half_index=self.eng.plan.half,
            opoint=self.eng.plan.opoint, plan_id=self.plan_id), too_late=too_late,
            reimage=self.reimage_meta(req))
        mark_raw_ok(out_dir)
        return n_bytes

    def raw_snapshot(self, req: CutoutRequest, out_dir: Optional[Path] = None) -> tuple:
        """:meth:`copy_rows` now, then (``out_dir``, RAW_ARCHIVE) :meth:`write_raw`."""
        snaps, too_late, raw_bytes = self.copy_rows(req)
        if out_dir is not None and req.flags & FLAG_RAW:
            self.write_raw(req, snaps, too_late, out_dir)
        return snaps, too_late, raw_bytes

    def build_arrays(self, req: CutoutRequest, snaps: Optional[dict] = None) -> tuple:
        """``(arrays dict, status)`` via WS-D's ``assemble_cutout``."""
        from ..cutout.schema import assemble_cutout

        from dataclasses import replace as _replace

        t0 = int(req.t0_ext)
        centre = self.centre_of(req)
        src = CutoutImages(self.eng, t0_ext=t0, n_t=int(req.n_t), raw=snaps or {},
                           pix=(int(req.l_pix), int(req.m_pix)), batch_pause_s=self.batch_pause_s,
                           centre_pix=centre, value_uv=self.value_uv if centre else None)
        meta = self.reimage_meta(req)
        geometry = dict(self.geometry)
        req_a = req
        if centre is not None:
            # re-centred: the candidate is the centre pixel, the centre's sky offset l0/m0
            h = self.eng.cfg.n_grid // 2
            req_a = _replace(req, l_pix=h, m_pix=h)
            geometry["l0_rad"], geometry["m0_rad"] = meta["l0_rad"], meta["m0_rad"]
        # the engine's own DMs (not the whole half's: an engine may own a subset)
        axis = fine_axis_for_owner(self.eng.plan, self.plan,
                                   t_ext_native=self.eng.plan.ext_native)
        # per-row validity (a few lost datagrams no longer blank a DM); "partial"
        # = some row of some DM lost more than 1 - ROW_VALID_MIN_FRAC of its band
        rv, ivf = src.valid()
        meta = dict(meta, **src.valid_detail())
        status = "complete" if rv.all() else "partial"
        mjd = self.clock_mjd(t0) if self.clock_mjd is not None else 0.0
        arrays = assemble_cutout(
            axis=axis, images=src, n_t=int(req.n_t), sigma_applied=src.sigma_applied(),
            row_valid=rv, input_valid_frac=ivf, request=req_a, status_detail=meta,
            identity=dict(search_node_id=self.sid, gpu_half=self.g, half_index=self.eng.plan.half,
                          opoint=self.eng.plan.opoint, plan_id=self.plan_id,
                          pattern_id=0, code_version=self.code_version),
            clock=dict(t_ext_us=self.t_ext_us, native_per_ext=self.eng.plan.ext_native,
                       mjd_t0=mjd, mjd_clock="capture_epoch+native" if self.clock_mjd else ""),
            geometry=geometry, status=status,
            kernel_ids=self.eng.bank.kernel_ids(),
            sigma_k=np.stack([self.eng.states[s.d].layer2._s_k.detach().cpu().numpy()
                              for s in sorted(self.eng.plan.dms, key=lambda s: s.d)]))
        return arrays, status

    def serve(self, req: CutoutRequest, *, event_dir: Path) -> tuple:
        """Run one job; returns ``(state, reason, info)``. Rows copied by
        :meth:`capture` are used, else copied now. The cutout is built,
        written and submitted for upload FIRST, then the raw window is
        written and submitted (D4) -- also when the cutout failed, since the
        rows are already in hand. (Until 2026-11-20 the ~1.3 GB raw window
        was written before the build began, and a build that failed or
        stalled left an event -- 261117dbty, S/N 15.4, KEEP -- with neither
        product on h23.) Each phase's time is logged."""
        from ..cutout.schema import write_cutout

        t_start = time.monotonic()
        raw_dir = event_dir / "raw" / f"raw_s{self.sid}_g{self.g}"
        with self._lock:
            got = self._snaps.pop(req.key, None)
        ms = dict(copy=0, build=0, write=0, raw=0)
        try:
            t = time.monotonic()
            snaps, too_late, _n = got if got is not None else self.copy_rows(req)
            ms["copy"] = int(1e3 * (time.monotonic() - t))
        except Exception as e:                                  # noqa: BLE001
            return self._fail(req, e, t_start)
        cut_err: Optional[Exception] = None
        path = None
        status = "partial"
        rows_invalid: list = []
        n_dm_ok, vfrac = 0, 0.0
        try:
            t = time.monotonic()
            arrays, status = self.build_arrays(req, snaps)
            rv = np.asarray(arrays["row_valid"])
            rows_invalid = [int(x) for x in (rv == 0).sum(axis=0)]
            n_dm_ok = int(sum(1 for d, x in zip(arrays["coarse_owned"], rows_invalid)
                              if x == 0 and int(d) not in too_late))
            ivf = np.asarray(arrays["input_valid_frac"], dtype=np.float64)
            vfrac = float(ivf.mean()) if ivf.size else 0.0
            t1 = time.monotonic()
            path, _manifest = write_cutout(event_dir / "cutouts", arrays)
            ms["build"], ms["write"] = int(1e3 * (t1 - t)), int(1e3 * (time.monotonic() - t1))
            del arrays
            if self.uploaders is not None:
                self.uploaders[0].submit(req.event_name, event_dir / "cutouts")
        except Exception as e:                                  # noqa: BLE001
            cut_err = e
        raw_bytes = 0
        if req.flags & FLAG_RAW:
            try:
                t = time.monotonic()
                raw_bytes = self.write_raw(req, snaps, too_late, raw_dir)
                ms["raw"] = int(1e3 * (time.monotonic() - t))
                if raw_bytes and self.uploaders is not None:
                    self.uploaders[1].submit(req.event_name, raw_dir)
            except Exception as e:                              # noqa: BLE001
                _LOG.warning("cutout %s s%dg%d: raw window not written: %r",
                             req.event_name, self.sid, self.g, e)
                raw_bytes = 0
        del snaps
        if cut_err is not None:
            return self._fail(req, cut_err, t_start, raw_bytes=raw_bytes)
        self.last_latency_ms = int(1e3 * (time.monotonic() - t_start))
        state = DONE if (status == "complete" and not too_late) else PARTIAL
        self.counters["done" if state == DONE else "partial"] += 1
        with self._lock:
            self._seen[req.key] = state
        _LOG.info("cutout %s s%dg%d %s in %d ms: copy %d build %d write %d raw %d ms "
                  "(%.2f GB) input %.5f%s%s", req.event_name, self.sid, self.g,
                  "done" if state == DONE else "partial", self.last_latency_ms, ms["copy"],
                  ms["build"], ms["write"], ms["raw"], raw_bytes / 1e9, vfrac,
                  f" rows_invalid={rows_invalid}" if any(rows_invalid) else "",
                  f" too_late={too_late}" if too_late else "")
        return state, (R_TOO_LATE if too_late else R_OK), dict(
            path=str(path), raw_bytes=raw_bytes, too_late=too_late,
            latency_ms=self.last_latency_ms, rows_invalid=rows_invalid, n_dm_ok=n_dm_ok,
            valid_frac=vfrac)

    def _fail(self, req: CutoutRequest, err: Exception, t_start: float, *,
              raw_bytes: int = 0) -> tuple:
        self.counters["failed"] += 1
        with self._lock:
            self._seen[req.key] = FAILED
        _LOG.warning("cutout %s s%dg%d FAILED after %d ms: %r", req.event_name, self.sid,
                     self.g, int(1e3 * (time.monotonic() - t_start)), err)
        return FAILED, R_IO, dict(error=repr(err), raw_bytes=raw_bytes)


def make_uploaders(*, sid: int, g: int, dest_host: str, dest_root: str,
                   raw_bwlimit_kbps: int = 50_000) -> tuple:
    """WS-D D4: two bounded uploaders -- (a) the cutout (``cutouts``, purge
    only this half's ``cutout_s<sid>_g<g>.*``), (b) the raw window
    (``raw/raw_s<sid>_g<g>``, purge ``*``, bandwidth-limited)."""
    from ...coinc.cube_uploader import BoundedCubeUploader

    cut = BoundedCubeUploader(dest_host=dest_host, dest_root=dest_root, dest_subdir="cutouts",
                              purge_pattern=f"cutout_s{sid}_g{g}.*",
                              thread_name=f"cutout-upload-g{g}")
    raw = BoundedCubeUploader(dest_host=dest_host, dest_root=dest_root,
                              dest_subdir=f"raw/raw_s{sid}_g{g}", purge_pattern="*",
                              bandwidth_limit_kbps=int(raw_bwlimit_kbps),
                              thread_name=f"raw-upload-g{g}")
    return cut, raw


class CutoutListener:
    """UDP listener on ``base_port + g`` + status sender to C2 (thin)."""

    def __init__(self, producer: CutoutProducer, *, bind_host: str, base_port: int,
                 c2_host: str, status_port: int = 11501, event_root: Path) -> None:
        self.p = producer
        self.addr = (bind_host, int(base_port) + producer.g)
        self.c2 = (c2_host, int(status_port))
        self.event_root = Path(event_root)
        self._stop = threading.Event()
        self._sock: Optional[socket.socket] = None

    def _send(self, payload: bytes) -> None:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.sendto(payload, self.c2)
        except OSError:
            pass                                            # lossy by design

    def _status(self, req, state, reason, **kw) -> None:
        n = len(self.p.eng.plan.dms)
        n_ok = kw.pop("n_ok", n if state == DONE else 0)
        self._send(encode_status(req, state, reason, sid=self.p.sid, g=self.p.g, n_dm=n,
                                 n_ok=n_ok, **kw))

    def run(self) -> None:
        """Socket thread: validate, ACK, copy the rows (``capture``); a builder
        thread serves the queue, so a slow build never delays a copy."""
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(self.addr)
        self._sock.settimeout(0.2)
        ready = threading.Event()
        builder = threading.Thread(target=self._build_loop, args=(ready,), daemon=True,
                                   name=f"x2-cutout-build-g{self.p.g}")
        builder.start()
        while not self._stop.is_set():
            try:
                buf, _a = self._sock.recvfrom(256)
            except socket.timeout:
                continue
            got = self.p.offer(buf, hold=True)
            if got is None:
                continue
            self._status(got[0], got[1], got[2])
            if got[1] == ACCEPTED and self.p.capture(got[0]):
                ready.set()
        self._sock.close()
        builder.join(timeout=5.0)

    def _build_loop(self, ready: threading.Event) -> None:
        while not self._stop.is_set():
            req = self.p.next_request()
            if req is None:
                ready.wait(0.2)
                ready.clear()
                continue
            state, reason, info = self.p.serve(req, event_dir=self.event_root / req.event_name)
            extra = {}
            if state != FAILED:                 # DMs with every row valid, mean input fraction
                extra = dict(n_ok=int(info.get("n_dm_ok", 0)),
                             valid_frac=float(info.get("valid_frac", 0.0)))
            self._status(req, state, reason, raw_bytes=info.get("raw_bytes", 0),
                         latency_ms=info.get("latency_ms", 0), **extra)

    def stop(self) -> None:
        self._stop.set()
