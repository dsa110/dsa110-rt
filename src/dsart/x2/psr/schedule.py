"""Transit scheduling for pulsar folding (docs/x2/psrfold/CONTRACT.md).

* :func:`plan_transit` -- next meridian transit (HA = 0, OVRO) of a catalogue pulsar,
  its recording window (primary-beam power gain >= ``gain_min`` AND
  ``|l|, |m| <= field_frac * N * cell`` in the C1 frame) and the ``[mjd, l, m]``
  track every ``track_step_s`` via
  :func:`dsart.x2.psr.astrometry.radec_to_c1_lm`. With ``ring`` (x2/fu-psr) the
  window also takes the annulus outside the box: RING samples (the fan-beam tap) where
  the gain is >= ``ring.gain_min`` (0.10: the annulus's own R10 reach) AND the
  per-sample signal ``g * s_ring`` is >= ``ring.gain_rel`` (0.375) of the best
  ``g * s`` the transit reaches (the fold weights samples equally, and a sample raises
  an equal-weight sum's S/N only above half the mean signal; for a Gaussian gain track
  that truncation sits at 0.375 of the peak). One job, one fold: ``segments``
  ``[[mjd_from, mjd_to, "box"|"ring"], ...]`` (box inside the box field, where the box
  response is >= the ring's everywhere but the field corners: KB 1.75 edge 0.81 / 0.84,
  corner 0.69 vs ring 0.70); a transit that never enters the box is a pure ring job
  and is planned only when its expected S/N is >= ``ring.snr_min``. RING WINGS
  (``ring.wings_snr_min``, None = off): a transit through the box whose expected
  (main-window) S/N is >= that also records the ring on both sides out to
  ``ring.gain_min``, below the 0.375 cut -- a mixed job whose ``main_window``
  ``[mjd_from, mjd_to]`` is the window above; psrfold folds the main window exactly as
  a box job and the wings apart (a same-transit measurement of the ring response);
  ``snr_expected`` stays the main window's, ``snr_wings`` is the wings' own;
* :func:`dm_indices` -- ``coarse_d`` / ``fine_global`` from the live tiered DM plan;
* :func:`job_spec` -- the etcd ``/cmd/psrtrack/<job_id>`` JSON;
* :class:`PointingMonitor` -- is the array pointed and still (``/mon/array/dec``,
  ``/mon/ant/<n>``, ``/mon/elcal``)? Jobs are planned only after >= ``stable_min_s``
  of stable pointing, always with the CURRENT stable dec.
"""
from __future__ import annotations

import datetime as _dt
import math
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import expected as _exp
from .catalog import Pulsar

DM_PLAN_PATH = "/home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz"
N_GRID = 256
CELL_RAD = 2.1817e-4
SIDEREAL_DEG_PER_DAY = 360.98564736629
OVRO_LAT_DEG = 37.2339          # DSA-110 site (dish elevation -> dec)
MJD_UNIX0 = 40587.0


def unix_to_mjd(t: float) -> float:
    return MJD_UNIX0 + float(t) / 86400.0


def mjd_to_unix(m: float) -> float:
    return (float(m) - MJD_UNIX0) * 86400.0


def mjd_to_utc(m: float) -> _dt.datetime:
    return _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc) + _dt.timedelta(seconds=mjd_to_unix(m))


def utc_tag(m: float) -> str:
    return mjd_to_utc(m).strftime("%Y%m%dT%H%M%S")


def utc_iso(m: float) -> str:
    return mjd_to_utc(m).strftime("%Y-%m-%dT%H:%M:%S")


# ----------------------------------------------------------------------------- astrometry
def _radec_to_c1_lm(ra_deg, dec_deg, mjd, pointing_dec_deg, **kw):
    from .astrometry import radec_to_c1_lm
    return radec_to_c1_lm(ra_deg, dec_deg, mjd, pointing_dec_deg, **kw)


def _hour_angle_deg(ra_deg, dec_deg, mjd):
    from .astrometry import hour_angle_deg
    return hour_angle_deg(ra_deg, dec_deg, mjd)


# ----------------------------------------------------------------------------- DM plan
_PLAN_CACHE: Dict[str, Any] = {}


def load_plan(path: str = DM_PLAN_PATH):
    if path not in _PLAN_CACHE:
        from dsart.x2.plan import TieredDmPlan
        _PLAN_CACHE[path] = TieredDmPlan.from_npz(path)
    return _PLAN_CACHE[path]


def dm_indices(dm: float, fine_dm: np.ndarray, fine_to_coarse: np.ndarray) -> Tuple[int, int, bool]:
    """``(coarse_d, fine_global, low_dm)``: the fine DM nearest ``max(dm, fine_dm.min())``."""
    fine_dm = np.asarray(fine_dm, dtype=np.float64)
    dmin = float(fine_dm.min())
    target = max(float(dm), dmin)
    f = int(np.argmin(np.abs(fine_dm - target)))
    return int(fine_to_coarse[f]), f, bool(float(dm) < dmin)


# ----------------------------------------------------------------------------- transits
@dataclass
class TransitPlan:
    psr: Pulsar
    dec_pointing: float
    mjd_transit: float
    mjd_start: float
    mjd_stop: float
    track: List[List[float]]          # [[mjd, l_rad, m_rad], ...]
    gain: List[float]                 # power gain per track point
    coarse_d: int
    fine_global: int
    fine_dm: float
    low_dm: bool
    snr_expected: float
    gain_peak: float
    min_sep_deg: float
    #: "box" | "ring" | "mixed" (x2/fu-psr); ring / mixed jobs post as schema 2
    kind: str = "box"
    #: ``[[mjd_from, mjd_to, "box"|"ring"], ...]`` covering the window (one box segment
    #: for a box job)
    segments: List[list] = field(default_factory=list)
    #: expected S/N per source (box / ring segments); total = quadrature sum
    snr_by_src: Dict[str, float] = field(default_factory=dict)
    #: effective (model) width used for snr_expected, and the old W50-only number
    w_model_ms: Optional[float] = None
    snr_expected_w50: Optional[float] = None
    #: ring wings (module doc): the main (box) window inside ``[mjd_start, mjd_stop]``,
    #: and the wings' own expected S/N (None = no wings)
    main_window: Optional[List[float]] = None
    snr_wings: Optional[float] = None

    @property
    def job_tag(self) -> str:
        return f"{self.psr.jname}_{utc_tag(self.mjd_start)}"

    @property
    def duration_s(self) -> float:
        return (self.mjd_stop - self.mjd_start) * 86400.0


def next_transit_mjd(ra_deg: float, dec_deg: float, now_mjd: float, *,
                     include_current_s: float = 1800.0) -> float:
    """MJD of the meridian transit (apparent HA = 0) that is either in progress
    (within ``include_current_s`` after transit) or next."""
    ha = float(_hour_angle_deg(ra_deg, dec_deg, now_mjd))          # deg, + = past transit
    t = now_mjd - ha / SIDEREAL_DEG_PER_DAY
    if (now_mjd - t) * 86400.0 > include_current_s:
        t += 360.0 / SIDEREAL_DEG_PER_DAY
    for _ in range(3):                                             # Newton on HA(t) = 0
        ha = float(_hour_angle_deg(ra_deg, dec_deg, t))
        ha = (ha + 180.0) % 360.0 - 180.0
        t -= ha / SIDEREAL_DEG_PER_DAY
        if abs(ha) < 1e-6:
            break
    return t


def _contiguous_run(mask: np.ndarray, centre: int) -> Optional[Tuple[int, int]]:
    if not mask[centre]:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return None
        centre = int(idx[np.argmin(np.abs(idx - centre))])
    i0 = centre
    while i0 > 0 and mask[i0 - 1]:
        i0 -= 1
    i1 = centre
    while i1 < len(mask) - 1 and mask[i1 + 1]:
        i1 += 1
    return i0, i1


#: ring planning defaults (psrfold.yaml ``schedule.ring``; module doc)
RING_DEFAULTS: Dict[str, Any] = {"enabled": False, "gain_min": 0.10, "gain_rel": 0.375,
                                 "min_seg_s": 30.0,
                                 "snr_min": 5.0, "wings_snr_min": None}


def _ring_cfg(ring: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if not ring:
        return None
    rc = dict(RING_DEFAULTS)
    rc.update({k: v for k, v in dict(ring).items() if v is not None})
    return rc if rc.get("enabled", True) else None


def _segments_from_grid(grid: np.ndarray, src: Sequence[str], edge: np.ndarray,
                        t0: float, t1: float) -> List[list]:
    """``[[mjd_from, mjd_to, src], ...]`` over ``[t0, t1]`` from per-grid-point sources;
    a source change between two points is placed where ``edge`` (``max(|l|, |m|) - lim``,
    < 0 inside the box) crosses zero (linear in time)."""
    cuts: List[Tuple[float, str]] = [(float(grid[0]), src[0])]
    for i in range(len(src) - 1):
        if src[i + 1] != src[i]:
            e0, e1 = float(edge[i]), float(edge[i + 1])
            f = e0 / (e0 - e1) if e0 != e1 else 0.5
            f = min(1.0, max(0.0, f))
            cuts.append((float(grid[i] + f * (grid[i + 1] - grid[i])), src[i + 1]))
    out: List[list] = []
    for j, (a, s) in enumerate(cuts):
        b = cuts[j + 1][0] if j + 1 < len(cuts) else float("inf")
        a, b = max(a, t0), min(b, t1)
        if j == 0:
            a = t0
        if j + 1 == len(cuts):
            b = t1
        if b > a:
            if out and out[-1][2] == s:
                out[-1][1] = float(b)
            else:
                out.append([float(a), float(b), s])
    return out


def kind_of(segments: Sequence[Sequence[Any]]) -> str:
    srcs = {str(s[2]) for s in segments} or {"box"}
    return "box" if srcs == {"box"} else "ring" if srcs == {"ring"} else "mixed"


def clip_segments(segments: Optional[Sequence[Sequence[Any]]],
                  ranges: Sequence[Sequence[Optional[float]]]) -> List[list]:
    """``segments`` ``[[mjd_from, mjd_to, src], ...]`` intersected with ``ranges``
    ``[[from, to], ...]`` (a None bound is open), in time order."""
    out: List[list] = []
    for a, b, src in segments or []:
        for lo, hi in ranges:
            a2 = max(float(a), -math.inf if lo is None else float(lo))
            b2 = min(float(b), math.inf if hi is None else float(hi))
            if b2 > a2:
                out.append([a2, b2, str(src)])
    out.sort(key=lambda s: s[0])
    return out


def src_per_time(segments: Sequence[Sequence[Any]], t: np.ndarray) -> np.ndarray:
    """Source label per time (nearest segment outside them; "box" without segments)."""
    t = np.asarray(t, np.float64)
    if not segments:
        return np.full(t.shape, "box", dtype=object)
    starts = np.array([float(s[0]) for s in segments])
    i = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(segments) - 1)
    return np.array([str(segments[k][2]) for k in i], dtype=object)


def width_inputs(psr: Pulsar, plan, coarse_d: int) -> Dict[str, Any]:
    """The tap / fold numbers :func:`expected.width_model_ms` needs at scheduling time
    (tap sample of the coarse DM's tier, the fold's nbin, the coarse DM)."""
    from .fold import nbin_for
    tn = getattr(plan, "coarse_t_native", None)
    tsamp = (float(tn[coarse_d]) if tn is not None else 16.0) * _exp.NATIVE_S
    cdm = getattr(plan, "coarse_dm", None)
    dm_c = float(cdm[coarse_d]) if cdm is not None else None
    return dict(tsamp_s=tsamp, nbin=nbin_for(float(psr.p0_s), tsamp), dm=float(psr.dm),
                dm_coarse=dm_c)


def plan_transit(psr: Pulsar, dec_pointing: float, now_mjd: float, *,
                 plan=None, gain_min: float = 0.25, field_frac: float = 0.48,
                 n_grid: int = N_GRID, cell_rad: float = CELL_RAD,
                 track_step_s: float = 10.0, search_half_s: float = 2400.0,
                 sefd_jy: float = _exp.SEFD_ARRAY_JY, min_window_s: float = 60.0,
                 clip_start_mjd: Optional[float] = None,
                 transit_mjd: Optional[float] = None, owner_kernel: Optional[str] = None,
                 opoint: Optional[str] = None,
                 response_dir: Optional[str] = None,
                 ring: Optional[Mapping[str, Any]] = None) -> Optional[TransitPlan]:
    """Window + track of the next (or in-progress) transit, or None if it never
    enters the field at this pointing. ``clip_start_mjd`` moves the start later
    (e.g. to now, or to the start of stable pointing). ``owner_kernel`` / ``opoint``:
    the active gridding for the expected S/N's exact response map (gridkern K8;
    None = production gridded nearest). ``ring``: ring planning (module doc;
    :data:`RING_DEFAULTS`), None / disabled = box windows only, exactly as before
    x2/fu-psr."""
    rc = _ring_cfg(ring)
    t_tr = transit_mjd if transit_mjd is not None else next_transit_mjd(
        psr.ra_deg, psr.dec_deg, now_mjd)
    step = float(track_step_s) / 86400.0
    k = int(math.ceil(search_half_s / track_step_s))
    grid = t_tr + np.arange(-k, k + 1) * step
    l, m = _radec_to_c1_lm(psr.ra_deg, psr.dec_deg, grid, dec_pointing)
    ls, ms = _radec_to_c1_lm(psr.ra_deg, psr.dec_deg, grid, dec_pointing,
                             instrument=False, correct=False)
    g = _exp.gain_from_lm(ls, ms)
    lim = float(field_frac) * int(n_grid) * float(cell_rad)
    edge = np.maximum(np.abs(l), np.abs(m)) - lim
    inbox = edge <= 0
    mask = (g >= gain_min) & inbox
    if rc is not None:
        s_box, _ = _exp.response_taper(np.asarray(l), np.asarray(m), owner_kernel=owner_kernel,
                                       opoint=opoint, n_grid=n_grid, cell_rad=cell_rad,
                                       directory=response_dir)
        s_ring, _ = _exp.ring_taper(np.asarray(l), np.asarray(m), cell_rad=cell_rad,
                                    directory=response_dir)
        sig = g * np.where(inbox, s_box, s_ring)
        reach = (~inbox) & (g >= float(rc["gain_min"]))
        cand = mask | reach
        if cand.any():
            pk = float(sig[cand].max())
            mask = mask | (reach & (sig >= float(rc["gain_rel"]) * pk))
    run = _contiguous_run(mask, k)
    if run is None:
        return None
    i0, i1 = run
    t0, t1 = float(grid[i0]), float(grid[i1])
    if clip_start_mjd is not None and clip_start_mjd > t0:
        t0 = float(clip_start_mjd)
    if (t1 - t0) * 86400.0 < min_window_s:
        return None
    src_grid = ["box" if inbox[i] else "ring" for i in range(i0, i1 + 1)]
    segments = _segments_from_grid(grid[i0:i1 + 1], src_grid, edge[i0:i1 + 1], t0, t1)
    if rc is not None:
        # a ring stub at either end of a box window (one grid step past the box edge) is
        # not worth a source switch: trim it
        min_seg = float(rc.get("min_seg_s", 30.0)) / 86400.0
        while len(segments) > 1 and segments[0][2] == "ring" \
                and segments[0][1] - segments[0][0] < min_seg:
            segments.pop(0)
        while len(segments) > 1 and segments[-1][2] == "ring" \
                and segments[-1][1] - segments[-1][0] < min_seg:
            segments.pop()
        t0, t1 = float(segments[0][0]), float(segments[-1][1])
        if (t1 - t0) * 86400.0 < min_window_s:
            return None
    kind = kind_of(segments)

    def _along(ta: float, tb: float, segs: Sequence[Sequence[Any]]):
        """Track every <= track_step_s covering [ta, tb] (endpoints included): times,
        image l / m, sky gain, (gain, dt) for the radiometer, sources, response -- the
        gain from the true sky offset, the exact response at the image position the tap
        uses: the box map (gridkern K8) in box segments, the ring map in ring segments."""
        n = max(2, int(math.ceil((tb - ta) / step)) + 1)
        tt_ = np.linspace(ta, tb, n)
        tl_, tm_ = _radec_to_c1_lm(psr.ra_deg, psr.dec_deg, tt_, dec_pointing)
        tls_, tms_ = _radec_to_c1_lm(psr.ra_deg, psr.dec_deg, tt_, dec_pointing,
                                     instrument=False, correct=False)
        gg_, dt_ = _exp.track_gain_dt(np.column_stack([tt_, tls_, tms_]))
        srcs_ = src_per_time(segs, tt_)
        resp_, _k = _exp.segment_response(np.asarray(tl_), np.asarray(tm_), srcs_,
                                          owner_kernel=owner_kernel, opoint=opoint,
                                          n_grid=n_grid, cell_rad=cell_rad,
                                          directory=response_dir)
        track_ = [[float(a), float(b), float(c)] for a, b, c in zip(tt_, tl_, tm_)]
        return tt_, track_, _exp.gain_from_lm(tls_, tms_), gg_, dt_, srcs_, resp_

    _tt, track, tg, gg, dt, srcs, resp = _along(t0, t1, segments)
    if plan is None:
        plan = load_plan()
    cd, fg, low = dm_indices(psr.dm, plan.fine_dm, plan.fine_to_coarse)
    w_model = _exp.width_model_ms(psr.w50_ms, psr.p0_s, **width_inputs(psr, plan, cd))
    kw = dict(s1400_mjy=psr.s1400_mjy, p0_s=psr.p0_s, dt_s=dt, sefd_jy=sefd_jy)
    snr = _exp.expected_snr(w50_ms=w_model, gain=gg * resp, **kw)
    snr_w50 = _exp.expected_snr(w50_ms=psr.w50_ms, gain=gg * resp, **kw)
    by_src = {s: float(_exp.expected_snr(w50_ms=w_model, gain=np.where(srcs == s, gg * resp, 0.0),
                                         **kw))
              for s in sorted(set(srcs.tolist()))}
    if kind == "ring" and rc is not None and snr < float(rc["snr_min"]):
        return None
    # ring wings (module doc): a bright transit through the box also records the ring on
    # both sides out to ring.gain_min; the main window and its expected S/N are unchanged
    main_window: Optional[List[float]] = None
    snr_wings: Optional[float] = None
    wmin = rc.get("wings_snr_min") if rc is not None else None
    if wmin is not None and kind != "ring" and snr >= float(wmin):
        ext = _contiguous_run(mask | ((~inbox) & (g >= float(rc["gain_min"]))), k)
        if ext is not None:
            w0, w1 = float(grid[ext[0]]), float(grid[ext[1]])
            if clip_start_mjd is not None and clip_start_mjd > w0:
                w0 = float(clip_start_mjd)
            min_seg = float(rc.get("min_seg_s", 30.0)) / 86400.0
            full: List[list] = [[w0, t0, "ring"]] if t0 - w0 >= min_seg else []
            for s_ in [list(x) for x in segments] + ([[t1, w1, "ring"]] if w1 - t1 >= min_seg
                                                     else []):
                if full and full[-1][2] == s_[2]:
                    full[-1][1] = float(s_[1])
                else:
                    full.append([float(s_[0]), float(s_[1]), str(s_[2])])
            if full[0][0] < t0 or full[-1][1] > t1:
                tt2, track, tg, gg2, dt2, _s2, resp2 = _along(full[0][0], full[-1][1], full)
                wing = (tt2 < t0) | (tt2 > t1)
                snr_wings = float(_exp.expected_snr(w50_ms=w_model,
                                                    gain=np.where(wing, gg2 * resp2, 0.0),
                                                    **dict(kw, dt_s=dt2)))
                main_window = [float(t0), float(t1)]
                segments = full
                kind = kind_of(segments)
                t0, t1 = float(full[0][0]), float(full[-1][1])
    sep = float(np.degrees(np.arcsin(np.min(np.sqrt(ls ** 2 + ms ** 2)))))
    return TransitPlan(psr=psr, dec_pointing=float(dec_pointing), mjd_transit=float(t_tr),
                       mjd_start=t0, mjd_stop=t1, track=track, gain=[float(x) for x in tg],
                       coarse_d=cd, fine_global=fg, fine_dm=float(plan.fine_dm[fg]),
                       low_dm=low, snr_expected=float(snr), gain_peak=float(np.max(g[i0:i1 + 1])),
                       min_sep_deg=sep, kind=kind, segments=segments, snr_by_src=by_src,
                       w_model_ms=float(w_model), snr_expected_w50=float(snr_w50),
                       main_window=main_window, snr_wings=snr_wings)


def upcoming(psrs: Iterable[Pulsar], dec_pointing: float, now_mjd: float, *,
             lookahead_s: float = 4 * 3600.0, **kw) -> List[TransitPlan]:
    """Transits whose window ends after now and whose transit is within the lookahead,
    sorted by start."""
    out: List[TransitPlan] = []
    for p in psrs:
        tp = plan_transit(p, dec_pointing, now_mjd, **kw)
        if tp is None:
            continue
        if tp.mjd_stop <= now_mjd or (tp.mjd_transit - now_mjd) * 86400.0 > lookahead_s:
            continue
        out.append(tp)
    out.sort(key=lambda t: t.mjd_start)
    return out


def job_spec(tp: TransitPlan, job_id: str, *, created_unix: Optional[float] = None) -> dict:
    """The etcd ``/cmd/psrtrack/<job_id>`` JSON (CONTRACT.md "Job spec"). A box job is
    schema 1, byte-compatible with every tap; a ring / mixed job is schema 2 with
    ``kind`` and ``segments`` (taps before x2/fu-psr skip it as a bad job)."""
    spec = {
        "schema": 1,
        "job_id": job_id,
        "psr": tp.psr.jname,
        "dm": float(tp.psr.dm),
        "coarse_d": int(tp.coarse_d),
        "fine_global": int(tp.fine_global),
        "priority": round(float(tp.snr_expected), 3),
        "mjd_start": float(tp.mjd_start),
        "mjd_stop": float(tp.mjd_stop),
        "track": [[float(a), float(b), float(c)] for a, b, c in tp.track],
        "created_unix": float(time.time() if created_unix is None else created_unix),
        # extras (ignored by the tap; carried into beam.json)
        "psr_name": tp.psr.name,
        "p0": float(tp.psr.p0_s),
        "mjd_transit": float(tp.mjd_transit),
        "dec_pointing": float(tp.dec_pointing),
    }
    if tp.kind != "box":
        spec["schema"] = 2
        spec["kind"] = str(tp.kind)
        spec["segments"] = [[float(a), float(b), str(c)] for a, b, c in tp.segments]
    if tp.main_window is not None:                 # ring wings: extras the tap ignores
        spec["main_window"] = [float(tp.main_window[0]), float(tp.main_window[1])]
        spec["snr_expected_wings"] = round(float(tp.snr_wings or 0.0), 3)
    return spec


def validate_job_spec(spec: Mapping[str, Any]) -> None:
    """Raise ValueError if ``spec`` violates the contract schema."""
    need = {"schema": int, "job_id": str, "psr": str, "dm": float, "coarse_d": int,
            "fine_global": int, "priority": float, "mjd_start": float, "mjd_stop": float,
            "track": list, "created_unix": float}
    for k, ty in need.items():
        if k not in spec:
            raise ValueError(f"missing {k}")
        v = spec[k]
        if ty is float and not isinstance(v, (int, float)):
            raise ValueError(f"{k} not a number")
        if ty is int and (not isinstance(v, int) or isinstance(v, bool)):
            raise ValueError(f"{k} not an int")
        if ty in (str, list) and not isinstance(v, ty):
            raise ValueError(f"{k} not a {ty.__name__}")
    if spec["schema"] not in (1, 2):
        raise ValueError("schema not 1 or 2")
    if spec["schema"] == 2 or "segments" in spec or "kind" in spec:
        # exactly what the tap will parse (dsart.x2.psr.jobs; numpy only)
        from .jobs import TrackJob
        job = TrackJob.from_dict(dict(spec))
        if job.seg_mjd is not None:
            if job.seg_mjd[0, 0] > spec["mjd_start"] + 1e-9 \
                    or job.seg_mjd[-1, 1] < spec["mjd_stop"] - 1e-9:
                raise ValueError("segments do not cover the window")
            if np.any(job.seg_mjd[1:, 0] > job.seg_mjd[:-1, 1] + 1e-9):
                raise ValueError("gap between segments")
    if not spec["mjd_stop"] > spec["mjd_start"]:
        raise ValueError("mjd_stop <= mjd_start")
    tr = np.asarray(spec["track"], dtype=np.float64)
    if tr.ndim != 2 or tr.shape[1] != 3 or tr.shape[0] < 2:
        raise ValueError("track must be [[mjd, l, m], ...] with >= 2 points")
    if np.any(np.diff(tr[:, 0]) <= 0):
        raise ValueError("track mjd not increasing")
    if np.max(np.diff(tr[:, 0])) * 86400.0 > 10.0 + 1e-3:
        raise ValueError("track step > 10 s")
    if tr[0, 0] > spec["mjd_start"] + 1e-9 or tr[-1, 0] < spec["mjd_stop"] - 1e-9:
        raise ValueError("track does not cover the window")


# ----------------------------------------------------------------------------- pointing
@dataclass
class PointingCheck:
    ok: bool                     # instantaneous check passed
    known: bool                  # False: etcd unreadable (no decision)
    dec_deg: Optional[float]     # /mon/array/dec dec_deg
    dec_el_deg: Optional[float]  # median dish dec
    n_fresh: int = 0
    reasons: List[str] = field(default_factory=list)
    settled_unix: Optional[float] = None   # earliest time pointing can count as stable from


def dec_from_el(el_deg: float, lat_deg: float = OVRO_LAT_DEG) -> float:
    """DSA elevations are from the SOUTH horizon: dec = el + lat - 90."""
    return float(el_deg) + float(lat_deg) - 90.0


def evaluate_pointing(array_dec: Optional[Mapping[str, Any]], ants: Sequence[Mapping[str, Any]],
                      elcal: Optional[Mapping[str, Any]], now_unix: float, *,
                      fresh_s: float = 120.0, max_el_err_deg: float = 0.2,
                      max_moving_frac: float = 0.10, max_dec_disagree_deg: float = 0.1,
                      min_fresh: int = 10, slew_settle_s: float = 600.0,
                      lat_deg: float = OVRO_LAT_DEG) -> PointingCheck:
    """One instantaneous pointing check (pure; see module doc)."""
    reasons: List[str] = []
    if not array_dec or "dec_deg" not in array_dec:
        return PointingCheck(ok=False, known=array_dec is not None, dec_deg=None, dec_el_deg=None,
                             reasons=["no /mon/array/dec"])
    dec = float(array_dec["dec_deg"])
    now_mjd = unix_to_mjd(now_unix)
    fresh = []
    for a in ants:
        try:
            if abs(now_mjd - float(a.get("time", 0.0))) * 86400.0 <= fresh_s \
                    and a.get("ant_el") is not None and a.get("ant_cmd_el") is not None:
                fresh.append(a)
        except (TypeError, ValueError):
            continue
    if len(fresh) < min_fresh:
        reasons.append(f"only {len(fresh)} antennas with fresh data")
        return PointingCheck(ok=False, known=True, dec_deg=dec, dec_el_deg=None,
                             n_fresh=len(fresh), reasons=reasons)
    err = statistics.median(abs(float(a["ant_el"]) - float(a["ant_cmd_el"])) for a in fresh)
    moving = sum(1 for a in fresh if int(a.get("drv_act", 0) or 0) != 0) / len(fresh)
    dec_el = statistics.median(dec_from_el(float(a["ant_el"]), lat_deg) for a in fresh)
    if err >= max_el_err_deg:
        reasons.append(f"median |el - cmd_el| {err:.3f} deg")
    if moving >= max_moving_frac:
        reasons.append(f"{100 * moving:.0f}% of dishes driving")
    if abs(dec_el - dec) >= max_dec_disagree_deg:
        reasons.append(f"dish dec {dec_el:.3f} != array dec {dec:.3f}")
    settled = None
    try:
        settled = mjd_to_unix(float(array_dec.get("time"))) + slew_settle_s
    except (TypeError, ValueError):
        settled = None
    if elcal:
        st = str(elcal.get("state", "idle")).lower()
        if st not in ("idle", "done"):
            reasons.append(f"elcal {st}")
        last = elcal.get("last") or {}
        fin = last.get("finished_unix") if isinstance(last, Mapping) else None
        if fin:
            settled = max(settled or 0.0, float(fin))
    return PointingCheck(ok=not reasons, known=True, dec_deg=dec, dec_el_deg=float(dec_el),
                         n_fresh=len(fresh), reasons=reasons, settled_unix=settled)


class PointingMonitor:
    """Tracks how long the pointing has been stable at one dec.

    ``update(check, now)`` -> the stable dec (float) once the check has passed
    continuously at the same dec (within ``same_dec_deg``) for ``stable_min_s``,
    else None. A restart does not cost ``stable_min_s`` when the array dec was set
    long ago (``check.settled_unix``). ``unstable_for(now)`` = seconds since the
    last passing check (0 while stable): the service cancels jobs when it exceeds
    a grace (one failed etcd read is not a slew).
    """

    def __init__(self, *, stable_min_s: float = 120.0, same_dec_deg: float = 0.05) -> None:
        self.stable_min_s = float(stable_min_s)
        self.same_dec_deg = float(same_dec_deg)
        self.since: Optional[float] = None
        self.dec: Optional[float] = None
        self.last_ok: Optional[float] = None
        self.first_bad: Optional[float] = None
        self.last_check: Optional[PointingCheck] = None

    def update(self, check: PointingCheck, now: float) -> Optional[float]:
        first = self.last_check is None
        self.last_check = check
        if not check.known:                       # unreadable: hold state, decide nothing
            return self.stable_dec(now)
        if not check.ok or check.dec_deg is None:
            self.since, self.dec = None, None
            if self.first_bad is None:
                self.first_bad = now
            return None
        self.first_bad = None
        self.last_ok = now
        if self.dec is None or abs(check.dec_deg - self.dec) > self.same_dec_deg:
            self.dec = float(check.dec_deg)
            self.since = now
            # very first check of this process (restart): trust a pointing that was set
            # (+ slew settle time) long ago instead of waiting stable_min_s again
            if first and check.settled_unix is not None and check.settled_unix < now:
                self.since = float(check.settled_unix)
        return self.stable_dec(now)

    def stable_dec(self, now: float) -> Optional[float]:
        if self.since is None or self.dec is None:
            return None
        return self.dec if (now - self.since) >= self.stable_min_s else None

    def unstable_for(self, now: float) -> float:
        return 0.0 if self.first_bad is None else float(now - self.first_bad)
