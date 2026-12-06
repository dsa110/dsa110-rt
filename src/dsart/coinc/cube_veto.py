"""Cube-morphology veto for C3 (productionised from the 2026-06-18
B1933/false-positive analysis).

Given a completed candidate directory (the dumped cubes + the C1-window
CSV C2 already wrote), decide whether the event is a high-confidence
false positive that C3 may conservatively reject, or whether it should be
kept (the default for anything ambiguous, and ALWAYS for injections).

The rules + thresholds are exactly the injection-safe scheme validated in
``reports/b1933_fp_analysis_20260618/REPORT.md`` §4:

  R1  image incoherence — apex image pixel > 40 px from the C1 (l, m)
  R2  time incoherence  — cube time-apex > 30 samples from the LC peak
  R3  DM incoherence    — cube DM-apex > 8 fine-DM trials from the trigger
  R4  no peak           — time prominence < 4σ AND image prominence < 4σ
  R5  DM-edge rail      — apex rails to a DM-trial edge AND > 4 trials off
  R10 cube doesn't confirm — global apex (over ALL cubes) lands in a
                             different cube than the trigger AND the
                             trigger feature is weak (tz_trig < 10)

Validated outcome: 74/89 true FPs removed, **0** injections and **0**
B1933 pulses lost. Injections are ALWAYS exempt (forced KEEP) — see
:func:`decide`.

Design: the rule logic (:func:`decide`) is pure over a :class:`CubeMetrics`
struct so it is trivially unit-testable; the file I/O that builds the
metrics lives in :func:`compute_metrics` / :func:`compute_metrics_from_grids`.
"""

from __future__ import annotations

import ast
import glob
import os
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

__all__ = [
    "CubeVetoThresholds",
    "CubeMetrics",
    "VetoDecision",
    "decide",
    "compute_metrics",
    "compute_metrics_from_grids",
    "event_is_injection",
]


# ---------------------------------------------------------------------------
# Thresholds (report §4 — injection-safe scheme)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CubeVetoThresholds:
    r1_img_off_px: float = 40.0        # >0.5° at 45" pixels
    r2_t_shift_samples: int = 30       # >31 ms at the search cadence
    #: x2: R2 in ms (e.g. 31.5). Used only for cutout events (metrics carry
    #: ``t_ext_us``); None keeps the samples rule everywhere (1x).
    r2_t_shift_ms: Optional[float] = None
    r3_dm_shift_trials: int = 8
    r4_time_prom_sigma: float = 4.0
    r4_image_prom_sigma: float = 4.0
    r5_dm_shift_trials: int = 4        # edge rail AND > this many trials off
    # R10: the cube must actually show the trigger. Calibrated 2026-08-07
    # against 47 injections (the only ground truth for a burst of known
    # strength) and 72 sky KEEPs:
    #
    #     injections  min 10.3   median 30.4
    #     sky KEEPs   max 14.6   median  4.5
    #     REJECTs     max  9.6   median  3.9
    #
    # tz_trig tracks the detector SNR closely (r=0.978, ratio 1.15-1.88),
    # which is what sets the floor: at the pessimistic 1.15 ratio a
    # threshold of 10 corresponds to a detector SNR of 8.7 -- ABOVE the
    # ~8 sigma trigger floor -- so 10 could cut genuine faint bursts. 8.0
    # keeps 0/47 injections out while still removing 88% of sky KEEPs,
    # and even a burst at the 8 sigma floor with the worst-case ratio
    # lands at tz=9.2 and survives.
    #
    # Caveat for whoever retunes this: the faintest injection is detector
    # SNR 11.4, so injections do NOT probe the 8-11 sigma band. The
    # threshold is set from the tz/SNR ratio, not measured there.
    r10_tz_trig_sigma: float = 8.0     # cube must confirm at >= this
    #: 2026-12-04 (user): R10 OFF on 2x. tz_trig is the robust z of the
    #: per-sample (width-1) image MAXIMUM, so a burst of width w shows
    #: ~S/sqrt(w) per sample against a ~4 sigma max-of-noise floor: the
    #: 8-sigma cut means detector S/N ~3 at w1 but ~21 at w32 -- a
    #: threshold that rises with width. The matched version (boxcarred
    #: trigger-pixel z, R12's ``core``) is ~0.85-1.0 x S/N for sky R10
    #: rejects and injections alike, so it cannot replace it. Disabled,
    #: R10 still leaves a "would fire" note.
    r10_enabled: bool = True

    # R11 non-Gaussian-noise veto. Thresholds sit an order of magnitude
    # above the clean-half population (0.00 +/- 0.03 and ~5e-4) and well
    # below the contaminated one (0.13-0.29, 0.009-0.024); see
    # `cube_noise_character`.
    #
    # DEFAULT OFF, deliberately. The metrics are always computed and
    # recorded, but R11 does not reject until it has been calibrated on
    # a real sample. On the only broad-candidate-in-a-streaky-half case
    # available when this was written (260802ohco: width 16, trigger
    # half s2g1 at ac1=0.283 / frac_z5=0.0122) R11 fired -- and that
    # event is the *strongest* candidate in the sample: SNR 18.0,
    # tz_trig 11.56, t_shift 0, dm_shift 0, 4 C1 rows. Calibrating a
    # destructive rule on n=1, where the one example looks real, in a
    # pipeline that currently deletes what it rejects, is not a trade
    # worth making. Turn it on once `streak_ac1_trig` / `frac_z5_trig`
    # have been logged across enough events to set the width and
    # strength gates from data.
    r11_enabled: bool = False
    r11_streak_ac1: float = 0.10
    r11_frac_z5: float = 5.0e-3
    #: R11 only vetoes candidates at least this wide. A narrow candidate
    #: in a streaky half is still plausible -- interference correlated on
    #: ~10 ms scales does not manufacture 1-sample spikes -- whereas a
    #: broad one is the shape the streaking itself makes.
    r11_min_width_samples: int = 8
    #: ...and never vetoes one whose own trigger feature is this strong,
    #: nor one that is coherent in time and DM. A streaky half makes a
    #: candidate less trustworthy; it does not override direct evidence
    #: that the cube confirms the trigger.
    r11_exempt_tz_trig: float = 10.0


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CubeMetrics:
    """Cube-derived discriminators for one event.

    Mirrors the columns produced by the analysis ``cube_analyze``/
    ``cube_analyze2`` scripts. ``ok`` is False when metrics could not be
    computed (missing trigger cube / unreadable npz) — :func:`decide`
    then KEEPs (fail-open) and records the reason.
    """

    ok: bool
    reason: str = ""

    # trigger (from the highest-SNR C1 row)
    snr_c1: float = 0.0
    dm_c1: float = 0.0
    #: peak C1 row's matched-filter width, in cube samples (R11 gate).
    width_samples: int = 0
    fdm_trig: int = 0
    l_pix_trig: int = 0
    m_pix_trig: int = 0

    # trigger-cube discriminators
    t_img: int = 0                     # argmax of trigger-DM light curve
    t_apex: int = 0                    # time of trigger-cube (t,fdm) apex
    fdm_apex: int = 0                  # fine-DM of trigger-cube apex
    t_shift: int = 0                   # |t_apex - t_img|
    dm_shift_trials: int = 0           # |fdm_apex - fdm_trig|
    tz_trig: float = 0.0               # robust-z of trigger-DM light curve
    tz_apex: float = 0.0               # robust-z of apex-DM light curve
    dmz: float = 0.0                   # robust-z of DM profile
    dm_edge: int = 0                   # apex rails to first/last fine-DM bin
    imgz_apex: float = 0.0             # robust-z of apex image plane
    img_off_apex: float = 0.0         # apex image brightest pixel vs C1 (l,m)
    n_fdm: int = 0

    # global (all-cube) apex consistency
    g_apex_cube_same: int = 1          # 1 if global apex is in the trigger cube
    g_apex_val: float = 0.0
    n_cubes: int = 0

    # cube-quality (2026-08-04). streak_/frac_ are measured on the
    # TRIGGER half; *_worst over all dumped halves. dead_tail_trig is
    # how many trailing time samples of the trigger half carried no
    # data (the unfilled inter-cube overlap).
    streak_ac1_trig: float = 0.0
    frac_z5_trig: float = 0.0
    streak_ac1_worst: float = 0.0
    frac_z5_worst: float = 0.0
    dead_tail_trig: int = 0
    dead_tail_worst: int = 0

    # x2 cutouts (0 / "cubes" for today's events). Time indices above are
    # then in T_ext rows (tier-B statistics use independent rows only).
    t_ext_us: float = 0.0
    source: str = "cubes"
    apex_mismatch: int = 0


@dataclass(frozen=True)
class VetoDecision:
    keep: bool
    rules_fired: Tuple[str, ...] = field(default_factory=tuple)
    is_injection: bool = False
    notes: str = ""

    @property
    def action(self) -> str:
        return "KEEP" if self.keep else "REJECT"


# ---------------------------------------------------------------------------
# Pure rule logic
# ---------------------------------------------------------------------------


def decide(
    metrics: CubeMetrics,
    *,
    is_injection: bool,
    thresholds: Optional[CubeVetoThresholds] = None,
    width_samples: Optional[int] = None,
) -> VetoDecision:
    """Decide KEEP vs REJECT (pure).

    REJECT requires (a) metrics computed successfully, (b) the event is
    NOT an injection, and (c) at least one tier-1 (R1–R5), R10 or R11
    rule fires. Everything else KEEPs — the conservative default.

    Args:
        width_samples: the peak C1 row's matched-filter width, in cube
            samples. Only R11 uses it; when ``None`` R11 cannot fire, so
            callers that don't have the width keep the pre-2026-08-04
            rule set.
    """
    th = thresholds or CubeVetoThresholds()

    if is_injection:
        return VetoDecision(
            keep=True, rules_fired=(), is_injection=True,
            notes="injection — exempt from veto",
        )
    if not metrics.ok:
        return VetoDecision(
            keep=True, rules_fired=(), is_injection=False,
            notes=f"metrics unavailable ({metrics.reason}) — fail-open KEEP",
        )

    fired: List[str] = []
    notes: List[str] = []

    # R1 image incoherence
    if metrics.img_off_apex > th.r1_img_off_px:
        fired.append("R1_image_offset")
    # R2 time incoherence (x2: in ms when the metrics carry a period)
    if th.r2_t_shift_ms is not None and metrics.t_ext_us > 0.0:
        r2 = metrics.t_shift * metrics.t_ext_us / 1000.0 > th.r2_t_shift_ms
    else:
        r2 = metrics.t_shift > th.r2_t_shift_samples
    if r2:
        fired.append("R2_time_shift")
    # R3 DM incoherence
    if metrics.dm_shift_trials > th.r3_dm_shift_trials:
        fired.append("R3_dm_shift")
    # R4 no peak (both prominences weak)
    if (
        metrics.tz_apex < th.r4_time_prom_sigma
        and metrics.imgz_apex < th.r4_image_prom_sigma
    ):
        fired.append("R4_no_peak")
    # R5 DM-edge rail
    if (
        metrics.dm_edge == 1
        and metrics.dm_shift_trials > th.r5_dm_shift_trials
    ):
        fired.append("R5_dm_edge_rail")
    # R10 the cube doesn't confirm the trigger.
    #
    # One condition, deliberately: does the cube show >= r10_tz_trig_sigma
    # at the DM and time the detector triggered on? If not, the detection
    # is not corroborated by the data it was made from.
    #
    # 2026-08-04 added two extra terms and 2026-08-07 removed both, for
    # separate reasons. Keeping the history because each is a trap:
    #
    # ``g_apex_cube_same`` was the original gate: 1 only when the single
    # brightest row-normalised cell across ALL dumped halves (~560k cells)
    # lands in the trigger's half. That argmax tracks "which half holds
    # the worst RFI", not "is the candidate real" -- every event measured
    # carries one half with an 11-13 sigma interference spike while the
    # others top out at 5-8. 260803qmub and 260804ncon were KEPT for
    # triggering at DM 156 inside their own contaminated half while
    # 260803doen was REJECTED at DM 339 in a clean one, same width, same
    # perfect coherence. It is not evidence and it is gone.
    #
    # The coherence exemption added in its place (skip R10 when
    # t_shift and dm_shift are small) was WORSE, because it was vacuous:
    # R2 and R3 reject anything shifted BEFORE R10 is reached, so every
    # surviving candidate has t_shift == 0 and dm_shift_trials == 0 by
    # construction and the exemption was always true. Measured on the
    # night of 2026-08-06: 15 of 31 KEEPs met R10's conditions and the
    # exemption spared 100% of them, at tz_trig as low as 2.7. R10 was
    # dead code for three days.
    #
    # The lesson generalises: an exemption predicated on a quantity an
    # upstream rule has already constrained is not an exemption, it is a
    # deletion. test_r10_fires_on_a_coherent_but_unconfirmed_trigger
    # guards this specific case.
    if metrics.tz_trig < th.r10_tz_trig_sigma:
        if th.r10_enabled:
            fired.append("R10_cube_unconfirmed")
        else:
            notes.append("R10 would fire (tz_trig %.1f < %.1f) but is disabled"
                         % (metrics.tz_trig, th.r10_tz_trig_sigma))

    # R11 broad candidate in a demonstrably non-Gaussian half.
    # Interference correlated on ~10 ms scales makes broad features, not
    # 1-sample ones, so this is gated on width: it targets exactly the
    # "broad + streaky cube" population and leaves narrow candidates in
    # a noisy half alone.
    eff_width = (int(width_samples) if width_samples is not None
                 else int(metrics.width_samples))
    r11_would_fire = (
        eff_width >= th.r11_min_width_samples
        and (
            metrics.streak_ac1_trig > th.r11_streak_ac1
            or metrics.frac_z5_trig > th.r11_frac_z5
        )
        # ...unless the candidate stands on its own: a strong trigger
        # feature. The "or an apex on the trigger's time and DM" half of
        # this exemption carried the same vacuous ``not r10_coherent``
        # term as R10 and is removed for the same reason (2026-08-07) --
        # R2/R3 force those to zero upstream, so it always held and R11
        # could never fire. R11 is disabled pending calibration, so the
        # only visible effect is that its "would fire" note starts
        # appearing, which is the whole point of collecting it.
        and metrics.tz_trig < th.r11_exempt_tz_trig
    )
    if r11_would_fire and th.r11_enabled:
        fired.append("R11_nongaussian_cube")
    elif r11_would_fire:
        notes.append(
            "R11 would fire (width=%d, streak_ac1=%.3f, frac_z5=%.4f) but "
            "is disabled pending calibration" % (
                eff_width, metrics.streak_ac1_trig, metrics.frac_z5_trig)
        )

    keep = len(fired) == 0
    base_note = "" if keep else "tier-1/R10/R11 high-confidence false positive"
    if notes:
        base_note = "; ".join([base_note] + notes) if base_note else \
            "; ".join(notes)
    return VetoDecision(
        keep=keep, rules_fired=tuple(fired), is_injection=False,
        notes=base_note,
    )


# ---------------------------------------------------------------------------
# Metric computation — file I/O
# ---------------------------------------------------------------------------


def _robust_z(x: np.ndarray) -> float:
    """Prominence = (max - median) / (1.4826*MAD), MAD-robust."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return 0.0
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    sig = 1.4826 * mad if mad > 0 else (float(x.std()) if x.std() > 0 else 1.0)
    return (float(np.max(x)) - med) / sig


def live_span(wf: np.ndarray) -> int:
    """Number of leading time samples that carry data.

    A dumped cube's trailing ``t_det - cube_cadence_samples`` samples (64
    at the production op-point: 256 vs 192) are the designed inter-cube
    overlap. When the RX ring did not yet hold those rows at cube-build
    time the per-chgroup streams stay zero, they image to zero, and the
    cube arrives with a hard zero block at the end -- observed at t=192
    in 260803wsxt's lowest-DM half and t~205 in its highest.

    Every statistic below is computed on ``wf[:live_span(wf)]`` because
    including the zero block drags the per-row median/MAD down, inflates
    every z-score in the cube, and makes ``g_apex_cube_same`` a lottery.

    Returns ``wf.shape[0]`` for a fully-populated cube, so healthy cubes
    are unaffected.
    """
    wf = np.asarray(wf)
    if wf.ndim != 2 or wf.size == 0:
        return 0
    alive = np.any(wf > 0, axis=1)
    n = wf.shape[0]
    while n > 0 and not alive[n - 1]:
        n -= 1
    return int(n)


def _robust_rownorm(wf: np.ndarray) -> np.ndarray:
    """Per-DM-row robust z-score normalisation (matches the plotter)."""
    wf = np.asarray(wf, dtype=np.float64)
    med = np.median(wf, axis=0)
    mad = np.median(np.abs(wf - med), axis=0)
    sig = 1.4826 * mad
    pos = sig[sig > 0]
    fill = float(np.median(pos)) if pos.size else 1.0
    sig = np.where(sig == 0, fill, sig)
    return (wf - med) / sig


def cube_noise_character(wf: np.ndarray) -> Tuple[float, float]:
    """``(streak_ac1, frac_z5)`` for one half's DM-time waterfall.

    Two cheap measures of "is this half's noise Gaussian", both computed
    on the live span only:

    * ``streak_ac1`` -- lag-1 autocorrelation along time, averaged over
      DM rows. Thermal noise gives ~0; terrestrial interference is
      correlated between adjacent samples and drives it up. This is the
      horizontal banding visible in 260803szgu's waterfall.
    * ``frac_z5`` -- fraction of cells beyond 5 sigma after per-row
      median/MAD normalisation. A Gaussian image-max field sits around
      5e-4; a contaminated half runs 10-50x that.

    Measured 2026-08-04 over the 4 events whose cubes survived, 32
    halves total:

        clean halves       streak_ac1 0.00 +/- 0.03   frac_z5 ~5e-4
        contaminated       streak_ac1 0.13 - 0.29     frac_z5 0.009 - 0.024

    The separation is wide enough that the thresholds below are not
    finely tuned. Contamination concentrated in the lowest-DM half
    (s1g0) as expected -- terrestrial signals sit near DM 0.
    """
    wf = np.asarray(wf, dtype=np.float64)
    n = live_span(wf)
    if n < 8:
        return 0.0, 0.0
    live = wf[:n]
    a = live - live.mean(axis=0, keepdims=True)
    den = np.sum(a * a, axis=0)
    num = np.sum(a[1:] * a[:-1], axis=0)
    good = den > 0
    ac1 = float(np.mean(num[good] / den[good])) if np.any(good) else 0.0
    z = _robust_rownorm(live)
    frac = float(np.mean(np.abs(z) > 5.0))
    return ac1, frac


def _mmap_cube(npz_path: str) -> np.ndarray:
    """Memory-map the (uncompressed) ``cube`` array out of a .npz so we can
    pull a single 256×256 image plane without loading the whole 855 MiB."""
    with zipfile.ZipFile(npz_path) as zf:
        info = zf.getinfo("cube.npy")
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError("cube.npy is compressed; cannot mmap")
    with open(npz_path, "rb") as fh:
        fh.seek(info.header_offset)
        local = fh.read(30)
        name_len = struct.unpack("<H", local[26:28])[0]
        extra_len = struct.unpack("<H", local[28:30])[0]
        data_start = info.header_offset + 30 + name_len + extra_len
        fh.seek(data_start)
        magic = fh.read(10)
        major = magic[6]
        if major == 1:
            hl = struct.unpack("<H", magic[8:10])[0]
            npy_prefix = 10 + hl
        else:
            hl_ext = fh.read(2)
            hl = struct.unpack("<I", magic[8:10] + hl_ext)[0]
            npy_prefix = 12 + hl
        header_str = fh.read(hl).decode("latin1")
    hd = ast.literal_eval(header_str)
    dtype = np.dtype(hd["descr"])
    shape = tuple(hd["shape"])
    order = "F" if bool(hd.get("fortran_order", False)) else "C"
    return np.memmap(
        npz_path, dtype=dtype, shape=shape, order=order, mode="r",
        offset=data_start + npy_prefix,
    )


def compute_metrics_from_grids(
    *,
    grids: Dict[Tuple[int, int], np.ndarray],
    sid_trig: int,
    g_trig: int,
    fdm_trig: int,
    l_pix_trig: int,
    m_pix_trig: int,
    snr_c1: float = 0.0,
    dm_c1: float = 0.0,
    width_samples: int = 0,
    apex_image_fn: Optional[Callable[[int, int], np.ndarray]] = None,
    trig_key: Optional[Tuple[int, ...]] = None,
) -> CubeMetrics:
    """Build :class:`CubeMetrics` from per-cube ``peak_grid`` arrays.

    ``trig_key`` (x2) names the trigger plane when ``grids`` is keyed by
    something other than ``(sid, g)`` -- the per-(half, coarse DM) planes
    of cutouts, keyed ``(sid, g, coarse)``. ``None`` = ``(sid_trig, g_trig)``
    (today's cubes, one plane per half).

    ``grids`` maps ``(search_node_id, gpu_half) -> peak_grid`` with shape
    ``(T_det, n_fdm)``. ``apex_image_fn(t, fdm) -> image_plane`` returns
    the trigger-cube image plane at the apex (for the R1/R4 image
    metrics); when omitted the image metrics are left at 0 (R1 won't fire,
    R4 falls back to the time prominence alone — both fail-safe toward
    KEEP). Pure: no file access.
    """
    key_t = trig_key if trig_key is not None else (sid_trig, g_trig)
    if key_t not in grids:
        return CubeMetrics(ok=False, reason="trigger cube absent")
    wf = np.asarray(grids[key_t], dtype=np.float64)
    if wf.ndim != 2 or wf.size == 0:
        return CubeMetrics(ok=False, reason="trigger peak_grid empty")
    T, F = wf.shape
    fdm_t = min(max(int(fdm_trig), 0), F - 1)

    # trigger-cube discriminators
    t_ap, fdm_ap = np.unravel_index(int(np.nanargmax(wf)), wf.shape)
    dm_prof = np.nanmax(wf, axis=0)
    lc_trig = wf[:, fdm_t]
    lc_apex = wf[:, int(fdm_ap)]
    tz_trig = _robust_z(lc_trig)
    tz_apex = _robust_z(lc_apex)
    dmz = _robust_z(dm_prof)
    dm_edge = int(int(fdm_ap) == 0 or int(fdm_ap) == F - 1)
    t_img = int(np.nanargmax(lc_trig))
    t_shift = int(abs(int(t_ap) - t_img))
    dm_shift = int(abs(int(fdm_ap) - fdm_t))

    imgz_apex = 0.0
    img_off_apex = 0.0
    if apex_image_fn is not None:
        try:
            img_ap = np.asarray(
                apex_image_fn(int(t_ap), int(fdm_ap)), dtype=np.float64,
            )
            if img_ap.ndim == 2 and img_ap.size:
                imgz_apex = _robust_z(img_ap)
                la, ma = np.unravel_index(
                    int(np.nanargmax(img_ap)), img_ap.shape,
                )
                img_off_apex = float(
                    np.hypot(int(la) - int(l_pix_trig),
                             int(ma) - int(m_pix_trig))
                )
        except Exception:  # noqa: BLE001 — image plane optional, fail-safe
            imgz_apex = 0.0
            img_off_apex = 0.0

    # global (all-cube) apex on robust row-normalised stacks (plotter
    # parity). 2026-08-04: restricted to each half's live span -- a
    # zero-filled overlap tail otherwise drags that half's per-row
    # median/MAD and hands it a spuriously high z, which is one of the
    # ways g_apex_cube_same ends up pointing at the wrong half.
    best_val = -np.inf
    best_cube: Optional[Tuple[int, ...]] = None
    streak_worst = 0.0
    fracz_worst = 0.0
    dead_worst = 0
    streak_trig = 0.0
    fracz_trig = 0.0
    dead_trig = 0
    for key, g in grids.items():
        g = np.asarray(g, dtype=np.float64)
        if g.ndim != 2 or g.size == 0:
            continue
        n_live = live_span(g)
        dead = int(g.shape[0] - n_live)
        ac1, fz = cube_noise_character(g)
        if dead > dead_worst:
            dead_worst = dead
        if ac1 > streak_worst:
            streak_worst = ac1
        if fz > fracz_worst:
            fracz_worst = fz
        if key == key_t:
            streak_trig, fracz_trig, dead_trig = ac1, fz, dead
        if n_live <= 0:
            continue
        z = _robust_rownorm(g[:n_live])
        v = float(np.nanmax(z))
        if v > best_val:
            best_val = v
            best_cube = key
    g_same = int(best_cube == key_t)

    return CubeMetrics(
        ok=True,
        snr_c1=float(snr_c1),
        dm_c1=float(dm_c1),
        width_samples=int(width_samples),
        fdm_trig=fdm_t,
        l_pix_trig=int(l_pix_trig),
        m_pix_trig=int(m_pix_trig),
        t_img=t_img,
        t_apex=int(t_ap),
        fdm_apex=int(fdm_ap),
        t_shift=t_shift,
        dm_shift_trials=dm_shift,
        tz_trig=float(tz_trig),
        tz_apex=float(tz_apex),
        dmz=float(dmz),
        dm_edge=dm_edge,
        imgz_apex=float(imgz_apex),
        img_off_apex=float(img_off_apex),
        n_fdm=int(F),
        g_apex_cube_same=g_same,
        g_apex_val=float(best_val if np.isfinite(best_val) else 0.0),
        n_cubes=len(grids),
        streak_ac1_trig=float(streak_trig),
        frac_z5_trig=float(fracz_trig),
        streak_ac1_worst=float(streak_worst),
        frac_z5_worst=float(fracz_worst),
        dead_tail_trig=int(dead_trig),
        dead_tail_worst=int(dead_worst),
    )


def _load_peak_grid(npz_path: str) -> Tuple[np.ndarray, int, int]:
    with np.load(npz_path) as z:
        pg = np.asarray(z["peak_grid"], dtype=np.float32)
        tdet = int(z["t_det"])
        nf = int(z["n_fdm_in_cube"])
    if pg.shape == (nf, tdet):
        pg = pg.T
    return pg, tdet, nf


def _read_trigger_row(event_dir: Path, event_name: str) -> Optional[dict]:
    """Read the highest-SNR row of the C1-window CSV (pandas-free)."""
    import csv

    csv_path = event_dir / "Level2" / f"C1_window_{event_name}.csv"
    if not csv_path.is_file():
        return None
    best: Optional[dict] = None
    best_snr = -np.inf
    with csv_path.open("r", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                snr = float(row.get("snr", "nan"))
            except (TypeError, ValueError):
                continue
            if np.isfinite(snr) and snr > best_snr:
                best_snr = snr
                best = row
    return best


def compute_metrics(event_dir: Path, event_name: str) -> CubeMetrics:
    """Build :class:`CubeMetrics` from a candidate directory on disk."""
    event_dir = Path(event_dir)
    trig = _read_trigger_row(event_dir, event_name)
    if trig is None:
        return CubeMetrics(ok=False, reason="no C1-window CSV / rows")
    try:
        sid_t = int(float(trig["search_node_id"]))
        g_t = int(float(trig["gpu_half"]))
        fdm_t = int(float(trig["fine_dm_idx"]))
        l_t = int(float(trig.get("l_pix", 0)))
        m_t = int(float(trig.get("m_pix", 0)))
        snr_c1 = float(trig.get("snr", 0.0))
        dm_c1 = float(trig.get("dm_pc_cc", 0.0))
        width_c1 = int(float(trig.get("width_samples", 0) or 0))
    except (KeyError, TypeError, ValueError) as exc:
        return CubeMetrics(ok=False, reason=f"bad C1 row: {exc}")

    cut_dir = event_dir / "cutouts"
    if cut_dir.is_dir() and any(cut_dir.glob("cutout_s*_g*.npz")):
        # x2: per-(half, coarse DM) planes from the cutouts. 1x events
        # (cubes only) take the unchanged code below.
        return _compute_metrics_cutouts(
            event_dir, trig, l_t=l_t, m_t=m_t, snr_c1=snr_c1, dm_c1=dm_c1,
            width_c1=width_c1,
        )

    cubes = sorted(glob.glob(str(event_dir / "cubes" / "cube_s*_g*_*.npz")))
    if not cubes:
        return CubeMetrics(ok=False, reason="no cube npz files")

    grids: Dict[Tuple[int, int], np.ndarray] = {}
    trig_cube_path: Optional[str] = None
    for cf in cubes:
        base = os.path.basename(cf)
        parts = base.split("_")
        try:
            s = int(parts[1][1:])
            g = int(parts[2][1:])
        except (IndexError, ValueError):
            continue
        try:
            pg, _tdet, _nf = _load_peak_grid(cf)
        except Exception:  # noqa: BLE001
            continue
        grids[(s, g)] = pg
        if (s, g) == (sid_t, g_t):
            trig_cube_path = cf

    if not grids:
        return CubeMetrics(ok=False, reason="no readable peak_grids")

    apex_image_fn: Optional[Callable[[int, int], np.ndarray]] = None
    if trig_cube_path is not None:
        def apex_image_fn(t: int, fdm: int, _p=trig_cube_path) -> np.ndarray:
            cube = _mmap_cube(_p)
            try:
                return np.asarray(cube[t, fdm], dtype=np.float32)
            finally:
                del cube

    return compute_metrics_from_grids(
        grids=grids,
        sid_trig=sid_t,
        g_trig=g_t,
        fdm_trig=fdm_t,
        l_pix_trig=l_t,
        m_pix_trig=m_t,
        snr_c1=snr_c1,
        dm_c1=dm_c1,
        width_samples=width_c1,
        apex_image_fn=apex_image_fn,
    )


#: Ext rows either side of the requested peak that must all be valid for C3 to
#: judge a cutout (64 x 0.524 ms = 33.6 ms, beyond R2's 31.5 ms reach).
_TRIGGER_ROW_GUARD_EXT = 64


def _cutout_peak_row(cut, plane) -> Optional[int]:
    """The requested peak's row in ``plane`` (``t_peak_ext - t0_ext``), or None."""
    if cut is None or plane.t0_ext is None:
        return None
    try:
        return int(cut.scalar("t_peak_ext")) - int(plane.t0_ext)
    except (KeyError, TypeError, ValueError):
        return None


def _fill_invalid_rows(pg: np.ndarray, row_valid: Optional[np.ndarray]) -> np.ndarray:
    """``pg`` with each invalid row replaced by its column's median over the
    valid rows (a plane with no valid row is returned unchanged)."""
    if row_valid is None:
        return pg
    ok = np.asarray(row_valid, dtype=bool)
    if pg.ndim != 2 or ok.shape != (pg.shape[0],) or ok.all() or not ok.any():
        return pg
    out = np.array(pg, dtype=np.float32, copy=True)
    out[~ok] = np.median(out[ok], axis=0)
    return out


def _compute_metrics_cutouts(
    event_dir: Path, trig: dict, *, l_t: int, m_t: int, snr_c1: float,
    dm_c1: float, width_c1: int,
) -> CubeMetrics:
    """C3 metrics on x2 cutouts (docs/x2/downstream_inventory.md §3.7).

    The trigger plane is the coarse-DM bucket holding the C1 row's GLOBAL
    fine index (``dm_idx_global``), on whichever half owns it; R3/R5 count
    fine trials inside that bucket exactly as they did inside a cube.
    Statistics run on each plane's independent rows (tier-B values sit on
    two rows), and the time results are reported back in T_ext rows.
    """
    import dataclasses

    from ..x2.cutout.products import load_event_products, recentred_pixel

    try:
        fg = int(float(trig.get("dm_idx_global", -1)))
    except (TypeError, ValueError):
        return CubeMetrics(ok=False, reason="bad C1 row: dm_idx_global")
    prod = load_event_products(event_dir)
    hit = prod.plane_of_fine(fg)
    if hit is None:
        return CubeMetrics(ok=False, reason="trigger cutout absent")
    plane, j = hit
    # A trigger plane with no valid input rows (its window rotated out of the
    # raw ring before it was copied) is all zeros: R1/R4/R5/R10 would fire on
    # it. No data is not evidence -- fail open (2026-11-09: 28 real events
    # REJECTed, voltages deleted, on empty cutouts).
    cut = prod.cutouts.get((plane.sid, plane.gpu_half))
    # An annulus (ring) trigger's cutout is RE-CENTRED on the candidate (gridkern R6): the
    # burst sits at the cutout's requested pixel (N/2), not at the C1 row's out-of-box
    # pixel, so R1 must measure the apex offset from there (2026-12-06: a 25-sigma ring
    # injection read img_off 166 px and would have been R1-REJECTed as a sky event).
    rc = recentred_pixel(cut.arrays) if cut is not None else None
    if rc is not None:
        l_t, m_t = rc
    if cut is not None and "input_valid_frac" in cut.arrays:
        ivf = np.asarray(cut.arrays["input_valid_frac"], dtype=np.float64)
        mine = np.isin(np.asarray(cut.arrays["fine_global_idx"]).astype(np.int64),
                       np.asarray(plane.fine_global_idx, dtype=np.int64))
        if mine.any() and float(ivf[mine].max()) <= 0.0:
            return CubeMetrics(ok=False, reason="trigger cutout holds no valid rows")
    # Per-row validity (products.effective_row_valid): a row that lost a large
    # part of its band images to ~zeros. Near the trigger that is no evidence
    # either way -- fail open; elsewhere the row is replaced by its fine's
    # median over the valid rows, so it moves neither an apex nor a median.
    rv_t = plane.row_valid
    if rv_t is not None:
        rv_t = np.asarray(rv_t, dtype=bool)
        if not rv_t.any():
            return CubeMetrics(ok=False, reason="trigger cutout holds no valid rows")
        t_pk = _cutout_peak_row(cut, plane)
        if t_pk is not None:
            guard = max(_TRIGGER_ROW_GUARD_EXT, 2 * max(0, int(width_c1)))
            lo, hi = max(0, t_pk - guard), min(rv_t.size, t_pk + guard + 1)
            if lo < hi and not rv_t[lo:hi].all():
                return CubeMetrics(ok=False, reason="trigger cutout rows invalid at the trigger")
    grids: Dict[Tuple[int, ...], np.ndarray] = {}
    for p in prod.planes:
        pg = _fill_invalid_rows(np.asarray(p.peak_grid, dtype=np.float32), p.row_valid)
        grids[p.key] = pg[::max(1, int(p.t_step))]
    step = max(1, int(plane.t_step))
    mismatch = [0]

    def apex_image_fn(t: int, f: int) -> np.ndarray:
        try:
            return plane.apex_image(int(t) * step, int(f))
        except KeyError:
            mismatch[0] = 1
            raise

    m = compute_metrics_from_grids(
        grids=grids, sid_trig=plane.sid, g_trig=plane.gpu_half, fdm_trig=j,
        l_pix_trig=l_t, m_pix_trig=m_t, snr_c1=snr_c1, dm_c1=dm_c1,
        width_samples=width_c1, apex_image_fn=apex_image_fn,
        trig_key=plane.key,
    )
    if not m.ok:
        return m
    return dataclasses.replace(
        m, t_img=m.t_img * step, t_apex=m.t_apex * step,
        t_shift=m.t_shift * step, t_ext_us=float(plane.t_ext_us or 0.0),
        source="cutouts", apex_mismatch=mismatch[0],
    )


def event_is_injection(
    event_dir: Path,
    event_name: str,
    *,
    fired_log_path: Optional[Path] = None,
) -> bool:
    """Durable injection test for an archived event.

    Checks, in order:
      1. the Level3 JSON ``injection.is_injection`` marker C2 writes at
         fire time (authoritative, registry-independent), then
      2. any non-empty ``inj_id`` in the C1-window CSV (legacy fallback),
         then
      3. (when ``fired_log_path`` is given) DM+sky+time coincidence of
         any C1-window row with the durable fired-injection log
         (:mod:`dsart.coinc.inject_log`) — the registry-independent
         backstop for injections the live C2 matcher missed at fire time
         (the ``260612homx`` class of miss).

    Fails CLOSED toward "is injection" only on a positive signal; a
    missing marker means "treat as a real event" (the veto then applies).
    The fallback (3) uses the same tight DM + sky + time gates as
    :func:`confirmed_injection_id`: an event called an injection is also
    never posted to Slack, so a loose match hides real bursts (2026-11-09
    DM 149-1035; 261204lwra, 111 s after and 1.4 deg from a test record).
    """
    import csv
    import json

    event_dir = Path(event_dir)
    l3 = event_dir / "Level3" / f"{event_name}.json"
    if l3.is_file():
        try:
            with l3.open("r") as fh:
                doc = json.load(fh)
            inj = doc.get("injection")
            if isinstance(inj, dict) and bool(inj.get("is_injection")):
                return True
        except (OSError, ValueError):
            pass
    csv_path = event_dir / "Level2" / f"C1_window_{event_name}.csv"
    rows: list = []
    if csv_path.is_file():
        try:
            with csv_path.open("r", newline="") as fh:
                for row in csv.DictReader(fh):
                    if str(row.get("inj_id", "")).strip():
                        return True
                    rows.append(row)
        except OSError:
            pass
    if fired_log_path is not None and rows:
        try:
            from .inject_log import (
                event_coincident_inj_id,
                load_fired_injections,
            )

            fired = load_fired_injections(fired_log_path)
            if fired:
                for row in rows:
                    try:
                        mjd = float(row.get("mjd", 0.0) or 0.0)
                        dm = float(row.get("dm_pc_cc", 0.0) or 0.0)
                        l_rad = float(row.get("l_rad", 0.0) or 0.0)
                        m_rad = float(row.get("m_rad", 0.0) or 0.0)
                    except (TypeError, ValueError):
                        continue
                    hit = event_coincident_inj_id(
                        fired, mjd=mjd, dm_pc_cc=dm,
                        l_rad=l_rad, m_rad=m_rad,
                    )
                    if hit is not None:
                        return True
        except Exception:  # noqa: BLE001 - backstop must never raise
            pass
    return False


#: :func:`confirmed_injection_id` sky / time gates for the fired-log match:
#: ~3 image cells (0.6 mrad each) and the arm-to-detection lag. Since
#: 2026-12-05 these are the inject_log defaults, so :func:`event_is_injection`
#: applies the same gates (it used to use 0.06 rad / +120 s).
from .inject_log import (  # noqa: E402
    DEFAULT_COINC_LM_TOL_RAD as CONFIRM_LM_TOL_RAD,
    DEFAULT_COINC_WALL_POST_S as CONFIRM_WALL_POST_S,
    DEFAULT_COINC_WALL_PRE_S as CONFIRM_WALL_PRE_S,
)


def confirmed_injection_id(
    event_dir: Path,
    event_name: str,
    *,
    fired_log_path: Optional[Path] = None,
) -> Optional[str]:
    """How the event is KNOWN to be an injection, or ``None``.

    For actions that lose data when wrong (C3 skips voltage collection):
    C2's fire-time ``injection.is_injection`` marker, a C1-window
    ``inj_id``, or the trigger row matching ONE fired injection in DM
    (10%), sky (``CONFIRM_LM_TOL_RAD``) and time. (2026-11-09: the loose
    backstop of :func:`event_is_injection` labelled real events at DM
    149-1035 as injections because a probe fired within two minutes.)
    """
    import csv
    import json

    event_dir = Path(event_dir)
    try:
        with (event_dir / "Level3" / f"{event_name}.json").open("r") as fh:
            inj = (json.load(fh) or {}).get("injection")
        if isinstance(inj, dict) and bool(inj.get("is_injection")):
            return f"c2:{inj.get('inj_id', '')}"
    except (OSError, ValueError):
        pass
    try:
        with (event_dir / "Level2" / f"C1_window_{event_name}.csv").open(
                "r", newline="") as fh:
            rows = list(csv.DictReader(fh))
    except OSError:
        return None
    for row in rows:
        if str(row.get("inj_id", "")).strip():
            return f"csv:{row['inj_id'].strip()}"
    if fired_log_path is None or not rows:
        return None
    try:
        from .inject_log import event_coincident_inj_id, load_fired_injections

        fired = load_fired_injections(fired_log_path)
        trig = max(rows, key=lambda r: float(r.get("snr", 0.0) or 0.0))
        mjd = float(trig.get("mjd", 0.0) or 0.0)
        if not mjd > 0.0:                    # no time gate -> not confirmed
            return None
        hit = event_coincident_inj_id(
            fired, mjd=mjd,
            dm_pc_cc=float(trig.get("dm_pc_cc", 0.0) or 0.0),
            l_rad=float(trig.get("l_rad", 0.0) or 0.0),
            m_rad=float(trig.get("m_rad", 0.0) or 0.0),
            lm_tol_rad=CONFIRM_LM_TOL_RAD, wall_pre_s=CONFIRM_WALL_PRE_S,
            wall_post_s=CONFIRM_WALL_POST_S)
        return f"fired:{hit}" if hit is not None else None
    except Exception:  # noqa: BLE001 - never raise; unknown = not confirmed
        return None
