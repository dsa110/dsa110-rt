"""HI zoom producer: 32x up-channelised XX/YY visibilities, computed on the GPU inside corr_slow (sb06 only).

Binding interface: ``scratch/hizoom/IMPLEMENTATION_SPEC.md`` (2026-12-21) and :mod:`dsart.hizoom.constants`.

What happens per fada block (only while ``/cnf/hizoom`` says ``enabled``):

1. Take local coarse channels ``CHAN_LO .. CHAN_LO+NCHAN-1`` of the already-unpacked (and, if armed,
   RFI-masked) voltages, ``(ch, 2t, 2p, pkt, ant)`` fp16, ``time = pkt*2 + t``.
2. Cut each 4096-sample coarse-channel time series into 128 spectra of 32 samples, apply the half-bin
   twist ``exp(-i pi m/32)`` and FFT (the convention measured on the 261218rqdm voltage dump, see
   ``scratch/hizoom/vdump_upchan.py``): after fftshift, fine bin ``j`` sits ``(j-15.5)/32`` channels
   from the coarse centre and sky frequency INCREASES with ``j``.
3. Correlate per (coarse channel, pol, fine bin): ``V = conj(X) @ X^T`` over the 128 spectra and keep
   the bada upper triangle ``[b_idx, a_idx]`` (``vis = conj(E_b) * E_a``, ``bls = a(a+1)/2 + b``).
4. Multiply by the TIME-VARYING part of the dsamfs fringe-stop phasor,
   ``exp(-2 pi i f_c (bw[k] - bw_mid) / c)``, block ``k`` of the 96-block integration, evaluated at the
   coarse-channel centre ``f_c`` (the fine-frequency error is < 3e-4 rad). The constant part
   ``bw_mid = (bw[47] + bw[48]) / 2`` is NOT applied; it is shipped in the run file so the offline step
   can apply ``exp(-2 pi i f_fine bw_mid / c)`` at the exact fine frequency.
5. Accumulate in complex64.

Every 96 blocks (block index ``% 96 == 0`` boundaries since this corr_slow run's first fada block) the
integration is normalised to the MEAN per fine spectrum in 4-bit level^2 (the 0.05 fluff scale divided
out), put in STORED order (descending sky frequency: coarse channel ascending, fine bin reversed),
cast to float16, copied to pinned host memory on a side stream and handed to a background thread that
writes the spool pair ``int_<seq>.npy`` + ``int_<seq>.json`` (json last, tmp + rename) for
:mod:`dsart.services.hizoom_writer`.

Safety rules (the zoom is an add-on; it must never hurt the bada stream):

* every main-thread entry point is wrapped; any exception FUSES the zoom for the rest of the process;
* nothing on the main thread blocks on I/O or etcd (a daemon thread polls etcd; another writes files);
* if the previous corr_slow block took longer than ``DSART_HIZOOM_SKIP_MS`` (default 118 ms of the
  134.2 ms budget) the zoom skips this block (it is simply missing from the integration's sum and
  ``n_blocks`` / ``n_spectra`` record what was summed);
* back-pressure (no free pinned buffer, > 8 pending spool markers, /dev/shm short of space) DROPS the
  integration and counts it; it never waits.
"""
from __future__ import annotations

import datetime as _dt
import glob
import json
import logging
import math
import os
import queue
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dsart.hizoom import constants as C

LOG = logging.getLogger("corr_slow_compute.hizoom")

#: etcd poll period for ``/cnf/hizoom`` + ``/mon/array/dec`` (s)
POLL_S = 10.0
#: fringe-stopping table cache (same files meridian_fringestop_rt stages for dsamfs)
FSTABLE_CACHE = Path("/home/ubuntu/data/fstables")
DEC_GRID_STEP = 0.25
#: corr_slow's int4 fluff scale (slow_corr_kernel.LEGACY_FLUFF_SCALE)
FLUFF_SCALE = 0.05
#: more pending spool markers than this -> drop the integration
MAX_PENDING = 8
#: pinned host buffers (one integration each)
N_HOST_BUFFERS = 3
#: skip the zoom for a block if the previous corr_slow block took longer than this (ms)
DEFAULT_SKIP_MS = 118.0
#: fstable index of the integration midpoint: dt = (k - 47.5) * tsamp, so mid is between 47 and 48
_MID_LO, _MID_HI = 47, 48

_MJD_UNIX_EPOCH = 40587.0


def snap_dec_to_grid(dec_deg: float, step_deg: float = DEC_GRID_STEP) -> float:
    """Same as ``tools/ops/meridian_fringestop_rt.snap_dec_to_grid`` (kept local: tools/ is not a package)."""
    return round(float(dec_deg) / step_deg) * step_deg


def fstable_glob(dec_grid_deg: float, nant: int = C.NANT) -> str:
    """Glob for the cache file(s) ``tools/build_fstable_cache.py`` writes for a grid declination."""
    return str(FSTABLE_CACHE / f"fringestopping_table_dec_{dec_grid_deg:+08.4f}deg_{int(nant)}ant_refmjd*.npz")


def _git_rev() -> str:
    try:
        here = Path(__file__).resolve().parent
        out = subprocess.run(["git", "-C", str(here), "rev-parse", "--short=10", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def mjd_to_iso(mjd: float) -> str:
    t = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc) + _dt.timedelta(
        seconds=(float(mjd) - _MJD_UNIX_EPOCH) * 86400.0)
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")


# ---------------------------------------------------------------------------------------------------------------------
# fringe-stopping table
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FsTable:
    """What the zoom needs from a dsamfs fringe-stopping table (or a 'none' placeholder)."""
    dec_deg: float | None
    dec_grid_deg: float | None
    path: str                       # "" when no table
    bw_diff_m: np.ndarray | None    # (nblk_int, nbls) float64, bw[k] - bw_mid; None = no time-varying fringe-stop
    bw_mid_m: np.ndarray            # (nbls,) float64 (zeros when no table)
    antenna_order: np.ndarray       # (nant,) int64

    @property
    def fringestop(self) -> str:
        if self.bw_diff_m is None:
            return "none"
        return "time-varying part (bw[k]-bw_mid) applied per coarse channel; constant bw_mid NOT applied"


def no_table(dec_deg: float | None = None, nant: int = C.NANT) -> FsTable:
    nbls = nant * (nant + 1) // 2
    return FsTable(dec_deg=dec_deg, dec_grid_deg=None if dec_deg is None else snap_dec_to_grid(dec_deg), path="",
                   bw_diff_m=None, bw_mid_m=np.zeros(nbls), antenna_order=np.arange(1, nant + 1, dtype=np.int64))


def load_fstable(path: str | Path, *, dec_deg: float | None, nblk_int: int = C.NBLK_INT,
                 nbls: int = C.NBLS, tsamp_s: float = C.TSAMP_BLOCK_S) -> FsTable:
    """Load + validate a dsamfs fringe-stopping npz (bw is (nint, nbls) in bada baseline order)."""
    with np.load(str(path), allow_pickle=True) as d:
        bw = np.asarray(d["bw"], dtype=np.float64)
        ts = float(d["tsamp_s"]) if "tsamp_s" in d.files else tsamp_s
        dec_rad = float(d["dec_rad"]) if "dec_rad" in d.files else float("nan")
        ant = np.asarray(d["antenna_order"], dtype=np.int64) if "antenna_order" in d.files else None
    if bw.shape != (nblk_int, nbls):
        raise ValueError(f"{path}: bw shape {bw.shape} != {(nblk_int, nbls)}")
    if abs(ts - tsamp_s) > 1e-9:
        raise ValueError(f"{path}: tsamp {ts} != {tsamp_s}")
    if not np.all(np.isfinite(bw)):
        raise ValueError(f"{path}: non-finite bw")
    mid = 0.5 * (bw[_MID_LO] + bw[_MID_HI])
    nant = int(round((math.sqrt(8 * nbls + 1) - 1) / 2))
    if ant is None or ant.shape != (nant,):
        ant = np.arange(1, nant + 1, dtype=np.int64)
    return FsTable(dec_deg=dec_deg, dec_grid_deg=math.degrees(dec_rad) if math.isfinite(dec_rad) else None,
                   path=str(path), bw_diff_m=bw - mid[None, :], bw_mid_m=mid, antenna_order=ant)


def resolve_fstable(dec_deg: float | None, refmjd: float | None = None) -> FsTable:
    """Table for the grid dec nearest ``dec_deg`` (prefers the ``/cnf/fringe`` refmjd); 'none' if absent."""
    if dec_deg is None or not math.isfinite(dec_deg):
        return no_table(None)
    grid = snap_dec_to_grid(dec_deg)
    files = sorted(glob.glob(fstable_glob(grid)))
    if refmjd is not None:
        pref = [f for f in files if f.endswith(f"refmjd{float(refmjd):.6f}.npz")]
        files = pref or files
    if not files:
        LOG.warning("hizoom: no fringe-stopping table for dec %.4f (grid %+.4f) under %s; zoom runs WITHOUT "
                    "time-varying fringe-stopping (cross-correlations decorrelate)", dec_deg, grid, FSTABLE_CACHE)
        return no_table(dec_deg)
    try:
        tab = load_fstable(files[-1], dec_deg=dec_deg)
    except Exception:  # noqa: BLE001
        LOG.exception("hizoom: fringe-stopping table %s unusable; running without", files[-1])
        return no_table(dec_deg)
    return FsTable(dec_deg=dec_deg, dec_grid_deg=grid, path=tab.path, bw_diff_m=tab.bw_diff_m,
                   bw_mid_m=tab.bw_mid_m, antenna_order=tab.antenna_order)


# ---------------------------------------------------------------------------------------------------------------------
# etcd control (daemon thread)
# ---------------------------------------------------------------------------------------------------------------------


def parse_mode(payload: Any) -> bool:
    """``/cnf/hizoom`` payload -> enabled? Missing / unparseable / anything but mode=='enabled' is OFF."""
    if isinstance(payload, (bytes, str)):
        try:
            payload = json.loads(payload)
        except Exception:  # noqa: BLE001
            return False
    if not isinstance(payload, dict):
        return False
    return str(payload.get("mode", "")).strip().lower() == "enabled"


class HiZoomControl:
    """Polls ``/cnf/hizoom`` (on/off) and ``/mon/array/dec`` (fringe-stop table) every ``poll_s``.

    The main loop only reads :attr:`enabled` and :attr:`table` (atomic rebinds). The stream start time
    (dsamfs ``get_time``) is read lazily by the spool thread via :meth:`start_time`.
    """

    def __init__(self, *, store: Any | None = None, poll_s: float = POLL_S, key: str = C.ETCD_KEY,
                 resolve=resolve_fstable) -> None:
        self.enabled = False
        self.table: FsTable = no_table(None)
        self._store = store
        self._poll_s = float(poll_s)
        self._key = key
        self._resolve = resolve
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._n_errors = 0
        self._refmjd: float | None = None
        self._time: tuple[float, float, str] | None = None
        self._time_lock = threading.Lock()
        self._resolved = False
        self._resolved_grid: float | None = None

    # -- lifecycle ------------------------------------------------------------------------------------------------
    def start(self) -> None:
        if self._store is None:
            try:
                from dsautils.dsa_store import DsaStore
                self._store = DsaStore()
            except Exception:  # noqa: BLE001
                LOG.warning("hizoom control: etcd unavailable; zoom stays OFF")
                return
        try:
            fr = self._store.get_dict("/cnf/fringe")
            self._refmjd = float(fr["refmjd"]) if isinstance(fr, dict) and "refmjd" in fr else None
        except Exception:  # noqa: BLE001
            self._refmjd = None
        self.poll_once()
        self._thread = threading.Thread(target=self._loop, name="hizoom-control", daemon=True)
        self._thread.start()
        LOG.info("hizoom control: polling %s every %.0fs (enabled=%s, table=%s)",
                 self._key, self._poll_s, self.enabled, self.table.path or "none")

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(self._poll_s):
            self.poll_once()

    # -- polling --------------------------------------------------------------------------------------------------
    def poll_once(self) -> None:
        if self._store is None:
            return
        try:
            payload = self._store.get_dict(self._key)
            new = parse_mode(payload)
        except Exception:  # noqa: BLE001
            # a missing key raises in some DsaStore versions: that is "disabled", not an error to keep state on
            new = False
            self._n_errors += 1
            if self._n_errors <= 3 or self._n_errors % 100 == 0:
                LOG.info("hizoom control: %s unreadable (%d); treating as disabled", self._key, self._n_errors)
        if new != self.enabled:
            LOG.info("hizoom control: enabled %s -> %s", self.enabled, new)
        # resolve the table BEFORE publishing enabled=True, so the main loop never starts on a stale table
        if new:
            self._refresh_table()
        self.enabled = new

    def _refresh_table(self) -> None:
        try:
            d = self._store.get_dict("/mon/array/dec")
            dec = float(d["dec_deg"]) if isinstance(d, dict) and "dec_deg" in d else None
        except Exception:  # noqa: BLE001
            dec = None
        if dec is None:
            dec = self.table.dec_deg        # keep the last known pointing
        grid = None if dec is None else snap_dec_to_grid(dec)
        if self._resolved and grid == self._resolved_grid:
            return
        tab = self._resolve(dec, self._refmjd)
        LOG.info("hizoom control: dec %s -> grid %s, fringe-stop table %s", dec, grid, tab.path or "NONE")
        self._resolved, self._resolved_grid = True, grid
        self.table = tab

    # -- stream start time (spool thread) -------------------------------------------------------------------------
    def start_time(self, fallback_unix: float) -> tuple[float, float, str]:
        """(mjd_start, armed_mjd, time_source) of block 0 of this corr_slow run, read once (dsamfs get_time)."""
        with self._time_lock:
            if self._time is not None:
                return self._time
            res = None
            if self._store is not None:
                try:
                    armed = float(self._store.get_dict("/mon/snap/1/armed_mjd")["armed_mjd"])
                    utc0 = float(self._store.get_dict("/mon/snap/1/utc_start")["utc_start"])
                    mjd = armed + utc0 * 4.0 * 8.192e-6 / 86400.0
                    # sanity: within a day of the first block's wall clock (a stale key from an old run is not)
                    fb_mjd = fallback_unix / 86400.0 + _MJD_UNIX_EPOCH
                    if abs(mjd - fb_mjd) < 300.0 / 86400.0:
                        res = (mjd, armed, "etcd:/mon/snap/1/armed_mjd+utc_start")
                    else:
                        LOG.warning("hizoom: etcd start time %.6f is %.0f s from the first block's wall clock; "
                                    "using the wall clock", mjd, (mjd - fb_mjd) * 86400.0)
                except Exception:  # noqa: BLE001
                    LOG.exception("hizoom: cannot read the stream start time from etcd; using the wall clock")
            if res is None:
                fb_mjd = fallback_unix / 86400.0 + _MJD_UNIX_EPOCH
                res = (fb_mjd, float("nan"), "fallback:wallclock")
            self._time = res
            LOG.info("hizoom: stream start mjd=%.8f (%s, %s)", res[0], mjd_to_iso(res[0]), res[2])
            return res


# ---------------------------------------------------------------------------------------------------------------------
# GPU accumulator
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class _Job:
    host: torch.Tensor          # pinned (nbls, nfine, 2, 2) float16
    event: Any                  # torch.cuda.Event or None
    meta: dict
    table: FsTable
    run_id: str


@dataclass
class HiZoomStats:
    n_int_emitted: int = 0
    n_int_dropped: int = 0
    n_int_partial_dropped: int = 0
    n_blocks_summed: int = 0
    n_blocks_skipped: int = 0
    n_spool_written: int = 0
    n_spool_dropped: int = 0
    fused: bool = False
    fuse_reason: str = ""
    zoom_ms: list = field(default_factory=list)


class HiZoom:
    """Per-process zoom state. Call :meth:`on_block` once per fada block, after RFI masking (+ cal)."""

    def __init__(self, device: torch.device | str, *, control: HiZoomControl,
                 nant: int = C.NANT, chan_lo: int = C.CHAN_LO, nchan: int = C.NCHAN, m: int = C.M,
                 nblk_int: int = C.NBLK_INT, npkt: int = 2048, ntpp: int = 2, nvpol: int = 2,
                 spool_dir: str | Path = C.SPOOL_DIR, fluff_scale: float = FLUFF_SCALE,
                 skip_ms: float | None = None, chgroup: int = C.HIZOOM_CHGROUP, cn: int = C.HIZOOM_CN,
                 fada_header: dict | None = None, n_host_buffers: int = N_HOST_BUFFERS) -> None:
        self.device = torch.device(device)
        self.control = control
        self.nant, self.chan_lo, self.nchan, self.m = int(nant), int(chan_lo), int(nchan), int(m)
        self.nblk_int, self.npkt, self.ntpp, self.nvpol = int(nblk_int), int(npkt), int(ntpp), int(nvpol)
        self.npol = 2                                   # XX, YY only
        self.nt = self.npkt * self.ntpp                 # samples per block per channel
        if self.nt % self.m:
            raise ValueError(f"{self.nt} samples per block not divisible by M={self.m}")
        self.nspec = self.nt // self.m                  # fine spectra per block (128)
        self.nbls = self.nant * (self.nant + 1) // 2
        self.nfine = self.nchan * self.m
        self.spool_dir = Path(spool_dir)
        self.fluff_scale = float(fluff_scale)
        if skip_ms is None:
            try:
                skip_ms = float(os.environ.get("DSART_HIZOOM_SKIP_MS", DEFAULT_SKIP_MS))
            except ValueError:
                skip_ms = DEFAULT_SKIP_MS
        self.skip_ms = float(skip_ms)
        self.chgroup, self.cn = int(chgroup), int(cn)
        hdr = fada_header or {}
        self._hdr = {str(k): str(v).strip() for k, v in hdr.items() if k != "__RAW_HEADER__"}
        self.stats = HiZoomStats()
        self.fused = False
        self._cuda = self.device.type == "cuda"

        # baseline gather (bada order) -- the same construction as slow_corr_kernel.upper_tri_indices
        a_idx = np.concatenate([np.full(a + 1, a, np.int64) for a in range(self.nant)])
        b_idx = np.concatenate([np.arange(a + 1, dtype=np.int64) for a in range(self.nant)])
        self.a_idx, self.b_idx = a_idx, b_idx
        self._flat = torch.as_tensor(b_idx * self.nant + a_idx, device=self.device)
        mm = np.arange(self.m)
        self._ramp = torch.as_tensor(np.exp(-1j * np.pi * mm / self.m).astype(np.complex64),
                                     device=self.device).view(1, 1, 1, self.m, 1)
        # coarse-channel centres for the time-varying fringe-stop (dsamfs label convention)
        self._fc_hz = C.coarse_centre_hz(np.arange(self.chan_lo, self.chan_lo + self.nchan))

        # state
        self._active = False
        self._acc: torch.Tensor | None = None          # the buffer the main stream accumulates into
        self._accs: list | None = None                 # double buffer: one accumulating, one being read out
        self._ai = 0
        self._acc_ev: list = [None, None]              # side-stream "read out + zeroed" event per buffer
        # stored fine index j' (sky freq descending) -> raw FFT bin: fftshift then reverse
        self._jperm = torch.as_tensor([(self.m - 1 - jj + self.m // 2) % self.m for jj in range(self.m)],
                                      dtype=torch.long, device=self.device)
        self._x: torch.Tensor | None = None
        self._phasor: torch.Tensor | None = None
        self._table: FsTable | None = None
        self._run_id = ""
        self._n_run = 0
        self._int_open = False
        self._int_block_first = -1
        self._int_nblocks = 0
        self._ev_pending: list = []
        self._git = _git_rev()
        self._t_first_block_unix: float | None = None

        # pinned host buffers + spool thread (created lazily on first activation)
        self._free: queue.Queue = queue.Queue()
        self._n_host_buffers = int(n_host_buffers)
        self._jobs: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._d2h_stream = torch.cuda.Stream(device=self.device) if self._cuda else None
        self._written_runs: set[str] = set()

    # ---------------------------------------------------------------------------------------------------------------
    # public (main thread)
    # ---------------------------------------------------------------------------------------------------------------
    def warmup(self, real_v: torch.Tensor, imag_v: torch.Tensor) -> None:
        """Build cuFFT plans + cuBLAS handles on a dummy block (only if the zoom is ON at start-up)."""
        if self.fused or not self.control.enabled:
            return
        try:
            self._ensure_buffers()
            v = self._block_vis(real_v, imag_v)
            del v
            if self._cuda:
                torch.cuda.synchronize(self.device)
        except Exception as exc:  # noqa: BLE001
            self._fuse(f"warmup failed: {exc!r}")

    def on_block(self, real_v: torch.Tensor, imag_v: torch.Tensor, block_idx: int,
                 last_block_ms: float | None = None) -> None:
        """Process one fada block. Never raises; never blocks on I/O."""
        if self.fused:
            return
        if self._t_first_block_unix is None:
            self._t_first_block_unix = time.time() - block_idx * C.TSAMP_BLOCK_S
        try:
            self._harvest_timing()
            if not self.control.enabled:
                if self._active:
                    self._deactivate("disabled via etcd")
                return
            k = int(block_idx) % self.nblk_int
            if not self._active:
                if k != 0:
                    return                   # start on an integration boundary
                self._activate()
            if k == 0:
                if self._int_open:
                    self._finish_integration()
                self._maybe_adopt_table()
                self._int_open = True
                self._int_block_first = int(block_idx)
                self._int_nblocks = 0
            elif not self._int_open:
                return
            elif int(block_idx) - self._int_block_first >= self.nblk_int:
                # missed the boundary block (dropped fada page): close the old one, wait for the next boundary
                self._finish_integration()
                return
            if last_block_ms is not None and last_block_ms > self.skip_ms:
                self.stats.n_blocks_skipped += 1
                if self.stats.n_blocks_skipped in (1, 10, 100) or self.stats.n_blocks_skipped % 1000 == 0:
                    LOG.warning("hizoom: skipped %d block(s): previous block took %.1f ms > %.0f ms",
                                self.stats.n_blocks_skipped, last_block_ms, self.skip_ms)
            else:
                self._accumulate(real_v, imag_v, k)
            if k == self.nblk_int - 1:
                self._finish_integration()
        except Exception as exc:  # noqa: BLE001
            self._fuse(f"on_block({block_idx}) failed: {exc!r}")

    def close(self, timeout_s: float = 15.0) -> None:
        """Drop any partial integration; let the spool thread finish what it has (bounded wait)."""
        try:
            self.control.stop()
            if self._int_open and self._int_nblocks:
                self.stats.n_int_partial_dropped += 1
            self._int_open = False
            if self._thread is not None:
                self._jobs.put(None)
                self._thread.join(timeout=timeout_s)
        except Exception:  # noqa: BLE001
            LOG.exception("hizoom: close failed (ignored)")

    def summary(self) -> dict[str, Any]:
        s = self.stats
        ms = np.asarray(s.zoom_ms[-2000:], dtype=float)
        return {
            "hizoom_int_emitted": s.n_int_emitted,
            "hizoom_int_dropped": s.n_int_dropped,
            "hizoom_int_partial_dropped": s.n_int_partial_dropped,
            "hizoom_blocks_summed": s.n_blocks_summed,
            "hizoom_blocks_skipped": s.n_blocks_skipped,
            "hizoom_spool_written": s.n_spool_written,
            "hizoom_spool_dropped": s.n_spool_dropped,
            "hizoom_fused": s.fused,
            "hizoom_fuse_reason": s.fuse_reason,
            "hizoom_gpu_ms_p50": float(np.median(ms)) if ms.size else float("nan"),
            "hizoom_gpu_ms_max": float(ms.max()) if ms.size else float("nan"),
        }

    # ---------------------------------------------------------------------------------------------------------------
    # internals: GPU
    # ---------------------------------------------------------------------------------------------------------------
    def _ensure_buffers(self) -> None:
        if self._x is None:
            self._x = torch.empty((self.nchan, self.npol, self.npkt, self.ntpp, self.nant), dtype=torch.complex64,
                                  device=self.device)
        if self._accs is None:
            self._accs = [torch.zeros((self.nchan, self.npol, self.m, self.nbls), dtype=torch.complex64,
                                      device=self.device) for _ in range(2)]
            self._ai = 0
            self._acc = self._accs[0]
            self._acc_ev = [None, None]
        if self._free.qsize() == 0 and self._thread is None:
            for _ in range(self._n_host_buffers):
                h = torch.empty((self.nbls, self.nfine, self.npol, 2), dtype=torch.float16,
                                pin_memory=self._cuda)
                self._free.put(h)
            self._thread = threading.Thread(target=self._spool_loop, name="hizoom-spool", daemon=True)
            self._thread.start()

    def _activate(self) -> None:
        self._ensure_buffers()
        for a in self._accs:
            a.zero_()
        self._active = True
        self._int_open = False
        LOG.info("hizoom: ACTIVE (local channels %d..%d, %d fine, %d baselines, %d-block integrations)",
                 self.chan_lo, self.chan_lo + self.nchan - 1, self.nfine, self.nbls, self.nblk_int)

    def _deactivate(self, why: str) -> None:
        if self._int_open and self._int_nblocks:
            self.stats.n_int_partial_dropped += 1
        self._int_open = False
        self._active = False
        # free the big GPU buffers (memory returns to torch's cache, reused by corr_slow)
        self._x = None
        self._acc = None
        self._accs = None
        self._phasor = None
        self._table = None
        LOG.info("hizoom: INACTIVE (%s)", why)

    def _maybe_adopt_table(self) -> None:
        tab = self.control.table
        if tab is self._table:
            return
        self._table = tab
        self._n_run += 1
        grid = "none" if tab.dec_grid_deg is None else f"{tab.dec_grid_deg:+.2f}"
        self._run_id = f"{os.getpid()}_{self._n_run:03d}_dec{grid}"
        if tab.bw_diff_m is None:
            self._phasor = None
        else:
            bwd = torch.as_tensor(tab.bw_diff_m, dtype=torch.float64, device=self.device)        # (K, nbls)
            fc = torch.as_tensor(self._fc_hz, dtype=torch.float64, device=self.device)          # (nchan,)
            ph = (-2.0 * math.pi / C.C_M_S) * fc.view(1, -1, 1) * bwd.view(bwd.shape[0], 1, -1)  # (K, nchan, nbls)
            ph32 = ph.to(torch.float32)
            self._phasor = torch.polar(torch.ones_like(ph32), ph32)
            del bwd, fc, ph
        LOG.info("hizoom: run %s, fringe-stop table %s", self._run_id, tab.path or "NONE")

    def _block_vis(self, real_v: torch.Tensor, imag_v: torch.Tensor) -> torch.Tensor:
        """(nchan, npol, m, nbls) complex64 fine visibilities of ONE block (sum over its spectra), raw FFT order."""
        c0, c1 = self.chan_lo, self.chan_lo + self.nchan
        re = real_v[c0:c1, :, : self.npol]          # (c, t, p, pkt, a)
        im = imag_v[c0:c1, :, : self.npol]
        x = self._x                                   # (c, p, pkt, t, a)
        x.real.copy_(re.permute(0, 2, 3, 1, 4))
        x.imag.copy_(im.permute(0, 2, 3, 1, 4))
        xv = x.view(self.nchan, self.npol, self.nspec, self.m, self.nant)   # time = s*M + m
        xv.mul_(self._ramp)                                                 # half-bin twist (x is scratch)
        f = torch.fft.fft(xv, dim=3)                                        # (c, p, s, k, a)
        fp = f.permute(0, 1, 3, 4, 2)                                       # (c, p, k, a, s)
        v = torch.matmul(fp.conj(), fp.transpose(-1, -2))                   # (c, p, k, a, a): V[i,l]=sum conj(X_i) X_l
        del f, fp
        return v.reshape(self.nchan, self.npol, self.m, self.nant * self.nant).index_select(-1, self._flat)

    def _accumulate(self, real_v: torch.Tensor, imag_v: torch.Tensor, k: int) -> None:
        ev0 = ev1 = None
        if self._cuda:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        vg = self._block_vis(real_v, imag_v)
        if self._phasor is not None:
            vg.mul_(self._phasor[k].view(self.nchan, 1, 1, self.nbls))
        self._acc.add_(vg)
        del vg
        self._int_nblocks += 1
        self.stats.n_blocks_summed += 1
        if ev1 is not None:
            ev1.record()
            self._ev_pending.append((ev0, ev1))

    def _harvest_timing(self) -> None:
        keep = []
        for ev0, ev1 in self._ev_pending:
            if ev1.query():
                self.stats.zoom_ms.append(ev0.elapsed_time(ev1))
            else:
                keep.append((ev0, ev1))
        self._ev_pending = keep[-8:]
        if len(self.stats.zoom_ms) > 4000:
            del self.stats.zoom_ms[:2000]

    def _finish_integration(self) -> None:
        n = self._int_nblocks
        block_first = self._int_block_first
        self._int_open = False
        self._int_nblocks = 0
        if n == 0:
            return
        try:
            host = self._free.get_nowait()
        except queue.Empty:
            self.stats.n_int_dropped += 1
            LOG.warning("hizoom: no free host buffer (spool thread behind); dropped integration at block %d "
                        "(%d dropped so far)", block_first, self.stats.n_int_dropped)
            self._acc.zero_()
            return
        scale = 1.0 / (n * self.nspec * self.fluff_scale ** 2)
        acc = self._acc
        nxt = self._ai ^ 1
        ev = None
        if self._cuda:
            # Read-out on the side stream so it overlaps the next blocks' main-stream work: the main stream
            # switches to the other accumulator at once (waiting only for ITS read-out, 96 blocks ago).
            main = torch.cuda.current_stream(self.device)
            side = self._d2h_stream
            side.wait_stream(main)
            with torch.cuda.stream(side):
                h16 = self._readout(acc, scale)
                host.copy_(h16, non_blocking=True)
                acc.zero_()
                ev = torch.cuda.Event()
                ev.record(side)
                del h16
            acc.record_stream(side)
            self._acc_ev[self._ai] = ev
            if self._acc_ev[nxt] is not None:
                main.wait_event(self._acc_ev[nxt])
        else:
            host.copy_(self._readout(acc, scale))
            acc.zero_()
        self._ai = nxt
        self._acc = self._accs[nxt]
        tab = self._table if self._table is not None else no_table(None, self.nant)
        meta = {
            "block_first": int(block_first),
            "n_blocks": int(n),
            "n_spectra": int(n * self.nspec),
        }
        self._jobs.put(_Job(host=host, event=ev, meta=meta, table=tab, run_id=self._run_id))
        self.stats.n_int_emitted += 1
        if self.stats.n_int_emitted in (1, 2, 10) or self.stats.n_int_emitted % 100 == 0:
            ms = np.asarray(self.stats.zoom_ms[-96:], dtype=float)
            LOG.info("hizoom: integration %d queued (block_first=%d, n_blocks=%d); zoom GPU ms p50=%.1f max=%.1f; "
                     "skipped=%d dropped=%d", self.stats.n_int_emitted, block_first, n,
                     float(np.median(ms)) if ms.size else float("nan"), float(ms.max()) if ms.size else float("nan"),
                     self.stats.n_blocks_skipped, self.stats.n_int_dropped)

    def _readout(self, acc: torch.Tensor, scale: float) -> torch.Tensor:
        """(nbls, nfine, npol, 2) float16 in stored order: mean per spectrum in level^2 (scaled in fp32 first)."""
        sel = acc.index_select(2, self._jperm)                              # (c, p, j_stored, bls)
        sel.mul_(scale)
        out = torch.empty((self.nbls, self.nchan, self.m, self.npol, 2), dtype=torch.float16, device=acc.device)
        out.copy_(torch.view_as_real(sel).permute(3, 0, 2, 1, 4))          # (bls, c, j_stored, p, re/im)
        return out.view(self.nbls, self.nfine, self.npol, 2)

    def _fuse(self, reason: str) -> None:
        self.fused = True
        self.stats.fused = True
        self.stats.fuse_reason = reason
        LOG.exception("hizoom: FUSED for the rest of this process: %s", reason)
        try:
            self._x = None
            self._acc = None
            self._accs = None
            self._phasor = None
        except Exception:  # noqa: BLE001
            pass

    # ---------------------------------------------------------------------------------------------------------------
    # internals: spool thread
    # ---------------------------------------------------------------------------------------------------------------
    def _spool_loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                if job.event is not None:
                    job.event.synchronize()
                self._write_spool(job)
            except Exception:  # noqa: BLE001
                self.stats.n_spool_dropped += 1
                LOG.exception("hizoom: spool write failed (integration dropped)")
            finally:
                self._free.put(job.host)

    def _pending_markers(self) -> int:
        try:
            return sum(1 for e in os.scandir(self.spool_dir) if e.name.startswith("int_") and e.name.endswith(".json"))
        except FileNotFoundError:
            return 0

    def _write_run_file(self, job: _Job) -> str:
        path = self.spool_dir / f"run_{job.run_id}.npz"
        if job.run_id not in self._written_runs or not path.exists():
            tmp = self.spool_dir / f".run_{job.run_id}.tmp.npz"
            np.savez(tmp, bw_mid_m=np.asarray(job.table.bw_mid_m, dtype=np.float64),
                     antenna_order=np.asarray(job.table.antenna_order, dtype=np.int64),
                     a_idx=self.a_idx, b_idx=self.b_idx)
            os.replace(tmp, path)
            self._written_runs.add(job.run_id)
        return str(path)

    def _write_spool(self, job: _Job) -> None:
        self.spool_dir.mkdir(parents=True, exist_ok=True)
        nbytes = job.host.numel() * 2
        if self._pending_markers() > MAX_PENDING:
            self.stats.n_spool_dropped += 1
            LOG.warning("hizoom: > %d spool markers pending (writer behind/absent); dropped integration "
                        "(%d so far)", MAX_PENDING, self.stats.n_spool_dropped)
            return
        if shutil.disk_usage(self.spool_dir).free < 3 * nbytes:
            self.stats.n_spool_dropped += 1
            LOG.warning("hizoom: %s nearly full; dropped integration", self.spool_dir)
            return
        mjd0, armed, tsrc = self.control.start_time(self._t_first_block_unix or time.time())
        bf = job.meta["block_first"]
        t_unix = (mjd0 - _MJD_UNIX_EPOCH) * 86400.0 + bf * C.TSAMP_BLOCK_S
        seq = int(math.floor(t_unix / (self.nblk_int * C.TSAMP_BLOCK_S)))
        run_file = self._write_run_file(job)
        stem = f"int_{seq:08d}"
        npy = self.spool_dir / f"{stem}.npy"
        tmp = self.spool_dir / f".{stem}.npy.tmp"
        with open(tmp, "wb") as fh:
            np.save(fh, job.host.numpy())
        os.replace(tmp, npy)
        tab = job.table
        marker = {
            "seq": seq,
            "mjd_start": mjd0,
            "armed_mjd": armed,
            "time_source": tsrc,
            "utc_start": mjd_to_iso(mjd0),
            "fada_header_utc_start": self._hdr.get("UTC_START", ""),
            "fada_header": self._hdr,
            "block_first": bf,
            "n_blocks": job.meta["n_blocks"],
            "n_spectra": job.meta["n_spectra"],
            "tsamp_block_s": C.TSAMP_BLOCK_S,
            "nblk_int": self.nblk_int,
            "cn": self.cn,
            "chgroup": self.chgroup,
            "chan_lo": self.chan_lo,
            "nchan": self.nchan,
            "m": self.m,
            "shape": [self.nbls, self.nfine, self.npol, 2],
            "fine_order": C.FINE_ORDER,
            "units": C.UNITS,
            "quant_floor_auto": C.QUANT_FLOOR_AUTO,
            "dec_deg": tab.dec_deg,
            "dec_grid_deg": tab.dec_grid_deg,
            "fstable": os.path.basename(tab.path) if tab.path else "",
            "run_file": run_file,
            "fringestop": tab.fringestop,
            "producer_git": self._git,
            "written_unix": time.time(),
        }
        jtmp = self.spool_dir / f".{stem}.json.tmp"
        with open(jtmp, "w") as fh:
            json.dump(marker, fh)
        os.replace(jtmp, self.spool_dir / f"{stem}.json")
        self.stats.n_spool_written += 1
