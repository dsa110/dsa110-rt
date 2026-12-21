"""Slow correlator service entry (M2; plan §8 lines 2161-2177).

Reads `fada` PSRDADA blocks, runs the slow correlator kernel, writes
`bada` PSRDADA blocks. Designed to run as `dsart-corr-slow@<host>`.

Per D2 (revised 2026-05-04) + D17 (2026-05-05) in M2_PLAN_FIXES.md:
the production deployment runs WITHOUT calibration — slow visibilities
are deliberately uncalibrated so the user can derive cal solutions
downstream. The optional ``--apply-cal <path>`` flag (off by default)
loads a legacy ``beamformer_weights_*.dat`` blob (see
:mod:`dsart.cal.bf_weights`) and applies per-(ant, ch_coarse, pol)
complex gain to voltages BEFORE the GEMM. Used only for testing —
e.g. the M2 voltage-fixture imaging DoD (Chunk 6 Phase C). Two cal
modes are supported (``--cal-mode``):

  * ``phase`` (default): phase-only — divides each gain by its
    magnitude before apply. Mirrors bfCorr's `wnorm` step
    (`bfCorr.cu:1138-1142`). Stays in **fp16** end-to-end (|G|=1
    keeps the GEMM safely below fp16's 6.5e4 ceiling), so tensor
    cores remain engaged. This is the headline D17 test.
  * ``full``: full complex gain — preserves amplitude calibration.
    Slow vis become ``V_cal_ij = G_i^* G_j V_raw_ij``. Real bfCorr
    cals can hit |G|>5000 → squared visibilities easily overflow
    fp16, so this path **routes through fp32** (no tensor cores;
    ~10× slower per block but still well within offline budgets).

A safety-valve ``--cal-pol-swap`` flips the cal pol axis if the
voltage data is recorded in `[A, B]` order while cal is `[B, A]`
(default DSA-110 convention is matched: both are `[B, A]`).

Per D13: this module runs in the `dsa110-rt` conda env (depends on
`torch` + `psrdada-python`; does NOT depend on `dsacalib` / `dsamfs`
/ `casacore`).

Per R12 mitigation (Subagent B): writes the `bada` header ONCE at
service startup (mirrored from the first `fada` header) rather than
per-block, to avoid filling the bada header ring if downstream
`meridian_fringestop` does not drain headers from the bada ring. The
data-block timing is propagated implicitly via `markFilled()` ordering.

Optional cross-hand ring (Stokes V search, 2026-12): ``--xada-key cada``
also writes [XY, YX] (``--xada-products cross``) or a copy of [XX, YY]
(``parallel``) into a second ring, one block per bada block, behind a
one-way fuse that cannot stall this process (see :class:`XadaOutput`).
Without ``--xada-key`` nothing changes.

CLI:

    python -m dsart.services.corr_slow_compute \\
        [--fada-key fada] [--bada-key bada] [--device auto] [--max-blocks N]
        [--xada-key cada [--xada-products cross|parallel]]

`--max-blocks` is for benching / smoke-tests; production uses the
default of unlimited (run until fada EOD).
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dsart.cal.bf_weights import (
    load_bf_weights,
    maybe_swap_pol,
    normalize_phase_only,
    upsample_coarse_to_fine,
)
from dsart.common.config_loader import load
from dsart.services.fada_read import next_fada_page
from dsart.common.constants import (
    BADA_BYTES_PER_INTEGRATION,
    FADA_BYTES_PER_BLOCK,
)
from dsart.services.slow_corr_kernel import (
    SlowCorrKernel,
    apply_cal_split,
    make_cal_broadcast_tensors,
    pack_bada_block,
    unpack_int4_split,
)

LOG = logging.getLogger("corr_slow_compute")

DEFAULT_CONFIG_PATH = Path("/home/ubuntu/proj/dsa110-rt/configs/config_corr.yaml")


def _key_to_int(key_str: str) -> int:
    """4-char buffer key string → DADA hex int (mirror dsamfs.routines)."""
    if len(key_str) != 4:
        raise ValueError(f"buffer key must be 4 chars, got {key_str!r}")
    return int(f"0x{key_str}", 16)


def _pick_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _load_buffer_sizes(cfg_path: Path) -> tuple[int, int]:
    """Return (fada_bytes_per_block, bada_bytes_per_block) from yaml."""
    cfg = load(cfg_path)
    bufs = cfg.get("buffers", {})
    return (
        int(bufs["fada"]["bytes_per_block"]),
        int(bufs["bada"]["bytes_per_block"]),
    )


class _StopRequested(Exception):
    """Raised by SIGTERM / SIGINT handler to break the main loop."""


def _install_signals(state: dict[str, Any]) -> None:
    def handle(signum, _frame):
        LOG.info("received signal %d, requesting stop", signum)
        state["stop"] = True
    signal.signal(signal.SIGTERM, handle)
    signal.signal(signal.SIGINT, handle)


def _build_cal_tensors(
    cal_path: Path,
    *,
    cal_mode: str,
    cal_pol_swap: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Load + prep cal blob → broadcast-ready torch tensors. Returns
    `(cal_real, cal_imag, info_dict)`. The info dict carries logging
    metadata (file size, n_flagged, magnitude summary)."""
    bfw = load_bf_weights(cal_path)
    LOG.info("loaded cal blob %s: %d flagged cells, mag p50=%.3g p99=%.3g max=%.3g",
             bfw.source_path, bfw.n_flagged,
             bfw.magnitude_summary["mag_p50"],
             bfw.magnitude_summary["mag_p99"],
             bfw.magnitude_summary["mag_max"])
    gains = bfw.gains                                       # (96, 48, 2) complex64
    if cal_mode == "phase":
        gains = normalize_phase_only(gains)
    elif cal_mode != "full":
        raise ValueError(f"--cal-mode must be full|phase, got {cal_mode!r}")
    gains = maybe_swap_pol(gains, swap=cal_pol_swap)
    gains_fine = upsample_coarse_to_fine(gains)             # (96, 384, 2)
    cal_real, cal_imag = make_cal_broadcast_tensors(
        gains_fine, device=device, dtype=dtype,
    )
    info = {
        "cal_path": str(bfw.source_path),
        "cal_mode": cal_mode,
        "cal_pol_swap": cal_pol_swap,
        "n_flagged": bfw.n_flagged,
        **{f"cal_{k}": v for k, v in bfw.magnitude_summary.items()},
    }
    return cal_real, cal_imag, info


# ---------------------------------------------------------------------------
# Optional RFI flagging on the slow path (M7.7)
# ---------------------------------------------------------------------------
#
# The slow correlator has always run unflagged: slow visibilities are
# emitted deliberately raw so cal solutions can be derived downstream
# (D2/D17). Flagging here is opt-in, off by default, and toggleable at
# runtime from the dashboard's Control tab, because turning it on
# changes what every downstream calibration sees.
#
# Two things differ from the fast path:
#
#   1. The array-burst detector runs ARMED here, not in monitor mode.
#      Slow visibilities are not searched for FRBs, so the one risk
#      that keeps it monitor-only on the fast path does not apply.
#   2. A Galactic HI guard band is carved out that no detector may
#      flag. On the fast path, excising HI is correct; on the slow
#      path it would be throwing away the science. See dsart.rfi.
#      hi_guard for the measurement that motivated this.

#: etcd key carrying the fleet-wide slow-path flagging state. Written
#: by the dashboard Control tab, polled here.
SLOW_RFI_ETCD_KEY: str = "/cnf/corr_slow_rfi"

#: How often the background poller re-reads the etcd key.
SLOW_RFI_POLL_S: float = 5.0


@dataclass
class SlowRfiSettings:
    """Runtime-toggleable slow-path flagging state."""

    enabled: bool = False
    array_burst_mode: str = "flag"
    hi_guard: bool = True

    @classmethod
    def from_payload(
        cls, payload: Any, *, current: "SlowRfiSettings",
    ) -> "SlowRfiSettings":
        """Parse an etcd payload, keeping current values for anything
        absent or malformed. A bad payload must never be able to turn
        flagging ON by accident, so `enabled` is only honoured when it
        is a real bool."""
        if not isinstance(payload, dict):
            return current
        enabled = payload.get("enabled")
        mode = payload.get("array_burst_mode")
        hi = payload.get("hi_guard")
        return cls(
            enabled=(
                bool(enabled) if isinstance(enabled, bool) else current.enabled
            ),
            array_burst_mode=(
                str(mode) if mode in ("off", "monitor", "flag")
                else current.array_burst_mode
            ),
            hi_guard=bool(hi) if isinstance(hi, bool) else current.hi_guard,
        )


class SlowRfiControl:
    """Background etcd poller for the slow-path flagging toggle.

    A daemon thread, not an etcd watch: the main loop is a real-time
    consumer of a PSRDADA ring, and a poll that can be wrapped in a
    try/except and simply skipped is easier to reason about than a
    watch callback that can raise from library internals. Five-second
    latency on a manual operator toggle is irrelevant.

    The main loop only ever reads :attr:`settings`, which is replaced
    atomically (a dataclass rebind, not a mutation).
    """

    def __init__(
        self,
        *,
        initial: SlowRfiSettings,
        key: str = SLOW_RFI_ETCD_KEY,
        poll_s: float = SLOW_RFI_POLL_S,
        store: Any | None = None,
    ) -> None:
        self.settings = initial
        self._key = key
        self._poll_s = float(poll_s)
        self._store = store
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._n_polls = 0
        self._n_errors = 0

    def start(self) -> None:
        if self._store is None:
            try:
                from dsautils.dsa_store import DsaStore
                self._store = DsaStore()
            except Exception:  # noqa: BLE001
                LOG.warning(
                    "slow-RFI control: etcd unavailable; the toggle at "
                    "%s will not be honoured (staying with %s)",
                    self._key, self.settings,
                )
                return
        self.poll_once()
        self._thread = threading.Thread(
            target=self._loop, name="slow-rfi-control", daemon=True,
        )
        self._thread.start()
        LOG.info(
            "slow-RFI control: polling %s every %.1fs", self._key, self._poll_s,
        )

    def stop(self) -> None:
        self._stop.set()

    def poll_once(self) -> None:
        if self._store is None:
            return
        self._n_polls += 1
        try:
            payload = self._store.get_dict(self._key)
        except Exception:  # noqa: BLE001
            self._n_errors += 1
            if self._n_errors <= 3 or self._n_errors % 100 == 0:
                LOG.warning(
                    "slow-RFI control: etcd read of %s failed (%d/%d); "
                    "keeping %s", self._key, self._n_errors, self._n_polls,
                    self.settings,
                )
            return
        new = SlowRfiSettings.from_payload(payload, current=self.settings)
        if new != self.settings:
            LOG.info(
                "slow-RFI control: %s -> %s (from %s)",
                self.settings, new, self._key,
            )
            self.settings = new

    def _loop(self) -> None:
        while not self._stop.wait(self._poll_s):
            self.poll_once()


class SkWarmup:
    """Populates the SK Monte-Carlo threshold cache off the hot path.

    :func:`dsart.rfi.sk._mc_sk_thresholds` draws a ``(1e6, M)``
    float64 array — **32.8 GB at M = 4096** — so the first block that
    flags is a multi-minute, multi-gigabyte event, not the "<100 ms
    per M" the docstring there claims.

    ``corr_fast`` absorbs this in its pre-sentinel dummy-block warmup.
    ``corr_slow`` cannot: flagging here is normally OFF at startup and
    may be switched on hours later from the Control tab. Paying it
    inline would stall the block loop long enough to fill ``fada``
    (70 blocks = 9.4 s), and fada back-pressure reaches the SNAPs.

    So: warm in a daemon thread, and hold off flagging until it is
    done. A few unflagged blocks at the moment the toggle is flipped
    is a far better failure mode than dropped UDP packets.

    Note the memory as well as the time — ``corr_slow`` and
    ``corr_fast`` share a node, so an unconditional warm at startup
    would have both processes reaching for 33 GB at once.
    """

    def __init__(self) -> None:
        self.ready = threading.Event()
        self._started = False
        self._t_start: float | None = None

    def ensure(self) -> None:
        """Kick off the warm-up once; cheap and idempotent after that."""
        if self._started:
            return
        self._started = True
        self._t_start = time.monotonic()
        LOG.info(
            "slow-RFI: warming the SK threshold cache in the background "
            "(Monte-Carlo, tens of GB transiently); flagging starts when "
            "it completes"
        )
        threading.Thread(
            target=self._run, name="slow-rfi-sk-warm", daemon=True,
        ).start()

    def wait(self, timeout: float | None = None) -> bool:
        return self.ready.wait(timeout)

    def _run(self) -> None:
        try:
            from dsart.rfi.autos import DEFAULT_M_VALUES
            from dsart.rfi.sk import sk_thresholds
            for m in DEFAULT_M_VALUES:
                sk_thresholds(int(m))
            LOG.info(
                "slow-RFI: SK thresholds ready for M=%s in %.1fs",
                list(DEFAULT_M_VALUES),
                time.monotonic() - (self._t_start or time.monotonic()),
            )
        except Exception:  # noqa: BLE001
            # Set ready anyway: flag_block is wrapped in the loop, so a
            # failure there is contained, and blocking forever would
            # silently disable a feature the operator turned on.
            LOG.exception(
                "slow-RFI: SK threshold warm-up failed; the first "
                "flagged block will pay the cost inline"
            )
        finally:
            self.ready.set()


def build_slow_flagger(
    *,
    device: torch.device,
    chgroup: int,
    flagants_path: Path | None,
    array_burst_mode: str,
    cal_path: Path | None,
) -> tuple[Any | None, Any]:
    """Construct the slow-path RFIFlagger, or ``(None, None)``.

    Returns ``(flagger, hi_guard_mask)`` where ``hi_guard_mask`` is a
    bool torch tensor ``[NCHAN]``, True for channels the guard
    protects.

    Failures here are logged and swallowed: the slow correlator must
    keep producing visibilities even if the flagger cannot be built.
    """
    try:
        from dsart.rfi import RFIFlagger
        from dsart.rfi.hi_guard import describe_hi_guard, hi_guard_channels
        from dsart.services.corr_fast_integration import (
            _build_array_burst_detector,
            FastIntegrationConfig,
            load_antpos_from_cal_blob,
            load_station_numbers_for_cal,
        )
    except Exception:  # noqa: BLE001
        LOG.exception("slow-RFI: imports failed; flagging DISABLED")
        return (None, None)

    guard_np = hi_guard_channels(int(chgroup))
    guard = torch.as_tensor(guard_np, dtype=torch.bool, device=device)
    LOG.info("slow-RFI: %s", describe_hi_guard(int(chgroup)))

    detector = None
    if array_burst_mode != "off" and cal_path is not None:
        try:
            antpos_e, antpos_n, _ = load_antpos_from_cal_blob(cal_path)
            stations = load_station_numbers_for_cal(cal_path)
            cfg = FastIntegrationConfig(
                chgroup=int(chgroup), obs_dec_rad=0.0,
                rfi_array_burst_mode=array_burst_mode,
            )
            detector = _build_array_burst_detector(
                cfg, antpos_e=antpos_e, antpos_n=antpos_n,
                station_numbers=stations, device=device,
            )
        except Exception:  # noqa: BLE001
            LOG.exception(
                "slow-RFI: array-burst detector unavailable; the "
                "per-antenna chain will still run"
            )
            detector = None
    elif array_burst_mode != "off":
        LOG.warning(
            "slow-RFI: --array-burst needs antenna positions, which come "
            "from the cal blob; pass --antpos-cal. Running the "
            "per-antenna chain only."
        )

    try:
        kw: dict[str, Any] = {
            "flagants_path": flagants_path,
            "device": device,
        }
        if detector is not None:
            kw["array_burst"] = detector
            kw["array_burst_mode"] = array_burst_mode
        flagger = RFIFlagger(**kw)
    except Exception:  # noqa: BLE001
        LOG.exception("slow-RFI: RFIFlagger construction failed; DISABLED")
        return (None, guard)
    LOG.info(
        "slow-RFI: flagger ready (array-burst %s)",
        array_burst_mode if detector is not None else "unavailable",
    )
    return (flagger, guard)


def apply_hi_guard_(
    mask: torch.Tensor,
    guard: torch.Tensor | None,
) -> torch.Tensor:
    """Clear the guarded channels from a ``[NANTS, NCHAN, NPOL]`` mask.

    In place. ``guard`` is ``[NCHAN]`` bool, True = protected.
    """
    if guard is None or not bool(guard.any()):
        return mask
    mask[:, guard, :] = False
    return mask


def apply_hi_guard_time_(
    time_mask: torch.Tensor | None,
    guard: torch.Tensor | None,
) -> torch.Tensor | None:
    """Same, for the array-burst ``[n_acc, NCHAN, NPOL]`` mask."""
    if time_mask is None or guard is None or not bool(guard.any()):
        return time_mask
    time_mask[:, guard, :] = False
    return time_mask


# ---------------------------------------------------------------------------
# Optional cross-hand ring (xada) with a one-way fuse (Stokes V search)
# ---------------------------------------------------------------------------
#
# --xada-key writes a second visibility ring, one block per bada block, of
# the same size: [XY, YX] (``--xada-products cross``, the default) or a
# copy of [XX, YY] (``parallel``, for the one-off consistency test against
# the production file). Its reader is a second, casa38, dsamfs
# fringe-stopper (tools/ops/meridian_fringestop_rt.py --xpol).
#
# The xada reader must NEVER be able to stall this process: corr_slow is
# one of fada's three readers, so a stall here back-pressures merge and
# drops SNAP packets. psrdada-python's Writer.getNextPage() can block in
# ipcbuf_get_next_write and the Cython call does not release the GIL, so
# neither a blocking call on the main thread nor one on a helper thread
# is acceptable. Instead, before every call that could wait, the writer
# evaluates psrdada's own wait condition without waiting
# (:class:`DadaRingProbe`). From psrdada src/ipcbuf.c:
#
#   * ipcbuf_get_next_write: bufnum = w_buf_next % nbufs; while
#     count[bufnum] > 0: semop(CLEAR[r], -1) for every reader r (BLOCKS
#     while CLEAR[r] == 0); count[bufnum]--. count[] lives in the ring's
#     sync shm segment right after ipcsync_t and is raised by
#     mark_filled; CLEAR[r] is raised by reader r's mark_cleared. So the
#     first nbufs writes never wait and later ones need one CLEAR per
#     reader.
#   * the first get_next_write after lock_write calls enable_sod:
#     semop(SODACK[r], -1) for every reader (8 on a fresh ring).
#   * mark_filled with nbytes < bufsz (a header, or EOD) does
#     semop(EODACK[r], -1) for every reader (8 on a fresh ring).
#   * lock_write: semop(connect WRITE, -1) (1 = free).
#
# The probe reads count[] / w_buf_next from the sync segment (attached
# read-only) and the semaphores with semctl(GETVAL): pure reads that
# cannot block. This process is the ring's only writer (the only one
# that decrements those semaphores or advances w_buf_next), so a "would
# not wait" answer obtained just before the call stays true through it.
#
# The first time a write WOULD wait the writer FUSES: it stops writing
# xada for the rest of the run, logs one ERROR and touches a sentinel
# file. It never resumes, because dsamfs derives every data timestamp
# from the start time plus a frame counter, so a skipped block would
# silently shift every later timestamp. Any exception on the xada path
# fuses it the same way; the bada / fada path is never touched.

#: psrdada ipcbuf semaphore indices (ipcbuf.h) and Linux IPC constants.
_IPCBUF_WRITE = 0          # connect set: writer lock (1 = free)
_IPCBUF_SODACK = 0         # per-reader data set
_IPCBUF_EODACK = 1
_IPCBUF_CLEAR = 3
_IPCBUF_READERS_MAX = 8
_IPCBUF_XFERS = 8
_IPCBUF_KEY_INCREMENT = 0x10000    # ipcbuf.c key_increment
_SEM_GETVAL = 12           # <linux/sem.h>
_SHM_RDONLY = 0o10000      # <sys/shm.h>


class DadaRingProbe:
    """Non-blocking, read-only view of one psrdada ``ipcbuf`` (a data or
    a header block) for its WRITER.

    Attaches the ring's sync segment (shm key ``key``) read-only for
    its lifetime and resolves the semaphore sets; every query is a
    plain memory read or ``semctl(GETVAL)``: nothing here can block or
    modify the ring. Linux / glibc only (ctypes).

    The ``ipcsync_t`` layout (psrdada ipcbuf.h) is validated on
    construction against values psrdada derives from the key (the
    semaphore keys, ``shmkey[0]`` stored after ``count[]``) and, when
    given, ``expected_bufsz``; any mismatch raises, so a psrdada build
    with a different layout makes the caller fuse rather than trust the
    numbers.
    """

    def __init__(self, key: int, *, expected_bufsz: int | None = None,
                 libc: Any = None) -> None:
        import ctypes
        import ctypes.util

        self._ct = ctypes
        if libc is None:
            libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6",
                               use_errno=True)
        self._libc = libc
        libc.shmget.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_int]
        libc.shmget.restype = ctypes.c_int
        libc.shmat.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        libc.shmat.restype = ctypes.c_void_p
        libc.shmdt.argtypes = [ctypes.c_void_p]
        libc.shmdt.restype = ctypes.c_int
        libc.semget.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        libc.semget.restype = ctypes.c_int
        libc.semctl.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        libc.semctl.restype = ctypes.c_int

        R, X = _IPCBUF_READERS_MAX, _IPCBUF_XFERS

        class _IpcSync(ctypes.Structure):
            # psrdada ipcbuf.h ipcsync_t, natural (gcc) alignment.
            _fields_ = [
                ("semkey_connect", ctypes.c_int),
                ("semkey_data", ctypes.c_int * R),
                ("nbufs", ctypes.c_uint64),
                ("bufsz", ctypes.c_uint64),
                ("w_buf_next", ctypes.c_uint64),
                ("w_buf_curr", ctypes.c_uint64),
                ("w_state", ctypes.c_int),
                ("w_xfer", ctypes.c_uint64),
                ("r_bufs", ctypes.c_uint64 * R),
                ("r_states", ctypes.c_int * R),
                ("r_xfers", ctypes.c_uint64 * R),
                ("n_readers", ctypes.c_uint),
                ("s_buf", ctypes.c_uint64 * X),
                ("s_byte", ctypes.c_uint64 * X),
                ("eod", ctypes.c_char * X),
                ("e_buf", ctypes.c_uint64 * X),
                ("e_byte", ctypes.c_uint64 * X),
                ("on_device_id", ctypes.c_int),
            ]

        self.key = int(key)
        self._addr: int | None = None
        shmid = libc.shmget(self.key, 0, 0)
        if shmid < 0:
            raise OSError(ctypes.get_errno(),
                          f"shmget(0x{self.key:x}): no such psrdada ring")
        addr = libc.shmat(shmid, None, _SHM_RDONLY)
        if addr is None or addr == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), f"shmat(0x{self.key:x}) failed")
        self._addr = int(addr)
        try:
            self._sync = _IpcSync.from_address(self._addr)
            self.nbufs = int(self._sync.nbufs)
            self.bufsz = int(self._sync.bufsz)
            self.n_readers = int(self._sync.n_readers)
            self._count_off = ctypes.sizeof(_IpcSync)       # char count[nbufs]
            self._validate(expected_bufsz)
            self._semid_connect = self._semget(int(self._sync.semkey_connect))
            self._semid_data = [self._semget(int(self._sync.semkey_data[i]))
                                for i in range(self.n_readers)]
        except Exception:
            self.close()
            raise

    def _validate(self, expected_bufsz: int | None) -> None:
        ct, k, inc = self._ct, self.key, _IPCBUF_KEY_INCREMENT
        if not 1 <= self.n_readers <= _IPCBUF_READERS_MAX:
            raise ValueError(f"ring 0x{k:x}: n_readers={self.n_readers} "
                             "(ipcsync_t layout mismatch?)")
        if not 1 <= self.nbufs <= 1_000_000:
            raise ValueError(f"ring 0x{k:x}: nbufs={self.nbufs} "
                             "(ipcsync_t layout mismatch?)")
        if expected_bufsz is not None and self.bufsz != int(expected_bufsz):
            raise ValueError(f"ring 0x{k:x}: bufsz={self.bufsz} != "
                             f"expected {expected_bufsz}")
        want = [k + inc] + [k + (2 + i) * inc for i in range(_IPCBUF_READERS_MAX)]
        got = [int(self._sync.semkey_connect)] + list(self._sync.semkey_data)
        # shmkey[] follows count[nbufs]: checking shmkey[0] pins the count[]
        # offset that the wait condition reads.
        shmkey0 = ct.c_int.from_address(
            self._addr + self._count_off + self.nbufs).value
        want.append(k + (2 + _IPCBUF_READERS_MAX) * inc)
        got.append(int(shmkey0))
        if got != want:
            raise ValueError(f"ring 0x{k:x}: ipcsync_t key fields {got} != "
                             f"psrdada's {want} (layout mismatch?)")

    def _semget(self, semkey: int) -> int:
        sid = self._libc.semget(semkey, 0, 0)
        if sid < 0:
            raise OSError(self._ct.get_errno(),
                          f"semget(0x{semkey:x}) for ring 0x{self.key:x}")
        return int(sid)

    def _getval(self, semid: int, semnum: int) -> int:
        v = self._libc.semctl(semid, semnum, _SEM_GETVAL)
        if v < 0:
            raise OSError(self._ct.get_errno(),
                          f"semctl(GETVAL) on ring 0x{self.key:x}")
        return int(v)

    # -- queries ------------------------------------------------------------

    def sem_counts(self, semnum: int) -> list[int]:
        """Per-reader value of data semaphore ``semnum``."""
        return [self._getval(s, semnum) for s in self._semid_data]

    def clear_counts(self) -> list[int]:
        return self.sem_counts(_IPCBUF_CLEAR)

    @property
    def w_buf_next(self) -> int:
        return int(self._sync.w_buf_next)

    def next_write_need(self) -> int:
        """CLEARs per reader that the next get_next_write consumes
        (``count[w_buf_next % nbufs]``)."""
        bufnum = self.w_buf_next % self.nbufs
        return int(self._ct.c_ubyte.from_address(
            self._addr + self._count_off + bufnum).value)

    def writer_lock_free(self) -> bool:
        return self._getval(self._semid_connect, _IPCBUF_WRITE) >= 1

    def write_would_block(self, *, first: bool = False,
                          short: bool = False) -> str | None:
        """``None`` if get_next_write (+ mark_filled) would return without
        waiting, else the reason. ``first``: the first write after
        lock_write (enable_sod: SODACK); ``short``: mark_filled with
        nbytes < bufsz (a header page, or EOD: EODACK)."""
        need = self.next_write_need()
        if need > 0:
            clear = self.clear_counts()
            if min(clear) < need:
                return (f"no free page (w_buf_next={self.w_buf_next}, "
                        f"nbufs={self.nbufs}, need={need}, CLEAR={clear})")
        if first and min(self.sem_counts(_IPCBUF_SODACK)) < 1:
            return f"SODACK exhausted {self.sem_counts(_IPCBUF_SODACK)}"
        if short and min(self.sem_counts(_IPCBUF_EODACK)) < 1:
            return f"EODACK exhausted {self.sem_counts(_IPCBUF_EODACK)}"
        return None

    def close(self) -> None:
        if self._addr is not None:
            self._sync = None
            self._libc.shmdt(self._ct.c_void_p(self._addr))
            self._addr = None


#: Header key stamped into the xada header so the reader can tell the
#: products apart (meridian_fringestop_rt.py --xpol maps it to the UVH5
#: polarization_array and refuses a ring without it).
XPOL_HEADER_KEY = "DSART_XPOL_PRODUCTS"
XPOL_PRODUCTS = {"cross": "XY,YX", "parallel": "XX,YY"}


def default_xada_fuse_sentinel(xada_key: int) -> Path:
    return Path(f"/tmp/dsart-corr-slow-xpol-fused-{xada_key:x}")


class XadaOutput:
    """The optional xada writer: one block per bada block, or nothing.

    States: open -> writing -> (fused | closed). Fused is terminal for
    the run. Every public method swallows its own exceptions (fusing),
    so the caller's bada / fada path cannot be affected.
    """

    def __init__(
        self,
        key: int,
        *,
        products: str,
        expected_bytes: int,
        sentinel_path: Path,
        writer_factory: Any = None,
        probe_factory: Any = None,
    ) -> None:
        if products not in XPOL_PRODUCTS:
            raise ValueError(f"xada products must be one of {sorted(XPOL_PRODUCTS)}")
        self.key = int(key)
        self.products = products
        self.expected_bytes = int(expected_bytes)
        self.sentinel_path = Path(sentinel_path)
        self._writer_factory = writer_factory
        self._probe_factory = probe_factory or DadaRingProbe
        self._writer: Any = None
        self._probe: Any = None
        self.fused = False
        self.fuse_reason: str | None = None
        self.n_out = 0
        self.eod_marked = False

    # -- lifecycle --------------------------------------------------------

    def open(self, header: dict[str, str]) -> None:
        """Probe the ring, take the writer lock, write the header once.
        Any problem fuses (the run continues without xada)."""
        try:
            if self.sentinel_path.exists():
                self.sentinel_path.unlink()
        except OSError:
            LOG.warning("xada: could not remove stale fuse sentinel %s",
                        self.sentinel_path)
        try:
            self._probe = self._probe_factory(
                self.key, expected_bufsz=self.expected_bytes,
            )
            hdr_probe = self._probe_factory(self.key + 1)
            try:
                # dada_hdu_lock_write waits on both writer locks, and
                # setHeader is a first write (SODACK) of a short page
                # (EODACK) on the header block: never wait for any of it.
                if not (self._probe.writer_lock_free()
                        and hdr_probe.writer_lock_free()):
                    self._fuse("writer lock already held by another process")
                    return
                why = hdr_probe.write_would_block(first=True, short=True)
                if why is not None:
                    self._fuse(f"header block: {why}")
                    return
            finally:
                hdr_probe.close()
            if self._writer_factory is None:
                from psrdada import Writer
                self._writer = Writer(self.key)
            else:
                self._writer = self._writer_factory(self.key)
            hdr = dict(header)
            hdr[XPOL_HEADER_KEY] = XPOL_PRODUCTS[self.products]
            self._writer.setHeader(hdr)
            LOG.info(
                "xada 0x%x: header written (%s=%s), %d readers, %d bufs of %d B; "
                "fuse sentinel %s",
                self.key, XPOL_HEADER_KEY, hdr[XPOL_HEADER_KEY],
                self._probe.n_readers, self._probe.nbufs, self._probe.bufsz,
                self.sentinel_path,
            )
        except Exception as exc:  # noqa: BLE001
            self._fuse(f"open failed: {exc!r}")

    def write(self, vis: torch.Tensor) -> bool:
        """Write one block (complex64 ``(NBASE, NCHAN, 2)``, any device).
        Returns True when written; False when fused (now or before)."""
        if self.fused:
            return False
        try:
            why = self._probe.write_would_block(first=(self.n_out == 0))
            if why is not None:
                self._fuse(f"after {self.n_out} blocks the next write would "
                           f"wait (reader stalled or absent): {why}")
                return False
            page = self._writer.getNextPage()
            arr = np.asarray(page)
            if arr.nbytes != self.expected_bytes:
                # Holding a page we will never fill: fused is terminal.
                self._fuse(f"page size {arr.nbytes} != {self.expected_bytes}")
                return False
            dst = torch.from_numpy(arr.view(np.complex64).reshape(tuple(vis.shape)))
            dst.copy_(vis)
            self._writer.markFilled()
            self.n_out += 1
            return True
        except Exception as exc:  # noqa: BLE001
            self._fuse(f"write failed after {self.n_out} blocks: {exc!r}")
            return False

    def close(self) -> None:
        """Normal stop: mark EOD so the reader closes its file. Skipped
        (and the writer left for process exit to release) when fused or
        when no page is free, so this cannot block either."""
        if self._writer is None or self.fused:
            if self.fused:
                # Deliberately no disconnect(): psrdada's unlock_write on a
                # writer still in the WRITING state marks EOD on a zero-byte
                # page, which calls get_next_write and can wait. Process
                # exit releases the writer lock (SEM_UNDO) instead.
                LOG.info("xada 0x%x: fused (%s); no EOD",
                         self.key, self.fuse_reason)
            if self._probe is not None:
                try:
                    self._probe.close()
                except Exception:  # noqa: BLE001
                    pass
            return
        try:
            if self.n_out > 0:
                # EOD = one more get_next_write + a short mark_filled.
                why = self._probe.write_would_block(short=True)
                if why is None:
                    self._writer.getNextPage()
                    self._writer.markEndOfData()
                    self.eod_marked = True
                    LOG.info("xada 0x%x: marked EOD after %d blocks",
                             self.key, self.n_out)
                    self._writer.disconnect()
                else:
                    # As for the fused case: no disconnect() (could wait).
                    LOG.warning("xada 0x%x: EOD not marked (%s)", self.key, why)
        except Exception:  # noqa: BLE001
            LOG.exception("xada 0x%x: close failed (non-fatal)", self.key)
        finally:
            try:
                self._probe.close()
            except Exception:  # noqa: BLE001
                pass

    # -- fuse -------------------------------------------------------------

    def _fuse(self, reason: str) -> None:
        if self.fused:
            return
        self.fused = True
        self.fuse_reason = reason
        LOG.error(
            "xada 0x%x FUSED: %s. No more xada blocks this run (resuming "
            "would corrupt the reader's frame-counter timestamps); bada and "
            "corr_fast are unaffected. Sentinel: %s",
            self.key, reason, self.sentinel_path,
        )
        try:
            import json
            self.sentinel_path.parent.mkdir(parents=True, exist_ok=True)
            self.sentinel_path.write_text(json.dumps({
                "key": f"{self.key:x}", "reason": reason,
                "n_written": self.n_out, "products": self.products,
                "time_unix": time.time(), "pid": os.getpid(),
            }) + "\n")
        except Exception:  # noqa: BLE001
            LOG.warning("xada: could not write fuse sentinel %s",
                        self.sentinel_path)

    def stats(self) -> dict[str, Any]:
        return {
            "xada_products": self.products,
            "xada_n_out": self.n_out,
            "xada_fused": self.fused,
            "xada_fuse_reason": self.fuse_reason,
            "xada_eod_marked": self.eod_marked,
        }


def run(
    fada_key: int,
    bada_key: int,
    device: torch.device,
    *,
    max_blocks: int | None = None,
    expected_fada_bytes: int = FADA_BYTES_PER_BLOCK,
    expected_bada_bytes: int = BADA_BYTES_PER_INTEGRATION,
    cal_path: Path | None = None,
    cal_mode: str = "phase",
    cal_pol_swap: bool = False,
    ready_sentinel_path: Path | None = None,
    chgroup: int = 0,
    rfi_enabled: bool = False,
    rfi_array_burst_mode: str = "flag",
    rfi_hi_guard: bool = True,
    rfi_flagants_path: Path | None = None,
    rfi_antpos_cal: Path | None = None,
    rfi_etcd_toggle: bool = True,
    xada_key: int | None = None,
    xada_products: str = "cross",
    xada_fuse_sentinel: Path | None = None,
    hizoom: bool = True,
) -> dict[str, Any]:
    """Connect to PSRDADA, run the corr loop, return summary stats.

    Returns a dict with at minimum:
        {n_blocks_in, n_blocks_out, n_dropped, elapsed_s, ms_per_block_p50}
    (plus ``xada_*`` keys when ``xada_key`` is given).

    ``xada_key``: optional second output ring (see :class:`XadaOutput`):
    one block per bada block, ``xada_products`` = ``cross`` ([XY, YX])
    or ``parallel`` (a copy of the bada [XX, YY] block), behind a
    one-way fuse that can never stall this loop. ``None`` (default) =
    exactly the historical behaviour.

    ``hizoom``: allow the HI zoom (``dsart.hizoom.zoom_gpu``) on the HI
    chgroup (sb06). It only computes while etcd ``/cnf/hizoom`` says
    ``enabled``; it is fused off on any error and can never stall or
    alter the bada / xada outputs. Other chgroups never construct it.
    """
    from psrdada import Reader, Writer  # imported lazily so the module loads
                                        # in environments without psrdada.

    state: dict[str, Any] = {"stop": False}
    _install_signals(state)

    LOG.info("connecting fada=0x%x bada=0x%x device=%s", fada_key, bada_key, device)
    if cal_path is not None:
        LOG.info("cal mode=%s pol_swap=%s path=%s",
                 cal_mode, cal_pol_swap, cal_path)
    reader = Reader(fada_key)
    writer = Writer(bada_key)

    # Initialize counters before the try-block so the bada-EOD branch in
    # `finally` can safely reference n_out even if construction raises.
    n_in = 0
    n_out = 0
    n_drop = 0
    xada: XadaOutput | None = None
    hz = None

    try:
        # 1. Header pass-through (R12: ONCE, not per-block).
        fada_header = reader.getHeader()
        LOG.info("fada header: %d keys (UTC_START=%s)",
                 len(fada_header), fada_header.get("UTC_START", "?"))
        bada_header = {k: v for k, v in fada_header.items()
                       if k not in ("__RAW_HEADER__",)}
        # Stamp one M2-specific provenance key so downstream tooling can
        # tell M2 corr_slow_compute apart from legacy dsaX_bfCorr.
        bada_header["DSART_PRODUCER"] = "corr_slow_compute"
        if cal_path is not None:
            bada_header["DSART_CAL_PATH"] = str(cal_path)
            bada_header["DSART_CAL_MODE"] = cal_mode
            bada_header["DSART_CAL_POL_SWAP"] = "1" if cal_pol_swap else "0"
        writer.setHeader(bada_header)
        LOG.info("bada header: %d keys written", len(bada_header))

        # 1b. Optional xada ring (cross hands): header once, after bada's.
        # Opening never raises and never blocks; any problem fuses it.
        if xada_key is not None:
            xada = XadaOutput(
                xada_key,
                products=xada_products,
                expected_bytes=expected_bada_bytes,
                sentinel_path=(xada_fuse_sentinel
                               or default_xada_fuse_sentinel(xada_key)),
            )
            xada.open(bada_header)

        # 2. Construct kernel after first header (so device is committed).
        kernel = SlowCorrKernel(device=device)
        LOG.info("kernel ready: nants=%d nchan=%d nbase=%d nbada_pol=%d",
                 kernel.nants, kernel.nchan, kernel._nbase, kernel.nbada_pol)

        # 2-hz. HI zoom (sb06 only; live etcd toggle /cnf/hizoom). Any
        # construction problem just leaves it off.
        hz = _maybe_build_hizoom(hizoom, int(chgroup), device, fada_header)

        # 2a. Optional RFI flagging (M7.7). OFF by default: slow
        # visibilities have always been emitted raw so cal solutions
        # can be derived downstream, and turning this on changes what
        # every downstream calibration sees. The Control tab toggles
        # it fleet-wide via etcd; see SlowRfiControl.
        rfi_settings = SlowRfiSettings(
            enabled=bool(rfi_enabled),
            array_burst_mode=str(rfi_array_burst_mode),
            hi_guard=bool(rfi_hi_guard),
        )
        rfi_ctl = SlowRfiControl(initial=rfi_settings)
        if rfi_etcd_toggle:
            rfi_ctl.start()
        # apply_rfi_mask_to_voltages lives in corr_fast_integration,
        # which imports triton + the gridder + coarse-DM. The slow
        # correlator is documented as torch + psrdada only (D13), so
        # this import stays lazy and inside the enabled path.
        _apply_mask = None
        rfi_flagger, hi_guard = build_slow_flagger(
            device=device,
            chgroup=int(chgroup),
            flagants_path=rfi_flagants_path,
            array_burst_mode=str(rfi_array_burst_mode),
            cal_path=rfi_antpos_cal or cal_path,
        )
        if rfi_flagger is None:
            LOG.info("slow-RFI: no flagger; visibilities stay unflagged")
        else:
            try:
                from dsart.services.corr_fast_integration import (
                    apply_rfi_mask_to_voltages as _apply_mask,
                )
            except Exception:  # noqa: BLE001
                LOG.exception(
                    "slow-RFI: cannot import the voltage masker; "
                    "flagging DISABLED"
                )
                rfi_flagger = None
            LOG.info(
                "slow-RFI: initial state enabled=%s (toggle key %s)",
                rfi_ctl.settings.enabled, SLOW_RFI_ETCD_KEY,
            )
        n_flagged_blocks = 0
        n_flag_deferred = 0
        sk_warm = SkWarmup()
        if rfi_flagger is not None and rfi_ctl.settings.enabled:
            # Already on at startup: warm BEFORE the ready sentinel,
            # the same place corr_fast pays it, so the first real block
            # runs at steady-state speed. When flagging is off (the
            # default) nothing is allocated at all.
            sk_warm.ensure()
            sk_warm.wait()

        # 2b. Decide voltage / cal dtype based on --cal-mode (D17, 2026-05-05):
        #   * no cal           → fp16 (production fast path, tensor cores)
        #   * --cal-mode phase → fp16 (|G|=1 → safe under fp16 ceiling)
        #   * --cal-mode full  → fp32 (real cal |G| can hit 5e3; squaring in
        #                       the GEMM blows past fp16 max 6.5e4)
        if cal_path is not None and cal_mode == "full":
            voltage_dtype: torch.dtype = torch.float32
            LOG.info("cal-mode=full → routing voltages + GEMM through fp32 "
                     "(amplitude headroom; ~10x slower than fp16 path)")
        else:
            voltage_dtype = torch.float16

        cal_real_b: torch.Tensor | None = None
        cal_imag_b: torch.Tensor | None = None
        if cal_path is not None:
            cal_real_b, cal_imag_b, _ = _build_cal_tensors(
                cal_path, cal_mode=cal_mode, cal_pol_swap=cal_pol_swap,
                device=kernel.device, dtype=voltage_dtype,
            )

        # 3. Main loop.
        per_block_ms: list[float] = []
        t_start = time.monotonic()

        # M7.4 Phase 8b (2026-05-28): pre-compile the slow-corr GPU
        # kernels on dummy blocks BEFORE touching the ready sentinel.
        # fada is an r=2 multi-reader ring: dsaX_merge cannot retire a
        # fada page until BOTH corr_slow and corr_fast have cleared it,
        # so if corr_slow stalls in first-block JIT while capture is
        # already running, fada fills to 70/70 just as surely as if
        # corr_fast had stalled -> merge back-pressure -> SNAP UDP drop.
        # Warming here (capture is gated on this sentinel) keeps fada
        # near empty from the first real block. Tunable via
        # DSART_SLOW_WARMUP_BLOCKS (0 disables; default 3).
        try:
            _warmup_n = int(os.environ.get("DSART_SLOW_WARMUP_BLOCKS", "3"))
        except (TypeError, ValueError):
            _warmup_n = 3
        if _warmup_n > 0:
            LOG.info("kernel warmup: compiling slow-corr kernels with %d "
                     "dummy block(s) before ready-sentinel", _warmup_n)
            _t_warm = time.monotonic()
            _dummy = np.random.default_rng(0xDADA).integers(
                0, 256, size=int(expected_fada_bytes), dtype=np.uint8,
            )
            try:
                for _i in range(_warmup_n):
                    _rv, _iv = unpack_int4_split(
                        _dummy, device=device, out_dtype=voltage_dtype,
                    )
                    if cal_real_b is not None:
                        _rv, _iv = apply_cal_split(
                            _rv, _iv, cal_real_b, cal_imag_b,
                        )
                    _ = kernel.compute_split(_rv, _iv)
                    if (xada is not None and not xada.fused
                            and xada_products == "cross"):
                        _ = kernel.compute_cross_split(_rv, _iv)
                    if hz is not None:
                        hz.warmup(_rv, _iv)
                    del _rv, _iv
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                LOG.info("kernel warmup: done in %.1fs (slow-corr kernels hot)",
                         time.monotonic() - _t_warm)
            except Exception:
                LOG.exception("kernel warmup: dummy block raised; aborting "
                              "warmup (first real block will pay JIT cost)")

        # M7.2 (2026-05-19) ready-sentinel hook: signal the orchestrator
        # that Python imports + GPU init + kernel construction + cal
        # tensor load are complete. As of Phase 8b the slow-corr kernels
        # are also already JIT-compiled (see warmup above), so the first
        # real block runs at steady-state speed. The orchestrator gates
        # capture routines on this sentinel.
        if ready_sentinel_path is not None:
            try:
                ready_sentinel_path.parent.mkdir(parents=True, exist_ok=True)
                ready_sentinel_path.touch()
                LOG.info("ready sentinel touched: %s", ready_sentinel_path)
            except OSError as e:
                LOG.warning(
                    "failed to touch ready sentinel %s: %s "
                    "(continuing without gate)",
                    ready_sentinel_path, e,
                )

        while not state["stop"]:
            # --- READ --- (a failed read -- e.g. an interrupted semop -- is retried; stop and
            # end-of-data end the loop; 8 consecutive failures are fatal: dsart.services.fada_read)
            page = next_fada_page(reader, state, log=LOG)
            if page is None:
                LOG.info("fada reader: end-of-data or stop")
                break
            if reader.isEndOfData:
                LOG.info("fada EOD flag set; draining final block")
            n_in += 1

            t_block_start = time.monotonic()

            page_arr = np.asarray(page)
            if page_arr.nbytes != expected_fada_bytes:
                LOG.error("fada block #%d wrong size: got=%d expected=%d; skipping",
                          n_in, page_arr.nbytes, expected_fada_bytes)
                reader.markCleared()
                n_drop += 1
                if max_blocks is not None and n_in >= max_blocks:
                    break
                continue

            # --- COMPUTE ---
            # Voltage dtype tracks --cal-mode:
            #   fp16 for no-cal + phase-only (tensor cores)
            #   fp32 for full-amplitude cal (avoid |G|² overflow)
            real_v, imag_v = unpack_int4_split(page_arr, device=device,
                                               out_dtype=voltage_dtype)

            # RFI flag BEFORE cal, matching corr_fast: flags belong on
            # the raw data so cal-induced dynamic-range shifts cannot
            # mask them.
            settings = rfi_ctl.settings
            flag_wanted = (
                rfi_flagger is not None
                and _apply_mask is not None
                and settings.enabled
            )
            if flag_wanted:
                sk_warm.ensure()
            if flag_wanted and sk_warm.ready.is_set():
                try:
                    rfi_flagger.set_array_burst_mode(settings.array_burst_mode)
                    res = rfi_flagger.flag_block(real_v, imag_v)
                    guard = hi_guard if settings.hi_guard else None
                    cube_mask = apply_hi_guard_(res.mask, guard)
                    tmask = None
                    if (
                        settings.array_burst_mode == "flag"
                        and res.array_burst is not None
                    ):
                        tmask = apply_hi_guard_time_(
                            res.array_burst.time_chan_mask, guard,
                        )
                    real_v, imag_v = _apply_mask(
                        real_v, imag_v, cube_mask, time_chan_mask=tmask,
                    )
                    n_flagged_blocks += 1
                except Exception:  # noqa: BLE001
                    # Flagging is an enhancement; never let it stop the
                    # slow correlator from producing visibilities.
                    LOG.exception(
                        "slow-RFI: flag_block failed on block %d; "
                        "passing voltages through unflagged", n_in,
                    )
            elif flag_wanted:
                # Warming. Pass the block through rather than block the
                # ring; log sparsely so a long warm-up is visible
                # without flooding the journal.
                n_flag_deferred += 1
                if n_flag_deferred in (1, 10, 100) or \
                        n_flag_deferred % 500 == 0:
                    LOG.info(
                        "slow-RFI: %d block(s) passed through unflagged "
                        "while the SK cache warms", n_flag_deferred,
                    )

            if cal_real_b is not None:
                real_v_cal, imag_v_cal = apply_cal_split(
                    real_v, imag_v, cal_real_b, cal_imag_b,
                )
                del real_v, imag_v
                real_v, imag_v = real_v_cal, imag_v_cal
            vis = kernel.compute_split(real_v, imag_v)
            vis_x = None
            if xada is not None and not xada.fused:
                if xada_products == "cross":
                    try:
                        vis_x = kernel.compute_cross_split(real_v, imag_v)
                    except Exception as exc:  # noqa: BLE001
                        xada._fuse(f"cross-hand compute failed: {exc!r}")
                else:
                    vis_x = vis
            if hz is not None:
                # never raises / blocks; fuses itself off on any error
                hz.on_block(real_v, imag_v, n_in - 1,
                            per_block_ms[-1] if per_block_ms else None)
            del real_v, imag_v

            # --- WRITE ---
            out_bytes = pack_bada_block(vis)            # uint8 view, length BADA_BYTES_PER_INTEGRATION
            if out_bytes.nbytes != expected_bada_bytes:
                LOG.error("packed bada size %d != expected %d",
                          out_bytes.nbytes, expected_bada_bytes)
                reader.markCleared()
                n_drop += 1
                continue

            out_page = writer.getNextPage()
            out_page_arr = np.asarray(out_page)
            if out_page_arr.nbytes != expected_bada_bytes:
                # Buffer config mismatch — fail-fast per Chunk-0 hardening.
                raise RuntimeError(
                    f"bada page size {out_page_arr.nbytes} != "
                    f"expected {expected_bada_bytes} (config drift)"
                )
            out_page_arr[:] = out_bytes
            writer.markFilled()
            n_out += 1

            # xada: exactly one block per bada block, or (fused) none ever
            # again. Never blocks; see XadaOutput / DadaRingProbe.
            if vis_x is not None:
                xada.write(vis_x)
                vis_x = None

            reader.markCleared()

            t_block_end = time.monotonic()
            per_block_ms.append((t_block_end - t_block_start) * 1000.0)

            if n_in % 64 == 0:
                LOG.info("processed n_in=%d n_out=%d n_drop=%d "
                         "last_block=%.1fms",
                         n_in, n_out, n_drop, per_block_ms[-1])
                if xada is not None:
                    LOG.info("xada: n_out=%d fused=%s", xada.n_out, xada.fused)
                if hz is not None and n_in % 768 == 0:
                    LOG.info("hizoom: %s", hz.summary())

            if max_blocks is not None and n_in >= max_blocks:
                LOG.info("hit --max-blocks=%d; stopping", max_blocks)
                break

            if reader.isEndOfData:
                LOG.info("fada EOD; loop done")
                break

        elapsed = time.monotonic() - t_start
        ms_p50 = float(np.median(per_block_ms)) if per_block_ms else float("nan")
        ms_p99 = float(np.percentile(per_block_ms, 99)) if per_block_ms else float("nan")
        LOG.info(
            "summary: n_in=%d n_out=%d n_drop=%d elapsed=%.1fs "
            "p50=%.1fms p99=%.1fms rfi_flagged_blocks=%d",
            n_in, n_out, n_drop, elapsed, ms_p50, ms_p99, n_flagged_blocks,
        )
        summary = {
            "n_blocks_in": n_in,
            "n_blocks_out": n_out,
            "n_dropped": n_drop,
            "elapsed_s": elapsed,
            "ms_per_block_p50": ms_p50,
            "ms_per_block_p99": ms_p99,
            "n_blocks_flagged": n_flagged_blocks,
            "n_blocks_flag_deferred": n_flag_deferred,
            "rfi_enabled": bool(rfi_ctl.settings.enabled),
            "rfi_array_burst_mode": rfi_ctl.settings.array_burst_mode,
            "rfi_hi_guard": bool(rfi_ctl.settings.hi_guard),
        }
        if xada is not None:
            LOG.info("xada summary: %s", xada.stats())
            summary.update(xada.stats())
        if hz is not None:
            LOG.info("hizoom summary: %s", hz.summary())
            summary.update(hz.summary())
        return summary
    finally:
        # Signal bada EOD so any downstream reader (e.g. meridian_fringestop's
        # `dada_to_uvh5`) exits its consume loop cleanly instead of either
        # blocking on an empty ring or seeing a malformed final page. The
        # extra getNextPage() acquires an empty terminal page; markEndOfData
        # flags it with size 0. Both calls are best-effort.
        try:
            if n_out > 0:
                writer.getNextPage()
                writer.markEndOfData()
                LOG.info("bada writer marked EOD after n_out=%d blocks", n_out)
        except Exception:
            LOG.exception("bada markEndOfData failed (non-fatal)")
        if xada is not None:
            xada.close()       # never raises, never blocks
        if hz is not None:
            hz.close()         # never raises; bounded wait for the spool thread
        try:
            reader.disconnect()
        except Exception:
            LOG.exception("reader.disconnect failed (non-fatal)")
        try:
            writer.disconnect()
        except Exception:
            LOG.exception("writer.disconnect failed (non-fatal)")


def _maybe_build_hizoom(allowed: bool, chgroup: int, device: torch.device,
                        fada_header: dict) -> Any:
    """The HI-zoom producer for the HI chgroup, or None (never raises)."""
    if not allowed:
        return None
    try:
        from dsart.hizoom import constants as hzc
        if chgroup != hzc.HIZOOM_CHGROUP:
            return None
        if device.type != "cuda":
            LOG.info("hizoom: not on CUDA; disabled")
            return None
        from dsart.hizoom.zoom_gpu import HiZoom, HiZoomControl
        ctl = HiZoomControl()
        ctl.start()
        hz = HiZoom(device, control=ctl, fada_header=fada_header)
        LOG.info("hizoom: ready on chgroup %d (enabled=%s; toggle %s)",
                 chgroup, ctl.enabled, hzc.ETCD_KEY)
        return hz
    except Exception:  # noqa: BLE001
        LOG.exception("hizoom: construction failed; zoom OFF for this run")
        return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fada-key", default="fada",
                   help="4-char fada buffer key (default: fada)")
    p.add_argument("--bada-key", default="bada",
                   help="4-char bada buffer key (default: bada)")
    p.add_argument("--device", default="auto",
                   help="auto / cuda / cuda:N / cpu (default: auto)")
    p.add_argument("--config", type=Path, default=Path("configs/config_corr.yaml"),
                   help="path to config_corr.yaml for buffer-size validation")
    p.add_argument("--max-blocks", type=int, default=None,
                   help="stop after N fada blocks (smoke-test / bench)")
    p.add_argument("--apply-cal", type=Path, default=None,
                   help="path to legacy beamformer_weights_*.dat blob "
                        "(D17 test-only; default: production = no cal)")
    p.add_argument("--cal-mode", default="phase", choices=("full", "phase"),
                   help="phase = divide by |G| first (default; matches "
                        "bfCorr `wnorm`; stays in fp16). "
                        "full = preserve gain magnitude (routes through fp32 "
                        "to keep |G|² from overflowing fp16).")
    p.add_argument("--cal-pol-swap", action="store_true",
                   help="swap cal pol axis (use if voltage is [A,B] and cal "
                        "is [B,A]; default: assume both are [B,A] per "
                        "DSA-110 convention)")
    p.add_argument("--log-level", default="INFO",
                   choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    p.add_argument("--ready-sentinel-path", type=Path, default=None,
                   help="M7.2: touch this file once Python imports, GPU "
                        "init, and kernel construction are complete (just "
                        "before the main loop). The dsart_rt orchestrator "
                        "gates capture routines (dada_junkdb) on this file "
                        "so they do not stuff the dada/eada rings during "
                        "the multi-second cold start of this consumer.")
    # ---- optional RFI flagging (M7.7) --------------------------------
    p.add_argument("--chgroup", type=int, default=0,
                   help="this node's chgroup index (0-15). Only used by "
                        "the RFI options: it fixes the channel->frequency "
                        "map, which the Galactic HI guard needs.")
    p.add_argument("--rfi", action="store_true",
                   help="enable RFI flagging on the slow path. OFF by "
                        "default: slow visibilities have always been "
                        "emitted raw so cal solutions can be derived "
                        "downstream, and turning this on changes what "
                        "every downstream calibration sees. Can also be "
                        "toggled at runtime from the dashboard Control "
                        "tab (etcd " + SLOW_RFI_ETCD_KEY + ").")
    p.add_argument("--rfi-array-burst-mode",
                   choices=("off", "monitor", "flag"), default="flag",
                   help="array-common broadband burst detector. Defaults "
                        "to 'flag' here (unlike the fast path): slow "
                        "visibilities are not searched for FRBs, so the "
                        "risk that keeps it monitor-only there does not "
                        "apply.")
    p.add_argument("--rfi-no-hi-guard", action="store_true",
                   help="do NOT protect the Galactic HI band. The guard "
                        "is on by default because the online flagger "
                        "excises HI at up to 99.5%% occupancy, which is "
                        "correct on the fast path and wrong here.")
    p.add_argument("--rfi-flagants", type=Path, default=None,
                   help="legacy flagants.dat for the static antenna "
                        "overlay (optional)")
    p.add_argument("--rfi-antpos-cal", type=Path, default=None,
                   help="beamformer-weights blob to read antenna "
                        "positions from, for the core/arm split. "
                        "Defaults to --apply-cal when that is given; "
                        "without either, the array-burst detector "
                        "cannot be built and only the per-antenna chain "
                        "runs.")
    p.add_argument("--rfi-no-etcd-toggle", action="store_true",
                   help="do not poll etcd for the runtime flagging "
                        "toggle (use the CLI flags as fixed settings)")
    # ---- optional cross-hand ring (Stokes V search) -------------------
    p.add_argument("--xada-key", default=None,
                   help="4-char key of an OPTIONAL second output ring "
                        "(e.g. cada; psrdada keys are hex), same block size as bada, one block "
                        "per bada block. Behind a one-way fuse: the first "
                        "time the ring has no free page, xada writing stops "
                        "for the rest of the run (ERROR logged once, fuse "
                        "sentinel touched); bada / fada are never affected. "
                        "Default: off (historical behaviour).")
    p.add_argument("--xada-products", choices=tuple(XPOL_PRODUCTS),
                   default="cross",
                   help="what xada carries: cross = [XY, YX] (default); "
                        "parallel = a copy of the bada [XX, YY] block "
                        "(one-off consistency test against the production "
                        "file). Ignored without --xada-key.")
    p.add_argument("--xada-fuse-sentinel", type=Path, default=None,
                   help="file touched (with a JSON reason) when the xada "
                        "fuse trips; removed at startup. Default "
                        "/tmp/dsart-corr-slow-xpol-fused-<key>.")
    p.add_argument("--no-hizoom", action="store_true",
                   help="never construct the HI zoom (default: built on "
                        "the HI chgroup only, computing only while etcd "
                        "/cnf/hizoom says enabled).")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    if args.config.exists():
        fada_b, bada_b = _load_buffer_sizes(args.config)
        if fada_b != FADA_BYTES_PER_BLOCK:
            LOG.error("config %s fada bytes_per_block=%d != %d",
                      args.config, fada_b, FADA_BYTES_PER_BLOCK)
            return 2
        if bada_b != BADA_BYTES_PER_INTEGRATION:
            LOG.error("config %s bada bytes_per_block=%d != %d",
                      args.config, bada_b, BADA_BYTES_PER_INTEGRATION)
            return 2
    else:
        LOG.warning("config %s not found; skipping buffer-size validation", args.config)

    fada_int = _key_to_int(args.fada_key)
    bada_int = _key_to_int(args.bada_key)
    xada_int = _key_to_int(args.xada_key) if args.xada_key is not None else None
    if xada_int is not None and xada_int in (fada_int, bada_int):
        LOG.error("--xada-key %s collides with fada/bada", args.xada_key)
        return 2
    device = _pick_device(args.device)

    if args.apply_cal is not None and not args.apply_cal.is_file():
        LOG.error("--apply-cal path %s not found", args.apply_cal)
        return 2

    try:
        run(fada_int, bada_int, device,
            max_blocks=args.max_blocks,
            cal_path=args.apply_cal,
            cal_mode=args.cal_mode,
            cal_pol_swap=args.cal_pol_swap,
            ready_sentinel_path=args.ready_sentinel_path,
            chgroup=args.chgroup,
            rfi_enabled=args.rfi,
            rfi_array_burst_mode=args.rfi_array_burst_mode,
            rfi_hi_guard=not args.rfi_no_hi_guard,
            rfi_flagants_path=args.rfi_flagants,
            rfi_antpos_cal=args.rfi_antpos_cal,
            rfi_etcd_toggle=not args.rfi_no_etcd_toggle,
            xada_key=xada_int,
            xada_products=args.xada_products,
            xada_fuse_sentinel=args.xada_fuse_sentinel,
            hizoom=not args.no_hizoom)
    except _StopRequested:
        LOG.info("clean stop")
    except KeyboardInterrupt:
        LOG.info("KeyboardInterrupt; clean stop")
    except Exception:
        LOG.exception("fatal error in run()")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
