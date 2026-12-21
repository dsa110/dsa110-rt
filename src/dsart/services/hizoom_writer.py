"""HI-zoom writer: corr_slow spool pairs -> HDF5 files (node side, sb06 / n10 only).

Spec: scratch/hizoom/IMPLEMENTATION_SPEC.md (2026-12-21) plus the producer's time-field correction (same day).

A pipeline routine (configs/dsart_pipeline_rt.yaml `hizoom_writer`), spawned on every corr node; it exits 0 at once
unless ``--chgroup`` is 6. On n10 it polls SPOOL_DIR for ready markers ``int_<seq>.json`` (written LAST by
corr_slow, tmp + rename) and their ``int_<seq>.npy`` payloads (float16 (4656, 1024, 2, 2)), sorted by the NUMERIC
seq (seq = floor(unix time of the integration's first block / 12.884901888): unique, increasing, with gaps), and
appends them to ``NODE_DATA_DIR/<UTC of first integration>_sb06_hizoom.h5.part``. The file is renamed to ``.h5``
when it is closed: 24 integrations, a run change (``utc_start`` / ``mjd_start`` / ``run_file`` differs), no new
integration for ``--idle-close-s``, or SIGTERM. The spool pair is deleted once its integration is on disk.

Time (dsamfs convention): dsamfs.utils.get_time() = /mon/snap/1/armed_mjd['armed_mjd'] +
/mon/snap/1/utc_start['utc_start'] * 4 * 8.192e-6 / 86400 is the MJD of block 0 of the stream; dsamfs/io.py then
stamps integration k at tstart + (k + 0.5) * nint * tsamp (the integration MID). corr_slow reads the same etcd keys
and ships the value as ``mjd_start`` in every marker, so here time_mjd = mjd_start + (block_first + 48) *
tsamp_block_s / 86400 (the window is always 96 blocks; skipped blocks are only missing from the sum). The fada
header UTC_START is the capture template's placeholder (2015-08-07-17:07:28) and is NOT used. If a marker lacks
``mjd_start`` the writer reads the same etcd keys once per run itself, and failing that anchors on the marker mtime.

Robustness: a malformed / incomplete marker is moved to SPOOL_DIR/bad/ (its npy deleted) and counted; a marker
without its npy likewise; leftover ``.h5.part`` files from a killed writer are closed out at start-up (renamed to
``.h5`` if readable, else ``.h5.bad``); a write error (e.g. disk full) drops the integration, closes the file and
carries on; before every write the oldest closed files are evicted beyond ``--keep-gb`` or while the disk has less
than ``--min-free-gb`` free (the h23 puller normally removes them within a minute), and if that cannot make room the
integration is dropped. It never exits non-zero on data problems.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import re
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from dsart.hizoom import constants as C

LOG = logging.getLogger("dsart.services.hizoom_writer")

MARKER_RE = re.compile(r"^int_(\d+)\.json$")
REQUIRED = ("seq", "block_first", "n_blocks", "n_spectra")
MJD_UNIX0 = 40587.0
BAD_DIR_KEEP = 50
ORPHAN_NPY_AGE_S = 600.0

DOC = """\
DSA-110 HI zoom (sb06, corr node n10): 32 coarse channels (local 248..279, system 3576..3607) x 32 fine bins,
XX+YY, 12.884901888 s integrations (96 bada blocks of 0.134217728 s).
vis[int, bls, fine, pol, re/im] float16: MEAN per fine spectrum of vis = conj(E_ant1) * E_ant2 in 4-bit level^2 (the
0.05 fluff scale divided out); autos are ~94 plus the 4-bit rounding floor quant_floor_auto = 5.333.
Baselines in bada order bls = a*(a+1)/2 + b, b <= a; ant1 = b, ant2 = a (0-based indices into antenna_order).
pol 0 = XX, pol 1 = YY.
fine axis in STORED order = DESCENDING sky frequency (= IF-ascending): s = (L-248)*32 + (31-j), f(L,j) = 1530e6 -
(3328+L)*DF + (j-15.5)/32*DF, DF = 250e6/8192 Hz; freq_hz holds it. The PFB correction K = B inv(A)
(dsart.hizoom.pfb.correction_matrix) applies directly in this order (linear: apply to vis or to autos).
Fringe-stopping: only the TIME-VARYING part (bw[k]-bw_mid) was applied per coarse channel; to finish it
(dsamfs-equivalent) multiply vis by exp(-2j*pi*freq_hz*bw_mid_m/c), c = 299792458 m/s (bw_mid_m per baseline).
time_mjd = integration MID (UTC MJD) = mjd_start + (block_first + 48) * tsamp_block_s / 86400, with mjd_start the
dsamfs get_time() value (/mon/snap/1/armed_mjd + utc_start*4*8.192e-6/86400, MJD of block 0 of the run).
n_spectra = number of fine spectra actually averaged (n_blocks * 128; n_blocks < 96 when blocks were skipped).
marker_json holds each integration's full spool marker; file attrs carry the first integration's fields.
"""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def mjd_to_datetime(mjd: float) -> dt.datetime:
    return dt.datetime(1858, 11, 17) + dt.timedelta(days=float(mjd))


def unix_to_mjd(t: float) -> float:
    return t / 86400.0 + MJD_UNIX0


def _etcd_dsamfs_get_time() -> Optional[float]:
    """dsamfs.utils.get_time() without dsamfs: MJD of block 0 from the legacy arm keys, or None."""
    try:
        from dsautils import dsa_store  # noqa: WPS433 - node env only, optional
        st = dsa_store.DsaStore()
        armed = float(st.get_dict("/mon/snap/1/armed_mjd")["armed_mjd"])
        utc_start = float(st.get_dict("/mon/snap/1/utc_start")["utc_start"])
        return armed + utc_start * 4.0 * 8.192e-6 / 86400.0
    except Exception as exc:                                   # noqa: BLE001
        LOG.warning("etcd get_time fallback failed: %s", exc)
        return None


def free_bytes(path: str) -> int:
    return shutil.disk_usage(path).free


class Stats(dict):
    KEYS = ("integrations", "files_closed", "bad_json", "missing_npy", "bad_npy", "dropped_disk",
            "write_errors", "evicted_files", "recovered_parts", "orphan_npy_deleted")

    def __init__(self) -> None:
        super().__init__({k: 0 for k in self.KEYS})


# ---------------------------------------------------------------------------
# the open HDF5 file
# ---------------------------------------------------------------------------

class ZoomFile:
    """One `.h5.part` being filled; `close()` renames it to `.h5`."""

    def __init__(self, path_part: Path, meta: dict, run: dict, nbls: int, nfine: int, npol: int,
                 time_source: str, mjd_start: float) -> None:
        import h5py  # noqa: WPS433 - lazy: the non-n10 copies exit before importing it
        self.h5py = h5py
        self.path_part = path_part
        self.path_final = Path(str(path_part)[: -len(".part")])
        self.run_key = run_key_of(meta)
        self.n = 0
        self.last_block_first = None
        self.f = h5py.File(str(path_part), "w")   # default libver: readable by h23 casa38 (h5py 3.6)
        f = self.f
        f.create_dataset("vis", shape=(0, nbls, nfine, npol, 2), maxshape=(None, nbls, nfine, npol, 2),
                         dtype=np.float16, chunks=(1, 194 if nbls % 194 == 0 else min(nbls, 256), nfine, npol, 2))
        for name, dtype in (("time_mjd", np.float64), ("seq", np.int64), ("n_spectra", np.int64),
                            ("n_blocks", np.int64), ("block_first", np.int64), ("wallclock_lag_s", np.float64)):
            f.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype, chunks=(64,))
        f.create_dataset("marker_json", shape=(0,), maxshape=(None,), dtype=h5py.string_dtype(), chunks=(64,))
        f.create_dataset("freq_hz", data=fine_freq_from_meta(meta))
        f.create_dataset("ant1", data=run["ant1"])
        f.create_dataset("ant2", data=run["ant2"])
        f.create_dataset("bw_mid_m", data=run["bw_mid_m"])
        f.create_dataset("antenna_order", data=run["antenna_order"])
        for k, v in meta.items():
            set_attr(f.attrs, k, v)
        f.attrs["doc"] = DOC
        f.attrs["time_source_writer"] = time_source
        f.attrs["mjd_start_used"] = float(mjd_start)
        f.attrs["run_file_loaded"] = bool(run["loaded"])
        f.attrs["writer"] = "dsart.services.hizoom_writer"
        f.attrs["opened_utc"] = dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")
        f.attrs["nint"] = 0
        f.attrs["complete"] = False
        f.flush()
        self.t_last_append = time.monotonic()

    def append(self, data: np.ndarray, meta: dict, time_mjd: float, lag_s: float, raw_json: str) -> None:
        f = self.f
        n = self.n
        try:
            for name in ("vis", "time_mjd", "seq", "n_spectra", "n_blocks", "block_first", "wallclock_lag_s",
                         "marker_json"):
                f[name].resize(n + 1, axis=0)
            f["vis"][n] = data
            f["time_mjd"][n] = time_mjd
            f["seq"][n] = int(meta["seq"])
            f["n_spectra"][n] = int(meta["n_spectra"])
            f["n_blocks"][n] = int(meta["n_blocks"])
            f["block_first"][n] = int(meta["block_first"])
            f["wallclock_lag_s"][n] = lag_s
            f["marker_json"][n] = raw_json
            f.attrs["nint"] = n + 1
            f.flush()
        except Exception:
            # roll the length back so the file stays self-consistent, then let the caller close it
            try:
                for name in ("vis", "time_mjd", "seq", "n_spectra", "n_blocks", "block_first", "wallclock_lag_s",
                             "marker_json"):
                    if f[name].shape[0] != n:
                        f[name].resize(n, axis=0)
                f.attrs["nint"] = n
            except Exception:                                     # noqa: BLE001
                pass
            raise
        self.n = n + 1
        self.last_block_first = int(meta["block_first"])
        self.t_last_append = time.monotonic()

    def close(self, reason: str) -> Optional[Path]:
        """Close; rename to .h5 if it holds >= 1 integration (else delete). Returns the final path or None."""
        try:
            self.f.attrs["complete"] = True
            self.f.attrs["close_reason"] = reason
            self.f.attrs["closed_utc"] = dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")
        except Exception as exc:                                  # noqa: BLE001
            LOG.warning("could not stamp close attrs on %s: %s", self.path_part.name, exc)
        try:
            self.f.close()
        except Exception as exc:                                  # noqa: BLE001
            LOG.error("h5 close failed for %s: %s", self.path_part.name, exc)
        if self.n == 0:
            _unlink(self.path_part)
            LOG.info("closed %s (empty, deleted; %s)", self.path_part.name, reason)
            return None
        try:
            os.replace(self.path_part, self.path_final)
        except OSError as exc:
            LOG.error("rename %s -> .h5 failed: %s", self.path_part.name, exc)
            return None
        LOG.info("closed %s: %d integrations (%s)", self.path_final.name, self.n, reason)
        return self.path_final


def set_attr(attrs, key: str, value: Any) -> None:
    """Store a marker field as an HDF5 attribute (dicts / lists / None as JSON strings)."""
    try:
        if value is None or isinstance(value, (dict, list, tuple)):
            attrs[key] = json.dumps(value)
        elif isinstance(value, bool):
            attrs[key] = bool(value)
        elif isinstance(value, (int, float, str, np.integer, np.floating)):
            attrs[key] = value
        else:
            attrs[key] = str(value)
    except Exception as exc:                                      # noqa: BLE001
        LOG.warning("attr %s not stored: %s", key, exc)


def run_key_of(meta: dict) -> tuple:
    return (str(meta.get("utc_start")), repr(meta.get("mjd_start")), str(meta.get("run_file")))


def fine_freq_from_meta(meta: dict) -> np.ndarray:
    """freq_hz in stored order for the marker's chan_lo / nchan / m / chgroup (defaults: the spec constants)."""
    chan_lo = int(meta.get("chan_lo", C.CHAN_LO))
    nchan = int(meta.get("nchan", C.NCHAN))
    m = int(meta.get("m", C.M))
    chgroup = int(meta.get("chgroup", C.HIZOOM_CHGROUP))
    s = np.arange(nchan * m)
    L = chan_lo + s // m
    j = (m - 1) - (s % m)
    ch0 = 1024 + chgroup * 384
    return C.F_TOP_HZ - (ch0 + L) * C.DF_HZ + (j - (m - 1) / 2.0) / m * C.DF_HZ


def load_run_file(path: Optional[str], nbls: int) -> dict:
    """bw_mid_m / antenna_order / a_idx / b_idx from the producer's run npz; formula / NaN fallbacks if absent."""
    b_def, a_def = C.baseline_antennas(int(round((np.sqrt(8 * nbls + 1) - 1) / 2)))
    out = {"ant1": b_def, "ant2": a_def, "bw_mid_m": np.full(nbls, np.nan), "antenna_order": np.zeros(0, np.int64),
           "loaded": False}
    if not path:
        LOG.warning("marker has no run_file: ant1/ant2 from the bada formula, bw_mid_m = NaN")
        return out
    try:
        with np.load(path, allow_pickle=False) as z:
            if "bw_mid_m" in z.files and z["bw_mid_m"].shape == (nbls,):
                out["bw_mid_m"] = np.asarray(z["bw_mid_m"], np.float64)
            else:
                LOG.warning("run file %s: bw_mid_m missing / wrong shape", path)
            if "antenna_order" in z.files:
                out["antenna_order"] = np.asarray(z["antenna_order"])
            if "a_idx" in z.files and "b_idx" in z.files and z["a_idx"].shape == (nbls,):
                out["ant1"] = np.asarray(z["b_idx"], np.int32)
                out["ant2"] = np.asarray(z["a_idx"], np.int32)
            out["loaded"] = True
    except Exception as exc:                                      # noqa: BLE001
        LOG.warning("run file %s unreadable (%s): ant1/ant2 from the bada formula, bw_mid_m = NaN", path, exc)
    return out


def _unlink(p) -> None:
    try:
        os.unlink(p)
    except FileNotFoundError:
        pass
    except OSError as exc:
        LOG.warning("unlink %s failed: %s", p, exc)


# ---------------------------------------------------------------------------
# the writer
# ---------------------------------------------------------------------------

class HizoomWriter:
    def __init__(self, spool_dir: str, data_dir: str, *, nint_per_file: int = C.NINT_PER_FILE,
                 keep_bytes: int = 40 * 2 ** 30, min_free_bytes: int = 60 * 2 ** 30,
                 idle_close_s: float = 120.0, poll_s: float = 0.5, stats_every_s: float = 600.0,
                 etcd_time=_etcd_dsamfs_get_time) -> None:
        self.spool = Path(spool_dir)
        self.data = Path(data_dir)
        self.bad = self.spool / "bad"
        self.nint_per_file = int(nint_per_file)
        self.keep_bytes = int(keep_bytes)
        self.min_free_bytes = int(min_free_bytes)
        self.idle_close_s = float(idle_close_s)
        self.poll_s = float(poll_s)
        self.stats_every_s = float(stats_every_s)
        self.etcd_time = etcd_time
        self.stats = Stats()
        self.cur: Optional[ZoomFile] = None
        self.stop = False
        self._anchor_cache: dict = {}
        self._lag_warned: set = set()
        self._t_stats = time.monotonic()
        self._t_orphan = 0.0
        self.data.mkdir(parents=True, exist_ok=True)

    # ---- lifecycle ------------------------------------------------------
    def request_stop(self, *_a) -> None:
        self.stop = True

    def recover_parts(self) -> None:
        """Close out `.h5.part` files left by a killed writer (a restart never appends to them)."""
        import h5py  # noqa: WPS433
        for p in sorted(self.data.glob("*.h5.part")):
            n = -1
            try:
                with h5py.File(str(p), "r+") as f:
                    n = int(f["time_mjd"].shape[0])
                    m = int(f["vis"].shape[0])
                    if m != n:                     # killed between resizes: trim to the shorter
                        n = min(n, m)
                        for name in ("vis", "time_mjd", "seq", "n_spectra", "n_blocks", "block_first",
                                     "wallclock_lag_s", "marker_json"):
                            if name in f and f[name].shape[0] != n:
                                f[name].resize(n, axis=0)
                    f.attrs["nint"] = n
                    f.attrs["complete"] = True
                    f.attrs["close_reason"] = "recovered after writer restart"
            except Exception as exc:                              # noqa: BLE001
                LOG.error("leftover %s unreadable (%s): renamed to .h5.bad", p.name, exc)
                try:
                    os.replace(p, str(p)[: -len(".part")] + ".bad")
                except OSError:
                    _unlink(p)
                continue
            if n <= 0:
                _unlink(p)
                LOG.info("leftover %s was empty: deleted", p.name)
                continue
            os.replace(p, str(p)[: -len(".part")])
            self.stats["recovered_parts"] += 1
            LOG.warning("leftover %s closed out with %d integrations", p.name, n)

    def close_current(self, reason: str) -> None:
        if self.cur is not None:
            cur, self.cur = self.cur, None
            if cur.close(reason) is not None:
                self.stats["files_closed"] += 1

    def run(self) -> int:
        self.recover_parts()
        LOG.info("hizoom writer up: spool=%s data=%s nint/file=%d keep=%.0f GB min_free=%.0f GB",
                 self.spool, self.data, self.nint_per_file, self.keep_bytes / 2 ** 30,
                 self.min_free_bytes / 2 ** 30)
        try:
            while not self.stop:
                did = self.step()
                if not did:
                    time.sleep(self.poll_s)
        finally:
            self.close_current("writer stopping (SIGTERM / exit)")
            self.log_stats(force=True)
        return 0

    def step(self) -> bool:
        """Process every ready marker (in seq order) once. Returns True if any was processed."""
        markers = self.pending()
        did = False
        for seq, path in markers:
            if self.stop:
                break
            self.process(path)
            did = True
        if not did and self.cur is not None and \
                time.monotonic() - self.cur.t_last_append > self.idle_close_s:
            self.close_current("idle %.0f s (observing stopped?)" % self.idle_close_s)
        now = time.monotonic()
        if now - self._t_orphan > 60.0:
            self._t_orphan = now
            self.sweep_orphans()
        self.log_stats()
        return did

    def pending(self) -> list:
        try:
            names = os.listdir(self.spool)
        except FileNotFoundError:
            return []
        out = []
        for n in names:
            m = MARKER_RE.match(n)
            if m:
                out.append((int(m.group(1)), self.spool / n))
        out.sort()
        return out

    # ---- one integration --------------------------------------------------
    def process(self, jpath: Path) -> None:
        npath = jpath.with_suffix(".npy")
        try:
            raw = jpath.read_text()
            meta = json.loads(raw)
            if not isinstance(meta, dict):
                raise ValueError("marker is not a JSON object")
            missing = [k for k in REQUIRED if k not in meta]
            if missing:
                raise ValueError("marker lacks %s" % missing)
        except FileNotFoundError:
            return                                   # raced with something else removing it
        except Exception as exc:                                  # noqa: BLE001
            self.stats["bad_json"] += 1
            LOG.error("malformed marker %s (%s): moved to %s, npy deleted", jpath.name, exc, self.bad)
            self.quarantine(jpath)
            _unlink(npath)
            return
        if not npath.exists():
            self.stats["missing_npy"] += 1
            LOG.error("marker %s has no %s: moved aside", jpath.name, npath.name)
            self.quarantine(jpath)
            return
        try:
            data = np.load(str(npath), allow_pickle=False)
            nfine = int(meta.get("nchan", C.NCHAN)) * int(meta.get("m", C.M))
            if data.dtype != np.float16 or data.ndim != 4 or data.shape[1:] != (nfine, C.NPOL, 2):
                raise ValueError("npy is %s %s, want float16 (nbls, %d, %d, 2)"
                                 % (data.dtype, data.shape, nfine, C.NPOL))
        except Exception as exc:                                  # noqa: BLE001
            self.stats["bad_npy"] += 1
            LOG.error("bad payload %s (%s): dropped, marker moved aside", npath.name, exc)
            self.quarantine(jpath)
            _unlink(npath)
            return
        try:
            self.write_one(meta, raw, data, jpath)
        except Exception as exc:                                  # noqa: BLE001 - never crash-loop on data
            self.stats["write_errors"] += 1
            LOG.exception("write of seq %s failed (%s): integration dropped, file closed", meta.get("seq"), exc)
            self.close_current("write error")
        # the integration is on disk (or deliberately dropped): release the spool pair (marker first, so a crash
        # in between leaves only an orphan npy, which sweep_orphans() removes)
        _unlink(jpath)
        _unlink(npath)

    def anchor(self, meta: dict, jpath: Path) -> tuple:
        """(mjd_start, source) for this integration's run."""
        if meta.get("mjd_start") is not None:
            try:
                return float(meta["mjd_start"]), str(meta.get("time_source", "marker:mjd_start"))
            except (TypeError, ValueError):
                pass
        key = run_key_of(meta)
        if key in self._anchor_cache:
            return self._anchor_cache[key]
        v = self.etcd_time() if self.etcd_time is not None else None
        if v is not None:
            res = (float(v), "writer:etcd /mon/snap/1/armed_mjd+utc_start (dsamfs get_time)")
        else:
            # marker written right after the integration ended: end ~ mtime
            mtime = jpath.stat().st_mtime
            end_blocks = int(meta["block_first"]) + C.NBLK_INT
            res = (unix_to_mjd(mtime) - end_blocks * float(meta.get("tsamp_block_s", C.TSAMP_BLOCK_S)) / 86400.0,
                   "writer:fallback marker mtime")
        LOG.warning("marker lacks mjd_start: run anchored by %s (mjd_start=%.8f)", res[1], res[0])
        self._anchor_cache[key] = res
        return res

    def write_one(self, meta: dict, raw: str, data: np.ndarray, jpath: Path) -> None:
        tsamp = float(meta.get("tsamp_block_s", C.TSAMP_BLOCK_S))
        mjd_start, source = self.anchor(meta, jpath)
        bf = int(meta["block_first"])
        t_mid = mjd_start + (bf + C.NBLK_INT / 2.0) * tsamp / 86400.0
        try:
            t_end_unix = (mjd_start - MJD_UNIX0) * 86400.0 + (bf + C.NBLK_INT) * tsamp
            lag = jpath.stat().st_mtime - t_end_unix
        except OSError:
            lag = float("nan")
        if np.isfinite(lag) and abs(lag) > 300.0 and run_key_of(meta) not in self._lag_warned:
            self._lag_warned.add(run_key_of(meta))             # once per run: it would repeat every integration
            LOG.warning("seq %s: marker written %.0f s after the integration end implied by mjd_start (%s): "
                        "check the time anchor (wallclock_lag_s records it per integration)",
                        meta.get("seq"), lag, source)
        cur = self.cur
        if cur is not None:
            if cur.run_key != run_key_of(meta):
                self.close_current("run changed")
            elif cur.last_block_first is not None and bf <= cur.last_block_first:
                self.close_current("block_first went backwards")
        if not self.make_room(data.nbytes):
            self.stats["dropped_disk"] += 1
            LOG.error("seq %s dropped: < %.0f GB free on %s even after eviction", meta.get("seq"),
                      self.min_free_bytes / 2 ** 30, self.data)
            self.close_current("disk full")
            return
        if self.cur is None:
            t0 = mjd_to_datetime(mjd_start + bf * tsamp / 86400.0)
            stem = "%s_%s_hizoom" % (t0.strftime("%Y-%m-%dT%H:%M:%S"), C.SUBBAND_TAG)
            part = self.data / (stem + ".h5.part")
            k = 1
            while part.exists() or Path(str(part)[: -len(".part")]).exists():
                part = self.data / ("%s_%d.h5.part" % (stem, k))
                k += 1
            run = load_run_file(meta.get("run_file"), data.shape[0])
            try:
                self.cur = ZoomFile(part, meta, run, data.shape[0], data.shape[1], data.shape[2], source,
                                    mjd_start)
            except Exception:
                _unlink(part)
                raise
            LOG.info("opened %s (seq %s, run_file=%s, time from %s)", part.name, meta.get("seq"),
                     meta.get("run_file"), source)
        try:
            self.cur.append(data, meta, t_mid, lag, raw)
        except Exception:
            self.close_current("write error")
            raise
        self.stats["integrations"] += 1
        if self.cur.n >= self.nint_per_file:
            self.close_current("%d integrations" % self.nint_per_file)

    # ---- disk -------------------------------------------------------------
    def closed_files(self) -> list:
        files = []
        for pat in ("*.h5", "*.h5.bad"):
            for p in self.data.glob(pat):
                try:
                    files.append((p.stat().st_mtime, p.stat().st_size, p))
                except FileNotFoundError:
                    pass
        files.sort()
        return files

    def make_room(self, need: int) -> bool:
        """Evict the oldest closed files beyond keep_bytes, then while free < min_free + need. False if no room."""
        files = self.closed_files()
        total = sum(s for _, s, _ in files)
        while files and total > self.keep_bytes:
            _, s, p = files.pop(0)
            self._evict(p, "over keep cap")
            total -= s
        try:
            while files and free_bytes(str(self.data)) < self.min_free_bytes + need:
                _, s, p = files.pop(0)
                self._evict(p, "disk below free floor")
            return free_bytes(str(self.data)) >= self.min_free_bytes + need
        except OSError as exc:
            LOG.error("disk_usage(%s) failed: %s", self.data, exc)
            return False

    def _evict(self, p: Path, why: str) -> None:
        LOG.warning("evicting unpulled %s (%s): is the h23 puller running?", p.name, why)
        _unlink(p)
        self.stats["evicted_files"] += 1

    # ---- spool hygiene ------------------------------------------------------
    def quarantine(self, jpath: Path) -> None:
        try:
            self.bad.mkdir(exist_ok=True)
            os.replace(jpath, self.bad / ("%s.%d" % (jpath.name, int(time.time()))))
            bad = sorted(self.bad.iterdir(), key=lambda p: p.stat().st_mtime)
            for p in bad[:-BAD_DIR_KEEP]:
                _unlink(p)
        except OSError as exc:
            LOG.error("could not move %s aside (%s): deleting it", jpath.name, exc)
            _unlink(jpath)

    def sweep_orphans(self) -> None:
        """Delete int_*.npy without a marker older than 10 min (left by a crash between the two unlinks)."""
        try:
            names = set(os.listdir(self.spool))
        except FileNotFoundError:
            return
        now = time.time()
        for n in names:
            if n.startswith("int_") and n.endswith(".npy") and n[:-4] + ".json" not in names:
                p = self.spool / n
                try:
                    if now - p.stat().st_mtime > ORPHAN_NPY_AGE_S:
                        _unlink(p)
                        self.stats["orphan_npy_deleted"] += 1
                        LOG.warning("deleted orphan %s (no marker for > %.0f s)", n, ORPHAN_NPY_AGE_S)
                except FileNotFoundError:
                    pass

    def log_stats(self, force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self._t_stats >= self.stats_every_s:
            self._t_stats = now
            LOG.info("stats %s open=%s", json.dumps(self.stats, sort_keys=True),
                     self.cur.path_part.name if self.cur is not None else None)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--chgroup", type=int, required=True, help="this node's chgroup (CHGROUP); exits 0 unless 6")
    p.add_argument("--spool-dir", default=C.SPOOL_DIR)
    p.add_argument("--data-dir", default=C.NODE_DATA_DIR)
    p.add_argument("--nint-per-file", type=int, default=C.NINT_PER_FILE)
    p.add_argument("--keep-gb", type=float, default=40.0,
                   help="evict the oldest unpulled .h5 beyond this total (GiB); ~0.9 GB per 5.15-min file")
    p.add_argument("--min-free-gb", type=float, default=60.0,
                   help="evict / drop while the data disk has less free (GiB); voltage staging shares the disk")
    p.add_argument("--idle-close-s", type=float, default=120.0)
    p.add_argument("--poll-s", type=float, default=0.5)
    p.add_argument("--no-etcd", action="store_true", help="never read etcd for a missing mjd_start")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(stream=sys.stdout, level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s hizoom_writer %(message)s")
    if args.chgroup != C.HIZOOM_CHGROUP:
        LOG.info("chgroup %d is not the HI-zoom sub-band (%d): nothing to do, exiting 0",
                 args.chgroup, C.HIZOOM_CHGROUP)
        return 0
    w = HizoomWriter(args.spool_dir, args.data_dir, nint_per_file=args.nint_per_file,
                     keep_bytes=int(args.keep_gb * 2 ** 30), min_free_bytes=int(args.min_free_gb * 2 ** 30),
                     idle_close_s=args.idle_close_s, poll_s=args.poll_s,
                     etcd_time=None if args.no_etcd else _etcd_dsamfs_get_time)
    signal.signal(signal.SIGTERM, w.request_stop)
    signal.signal(signal.SIGINT, w.request_stop)
    try:
        return w.run()
    except Exception:                                             # noqa: BLE001
        LOG.exception("writer loop died; exiting 0 (dsart_rt does not restart routines anyway)")
        return 0


if __name__ == "__main__":
    sys.exit(main())
