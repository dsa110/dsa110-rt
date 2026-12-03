"""Read the reference baselines of a calibrator pass straight from the
correlator UVH5 files (no measurement set).

A 5-minute "set" is 16 files ``<YYYY-MM-DDTHH:MM:SS>_sbNN.hdf5`` (one per
subband, 48 channels each; filename stamps jitter by up to ~1 s across
subbands), 24 integrations of 12.885 s, baselines time-major. Only the
rows for the needed times are read (one contiguous slab per file) and
only baselines touching a reference antenna are kept.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_NAME = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})_sb(\d{2})\.hdf5$")
SET_SPAN_S = 24 * 12.884902          # one 5-min file
N_SUBBANDS = 16


def _mjd_from_stamp(stamp: str) -> float:
    dt = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    return dt.timestamp() / 86400.0 + 40587.0


@dataclass
class FileSet:
    start_mjd: float
    files: Dict[int, Path] = field(default_factory=dict)   # subband -> path

    @property
    def complete(self) -> bool:
        return len(self.files) == N_SUBBANDS


def find_sets(corr_dir: str, t0_mjd: float, t1_mjd: float,
              jitter_s: float = 3.0) -> List[FileSet]:
    """File sets overlapping [t0, t1] (UTC MJD), oldest first."""
    stamps: List[Tuple[float, int, Path]] = []
    lo = t0_mjd - (SET_SPAN_S + 60.0) / 86400.0
    hi = t1_mjd + 60.0 / 86400.0
    with os.scandir(corr_dir) as it:
        for e in it:
            m = _NAME.match(e.name)
            if not m:
                continue
            t = _mjd_from_stamp(m.group(1))
            if lo <= t <= hi:
                stamps.append((t, int(m.group(2)), Path(e.path)))
    sets: List[FileSet] = []
    for t, sb, p in sorted(stamps):
        if sets and abs(t - sets[-1].start_mjd) * 86400.0 <= jitter_s:
            sets[-1].files.setdefault(sb, p)
        else:
            sets.append(FileSet(start_mjd=t, files={sb: p}))
    return [s for s in sets
            if s.start_mjd <= t1_mjd and s.start_mjd + SET_SPAN_S / 86400.0 >= t0_mjd]


@dataclass
class RefBaselineData:
    """Visibilities of every baseline touching a reference antenna.

    ``vis``/``flags`` are (n_bl, n_t, n_chan, n_pol) with channels in
    ascending frequency; ``ant1``/``ant2`` are 1-based antenna numbers in
    the UVH5 row orientation (baseline vector = pos[ant2] - pos[ant1]).
    """
    times_mjd: np.ndarray
    int_time_s: float
    freqs_hz: np.ndarray
    pols: np.ndarray
    ant1: np.ndarray
    ant2: np.ndarray
    vis: np.ndarray
    flags: np.ndarray
    antenna_positions: Dict[int, np.ndarray]      # ECEF offsets, 1-based
    phase_center_dec_deg: float
    lat_deg: float
    lon_deg: float
    files_used: List[str]
    missing_subbands: Dict[str, List[int]]


def _read_one(path: str, refs0: Sequence[int], t0_mjd: float, t1_mjd: float,
              include_autos: bool):
    """Worker: the selected rows of one subband file (or None)."""
    import h5py
    with h5py.File(path, "r") as f:
        H = f["Header"]
        t = H["time_array"][()] - 2400000.5          # JD -> MJD
        keep_t = (t >= t0_mjd - 1e-7) & (t <= t1_mjd + 1e-7)
        if not keep_t.any():
            return None
        a1 = H["ant_1_array"][()]
        a2 = H["ant_2_array"][()]
        rows = np.nonzero(keep_t)[0]
        r0, r1 = int(rows[0]), int(rows[-1]) + 1
        sel = (np.isin(a1, list(refs0)) | np.isin(a2, list(refs0)))[r0:r1] & keep_t[r0:r1]
        if not include_autos:
            sel &= (a1 != a2)[r0:r1]
        vis = f["Data"]["visdata"][r0:r1][sel][:, 0]          # (rows, chan, pol)
        flg = f["Data"]["flags"][r0:r1][sel][:, 0]
        ns = f["Data"]["nsamples"][r0:r1][sel][:, 0]
        ek = H["extra_keywords"]
        meta = dict(
            int_time=float(np.median(H["integration_time"][()])),
            pols=H["polarization_array"][()],
            positions={int(n) + 1: H["antenna_positions"][()][i]
                       for i, n in enumerate(H["antenna_numbers"][()])},
            pc_dec=float(np.degrees(ek["phase_center_dec"][()])),
            lat=float(H["latitude"][()]), lon=float(H["longitude"][()]),
        )
        freq = H["freq_array"][()].ravel()
    return (t[r0:r1][sel], a1[r0:r1][sel], a2[r0:r1][sel], vis, flg | (ns <= 0), freq, meta)


def read_reference_baselines(sets: Sequence[FileSet], refs: Sequence[int],
                             t0_mjd: float, t1_mjd: float,
                             include_autos: bool = False,
                             workers: int = 8) -> RefBaselineData:
    """Read baselines involving any of ``refs`` (1-based) for times in [t0, t1].

    Files are read in ``workers`` processes (h5py's per-chunk overhead,
    not the disk, bounds a single reader at ~40 MB/s)."""
    from concurrent.futures import ProcessPoolExecutor

    refs0 = sorted({int(r) - 1 for r in refs})
    jobs = [(i, sb, str(fs.files[sb])) for i, fs in enumerate(sets)
            for sb in range(N_SUBBANDS) if sb in fs.files]
    results: Dict[Tuple[int, int], object] = {}
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        # spawn, not fork: the service holds a live etcd gRPC channel, and
        # forked children inheriting one is what took preprocess down
        # (2026-10-16 GOAWAY too_many_pings).
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                                 mp_context=mp.get_context("spawn")) as pool:
            futs = {pool.submit(_read_one, p, refs0, t0_mjd, t1_mjd, include_autos): (i, sb)
                    for i, sb, p in jobs}
            for fut, key in futs.items():
                results[key] = fut.result()
    else:
        for i, sb, p in jobs:
            results[(i, sb)] = _read_one(p, refs0, t0_mjd, t1_mjd, include_autos)

    times_all: List[np.ndarray] = []
    per_set: List[Tuple[np.ndarray, Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]]] = []
    bl_key: Optional[Tuple[np.ndarray, np.ndarray]] = None
    freq_by_sb: Dict[int, np.ndarray] = {}
    meta: Dict[str, object] = {}
    files_used: List[str] = []
    missing: Dict[str, List[int]] = {}
    for i, fs in enumerate(sets):
        tset: Optional[np.ndarray] = None
        data_sb: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for sb in range(N_SUBBANDS):
            res = results.get((i, sb))
            if res is None:
                continue
            ts, aa1, aa2, vis, flg, freq, m = res
            meta = meta or m
            freq_by_sb[sb] = freq
            path = fs.files[sb]
            ut = np.unique(ts)
            nb = len(ts) // len(ut)
            order = np.lexsort((aa2, aa1, ts))                         # time, then baseline
            key = (aa1[order][:nb], aa2[order][:nb])
            if bl_key is None:
                bl_key = key
            elif not (np.array_equal(bl_key[0], key[0]) and np.array_equal(bl_key[1], key[1])):
                raise ValueError(f"baseline set differs in {path}")
            if tset is None:
                tset = ut
            elif not np.allclose(tset, ut, atol=1e-7):
                raise ValueError(f"time samples differ across subbands in set {fs.start_mjd}")
            shape = (len(ut), nb) + vis.shape[1:]
            data_sb[sb] = (vis[order].reshape(shape), flg[order].reshape(shape), ut)
            files_used.append(str(path))
        if tset is None:
            continue
        miss = [sb for sb in range(N_SUBBANDS) if sb not in data_sb]
        if miss:
            missing[f"{fs.start_mjd:.6f}"] = miss
        times_all.append(tset)
        per_set.append((tset, data_sb))
    if not per_set or bl_key is None:
        raise FileNotFoundError("no correlator data for the requested window")

    sbs = sorted(freq_by_sb)
    nchan_sb = len(freq_by_sb[sbs[0]])
    all_sb = list(range(N_SUBBANDS))
    # frequency axis over all 16 subbands (missing ones filled from the grid)
    df = float(np.median(np.diff(np.sort(freq_by_sb[sbs[0]]))))
    f_sb = {}
    for sb in all_sb:
        if sb in freq_by_sb:
            f_sb[sb] = freq_by_sb[sb]
        else:                                      # never needed if all present
            ref = sbs[0]
            f_sb[sb] = freq_by_sb[ref] - (sb - ref) * nchan_sb * df
    freqs = np.concatenate([f_sb[sb] for sb in all_sb])
    fo = np.argsort(freqs)
    times = np.concatenate(times_all)
    nbl, npol = len(bl_key[0]), len(meta["pols"])
    vis = np.zeros((nbl, len(times), len(freqs), npol), np.complex64)
    flags = np.ones((nbl, len(times), len(freqs), npol), bool)
    it = 0
    for tset, data_sb in per_set:
        for sb, (v, fl, _) in data_sb.items():
            c0 = sb * nchan_sb
            vis[:, it:it + len(tset), c0:c0 + nchan_sb] = np.transpose(v, (1, 0, 2, 3))
            flags[:, it:it + len(tset), c0:c0 + nchan_sb] = np.transpose(fl, (1, 0, 2, 3))
        it += len(tset)
    to = np.argsort(times)
    return RefBaselineData(
        times_mjd=times[to], int_time_s=float(meta["int_time"]), freqs_hz=freqs[fo],
        pols=np.asarray(meta["pols"]), ant1=bl_key[0] + 1, ant2=bl_key[1] + 1,
        vis=vis[:, to][:, :, fo], flags=flags[:, to][:, :, fo],
        antenna_positions=meta["positions"], phase_center_dec_deg=float(meta["pc_dec"]),
        lat_deg=float(meta["lat"]), lon_deg=float(meta["lon"]),
        files_used=files_used, missing_subbands=missing)
