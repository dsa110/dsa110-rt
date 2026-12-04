"""Minimal sigproc filterbank writer/reader for the pulsar track tap (psrfold).

The tap writes ``beam.fil``: ``nbits 32`` (float32), ``nifs 1``, ``nchans`` =
the search's sub-band streams (64 in 2x: stream ``g * n_sub + s``, descending
frequency), time-major (each sample = ``nchans`` little-endian float32).
Header keywords follow sigproc's ``filterbank_header`` (length-prefixed
keyword strings; ints int32, doubles float64, strings length-prefixed).
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

__all__ = ["FilterbankWriter", "header_bytes", "read_filterbank"]

_INT_KEYS = {"telescope_id", "machine_id", "data_type", "barycentric", "pulsarcentric",
             "nbits", "nchans", "nifs", "nbeams", "ibeam", "nsamples"}
_DBL_KEYS = {"az_start", "za_start", "src_raj", "src_dej", "tstart", "tsamp", "fch1",
             "foff", "refdm", "period"}
_STR_KEYS = {"source_name", "rawdatafile"}


def _s(b: str) -> bytes:
    e = b.encode("ascii", "replace")
    return struct.pack("<i", len(e)) + e


def header_bytes(hdr: dict) -> bytes:
    """``HEADER_START .. HEADER_END`` for ``hdr`` (known keys only, in order)."""
    out = [_s("HEADER_START")]
    for k, v in hdr.items():
        if v is None:
            continue
        if k in _INT_KEYS:
            out.append(_s(k) + struct.pack("<i", int(v)))
        elif k in _DBL_KEYS:
            out.append(_s(k) + struct.pack("<d", float(v)))
        elif k in _STR_KEYS:
            out.append(_s(k) + _s(str(v)))
        else:
            raise KeyError(f"unknown sigproc header key {k!r}")
    out.append(_s("HEADER_END"))
    return b"".join(out)


class FilterbankWriter:
    """Streaming float32 filterbank: header at open, ``write([n, nchans])`` appends."""

    def __init__(self, path, *, source_name: str, fch1: float, foff: float, nchans: int,
                 tsamp: float, tstart: float, telescope_id: int = 0, machine_id: int = 0,
                 src_raj: Optional[float] = None, src_dej: Optional[float] = None) -> None:
        self.path = Path(path)
        self.nchans = int(nchans)
        self.n_samples = 0
        hdr = dict(telescope_id=telescope_id, machine_id=machine_id, data_type=1,
                   rawdatafile=self.path.name, source_name=source_name, barycentric=0,
                   src_raj=src_raj, src_dej=src_dej, tstart=float(tstart), tsamp=float(tsamp),
                   nbits=32, fch1=float(fch1), foff=float(foff), nchans=self.nchans, nifs=1)
        self._f = open(self.path, "wb")
        self._f.write(header_bytes(hdr))

    def write(self, block: np.ndarray) -> None:
        a = np.ascontiguousarray(block, dtype="<f4")
        if a.ndim != 2 or a.shape[1] != self.nchans:
            raise ValueError(f"block {a.shape} vs nchans {self.nchans}")
        self._f.write(a.tobytes())
        self.n_samples += int(a.shape[0])

    def write_zeros(self, n: int, chunk: int = 65536) -> None:
        n = int(n)
        while n > 0:
            m = min(n, chunk)
            self.write(np.zeros((m, self.nchans), dtype=np.float32))
            n -= m

    def flush(self) -> None:
        if not self._f.closed:
            self._f.flush()

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    @property
    def closed(self) -> bool:
        return self._f.closed


def read_filterbank(path) -> Tuple[dict, np.ndarray]:
    """``(header, data [n, nchans])`` of a float32 / uint8 filterbank this module wrote."""
    raw = Path(path).read_bytes()
    pos = 0

    def rd_str():
        nonlocal pos
        n = struct.unpack_from("<i", raw, pos)[0]
        pos += 4
        s = raw[pos:pos + n].decode("ascii", "replace")
        pos += n
        return s

    if rd_str() != "HEADER_START":
        raise ValueError("not a sigproc filterbank")
    hdr = {}
    while True:
        k = rd_str()
        if k == "HEADER_END":
            break
        if k in _INT_KEYS:
            hdr[k] = struct.unpack_from("<i", raw, pos)[0]
            pos += 4
        elif k in _DBL_KEYS:
            hdr[k] = struct.unpack_from("<d", raw, pos)[0]
            pos += 8
        elif k in _STR_KEYS:
            hdr[k] = rd_str()
        else:
            raise ValueError(f"unknown header key {k!r}")
    dt = {32: "<f4", 8: "u1"}[int(hdr["nbits"])]
    data = np.frombuffer(raw, dtype=dt, offset=pos)
    nch = int(hdr["nchans"]) * int(hdr.get("nifs", 1))
    data = data[:(data.size // nch) * nch].reshape(-1, nch)
    hdr["header_bytes"] = pos
    return hdr, data
