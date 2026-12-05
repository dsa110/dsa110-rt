"""recv_ring._classify_tags (flag-byte LUT, 2026-12-05) is bit-identical to the mask cascade
it replaced (the numpy twin of rx4_classify used by the pread path)."""
from __future__ import annotations

import numpy as np

from dsart.transport import recv_ring as rr

W = np.uint64(0xFFFFFFFFFFFFFFFF)
M = np.uint64((1 << 56) - 1)


def _cascade(tags, t_first, max_end, t_buf):
    """The pre-2026-12-05 implementation, verbatim."""
    n = tags.shape[1]
    seq = (np.uint64(t_first) + np.arange(n, dtype=np.uint64))[None, :]
    writing = tags == W
    ts = tags & M
    fl = (tags >> np.uint64(56)).astype(np.uint8)
    v = np.full(tags.shape, rr.RV_MISSING, dtype=np.uint8)
    match = (ts == seq) & ~writing
    present = match & ((fl & 0x01) != 0)
    hole = match & ~present & ((fl & 0x02) != 0)
    mism = match & ~present & ~hole & ((fl & 0x04) != 0)
    pv = (rr.RV_PRESENT | np.where(fl & 0x08, rr.RV_RFI_WARMING_UP, 0)
          | np.where(fl & 0x10, rr.RV_NOISE_WARMUP, 0)
          | np.where(fl & 0x20, rr.RV_ROW_GUARD, 0)).astype(np.uint8)
    v[present] = pv[present]
    v[hole] = rr.RV_HOLE
    v[mism] = rr.RV_PATTERN_MISMATCH
    v[~writing & (ts > seq) & ((fl & 0x07) != 0)] = rr.RV_LAPPED
    lap_w = writing & (max_end.astype(np.uint64)[:, None] > seq + np.uint64(t_buf))
    v[lap_w] = rr.RV_LAPPED
    return v


def _tag(seq, fl):
    return (np.uint64(fl) << np.uint64(56)) | (np.asarray(seq, dtype=np.uint64) & M)


def _check(tags, t_first, max_end, t_buf):
    got = rr._classify_tags(tags, t_first, max_end, t_buf)
    want = _cascade(tags, t_first, max_end, t_buf)
    assert got.dtype == np.uint8 and got.shape == tags.shape
    np.testing.assert_array_equal(got, want)
    got[...] = 0                                    # callers write into the result


def test_every_flag_byte_in_every_seq_relation():
    t_first, n, t_buf = 1_000_000, 256, 4096
    seq = t_first + np.arange(n, dtype=np.uint64)
    fl = np.arange(256, dtype=np.uint64)
    rows = [_tag(seq, fl), _tag(seq + 7, fl), _tag(seq - 3, fl),
            np.full(n, W, dtype=np.uint64), np.full(n, W, dtype=np.uint64)]
    tags = np.stack(rows)
    for me in (np.zeros(5, np.uint64), np.full(5, t_first + n + t_buf + 1, np.uint64)):
        _check(tags, t_first, me, t_buf)
    _check(tags[:1].copy(), t_first, np.zeros(1, np.uint64), t_buf)      # all-match fast path


def test_random_windows_match_the_cascade():
    rng = np.random.default_rng(20261205)
    for trial in range(300):
        s, n, t_buf = int(rng.integers(1, 70)), int(rng.integers(1, 400)), 8192
        t_first = int(rng.integers(0, 1 << 40))
        seq = (t_first + np.arange(n, dtype=np.uint64))[None, :].repeat(s, 0)
        kind = rng.integers(0, 10, size=(s, n)) if trial % 3 else np.zeros((s, n), int)
        off = np.where(kind == 1, rng.integers(1, 9000, size=(s, n)),
                       np.where(kind == 2, -rng.integers(1, 9000, size=(s, n)), 0))
        fl = np.where(rng.random((s, n)) < 0.8, 0x01 | (rng.integers(0, 8, (s, n)) << 3),
                      rng.integers(0, 256, (s, n))).astype(np.uint64)
        tags = _tag((seq.astype(np.int64) + off).astype(np.uint64), fl)
        tags[kind == 3] = W
        me = (t_first + rng.integers(0, n + 2 * t_buf, size=s)).astype(np.uint64)
        _check(tags, t_first, me, t_buf)
