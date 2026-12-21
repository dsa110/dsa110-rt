"""HI zoom constants (IMPLEMENTATION_SPEC.md, 2026-12-21). Owned by the writer part; the producer (corr_slow) and the
dashboard import these too, so change them only together with the spec."""
from __future__ import annotations

import numpy as np

#: sb06 = corr node cn 10 = lxd110h10 = n10.pro.pvt
HIZOOM_CHGROUP = 6
HIZOOM_CN = 10
HIZOOM_NODE = "n10.pro.pvt"
#: first local coarse channel (system channel 3576); HI sits at local 263.18
CHAN_LO = 248
NCHAN = 32
#: fine bins per coarse channel
M = 32
NFINE = NCHAN * M                       # 1024
NANT = 96
NBLS = NANT * (NANT + 1) // 2           # 4656
#: bada pols 0 and 1 (XX, YY)
NPOL = 2
#: blocks per integration (12.884901888 s)
NBLK_INT = 96
TSAMP_BLOCK_S = 0.134217728
T_INT_S = NBLK_INT * TSAMP_BLOCK_S      # 12.884901888
#: fine spectra per block (spool marker: n_spectra = n_blocks * 128)
SPECTRA_PER_BLOCK = 128
#: 4-bit rounding-noise floor of an auto spectrum, in the stored units (32 * 2/12)
QUANT_FLOOR_AUTO = 32.0 * 2.0 / 12.0
#: integrations per HDF5 file (~5.15 min, ~0.9 GB)
NINT_PER_FILE = 24

ETCD_KEY = "/cnf/hizoom"
SPOOL_DIR = "/dev/shm/dsart-hizoom"
NODE_DATA_DIR = "/home/ubuntu/data/hizoom"
H23_DATA_DIR = "/dataz/dsa110/hizoom"
KEEP_DAYS = 7
#: h23 puller deletes the oldest date dirs while /dataz has less than this free
MIN_FREE_BYTES_H23 = 3 * 10 ** 12

#: frequency convention (dsamfs label convention): channel centre = F_TOP_HZ - (CH0 + L) * DF_HZ
F_TOP_HZ = 1530e6
DF_HZ = 250e6 / 8192                    # 30517.578125 Hz coarse channel
DF_FINE_HZ = DF_HZ / M                  # 953.67431640625 Hz
CH0_CHGROUP = 1024 + HIZOOM_CHGROUP * 384   # 3328: system channel of local channel 0 of sb06
F_HI_HZ = 1420.405752e6
C_M_S = 299792458.0
C_KMS = C_M_S / 1e3

#: spool / file vocabulary
FINE_ORDER = "descending_sky_freq"
UNITS = "mean per fine spectrum, 4-bit level^2"
SUBBAND_TAG = "sb%02d" % HIZOOM_CHGROUP     # "sb06"


def coarse_centre_hz(local_ch):
    """Centre frequency (Hz) of local coarse channel L of sb06 (dsamfs label convention)."""
    return F_TOP_HZ - (CH0_CHGROUP + np.asarray(local_ch, dtype=np.float64)) * DF_HZ


def fine_offset(j):
    """Offset of baseband fine bin j (0..31, after fftshift + half-bin twist) from its coarse centre, in channels."""
    return (np.asarray(j, dtype=np.float64) - (M - 1) / 2.0) / M


def stored_index(local_ch, j):
    """Stored position s of (local coarse channel L, baseband fine bin j): s = (L - CHAN_LO) * 32 + (31 - j)."""
    return (np.asarray(local_ch) - CHAN_LO) * M + (M - 1 - np.asarray(j))


def fine_freq_hz() -> np.ndarray:
    """(1024,) sky frequency (Hz) of every fine bin in STORED order (descending sky frequency, = IF-ascending).

    f(L, j) = 1530e6 - (3328 + L) * DF + x_j * DF with x_j = (j - 15.5) / 32 (sky frequency INCREASES with j), and
    stored position s = (L - 248) * 32 + (31 - j).
    """
    s = np.arange(NFINE)
    L = CHAN_LO + s // M
    j = (M - 1) - (s % M)
    return coarse_centre_hz(L) + fine_offset(j) * DF_HZ


def bls_index(a, b):
    """bada baseline index for antenna indices b <= a: a*(a+1)/2 + b."""
    a = np.asarray(a)
    return a * (a + 1) // 2 + np.asarray(b)


def baseline_antennas(nant: int = NANT):
    """(ant1, ant2) index arrays (NBLS,) in bada order: ant1 = b, ant2 = a, b <= a; vis = conj(E_b) * E_a."""
    a_idx = np.concatenate([np.full(a + 1, a) for a in range(nant)]).astype(np.int32)
    b_idx = np.concatenate([np.arange(a + 1) for a in range(nant)]).astype(np.int32)
    return b_idx, a_idx


def auto_bls(nant: int = NANT) -> np.ndarray:
    """bada baseline indices of the autocorrelations (a == b), in antenna-index order."""
    a = np.arange(nant)
    return bls_index(a, a)


def radio_velocity_kms(freq_hz) -> np.ndarray:
    """Radio-convention velocity (km/s) w.r.t. the HI rest frequency."""
    return C_KMS * (F_HI_HZ - np.asarray(freq_hz, dtype=np.float64)) / F_HI_HZ
