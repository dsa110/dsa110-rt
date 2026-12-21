"""PFB response model and the HI-zoom correction matrix K = B @ inv(A).

Clean port of scratch/hizoom/pfb_model.py (study: scratch/hizoom/DSA110_HI_zoom_study.pdf) restricted to what K needs.
Model: a 32-point second-stage FFT behind the critically sampled 4-tap Hamming F-engine PFB (8192 channels of
30.517578125 kHz). Frequencies are in units of the coarse channel spacing, x = (f - f_c) / df_c.

A coarse channel's time series is sampled at df_c, so the second-stage response is PERIODIC in x with period 1: fine
bin j of coarse channel c collects sky power at x_j + k (k = 0, +-1, ...) weighted by the coarse response |H(x)|^2.

K maps the measured fine spectrum (IF-ascending order, i.e. the HI-zoom STORED order) to what an ideal single-stage
spectrometer with the same fine-channel shape would have measured: it removes the scalloping and the +-1 channel
images, keeps the native rectangular-FFT fine response, and replicates the end channels as the sky beyond the window
(exact for continuum / a smooth bandpass). Linear, so it applies equally to integrated visibilities.

numpy only; python 3.8 compatible (the h23 puller runs in casa38).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

#: bump when the model changes so stale caches are not reused
MODEL_VERSION = 1
DEFAULT_CACHE_DIR = Path(os.environ.get("DSART_HIZOOM_CACHE", "~/.cache/dsart")).expanduser()


def window(name: str, L: int) -> np.ndarray:
    n = np.arange(L)
    if name.startswith("gham"):                     # generalised Hamming: a - (1 - a) cos
        a = float(name[4:])
        return a - (1 - a) * np.cos(2 * np.pi * n / (L - 1))
    if name == "hamming":
        return 0.54 - 0.46 * np.cos(2 * np.pi * n / (L - 1))
    if name == "hann":
        return 0.5 - 0.5 * np.cos(2 * np.pi * n / (L - 1))
    if name == "blackman":
        return 0.42 - 0.5 * np.cos(2 * np.pi * n / (L - 1)) + 0.08 * np.cos(4 * np.pi * n / (L - 1))
    if name in ("rect", "none", "boxcar"):
        return np.ones(L)
    raise ValueError(name)


def prototype(n_chan: int = 512, taps: int = 4, win: str = "hamming") -> np.ndarray:
    """CASPER pfb_fir-style prototype: sinc spanning `taps` channel lengths x window, unit DC gain.
    win may carry a CASPER fwidth as "hamming*0.95" (sinc main-lobe scale)."""
    L = taps * n_chan
    t = (np.arange(L) - (L - 1) / 2) / n_chan
    fw = 1.0
    if "*" in win:
        win, fw = win.split("*")[0], float(win.split("*")[1])
    h = np.sinc(fw * t) * window(win, L)
    return h / h.sum()


def coarse_response(x, n_chan: int = 512, taps: int = 4, win: str = "hamming") -> np.ndarray:
    """|H(x)|^2 of one coarse channel at offsets x (channel units). Large n_chan -> the continuous shape."""
    h = prototype(n_chan, taps, win)
    n = np.arange(h.size) - (h.size - 1) / 2
    x = np.atleast_1d(np.asarray(x, float))
    out = np.empty(x.size)
    for s in range(0, x.size, 2048):                 # chunked DTFT
        xs = x[s:s + 2048]
        out[s:s + 2048] = np.abs(np.exp(-2j * np.pi * np.outer(xs, n) / n_chan) @ h) ** 2
    return out


def fine_centres(M: int = 32, half_bin: bool = True) -> np.ndarray:
    """Fine-bin centres in x. half_bin: shifted by half a fine bin (the coarse edge falls BETWEEN bins: x_j =
    (j - 15.5) / 32 for M = 32); otherwise the plain FFT grid (k - M/2) / M."""
    k = np.arange(M)
    return (k - M / 2 + (0.5 if half_bin else 0.0)) / M


def fine_kernel(x, xj: float, M: int = 32, win2: str = "rect") -> np.ndarray:
    """|second-stage response|^2 of the fine bin centred at xj (periodic in x with period 1), unit peak."""
    w = window(win2, M) if win2 != "rect" else np.ones(M)
    m = np.arange(M)
    r = np.exp(2j * np.pi * np.outer(np.asarray(x) - xj, m)) @ w
    return np.abs(r) ** 2 / np.abs(w.sum()) ** 2


def fine_response(x, M: int = 32, half_bin: bool = True, n_chan: int = 512, taps: int = 4,
                  win: str = "hamming", win2: str = "rect") -> np.ndarray:
    """R[j, i] = |H(x_i)|^2 * D_j(x_i): power response of fine bin j (of coarse channel 0) to sky at x_i."""
    H2 = coarse_response(x, n_chan, taps, win)
    xc = fine_centres(M, half_bin)
    return np.array([H2 * fine_kernel(x, xj, M, win2) for xj in xc])


def expected_spectrum(S_of_x, n_coarse: int, M: int = 32, half_bin: bool = True, taps: int = 4,
                      win: str = "hamming", win2: str = "rect", oversamp: int = 64, span: float = 2.5,
                      n_chan: int = 512, c0: int = 0):
    """Expected (noise-free) up-channelised power for a sky spectrum S_of_x(X) on the GLOBAL axis X (coarse channel c
    centred at X = c, c = c0 .. c0 + n_coarse - 1), by direct integration of the response (independent of A).
    Returns (X_fine (n_coarse*M,), P (n_coarse*M,)) in IF-ascending order."""
    dx = 1.0 / (M * oversamp)
    xl = np.arange(-span, span + dx / 2, dx)
    R = fine_response(xl, M, half_bin, n_chan=n_chan, taps=taps, win=win, win2=win2) * dx
    xc = fine_centres(M, half_bin)
    Xf, P = [], []
    for c in range(c0, c0 + n_coarse):
        Xf.append(c + xc)
        P.append(R @ S_of_x(c + xl))
    return np.concatenate(Xf), np.concatenate(P)


def full_matrix(n_coarse: int, M: int = 32, half_bin: bool = True, taps: int = 4, win: str = "hamming",
                win2: str = "rect", n_chan: int = 512, oversamp: int = 16, span: float = 2.5,
                edge: str = "replicate") -> np.ndarray:
    """A[(c,j), (c',k)]: expected power in fine bin j of coarse channel c for unit sky confined to the ideal box fine
    bin k of channel c' (sky piecewise constant on the fine grid). Captures scalloping, the +-1 channel images and the
    rectangular 32-pt FFT's sidelobes together. Sky beyond the window: replicate the end channel (edge='replicate')
    or zero. P = A @ S_box."""
    assert half_bin, "bin edges below assume the half-bin grid"
    dx = 1.0 / (M * oversamp)
    x = np.arange(-span + dx / 2, span, dx)
    R = fine_response(x, M, half_bin, n_chan=n_chan, taps=taps, win=win, win2=win2) * dx      # (M, nx)
    N = n_coarse * M
    A = np.zeros((N, N))
    off = np.floor((x + 0.5) * M).astype(int)          # fine-bin index relative to the start of channel c
    for c in range(n_coarse):
        cols = c * M + off
        if edge == "replicate":
            cc = np.clip(cols // M, 0, n_coarse - 1)   # outside -> same fine position in the end channel
            cols = cc * M + (cols % M)
            keep = np.ones_like(cols, bool)
        else:
            keep = (cols >= 0) & (cols < N)
        for j in range(M):
            np.add.at(A[c * M + j], cols[keep], R[j, keep])
    return A


def nopfb_matrix(n_coarse: int, M: int = 32, half_bin: bool = True, win2: str = "rect", oversamp: int = 16,
                 edge: str = "replicate") -> np.ndarray:
    """B[(c,j), (c',k)]: response of an ideal single-stage spectrometer with the same fine-channel shape (the 32-pt
    FFT main period, no coarse PFB) to unit sky in box fine bin (c',k). Rows sum to 1."""
    dx = 1.0 / (M * oversamp)
    y = np.arange(-0.5 + dx / 2, 0.5, dx)
    D = fine_kernel(y, 0.0, M, win2)
    D = D / D.sum()
    xc = fine_centres(M, half_bin)
    N = n_coarse * M
    Bm = np.zeros((N, N))
    for c in range(n_coarse):
        for j in range(M):
            X = xc[j] + y                               # offset from channel c centre
            cols = c * M + np.floor((X + 0.5) * M).astype(int)
            if edge == "replicate":
                cc = np.clip(cols // M, 0, n_coarse - 1)
                cols = cc * M + (cols % M)
                keep = np.ones_like(cols, bool)
            else:
                keep = (cols >= 0) & (cols < N)
            np.add.at(Bm[c * M + j], cols[keep], D[keep])
    return Bm


def compute_correction_matrix(nchan: int = 32, taps: int = 4, win: str = "hamming", M: int = 32,
                              n_proto: int = 512) -> np.ndarray:
    """K = B @ inv(A), (nchan*M, nchan*M) float64, no caching. n_proto is the prototype length parameter (512 ~ the
    continuous shape of the real 8192-channel F-engine)."""
    A = full_matrix(nchan, M, True, taps, win, n_chan=n_proto)
    B = nopfb_matrix(nchan, M)
    return B @ np.linalg.inv(A)


def _cache_path(cache_dir: Path, nchan: int, taps: int, win: str, M: int, n_proto: int) -> Path:
    tag = "v%d_nchan%d_taps%d_%s_M%d_np%d" % (MODEL_VERSION, nchan, taps, win, M, n_proto)
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in tag)
    if safe != tag:                                     # e.g. "hamming*0.95": keep names unique
        safe += "_" + hashlib.sha1(tag.encode()).hexdigest()[:8]
    return cache_dir / ("hizoom_K_%s.npy" % safe)


def correction_matrix(nchan: int = 32, taps: int = 4, win: str = "hamming", M: int = 32, n_proto: int = 512,
                      cache_dir=None, use_cache: bool = True) -> np.ndarray:
    """K = B @ inv(A) for the HI-zoom window (32 coarse channels x 32 fine bins, 4-tap Hamming, half-bin grid,
    replicated edges): (1024, 1024) float64. Apply as K @ P with P in IF-ascending (= HI-zoom stored) order.

    Cached to <cache_dir>/hizoom_K_<params>.npy (default ~/.cache/dsart, or $DSART_HIZOOM_CACHE); a cache that
    cannot be read or written is silently bypassed.
    """
    cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else DEFAULT_CACHE_DIR
    path = _cache_path(cache_dir, nchan, taps, win, M, n_proto)
    N = nchan * M
    if use_cache and path.exists():
        try:
            K = np.load(path)
            if K.shape == (N, N) and K.dtype == np.float64 and np.all(np.isfinite(K)):
                return K
        except Exception:                               # noqa: BLE001 - corrupt cache: recompute
            pass
    K = compute_correction_matrix(nchan, taps, win, M, n_proto)
    if use_cache:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp%d" % os.getpid())
            with open(tmp, "wb") as fh:
                np.save(fh, K)
            os.replace(tmp, path)
        except OSError:
            pass
    return K
