"""Stokes V support: cross-hand calibration conventions and the X-Y phase table (2026-12-12).

Conventions (one place; everything V uses these):

* Polarisation index 0 = X = the correlator's first voltage pol (the production files label it XX = -5),
  index 1 = Y (YY = -6). The cross-hand files (`*_sbNN_xy.hdf5`) carry XY (-7) and YX (-8) for the same
  baselines, where for a baseline (ant_1, ant_2): XX = <x_1 x_2*>, YY = <y_1 y_2*>, XY = <x_1 y_2*>, YX = <y_1 x_2*>.
* Gains G (nant, nchan, 2) as from msprep.load_bcal (CASA: V_ms = g_1 conj(g_2) V_true per pol). The per-pol
  reference phases of a bcal are arbitrary, so the gains are first RE-REFERENCED to one antenna R (both pols of
  R get phase 0); what is left is ONE array-wide X-Y phase phi(nu) = arg g_x,R - arg g_y,R (the true gains of R):
      XY_cal = XY / (g_x,1 conj(g_y,2)) * exp(-1j phi),   YX_cal = YX / (g_y,1 conj(g_x,2)) * exp(+1j phi)
  phi is tied to R: a table measured with R is valid for any later bcal once that bcal is re-referenced to R.
* Stokes (linear feeds, fixed parallactic angle): I = (XX+YY)/2, Q = (XX-YY)/2, U = (XY+YX)/2,
  V = -i (XY - YX)/2. For a trial phase phi applied to data calibrated with phi = 0:
      V(phi) = cos(phi) V0 - sin(phi) U0,   U(phi) = cos(phi) U0 + sin(phi) V0
  so a wrong phi rotates V into U (and back); phi and phi + pi differ only in the sign of V.

* FILES -> this convention (ms_cross_from_file). The correlator (services/slow_corr_kernel.py, compute_split /
  compute_cross_split / correlate_reference_numpy) writes, for a file baseline (ant_1, ant_2):
      production XX (-5) = <x_2 x_1*>, YY (-6) = <y_2 y_1*>         (dsamfs: conj(E_ant1) E_ant2)
      cross-hand "XY" (-7) = <x_2 y_1*>, "YX" (-8) = <y_2 x_1*>      (X taken from ant_2, the unconjugated side)
  The MS convention used here (msprep writes DATA = conj(uvh5)) is XX = <x_1 x_2*>, XY = <x_1 y_2*>, YX = <y_1 x_2*>,
  hence XX = conj(file XX), YY = conj(file YY), but XY = conj(file "YX") and YX = conj(file "XY"): conjugate AND SWAP
  the cross hands. Without the swap the cross-gain divisors below do not match the data (each baseline is left with
  the antennas' own X-Y phases, phi_1 + phi_2, so V decorrelates: measured from a bcal, the coherence factor is ~0.01).
  A 4-pol MS (corr types XX, XY, YX, YY) must be filled the same way. A table records the mapping it was solved with
  ("cross_mapping": "expected" = the swap above, "swapped" = the file labels were found reversed).
* refant in a table is the G row index = the uvh5 antenna number (0-based) = DSA-110 antenna name - 1 ("refant_name").

Table file (JSON): {"refant": int, "freq_hz": [...], "phi_rad": [...], "method": str, "created_utc": str, ...};
the solver is dsart.slowtrans.xyphase_solve.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np


def rereference(G: np.ndarray, refant: int) -> np.ndarray:
    """Per-pol phase re-reference: G[:, c, p] *= exp(-i arg G[refant, c, p]). G (nant, nchan, npol)."""
    G = np.asarray(G)
    ref = G[refant]
    ph = np.where(np.abs(ref) > 0, ref / np.where(np.abs(ref) > 0, np.abs(ref), 1.0), 1.0)
    return (G * np.conj(ph)[None, ...]).astype(G.dtype, copy=False)


def cross_gain_divisors(G: np.ndarray, a1: np.ndarray, a2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(g_x,1 conj(g_y,2), g_y,1 conj(g_x,2)) per baseline-row and channel: shapes (nrow, nchan)."""
    gxy = G[a1, :, 0] * np.conj(G[a2, :, 1])
    gyx = G[a1, :, 1] * np.conj(G[a2, :, 0])
    return gxy, gyx


def ms_cross_from_file(xy_file, yx_file, mapping: str = "expected"):
    """(XY, YX) in this module's MS convention from a cross-hand file's (-7 "XY", -8 "YX") data (see the module
    docstring): "expected" -> (conj(file YX), conj(file XY)); "swapped" (file labels reversed) -> (conj(file XY),
    conj(file YX)). The parallel hands are plain conjugates (XX = conj(file XX))."""
    if mapping == "expected":
        return np.conj(yx_file), np.conj(xy_file)
    if mapping == "swapped":
        return np.conj(xy_file), np.conj(yx_file)
    raise ValueError(f"unknown cross-hand mapping {mapping!r} (expected|swapped)")


def apply_xy_phase(xy: np.ndarray, yx: np.ndarray, phi: np.ndarray | float, chan_axis: int = -1):
    """Return (xy * exp(-i phi), yx * exp(+i phi)); phi broadcasts along chan_axis (1-D per channel or scalar)."""
    phi = np.asarray(phi, dtype=float)
    if phi.ndim == 1:
        shape = [1] * np.ndim(xy)
        shape[chan_axis] = phi.size
        phi = phi.reshape(shape)
    e = np.exp(-1j * phi)
    return xy * e, yx * np.conj(e)


def stokes_linear(xx, xy, yx, yy) -> tuple:
    """(I, Q, U, V) from calibrated linear correlations."""
    return (xx + yy) / 2, (xx - yy) / 2, (xy + yx) / 2, -1j * (xy - yx) / 2


def v_of_phi(v0, u0, phi):
    """V for a trial X-Y phase phi given V0, U0 made with phi = 0 (images or visibilities)."""
    return np.cos(phi) * v0 - np.sin(phi) * u0


def phi_on_grid(tab: dict, freq_hz: np.ndarray) -> np.ndarray:
    """Table phase interpolated onto freq_hz (unwrapped interpolation; outside the table: nearest)."""
    f = np.asarray(tab["freq_hz"], float)
    p = np.unwrap(np.asarray(tab["phi_rad"], float))
    o = np.argsort(f)
    return np.interp(np.asarray(freq_hz, float), f[o], p[o])


def save_table(path: str, tab: dict) -> str:
    tab = dict(tab)
    for k in ("freq_hz", "phi_rad"):
        tab[k] = [float(x) for x in np.asarray(tab[k]).ravel()]
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(tab, f, indent=1)
    os.replace(tmp, path)
    return path


def load_table(path_or_dir: str | None) -> dict | None:
    """A table file, or the newest xyphase_*.json in a directory; None when there is none."""
    if not path_or_dir:
        return None
    path = path_or_dir
    if os.path.isdir(path_or_dir):
        c = sorted(glob.glob(os.path.join(path_or_dir, "xyphase_*.json")), key=os.path.getmtime)
        if not c:
            return None
        path = c[-1]
    if not os.path.exists(path):
        return None
    with open(path) as f:
        tab = json.load(f)
    tab["_path"] = path
    return tab
