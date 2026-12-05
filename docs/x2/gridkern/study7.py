"""Alternative to imaging: per-arm fan beams, detected + dedispersed, co-added on a 2-D grid.

User idea (2026-12-05): form delay (voltage) beams across the full primary beam with the EW arm
alone (fan beams resolving l) and the NS arm alone (resolving m), detect + dedisperse each, and
co-add one EW and one NS beam per 2-D pixel, over a circle out to the 10 % point of the primary
beam. The arms add incoherently (the EW x NS cross baselines are not used) but there is no
gridding apodisation and the field is larger than the 256^2 image box.

Model (same Euclidean rate and Gaussian primary beam g as study.py, rate = int (g rho)^1.5):
  arm A with N_A antennas, fan beam at the source: cross-term S/N  ~ sqrt(N_A (N_A-1)) * B_A(dx) * D_A(dy)
    B_A = band-averaged power response along the arm's axis (scalloping between fan beams),
    D_A = decorrelation across it from the arm's non-straightness (antenna offsets from the
          fitted arm line) when the beam is steered to a strip centre dy away from the source;
  pixel S/N = (w_E S_E + w_N S_N) / sqrt(w_E^2 + w_N^2)  (fixed weights = the peak S/Ns, optimal)
  rho_fan = pixel S/N / sqrt(N (N-1)) (relative to a perfect image from all core cross baselines);
  rate_fan / rate_PB = <rho_fan^1.5>_offsets * (1 - g_edge^1.5)  (circle out to g = g_edge).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study as S  # noqa: E402

e, n, core = S.e, S.n, S.core
ew = core & (np.abs(n) < 3)
ns = core & ~ew
lam = S.lam.ravel()                                    # 3072 effective channels (m)
lam_c = float(np.median(lam))
NE, NN, N = int(ew.sum()), int(ns.sum()), int(core.sum())
print(f"core {N}: EW arm {NE}, NS arm {NN} (junction antenna counted in EW)")
print(f"baselines: EW-EW {NE * (NE - 1) // 2}, NS-NS {NN * (NN - 1) // 2}, cross {NE * NN}, "
      f"all {N * (N - 1) // 2}")


def line_fit(x, y):
    p = np.polyfit(x, y, 1)
    return p, y - np.polyval(p, x)


pE, rE = line_fit(e[ew], n[ew])                        # EW arm: n vs e
pN, rN = line_fit(n[ns], e[ns])                        # NS arm: e vs n
print(f"EW arm: e {e[ew].min():.0f}..{e[ew].max():.0f} m, residual n rms {rE.std():.3f} m max "
      f"{np.abs(rE).max():.3f} m; NS arm: n {n[ns].min():.0f}..{n[ns].max():.0f} m, residual e "
      f"rms {rN.std():.3f} m max {np.abs(rN).max():.3f} m")


def power_resp(pos, d):
    """Band-averaged cross-term power response of a delay beam of antennas at `pos` (m) to a
    direction offset `d` (rad) along that axis; 1 at d = 0."""
    pos = np.asarray(pos, float)
    out = np.zeros(len(d))
    for k in range(0, lam.size, 16):                   # every 16th channel is plenty
        ph = np.exp(2j * np.pi * pos[None, :] * np.asarray(d)[:, None] / lam[k])
        s = np.abs(ph.sum(axis=1)) ** 2
        out += (s - len(pos)) / (len(pos) * (len(pos) - 1))
    return out / len(range(0, lam.size, 16))


def fwhm_of(pos):
    d = np.linspace(0, 0.004, 4001)
    r = power_resp(pos, d)
    return 2 * d[np.argmax(r < 0.5)]


fE, fN = fwhm_of(e[ew]), fwhm_of(n[ns])
print(f"fan-beam FWHM: EW {np.degrees(fE) * 60:.2f}' ({np.degrees(fE) * 3600 / 45:.2f} px of 45\"), "
      f"NS {np.degrees(fN) * 60:.2f}' ({np.degrees(fN) * 3600 / 45:.2f} px)")

# primary beam: Gaussian, FWHM 1.2 lambda/D at 1405 MHz (study.py)
FW = S.FWHM
g_edge = 0.1
r_edge = 0.5 * FW * np.sqrt(np.log2(1 / g_edge))
print(f"PB FWHM {np.degrees(FW):.2f} deg; 10 % point at r = {np.degrees(r_edge):.2f} deg; "
      f"circle keeps {1 - g_edge ** 1.5:.3f} of the full-PB Euclidean rate (box: 0.717)")

# decorrelation across each arm (residual offsets), strip half-width for D >= 0.95
dd = np.linspace(0, 0.06, 601)
DE = power_resp(rE, dd)                                # EW beam vs m offset from its strip centre
DN = power_resp(rN, dd)
for name, D in (("EW (vs m)", DE), ("NS (vs l)", DN)):
    i95 = np.argmax(D < 0.95) if np.any(D < 0.95) else len(dd) - 1
    print(f"  {name}: D(0.5 deg) {np.interp(np.radians(0.5), dd, D):.3f}, D(1.5 deg) "
          f"{np.interp(np.radians(1.5), dd, D):.3f}, D(2.9 deg) {np.interp(np.radians(2.9), dd, D):.3f}"
          f"; D >= 0.95 out to {np.degrees(dd[i95]):.2f} deg")

SE0, SN0 = np.sqrt(NE * (NE - 1)), np.sqrt(NN * (NN - 1))
SALL = np.sqrt(N * (N - 1))
peak = np.hypot(SE0, SN0) / SALL
print(f"incoherent-arm S/N at a fan-beam peak (matched weights) = {peak:.3f} of a perfect image; "
      f"equal weights {(SE0 + SN0) / np.sqrt(2) / SALL:.3f}; Euclidean rate factor {peak ** 1.5:.3f}")
print(f"cross-shaped response: a source lights its EW row at {SE0 ** 2 / (SE0 ** 2 + SN0 ** 2):.2f}"
      f" and its NS column at {SN0 ** 2 / (SE0 ** 2 + SN0 ** 2):.2f} of its peak")

PIX = S.PIX_RAD                                        # 45"
off = np.linspace(-0.5, 0.5, 41)                       # source offset within a cell (cells)


def fan_rate(sp_e, sp_n):
    """<rho^1.5> over source offsets for fan beams every sp_e (EW) / sp_n (NS) radians."""
    BE = power_resp(e[ew], off * sp_e)
    BN = power_resp(n[ns], off * sp_n)
    rho = (SE0 ** 2 * BE[:, None] + SN0 ** 2 * BN[None, :]) / np.hypot(SE0, SN0) / SALL
    return float(np.mean(rho ** 1.5)), float(rho.min())


# image pixel scalloping at 45": exact natural-weighted PSF of all core cross baselines
du, dv = S.du, S.dv
chs = lam[::16]
psf = np.zeros((off.size, off.size))
for lk in chs:
    au = 2 * np.pi * np.outer(off * PIX, du) / lk      # [nx, nb]
    av = 2 * np.pi * np.outer(off * PIX, dv) / lk
    psf += (np.cos(au) @ np.cos(av).T - np.sin(au) @ np.sin(av).T) / du.size   # cos(a + b)
psf /= chs.size
img_s15 = float(np.mean(np.clip(psf, 0, None) ** 1.5))
print(f"\nimage pixel scalloping (45\" pixels, source anywhere in a pixel): <s^1.5> = {img_s15:.3f}, "
      f"worst s = {psf.min():.3f}")

circle = 1 - g_edge ** 1.5
print("\nfan-beam grid                 <rho^1.5>  worst rho  rate/PB (circle)  beams EW + NS  co-add pixels")
cases = [("on a beam (no scalloping)", None, None), ("every 45\" (the image grid)", PIX, PIX),
         ("every 1' (legacy spacing)", np.radians(1 / 60), np.radians(1 / 60)),
         ("every half fan-beam FWHM", 0.5 * fE, 0.5 * fN)]
res = {}
for name, se, sn in cases:
    if se is None:
        f15, rmin = peak ** 1.5, peak
        nb = npx = "-"
    else:
        f15, rmin = fan_rate(se, sn)
        nb = f"{int(np.ceil(2 * r_edge / se))} + {int(np.ceil(2 * r_edge / sn))}"
        npx = f"{np.pi * r_edge ** 2 / (se * sn):,.0f}"
    res[name] = f15
    print(f"  {name:28s} {f15:.3f}      {rmin:.3f}      {f15 * circle:.3f}           {nb:>11s}   {npx:>9s}")

f45 = res["every 45\" (the image grid)"]
box = 0.717
print("\nEuclidean FRB rate relative to a perfect image of the full primary beam")
print("(both schemes charged the same 45\" sampling loss; source anywhere in a cell):")
for name, rg in (("today, nearest-cell imaging in the box", 0.806), ("planned, KB 1.75 x 1.75 in the box", 0.943)):
    print(f"  {name:44s} {rg:.3f} x {img_s15:.3f} x {box:.3f} = {rg * img_s15 * box:.3f}")
print(f"  {'fan beams co-added, circle to the 10 % point':44s} {f45:.3f} x {circle:.3f}         = {f45 * circle:.3f}")
kb = 0.943 * img_s15 * box
print(f"  {'hybrid: KB box + fan co-add in the annulus':44s} {kb:.3f} + {f45:.3f} x {circle - box:.3f} = "
      f"{kb + f45 * (circle - box):.3f}")
print(f"  (image searches {250 ** 2:,} pixels; the 45\" fan co-add circle has {np.pi * r_edge ** 2 / PIX ** 2:,.0f})")
