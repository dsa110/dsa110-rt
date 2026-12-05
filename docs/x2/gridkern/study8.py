"""Search-side cost of the hybrid (KB box + fan-beam ring), and what 80-90 % load means.

Inputs (measured):
  * live, etcd /mon/search_rt/<sid>/compute/<g>, 2026-12-05 06:49 UTC (psr tap on): per half GPU
    duty, cycle wall p50/p99 (process_cycle: fetch + GPU + host + psr tap + C1 merge; cutouts run
    on another thread and are NOT included);
  * G2 60-min engine runs (g2fl60b, n09 halves 4/5 and n13 halves 6/7): per-stage us/image and the
    phase split (A: ring copy + K0/K1/FFT/L1 launches, sync; B: K3b/top-k/L2, sync; C: host);
  * PLAN.md section 0a: modelled chain us/image per KB support (baselines rest 2.64 + K1 6.1e-6/entry).

Model: images per cycle 31,872 (worst half), cycle 201.3 ms.
  GPU_X = GPU_live + (chain_X - chain_live) * images
  wall_X = GPU_X + H, with H the host time the GPU waits for:
    S (today's engine): H = live wall - live GPU (35.7 ms p50, 49.9 ms p99 on the worst half);
      phase A's ring copy (~27 ms) and launches (~10 ms) precede the GPU work every cycle, so
      extra GPU work does not hide them (assumed; up to ~10 ms of launch time may overlap);
    O (overlapped engine, a TARGET): ring copy of cycle k+1 during cycle k, graph launches,
      lagged Layer-1 so A and B need no host round trip: H = 10 ms p50 / 14 ms p99
      (b_host + c_host ~7 ms, psr tap <= 3 ms).
  utilisation u = wall p50 / cycle; a lag excursion of L drains in L * u / (1 - u).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study as S  # noqa: E402

CYCLE = 201.3                      # ms
IMG = 31872                        # images / cycle, worst half
# live worst half s1g0 (n01 half 0): GPU duty 0.568, wall p50 150.0, p99 164.2
GPU_LIVE = 0.568 * CYCLE
H50_S, H99_S = 150.0 - GPU_LIVE, 164.2 - GPU_LIVE
H50_O, H99_O = 10.0, 14.0           # b_host + c_host (~7) + psr tap (<= 3, budget)
CHAIN_LIVE = GPU_LIVE * 1e3 / IMG  # gridded nearest, us/image (G2: 3.50-3.62)
# G2 measured stage split, gridded (us/image)
ST = dict(k0=0.063, k1=0.852, fft=0.972, l1=0.024, k3b=1.486, topk=0.077, l2=0.072)
K1_PER_ENTRY = 6.1e-6              # us per owner-CSR entry per image
N_STREAM = 64                      # 16 chgroups x n_sub 4

# ------------------------------------------------------------------ ring path (fan beams)
e, n, core = S.e, S.n, S.core
ew = core & (np.abs(n) < 3)
ns = core & ~ew


def n_classes(x, tol=0.05):
    d = np.abs(x[:, None] - x[None, :])[np.triu_indices(len(x), 1)]
    return len(np.unique(np.round(d / tol)))


cE, cN = n_classes(e[ew]), n_classes(n[ns])
ent_ring = N_STREAM * (cE + cN)
print(f"intra-arm redundancy classes: EW-EW {cE}, NS-NS {cN} (of 1748); ring 1-D CSR entries "
      f"{ent_ring:,} per image (box K1 at nearest: 114,048)")

r_edge = 0.5 * S.FWHM * np.sqrt(np.log2(10.0))
N1D = 2048                          # 1-D grid at 45" output sampling: FoV 25.6 deg, |x| <= 0.11
fov1d = N1D * S.PIX_RAD
n_beam = int(np.ceil(2 * r_edge / S.PIX_RAD))
# 2-D image FFT work (fused 2-pass 256^2, pass 1 on 112 active lines, pass 2 c2r): ~241 x 256-pt
fft_img_units = (112 + 129) * 256 * 8
fft_ring_units = 2 * (N1D // 2) * np.log2(N1D)         # two c2r 2048-pt per image
parts = {                                               # (low, high) us/image
    "K1-ring (1-D CSR in the same staged pass)": (ent_ring * K1_PER_ENTRY, 1.5 * ent_ring * K1_PER_ENTRY),
    "1-D c2r FFT, 2 x 2048 (x1.5-3 small-FFT inefficiency)":
        (1.5 * ST["fft"] * fft_ring_units / fft_img_units, 3.0 * ST["fft"] * fft_ring_units / fft_img_units),
    f"K3b boxcar on {2 * n_beam} beams (x1-2)": (ST["k3b"] * 2 * n_beam / 65536, 2 * ST["k3b"] * 2 * n_beam / 65536),
    "ring pair max (prefix max over |m|, 1 query per EW beam)":
        (ST["k3b"] * 3 * n_beam / 65536, 2 * ST["k3b"] * 3 * n_beam / 65536),
    "ring Layer-1/2 + top-k": (0.01, 0.03),
    "extra launches / syncs": (0.0, 0.05),
}
lo = sum(v[0] for v in parts.values())
hi = sum(v[1] for v in parts.values())
print(f"\nring path, {n_beam} + {n_beam} fan beams at 45\":")
for k, (a, b) in parts.items():
    print(f"  {k:58s} {a:.3f} - {b:.3f} us/image")
print(f"  {'total':58s} {lo:.2f} - {hi:.2f} us/image = +{lo * IMG / 1e3:.1f} - {hi * IMG / 1e3:.1f} ms/cycle "
      f"= GPU duty +{lo * IMG / 1e3 / CYCLE:.3f} - {hi * IMG / 1e3 / CYCLE:.3f}")
RING_US = 0.5 * (lo + hi)

# ring efficiency incl. the 1-D nearest-cell taper (sinc(l / FoV_1d)) on the 45" fan grid
SE2, SN2 = 47 * 46, 35 * 34
fan45 = 0.554                                          # study7: <rho^1.5> at 45" spacing
q = np.linspace(-r_edge, r_edge, 401)
L, M = np.meshgrid(q, q, indexing="ij")
R2 = L ** 2 + M ** 2
ring = (R2 <= r_edge ** 2) & ((np.abs(L) > np.radians(1.55)) | (np.abs(M) > np.radians(1.55)))
g15 = np.exp(-4 * np.log(2) * R2 / S.FWHM ** 2) ** 1.5
taper = (SE2 * np.sinc(L / fov1d) + SN2 * np.sinc(M / fov1d)) / (SE2 + SN2)
t15 = float(np.sum((g15 * taper ** 1.5)[ring]) / np.sum(g15[ring]))
RING_RATE = fan45 * t15 * (0.968 - 0.717)
print(f"1-D nearest taper over the ring (N={N1D}): <t^1.5> = {t15:.4f}; ring adds {RING_RATE:.3f} of the "
      f"full-PB rate")

# ------------------------------------------------------------------ options
SCAL, BOX = 0.831, 0.717
opts = [  # name, chain us/image (PLAN 0a model; live for today), box rho
    ("today: gridded, nearest", CHAIN_LIVE, 0.806),
    ("baselines, nearest", 3.34, 0.806),
    ("KB 1.25 x 1.25", 3.70, 0.881),
    ("KB 1.5 x 1.5", 4.17, 0.922),
    ("KB 1.75 x 1.5", 4.44, 0.935),
    ("KB 1.75 x 1.75 (the plan)", 4.72, 0.943),
    ("KB 2 x 2", 2.64 + 4.00 * 0.70, 0.959),
]
print(f"\nworst half; rate = fraction of a perfect full-PB image (45\" scalloping included)")
print(f"{'option':34s} {'rate':>5s} {'us/img':>6s} {'GPU':>5s} |  S: u50   p99ms  drain600 | "
      f" O: u50   p99ms  drain600")
rows = []
for ring_on in (False, True):
    for name, chain, rho in opts:
        c = chain + (RING_US if ring_on else 0.0)
        rate = rho * SCAL * BOX + (RING_RATE if ring_on else 0.0)
        gpu = GPU_LIVE + (c - CHAIN_LIVE) * IMG / 1e3
        out = []
        for h50, h99 in ((H50_S, H99_S), (H50_O, H99_O)):
            u = (gpu + h50) / CYCLE
            p99 = gpu + h99
            drain = 0.6 * u / (1 - u) if u < 1 else float("inf")
            out.append((u, p99, drain))
        rows.append((name + (" + ring" if ring_on else ""), rate, c, gpu / CYCLE, out))
        (uS, pS, dS), (uO, pO, dO) = out
        flag = lambda p: "!" if p > 0.9 * CYCLE else " "  # noqa: E731
        print(f"{name + (' + ring' if ring_on else ''):34s} {rate:5.3f} {c:6.2f} {gpu / CYCLE:5.3f} |  "
              f"{uS:5.2f} {pS:6.1f}{flag(pS)} {dS:6.1f} s | {uO:5.2f} {pO:6.1f}{flag(pO)} {dO:6.1f} s")
print("('!' = wall p99 over the 181 ms gate; drain600 = time to clear a 600 ms lag excursion)")
