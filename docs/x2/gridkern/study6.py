"""Owner-CSR entries PER REDUNDANCY CLASS (what K1 actually loops over) vs rate, for KB supports.

Classes: core baselines grouped at 5 cm (either orientation), placed at the class mean (E, N) at each
sub-band centre frequency (64 streams), as baseline_grid.build_value_map(kind="baselines") does.
Entries = sum over (stream, class) of footprint cells (no mirror-fold duplicates; ratio is what matters).
Cost model: chain = 2.64 + 6.1e-6 * entries(baselines-nearest scaled to the measured 114,048) us/image,
duty = chain * 31872 / 201326.6 (worst half). Survey 2026-12-04: KB 1.5 -> 253,893, KB 1.75 -> 348,667.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study as S  # noqa: E402
import study3 as B  # noqa: E402

key = np.round(np.stack([S.du, S.dv], 1) / 0.05).astype(np.int64)
key = np.where((key[:, :1] < 0) | ((key[:, :1] == 0) & (key[:, 1:] < 0)), -key, key)
uniq, inv = np.unique(key, axis=0, return_inverse=True)
inv = inv.ravel()
cdu = np.bincount(inv, S.du * np.where((np.round(S.du / 0.05) < 0) | ((np.round(S.du / 0.05) == 0)
                                                                        & (np.round(S.dv / 0.05) < 0)), -1, 1)) / np.bincount(inv)
cdv = np.bincount(inv, S.dv * np.where((np.round(S.du / 0.05) < 0) | ((np.round(S.du / 0.05) == 0)
                                                                        & (np.round(S.dv / 0.05) < 0)), -1, 1)) / np.bincount(inv)
print(f"classes {len(uniq)} (production 1748)")
cell = 1.0 / (S.N_IMG * S.PIX_RAD)
U = (cdu[:, None, None] / B.lam_c[None] / cell).ravel()
V = (cdv[:, None, None] / B.lam_c[None] / cell).ravel()


def ncells(x, W):
    if W == 1:
        return np.ones_like(x)
    ts = np.arange(-2, 3)
    c = np.floor(x)[:, None] + ts[None, :]
    return (np.abs(c - x[:, None]) < W / 2).sum(axis=1)


base_entries = float(len(U))
SCALE = 114048 / base_entries
IMG = 31872 / 201326.592
print(f"{'Wu':>5} {'Wv':>5} {'entries/value':>13} {'entries':>9} {'chain us':>8} {'duty':>5} {'rate':>6} {'gain':>6}")
for Wu, Wv in ((1, 1), (1.25, 1.25), (1.5, 1), (1, 1.5), (1.5, 1.25), (1.25, 1.5), (1.5, 1.5), (1.75, 1.25),
               (1.25, 1.75), (1.75, 1.5), (1.5, 1.75), (1.75, 1.75), (2, 1), (1, 2)):
    e = float(np.sum(ncells(U, Wu) * ncells(V, Wv)))
    ent = e * SCALE
    chain = 2.64 + 6.1e-6 * ent
    r, _, _ = B.best(1, 1, Wu, Wv)
    print(f"{Wu:5} {Wv:5} {e / base_entries:13.2f} {ent:9.0f} {chain:8.2f} {chain * IMG:5.3f} {r:6.3f} {r / 0.806:6.3f}",
          flush=True)
