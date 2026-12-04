"""Fractional-support KB kernels at the owner (baselines placement, sigma 1): entries x Wu*Wv on average.
Cost model: CP1 measured baselines-ns4 chain 3.34 us/image with K1 0.70 us at 114k entries, K1 proportional
to entries (6.1e-6 us/entry); worst half 31,872 images per 201.3 ms cycle."""
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import study as S  # noqa: E402,F401
import study3 as B  # noqa: E402


def entries(Wu, Wv):
    u, v = B.uv_sb(1, 1)

    def cnt(x, W):
        if W == 1:
            return np.ones_like(x)
        ts = np.arange(-int(np.ceil(W / 2)) - 1, int(np.ceil(W / 2)) + 2)
        c = np.floor(x)[:, None] + ts[None, :]
        return (np.abs(c - x[:, None]) < W / 2).sum(axis=1)
    return float(np.mean(cnt(u, Wu) * cnt(v, Wv)))


base = 0.806
K1, REST, IMG = 0.70, 3.34 - 0.70, 31872 / 201326.592
for Wu, Wv in ((1, 1), (1.5, 1), (2, 1), (1.5, 1.5), (2, 1.5), (1.75, 1.75), (2.5, 1), (2, 2), (2.5, 1.5)):
    r, ku, kv = B.best(1, 1, Wu, Wv)
    e = entries(Wu, Wv)
    chain = REST + K1 * e
    print(f"KB Wu {Wu:4} Wv {Wv:4}: rate {r:.3f} (x{r / base:.3f})  entries x{e:.2f}  chain {chain:.2f} us"
          f"  duty {chain * IMG:.2f}  beta_u {ku[0] if ku else '-'} beta_v {kv[0] if kv else '-'}", flush=True)
