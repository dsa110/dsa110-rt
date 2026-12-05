"""The weighted Triton K1 (``_k1w_kernel``, owner-kernel CSRs) under
TRITON_INTERPRET=1 on CPU tensors == ``combine.k1_twin`` BIT FOR BIT (plan
gridkern K3). Tiny shapes only; the GPU build is in test_k1_weights.py."""
import os

os.environ["TRITON_INTERPRET"] = "1"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

triton = pytest.importorskip("triton")

from dsart.x2.search.triton_interp import install  # noqa: E402

install()       # Triton 3.1's interpreter memory helper is broken under numpy 2

from dsart.x2.search.combine import k1_twin  # noqa: E402
from dsart.x2.search.csr import csr_from_entries, synthetic_kb_entries  # noqa: E402
from dsart.x2.search.kernels_triton import csr_tensors, k1_combine  # noqa: E402


@pytest.mark.parametrize("fold", ["col", "row"])
@pytest.mark.parametrize("offset", [0.0, 0.5])
def test_k1w_triton_equals_twin_bit_for_bit(fold, offset):
    rng = np.random.default_rng(0)
    N, S, V, R = 16, 3, 12, 16
    cells = []
    for _ in range(S):
        c = rng.choice(N * N, size=V, replace=False)
        c[:3] = c[3:6]                                     # many-to-one
        c[-2:] = -1
        cells.append(c.astype(np.int64))
    st, va, ce, wt = synthetic_kb_entries(cells, n_grid=N, support=(1.75, 1.75), seed=1)
    csr = csr_from_entries(st, va, ce, wt, n_values=[V] * S, n_grid=N, fold=fold)
    codes = rng.integers(-7, 8, size=(S, V, R, 2)).astype(np.int8)
    cv = rng.uniform(0.05, 9.0, size=(S, V)).astype(np.float32)
    wv = np.sqrt(rng.integers(1, 3000, size=(S, V)).astype(np.float64)).astype(np.float32)
    shifts = rng.integers(0, 6, size=(2, S)).astype(np.int32)
    want = k1_twin(codes, c_v=cv, offset=offset, csr=csr, shifts=shifts, t_lo=20, n_t=5, w_v=wv)
    got = k1_combine(torch.from_numpy(codes), torch.from_numpy(cv), csr_tensors(csr, "cpu"),
                     torch.from_numpy(shifts), t_lo=20, n_t=5, offset=offset, block_c=16,
                     block_t=4, w_v=torch.from_numpy(wv)).numpy()
    assert np.array_equal(got[..., 0], want.real) and np.array_equal(got[..., 1], want.imag)
    # the mutant check: a nearest decode of the same CSR must differ
    import dataclasses
    near = k1_twin(codes, c_v=cv, offset=offset, csr=dataclasses.replace(csr, ent_weight=None),
                   shifts=shifts, t_lo=20, n_t=5, w_v=wv)
    assert not np.array_equal(got[..., 0], near.real)
