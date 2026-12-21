"""Fan-beam annulus emit readiness (x2/fu-annulus): the emit gate (warm-up / partial
fan-in drop, annulus threshold, wide-filter exclusion, arm balance, dense / multi-DM /
hot-column RFI vetoes) and the annulus Layer-2 burn-in (no clamp lock after a low first
cube). Engine-level checks reuse tests/x2/test_annulus.py's CPU engine."""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

AW, BW = 0.80311, 0.59583          # the production arms' weights (ann.aw / ann.bw)
CYC = 6144 * 32.768e-6             # cycle cadence (s)


def _c(snr, *, d=0, l=-40, m=300, flags=None, filt="q4", t=1000):
    from dsart.x2.search.candidates import ANNULUS_FLAG, Candidate2x
    return Candidate2x(half=0, d=d, tier="A", fdm_local=3, fine_global=3, dm=300.0 + 100 * d,
                       l=l, m=m, t_tier=t, event_specnum=t * 16, width_ext=4, support_ext=4,
                       filt=filt, snr=float(snr),
                       flags=ANNULUS_FLAG if flags is None else flags)


def _bal(c, ghost=None, vf=1.0, e=None, n=None):
    """An item whose arms carry exactly their point-source share."""
    return (c, AW * c.snr if e is None else e, BW * c.snr if n is None else n, ghost, vf)


def _gate(**kw):
    from dsart.x2.search.annulus import AnnulusEmitGate, AnnulusEmitRules
    return AnnulusEmitGate(AnnulusEmitRules(**kw), aw=AW, bw=BW, cycle_s=CYC)


def test_rules_defaults_match_the_report():
    from dsart.x2.search.annulus import AnnulusEmitRules, AnnulusEngine
    r = AnnulusEngine.RULES
    assert r == AnnulusEmitRules()
    assert (r.threshold, r.min_valid_fraction, r.exclude_filters, r.arm_min_share) == \
        (12.0, 1.0, ("q64",), 0.5)
    assert (r.dense_max, r.dense_frac, r.multi_dm, r.multi_frac) == (6, 0.5, 2, 0.5)
    assert (r.hot_cycles, r.hot_span_s, r.hot_window_s, r.hot_col_pix) == (4, 60.0, 600.0, 1)
    assert r.as_dict()["exclude_filters"] == ["q64"]


def test_gate_veto_reasons_in_order():
    """Item 1 (warm-up / partial dropped before emit) and item 3's per-candidate rules."""
    from dsart.x2.search.candidates import ANNULUS_FLAG as A, NOISE_WARMUP_FLAG as W
    from dsart.x2.search.candidates import PARTIAL_FANIN_FLAG as P
    g = _gate()
    items = [
        _bal(_c(20.0, m=10)),                                  # clean -> emit
        _bal(_c(20.0, m=30), ghost=(100, 50, 40.0)),           # ghost
        _bal(_c(20.0, m=50, flags=A | W)),                     # warm-up
        _bal(_c(20.0, m=70, flags=A | P), vf=0.99),            # partial fan-in (vf < 1.0)
        _bal(_c(11.9, m=90)),                                  # below the annulus threshold
        _bal(_c(20.0, m=110, filt="q64")),                     # wide filter
        _bal(_c(20.0, m=130), e=AW * 20.0, n=0.45 * BW * 20.0),  # NS arm short (< 0.5 share)
        _bal(_c(20.0, m=150), e=0.45 * AW * 20.0, n=BW * 20.0),  # EW arm short
        (_c(20.0, m=170), None, None, None, 1.0),              # no arm components
    ]
    why = g.verdicts(5, items)
    assert why == [None, "ghost", "warmup", "partial", "threshold", "wide", "arm_balance",
                   "arm_balance", "arm_balance"]
    # PARTIAL_FANIN at a valid fraction above the knob passes; warm-up never does
    g2 = _gate(min_valid_fraction=0.9)
    assert g2.verdicts(5, [_bal(_c(20.0, flags=A | P), vf=0.95)]) == [None]
    assert g2.verdicts(6, [_bal(_c(20.0, flags=A | P), vf=0.85)]) == ["partial"]
    assert g2.verdicts(7, [_bal(_c(20.0, flags=A | W))]) == ["warmup"]


def test_gate_width_cap_is_c1s_in_external_samples():
    """Filter names are tier-relative: tier B's q32 is 64 external samples (33.5 ms), above
    C1's width cap, so the node gate vetoes it as "wide" (12-06: 64 % of the emitted ring
    rows); tier A q32 and tier B q16 (32 = 16.8 ms) pass. The default IS C1's cap, so the
    gate never emits a row that C1 would drop for width."""
    from dataclasses import replace

    from dsart.x2.search.annulus import AnnulusEmitRules
    from dsart.x2.search.c1_cycle import C1CycleConfig
    assert AnnulusEmitRules().max_width_ext == C1CycleConfig().max_width_ext == 32
    g = _gate()
    items = [_bal(replace(_c(20.0, m=10, filt="q32"), tier="B", width_ext=64)),
             _bal(replace(_c(20.0, m=30, filt="q32"), tier="A", width_ext=32)),
             _bal(replace(_c(20.0, m=50, filt="q16"), tier="B", width_ext=32))]
    assert g.verdicts(5, items) == ["wide", None, None]
    assert _gate(max_width_ext=None).verdicts(6, [items[0]]) == [None]
    assert AnnulusEmitRules().as_dict()["max_width_ext"] == 32


def test_gate_dense_dm_cycle():
    """> 6 balanced entries within 0.5x of the DM-cycle's brightest: an RFI-lit DM-cycle
    (all vetoed); a bright source with its row response (unbalanced: E ~ noise) and
    fan-beam sidelobes (< 0.5x) is NOT dense."""
    g = _gate()
    rfi = [_bal(_c(14.0 + 0.1 * i, m=10 + 7 * i)) for i in range(7)]
    assert g.verdicts(10, rfi) == ["dense"] * 7
    g = _gate()
    src = _c(50.0, m=200)
    row = [_bal(_c(20.0, m=10 + 7 * i, l=src.l), e=1.5, n=30.0) for i in range(20)]
    lobes = [_bal(_c(15.0, m=100 + 9 * i)) for i in range(10)]          # balanced, 0.3x
    why = g.verdicts(10, [_bal(src)] + row + lobes)
    assert why[0] is None, why[0]
    assert set(why[1:21]) == {"arm_balance"}
    assert all(w is None for w in why[21:])           # 0.3x lobes: not dense, not vetoed


def test_gate_multi_dm():
    """Balanced entries within 0.5x of the cycle's brightest in >= 2 of the half's coarse
    DMs (>= 680 pc/cc apart): broadband, vetoed. A much weaker second DM is not."""
    g = _gate()
    why = g.verdicts(10, [_bal(_c(20.0, d=0, m=10)), _bal(_c(14.0, d=8, m=60))])
    assert why == ["multi_dm", "multi_dm"]
    g = _gate()
    why = g.verdicts(10, [_bal(_c(40.0, d=0, m=10)), _bal(_c(14.0, d=8, m=60))])
    assert why == [None, None]                   # 14 < 0.5 x 40: not broadband
    g = _gate()                                  # unbalanced entries never count
    why = g.verdicts(10, [_bal(_c(20.0, d=0, m=10)), _bal(_c(19.0, d=8, m=60), e=1.0, n=25.0)])
    assert why == [None, "arm_balance"]


def test_gate_hot_column():
    """A column (+-1) with balanced entries in >= 4 earlier cycles spanning >= 60 s
    within 10 min is vetoed; the same count inside 60 s, or older than 10 min, is not."""
    g = _gate()
    k0 = 1000
    for i, dk in enumerate((0, 100, 200, 300)):                 # 0 .. 60.4 s
        assert g.verdicts(k0 + dk, [_bal(_c(13.0, m=77 + (i % 2)))]) == [None]
    assert g.verdicts(k0 + 310, [_bal(_c(13.0, m=78))]) == ["hot_column"]
    assert g.verdicts(k0 + 311, [_bal(_c(13.0, m=200))]) == [None]   # other column
    g = _gate()
    for dk in (0, 10, 20, 30):                                   # 4 cycles within 6 s
        g.verdicts(k0 + dk, [_bal(_c(13.0, m=77))])
    assert g.verdicts(k0 + 40, [_bal(_c(13.0, m=77))]) == [None]
    g = _gate()
    for dk in (0, 100, 200, 300):
        g.verdicts(k0 + dk, [_bal(_c(13.0, m=77))])
    assert g.verdicts(k0 + 300 + int(601 / CYC), [_bal(_c(13.0, m=77))]) == [None]  # expired
    g.verdicts(10, [])                                           # cycle numbering restarted
    assert g._cols == {}


def test_gate_hot_column_state_is_bounded():
    g = _gate()
    for k in range(5000):
        g.verdicts(k, [_bal(_c(13.0, m=77))])
    assert len(g._cols[77]) <= g._maxlen
    assert g._maxlen * CYC >= g.rules.hot_span_s                 # a full deque is still hot


# ---------------------------------------------------------------------------------------
# Layer-2 burn-in
# ---------------------------------------------------------------------------------------
def _l2_pair(n_burnin=30, K=4, ratio=4.0, escape=64):
    from dsart.noise_norm.layer2 import Layer2State
    from dsart.x2.search.annulus import AnnLayer2
    seeds = np.full(K, 2.0)
    floors = 0.5 * seeds / np.sqrt(32.0)

    def base():
        b = Layer2State(n_kernels=K, cube_cadence_s=CYC, tau_s=30.0, n_burnin=n_burnin,
                        n_kernel_max_t=1, sigma_floor=floors, sigma_max_ratio=ratio,
                        clamp_escape_cubes=escape)
        b._s_k.copy_(torch.as_tensor(seeds, dtype=b._s_k.dtype))
        return b
    return base(), AnnLayer2(base(), seeds=seeds, floors=floors, n_burnin=n_burnin)


def test_layer2_state_locks_after_a_low_first_cube_and_annlayer2_does_not():
    """The live failure, reproduced: a first-cube sigma near zero puts the box's
    Layer2State at the floor and its clamp rejects every normal cube until the 64-cube
    escape -- with warm-up already OFF after 30 cubes (S/N inflated ~11x here). The
    annulus burn-in keeps NOISE_WARMUP on until converged, then hands over at the true
    sigma, and nothing is clamped afterwards."""
    true = 2.8
    rng = np.random.default_rng(1)
    old, new = _l2_pair()
    old_div, old_warm, new_div, new_warm = [], [], [], []
    for i in range(120):
        sig = np.full(4, 1e-3) if i == 0 else true * (1 + 0.02 * rng.standard_normal(4))
        s, w = old.update_and_query(per_kernel_sigma=torch.as_tensor(sig, dtype=torch.float32))
        old_div.append(float(s[0])); old_warm.append(bool(w))
        s, w = new.update_and_query(per_kernel_sigma=torch.as_tensor(sig, dtype=torch.float32))
        new_div.append(float(s[0])); new_warm.append(bool(w))
    old_div, new_div = np.array(old_div), np.array(new_div)
    # old: warm-up off after 30 cubes, divisor still floor-stuck (inflation > 4x) until ~cube 64
    lock = (~np.array(old_warm)) & (old_div < true / 4)
    assert lock.sum() >= 25, (lock.sum(), old_div[25:70])
    # new: never an un-flagged cube with an inflated divisor
    bad = (~np.array(new_warm)) & (new_div < 0.8 * true)
    assert not bad.any(), new_div[~np.array(new_warm)][:5]
    assert new.base.n_clamped_high == 0
    assert new.done and not new.forced and 30 <= new.burnin_cubes <= 40
    assert abs(new.s_k_np()[0] / true - 1) < 0.05


def test_annlayer2_waits_for_convergence_and_forces_at_max():
    """Burn-in lasts until the recent median agrees with the buffer median: a sigma still
    ramping keeps NOISE_WARMUP set past n_burnin; a never-settling one is handed over at
    max_burnin (``forced``)."""
    _old, ramp = _l2_pair()
    warm = []
    for i in range(200):
        sig = np.full(4, 1.0 + 3.0 * min(i, 80) / 80)               # ramps for 80 cubes
        _s, w = ramp.update_and_query(per_kernel_sigma=sig)
        warm.append(w)
    assert ramp.done and not ramp.forced and ramp.burnin_cubes > 60, ramp.burnin_cubes
    _old, drift = _l2_pair()
    for i in range(400):
        sig = np.full(4, 1.02 ** i)                     # never settles: recent / all = 1.6
        _s, w = drift.update_and_query(per_kernel_sigma=sig)
        assert w == (i + 1 < drift.max_burnin)
    assert drift.done and drift.forced and drift.burnin_cubes == drift.max_burnin == 300


def test_annlayer2_invalid_cubes_do_not_count_and_zero_burnin_is_layer2state():
    _old, new = _l2_pair()
    for _ in range(50):
        _s, w = new.update_and_query(per_kernel_sigma=np.full(4, 2.5), valid=False)
        assert w
    assert new.n_valid == 0 and not new.done
    old, zero = _l2_pair(n_burnin=0)
    for i in range(20):
        sig = torch.as_tensor(np.full(4, 2.0 + 0.1 * i), dtype=torch.float32)
        a, wa = old.update_and_query(per_kernel_sigma=sig)
        b, wb = zero.update_and_query(per_kernel_sigma=sig)
        assert torch.equal(a, b) and wa == wb


# ---------------------------------------------------------------------------------------
# engine level (CPU twins)
# ---------------------------------------------------------------------------------------
def _engine(*a, **kw):
    from tests.x2.test_annulus import _engine as eng
    return eng(*a, **kw)


@pytest.mark.slow
def test_engine_emit_drops_warmup_and_logs_verdicts(tmp_path):
    """Emit mode with a real burn-in (30 cubes): every annulus candidate of the first
    cycles is NOISE_WARMUP -> logged with ``veto = "warmup"``, never in C1. Shadow mode
    logs the same verdicts and counts would-emit. The source's own fan-beam sidelobes
    along its row (~0.4x it) meet its box alias / lobes in that row at >= 0.75x their S/N,
    so they are ``"ghost"`` (the gate's first rule) since the symmetric ghost rule
    (2026-12-21); the source pixel itself is not a ghost."""
    from dsart.x2.search.candidates import ANNULUS_FLAG
    col, row = 128 + 196, 128 - 41
    burst = (col, row, 2 * 384 + 150, 0.012)
    eng, _spec = _engine("emit", tmp_path, burst=burst, cfg_kw=dict(layer2_n_burnin=30))
    outs = [eng.process_cycle(k) for k in (1, 2, 3)]
    assert not any(c.flags & ANNULUS_FLAG for o in outs for c in o.candidates)
    lines = [json.loads(s) for s in (tmp_path / "annulus_half0.jsonl").read_text().splitlines()]
    assert lines and all(r["veto"] in ("warmup", "ghost") and r["emit"] is False
                         for r in lines), lines[:3]
    src = [r for r in lines if (r["l"], r["m"]) == (row, col)]
    assert src and all(r["veto"] == "warmup" for r in src), src
    st = eng.annulus_status()
    v = st["vetoes_total"]
    assert st["would_emit_total"] == 0 and v.get("warmup", 0) + v.get("ghost", 0) == len(lines)
    assert st["layer2"]["burnin_done"] == 0 and st["warming"]


def test_engine_emit_min_valid_fraction_comes_from_the_engine_config(tmp_path):
    """--annulus-emit-min-vf reaches the gate (and the mon rules); unset keeps the strict 1.0.
    2026-12-06: production runs 0.9 (gridkern RESULTS 10.10)."""
    from dataclasses import replace
    from dsart.x2.search.annulus import AnnulusEmitRules
    for kw, want in (({}, 1.0), (dict(annulus_emit_min_vf=0.9), 0.9)):
        eng, _spec = _engine("emit", tmp_path / str(want), cfg_kw=kw)
        st = eng.annulus_status()
        assert st["rules"]["min_valid_fraction"] == want, st["rules"]
        assert st["rules"] == replace(AnnulusEmitRules(), min_valid_fraction=want).as_dict()


@pytest.mark.slow
def test_engine_emit_passes_a_clean_bright_annulus_burst(tmp_path):
    """No burn-in (the twins' tests): a bright annulus burst passes the gate -> in C1,
    JSONL ``emit`` true; the same run in shadow logs ``emit`` true and keeps C1 clean."""
    from dsart.x2.search.candidates import ANNULUS_FLAG
    col, row = 128 + 196, 128 - 41
    burst = (col, row, 2 * 384 + 150, 0.012)
    res = {}
    for mode in ("shadow", "emit"):
        eng, _spec = _engine(mode, tmp_path / mode, burst=burst)
        outs = [eng.process_cycle(k) for k in (1, 2, 3)]
        lines = [json.loads(s) for s in
                 (tmp_path / mode / "annulus_half0.jsonl").read_text().splitlines()]
        res[mode] = (eng, outs, lines)
    for mode in ("shadow", "emit"):
        eng, outs, lines = res[mode]
        top = max(lines, key=lambda r: r["snr"])
        assert (top["l"], top["m"]) == (row, col) and top["snr"] >= 12.0, top
        assert top["emit"] is True and top["veto"] is None, top
        st = eng.annulus_status()
        assert st["would_emit_total"] >= 1 and st["errors"] == 0, st
    assert not any(c.flags & ANNULUS_FLAG for o in res["shadow"][1] for c in o.candidates)
    em = [c for o in res["emit"][1] for c in o.candidates if c.flags & ANNULUS_FLAG]
    assert em and (em[0].l, em[0].m) == (row, col)
    assert res["emit"][0].annulus_status()["emitted_total"] == len(
        [r for r in res["emit"][2] if r["emit"]])


@pytest.mark.slow
def test_engine_emits_an_annulus_burst_next_to_the_box_edge(tmp_path):
    """A burst 6 px outside the box's searched edge wraps into the box image at the
    opposite edge (its FFT alias, ~0.9x its annulus S/N here) -- a box candidate in the
    burst's own row. The symmetric ghost rule takes the near test modulo N, so the alias
    does not veto the burst: it is emitted, not ``ghost_of`` its alias."""
    from dsart.x2.search.candidates import ANNULUS_FLAG
    col, row = 128 + 134, 128 - 41
    eng, _spec = _engine("emit", tmp_path, burst=(col, row, 2 * 384 + 150, 0.012))
    outs = [eng.process_cycle(k) for k in (1, 2, 3)]
    c1 = [c for o in outs for c in o.candidates]
    ann = [c for c in c1 if c.flags & ANNULUS_FLAG]
    alias = [c for c in c1 if not c.flags & ANNULUS_FLAG and (c.l, c.m) == (row, col - 256)]
    assert ann and (ann[0].l, ann[0].m) == (row, col), ann
    assert alias and alias[0].snr >= 0.75 * ann[0].snr, (alias, ann)   # would veto it
    lines = [json.loads(s) for s in (tmp_path / "annulus_half0.jsonl").read_text().splitlines()]
    src = [r for r in lines if (r["l"], r["m"]) == (row, col)]
    assert src and src[0]["emit"] is True and src[0]["ghost_of"] is None, src
