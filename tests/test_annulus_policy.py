"""C2 handling of fan-beam annulus candidates (coinc/annulus_policy.py, x2/fu-annulus):
row cap, hold, broadband veto, own holdoff + fire cap, the coincidencer wiring (box path
untouched, class holdoff not consumed), ring-led mixed clusters on the ring path
(2026-12-21), and the cluster position of annulus-bearing clusters (coinc/stats.py).
Torch-free (h23 side)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from dsart.coinc import wire
from dsart.coinc.annulus_policy import (
    ANNULUS_FLAG,
    AnnulusPolicy,
    AnnulusPolicyConfig,
    annulus_led,
    annulus_only,
    is_mixed,
)
from dsart.coinc.components import CoincidenceGraph
from dsart.coinc.stats import compute_stats
from dsart.coinc.window import WindowEntry

MJD0 = 61379.5


class _Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def _e(snr=15.0, *, ann=True, t_s=0.0, node=1, half=0, dm=500.0, l=0.03, m=-0.02,
       width=4, period_us=524.288):
    return WindowEntry(mjd=MJD0 + t_s / 86400.0, snr=snr, l_rad=l, m_rad=m, l_pix=0, m_pix=0,
                       dm_pc_cc=dm, dm_idx_global=0, fine_dm_idx=0, event_specnum=0,
                       width_samples=width, kernel_id="x2:b4", flags=ANNULUS_FLAG if ann else 0,
                       search_node_id=node, gpu_half=half, cube_id=0,
                       sample_period_us=period_us)


def test_flag_matches_the_search_side_constant():
    pytest.importorskip("torch")
    from dsart.x2.search.candidates import ANNULUS_FLAG as A
    assert A == ANNULUS_FLAG == 1 << 8


def test_config_defaults_and_mapping():
    c = AnnulusPolicyConfig()
    assert (c.row_rate_per_min, c.row_burst, c.hold_s, c.fires_per_hour, c.fire_burst,
            c.holdoff_s) == (60.0, 120.0, 2.5, 2.0, 2.0, 30.0)
    assert (c.broadband_min_halves, c.broadband_dm_span_pc_cc, c.broadband_snr_frac,
            c.broadband_dt_s, c.broadband_tail_s) == (3, 300.0, 0.5, 2.5, 30.0)
    assert AnnulusPolicyConfig.from_mapping(None) == c
    d = AnnulusPolicyConfig.from_mapping({"enabled": False, "fires_per_hour": 1,
                                          "broadband_min_halves": "4"})
    assert d.enabled is False and d.fires_per_hour == 1.0 and d.broadband_min_halves == 4
    with pytest.raises(ValueError):
        AnnulusPolicyConfig.from_mapping({"fire_per_hour": 1})


def test_row_cap_only_touches_annulus_rows():
    clk = _Clock()
    p = AnnulusPolicy(AnnulusPolicyConfig(row_rate_per_min=60.0, row_burst=5), clock=clk)
    rows = [_e(ann=True) for _ in range(8)] + [_e(ann=False) for _ in range(8)]
    out = p.admit_rows(rows)
    assert sum(1 for r in out if r.flags & ANNULUS_FLAG) == 5
    assert sum(1 for r in out if not r.flags & ANNULUS_FLAG) == 8
    assert p.counters["rows_capped"] == 3
    clk.t += 2.0                                            # 1 token / s
    out = p.admit_rows([_e() for _ in range(5)])
    assert len(out) == 2
    off = AnnulusPolicy(AnnulusPolicyConfig(enabled=False, row_burst=0), clock=clk)
    assert len(off.admit_rows([_e() for _ in range(5)])) == 5


def test_hold_then_current_component_once():
    clk = _Clock()
    p = AnnulusPolicy(clock=clk)
    g = CoincidenceGraph()
    a, b = _e(t_s=0.0, half=0), _e(snr=12.0, t_s=0.0005, half=1)
    for e in (a, b):
        g.add(e)
    comp = g.component_members(g.component_of(a))
    assert annulus_only(comp) and len(comp) == 2
    assert p.defer(comp) is True
    assert p.defer([b]) is False                          # already held
    assert p.pop_due(g) == []
    clk.t += 2.4
    assert p.pop_due(g) == []
    c = _e(snr=11.0, t_s=0.001, half=2)                   # joins before the decision
    g.add(c)
    assert p.defer([a, b, c]) is False
    clk.t += 0.2
    due = p.pop_due(g)
    assert len(due) == 1 and {id(x) for x in due[0]} == {id(a), id(b), id(c)}
    assert p.pop_due(g) == [] and p.snapshot()["pending"] == 0


def test_annulus_led_is_the_compute_stats_peak():
    """Ring-led = the max-S/N member (first on a tie, as compute_stats' np.argmax) is an
    annulus row; that member's position is the cluster's."""
    ring, box = _e(20.0, l=0.045, m=-0.031), _e(15.0, ann=False, l=0.010, m=-0.031)
    assert annulus_led([ring]) and annulus_led([ring, _e(12.0)])
    assert annulus_led([box, ring]) and annulus_led([ring, box])          # mixed, ring peak
    st = compute_stats([box, ring])
    assert (st.l_median, st.m_median) == (0.045, -0.031)
    big = _e(25.0, ann=False, l=0.010, m=0.002)
    assert not annulus_led([ring, big]) and not annulus_led([big])        # box peak
    assert not annulus_led([])
    tie_r, tie_b = _e(18.0), _e(18.0, ann=False)
    assert annulus_led([tie_r, tie_b]) and not annulus_led([tie_b, tie_r])
    assert compute_stats([tie_b, tie_r]).l_median == tie_b.l_rad


def test_held_cluster_that_became_box_led_or_aged_out_is_dropped():
    clk = _Clock()
    p = AnnulusPolicy(clock=clk)
    g = CoincidenceGraph()
    a = _e()
    g.add(a)
    p.defer([a])
    box = _e(16.0, ann=False, t_s=0.0002)
    g.add(box)                                 # brighter box row: box-led, box path decides
    clk.t += 3.0
    assert p.pop_due(g) == [] and p.counters["held_became_box_led"] == 1
    a2 = _e(t_s=10.0)
    g.add(a2)
    p.defer([a2])
    g.remove(a2)
    clk.t += 3.0
    assert p.pop_due(g) == [] and p.counters["held_aged_out"] == 1


def test_held_ring_led_cluster_keeps_weaker_box_members():
    """A weaker box row joining a held ring-led cluster leaves it ring-led: decided once,
    after the hold, with the box member in it."""
    clk = _Clock()
    p = AnnulusPolicy(clock=clk)
    g = CoincidenceGraph()
    a = _e(20.0)
    g.add(a)
    assert p.defer([a]) is True
    box = _e(15.0, ann=False, t_s=0.0002)
    g.add(box)
    comp = g.component_members(g.component_of(a))
    assert is_mixed(comp) and annulus_led(comp)
    assert p.defer(comp) is False                         # the held record absorbs it
    clk.t += 3.0
    due = p.pop_due(g)
    assert len(due) == 1 and {id(x) for x in due[0]} == {id(a), id(box)}
    assert p.counters["clusters_held"] == 1 and p.counters["held_became_box_led"] == 0


def test_broadband_veto_halves_span_and_tail():
    p = AnnulusPolicy()
    # rows of a broadband impulse: 3 halves, comparable S/N, within 2.5 s (label time)
    rows = [_e(14.0, t_s=0.0, node=1, half=0, dm=250), _e(13.0, t_s=0.9, node=2, half=1, dm=620),
            _e(15.0, t_s=2.0, node=9, half=0, dm=1960)]
    p.observe(rows)
    st = compute_stats([rows[0]])
    assert p.veto(st, [rows[0]]) == "broadband"
    # 30 s tail (label time): a lone cluster 20 s later is vetoed, 40 s later is not
    later = _e(16.0, t_s=20.0, node=13, half=1, dm=700)
    assert p.veto(compute_stats([later]), [later]) == "broadband_tail"
    later2 = _e(16.0, t_s=40.0, node=13, half=1, dm=700)
    assert p.veto(compute_stats([later2]), [later2]) is None
    # a real burst: its own half + the neighbouring coarse DM's half (2 halves, <300 pc/cc)
    q = AnnulusPolicy()
    burst = [_e(30.0, t_s=100.0, node=1, half=0, dm=640), _e(22.0, t_s=100.0, node=1, half=1, dm=655)]
    q.observe(burst + [_e(9.6, t_s=100.5, node=2, half=0, dm=2000)])    # weak: below 0.5x
    assert q.veto(compute_stats(burst), burst) is None
    # DM span alone (2 halves, but 900 pc/cc apart at comparable S/N)
    r = AnnulusPolicy()
    two = [_e(20.0, t_s=0.0, node=1, half=0, dm=300), _e(18.0, t_s=0.3, node=2, half=0, dm=1200)]
    r.observe(two)
    assert r.veto(compute_stats([two[0]]), [two[0]]) == "broadband"


def test_fire_gate_own_holdoff_and_rate():
    clk = _Clock()
    p = AnnulusPolicy(AnnulusPolicyConfig(fires_per_hour=2.0, fire_burst=2.0, holdoff_s=30.0),
                      clock=clk)
    assert p.fire_gate() is None
    clk.t += 10
    assert p.fire_gate() == "holdoff"
    clk.t += 25
    assert p.fire_gate() is None                          # 2nd token
    clk.t += 31
    assert p.fire_gate() == "rate_cap"                    # bucket empty (refills 1 / 30 min)
    clk.t += 1800
    assert p.fire_gate() is None
    assert p.counters["fires"] == 3


def test_fire_check_consumes_nothing_until_commit():
    """The ring budget is charged only when the dump goes out (fire_commit): any number of
    checks that are then suppressed downstream leave the holdoff and the tokens alone."""
    clk = _Clock()
    p = AnnulusPolicy(AnnulusPolicyConfig(fires_per_hour=2.0, fire_burst=2.0, holdoff_s=30.0),
                      clock=clk)
    for _ in range(5):                                    # e.g. 5 comb-vetoed ring clusters
        assert p.fire_check() is None
        clk.t += 1
    assert p.counters["fires"] == 0 and p.counters["fire_eligible"] == 5
    p.fire_commit()                                       # the 6th one dumps
    assert p.counters["fires"] == 1
    assert p.fire_check() == "holdoff"                    # holdoff starts at the dump
    clk.t += 31
    assert p.fire_check() is None
    p.fire_commit()
    clk.t += 31
    assert p.fire_check() == "rate_cap"                   # both tokens spent by real dumps
    assert p.counters["fire_commit_overdraw"] == 0


def test_cluster_position_uses_the_peak_when_an_annulus_member_is_present():
    """Item 6: box-only clusters keep the median; a mixed box + annulus cluster (and an
    annulus-only one) carries the peak member's (l, m)."""
    box = [_e(12.0, ann=False, l=0.010, m=0.002), _e(13.0, ann=False, l=0.012, m=0.004),
           _e(11.0, ann=False, l=0.014, m=0.006)]
    st = compute_stats(box)
    assert st.l_median == pytest.approx(0.012) and st.m_median == pytest.approx(0.004)
    ann = _e(25.0, ann=True, l=0.045, m=-0.031)
    mixed = box + [ann]
    assert is_mixed(mixed)
    st = compute_stats(mixed)
    assert (st.l_median, st.m_median) == (0.045, -0.031)
    # box peak in a mixed cluster (a box source + its annulus ghost): the box position
    ghost = _e(9.8, ann=True, l=0.012, m=-0.040)
    st = compute_stats(box + [ghost])
    assert (st.l_median, st.m_median) == (0.012, 0.004)
    # annulus-only: the source and a fan-beam sidelobe -> the source, not the midpoint
    st = compute_stats([ann, _e(13.0, ann=True, l=0.030, m=-0.031)])
    assert (st.l_median, st.m_median) == (0.045, -0.031)


# ---------------------------------------------------------------------------
# coincidencer wiring
# ---------------------------------------------------------------------------
class _NoopBroadcaster:
    def broadcast(self, **kwargs) -> Dict[int, bool]:
        return {}

    def close(self) -> None:
        pass


class _StubStore:
    def get_dict(self, key: str) -> Optional[Dict[str, Any]]:
        return None

    def put_dict(self, key: str, value: Dict[str, Any]) -> None:
        pass


def _service(tmp_path: Path, action: str = "dump_all_gpus"):
    """The coincidencer with a stub ``_fire`` that records each call and, for a dump class,
    calls ``on_fire`` as the real one does when the broadcast goes out."""
    from dsart.services.coincidencer import CoincidencerConfig, CoincidencerService
    crit = tmp_path / "c.yaml"
    crit.write_text(f"""
trigger_classes:
  - name: any
    require:
      n_events_min: 1
      snr_max_min: 10.0
    action: {action}
    holdoff_s: 30.0
""")
    cfg = CoincidencerConfig(
        bind_host="127.0.0.1", bind_port=0, window_s=30.0,
        csv_dir_c1=tmp_path / "c1", csv_dir_c2=tmp_path / "c2",
        event_archive_root=tmp_path / "events", trigger_criteria_path=crit,
        name_allocator_offline=True, gal_dm_poll_interval_s=60.0, startup_grace_s=0.0,
    )
    svc = CoincidencerService(config=cfg, mon_store=_StubStore(), broadcaster=_NoopBroadcaster())
    clk = _Clock()
    svc._annulus = AnnulusPolicy(cfg.annulus, clock=clk)
    fired: List[tuple] = []

    async def _fire(stats, members, tc, *, prev_holdoff=None, on_fire=None):
        fired.append((stats, list(members), tc.name))
        if on_fire is not None and tc.action == "dump_all_gpus":     # the dump "went out"
            on_fire()
    svc._fire = _fire
    return svc, clk, fired


def _batch(*, snr, flags, node=1, half=0, dm=500.0, mjd=MJD0, n=1):
    header = wire.build_header(cube_id=0, event_specnum_start=0, mjd_start=mjd,
                               sample_period_specnum=16, sample_period_us=524.288, n_grid=256,
                               n_fdm_in_cube=34, search_node_id=node, gpu_half=half,
                               n_candidates=n)
    rows = tuple(wire.C1CandidateRow(snr=snr, l_rad=0.045, m_rad=-0.031, l_pix=-79,
                                     m_pix=334, dm_pc_cc=dm, dm_idx_global=0, fine_dm_idx=0,
                                     event_specnum=0, width_samples=4, kernel_id="x2:b4",
                                     flags=flags) for _ in range(n))
    return wire.C1Batch(header=header, candidates=rows)


def _batch_rows(rows, *, node=1, half=0, dm=500.0, mjd=MJD0):
    """One C1 batch of ``rows`` = [(snr, flags, l_rad, m_rad)], all at one time (one
    cluster)."""
    header = wire.build_header(cube_id=0, event_specnum_start=0, mjd_start=mjd,
                               sample_period_specnum=16, sample_period_us=524.288, n_grid=256,
                               n_fdm_in_cube=34, search_node_id=node, gpu_half=half,
                               n_candidates=len(rows))
    cands = tuple(wire.C1CandidateRow(snr=snr, l_rad=l, m_rad=m, l_pix=0, m_pix=0, dm_pc_cc=dm,
                                      dm_idx_global=0, fine_dm_idx=0, event_specnum=0,
                                      width_samples=4, kernel_id="x2:b4", flags=flags)
                  for snr, flags, l, m in rows)
    return wire.C1Batch(header=header, candidates=cands)


def _heartbeat(node=1, half=0):
    header = wire.build_header(cube_id=0, event_specnum_start=0, mjd_start=MJD0,
                               sample_period_specnum=16, sample_period_us=524.288, n_grid=256,
                               n_fdm_in_cube=34, search_node_id=node, gpu_half=half,
                               n_candidates=0)
    return wire.C1Batch(header=header, candidates=())


def test_coincidencer_holds_annulus_only_and_leaves_box_alone(tmp_path):
    svc, clk, fired = _service(tmp_path)

    async def run():
        hold_before = svc._criteria.last_fired_at_snapshot()
        await svc._on_batch(_batch(snr=20.0, flags=ANNULUS_FLAG, node=2), "ann")
        assert fired == []                                             # held
        clk.t += 2.6
        await svc._on_batch(_heartbeat(), "hb")                        # decided on a heartbeat
        assert len(fired) == 1 and annulus_only(fired[0][1])
        # the class holdoff was not consumed by the annulus fire ...
        assert svc._criteria.last_fired_at_snapshot() == hold_before
        # ... so a box burst right after fires at once (box path: immediate, no hold)
        await svc._on_batch(_batch(snr=20.0, flags=0, mjd=MJD0 + 10 / 86400.0), "box")
        assert len(fired) == 2 and fired[1][2] == "any" and not fired[1][1][0].flags
        # a box fire DOES hold the class off for annulus clusters (one-way)
        await svc._on_batch(_batch(snr=20.0, flags=ANNULUS_FLAG, node=9,
                                   mjd=MJD0 + 20 / 86400.0), "ann")
        clk.t += 40.0                                                  # past the annulus holdoff
        await svc._on_batch(_heartbeat(), "hb")
        assert len(fired) == 2
        counters = svc._mon_counters()
        assert counters["annulus_fires"] == 1 and counters["annulus_clusters_held"] == 2
    asyncio.run(run())


def test_coincidencer_vetoes_a_broadband_annulus_impulse(tmp_path):
    svc, clk, fired = _service(tmp_path)

    async def run():
        t = MJD0 + 200 / 86400.0
        for node, half, dm in ((1, 0, 250.0), (2, 1, 620.0), (9, 0, 1960.0)):
            await svc._on_batch(_batch(snr=15.0, flags=ANNULUS_FLAG, node=node, half=half,
                                       dm=dm, mjd=t), "ann")
        clk.t += 3.0
        await svc._on_batch(_heartbeat(), "hb")
        assert fired == []
        assert svc._annulus.counters["vetoed_broadband"] >= 1
    asyncio.run(run())


def test_ring_budget_is_charged_only_when_the_dump_goes_out(tmp_path):
    """Through the REAL ``_fire``: an annulus-only cluster that the cluster-rate limiter or
    the dumps gate suppresses leaves the ring's tokens and holdoff alone (until 12-06 the
    fire gate consumed them before those checks); the cluster that dumps is charged once."""
    import types

    from dsart.services.coincidencer import CoincidencerConfig, CoincidencerService
    crit = tmp_path / "c.yaml"
    crit.write_text("""
trigger_classes:
  - name: ringdump
    require:
      n_events_min: 1
      snr_max_min: 10.0
    action: dump_all_gpus
    holdoff_s: 30.0
""")
    cfg = CoincidencerConfig(
        bind_host="127.0.0.1", bind_port=0, window_s=30.0,
        csv_dir_c1=tmp_path / "c1", csv_dir_c2=tmp_path / "c2",
        event_archive_root=tmp_path / "events", trigger_criteria_path=crit,
        name_allocator_offline=True, gal_dm_poll_interval_s=60.0, startup_grace_s=0.0,
    )
    svc = CoincidencerService(config=cfg, mon_store=_StubStore(), broadcaster=_NoopBroadcaster())
    clk = _Clock()
    svc._annulus = AnnulusPolicy(cfg.annulus, clock=clk)
    gate = types.SimpleNamespace(on=True)
    svc._dumps_gate = types.SimpleNamespace(enabled=lambda: gate.on, read_count=0, fail_count=0)

    async def run():
        # an RFI storm (cluster rate over the cap): no dump, no ring charge
        svc._cluster_rate.exceeded = lambda: True
        await svc._decide_annulus_cluster([_e(20.0, node=2, l=0.03)], None)
        assert svc._counters["dumps_cluster_rate_limited"] == 1
        assert svc._annulus.counters["fires"] == 0
        # dumps disabled: same
        svc._cluster_rate.exceeded = lambda: False
        gate.on = False
        await svc._decide_annulus_cluster([_e(20.0, node=2, l=0.06)], None)
        assert svc._counters["triggers_suppressed"] == 1
        assert svc._annulus.counters["fires"] == 0
        assert svc._annulus.fire_check() is None                    # no holdoff started
        # the dump that goes out is charged exactly once
        gate.on = True
        await svc._decide_annulus_cluster([_e(20.0, node=2, l=0.09)], None)
        assert svc._counters["triggers_dump"] == 1
        assert svc._annulus.counters["fires"] == 1
        assert svc._annulus.fire_check() == "holdoff"
        assert svc._mon_counters()["annulus_fires"] == 1
    asyncio.run(run())


def test_coincidencer_annulus_disabled_is_the_old_path(tmp_path):
    svc, clk, fired = _service(tmp_path)
    svc._annulus = AnnulusPolicy(AnnulusPolicyConfig(enabled=False), clock=clk)

    async def run():
        await svc._on_batch(_batch(snr=20.0, flags=ANNULUS_FLAG), "ann")
        assert len(fired) == 1                                         # immediate, as before
    asyncio.run(run())


# ---------------------------------------------------------------------------
# mixed clusters: the PEAK decides the path (2026-12-21)
# ---------------------------------------------------------------------------
# 261220jqjc's shape: a ring row and two box rows of one half, one DM, one column.
RING_LM, BOX1_LM, BOX2_LM = (0.0436, 0.0109), (-0.0120, 0.0109), (0.0590, 0.0109)


def test_ring_led_mixed_cluster_is_held_and_ring_capped(tmp_path):
    """A mixed cluster whose peak is a ring row takes the ring path: held (not dumped on
    arrival), decided after the hold at the ring position, charged to the ring's own
    holdoff / rate cap (not the class holdoff), so a second one 10 s later is suppressed
    by the ring holdoff. Until 2026-12-21 both dumped at once on the box path."""
    svc, clk, fired = _service(tmp_path)

    async def run():
        hold_before = svc._criteria.last_fired_at_snapshot()
        t1 = MJD0 + 100 / 86400.0
        await svc._on_batch(_batch_rows([(19.4, ANNULUS_FLAG, *RING_LM), (19.1, 0, *BOX1_LM),
                                         (18.9, 0, *BOX2_LM)], mjd=t1), "mixed")
        assert fired == [] and svc._annulus.counters["clusters_held"] == 1
        clk.t += 2.6
        await svc._on_batch(_heartbeat(), "hb")
        assert len(fired) == 1
        st, members, _ = fired[0]
        assert len(members) == 3 and is_mixed(members) and annulus_led(members)
        assert (st.l_median, st.m_median) == RING_LM
        assert svc._annulus.counters["fires"] == 1
        assert svc._criteria.last_fired_at_snapshot() == hold_before    # class not consumed
        # the next ring-led mixed cluster inside the ring's 30 s holdoff: held, suppressed
        t2 = t1 + 10 / 86400.0
        await svc._on_batch(_batch_rows([(20.0, ANNULUS_FLAG, *RING_LM), (12.0, 0, *BOX1_LM)],
                                        node=3, mjd=t2), "mixed")
        clk.t += 2.6
        await svc._on_batch(_heartbeat(), "hb")
        assert len(fired) == 1
        assert svc._annulus.counters["fire_holdoff"] == 1
        assert svc._annulus.counters["clusters_held"] == 2
    asyncio.run(run())


def test_ring_led_mixed_cluster_is_broadband_vetoed(tmp_path):
    """The broadband veto now reaches ring-led mixed clusters: ring rows of comparable S/N
    from 3 halves within 2.5 s (a broadband impulse) veto it even with a box member."""
    svc, clk, fired = _service(tmp_path)

    async def run():
        t = MJD0 + 300 / 86400.0
        await svc._on_batch(_batch_rows([(16.0, ANNULUS_FLAG, *RING_LM), (11.0, 0, *BOX1_LM)],
                                        node=1, half=0, dm=250.0, mjd=t), "mixed")
        for node, half, dm in ((2, 1, 620.0), (9, 0, 1960.0)):
            await svc._on_batch(_batch_rows([(15.0, ANNULUS_FLAG, 0.03, -0.02)], node=node,
                                            half=half, dm=dm, mjd=t), "ann")
        clk.t += 3.0
        await svc._on_batch(_heartbeat(), "hb")
        assert fired == []
        assert svc._annulus.counters["vetoed_broadband"] >= 1
    asyncio.run(run())


def test_box_led_mixed_cluster_takes_the_box_path(tmp_path):
    """A mixed cluster whose peak is a box row (a box source with an annulus ghost) is
    exactly the old box path: dumped on arrival at the box position, class holdoff consumed,
    nothing held, the ring's budget untouched."""
    svc, clk, fired = _service(tmp_path)

    async def run():
        hold_before = svc._criteria.last_fired_at_snapshot()
        await svc._on_batch(_batch_rows([(25.0, 0, *BOX1_LM), (14.0, ANNULUS_FLAG, *RING_LM)],
                                        mjd=MJD0 + 400 / 86400.0), "mixed")
        assert len(fired) == 1
        st, members, _ = fired[0]
        assert is_mixed(members) and not annulus_led(members)
        assert (st.l_median, st.m_median) == BOX1_LM
        assert svc._criteria.last_fired_at_snapshot() != hold_before    # box path: consumed
        clk.t += 3.0
        await svc._on_batch(_heartbeat(), "hb")
        assert len(fired) == 1
        assert svc._annulus.counters["clusters_held"] == 0
        assert svc._annulus.counters["fires"] == 0
    asyncio.run(run())


def test_held_ring_led_cluster_overtaken_by_a_box_peak_fires_once_on_the_box_path(tmp_path):
    """A held ring-led cluster that a brighter box row joins becomes box-led: the box path
    dumps it on that batch (box position) and the expired hold drops it -- one dump."""
    svc, clk, fired = _service(tmp_path)

    async def run():
        t = MJD0 + 500 / 86400.0
        await svc._on_batch(_batch_rows([(20.0, ANNULUS_FLAG, *RING_LM)], node=2, mjd=t), "ann")
        assert fired == []
        await svc._on_batch(_batch_rows([(30.0, 0, *BOX1_LM)], node=3, mjd=t), "box")
        assert len(fired) == 1 and (fired[0][0].l_median, fired[0][0].m_median) == BOX1_LM
        clk.t += 2.6
        await svc._on_batch(_heartbeat(), "hb")
        assert len(fired) == 1
        assert svc._annulus.counters["held_became_box_led"] == 1
        assert svc._annulus.counters["fires"] == 0
    asyncio.run(run())


def test_log_only_ring_match_is_not_ring_capped(tmp_path):
    """A log_only match dumps nothing: the ring cap is neither checked (no
    ``fire_eligible`` inflation) nor able to swallow its CSV row during a ring holdoff."""
    svc, clk, fired = _service(tmp_path, action="log_only")

    async def run():
        svc._annulus.fire_commit()                         # a ring dump just went out
        await svc._on_batch(_batch_rows([(20.0, ANNULUS_FLAG, *RING_LM), (12.0, 0, *BOX1_LM)],
                                        mjd=MJD0 + 600 / 86400.0), "mixed")
        clk.t += 2.6
        await svc._on_batch(_heartbeat(), "hb")
        assert len(fired) == 1 and fired[0][2] == "any"
        c = svc._annulus.counters
        assert c["fire_eligible"] == 0 and c["fire_holdoff"] == 0 and c["fires"] == 1
    asyncio.run(run())
