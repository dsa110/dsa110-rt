"""Annulus candidates downstream of the owner engine (docs/x2/gridkern/PLAN.md R6, R8).

An annulus candidate (``candidates.ANNULUS_FLAG``) carries an image pixel
outside the searched box -- possibly < 0 or >= N (out to the 10 % beam point,
~230 px from the centre). These tests pin that every stage downstream keeps
such pixels LINEAR (never wrapped / clamped) and never indexes out of range:

* node: ``c1_rows_for_cycle`` (sky offsets), the C1 filter's annulus cap, the
  C1 wire round trip, the cutout request wire;
* h23 (torch-free): C2's request validation, the coincidencer's sky
  position, localisation, the plotter, C3 and the dashboard (R8).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from dsart.x2.search.candidates import ANNULUS_FLAG, Candidate2x

N = 256
CELL = 1.0 / (256 * 17.9)                    # ~2.18e-4 rad (45" pixels)


def _cand(l, m, snr=12.0, flags=ANNULUS_FLAG, d=0, t=1000, fine=3):
    return Candidate2x(half=0, d=d, tier="A", fdm_local=fine, fine_global=fine, dm=300.0, l=l,
                       m=m, t_tier=t, event_specnum=t, width_ext=2, support_ext=2, filt="b2",
                       snr=snr, flags=flags)


# ---------------------------------------------------------------------------
# node side
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("l,m", [(-40, 128), (128, 300), (-100, -100), (-1, 200), (370, 5)])
def test_c1_rows_keep_annulus_pixels_linear(l, m):
    from dsart.x2.search.service import c1_geometry, c1_rows_for_cycle

    g = c1_geometry(17.9, N)
    r = c1_rows_for_cycle([_cand(l, m)], geom=g)[0]
    assert (r.l_pix, r.m_pix) == (l, m)
    assert np.isclose(r.l_rad, g["cell_l_rad"] * (m - 128))           # column -> sky l
    assert np.isclose(r.m_rad, g["cell_m_rad"] * (l - 128))           # row -> sky m
    assert r.flags & ANNULUS_FLAG
    # |offset| out to the disc edge: ~2.9 deg, never folded back into +-1.6 deg
    assert abs(r.l_rad) <= 0.06 and abs(r.m_rad) <= 0.06


def test_c1_wire_round_trips_negative_and_large_pixels():
    from dsart.coinc.wire import C1BatchEncoder, parse_c1_batch
    from dsart.x2.search.service import c1_geometry, c1_rows_for_cycle

    rows = c1_rows_for_cycle([_cand(-40, 128), _cand(128, 300, flags=0)],
                             geom=c1_geometry(17.9, N))
    from dsart.coinc.wire import C1BatchHeader
    hdr = C1BatchHeader(schema_version=1, cube_id=1, event_specnum_start=0, mjd_start=61000.0,
                        sample_period_specnum=8, sample_period_us=524.288, n_grid=N,
                        n_fdm_in_cube=10, search_node_id=1, gpu_half=0, n_candidates=2)
    text = C1BatchEncoder.encode(hdr, rows).decode().splitlines()
    back = parse_c1_batch(text)
    assert [(r.l_pix, r.m_pix) for r in back.candidates] == [(-40, 128), (128, 300)]
    assert back.candidates[0].flags & ANNULUS_FLAG
    assert np.isclose(back.candidates[0].m_rad, rows[0].m_rad, rtol=1e-8)


def test_c1_filter_caps_annulus_candidates_and_leaves_the_box_alone():
    pytest.importorskip("torch")                  # c1_cycle imports search_compute
    from dsart.x2.search.c1_cycle import C1CycleConfig, C1CyclePool

    pool = C1CyclePool(C1CycleConfig(noise_color_strength=None, dm_width_floor_frac=None,
                                     max_candidates_per_cycle=8, max_annulus_per_cycle=2))
    ann = [_cand(-10 - i, 128, snr=10.0 + i, t=1000 + 300 * i) for i in range(5)]
    box = [_cand(100, 100 + i, snr=9.6, flags=0, t=5000 + 300 * i) for i in range(3)]
    kept, legacy = pool.filter(ann + box, now_s=0.0)
    k_ann = [c for c in kept if c.flags & ANNULUS_FLAG]
    assert sorted(c.snr for c in k_ann) == [13.0, 14.0]               # the brightest two
    assert sum(1 for c in kept if not c.flags & ANNULUS_FLAG) == 3
    assert pool.counters["dropped_annulus_cap"] == 3 and pool.counters["annulus_in"] == 5
    assert len(legacy) == len(kept)
    # no cap: every annulus candidate reaches metering
    pool2 = C1CyclePool(C1CycleConfig(noise_color_strength=None, dm_width_floor_frac=None,
                                      max_candidates_per_cycle=16, max_annulus_per_cycle=None))
    kept2, _ = pool2.filter(ann + box, now_s=0.0)
    assert len(kept2) == 8


def test_cutout_request_wire_carries_annulus_pixels():
    from dsart.coinc.wire import CutoutRequest as WireReq
    from dsart.x2.search.cutout_service import decode_request

    req = WireReq(event_name="261205annu", request_id=3, t_peak_ext=1000, t0_ext=744, n_t=512,
                  flags=1, l_pix=-40, m_pix=300, l_rad=0.1, m_rad=-0.2, width_ext=2,
                  stamp_half_px=16, n_stamp_t=64)
    req.validate()                                  # an annulus pixel is a pixel, not "unset"
    got = decode_request(_encode(req))
    assert (got.l_pix, got.m_pix) == (-40, 300)
    WireReq(event_name="261205annv", request_id=3, t_peak_ext=1000, t0_ext=744, n_t=512,
            flags=1, l_pix=-1, m_pix=200).validate()


def _encode(req):
    from dsart.coinc import wire
    return wire.encode_cutout_request(req)


# ---------------------------------------------------------------------------
# h23 side (torch-free; R8)
# ---------------------------------------------------------------------------


def test_c2_build_request_keeps_an_annulus_peak_pixel():
    """C2's cutout request for a cluster whose peak is an annulus candidate
    carries the pixel and sky offset unchanged (validate() used to raise on
    a negative pixel, so no request was sent at all)."""
    from dsart.coinc.wire import CutoutRequest as WireReq

    for lp, mp in ((-40, 300), (300, 5), (-1, 200), (128, -230), (-1, -1)):
        req = WireReq(event_name="261205annw", request_id=1, t_peak_ext=2000, t0_ext=1744,
                      n_t=512, flags=1, l_pix=lp, m_pix=mp, l_rad=0.04, m_rad=-0.02)
        req.validate()
        assert req.has_pixel and not req.is_manual
    # "no pixel" is the MANUAL flag, never the value
    assert not WireReq(event_name="261205annx", request_id=1, t_peak_ext=2000, t0_ext=1744,
                       n_t=512, flags=1 | 8).has_pixel


def test_minus_one_minus_one_is_an_annulus_pixel_end_to_end():
    """(-1, -1) = beam offsets (-129, -129): inside the 230-px disc, outside the box, so
    a real annulus candidate can sit there. C2's request for it must carry the pixel
    (``has_pixel``), the search side must re-centre on it (not treat it as MANUAL), and
    only the MANUAL flag means "no pixel"."""
    from dsart.coinc.wire import CUTOUT_FLAG_CUTOUT, CUTOUT_FLAG_MANUAL
    from dsart.coinc.wire import CutoutRequest as WireReq
    from dsart.x2.search.annulus import R10_PX

    off = -1 - N // 2
    assert off * off * 2 <= R10_PX ** 2 and not (-125 <= off <= 124)
    req = WireReq(event_name="261205anny", request_id=1, t_peak_ext=2000, t0_ext=1744,
                  n_t=512, flags=CUTOUT_FLAG_CUTOUT, l_pix=-1, m_pix=-1,
                  l_rad=CELL * off, m_rad=CELL * off)
    req.validate()
    assert req.has_pixel and not req.is_manual
    from dsart.x2.search.cutout_service import decode_request
    got = decode_request(_encode(req))
    assert (got.l_pix, got.m_pix) == (-1, -1) and not got.is_manual
    man = replace(req, flags=CUTOUT_FLAG_CUTOUT | CUTOUT_FLAG_MANUAL)
    assert man.is_manual and not man.has_pixel


def test_plotter_labels_manual_by_flag_not_by_pixel_value():
    from dsart.coinc import plotter_cutouts as PC
    from dsart.coinc.wire import CUTOUT_FLAG_CUTOUT, CUTOUT_FLAG_MANUAL

    class _Cut:
        def __init__(self, flags):
            self.flags = flags

        def scalar(self, key):
            if key != "request_flags":
                raise KeyError(key)
            return self.flags
    assert PC._is_manual(_Cut(CUTOUT_FLAG_CUTOUT | CUTOUT_FLAG_MANUAL))
    assert not PC._is_manual(_Cut(CUTOUT_FLAG_CUTOUT))

    class _Old:
        def scalar(self, key):
            raise KeyError(key)
    assert not PC._is_manual(_Old())


def test_sidereal_veto_matches_annulus_positions():
    from dsart.coinc.veto import SiderealVetoRegistry

    reg = SiderealVetoRegistry(tol_rad=60 * 4.848e-6, min_hits=3, min_span_s=60.0,
                               now=lambda: 0.0)
    for k in range(3):
        reg.observe(0.045 + 1e-5 * k, -0.031, now=100.0 * k)
    assert reg.is_vetoed(0.045, -0.031, now=300.0)
    assert not reg.is_vetoed(-0.045, -0.031, now=300.0)              # mirror: not aliased
    assert not reg.is_vetoed(0.045 - 0.0558, -0.031, now=300.0)      # box alias position


def test_lm_to_radec_round_trips_at_the_annulus_edge():
    """Dashboard SIN (de)projection is exact (no small-angle or FoV
    assumption) out to the annulus edge (~2.9 deg)."""
    import os
    import sys
    d = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "dashboard", "dsa_monitor")
    sys.path.insert(0, os.path.normpath(d))
    try:
        import sky_astrometry as SA
    finally:
        sys.path.pop(0)
    for dec0 in (16.27, 71.63):
        l = np.array([0.05, -0.035, 0.0, 0.03])
        m = np.array([0.0, 0.035, -0.05, -0.04])
        ra, dec = SA.lm_to_radec(l, m, ra0_deg=300.0, dec0_deg=dec0)
        l2, m2 = SA.radec_to_lm(ra, dec, ra0_deg=300.0, dec0_deg=dec0)
        assert np.allclose(l2, l, atol=1e-12) and np.allclose(m2, m, atol=1e-12)
