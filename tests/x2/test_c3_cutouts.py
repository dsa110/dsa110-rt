"""x2 D7: C3 veto metrics on cutouts; REJECT drops raw windows."""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np

from dsart.coinc import cube_veto as CV
from dsart.coinc.archive import C1_WINDOW_CSV_FIELDS
from dsart.coinc.wire import CUTOUT_FLAG_CUTOUT, CutoutRequest
from dsart.services import c3 as c3mod
from dsart.x2.cutout import products as PR
from dsart.x2.cutout import schema as S
from dsart.x2.opoint import opoint_2x
from dsart.x2.plan import build_tiered_plan_for_opoint

N = 32
NT = 128
T0 = 20_000
SIDS = [1, 2, 9, 13]


@lru_cache(maxsize=None)
def _plan():
    return build_tiered_plan_for_opoint(opoint_2x("gridded", 4, 8))


def _event(tmp: Path, name: str, fg: int, *, halves=range(8),
           burst_row: int = 64, burst_pix=(12, 17), amp: float = 40.0,
           empty: bool = False, lost_rows=None, mark_lost: bool = True,
           legacy_partial: bool = False, annulus_pix=None,
           recentred: bool = True) -> Path:
    """``annulus_pix``: an annulus (ring) trigger at this out-of-box C1 pixel; the
    producer RE-CENTRES its cutout (gridkern R6), so the burst sits at (N/2, N/2), the
    request pixel is N/2 and ``status_json`` carries ``centre_pix`` (unless not
    ``recentred``: a cutout without the R6 marker, as before the fix). ``lost_rows``: ext rows of the trigger's coarse DM whose inputs were
    lost (imaged to zero; ``row_valid`` 0 there when ``mark_lost``, per-row
    marker). ``legacy_partial``: a pre-2026-12-05 cutout of a lossy node --
    ``row_valid`` 0 on every row of every DM, input fraction 0.999."""
    plan = _plan()
    ev = tmp / name
    d_trig = int(plan.fine_to_coarse[fg])
    l_c1, m_c1 = (12, 17) if annulus_pix is None else annulus_pix
    l_req, m_req = l_c1, m_c1
    if annulus_pix is not None:
        burst_pix = l_req, m_req = (N // 2, N // 2)
    for h in halves:
        ax = S.fine_axis_for_half(plan, h, t_ext_native=16)
        n_f = len(ax["fine_dm_pc_cc"])
        rng = np.random.default_rng(100 + h)
        imgs = rng.normal(size=(NT, n_f, N, N)).astype(np.float32)
        # tier-B fines carry each 1.05 ms value on two T_ext rows (SPEC §9)
        tb = np.flatnonzero(ax["t_step_ext"] == 2)
        imgs[1::2, tb] = imgs[0::2, tb]
        hit = np.flatnonzero(ax["fine_global_idx"] == fg)
        if hit.size:
            f = int(hit[0])
            step = int(ax["t_step_ext"][f])
            r0 = burst_row - burst_row % step
            imgs[r0:r0 + step, f, burst_pix[0], burst_pix[1]] += amp
        if empty:                                   # window rotated out before the copy
            imgs[:] = 0.0
        rv = np.full((NT, len(ax["coarse_owned"])), not empty)
        ivf = np.full(n_f, 0.0 if empty else 1.0, np.float32)
        status = None
        if lost_rows is not None:
            status = {PR.ROW_VALID_RULE_KEY: PR.ROW_VALID_RULE_PER_ROW}
            k = int(np.flatnonzero(ax["coarse_owned"] == d_trig)[0]) \
                if d_trig in ax["coarse_owned"] else None
            if k is not None:
                blk = slice(int(ax["fine_offset"][k]), int(ax["fine_offset"][k + 1]))
                imgs[lost_rows, blk] = 0.0
                ivf[blk] = 1.0 - len(lost_rows) / NT
                if mark_lost:
                    rv[lost_rows, k] = False
        if legacy_partial:
            rv[:] = False
            ivf[:] = 0.999
        if annulus_pix is not None and recentred:
            status = dict(status or {}, centre_pix=[int(m_c1), int(l_c1)],
                          req_l_pix=int(l_c1), req_m_pix=int(m_c1))
        req = CutoutRequest(
            event_name=name, request_id=1, t_peak_ext=T0 + 64, t0_ext=T0,
            n_t=NT, width_ext=1, dm_peak_pc_cc=float(plan.fine_dm[fg]),
            l_pix=l_req, m_pix=m_req, fine_global_peak=fg, coarse_global_peak=d_trig,
            stamp_half_px=0, n_stamp_t=0, flags=CUTOUT_FLAG_CUTOUT)
        fields = S.assemble_cutout(
            axis=ax, images=imgs, n_t=NT,
            sigma_applied=np.ones((NT, n_f), np.float32),
            row_valid=rv, input_valid_frac=ivf, request=req, status_detail=status,
            identity=dict(search_node_id=SIDS[h // 2], gpu_half=h % 2,
                          half_index=h, plan_id=plan.plan_id),
            clock=dict(t_ext_us=524.288, native_per_ext=16),
            geometry=dict(n_grid=N))
        S.write_cutout(ev / "cutouts", fields)
    (ev / "Level2").mkdir(parents=True, exist_ok=True)
    owner = int(plan.owner_half[d_trig])
    row = {k: "" for k in C1_WINDOW_CSV_FIELDS}
    row.update(dict(mjd=61335.0, event_specnum=T0 + 64, snr=30.0,
                    dm_pc_cc=float(plan.fine_dm[fg]), dm_idx_global=fg,
                    fine_dm_idx=int(plan.fine_local_idx[fg]), l_pix=l_c1,
                    m_pix=m_c1, width_samples=1, kernel_id="unit:d1:b1",
                    search_node_id=SIDS[owner // 2], gpu_half=owner % 2))
    with open(ev / "Level2" / f"C1_window_{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(C1_WINDOW_CSV_FIELDS))
        w.writeheader()
        w.writerow(row)
    return ev


def _tier_fine(tier: int) -> int:
    plan = _plan()
    cand = np.flatnonzero(plan.fine_tier == tier)
    d = int(plan.fine_to_coarse[cand[0]]) + 1          # an interior bucket
    sl = plan.fines_of(d)
    return int(sl.start + (sl.stop - sl.start) // 2)


def test_real_burst_keeps_tier_a(tmp_path: Path) -> None:
    ev = _event(tmp_path, "261022aaaa", _tier_fine(0))
    m = CV.compute_metrics(ev, "261022aaaa")
    assert m.ok and m.source == "cutouts" and m.t_ext_us == 524.288
    assert m.t_shift == 0 and m.dm_shift_trials == 0 and m.apex_mismatch == 0
    assert m.tz_trig > 10 and m.img_off_apex < 1.0
    assert m.n_cubes == _plan().n_coarse
    d = CV.decide(m, is_injection=False)
    assert d.keep, d


def test_recentred_annulus_trigger_measures_r1_from_the_cutout_centre(tmp_path: Path) -> None:
    """2026-12-06: a 25-sigma ring injection (261206noys) read img_off 166 px -- the C1
    row's out-of-box pixel vs the re-centred cutout's centre burst -- and would have been
    R1-REJECTed as a sky event. R1 must compare against the cutout's requested pixel."""
    ev = _event(tmp_path, "261206aaaa", _tier_fine(0), annulus_pix=(60, 75))
    m = CV.compute_metrics(ev, "261206aaaa")
    assert m.ok and m.source == "cutouts"
    assert (m.l_pix_trig, m.m_pix_trig) == (N // 2, N // 2)
    assert m.img_off_apex < 1.0
    d = CV.decide(m, is_injection=False)
    assert d.keep and "R1_image_offset" not in d.rules_fired, d


def test_unmarked_cutout_still_judged_from_the_c1_pixel(tmp_path: Path) -> None:
    """Control: without the R6 ``centre_pix`` marker the C1 pixel stands, so the same
    geometry IS an R1 offset (the rule itself is unchanged)."""
    ev = _event(tmp_path, "261206aaab", _tier_fine(0), annulus_pix=(60, 75), recentred=False)
    m = CV.compute_metrics(ev, "261206aaab")
    assert m.ok and (m.l_pix_trig, m.m_pix_trig) == (60, 75)
    assert m.img_off_apex > CV.CubeVetoThresholds().r1_img_off_px
    assert "R1_image_offset" in CV.decide(m, is_injection=False).rules_fired


def test_tier_b_rows_in_text_units(tmp_path: Path) -> None:
    fg = _tier_fine(1)
    ev = _event(tmp_path, "261022bbbb", fg, burst_row=64)
    m = CV.compute_metrics(ev, "261022bbbb")
    assert m.ok and m.t_apex % 2 == 0 and m.t_apex == 64
    assert m.apex_mismatch == 0 and m.img_off_apex < 1.0


def test_missing_owner_half_fails_open(tmp_path: Path) -> None:
    fg = _tier_fine(0)
    owner = int(_plan().owner_half[_plan().fine_to_coarse[fg]])
    ev = _event(tmp_path, "261022cccc", fg,
                halves=[h for h in range(8) if h != owner])
    m = CV.compute_metrics(ev, "261022cccc")
    assert not m.ok and m.reason == "trigger cutout absent"
    assert CV.decide(m, is_injection=False).keep


def test_empty_trigger_cutout_fails_open(tmp_path: Path) -> None:
    """2026-11-09: cutouts whose rows had rotated out of the raw ring were all
    zeros; R1/R4/R5/R10 fired on them and 28 real events were REJECTed with
    their voltages deleted. No valid input is not evidence: KEEP."""
    ev = _event(tmp_path, "261022eeee", _tier_fine(0), empty=True)
    m = CV.compute_metrics(ev, "261022eeee")
    assert not m.ok and m.reason == "trigger cutout holds no valid rows"
    assert CV.decide(m, is_injection=False).keep


def test_r2_in_ms(tmp_path: Path) -> None:
    m = CV.CubeMetrics(ok=True, t_shift=50, t_ext_us=524.288, tz_trig=20.0,
                       tz_apex=20.0, imgz_apex=20.0, source="cutouts")
    # 50 T_ext = 26.2 ms: under 31.5 ms (rule in ms) but > 30 samples
    assert "R2_time_shift" in CV.decide(m, is_injection=False).rules_fired
    th = CV.CubeVetoThresholds(r2_t_shift_ms=31.5)
    assert "R2_time_shift" not in CV.decide(
        m, is_injection=False, thresholds=th).rules_fired
    m70 = CV.CubeMetrics(ok=True, t_shift=70, t_ext_us=524.288, tz_trig=20.0,
                         tz_apex=20.0, imgz_apex=20.0)
    assert "R2_time_shift" in CV.decide(
        m70, is_injection=False, thresholds=th).rules_fired
    # 1x metrics (t_ext_us 0) keep the samples rule even with ms configured
    m1 = CV.CubeMetrics(ok=True, t_shift=31, tz_trig=20.0, tz_apex=20.0,
                        imgz_apex=20.0)
    assert "R2_time_shift" in CV.decide(
        m1, is_injection=False, thresholds=th).rules_fired


class _Store:
    def get_dict(self, key: str) -> Optional[Any]:
        return None

    def put_dict(self, key, value) -> None:
        pass


def test_reject_deletes_raw_keeps_cutouts(tmp_path: Path) -> None:
    cfg = c3mod.C3Config(
        archive_root=tmp_path / "candidates",
        rejected_root=tmp_path / "rejected",
        state_path=tmp_path / "state.json", fired_injection_log=None,
        corr_nodes={}, flag_only=False, raw_reap_quiet_s=0.0)   # raw/ already quiet
    svc = c3mod.C3Service(cfg, mon_store=_Store())
    ev = cfg.archive_root / "261022dddd"
    (ev / "raw" / "raw_s1_g0").mkdir(parents=True)
    (ev / "raw" / "raw_s1_g0" / "raw_d000.npz").write_bytes(b"x" * 64)
    (ev / "cutouts").mkdir(parents=True)
    (ev / "cutouts" / "cutout_s1_g0.npz").write_bytes(b"c")
    (ev / "Level3").mkdir()
    out = svc._do_reject("261022dddd", ev,
                         CV.VetoDecision(keep=False, rules_fired=("R10",)),
                         flag_only=False)
    assert out["reject"]["raw_files_deleted"] == 1
    assert not (ev / "raw").exists()
    assert (ev / "cutouts" / "cutout_s1_g0.npz").is_file()


# ---------------------------------------------------------------------------
# per-row row_valid (2026-12-05)
# ---------------------------------------------------------------------------

def _metrics_key(m) -> tuple:
    return (m.ok, m.t_apex, m.fdm_apex, m.t_shift, m.dm_shift_trials,
            round(m.tz_trig, 6), round(m.tz_apex, 6), round(m.dmz, 6), m.g_apex_cube_same)


def test_legacy_partial_cutouts_are_judged_like_complete_ones(tmp_path: Path) -> None:
    """A pre-per-row cutout of a lossy node (row_valid 0 on every row, input
    0.999) carried data on every row: C3 judges it exactly as a complete one."""
    fg = _tier_fine(0)
    a = CV.compute_metrics(_event(tmp_path, "261022lgcy", fg, legacy_partial=True), "261022lgcy")
    b = CV.compute_metrics(_event(tmp_path, "261022clen", fg), "261022clen")
    assert a.ok and _metrics_key(a) == _metrics_key(b)


def test_lost_rows_at_the_trigger_fail_open(tmp_path: Path) -> None:
    """The trigger's own rows carried no data: no evidence either way -- KEEP."""
    ev = _event(tmp_path, "261022lstt", _tier_fine(0), lost_rows=list(range(60, 70)))
    m = CV.compute_metrics(ev, "261022lstt")
    assert not m.ok and m.reason == "trigger cutout rows invalid at the trigger"
    assert CV.decide(m, is_injection=False).keep


def test_lost_rows_away_from_the_trigger_are_neutral(tmp_path: Path, monkeypatch) -> None:
    """Invalid rows away from the trigger are replaced by their fine's median:
    the burst is still found where it is, and the result is the same as if
    those rows had never been zero."""
    monkeypatch.setattr(CV, "_TRIGGER_ROW_GUARD_EXT", 16)      # NT=128: room outside the guard
    fg = _tier_fine(0)
    lost = list(range(0, 30))
    m = CV.compute_metrics(_event(tmp_path, "261022lsta", fg, lost_rows=lost), "261022lsta")
    assert m.ok and m.t_apex == 64 and m.t_shift == 0 and m.dm_shift_trials == 0
    assert CV.decide(m, is_injection=False).keep
    # ... and an unmarked copy (zeros taken as data) is what the fill corrects
    u = CV.compute_metrics(_event(tmp_path, "261022lstu", fg, lost_rows=lost, mark_lost=False),
                           "261022lstu")
    assert u.ok and u.t_apex == 64 and m.tz_trig != u.tz_trig


def test_fill_invalid_rows() -> None:
    pg = np.arange(40, dtype=np.float32).reshape(10, 4)
    ok = np.ones(10, bool)
    assert CV._fill_invalid_rows(pg, ok) is pg and CV._fill_invalid_rows(pg, None) is pg
    assert CV._fill_invalid_rows(pg, ~ok) is pg                  # nothing valid: unchanged
    ok[[0, 9]] = False
    out = CV._fill_invalid_rows(pg, ok)
    assert np.array_equal(out[1:9], pg[1:9])
    assert np.array_equal(out[0], np.median(pg[1:9], axis=0)) and np.array_equal(out[0], out[9])
    assert CV._fill_invalid_rows(pg, ok[:5]) is pg               # wrong length: untouched


def test_effective_row_valid_translates_older_cutouts() -> None:
    import json

    rv = np.zeros((6, 3), np.uint8)
    rv[2:4, 1] = 1
    a = dict(row_valid=rv, input_valid_frac=np.array([0.9, 0.99, 0.0, 0.0, 1.0], np.float32),
             fine_offset=np.array([0, 2, 4, 5], np.int32), status_json=np.array("{}"))
    want = np.ones((6, 3), bool)
    want[:, 1] = False                                          # only the input-less DM
    assert np.array_equal(PR.effective_row_valid(a), want)
    assert not PR.row_valid_is_per_row(a)
    a["status_json"] = np.array(json.dumps({PR.ROW_VALID_RULE_KEY: PR.ROW_VALID_RULE_PER_ROW}))
    assert PR.row_valid_is_per_row(a)
    assert np.array_equal(PR.effective_row_valid(a), rv.astype(bool))
