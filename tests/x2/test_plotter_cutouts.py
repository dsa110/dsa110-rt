"""x2 D8: the four event panels rendered from cutouts."""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from dsart.coinc import plotter as PL  # noqa: E402
from dsart.coinc.archive import C1_WINDOW_CSV_FIELDS  # noqa: E402
from dsart.coinc.plotter_cutouts import assemble_dm_time  # noqa: E402
from dsart.coinc.wire import CUTOUT_FLAG_CUTOUT, CutoutRequest  # noqa: E402
from dsart.x2.cutout import products as PR  # noqa: E402
from dsart.x2.cutout import schema as S  # noqa: E402
from dsart.x2.opoint import opoint_2x  # noqa: E402
from dsart.x2.plan import build_tiered_plan_for_opoint  # noqa: E402

N = 24
NT = 64
NAME = "261022plot"
SIDS = [1, 2, 9, 13]


@lru_cache(maxsize=None)
def _plan():
    return build_tiered_plan_for_opoint(opoint_2x("gridded", 4, 8))


def _write_half(ev: Path, h: int, fine_global_peak: int, peak_dm: float,
                ivf: float = 1.0, pix=(10, 14), status=None, row_valid=None) -> None:
    plan = _plan()
    ax = S.fine_axis_for_half(plan, h, t_ext_native=16)
    n_f = len(ax["fine_dm_pc_cc"])
    rng = np.random.default_rng(h)
    imgs = rng.normal(size=(NT, n_f, N, N)).astype(np.float32)
    hit = np.flatnonzero(ax["fine_global_idx"] == fine_global_peak)
    if hit.size:
        imgs[32:34, hit[0], 10, 14] += 30.0
    req = CutoutRequest(
        event_name=NAME, request_id=1, t_peak_ext=10_032, t0_ext=10_000,
        n_t=NT, width_ext=2, dm_peak_pc_cc=peak_dm, l_pix=pix[0], m_pix=pix[1],
        fine_global_peak=fine_global_peak,
        coarse_global_peak=int(plan.fine_to_coarse[fine_global_peak]),
        stamp_half_px=4, n_stamp_t=8, stamp_dm_halfwidth_pc_cc=20.0,
        flags=CUTOUT_FLAG_CUTOUT)
    fields = S.assemble_cutout(
        axis=ax, images=imgs, n_t=NT,
        sigma_applied=np.ones((NT, n_f), np.float32),
        # before 2026-12-05 the producer marked a whole coarse DM row-invalid when
        # any input was missing (no status marker); per-row cutouts pass row_valid
        row_valid=(np.full((NT, len(ax["coarse_owned"])), ivf >= 1.0) if row_valid is None
                   else row_valid),
        input_valid_frac=np.full(n_f, ivf, np.float32), request=req,
        identity=dict(search_node_id=SIDS[h // 2], gpu_half=h % 2,
                      half_index=h, plan_id=plan.plan_id),
        clock=dict(t_ext_us=524.288, native_per_ext=16),
        geometry=dict(n_grid=N), status_detail=status)
    S.write_cutout(ev / "cutouts", fields)


def _event(tmp: Path, halves, fg=None, per_half=None, **half_kw) -> Path:
    plan = _plan()
    fg = int(plan.fines_of_half(3)[7]) if fg is None else int(fg)
    dm = float(plan.fine_dm[fg])
    ev = tmp / NAME
    for h in halves:
        _write_half(ev, h, fg, dm, **dict(half_kw, **(per_half(h) if per_half else {})))
    (ev / "Level2").mkdir(parents=True, exist_ok=True)
    row = {k: 0 for k in C1_WINDOW_CSV_FIELDS}
    row.update(dict(mjd=61335.0, event_specnum=10_032, snr=25.0, dm_pc_cc=dm,
                    dm_idx_global=fg, fine_dm_idx=3, l_pix=10, m_pix=14,
                    width_samples=2, kernel_id="unit:d1:b2", search_node_id=2,
                    gpu_half=1, trigger=NAME, inj_id=""))
    with open(ev / "Level2" / f"C1_window_{NAME}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(C1_WINDOW_CSV_FIELDS))
        w.writeheader()
        w.writerow(row)
    (ev / "Level3").mkdir(exist_ok=True)
    missing = {f"s{SIDS[h // 2]}g{h % 2}": "no_status"
               for h in range(8) if h not in halves}
    (ev / "Level3" / f"{NAME}.json").write_text(json.dumps(
        {"products": {"missing": missing}}))
    return ev


def test_assemble_dm_time_sorted_and_gapped(tmp_path: Path) -> None:
    ev = _event(tmp_path, [0, 1, 3, 4, 5, 6, 7])          # half 2 missing
    prod = PR.load_event_products(ev)
    img, t_ms, row_dm, row_step, src = assemble_dm_time(prod.planes, 10_032)
    finite = row_dm[np.isfinite(row_dm)]
    assert np.all(np.diff(finite) > 0)                     # sorted by DM
    assert np.isnan(row_dm).any()                          # gap band(s)
    assert t_ms[32] == pytest.approx(0.0)
    assert t_ms[1] - t_ms[0] == pytest.approx(0.524288)
    assert set(row_step[np.isfinite(row_dm)].tolist()) == {1, 2}
    n_real = sum(1 for s in src if s[0] >= 0)
    plan = _plan()
    assert n_real == sum(len(plan.fines_of_half(h)) for h in (0, 1, 3, 4, 5, 6, 7))


def test_partial_halves_are_drawn_and_only_inputless_planes_blanked(tmp_path: Path) -> None:
    """2026-11-09: n01/n02 lose ~1e-3 of their packets, the producer marks
    their coarse DMs row-invalid, and the waterfall blanked half its bands.
    A plane with any input is drawn; a plane with none stays blank."""
    plan = _plan()
    fg = int(plan.fines_of(2).start + 3)
    ev = tmp_path / NAME
    for h in range(8):
        _write_half(ev, h, fg, float(plan.fine_dm[fg]),
                    ivf=(0.998 if h < 4 else 0.0 if h == 7 else 1.0))
    prod = PR.load_event_products(ev)
    img, _t, row_dm, _st, row_src = assemble_dm_time(prod.planes, 10_032)
    for r, (i, _j, _fg) in enumerate(row_src):
        if i < 0:
            continue
        half = prod.planes[i].gpu_half + 2 * SIDS.index(prod.planes[i].sid)
        assert np.isfinite(img[r]).any() == (half != 7), (half, row_dm[r])


def test_render_from_cutouts(tmp_path: Path) -> None:
    _event(tmp_path, [0, 1, 3, 4, 5, 6, 7])
    paths = PL.render_event_plots(PL.PlotJob(event_name=NAME,
                                             archive_root=tmp_path))
    names = sorted(p.name for p in paths)
    assert names == sorted(f"{k}_{NAME}.png" for k in
                           ("dm_time", "image_peak", "lightcurve", "kernel_snrs"))
    for p in paths:
        assert p.is_file() and p.stat().st_size > 5000


def test_render_without_owner_half_uses_placeholders(tmp_path: Path) -> None:
    _event(tmp_path, [0, 1, 2])                            # owner half 3 missing
    paths = {p.name: p for p in PL.render_event_plots(
        PL.PlotJob(event_name=NAME, archive_root=tmp_path))}
    assert paths[f"dm_time_{NAME}.png"].is_file()
    assert paths[f"lightcurve_{NAME}.png"].is_file()


def test_cube_events_never_enter_the_cutout_path(tmp_path: Path, monkeypatch) -> None:
    """1x: no cutouts/ -> the cube renderer runs untouched."""
    import dsart.coinc.plotter_cutouts as PC

    def boom(*a, **k):
        raise AssertionError("cutout path used for a cube event")

    monkeypatch.setattr(PC, "render_cutout_plots", boom)
    (tmp_path / "260801cube" / "cubes").mkdir(parents=True)
    paths = PL.render_event_plots(PL.PlotJob(event_name="260801cube",
                                             archive_root=tmp_path))
    assert len(paths) == 4                                 # placeholders


@pytest.mark.parametrize("pix,status,want", [
    ((N // 2, N // 2), {"centre_pix": [-40, 300], "req_l_pix": -40, "req_m_pix": 300},
     "annulus candidate pixel (l,m)=(-40,300) re-centred to (12,12)"),
    ((300, 5), None, "detected pixel (l,m)=(300,5) outside the image"),
])
def test_image_panel_of_an_annulus_cutout(tmp_path: Path, monkeypatch, pix, status, want) -> None:
    """gridkern R6/R8: a re-centred annulus cutout names the candidate's own
    pixel; a pixel outside the image draws no reticle (which would rescale
    the axes) and never raises."""
    import matplotlib.figure as MF
    seen = {}
    orig = MF.Figure.savefig

    def spy(self, fname, *a, **k):
        if "image_peak" in str(fname):
            ax = self.axes[0]
            seen.update(xlim=ax.get_xlim(), ylim=ax.get_ylim(),
                        text=" ".join(t.get_text() for a in [self] + self.axes for t in a.texts))
        return orig(self, fname, *a, **k)

    monkeypatch.setattr(MF.Figure, "savefig", spy)
    _event(tmp_path, [0, 1, 3, 4, 5, 6, 7], pix=pix, status=status)
    paths = PL.render_event_plots(PL.PlotJob(event_name=NAME, archive_root=tmp_path))
    assert any(p.name == f"image_peak_{NAME}.png" for p in paths)
    assert seen["xlim"] == pytest.approx((-0.5, N - 0.5))
    assert seen["ylim"] == pytest.approx((-0.5, N - 0.5))
    assert want in seen["text"]


_PER_ROW = {PR.ROW_VALID_RULE_KEY: PR.ROW_VALID_RULE_PER_ROW}


def test_per_row_validity_blanks_only_the_invalid_rows(tmp_path: Path) -> None:
    """2026-12-05: row_valid is per row. A few lost datagrams (input < 1) leave
    every row drawn; rows that lost their inputs are blank -- in their own
    coarse DM only, and only those rows (the detection's plane here: its
    lightcurve renders with a gap)."""
    plan = _plan()
    ax1 = S.fine_axis_for_half(plan, 1, t_ext_native=16)
    fg = int(ax1["fine_global_idx"][1])                    # half 1, first coarse DM
    rv1 = np.ones((NT, len(ax1["coarse_owned"])), bool)
    rv1[20:30, 0] = False

    def per_half(h):
        n_d = len(S.fine_axis_for_half(plan, h, t_ext_native=16)["coarse_owned"])
        return dict(row_valid=rv1 if h == 1 else np.ones((NT, n_d), bool))

    ev = _event(tmp_path, range(8), fg=fg, per_half=per_half, ivf=0.9995, status=_PER_ROW)
    prod = PR.load_event_products(ev)
    img, _t, _row_dm, _st, row_src = assemble_dm_time(prod.planes, 10_032)
    n_blank = 0
    for r, (i, _j, _fg) in enumerate(row_src):
        if i < 0:
            continue
        p = prod.planes[i]
        if (p.sid, p.gpu_half) == (SIDS[0], 1) and p.coarse == int(ax1["coarse_owned"][0]):
            assert np.isnan(img[r, 20:30]).all()
            assert np.isfinite(np.delete(img[r], np.arange(20, 30))).all()
            n_blank += 1
        else:
            assert np.isfinite(img[r]).all(), (p.sid, p.gpu_half, p.coarse)
    assert n_blank == int(ax1["fine_offset"][1])
    paths = PL.render_event_plots(PL.PlotJob(event_name=NAME, archive_root=tmp_path))
    assert sorted(p.name for p in paths) == sorted(
        f"{k}_{NAME}.png" for k in ("dm_time", "image_peak", "lightcurve", "kernel_snrs"))
    assert all(p.is_file() and p.stat().st_size > 5000 for p in paths)


def test_valid_z_ignores_invalid_rows() -> None:
    from dsart.coinc.plotter_cutouts import _valid_z

    x = np.r_[np.zeros(10), np.random.default_rng(1).normal(size=50)].astype(np.float32)
    rv = np.r_[np.zeros(10, bool), np.ones(50, bool)]
    z = _valid_z(x, rv, PL._robust_z)
    assert np.isnan(z[:10]).all() and np.allclose(z[10:], PL._robust_z(x[10:]))
    assert np.allclose(_valid_z(x, None, PL._robust_z), PL._robust_z(x))
