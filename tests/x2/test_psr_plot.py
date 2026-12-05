"""psrfold WEB: fold.npz -> plot.png (dsart.x2.psr.plot), incl. degenerate folds.

numpy + matplotlib (Agg) only; runs on h23 or a search node
(tools/x2/node_cpu_tests.sh -t psrweb -- tests/x2/test_psr_plot.py).
"""

from __future__ import annotations

import json
import math
import os
import struct

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from dsart.x2.psr import plot as P  # noqa: E402


def _png_size(path) -> tuple[int, int]:
    with open(path, "rb") as fh:
        head = fh.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def _render(tmp_path, arrays, meta, name="fold"):
    npz = P.write_fold_npz(str(tmp_path / f"{name}.npz"), arrays, meta)
    out = P.render(npz, str(tmp_path / f"{name}.png"))
    assert out == str(tmp_path / f"{name}.png")
    w, h = _png_size(out)
    assert (w, h) == (1400, 900)
    assert os.path.getsize(out) > 20_000
    assert not [p for p in os.listdir(tmp_path) if p.startswith(".plot-")]
    return out


def test_synthetic_detection_renders(tmp_path):
    arrays, meta = P.synthetic_fold()
    assert arrays["phase_freq"].shape == (64, 128)
    assert np.isnan(arrays["phase_freq"][5]).all()
    _render(tmp_path, arrays, meta)


def test_npz_meta_roundtrip_is_strict_json(tmp_path):
    arrays, meta = P.synthetic_fold(detect=False)
    assert math.isnan(meta["snr"])
    npz = P.write_fold_npz(str(tmp_path / "f.npz"), arrays, meta)
    with np.load(npz, allow_pickle=False) as z:
        assert z["meta"].ndim == 0
        raw = str(z["meta"][()])
    assert json.loads(raw)["snr"] is None             # NaN -> null, not "NaN"
    a2, m2 = P.load_fold(npz)
    assert "meta" not in a2 and m2["psr"] == "B1933+16"
    assert a2["sub_mjd"].dtype == np.float64


def test_no_detection_all_channels_zapped(tmp_path):
    arrays, meta = P.synthetic_fold(detect=False, zap=tuple(range(64)), seed=4)
    arrays["phase_time"][[0, 3], :] = np.nan          # empty sub-integrations
    _render(tmp_path, arrays, meta)


def test_empty_npz_and_missing_meta(tmp_path):
    _render(tmp_path, {}, {}, "empty")
    np.savez(tmp_path / "nometa.npz", profile=np.ones(8))
    out = P.render(str(tmp_path / "nometa.npz"), str(tmp_path / "nometa.png"))
    assert _png_size(out) == (1400, 900)


def test_all_nan_and_garbage_meta(tmp_path):
    arrays = {
        "profile": np.full(64, np.nan, np.float32),
        "phase_time": np.full((1, 64), np.nan, np.float32),
        "phase_freq": np.full((64, 64), np.nan, np.float32),
        "sub_mjd": np.array([61378.9]),
        "freqs_mhz": np.full(64, np.nan, np.float32),
        "dm_trials": np.zeros(0, np.float32), "dm_snr": np.zeros(0, np.float32),
        "p_trials_s": np.array([0.5]), "p_snr": np.array([np.nan], np.float32),
    }
    meta = {"psr": "B1842+14", "snr": None, "mjd_transit": "bad",
            "efficiency": float("inf"), "binary": "yes", "nbin": None}
    _render(tmp_path, arrays, meta, "nan")


def test_constant_single_sub_single_channel_mismatched_shapes(tmp_path):
    arrays, meta = P.synthetic_fold(nsub=1, nchan=1, nbin=16)
    arrays["phase_time"][:] = 0.0
    arrays["phase_freq"][:] = 0.0
    arrays["dm_snr"] = arrays["dm_snr"][:-3]          # length mismatch
    arrays["sub_mjd"] = np.zeros(5)                    # wrong length
    arrays["profile"] = arrays["profile"].reshape(1, -1)   # wrong ndim
    _render(tmp_path, arrays, meta, "odd")


def test_meta_parsing_variants():
    assert P._parse_meta(None) == {}
    assert P._parse_meta(np.array('{"psr": "X"}')) == {"psr": "X"}
    assert P._parse_meta(np.array(b'{"psr": "Y"}')) == {"psr": "Y"}
    assert P._parse_meta(np.array("not json")) == {}
    assert P._parse_meta({"psr": "Z"}) == {"psr": "Z"}


def test_clim_and_edges_degenerate():
    assert P._clim(np.full(10, np.nan)) == (0.0, 1.0)
    lo, hi = P._clim(np.zeros(10))
    assert hi > lo
    e = P._edges(np.array([1.0, 2.0, 3.0]))
    assert np.allclose(e, [0.5, 1.5, 2.5, 3.5])
    assert np.allclose(P._edges(np.array([5.0]), 2.0), [4.0, 6.0])


def test_ppdot_figure(tmp_path):
    arrays, meta = P.synthetic_fold()
    npz = P.write_fold_npz(str(tmp_path / "fold.npz"), arrays, meta)
    out = P.render_ppdot_file(npz, str(tmp_path / "ppdot.png"))
    assert out == str(tmp_path / "ppdot.png")
    assert _png_size(out)[0] == 960 and _png_size(out)[1] in (819, 820)
    assert os.path.getsize(out) > 20_000
    assert not [p for p in os.listdir(tmp_path) if p.startswith(".plot-")]
    # a non-detection (flat noise) still renders
    a2, m2 = P.synthetic_fold(detect=False)
    assert P.render_ppdot(a2, m2, str(tmp_path / "nd.png")) is not None


def test_ppdot_figure_absent_for_old_folds(tmp_path):
    arrays, meta = P.synthetic_fold()
    for k in ("pd_trials", "ppdot_snr"):
        arrays.pop(k)
    assert P.render_ppdot(arrays, meta, str(tmp_path / "x.png")) is None
    assert not (tmp_path / "x.png").exists()
    arrays, meta = P.synthetic_fold()
    arrays["ppdot_snr"] = arrays["ppdot_snr"][:, :5]          # shape mismatch
    assert P.render_ppdot(arrays, meta, str(tmp_path / "y.png")) is None
    arrays, meta = P.synthetic_fold()
    arrays["ppdot_snr"] = np.full_like(arrays["ppdot_snr"], np.nan)
    assert P.render_ppdot(arrays, meta, str(tmp_path / "z.png")) is None


def test_cli(tmp_path):
    assert P.main(["--synthetic", str(tmp_path / "syn")]) == 0
    assert _png_size(tmp_path / "syn" / "plot.png") == (1400, 900)
    assert P.main([str(tmp_path / "syn" / "fold.npz"),
                   str(tmp_path / "again.png")]) == 0
    assert (tmp_path / "again.png").is_file()
    assert P.main([str(tmp_path / "syn" / "fold.npz"), str(tmp_path / "a3.png"),
                   "--ppdot", str(tmp_path / "pp.png")]) == 0
    assert _png_size(tmp_path / "pp.png")[0] == 960
