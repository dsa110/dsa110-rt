"""Unit tests for the casa38 meridian_fringestop production wrapper's pure
helpers. These run in the dsa110-rt env (numpy + stdlib); the wrapper defers
all casa38-only imports (dsamfs/astropy/dsautils) into functions, so importing
the module here does not require casa38.
"""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pytest

_WRAPPER = (
    Path(__file__).resolve().parents[1] / "tools" / "ops" / "meridian_fringestop_rt.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("meridian_fringestop_rt", _WRAPPER)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


mfs = _load_module()


# ---- snap_dec_to_grid -----------------------------------------------------


@pytest.mark.parametrize(
    "raw,step,expected",
    [
        (25.13, 0.25, 25.25),   # closer to 25.25 than 25.0
        (25.12, 0.25, 25.0),    # closer to 25.0
        (25.0, 0.25, 25.0),     # exact grid point
        (-30.0, 0.25, -30.0),
        (71.61, 0.25, 71.5),
        (71.62, 0.25, 71.5),    # 0.12 below 71.62, 0.13 above -> nearer 71.5
        (71.63, 0.25, 71.75),   # now nearer 71.75
    ],
)
def test_snap_dec_to_grid(raw, step, expected):
    assert mfs.snap_dec_to_grid(raw, step) == pytest.approx(expected)


def test_snap_grid_values_are_exact_multiples():
    # 0.25 is exact in binary; snapped values round-trip cleanly through
    # deg2rad so they match the cache's stored dec_rad to < 1e-6.
    for raw in (12.37, -7.81, 84.99):
        g = mfs.snap_dec_to_grid(raw, 0.25)
        assert abs((g / 0.25) - round(g / 0.25)) < 1e-9


def test_snap_rejects_nonpositive_step():
    with pytest.raises(ValueError):
        mfs.snap_dec_to_grid(25.0, 0.0)


# ---- filename helpers -----------------------------------------------------


def test_cache_table_filename_matches_build_scheme():
    # Must match tools/build_fstable_cache.py::_fstable_filename exactly.
    assert (
        mfs.cache_table_filename(25.25, 96, 58849.0)
        == "fringestopping_table_dec_+25.2500deg_96ant_refmjd58849.000000.npz"
    )
    assert (
        mfs.cache_table_filename(-30.0, 96, 58849.0)
        == "fringestopping_table_dec_-30.0000deg_96ant_refmjd58849.000000.npz"
    )


def test_legacy_table_name_matches_dsamfs():
    # dsamfs builds f"fringestopping_table_dec{(pt_dec*u.rad).to_value(u.deg):.1f}deg_{nant}ant.npz"
    assert mfs.legacy_table_name(25.25, 96) == "fringestopping_table_dec25.2deg_96ant.npz"
    assert mfs.legacy_table_name(25.0, 96) == "fringestopping_table_dec25.0deg_96ant.npz"
    assert mfs.legacy_table_name(-30.0, 96) == "fringestopping_table_dec-30.0deg_96ant.npz"


# ---- resolve_subband ------------------------------------------------------


def _ch0():
    # Order matters: subband = index in key order (parse_params).
    return {
        "lxd110h03": 1024, "lxd110h04": 1408, "lxd110h05": 1792, "lxd110h06": 2176,
        "lxd110h07": 2560, "lxd110h08": 2944, "lxd110h10": 3328, "lxd110h11": 3712,
        "lxd110h12": 4096, "lxd110h14": 4480, "lxd110h15": 4864, "lxd110h16": 5248,
        "lxd110h18": 5632, "lxd110h19": 6016, "lxd110h21": 6400, "lxd110h22": 6784,
    }


def test_resolve_subband_index_by_key_order():
    assert mfs.resolve_subband(_ch0(), "lxd110h03") == 0
    assert mfs.resolve_subband(_ch0(), "lxd110h10") == 6
    assert mfs.resolve_subband(_ch0(), "lxd110h22") == 15


def test_resolve_subband_unknown_host_raises():
    # Must fail loud, not silently fall back to subband 0 like dsamfs.
    with pytest.raises(KeyError):
        mfs.resolve_subband(_ch0(), "lxd110h99")


# ---- validate_cache_table -------------------------------------------------


def _write_fake_table(path: Path, *, nint=96, nbls=4656, dec_deg=25.25,
                      tsamp=0.134217728, refmjd=58849.0):
    np.savez(
        path,
        dec_rad=math.radians(dec_deg),
        tsamp_s=tsamp,
        bw=np.zeros((nint, nbls), dtype=np.float64),
        bwref=np.zeros((nbls, nint), dtype=np.float64),
        refmjd=refmjd,
    )


def test_validate_cache_table_ok(tmp_path):
    f = tmp_path / mfs.cache_table_filename(25.25, 96, 58849.0)
    _write_fake_table(f)
    ok, reason = mfs.validate_cache_table(
        f, nbls=4656, nint=96, dec_deg_grid=25.25, tsamp=0.134217728, refmjd=58849.0,
    )
    assert ok, reason


def test_validate_cache_table_missing(tmp_path):
    ok, reason = mfs.validate_cache_table(
        tmp_path / "nope.npz", nbls=4656, nint=96, dec_deg_grid=25.25,
        tsamp=0.134217728, refmjd=58849.0,
    )
    assert not ok and "does not exist" in reason


def test_validate_cache_table_wrong_shape(tmp_path):
    f = tmp_path / "t.npz"
    _write_fake_table(f, nint=48)
    ok, reason = mfs.validate_cache_table(
        f, nbls=4656, nint=96, dec_deg_grid=25.25, tsamp=0.134217728, refmjd=58849.0,
    )
    assert not ok and "shape" in reason


def test_validate_cache_table_dec_mismatch(tmp_path):
    f = tmp_path / "t.npz"
    _write_fake_table(f, dec_deg=25.5)
    ok, reason = mfs.validate_cache_table(
        f, nbls=4656, nint=96, dec_deg_grid=25.25, tsamp=0.134217728, refmjd=58849.0,
    )
    assert not ok and "dec_rad" in reason


def test_validate_cache_table_refmjd_mismatch(tmp_path):
    f = tmp_path / "t.npz"
    _write_fake_table(f, refmjd=59000.0)
    ok, reason = mfs.validate_cache_table(
        f, nbls=4656, nint=96, dec_deg_grid=25.25, tsamp=0.134217728, refmjd=58849.0,
    )
    assert not ok and "refmjd" in reason


# ---- stage_legacy_symlink -------------------------------------------------


def test_stage_legacy_symlink_creates_and_replaces(tmp_path):
    cache = tmp_path / "cache"
    work = tmp_path / "work"
    cache.mkdir()
    cache_file = cache / mfs.cache_table_filename(25.25, 96, 58849.0)
    cache_file.write_bytes(b"x")

    dest = mfs.stage_legacy_symlink(cache_file, work, 25.25, 96)
    assert dest.is_symlink()
    assert dest.name == "fringestopping_table_dec25.2deg_96ant.npz"
    assert Path(os.readlink(dest)) == cache_file

    # Re-staging replaces a stale symlink without error.
    dest2 = mfs.stage_legacy_symlink(cache_file, work, 25.25, 96)
    assert dest2 == dest and dest2.is_symlink()


# ---- SPL heartbeat (distinct key + file family) ---------------------------


def test_heartbeat_key_differs_for_spl():
    hb = mfs.Heartbeat(cn_id=6, working_dir=Path("/tmp"), subband=3, dec_deg=25.25)
    hb_spl = mfs.Heartbeat(
        cn_id=6, working_dir=Path("/tmp"), subband=3, dec_deg=25.25, spl=True,
    )
    assert hb._key == "/mon/corr_rt/6/meridian_ready"
    assert hb_spl._key == "/mon/corr_rt/6/meridian_spl_ready"


def test_heartbeat_newest_hdf5_separates_spl_and_prod(tmp_path):
    # Production hdf5 + SPL hdf5 share a working dir here (in production
    # they don't, but the glob must still pick the right family).
    (tmp_path / "2026-06-16T00:00:00_sb03.hdf5").write_bytes(b"x")
    (tmp_path / "2026-06-16T00:00:00_sb03_spl.hdf5").write_bytes(b"x")

    prod = mfs.Heartbeat(cn_id=6, working_dir=tmp_path, subband=3, dec_deg=25.25)
    spl = mfs.Heartbeat(
        cn_id=6, working_dir=tmp_path, subband=3, dec_deg=25.25, spl=True,
    )
    prod_last, prod_n = prod._newest_hdf5()
    spl_last, spl_n = spl._newest_hdf5()
    assert prod_last == "2026-06-16T00:00:00_sb03.hdf5" and prod_n == 1
    assert spl_last == "2026-06-16T00:00:00_sb03_spl.hdf5" and spl_n == 1


# ---- SPL CLI override args (exercise the REAL main() parser) ---------------


def test_main_parser_accepts_spl_override_args(monkeypatch):
    """main()'s real argparse must accept the SPL override flags. We stub
    _prepare (the only etcd-touching call before --prepare-only returns)
    so the test stays offline and asserts on the parsed Namespace."""
    import shlex

    captured = {}

    def _fake_prepare(args):
        captured["args"] = args
        return {"subband": 3, "dec_grid": 25.25, "working_dir": args.working_dir,
                "cache_ok": True, "eff_nint": 96, "override_nfreq_int": 4}

    monkeypatch.setattr(mfs, "_prepare", _fake_prepare)
    argv = shlex.split(
        "--cn-id 6 --pt-dec-deg 25.25 --spl --integration-s 12.884901888 "
        "--nfreq-int-spl 4 --working-dir /home/ubuntu/data/spl --prepare-only"
    )
    rc = mfs.main(argv)
    assert rc == 0
    args = captured["args"]
    assert args.spl is True
    assert args.integration_s == pytest.approx(12.884901888)
    assert args.nfreq_int_spl == 4
    assert str(args.working_dir) == "/home/ubuntu/data/spl"


# ---- SPL warming signal: fstable_staged in the heartbeat (2026-07-14) -----


def test_heartbeat_publishes_fstable_staged(tmp_path):
    """The staged-table existence rides every beat so the Control
    banner can hold PREPARING through a slow dsamfs regeneration."""

    class _RecStore:
        def __init__(self):
            self.puts = []

        def put_dict(self, key, val):
            self.puts.append((key, val))

    table = tmp_path / mfs.legacy_table_name(25.25, 96)
    hb = mfs.Heartbeat(
        cn_id=6, working_dir=tmp_path, subband=3, dec_deg=25.25, spl=True,
        fstable_path=table, cache_ok=False,
    )
    hb._store = _RecStore()

    hb._publish(ready=True)                      # table not written yet
    _, before = hb._store.puts[-1]
    assert before["fstable_staged"] is False
    assert before["fstable_name"] == table.name
    assert before["fstable_cache_ok"] is False

    table.write_bytes(b"x")                       # dsamfs regen finished
    hb._publish(ready=True)
    _, after = hb._store.puts[-1]
    assert after["fstable_staged"] is True


def test_heartbeat_payload_backcompat_without_fstable_path(tmp_path):
    """No fstable_path (old call sites / prod wrapper before rollout):
    the new keys stay absent rather than publishing misleading False."""

    class _RecStore:
        def __init__(self):
            self.puts = []

        def put_dict(self, key, val):
            self.puts.append((key, val))

    hb = mfs.Heartbeat(cn_id=6, working_dir=tmp_path, subband=3, dec_deg=25.25)
    hb._store = _RecStore()
    hb._publish(ready=True)
    _, payload = hb._store.puts[-1]
    assert "fstable_staged" not in payload


# ---- --xpol: cross-hand ring reader (Stokes V search, 2026-12) -------------


def test_xpol_products_spec():
    assert mfs.xpol_products_spec("XY,YX") == ([-7, -8], "_xy")
    assert mfs.xpol_products_spec(" xx, yy ") == ([-5, -6], "_xypar")
    for bad in ("XX,YY,XY", "", None, "YX,XY"):
        with pytest.raises(ValueError):
            mfs.xpol_products_spec(bad)


def test_xpol_host_selected():
    assert mfs.xpol_host_selected(None, "lxd110h04")
    assert mfs.xpol_host_selected("lxd110h03", "lxd110h03")
    assert mfs.xpol_host_selected("lxd110h03", "lxd110h03.sas.pvt")
    assert mfs.xpol_host_selected("LXD110H05, lxd110h03.sas.pvt", "lxd110h03")
    assert not mfs.xpol_host_selected("lxd110h03", "lxd110h04")
    assert not mfs.xpol_host_selected("lxd110h03", "lxd110h033")
    assert not mfs.xpol_host_selected("", "lxd110h03")


def test_suffixed_subband_formats_only_after_the_header():
    st = mfs.XpolState()
    sb = mfs.SuffixedSubband(3, st)
    assert sb == 3 and int(sb) == 3
    with pytest.raises(RuntimeError):
        f"{sb:02d}"
    st.set_products("XY,YX")
    assert f"2026-12-12T00:00:00_sb{sb:02d}" == "2026-12-12T00:00:00_sb03_xy"
    st.set_products("XX,YY")
    assert f"_sb{sb:02d}" == "_sb03_xypar"


class _RecStore:
    def __init__(self):
        self.puts = []

    def put_dict(self, key, val):
        self.puts.append((key, val))

    def get_dict(self, key):
        return {"key": key}


def test_nocalstore_drops_only_cmd_cal():
    inner = _RecStore()
    st = mfs.NoCalStore(inner)
    st.put_dict("/cmd/cal", {"cmd": "rsync"})
    st.put_dict("/cmd/cal/", {"cmd": "rsync"})
    st.put_dict("/mon/fringe/x", {"a": 1})
    assert inner.puts == [("/mon/fringe/x", {"a": 1})]
    assert st.n_dropped == 2
    assert st.get_dict("/cnf/corr") == {"key": "/cnf/corr"}


_FAKE_IO = """
    etcd = ds.DsaStore()
    fout = f"{now.strftime('%Y-%m-%dT%H:%M:%S')}_sb{subband:02d}"
    initialize_uvh5_file(fhdf5, nchan, npol, pt_dec, antenna_order,
    os.rename(f"{fout}_incomplete.hdf5", f"{fout}.hdf5")
    etcd.put_dict('/cmd/cal', {})
    header["polarization_array"] = np.array([-5, -6])
"""
_FAKE_ROUTINES = """
    reader = Reader(key)
    ... = pu.parse_params(param_file=param_file,nsfrb=nsfrb,spl=spl)
    key = int(f"0x{key_string}", 16)
"""


def test_missing_dsamfs_patterns():
    assert mfs.missing_dsamfs_patterns(
        {"io": _FAKE_IO, "routines": _FAKE_ROUTINES}) == []
    miss = mfs.missing_dsamfs_patterns(
        {"io": _FAKE_IO.replace("'/cmd/cal'", "'/cmd/cal2'"),
         "routines": _FAKE_ROUTINES})
    assert miss == ["io: '/cmd/cal'"]
    assert len(mfs.missing_dsamfs_patterns({})) == sum(
        len(v) for v in mfs.DSAMFS_XPOL_REQUIRED.values())


def _casa38_dsamfs_dir():
    for d in (Path("/home/ubuntu/anaconda3/envs/casa38/lib/python3.8/site-packages/dsamfs"),):
        if (d / "io.py").is_file() and (d / "routines.py").is_file():
            return d
    return None


@pytest.mark.skipif(_casa38_dsamfs_dir() is None, reason="casa38 dsamfs not installed here")
def test_missing_dsamfs_patterns_against_installed_dsamfs():
    d = _casa38_dsamfs_dir()
    srcs = {m: (d / f"{m}.py").read_text() for m in ("io", "routines")}
    assert mfs.missing_dsamfs_patterns(srcs) == []


class _FakeReaderObj:
    def __init__(self, key, header):
        self.key, self._header = key, header
        self.disconnected = False

    def getHeader(self):
        return dict(self._header)

    def disconnect(self):
        self.disconnected = True


def _fake_dsamfs(header):
    import types

    made = []

    def reader_cls(key):
        r = _FakeReaderObj(key, header)
        made.append(r)
        return r

    utils = types.SimpleNamespace(
        parse_params=lambda param_file=None, nsfrb=False, spl=False: tuple(
            ["p0", "bada"] + [f"p{i}" for i in range(2, 17)] + [3, "p18"]))
    routines = types.SimpleNamespace(Reader=reader_cls)
    inner_store = _RecStore()
    real_ds = types.SimpleNamespace(DsaStore=lambda: inner_store, OTHER=42)

    def init(fhdf, nfreq, npol, *a, **kw):
        fhdf["Header"] = {"polarization_array": np.array([-5, -6]),
                          "extra_keywords": {}}

    io = types.SimpleNamespace(initialize_uvh5_file=init, ds=real_ds)
    return utils, routines, io, reader_cls, made, inner_store


def test_install_xpol_patches_with_fakes():
    utils, routines, io, reader_cls, made, inner = _fake_dsamfs(
        {"DSART_XPOL_PRODUCTS": "XY,YX", "UTC_START": "x"})
    st = mfs.XpolState()
    mfs.install_xpol_patches(io, routines, utils, reader_cls,
                             key_string="cada", state=st)
    res = utils.parse_params(param_file=None, nsfrb=False, spl=False)
    assert res[1] == "cada" and res[17] == 3 and len(res) == 19
    with pytest.raises(RuntimeError):            # no name before the header
        f"{res[17]:02d}"
    r = routines.Reader(int("0xcada", 16))
    assert r is made[-1] and r.key == 0xCADA
    assert st.pols == [-7, -8] and f"{res[17]:02d}" == "03_xy"
    fhdf = {}
    io.initialize_uvh5_file(fhdf, 48, 2, "dec", [1, 2])
    assert list(fhdf["Header"]["polarization_array"]) == [-7, -8]
    assert fhdf["Header"]["extra_keywords"]["dsart_xpol_products"] == b"XY,YX"
    with pytest.raises(RuntimeError):
        io.initialize_uvh5_file({}, 48, 4)
    store = io.ds.DsaStore()
    store.put_dict("/cmd/cal", {"cmd": "rsync"})
    store.put_dict("/mon/fringe/delays", {"d": 1})
    assert inner.puts == [("/mon/fringe/delays", {"d": 1})]
    assert io.ds.OTHER == 42


def test_install_xpol_patches_refuses_a_ring_without_the_marker():
    utils, routines, io, reader_cls, made, _ = _fake_dsamfs({"UTC_START": "x"})
    st = mfs.XpolState()
    mfs.install_xpol_patches(io, routines, utils, reader_cls,
                             key_string="cada", state=st)
    with pytest.raises(ValueError):
        routines.Reader(0xCADA)
    assert made[-1].disconnected and st.pols is None


def test_heartbeat_xpol_key_glob_and_payload(tmp_path):
    with pytest.raises(ValueError):
        mfs.Heartbeat(cn_id=6, working_dir=tmp_path, subband=3, dec_deg=25.25,
                      spl=True, xpol=True)
    for name in ("2026-12-12T00:00:00_sb03.hdf5", "2026-12-12T00:00:00_sb03_spl.hdf5",
                 "2026-12-12T00:00:00_sb03_xy.hdf5",
                 "2026-12-12T00:10:00_sb03_xy_incomplete.hdf5"):
        (tmp_path / name).write_bytes(b"x")
    st = mfs.XpolState()
    sentinel = tmp_path / "fused"
    hb = mfs.Heartbeat(cn_id=6, working_dir=tmp_path, subband=3, dec_deg=25.25,
                       xpol=True, xpol_state=st, fuse_sentinel=sentinel)
    assert hb._key == "/mon/corr_rt/6/meridian_xpol_ready"
    assert hb._newest_hdf5() == ("2026-12-12T00:00:00_sb03_xy.hdf5", 1)
    prod = mfs.Heartbeat(cn_id=6, working_dir=tmp_path, subband=3, dec_deg=25.25)
    assert prod._newest_hdf5() == ("2026-12-12T00:00:00_sb03.hdf5", 1)
    hb._store = _RecStore()
    hb._publish(ready=True)
    _, p = hb._store.puts[-1]
    assert p["xpol_products"] is None and p["xada_fused"] is False
    st.set_products("XY,YX")
    sentinel.write_text("{}")
    hb._publish(ready=True)
    _, p = hb._store.puts[-1]
    assert p["xpol_products"] == "XY,YX" and p["xada_fused"] is True
    prod._store = _RecStore()
    prod._publish(ready=True)
    assert "xpol_products" not in prod._store.puts[-1][1]


def test_prune_xpol_files_keeps_newest_completed_within_cap(tmp_path):
    import types

    names = ["2026-12-12T00:00:00_sb03_xy.hdf5", "2026-12-12T00:05:00_sb03_xy.hdf5",
             "2026-12-12T00:10:00_sb03_xypar.hdf5", "2026-12-12T00:15:00_sb03_xy.hdf5"]
    for n in names:
        (tmp_path / n).write_bytes(b"x" * 100)
    others = ["2026-12-12T00:20:00_sb03_xy_incomplete.hdf5",
              "2026-12-12T00:00:00_sb03.hdf5", "2026-12-12T00:00:00_sb04_xy.hdf5",
              "fringestopping_table_dec25.2deg_96ant.npz"]
    for n in others:
        (tmp_path / n).write_bytes(b"y" * 1000)
    roomy = lambda _p: types.SimpleNamespace(free=10**12)
    assert mfs.prune_xpol_files(tmp_path, 3, keep_bytes=1000, min_free_bytes=0,
                                disk_usage=roomy) == []
    removed = mfs.prune_xpol_files(tmp_path, 3, keep_bytes=250, min_free_bytes=0,
                                   disk_usage=roomy)
    assert removed == names[:2]
    left = {f.name for f in tmp_path.iterdir()}
    assert left == set(names[2:]) | set(others)
    # low disk: everything completed goes, nothing else is touched
    removed = mfs.prune_xpol_files(tmp_path, 3, keep_bytes=10**9, min_free_bytes=10**13,
                                   disk_usage=roomy)
    assert removed == names[2:]
    assert {f.name for f in tmp_path.iterdir()} == set(others)


def test_heartbeat_runs_prune_before_each_beat(tmp_path):
    calls = []
    hb = mfs.Heartbeat(cn_id=6, working_dir=tmp_path, subband=3, dec_deg=25.25,
                       xpol=True, xpol_state=mfs.XpolState(), interval_s=0.01,
                       prune=lambda: calls.append(1) or 1 / 0)   # failures are logged
    hb._store = _RecStore()
    hb._thread.start()
    import time
    time.sleep(0.1)
    hb._stop.set()
    hb._thread.join(1.0)
    assert len(calls) >= 2 and len(hb._store.puts) >= 2


_XPOL_OK = ("--cn-id 3 --pt-dec-deg 25.25 --xpol --xpol-key cada "
            "--working-dir /home/ubuntu/data/xpol --output-dir /home/ubuntu/data/xpol "
            "--prepare-only")


@pytest.mark.parametrize("extra, swap", [
    ("--spl", None),
    ("", ("--xpol-key cada", "--xpol-key bada")),
    ("", ("--xpol-key cada", "--xpol-key zzzz")),
    ("", ("--xpol-key cada", "--xpol-key cadab")),
    ("", ("/home/ubuntu/data/xpol --output-dir /home/ubuntu/data/xpol",
          "/home/ubuntu/data --output-dir /home/ubuntu/data")),
])
def test_main_xpol_validation_rc2(monkeypatch, extra, swap):
    import shlex

    monkeypatch.setattr(mfs, "_prepare", lambda a: pytest.fail("_prepare called"))
    argv = _XPOL_OK if swap is None else _XPOL_OK.replace(*swap)
    assert mfs.main(shlex.split(f"{argv} {extra}")) == 2


@pytest.mark.parametrize("host, only, prepared", [
    ("lxd110h04", "lxd110h03", False),
    ("lxd110h03", "lxd110h03", True),
    ("lxd110h04", None, True),
])
def test_main_xpol_only_hosts(monkeypatch, host, only, prepared):
    import shlex

    called = []

    def _fake_prepare(args):
        called.append(args)
        return {"subband": 0, "dec_grid": 25.25, "working_dir": args.working_dir,
                "cache_ok": True, "eff_nint": 96, "override_nfreq_int": None,
                "nant": 96, "xpol_state": None}

    monkeypatch.setattr(mfs, "_prepare", _fake_prepare)
    monkeypatch.setattr(mfs.socket, "gethostname", lambda: host)
    argv = _XPOL_OK + (f" --xpol-only-hosts {only}" if only else "")
    assert mfs.main(shlex.split(argv)) == 0
    assert bool(called) is prepared
    if prepared:
        assert called[0].xpol and called[0].xpol_key == "cada"


def test_main_xpol_only_hosts_is_ignored_without_xpol(monkeypatch):
    """It must never take a bada reader away: without --xpol it is a no-op."""
    import shlex

    called = []
    monkeypatch.setattr(mfs, "_prepare", lambda a: called.append(a) or {
        "subband": 0, "dec_grid": 25.25, "working_dir": a.working_dir,
        "cache_ok": True, "eff_nint": 96, "override_nfreq_int": None, "nant": 96})
    monkeypatch.setattr(mfs.socket, "gethostname", lambda: "lxd110h04")
    assert mfs.main(shlex.split(
        "--cn-id 3 --pt-dec-deg 25.25 --xpol-only-hosts lxd110h03 --prepare-only")) == 0
    assert called and not called[0].xpol


# ---- casa38 only: the REAL dsamfs.io.dada_to_uvh5 under the --xpol patches --


def test_dada_to_uvh5_xpol_end_to_end_with_real_dsamfs(tmp_path, monkeypatch):
    """Runs dsamfs's own writer loop (fake ring, fake etcd, fake syslog) with
    the --xpol patches: the final file is <UTC>_sbNN_xy.hdf5 with
    polarization_array [-7, -8], no /cmd/cal is posted, and the data are the
    ring's (averaged) cross-hand blocks."""
    dio = pytest.importorskip("dsamfs.io")
    h5py = pytest.importorskip("h5py")
    import types

    import dsamfs.routines as droutines
    import dsamfs.utils as dutils

    # Restore every dsamfs global the patches replace when the test ends,
    # and never let the real ds / dsl reach etcd or syslog.
    inner = _RecStore()
    monkeypatch.setattr(dio, "ds", types.SimpleNamespace(DsaStore=lambda: inner))
    monkeypatch.setattr(dio, "dsl", types.SimpleNamespace(
        DsaSyslogger=lambda: types.SimpleNamespace(
            subsystem=lambda *a: None, app=lambda *a: None, info=lambda *a: None,
            error=lambda *a: None)))
    monkeypatch.setattr(dio, "initialize_uvh5_file", dio.initialize_uvh5_file)
    monkeypatch.setattr(droutines, "Reader", droutines.Reader)
    monkeypatch.setattr(dutils, "parse_params", lambda param_file=None, nsfrb=False,
                        spl=False: tuple(["p0", "bada"] + [None] * 15 + [3]))

    nbls, nchan_in, npol, nint, nfreq_int = 3, 8, 2, 2, 2
    rng = np.random.default_rng(1)
    pages = [(rng.normal(size=(nbls, nchan_in, npol))
              + 1j * rng.normal(size=(nbls, nchan_in, npol))).astype(np.complex64)
             for _ in range(4)]

    class _Stop(Exception):
        pass

    class _Ring:
        isConnected = True

        def __init__(self, key):
            self.key, self._i = key, 0

        def getHeader(self):
            return {"DSART_XPOL_PRODUCTS": "XY,YX", "UTC_START": "x"}

        def getNextPage(self):
            if self._i >= len(pages):
                raise _Stop()                  # end the legacy loop after file 1
            self._i += 1
            return memoryview(pages[self._i - 1].view(np.uint8).reshape(-1))

        def markCleared(self):
            pass

        def disconnect(self):
            pass

    st = mfs.XpolState()
    mfs.install_xpol_patches(dio, droutines, dutils, _Ring, key_string="cada", state=st)
    res = dutils.parse_params()
    assert res[1] == "cada"
    reader = droutines.Reader(int(f"0x{res[1]}", 16))
    fobs = np.linspace(1.30, 1.50, nchan_in)
    with pytest.raises(_Stop):
        dio.dada_to_uvh5(
            reader, os.fspath(tmp_path), os.fspath(tmp_path), nbls, nchan_in, npol,
            nint, nfreq_int, 1, 1.0, 0.5, [1, 2], "fs.npz", 0.134, ["1-1", "1-2", "2-2"],
            np.zeros((1, nbls, 3)), fobs, 1.0, True, 2.0 / 60.0, res[17],
            np.zeros(2), np.zeros((2, 3)), 2, False, False)
    finals = sorted(p.name for p in tmp_path.glob("*.hdf5")
                    if not p.name.endswith("_incomplete.hdf5"))
    assert len(finals) == 1 and finals[0].endswith("_sb03_xy.hdf5"), finals
    assert not list(tmp_path.glob("*_sb03.hdf5"))
    with h5py.File(tmp_path / finals[0], "r") as f:
        assert list(f["Header/polarization_array"][()]) == [-7, -8]
        assert f["Header/extra_keywords/dsart_xpol_products"][()] == b"XY,YX"
        vis = f["Data/visdata"][()]
    assert vis.shape == (2 * nbls, 1, nchan_in // nfreq_int, npol)
    want = np.stack(pages).reshape(2, nint, nbls, nchan_in // nfreq_int, nfreq_int, npol)
    want = want.mean(axis=(1, 4)).reshape(2 * nbls, nchan_in // nfreq_int, npol)
    np.testing.assert_allclose(vis[:, 0], want, rtol=1e-5, atol=1e-6)
    assert not any(k == "/cmd/cal" for k, _ in inner.puts)
