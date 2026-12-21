"""HI zoom writer (dsart.services.hizoom_writer) + spectrum (dsart.hizoom.spectrum) + the fake spool generator."""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from dsart.hizoom import constants as C  # noqa: E402
from dsart.services import hizoom_writer as hw  # noqa: E402

NANT_SMALL = 4
NBLS_SMALL = NANT_SMALL * (NANT_SMALL + 1) // 2
MJD0 = 61395.25


def _env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[k] = "2"
    return env


def put(spool: Path, seq: int, block_first: int, *, run_file="run_a.npz", mjd_start=MJD0, nbls=NBLS_SMALL,
        payload=True, extra=None, raw=None):
    spool.mkdir(parents=True, exist_ok=True)
    stem = "int_%09d" % seq
    if payload:
        data = np.full((nbls, C.NFINE, 2, 2), seq % 1000, np.float16)
        np.save(spool / (stem + ".npy"), data)
    meta = {"seq": seq, "utc_start": "2026-12-21T06:00:00.000000", "mjd_start": mjd_start, "armed_mjd": mjd_start,
            "time_source": "test", "fada_header_utc_start": "2015-08-07-17:07:28", "fada_header": {"A": "1"},
            "block_first": block_first, "n_blocks": 96, "n_spectra": 96 * 128, "tsamp_block_s": C.TSAMP_BLOCK_S,
            "cn": 10, "chgroup": 6, "chan_lo": 248, "nchan": 32, "m": 32, "fine_order": C.FINE_ORDER,
            "units": C.UNITS, "quant_floor_auto": C.QUANT_FLOOR_AUTO, "dec_deg": 71.6, "dec_grid_deg": 71.5,
            "fstable": "", "run_file": str(spool / run_file) if run_file else None, "fringestop": "none",
            "producer_git": "test"}
    meta.update(extra or {})
    (spool / (stem + ".json")).write_text(raw if raw is not None else json.dumps(meta))
    return meta


def put_run(spool: Path, name="run_a.npz", nant=NANT_SMALL):
    spool.mkdir(parents=True, exist_ok=True)
    b, a = C.baseline_antennas(nant)
    nbls = b.size
    np.savez(spool / name, bw_mid_m=np.arange(nbls, dtype=np.float64), antenna_order=np.arange(nant) + 101,
             a_idx=a, b_idx=b)


def writer(tmp_path, **kw):
    kw.setdefault("etcd_time", None)
    kw.setdefault("keep_bytes", 10 * 2 ** 30)
    kw.setdefault("min_free_bytes", 0)
    return hw.HizoomWriter(str(tmp_path / "spool"), str(tmp_path / "data"), **kw)


def h5s(tmp_path, pat="*.h5"):
    return sorted((tmp_path / "data").glob(pat))


def seqs_of(paths):
    out = []
    for p in paths:
        with h5py.File(p, "r") as f:
            out.append(f["seq"][:].tolist())
    return out


def test_files_shapes_attrs_order_and_time(tmp_path):
    spool = tmp_path / "spool"
    put_run(spool)
    seqs = [139530311, 139530312, 139530314, 139530315, 139530316]     # gap at ...313
    bfs = [0, 96, 288, 384, 480]
    for s, bf in zip(seqs[::-1], bfs[::-1]):                           # written out of order: must sort by seq
        put(spool, s, bf)
    w = writer(tmp_path, nint_per_file=3)
    w.step()
    w.close_current("test")
    files = h5s(tmp_path)
    assert len(files) == 2 and not h5s(tmp_path, "*.part")
    assert not list(spool.glob("int_*"))                                # spool pairs released
    with h5py.File(files[0], "r") as f:
        assert f["vis"].shape == (3, NBLS_SMALL, 1024, 2, 2) and f["vis"].dtype == np.float16
        assert list(f["seq"][:]) == seqs[:3]
        assert f["vis"][1, 0, 0, 0, 0] == seqs[1] % 1000
        fr = f["freq_hz"][:]
        assert np.array_equal(fr, C.fine_freq_hz()) and np.all(np.diff(fr) < 0)
        exp = MJD0 + (np.array(bfs[:3]) + 48) * C.TSAMP_BLOCK_S / 86400.0
        assert np.allclose(f["time_mjd"][:], exp, rtol=0, atol=1e-11)
        assert list(f["n_spectra"][:]) == [12288] * 3
        assert np.array_equal(f["ant1"][:], C.baseline_antennas(NANT_SMALL)[0])
        assert np.array_equal(f["ant2"][:], C.baseline_antennas(NANT_SMALL)[1])
        assert np.array_equal(f["bw_mid_m"][:], np.arange(NBLS_SMALL))
        assert list(f["antenna_order"][:]) == [101, 102, 103, 104]
        at = f.attrs
        assert at["nint"] == 3 and bool(at["complete"])
        assert at["chgroup"] == 6 and at["fine_order"] == "descending_sky_freq"
        assert json.loads(at["fada_header"]) == {"A": "1"}
        assert "bw_mid_m" in at["doc"] and "descending" in at["doc"].lower()
        mj = f["marker_json"][2]
        assert json.loads(mj.decode() if isinstance(mj, bytes) else mj)["seq"] == seqs[2]
    # file named by the UTC of its first integration's start
    t0 = hw.mjd_to_datetime(MJD0).strftime("%Y-%m-%dT%H:%M:%S")
    assert files[0].name == "%s_sb06_hizoom.h5" % t0


def test_run_change_starts_new_file(tmp_path):
    spool = tmp_path / "spool"
    put_run(spool, "run_a.npz")
    put_run(spool, "run_b.npz")
    put(spool, 100, 0, run_file="run_a.npz")
    put(spool, 101, 96, run_file="run_a.npz")
    put(spool, 105, 0, run_file="run_b.npz", mjd_start=MJD0 + 0.01)
    put(spool, 106, 96, run_file="run_b.npz", mjd_start=MJD0 + 0.01)
    w = writer(tmp_path)
    w.step()
    w.close_current("test")
    assert seqs_of(h5s(tmp_path)) == [[100, 101], [105, 106]]


def test_utc_start_change_alone_starts_new_file(tmp_path):
    spool = tmp_path / "spool"
    put_run(spool)
    put(spool, 110, 0)
    put(spool, 111, 0, extra={"utc_start": "2026-12-21T07:00:00.000000"})
    w = writer(tmp_path)
    w.step()
    w.close_current("test")
    assert seqs_of(h5s(tmp_path)) == [[110], [111]]


def test_bad_markers_are_moved_aside_and_counted(tmp_path):
    spool = tmp_path / "spool"
    put_run(spool)
    put(spool, 200, 0)
    put(spool, 201, 96, raw="{not json")                               # malformed
    put(spool, 202, 192, payload=False)                                 # npy missing
    np.save(spool / "int_000000203.npy", np.zeros((NBLS_SMALL, 512, 2, 2), np.float16))
    put(spool, 203, 288, payload=False)                                 # wrong shape
    put(spool, 204, 384)
    w = writer(tmp_path)
    w.step()
    w.close_current("test")
    assert w.stats["bad_json"] == 1 and w.stats["missing_npy"] == 1 and w.stats["bad_npy"] == 1
    assert w.stats["integrations"] == 2
    assert sorted(p.name.split(".json")[0] for p in (spool / "bad").iterdir()) == \
        ["int_000000201", "int_000000202", "int_000000203"]
    assert not list(spool.glob("int_*"))
    assert seqs_of(h5s(tmp_path)) == [[200, 204]]


def test_missing_run_file_still_writes(tmp_path):
    spool = tmp_path / "spool"
    put(spool, 300, 0, run_file="run_gone.npz")
    w = writer(tmp_path)
    w.step()
    w.close_current("test")
    (f,) = h5s(tmp_path)
    with h5py.File(f, "r") as h:
        assert np.all(np.isnan(h["bw_mid_m"][:]))
        assert np.array_equal(h["ant1"][:], C.baseline_antennas(NANT_SMALL)[0])
        assert not bool(h.attrs["run_file_loaded"])


def test_restart_recovers_part_and_starts_new_file(tmp_path):
    spool = tmp_path / "spool"
    put_run(spool)
    put(spool, 400, 0)
    put(spool, 401, 96)
    w = writer(tmp_path)
    w.step()
    w.cur.f.close()                                                     # "killed": .part left behind
    w.cur = None
    assert len(h5s(tmp_path, "*.h5.part")) == 1
    put(spool, 402, 192)
    w2 = writer(tmp_path)
    w2.recover_parts()
    assert w2.stats["recovered_parts"] == 1 and not h5s(tmp_path, "*.part")
    w2.step()
    w2.close_current("test")
    assert seqs_of(h5s(tmp_path)) == [[400, 401], [402]]


def test_disk_full_drops_and_evicts(tmp_path):
    spool = tmp_path / "spool"
    put_run(spool)
    put(spool, 500, 0)
    w = writer(tmp_path, min_free_bytes=10 ** 18)                       # never enough room
    w.step()
    assert w.stats["dropped_disk"] == 1 and w.stats["integrations"] == 0
    assert not list(spool.glob("int_*")) and not h5s(tmp_path) and not h5s(tmp_path, "*.part")
    # eviction: two closed files, then a tiny keep cap -> both older files go before the next write
    put_run(spool, "run_b.npz")
    put(spool, 501, 0)
    put(spool, 502, 96, run_file="run_b.npz")
    w2 = writer(tmp_path)
    w2.step()
    w2.close_current("test")
    assert len(h5s(tmp_path)) == 2
    w3 = writer(tmp_path, keep_bytes=1)
    put(spool, 503, 192, run_file="run_b.npz")
    w3.step()
    w3.close_current("test")
    assert w3.stats["evicted_files"] == 2 and seqs_of(h5s(tmp_path)) == [[503]]


def test_time_anchor_fallbacks(tmp_path):
    spool = tmp_path / "spool"
    put_run(spool)
    put(spool, 600, 960, extra={"mjd_start": None})
    w = writer(tmp_path, etcd_time=lambda: MJD0 - 1.0)
    w.step()
    w.close_current("test")
    (f,) = h5s(tmp_path)
    with h5py.File(f, "r") as h:
        assert h["time_mjd"][0] == pytest.approx(MJD0 - 1.0 + (960 + 48) * C.TSAMP_BLOCK_S / 86400, abs=1e-11)
        assert "etcd" in h.attrs["time_source_writer"]
    f.unlink()
    # no etcd: the marker mtime is taken as the integration end
    put(spool, 601, 960, extra={"mjd_start": None}, run_file="run_c.npz")
    mt = time.time()
    os.utime(spool / "int_000000601.json", (mt, mt))
    w = writer(tmp_path, etcd_time=lambda: None)
    w.step()
    w.close_current("test")
    (f,) = h5s(tmp_path)
    with h5py.File(f, "r") as h:
        end = h["time_mjd"][0] + 48 * C.TSAMP_BLOCK_S / 86400
        assert (end - (mt / 86400 + 40587.0)) * 86400 == pytest.approx(0.0, abs=0.01)
        assert "mtime" in h.attrs["time_source_writer"]


def test_idle_close(tmp_path):
    spool = tmp_path / "spool"
    put_run(spool)
    put(spool, 650, 0)
    w = writer(tmp_path, idle_close_s=0.0)
    w.step()                                     # writes it
    assert w.cur is not None
    time.sleep(0.05)
    w.step()                                     # nothing pending + idle -> closed
    assert w.cur is None and len(h5s(tmp_path)) == 1


def test_cli_exits_zero_off_n10(tmp_path):
    t = time.monotonic()
    p = subprocess.run([sys.executable, "-m", "dsart.services.hizoom_writer", "--chgroup", "3", "--spool-dir",
                        str(tmp_path / "s"), "--data-dir", str(tmp_path / "d")], env=_env(), capture_output=True,
                       text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    assert "exiting 0" in p.stdout
    assert not (tmp_path / "d").exists()
    assert time.monotonic() - t < 60


def test_cli_sigterm_closes_the_file(tmp_path):
    spool = tmp_path / "spool"
    put_run(spool)
    put(spool, 700, 0)
    put(spool, 701, 96)
    proc = subprocess.Popen([sys.executable, "-m", "dsart.services.hizoom_writer", "--chgroup", "6", "--spool-dir",
                             str(spool), "--data-dir", str(tmp_path / "data"), "--no-etcd", "--min-free-gb", "0",
                             "--poll-s", "0.1"], env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True)
    try:
        deadline = time.monotonic() + 90
        while list(spool.glob("int_*")) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not list(spool.glob("int_*")), "writer did not consume the spool"
        assert len(h5s(tmp_path, "*.h5.part")) == 1
        proc.send_signal(signal.SIGTERM)
        out, _ = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0, out
    (f,) = h5s(tmp_path)
    with h5py.File(f, "r") as h:
        assert h["seq"][:].tolist() == [700, 701]
        assert "SIGTERM" in h.attrs["close_reason"]


# ---------------------------------------------------------------------------
# end to end: fake spool (full size, PFB model, HI line) -> writer -> spectrum
# ---------------------------------------------------------------------------

def _load_tool(name):
    spec = importlib.util.spec_from_file_location(name, _REPO / "tools" / "ops" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    pytest.importorskip("astropy")
    root = tmp_path_factory.mktemp("hizoom_e2e")
    fake = _load_tool("hizoom_fake_spool")
    v_line = -12.3
    assert fake.main(["--spool-dir", str(root / "spool"), "--n-int", "3", "--mjd-start", "61395.25",
                      "--dec-deg", "71.6", "--line-v-lsrk-kms", str(v_line), "--line-amp", "0.5",
                      "--line-fwhm-kms", "15", "--dead", "5X,17Y,40X"]) == 0
    w = hw.HizoomWriter(str(root / "spool"), str(root / "data"), etcd_time=None, min_free_bytes=0)
    w.step()
    w.close_current("test")
    (f,) = sorted((root / "data").glob("*.h5"))
    from dsart.hizoom import pfb
    K = pfb.correction_matrix(cache_dir=root / "kcache")
    return {"file": f, "K": K, "v_line": v_line}


def test_e2e_file_from_fake_spool(e2e):
    with h5py.File(e2e["file"], "r") as f:
        assert f["vis"].shape == (3, C.NBLS, C.NFINE, 2, 2)
        assert bool(f.attrs["fake"]) and f.attrs["fringestop"] == "none"
        assert f.attrs["utc_start"].startswith("2026-12-21T06:00:00")
        assert np.allclose(f["time_mjd"][:], 61395.25 + (np.arange(3) * 96 + 48) * C.TSAMP_BLOCK_S / 86400,
                           rtol=0, atol=1e-11)


def test_e2e_spectrum_recovers_the_line(e2e, tmp_path):
    from dsart.hizoom import spectrum as sp
    s = sp.compute_spectrum(e2e["file"], K=e2e["K"])
    assert s["integration"] == 2 and s["n_inputs_total"] == 192
    assert s["n_inputs"] == 189 and sorted(s["dropped_inputs"]) == ["18Y", "41X", "6X"]  # antenna_order = idx+1
    assert s["units"] == "ratio to baseline (1 = no line)"
    med = np.array(s["median"])
    v = np.array(s["v_lsrk_kms"])
    assert np.all(np.diff(v) > 0) and len(med) == 1024
    # flat continuum after floor subtraction + K + edge normalisation (scalloping removed)
    away = np.abs(v - e2e["v_line"]) > 60
    assert np.abs(med[away] - 1.0).max() < 0.02
    line = np.abs(v - e2e["v_line"]) < 30
    exc = med[line] - 1.0
    centroid = float((exc * v[line]).sum() / exc.sum())
    assert centroid == pytest.approx(e2e["v_line"], abs=0.3)
    assert med.max() == pytest.approx(1.5, abs=0.03)
    assert np.all(np.array(s["p10"]) <= med + 1e-9) and np.all(np.array(s["p90"]) >= med - 1e-9)
    assert s["v_corr_kms"] is not None and -40 < s["v_corr_kms"] < 40
    assert -90 <= s["glat"] <= 90 and 0 <= s["glon"] < 360
    out = tmp_path / "latest_spectrum.json"
    sp.write_json_atomic(s, out)
    back = json.loads(out.read_text())
    for k in ("median", "p10", "p25", "p75", "p90", "v_topo_kms", "v_lsrk_kms", "utc", "mjd", "dec_deg", "glon",
              "glat", "n_inputs", "file", "units"):
        assert k in back
    assert all(len(back[k]) == 1024 for k in ("median", "p10", "p25", "p75", "p90", "v_topo_kms", "v_lsrk_kms"))
