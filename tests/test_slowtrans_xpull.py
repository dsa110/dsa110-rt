"""dsart.slowtrans.xpull: file selection, landing -> date dirs, rolling sweep."""
import datetime as dt
import os
import subprocess

from dsart.slowtrans import xpull


def test_name_time():
    assert xpull.name_time("2026-12-12T06:01:02_sb03_xy.hdf5") == dt.datetime(2026, 12, 12, 6, 1, 2)
    for bad in ("2026-12-12T06:01:02_sb03_xy_incomplete.hdf5", "2026-12-12T06:01:02_sb03.hdf5", ".x.hdf5.Ab12"):
        assert xpull.name_time(bad) is None


def test_rsync_filter_takes_only_complete_xy_files(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    names = ["2026-12-12T06:00:00_sb00_xy.hdf5", "2026-12-12T06:05:00_sb00_xy_incomplete.hdf5",
             "2026-12-12T06:00:00_sb00.hdf5", "notes.txt"]
    for n in names:
        (src / n).write_text("x")
    cmd = xpull.rsync_cmd("NODE", str(src), str(dst))
    # same filters, local transfer (no ssh)
    i = cmd.index("-e")
    local = cmd[:i] + cmd[i + 2:-2] + [str(src) + "/", str(dst) + "/"]
    subprocess.run(local, check=True)
    assert sorted(os.listdir(dst)) == ["2026-12-12T06:00:00_sb00_xy.hdf5"]
    assert sorted(os.listdir(src)) == sorted(names[1:])          # --remove-source-files only for what was taken


def test_landing_to_date_dirs_and_sweep(tmp_path):
    xd = tmp_path / "xpol"
    land = xd / ".landing" / "10.41.0.224"
    land.mkdir(parents=True)
    (land / "2026-12-11T23:59:00_sb00_xy.hdf5").write_bytes(b"abc")
    (land / "2026-12-12T06:00:00_sb00_xy.hdf5").write_bytes(b"de")
    (land / ".2026-12-12T06:05:00_sb00_xy.hdf5.Xy12ab").write_bytes(b"partial")
    n, b = xpull.file_landed(str(xd / ".landing"), str(xd))
    assert (n, b) == (2, 5)
    assert os.listdir(xd / "2026-12-11") == ["2026-12-11T23:59:00_sb00_xy.hdf5"]
    assert os.listdir(land) == [".2026-12-12T06:05:00_sb00_xy.hdf5.Xy12ab"]
    k = xpull.sweep(str(xd), 4, now=dt.datetime(2026, 12, 12, 5, 0, 0))
    assert k == 1 and not (xd / "2026-12-11").exists() and (xd / "2026-12-12").exists()
