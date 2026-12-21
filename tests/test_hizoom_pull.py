"""HI zoom h23 puller (dsart.hizoom.pull): landing -> date dirs, rolling window, unreachable node, spectrum hook.
rsync is mocked; no network, no /dataz."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from dsart.hizoom import pull  # noqa: E402


def touch(p: Path, size=10):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * size)
    return p


class FakeRemote:
    """rsync stand-in: moves *.h5 (never .h5.part) from a 'remote' dir into landing, like --remove-source-files."""

    def __init__(self, remote: Path, fail_hosts=(), err="ssh: connect to host n10.pro.pvt port 22: No route"):
        self.remote = remote
        self.fail_hosts = set(fail_hosts)
        self.err = err
        self.calls = []

    def __call__(self, host, remote_dir, landing):
        self.calls.append(host)
        if host in self.fail_hosts:
            return 255, self.err
        for p in sorted(self.remote.glob("*.h5")):
            shutil.move(str(p), str(Path(landing) / p.name))
        return 0, ""


def test_rsync_cmd_pulls_closed_files_only():
    cmd = pull.rsync_cmd("n10.pro.pvt", "/home/ubuntu/data/hizoom", Path("/x/.landing"))
    assert "--remove-source-files" in cmd
    assert cmd.index("--include=*.h5") < cmd.index("--exclude=*")
    assert cmd[-2] == "n10.pro.pvt:/home/ubuntu/data/hizoom/" and cmd[-1] == "/x/.landing/"
    assert "--bwlimit=%d" % pull.BWLIMIT_KBPS in cmd
    assert not any(c.startswith("--bwlimit") for c in pull.rsync_cmd("h", "/d", Path("/x"), bwlimit_kbps=0))
    assert pull.file_date("2026-12-21T06:26:09_sb06_hizoom.h5") == "2026-12-21"
    assert pull.file_date("2026-12-21T06:26:09_sb06_hizoom_1.h5") == "2026-12-21"
    assert pull.file_date("2026-12-21T06:26:09_sb06_hizoom.h5.part") is None


def test_cycle_files_by_date_and_makes_spectrum(tmp_path):
    remote = tmp_path / "remote"
    touch(remote / "2026-12-20T23:58:00_sb06_hizoom.h5")
    touch(remote / "2026-12-21T00:03:09_sb06_hizoom.h5")
    touch(remote / "2026-12-21T00:08:18_sb06_hizoom.h5.part")
    seen = []

    def spec(path):
        seen.append(Path(path).name)
        return {"utc": "x", "integration": 23, "n_inputs": 190, "median": [1.0]}

    p = pull.Puller(str(tmp_path / "dest"), rsync=FakeRemote(remote), spectrum_fn=spec, min_free_bytes=0)
    st = p.cycle()
    dest = tmp_path / "dest"
    assert (dest / "2026-12-20" / "2026-12-20T23:58:00_sb06_hizoom.h5").exists()
    assert (dest / "2026-12-21" / "2026-12-21T00:03:09_sb06_hizoom.h5").exists()
    assert (remote / "2026-12-21T00:08:18_sb06_hizoom.h5.part").exists()       # open file left alone
    assert seen == ["2026-12-21T00:03:09_sb06_hizoom.h5"]
    lat = json.loads((dest / "latest_spectrum.json").read_text())
    assert lat["path"].endswith("2026-12-21T00:03:09_sb06_hizoom.h5")
    status = json.loads((dest / "pull_status.json").read_text())
    assert status["n_pulled_total"] == 2 and status["last_rc"] == 0 and st["consecutive_failures"] == 0
    # nothing new: no recomputation
    p.cycle()
    assert seen == ["2026-12-21T00:03:09_sb06_hizoom.h5"]
    assert not list((dest / ".landing").iterdir())


def test_unreachable_node_and_dns_fallback(tmp_path):
    remote = tmp_path / "remote"
    touch(remote / "2026-12-21T01:00:00_sb06_hizoom.h5")
    fr = FakeRemote(remote, fail_hosts={"n10.pro.pvt", "10.41.0.211"})
    p = pull.Puller(str(tmp_path / "dest"), rsync=fr, spectrum_fn=lambda q: {}, min_free_bytes=0)
    st = p.cycle()                                            # no route: no fallback attempt
    assert fr.calls == ["n10.pro.pvt"] and st["last_rc"] == 255 and st["consecutive_failures"] == 1
    st = p.run(once=True)                                     # the loop survives failures too
    assert p.status["consecutive_failures"] == 2
    # DNS record gone: retried on the IP, which works
    fr2 = FakeRemote(remote, fail_hosts={"n10.pro.pvt"},
                     err="ssh: Could not resolve hostname n10.pro.pvt: Name or service not known")
    p.rsync = fr2
    st = p.cycle()
    assert fr2.calls == ["n10.pro.pvt", "10.41.0.211"] and st["last_rc"] == 0 and st["consecutive_failures"] == 0
    assert (tmp_path / "dest" / "2026-12-21" / "2026-12-21T01:00:00_sb06_hizoom.h5").exists()


def test_rolling_window_by_age(tmp_path):
    dest = tmp_path / "dest"
    for d in ("2026-12-12", "2026-12-13", "2026-12-14", "2026-12-20", "2026-12-21"):
        touch(dest / d / ("%sT00:00:00_sb06_hizoom.h5" % d))
    touch(dest / "keepme" / "x.h5")                               # not a date dir: never touched
    now = dt.datetime(2026, 12, 21, 6, 0)
    res = pull.sweep(dest, 7, 0, now=now, free_fn=lambda p: 10 ** 15)
    # day D goes once D + 1 d + 7 d <= now: 12-12 (ends 12-13, +7 = 12-20) and 12-13 (12-21 00:00) go, 12-14 stays
    assert res["dirs_deleted"] == ["2026-12-12", "2026-12-13"]
    assert sorted(x.name for x in dest.iterdir()) == ["2026-12-14", "2026-12-20", "2026-12-21", "keepme"]


def test_rolling_window_by_free_space_keeps_newest(tmp_path):
    dest = tmp_path / "dest"
    names = ["2026-12-21T0%d:00:00_sb06_hizoom.h5" % h for h in range(5)]
    for n in names:
        touch(dest / "2026-12-21" / n, size=100)
    state = {"free": 1000}

    def free_fn(_p):
        return state["free"] + 100 * (5 - len(list((dest / "2026-12-21").glob("*.h5"))))

    res = pull.sweep(dest, 7, 1250, now=dt.datetime(2026, 12, 21, 6), free_fn=free_fn)
    assert res["files_deleted_for_space"] == 3
    assert sorted(p.name for p in (dest / "2026-12-21").glob("*.h5")) == names[3:]
    # impossible floor: everything but the newest goes, never the newest
    res = pull.sweep(dest, 7, 10 ** 15, now=dt.datetime(2026, 12, 21, 6), free_fn=lambda p: 0)
    assert [p.name for p in (dest / "2026-12-21").glob("*.h5")] == names[4:]


def test_spectrum_failure_is_recorded_not_retried(tmp_path):
    remote = tmp_path / "remote"
    touch(remote / "2026-12-21T02:00:00_sb06_hizoom.h5")
    calls = []

    def bad(path):
        calls.append(path)
        raise ValueError("corrupt")

    p = pull.Puller(str(tmp_path / "dest"), rsync=FakeRemote(remote), spectrum_fn=bad, min_free_bytes=0)
    st = p.cycle()
    assert "corrupt" in st["spectrum_error"] and len(calls) == 1
    p.cycle()
    assert len(calls) == 1
    assert not (tmp_path / "dest" / "latest_spectrum.json").exists()


def test_missing_remote_dir_is_benign(tmp_path):
    def rs(host, remote_dir, landing):
        return 23, 'rsync: change_dir "/home/ubuntu/data/hizoom" failed: No such file or directory (2)'
    p = pull.Puller(str(tmp_path / "dest"), rsync=rs, spectrum_fn=lambda q: {}, min_free_bytes=0)
    st = p.cycle()
    assert st["remote_dir_missing"] and st["consecutive_failures"] == 0 and st["last_rc"] == 23
