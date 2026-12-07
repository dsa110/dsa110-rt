"""Save the raw correlator data of a slow-transient candidate (h23, web page 'Save raw data').

The correlator sub-band files in ``h23.corr_dir`` are PRODUCTION data: ``delete_level1_data.py`` (cron 04:00 UTC)
unlinks them once their mtime is more than 3.5 d old. Saving a candidate HARD-LINKS (``os.link``) the 16 sub-band
files of every chunk the candidate spans, plus one contiguous chunk either side, into
``<h23.saved>/<candidate name>/raw/``, so the inode survives the cleanup at zero extra disk cost until then.

Rules (DESIGN.md §Web):
* corr_dir and the saved root must be on the same filesystem (``st_dev`` equal), else refuse (no copies of
  multi-GB files by accident).
* NOTHING in corr_dir is ever written, renamed, chmod'ed, touched or deleted. Note that the hard link shares the
  inode: chmod / utime / open-for-write on a saved raw file would change the production file too, so this module
  never does any of those to ``raw/``.
* Unsave removes only the directory entries inside ``<saved>/<name>/`` (links, copies, manifest); unlinking a hard
  link never touches the corr_dir entry.

Also copied (real copies, small): the candidate's event bundles (``bundles/<key>/``) and the bcal table(s) used
(``cal/<bcal>/``). ``manifest.json`` records every raw file (source, size, mtime, inode, device), the stamps, the
request time and the candidate row. Each save is recorded in the ``save`` table (status done | failed | unsaved).
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shutil
import stat
import threading
from typing import Optional

from . import common
from .common import CHUNK_S, UTC

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_+\-.]{0,99}$")
_LOCK = threading.Lock()
NEIGHBOUR_MAX_GAP_S = 1.6 * CHUNK_S      # a neighbour chunk further than this is not contiguous: not saved
MATCH_TOL_S = 60.0                       # candidate stamp <-> correlator file-group key


class SaveError(RuntimeError):
    pass


def _now() -> _dt.datetime:
    return _dt.datetime.now(UTC)


def _iso(t: _dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S")


def _dev(path: str) -> int:
    """st_dev of a path (separate function so tests can simulate a cross-filesystem layout)."""
    return os.stat(path).st_dev


def safe_name(name: str) -> bool:
    return bool(name) and bool(_SAFE_NAME.match(name)) and ".." not in name


def under(path: str, root: str) -> bool:
    """True when realpath(path) is root or inside it (symlinks resolved)."""
    rp, rr = os.path.realpath(path), os.path.realpath(root)
    return rp == rr or rp.startswith(rr.rstrip(os.sep) + os.sep)


# ----------------------------------------------------------------------------------------------- corr_dir index
class CorrIndex:
    """Correlator files with stamps in [t_lo, t_hi], grouped into chunks (common.group_chunks). One directory scan
    (scandir, ~15k entries) per index; build one per request and reuse it for every card."""

    def __init__(self, corr_dir: str, t_lo: _dt.datetime, t_hi: _dt.datetime):
        self.corr_dir = corr_dir
        lo, hi = _iso(t_lo), _iso(t_hi)
        files = []
        try:
            with os.scandir(corr_dir) as it:
                for de in it:
                    n = de.name
                    if n.endswith(".hdf5") and lo <= n[:19] <= hi:
                        files.append(de.path)
        except OSError:
            pass
        self.chunks = common.group_chunks(files)          # {stamp: {sb: path}}
        self.keys = sorted(self.chunks)
        self._stat: dict = {}

    @classmethod
    def for_candidates(cls, corr_dir: str, cands: list) -> Optional["CorrIndex"]:
        ts = [common.parse_utc(s) for c in cands for s in cand_stamps(c)]
        if not ts:
            return None
        pad = _dt.timedelta(seconds=3 * CHUNK_S + 120)
        return cls(corr_dir, min(ts) - pad, max(ts) + pad)

    def match(self, stamp: str) -> Optional[str]:
        """Group key of the correlator chunk for a DB chunk stamp (nearest within MATCH_TOL_S), or None."""
        if stamp in self.chunks:
            return stamp
        t = common.parse_utc(stamp)
        best, bd = None, MATCH_TOL_S
        for k in self.keys:
            d = abs((common.parse_utc(k) - t).total_seconds())
            if d <= bd:
                best, bd = k, d
        return best

    def neighbour(self, key: str, step: int) -> Optional[str]:
        i = self.keys.index(key) + step
        if not 0 <= i < len(self.keys):
            return None
        k = self.keys[i]
        gap = abs((common.parse_utc(k) - common.parse_utc(key)).total_seconds())
        return k if gap <= NEIGHBOUR_MAX_GAP_S else None

    def stat(self, path: str) -> Optional[os.stat_result]:
        if path not in self._stat:
            try:
                self._stat[path] = os.lstat(path)
            except OSError:
                self._stat[path] = None
        return self._stat[path]


def cand_stamps(cand: dict) -> list:
    try:
        return sorted(json.loads(cand.get("stamps") or "[]"))
    except (TypeError, ValueError):
        return []


def plan(cand: dict, idx: Optional[CorrIndex]) -> dict:
    """Which correlator files a save of this candidate would link, and when they get deleted.

    Returns dict(stamps, matched {stamp: key|None}, before, after, files [(key, sb, path, stat)], n_chunks,
    bytes, missing_stamps, gone, deadline (aware datetime | None))."""
    stamps = cand_stamps(cand)
    out = dict(stamps=stamps, matched={}, before=None, after=None, files=[], n_chunks=0, bytes=0,
               missing_stamps=[], gone=True, deadline=None)
    if idx is None:
        out["missing_stamps"] = stamps
        return out
    keys = []
    for s in stamps:
        k = idx.match(s)
        out["matched"][s] = k
        if k is None:
            out["missing_stamps"].append(s)
        elif k not in keys:
            keys.append(k)
    keys.sort()
    if keys:
        out["before"] = idx.neighbour(keys[0], -1)
        out["after"] = idx.neighbour(keys[-1], +1)
    span = set(keys)
    all_keys = sorted(span | {k for k in (out["before"], out["after"]) if k})
    mt_min = None
    for k in all_keys:
        for sb, p in sorted(idx.chunks[k].items()):
            st = idx.stat(p)
            if st is None or not stat.S_ISREG(st.st_mode):
                continue
            out["files"].append((k, sb, p, st))
            out["bytes"] += st.st_size
            if k in span:
                mt_min = st.st_mtime if mt_min is None else min(mt_min, st.st_mtime)
    out["n_chunks"] = len({f[0] for f in out["files"]})
    if mt_min is not None:
        out["gone"] = False
        # earliest file of the candidate's own chunks decides (each file is deleted at the first 04:00 UTC run
        # after its own mtime + 3.5 d): min over files of deletion_time(mtime) = deletion_time(min mtime)
        out["deadline"] = common.deletion_time(keys[0], mtime=mt_min)
    return out


def deadline_view(p: dict, now: Optional[_dt.datetime] = None) -> dict:
    """Display fields for a card: deadline text, time left, whether the Save button is enabled."""
    now = now or _now()
    d = p.get("deadline")
    if p.get("gone") or d is None:
        return dict(can_save=False, expired=True, deadline=None, left="", reason="raw data deleted")
    left = (d - now).total_seconds()
    if left <= 0:
        return dict(can_save=False, expired=True, deadline=d.strftime("%Y-%m-%d %H:%M UTC"), left="",
                    reason="raw data deleted")
    days, rem = divmod(int(left), 86400)
    hrs, rem = divmod(rem, 3600)
    mins = rem // 60
    txt = f"{days} d {hrs} h" if days else (f"{hrs} h {mins} min" if hrs else f"{mins} min")
    return dict(can_save=True, expired=False, deadline=d.strftime("%Y-%m-%d %H:%M UTC"), left=txt,
                urgent=left < 12 * 3600, reason="")


# ----------------------------------------------------------------------------------------------- save table
def save_row(con, cand_id: int) -> Optional[dict]:
    """The candidate's current save (status 'done'), newest first, or None."""
    r = con.execute("SELECT * FROM save WHERE cand_id=? AND status='done' ORDER BY id DESC LIMIT 1",
                    (cand_id,)).fetchone()
    return dict(r) if r is not None else None


def saved_total(con) -> dict:
    r = con.execute("SELECT COUNT(*), COALESCE(SUM(bytes), 0) FROM save WHERE status='done'").fetchone()
    return dict(n=int(r[0]), bytes=int(r[1]))


def _record(con, **kw) -> int:
    cols = list(kw)
    with con:
        cur = con.execute(f"INSERT INTO save({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
                          [kw[c] for c in cols])
    return cur.lastrowid


# ----------------------------------------------------------------------------------------------- save / unsave
def _copytree(src: str, dst: str) -> int:
    shutil.copytree(src, dst, dirs_exist_ok=True)
    n = 0
    for dp, _dn, fn in os.walk(dst):
        for f in fn:
            try:
                n += os.lstat(os.path.join(dp, f)).st_size
            except OSError:
                pass
    return n


def save_candidate(cfg: dict, con, cand: dict, remote: str = "", now: Optional[_dt.datetime] = None) -> dict:
    """Hard-link the candidate's raw chunks (+1 either side), copy bundles + bcal, write manifest, record.

    Returns dict(ok, target_dir, n_files, bytes, missing_stamps, error). Never modifies corr_dir."""
    with _LOCK:
        try:
            return _save(cfg, con, cand, remote, now or _now())
        except SaveError as e:
            _record(con, cand_id=cand["id"], name=cand["name"], requested_utc=_iso(now or _now()), status="failed",
                    stamps=json.dumps(cand_stamps(cand)), n_files=0, bytes=0, target_dir=None, error=str(e))
            return dict(ok=False, error=str(e))


def _save(cfg: dict, con, cand: dict, remote: str, now: _dt.datetime) -> dict:
    h = cfg["h23"]
    corr_dir, saved_root = h["corr_dir"], h["saved"]
    name = cand["name"]
    if not safe_name(name):
        raise SaveError(f"unsafe candidate name {name!r}")
    if not os.path.isdir(corr_dir):
        raise SaveError(f"corr_dir {corr_dir} not found")
    os.makedirs(saved_root, exist_ok=True)
    if _dev(corr_dir) != _dev(saved_root):
        raise SaveError(f"{saved_root} is not on the same filesystem as {corr_dir} (st_dev differs): "
                        "refusing (hard links impossible, no multi-GB copies)")
    if under(saved_root, corr_dir) or under(corr_dir, saved_root):
        raise SaveError("saved root and corr_dir overlap: refusing")
    prev = save_row(con, cand["id"])
    # a re-save (candidate grew) adds into the directory of the existing save
    target = prev["target_dir"] if prev and prev.get("target_dir") else os.path.join(saved_root, name)
    if os.path.dirname(os.path.realpath(target)) != os.path.realpath(saved_root):
        raise SaveError(f"target {target} is not directly inside {saved_root}")

    idx = CorrIndex.for_candidates(corr_dir, [cand])
    p = plan(cand, idx)
    dv = deadline_view(p, now)
    if not p["files"] or not dv["can_save"]:
        raise SaveError("raw data already deleted (past the 04:00 UTC cleanup deadline)" if p["deadline"]
                        else "no raw correlator files found for this candidate (already deleted?)")

    raw = os.path.join(target, "raw")
    os.makedirs(raw, exist_ok=True)
    linked, missing, errors = [], [], []
    for key, sb, src, st0 in p["files"]:
        dst = os.path.join(raw, os.path.basename(src))
        try:
            if os.path.lexists(dst):
                if not os.path.samefile(src, dst):
                    errors.append(f"{os.path.basename(dst)} exists in {raw} but is not a link to {src}")
                    continue
            else:
                os.link(src, dst, follow_symlinks=False)
        except FileNotFoundError:
            missing.append(src)                     # deleted between the scan and the link
            continue
        s_src, s_dst = os.stat(src, follow_symlinks=False), os.stat(dst, follow_symlinks=False)
        if (s_src.st_ino, s_src.st_dev) != (s_dst.st_ino, s_dst.st_dev):
            errors.append(f"{dst}: inode/device differ from {src} after linking")
            continue
        role = "before" if key == p["before"] else ("after" if key == p["after"] else "candidate")
        linked.append(dict(name=os.path.basename(src), src=src, dst=dst, chunk=key, sb=sb, role=role,
                           size=s_dst.st_size, mtime=s_dst.st_mtime,
                           mtime_utc=_dt.datetime.fromtimestamp(s_dst.st_mtime, UTC).strftime("%Y-%m-%dT%H:%M:%S"),
                           inode=s_dst.st_ino, dev=s_dst.st_dev, nlink=s_dst.st_nlink))
    if not linked:
        raise SaveError("no file could be linked: " + "; ".join(errors or missing)[:500])

    # bundles (copies) and the bcal table(s) used
    copied, copy_bytes = [], 0
    products = h.get("products")
    evs = [dict(r) for r in con.execute("SELECT event_id, stamp, bundle_dir FROM event WHERE cand_id=?", (cand["id"],))]
    for bd in sorted({e["bundle_dir"] for e in evs if e["bundle_dir"]}):
        if products and os.path.isdir(bd) and under(bd, products):
            dst = os.path.join(target, "bundles", os.path.basename(bd.rstrip("/")))
            try:
                copy_bytes += _copytree(bd, dst)
                copied.append(dict(kind="bundle", src=bd, dst=dst))
            except OSError as e:
                errors.append(f"bundle {bd}: {e}")
    bcals = set()
    for s in p["stamps"]:
        r = con.execute("SELECT bcal FROM chunk WHERE stamp=?", (s,)).fetchone()
        if r is not None and r[0]:
            bcals.add(r[0])
    for b in sorted(bcals):
        src = os.path.join(h.get("cal_dir", ""), b)
        if not safe_name(b) or not os.path.isdir(src):
            errors.append(f"bcal {b!r} not found under {h.get('cal_dir')}")
            continue
        dst = os.path.join(target, "cal", b)
        try:
            copy_bytes += _copytree(src, dst)
            copied.append(dict(kind="bcal", src=src, dst=dst))
        except OSError as e:
            errors.append(f"bcal {b}: {e}")

    raw_bytes = sum(f["size"] for f in linked)
    manifest = dict(
        candidate=dict(cand), name=name, requested_utc=_iso(now), remote=remote,
        stamps=p["stamps"], chunks=sorted({f["chunk"] for f in linked}), chunk_before=p["before"],
        chunk_after=p["after"], missing_stamps=p["missing_stamps"],
        deletion_deadline_utc=p["deadline"].strftime("%Y-%m-%dT%H:%M:%S") if p["deadline"] else None,
        corr_dir=corr_dir, files=linked, files_missing=missing, copies=copied, errors=errors,
        raw_bytes=raw_bytes, copy_bytes=copy_bytes, config_hash=cfg.get("_hash"),
        note="raw/ entries are HARD LINKS to the correlator files (same inode): never chmod/touch/write them.",
    )
    tmp = os.path.join(target, ".manifest.json.tmp")
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=1, default=str)
    os.replace(tmp, os.path.join(target, "manifest.json"))

    total = raw_bytes + copy_bytes
    err = "; ".join(errors + [f"missing {m}" for m in missing])[:2000] or None
    if prev:
        with con:
            con.execute("UPDATE save SET requested_utc=?, stamps=?, n_files=?, bytes=?, error=? WHERE id=?",
                        (_iso(now), json.dumps(p["stamps"]), len(linked), total, err, prev["id"]))
    else:
        _record(con, cand_id=cand["id"], name=name, requested_utc=_iso(now), status="done",
                stamps=json.dumps(p["stamps"]), n_files=len(linked), bytes=total, target_dir=target, error=err)
    return dict(ok=True, target_dir=target, n_files=len(linked), bytes=total, raw_bytes=raw_bytes,
                missing_stamps=p["missing_stamps"], errors=errors, files_missing=missing)


def _remove_tree(target: str) -> tuple[int, int]:
    """Delete the directory entries under target (never following symlinks), then target itself."""
    n = b = 0
    for dp, dns, fns in os.walk(target, topdown=False, followlinks=False):
        for f in fns:
            p = os.path.join(dp, f)
            try:
                b += os.lstat(p).st_size
            except OSError:
                pass
            os.unlink(p)
            n += 1
        for d in dns:
            p = os.path.join(dp, d)
            if os.path.islink(p):
                os.unlink(p)
            else:
                os.rmdir(p)
    os.rmdir(target)
    return n, b


def unsave_candidate(cfg: dict, con, cand_id: int, remote: str = "", now: Optional[_dt.datetime] = None) -> dict:
    """Remove the candidate's saved directory (links + copies + manifest only) and mark the save 'unsaved'."""
    h = cfg["h23"]
    saved_root, corr_dir = os.path.realpath(h["saved"]), os.path.realpath(h["corr_dir"])
    now = now or _now()
    with _LOCK:
        rows = [dict(r) for r in con.execute("SELECT * FROM save WHERE cand_id=? AND status='done'", (cand_id,))]
        if not rows:
            return dict(ok=False, error="candidate is not saved")
        n = b = 0
        for r in rows:
            t = r["target_dir"]
            if t and os.path.lexists(t):
                if os.path.islink(t):
                    return dict(ok=False, error=f"{t} is a symlink: refusing")
                rt = os.path.realpath(t)
                if os.path.dirname(rt) != saved_root or under(rt, corr_dir) or under(corr_dir, rt):
                    return dict(ok=False, error=f"{t} is not a saved-candidate directory: refusing")
                dn, db_ = _remove_tree(rt)
                n += dn
                b += db_
            with con:
                con.execute("UPDATE save SET status='unsaved', unsaved_utc=? WHERE id=?", (_iso(now), r["id"]))
        return dict(ok=True, n_removed=n, bytes=b)
