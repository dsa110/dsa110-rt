#!/bin/bash
# rebuild_c_ext.sh -- rebuild the transport C extensions of a node checkout in
# place, only when their C sources (or setup.py) changed since the .so was built.
#
#   tools/ops/rebuild_c_ext.sh [--check] [--force] [--python PY] [--repo DIR]
#
# Covers the three setup.py extensions next to src/dsart/transport/:
#   _recv_ring   <- recv_ring.c recv_ring.h
#   _recv_epoll  <- recv_epoll.c recv_ring.c recv_ring.h   (links its own copy)
#   _send_mmsg   <- send_mmsg.c
# The capture binary (dsart_capture_manythread) is NOT built here
# (DSART_SKIP_CAPTURE_BINARY=1); it has its own Makefile.
#
# Why: update_dsart (git pull on every node) used to leave the .so files at
# whatever was last built, so a recv_ring.c change silently ran old C until
# someone rebuilt by hand. This is the post-pull hook it calls.
#
# How:
#   * stale = the .so for THIS interpreter's EXT_SUFFIX is missing, or the
#     sha256 of its sources + setup.py differs from the stamp written when
#     this script last installed it (build/c_ext_stamps/, git-ignored). A
#     content stamp, not mtimes: an rsync -a or cp -p of sources keeps their
#     old mtimes and a .so built from other sources would look current. A
#     .so this script never built has no stamp, so the first run on a
#     checkout rebuilds all three once (a few seconds); after that only a
#     pull that changes recv_ring.c rebuilds _recv_ring and _recv_epoll;
#   * `python setup.py build_ext -b TMP -t TMP` -- setup.py's own flags,
#     never the live tree's build/ -- into a temp dir on the SAME filesystem;
#   * each stale .so is installed with one rename(2): a process that already
#     mapped the old file keeps its (now unlinked) inode, a process that
#     starts later loads the new one. Nothing is restarted. Up-to-date .so
#     files are left untouched.
#   * a lock serialises concurrent runs on one checkout.
#
# --check   report only; exit 3 when something would be rebuilt.
# --force   rebuild and install all three regardless of stamps.
# --python  interpreter that owns the .so ABI (default: $DSART_PYTHON, else
#           /home/ubuntu/miniforge3/envs/dsa110-rt/bin/python, else python3).
#
# Exit: 0 up to date / rebuilt, 1 build or install failed, 2 usage, 3 stale
# (--check). The LAST stdout line is a one-line summary starting
# "rebuild_c_ext:" (fleet_update parses it).
#
# Do NOT `set -u` (see CLAUDE.md conda gotcha; harmless here but keep the
# house style).
set -eo pipefail

usage() { sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'; }

CHECK=0
FORCE=0
PY="${DSART_PYTHON:-}"
REPO=""
while [ $# -gt 0 ]; do
    case "$1" in
        --check) CHECK=1 ;;
        --force) FORCE=1 ;;
        --python) shift; PY="$1" ;;
        --repo) shift; REPO="$1" ;;
        -h|--help) usage; exit 0 ;;
        *) echo "rebuild_c_ext: unknown argument '$1'" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

if [ -z "$REPO" ]; then
    REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
if [ -z "$PY" ]; then
    if [ -x /home/ubuntu/miniforge3/envs/dsa110-rt/bin/python ]; then
        PY=/home/ubuntu/miniforge3/envs/dsa110-rt/bin/python
    else
        PY="$(command -v python3 || true)"
    fi
fi
if [ ! -f "$REPO/setup.py" ] || [ ! -d "$REPO/src/dsart/transport" ]; then
    echo "rebuild_c_ext: FAILED not a dsa110-rt checkout: $REPO"
    exit 1
fi
if [ -z "$PY" ] || ! "$PY" -c 'pass' 2>/dev/null; then
    echo "rebuild_c_ext: FAILED no usable python ('$PY')"
    exit 1
fi

PKG="$REPO/src/dsart/transport"
SUFFIX="$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
if [ -z "$SUFFIX" ] || [ "$SUFFIX" = "None" ]; then
    echo "rebuild_c_ext: FAILED cannot read EXT_SUFFIX from $PY"
    exit 1
fi

EXTS="_recv_ring _recv_epoll _send_mmsg"
sources_of() {
    case "$1" in
        _recv_ring)  echo "recv_ring.c recv_ring.h" ;;
        _recv_epoll) echo "recv_epoll.c recv_ring.c recv_ring.h" ;;
        _send_mmsg)  echo "send_mmsg.c" ;;
    esac
}

STAMPS="$REPO/build/c_ext_stamps"
# sha256 over the extension's sources (fixed order) + setup.py (compile flags).
src_hash() {
    local f files=""
    for f in $(sources_of "$1"); do files="$files $PKG/$f"; done
    # shellcheck disable=SC2086
    cat $files "$REPO/setup.py" | sha256sum | cut -d' ' -f1
}

# Decide what is stale (and why).
STALE=""
REASONS=""
declare -A HASH
for ext in $EXTS; do
    so="$PKG/$ext$SUFFIX"
    HASH[$ext]="$(src_hash "$ext")"
    stamp="$STAMPS/$ext$SUFFIX.sha256"
    why=""
    if [ "$FORCE" = 1 ]; then
        why="forced"
    elif [ ! -f "$so" ]; then
        why="missing"
    elif [ ! -f "$stamp" ]; then
        why="unstamped"
    elif [ "$(cat "$stamp")" != "${HASH[$ext]}" ]; then
        why="sources changed"
    fi
    if [ -n "$why" ]; then
        STALE="$STALE $ext"
        REASONS="$REASONS $ext($why)"
    fi
done
STALE="${STALE# }"
REASONS="${REASONS# }"

# Builds for another interpreter left next to ours are never loaded by an
# ABI-aware loader, but are worth knowing about; never deleted here.
OTHER_ABI=""
for f in "$PKG"/_recv_ring*.so "$PKG"/_recv_epoll*.so "$PKG"/_send_mmsg*.so; do
    [ -e "$f" ] || continue
    case "$f" in *"$SUFFIX") ;; *) OTHER_ABI="$OTHER_ABI $(basename "$f")" ;; esac
done
note=""
[ -n "$OTHER_ABI" ] && note=" (other-ABI builds present, ignored:$OTHER_ABI)"

if [ -z "$STALE" ]; then
    echo "rebuild_c_ext: up-to-date ($SUFFIX)$note"
    exit 0
fi
if [ "$CHECK" = 1 ]; then
    echo "rebuild_c_ext: stale $REASONS$note"
    exit 3
fi

# Lock + temp dir live under build/ (git-ignored, so the update_dsart
# dirty-worktree gate never sees them; same filesystem as src/ so the
# install below is a rename). Serialise concurrent runs on this checkout.
mkdir -p "$REPO/build"
exec 9>"$REPO/build/.rebuild_c_ext.lock"
if ! flock -w 120 9; then
    echo "rebuild_c_ext: FAILED another rebuild holds $REPO/build/.rebuild_c_ext.lock"
    exit 1
fi

TMP="$(mktemp -d "$REPO/build/rebuild_c_ext.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
LOG="$TMP/build.log"
if ! ( cd "$REPO" && DSART_SKIP_CAPTURE_BINARY=1 nice -n 10 "$PY" setup.py -q \
        build_ext -b "$TMP/lib" -t "$TMP/obj" ) >"$LOG" 2>&1; then
    tail -n 20 "$LOG" >&2 || true
    echo "rebuild_c_ext: FAILED build ($REASONS); old .so left in place"
    exit 1
fi

INSTALLED=""
for ext in $STALE; do
    built="$TMP/lib/dsart/transport/$ext$SUFFIX"
    so="$PKG/$ext$SUFFIX"
    if [ ! -s "$built" ]; then
        tail -n 20 "$LOG" >&2 || true
        echo "rebuild_c_ext: FAILED build produced no $ext$SUFFIX; old .so left in place"
        exit 1
    fi
    # Processes that mapped the old file keep it until they restart.
    users=0
    if [ -f "$so" ]; then
        users=$(grep -lsF -- "$so" /proc/[0-9]*/maps 2>/dev/null | wc -l || true)
    fi
    chmod 0775 "$built"
    mv -f "$built" "$so"   # same filesystem: atomic rename
    mkdir -p "$STAMPS"
    echo "${HASH[$ext]}" > "$STAMPS/.$ext$SUFFIX.sha256.new"
    mv -f "$STAMPS/.$ext$SUFFIX.sha256.new" "$STAMPS/$ext$SUFFIX.sha256"
    INSTALLED="$INSTALLED $ext"
    if [ "${users:-0}" -gt 0 ]; then
        INSTALLED="$INSTALLED[$users proc keep old until restart]"
    fi
done
echo "rebuild_c_ext: rebuilt${INSTALLED} ($REASONS)$note"
exit 0
