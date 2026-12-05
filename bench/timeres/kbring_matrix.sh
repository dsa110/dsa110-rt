#!/usr/bin/env bash
# gridkern Phase B benchmark matrix (docs/x2/gridkern/PLAN.md §6) on one node.
#
#   variant  op-point                overlap  kernel        annulus
#   B0       2x-gridded-ns4-cint4    off      nearest       off     (today's reference)
#   B1       2x-baselines-ns4-cint4  off      nearest       off
#   B2       2x-baselines-ns4-cint4  on       nearest       off
#   B3       2x-baselines-ns4-cint4  on       KB 1.5x1.5    off
#   B4       2x-baselines-ns4-cint4  on       KB 1.75x1.75  off
#   B5       2x-baselines-ns4-cint4  on       KB 1.5x1.5    shadow
#   B6       2x-baselines-ns4-cint4  on       KB 1.75x1.75  shadow
#
# Each variant runs `b8_owner2x.py engine` (production plan, the production cal blob's
# value map, synthetic ring at production load, or --input rx-v4 --shm-name ...) and writes
# <out>/<variant>/b8_engine.json (+ halves/); <out>/matrix.json collects the key numbers.
#
# Run it from the node's scratch copy of the repo (never /home/ubuntu/proj/dsa110-rt):
#   cd /home/ubuntu/scratch_<name> && bash bench/timeres/kbring_matrix.sh \
#       --gpus 0,1 --halves worst-node --minutes 3 --variants B0,B1 --out /tmp/kbring_matrix
# or from h23 with --node n08 (re-runs itself there over ssh in --remote-repo):
#   bash bench/timeres/kbring_matrix.sh --node n08 --remote-repo /home/ubuntu/scratch_kb_ops ...
#
# Options (defaults in brackets):
#   --gpus LIST        GPUs, one half each [0]
#   --halves H         b8 --halves: a list, worst, worst-node [worst]
#   --minutes M        minutes per variant [3]
#   --variants LIST    subset of B0..B6 [B0,B1,B2,B3,B4,B5,B6]
#   --out DIR          output root [/tmp/kbring_matrix_<utc>]
#   --plan NPZ         [/home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz]
#   --antpos PATH      cal blob or antpos npz
#                      [/home/ubuntu/proj/dsa110-shell/dsa110-xengine/utils/antennas.out]
#   --dec DEG          [71.63]
#   --overlap "FLAGS"  what "overlap on" means
#                      ["--fetch-threads 8 --fetch-chunks 4 --prefetch-next --dm-order ready"]
#   --input KIND       synthetic-ring | rx-v4 [synthetic-ring]; rx-v4 needs --shm-name
#   --shm-name NAME    ring v4 for --input rx-v4
#   --python PATH      [/home/ubuntu/miniforge3/envs/dsa110-rt/bin/python]
#   --extra "ARGS"     appended to every b8 engine command
#   --node HOST        run on HOST (nNN or nNN.pro.pvt) over ssh; --remote-repo required
#   --remote-repo DIR  the scratch repo copy on HOST
# Exit: 0 when every requested variant produced a result (gates are in the JSON).
set -eo pipefail
export MKL_INTERFACE_LAYER=GNU,LP64

GPUS=0
HALVES=worst
MINUTES=3
VARIANTS=B0,B1,B2,B3,B4,B5,B6
OUT=""
PLAN=/home/ubuntu/data/dm_plans/dm_plan_tiered_ns4.npz
ANTPOS=/home/ubuntu/proj/dsa110-shell/dsa110-xengine/utils/antennas.out
DEC=71.63
OVERLAP="--fetch-threads 8 --fetch-chunks 4 --prefetch-next --dm-order ready"
INPUT=synthetic-ring
SHM=""
PY=/home/ubuntu/miniforge3/envs/dsa110-rt/bin/python
EXTRA=""
NODE=""
REMOTE_REPO=""
ORIG_ARGS=("$@")

while [ $# -gt 0 ]; do
    case "$1" in
        --gpus) GPUS="$2"; shift 2 ;;
        --halves) HALVES="$2"; shift 2 ;;
        --minutes) MINUTES="$2"; shift 2 ;;
        --variants) VARIANTS="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --plan) PLAN="$2"; shift 2 ;;
        --antpos) ANTPOS="$2"; shift 2 ;;
        --dec) DEC="$2"; shift 2 ;;
        --overlap) OVERLAP="$2"; shift 2 ;;
        --input) INPUT="$2"; shift 2 ;;
        --shm-name) SHM="$2"; shift 2 ;;
        --python) PY="$2"; shift 2 ;;
        --extra) EXTRA="$2"; shift 2 ;;
        --node) NODE="$2"; shift 2 ;;
        --remote-repo) REMOTE_REPO="$2"; shift 2 ;;
        -h|--help) sed -n '2,45p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

if [ -n "$NODE" ]; then
    [ -n "$REMOTE_REPO" ] || { echo "--node needs --remote-repo" >&2; exit 2; }
    case "$REMOTE_REPO" in
        /home/ubuntu/proj/dsa110-rt|/home/ubuntu/proj/dsa110-rt/) echo "refusing the production checkout" >&2; exit 2 ;;
    esac
    host="$NODE"; case "$host" in *.*) ;; *) host="$host.pro.pvt" ;; esac
    fwd=()
    skip=0
    for x in "${ORIG_ARGS[@]}"; do               # drop --node/--remote-repo and their values
        if [ $skip = 1 ]; then skip=0; continue; fi
        case "$x" in --node|--remote-repo) skip=1; continue ;; esac
        fwd+=("$(printf '%q' "$x")")
    done
    exec ssh "$host" "cd $(printf '%q' "$REMOTE_REPO") && bash bench/timeres/kbring_matrix.sh ${fwd[*]}"
fi

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
case "$REPO" in
    /home/ubuntu/proj/dsa110-rt) echo "refusing to run from the production checkout" >&2; exit 2 ;;
esac
cd "$REPO"
[ -n "$OUT" ] || OUT="/tmp/kbring_matrix_$(date -u +%Y%m%dT%H%M%S)"
mkdir -p "$OUT"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export DSART_CONFIG_DIR="$REPO/configs"
export OMP_NUM_THREADS=1

GRID=2x-gridded-ns4-cint4
BASE=2x-baselines-ns4-cint4
OFF="--fetch-threads 3 --fetch-chunks 1 --no-prefetch-next --dm-order tier --no-layer1-device"

variant_args() {    # opoint + gridkern flags of one variant
    case "$1" in
        B0) echo "--opoint $GRID $OFF --owner-kernel nearest --annulus off" ;;
        B1) echo "--opoint $BASE $OFF --owner-kernel nearest --annulus off" ;;
        B2) echo "--opoint $BASE $OVERLAP --owner-kernel nearest --annulus off" ;;
        B3) echo "--opoint $BASE $OVERLAP --owner-kernel kb --owner-kernel-support 1.5,1.5 --annulus off" ;;
        B4) echo "--opoint $BASE $OVERLAP --owner-kernel kb --owner-kernel-support 1.75,1.75 --annulus off" ;;
        B5) echo "--opoint $BASE $OVERLAP --owner-kernel kb --owner-kernel-support 1.5,1.5 --annulus shadow" ;;
        B6) echo "--opoint $BASE $OVERLAP --owner-kernel kb --owner-kernel-support 1.75,1.75 --annulus shadow" ;;
        *) return 1 ;;
    esac
}

in_args=(--input "$INPUT")
[ -n "$SHM" ] && in_args+=(--shm-name "$SHM")
rc=0
IFS=',' read -r -a VLIST <<< "$VARIANTS"
for v in "${VLIST[@]}"; do
    if ! va="$(variant_args "$v")"; then echo "unknown variant $v" >&2; exit 2; fi
    d="$OUT/$v"
    mkdir -p "$d"
    # shellcheck disable=SC2086
    cmd=("$PY" bench/timeres/b8_owner2x.py engine --gpus "$GPUS" --halves "$HALVES"
         "${in_args[@]}" --plan "$PLAN" --antpos-npz "$ANTPOS" --dec-deg "$DEC"
         --minutes "$MINUTES" --out "$d" --tag "$v" $va $EXTRA)
    echo "[$(date -u +%H:%M:%S)] $v: ${cmd[*]}" | tee -a "$OUT/matrix.log"
    set +e
    "${cmd[@]}" > "$d/stdout.log" 2> "$d/stderr.log"
    brc=$?
    set -e
    echo "[$(date -u +%H:%M:%S)] $v: exit $brc" | tee -a "$OUT/matrix.log"
    [ -f "$d/b8_engine.json" ] || rc=1
done

"$PY" - "$OUT" "${VLIST[@]}" <<'PYEOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = {}
for v in sys.argv[2:]:
    p = out / v / "b8_engine.json"
    if not p.is_file():
        rows[v] = {"error": "no b8_engine.json"}
        continue
    j = json.loads(p.read_text())
    halves = []
    for r in j.get("results", []):
        st = r.get("stage_us_per_image") or {}
        halves.append({k: r.get(k) for k in (
            "half", "status", "plan_gate_ok", "wall_ms_p50", "wall_ms_p99", "host_ms_p99",
            "host_ms_p50", "gpu_duty", "chain_us_per_image", "lag_recovery_seeks", "lag_ms_max",
            "gpu_mem_peak_mb", "owner_kernel", "owner_id", "csr_entries", "annulus_mode",
            "annulus_error", "fetch_threads", "fetch_chunks", "prefetch_next", "dm_order",
            "layer1_device", "n_cycles", "overlap_status", "annulus_status", "reason", "rc",
            "error", "plan_gate")}
            | {"stage_us_per_image": {k: round(x, 4) for k, x in st.items()},
               "host_phase_ms": r.get("host_phase_ms")})
    rows[v] = {"opoint": j.get("opoint"), "input": j.get("input"), "minutes": j.get("minutes"),
               "final": j.get("final"), "status": j.get("status"), "halves": halves}
(out / "matrix.json").write_text(json.dumps(rows, indent=1, default=str))
for v, r in rows.items():
    for h in r.get("halves", []):
        print(f"{v} half {h['half']}: {h.get('owner_kernel')} ann {h.get('annulus_mode')} "
              f"p50 {h.get('wall_ms_p50') or 0:.1f} p99 {h.get('wall_ms_p99') or 0:.1f} ms "
              f"duty {h.get('gpu_duty') or 0:.3f} chain {h.get('chain_us_per_image') or 0:.3f} us "
              f"seeks {h.get('lag_recovery_seeks')} mem {h.get('gpu_mem_peak_mb') or 0:.0f} MB "
              f"gate {h.get('status')} plan_gate {h.get('plan_gate_ok')}"
              + (f" ERROR {h['error']}" if h.get("error") else ""))
    if "error" in r:
        print(f"{v}: {r['error']}")
print(f"matrix: {out / 'matrix.json'}")
PYEOF
exit $rc
