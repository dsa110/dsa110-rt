#!/bin/bash
# Deploy / control the slow-transient worker on h20. Run FROM h23 inside the dsa110-rt checkout (/home/ubuntu/vikram/dev/dsa110-rt).
#
#   tools/ops/slowtrans_deploy_h20.sh            # sync code+configs, dirs, NVSS, unit; enable; restart when IDLE
#   tools/ops/slowtrans_deploy_h20.sh --force    # ... restart even if chunks are running (they are re-queued)
#   tools/ops/slowtrans_deploy_h20.sh --no-restart   # sync only (running chunks keep the old code until restart)
#   tools/ops/slowtrans_deploy_h20.sh status|stop|start|logs
#
# What it does (idempotent):
#   * rsync <worktree>/src and /configs -> h20:/home/ubuntu/proj/slowtrans-rt/ (code only; never touches data)
#   * mkdir /dataz/slowtrans/{incoming,work,cubes,out,templates,cal,state,nvss,tmp} (root dir via sudo if absent)
#   * copy the NVSS npz (min40, min100) from h23 sky_monitor to h20:/dataz/slowtrans/nvss
#   * install systemd/dsart_slowtrans_worker.service as a systemd --user unit, CPUAffinity from configs/slowtrans.yaml
# Never touches etcd / InfluxDB / Grafana on h20.
set -eo pipefail
export MKL_INTERFACE_LAYER=GNU,LP64

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
H20="${H20:-lxd110h20.pro.pvt}"
CODE=/home/ubuntu/proj/slowtrans-rt
ROOT=/dataz/slowtrans
NVSS_SRC=/dataz/dsa110/operations/sky_monitor
UNIT=dsart_slowtrans_worker.service
ACTION="${1:-deploy}"

case "$ACTION" in
  status) ssh "$H20" "systemctl --user status $UNIT --no-pager | head -15; echo; cat $ROOT/state/workers.json 2>/dev/null"; exit 0 ;;
  stop)   ssh "$H20" "systemctl --user stop $UNIT"; exit 0 ;;
  start)  ssh "$H20" "systemctl --user start $UNIT"; exit 0 ;;
  logs)   ssh "$H20" "journalctl --user -u $UNIT -n ${2:-100} --no-pager"; exit 0 ;;
  deploy|--force|--no-restart) ;;
  *) echo "usage: $0 [deploy|--force|--no-restart|status|stop|start|logs [N]]" >&2; exit 2 ;;
esac

[ -d "$REPO/src/dsart/slowtrans" ] || { echo "not a dsa110-rt checkout: $REPO" >&2; exit 1; }
AFF="$(grep -E '^[[:space:]]+cpu_affinity:' "$REPO/configs/slowtrans.yaml" | head -1 | sed -E 's/^[^:]+:[[:space:]]*"?([^"#]*)"?.*$/\1/' | sed -E 's/[[:space:]]+$//')"
[ -n "$AFF" ] || { echo "h20.cpu_affinity not found in configs/slowtrans.yaml" >&2; exit 1; }
echo "deploy from $REPO to $H20:$CODE (CPUAffinity=$AFF)"

ssh "$H20" "test -d $ROOT || { sudo -n mkdir $ROOT && sudo -n chown ubuntu:ubuntu $ROOT; }; \
            mkdir -p $ROOT/incoming $ROOT/work $ROOT/cubes $ROOT/out $ROOT/templates $ROOT/cal $ROOT/state $ROOT/nvss $ROOT/tmp $CODE"
rsync -a --delete --exclude __pycache__ --exclude '*.pyc' "$REPO/src" "$REPO/configs" "$H20:$CODE/"
for m in 40 100; do
  f="nvss_min${m}mJy_260201873_1652483594.npz"
  rsync -a "$NVSS_SRC/$f" "$H20:$ROOT/nvss/$f"
done
sed -E "s|^CPUAffinity=.*$|CPUAffinity=$AFF|" "$REPO/systemd/$UNIT" | \
  ssh "$H20" "mkdir -p ~/.config/systemd/user && cat > ~/.config/systemd/user/$UNIT.new && mv ~/.config/systemd/user/$UNIT.new ~/.config/systemd/user/$UNIT && systemctl --user daemon-reload && systemctl --user enable $UNIT >/dev/null 2>&1; echo unit installed"
# Stokes V (2026-12-12): the cross-hand puller is independent of the chunk workers -> install + restart it every deploy
# (a restart only re-runs one rsync pass); the V worker unit is installed when present and restarted like the I unit.
ssh "$H20" "mkdir -p $ROOT/xpol"
cat "$REPO/systemd/dsart_slowtrans_xpull.service" | \
  ssh "$H20" "cat > ~/.config/systemd/user/dsart_slowtrans_xpull.service && systemctl --user daemon-reload && systemctl --user enable dsart_slowtrans_xpull >/dev/null 2>&1 && systemctl --user restart dsart_slowtrans_xpull; echo xpull unit installed + restarted"
VUNIT=dsart_slowtrans_vworker.service
if [ -f "$REPO/systemd/$VUNIT" ]; then
  sed -E "s|^CPUAffinity=.*$|CPUAffinity=$AFF|" "$REPO/systemd/$VUNIT" | \
    ssh "$H20" "cat > ~/.config/systemd/user/$VUNIT && systemctl --user daemon-reload && systemctl --user enable $VUNIT >/dev/null 2>&1; echo V unit installed"
fi

# import check with the h20 environment before (re)starting
ssh "$H20" "cd $ROOT/tmp && PYTHONPATH=$CODE/src DSART_SLOWTRANS_CONFIG=$CODE/configs/slowtrans.yaml MKL_INTERFACE_LAYER=GNU,LP64 \
  /home/ubuntu/anaconda3/envs/casa38/bin/python -c 'import dsart.slowtrans.worker, dsart.slowtrans.msprep, dsart.slowtrans.imaging, dsart.slowtrans.peel, dsart.slowtrans.carry, dsart.slowtrans.inject, dsart.slowtrans.selfcal, dsart.slowtrans.vworker, dsart.slowtrans.vms, dsart.slowtrans.vproducts, dsart.slowtrans.xyphase, dsart.slowtrans.xpull; from dsart.slowtrans.common import load_config; c=load_config(); print(\"import ok, config\", c[\"_hash\"])'"

[ "$ACTION" = "--no-restart" ] && { echo "synced; not restarted"; exit 0; }
busy() { ssh "$H20" "python3 -c \"import json, os; w=json.load(open('$ROOT/state/workers.json')).get('workers',{}); print(sum(1 for v in w.values() if v.get('key') and v.get('pid') and os.path.exists('/proc/%d' % v['pid'])))\" 2>/dev/null || echo 0"; }
if ssh "$H20" "systemctl --user is-active --quiet $UNIT"; then
  if [ "$ACTION" != "--force" ]; then
    for i in $(seq 1 60); do
      n="$(busy)"; [ "$n" = "0" ] && break
      echo "waiting for $n running chunk(s) to finish ($i/60) ..."; sleep 20
    done
    n="$(busy)"; [ "$n" = "0" ] || { echo "still busy after 20 min; rerun with --force (running chunks are re-queued)" >&2; exit 1; }
  fi
  ssh "$H20" "systemctl --user restart $UNIT"
else
  ssh "$H20" "systemctl --user start $UNIT"
fi
if [ -f "$REPO/systemd/$VUNIT" ]; then
  # V jobs are independent of I jobs; a restart re-queues the claimed V chunks
  ssh "$H20" "systemctl --user restart $VUNIT"
fi
sleep 3
ssh "$H20" "systemctl --user --no-pager status $UNIT | head -8"
[ -f "$REPO/systemd/$VUNIT" ] && ssh "$H20" "systemctl --user --no-pager status $VUNIT | head -5"
true
