#!/usr/bin/env bash
# CPU frequency governor for dsart search nodes.
#
# Why: on the live 2x fleet, the ondemand governor costs the search halves ~17 ms of
# p99 cube latency (host-side p99 -16 ms, p50 -1.5 ms, duty unchanged). Measured on
# 2026-12-05 with a crossover A/B (n01+n09 performance 17:01-17:12, n02+n13
# 17:13-17:24; drift +2.5 ms). The worst half (n01 h0) went from 33 % to 95 % of
# samples inside the 181 ms gate. See docs/x2/gridkern/RESULTS.md §10.
#
# Ubuntu 18.04 ships ondemand.service (Type=idle, /lib/systemd/set-cpufreq), which
# sets "ondemand" late in every boot. So a runtime write is lost on reboot, and a
# unit that only orders itself after ondemand.service can still race it. `install`
# therefore DISABLES ondemand.service and installs a oneshot that writes the
# governor at boot.
#
# usage (on the node, needs passwordless sudo):
#   cpu_governor.sh status
#   cpu_governor.sh apply     [performance|ondemand]   # runtime only
#   cpu_governor.sh install   [performance]            # persistent + apply now
#   cpu_governor.sh uninstall                          # back to stock ondemand
# from h23, for the search fleet:
#   for ip in 10.41.0.205 10.41.0.222 10.41.0.253 10.41.0.238; do
#     ssh "$ip" 'bash -s install' < tools/ops/cpu_governor.sh; done
set -eo pipefail

UNIT=dsart-cpu-governor.service
UNIT_PATH=/etc/systemd/system/$UNIT
CMD=${1:-status}
GOV=${2:-performance}

status() {
  printf '%s ' "$(hostname)"
  sort /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | uniq -c | tr -s ' \n' ' '
  awk '/MHz/{s+=$4; n++} END{printf "mean %.0f MHz", s/n}' /proc/cpuinfo
  printf '  ondemand.service=%s %s=%s\n' \
    "$(systemctl is-enabled ondemand.service 2>/dev/null || true)" \
    "$UNIT" "$(systemctl is-enabled $UNIT 2>/dev/null || true)"
}

apply() {
  case "$1" in performance|ondemand|powersave) ;; *) echo "bad governor: $1" >&2; exit 2;; esac
  for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    echo "$1" | sudo -n tee "$f" > /dev/null
  done
}

case "$CMD" in
  status) status ;;
  apply) apply "$GOV"; status ;;
  install)
    [ "$GOV" = performance ] || { echo "install only supports performance" >&2; exit 2; }
    sudo -n tee "$UNIT_PATH" > /dev/null <<'EOF'
[Unit]
Description=dsart: CPU frequency governor = performance (tools/ops/cpu_governor.sh)
ConditionPathExists=/sys/devices/system/cpu/online
After=ondemand.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/bin/sh -c 'for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > "$f"; done'

[Install]
WantedBy=multi-user.target
EOF
    sudo -n systemctl daemon-reload
    sudo -n systemctl disable ondemand.service 2>/dev/null || true
    sudo -n systemctl enable --now "$UNIT"
    status ;;
  uninstall)
    sudo -n systemctl disable --now "$UNIT" 2>/dev/null || true
    sudo -n rm -f "$UNIT_PATH"
    sudo -n systemctl daemon-reload
    sudo -n systemctl enable ondemand.service
    apply ondemand
    status ;;
  *) echo "usage: $0 status|apply [gov]|install|uninstall" >&2; exit 2 ;;
esac
