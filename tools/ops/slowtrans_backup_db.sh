#!/bin/bash
# Daily backup of the slow-transient candidate DB (labels, notes, saves) next to the burst-annotation backups.
# Cron (user ubuntu, h23): 15 10 * * * <repo>/tools/ops/slowtrans_backup_db.sh
set -eo pipefail
SRC="/dataz/dsa110/operations/slowtrans/slowtrans.sqlite"
DEST_DIR="/dataz/dsa110/database_human_annotations_backups"
SQLITE_BIN="/home/ubuntu/anaconda3/envs/casa38/bin/sqlite3"
LOG="/dataz/dsa110/operations/slowtrans/logs/backup.log"
TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
[ -f "$SRC" ] || { echo "${TS} src_missing skip" >> "$LOG"; exit 0; }
mkdir -p "$DEST_DIR"
DEST="${DEST_DIR}/slowtrans-$(date -u +%Y%m%d).db"
"$SQLITE_BIN" "$SRC" ".backup '${DEST}'"
echo "${TS} ok ${DEST} $(stat -c %s "$DEST") bytes" >> "$LOG"
