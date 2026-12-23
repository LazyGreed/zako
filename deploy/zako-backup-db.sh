#!/usr/bin/env bash
# Atomic SQLite online backup for zako-fe access.db with integrity verification,
# flock concurrency guard, MIN_KEEP safety floor, and POSIX-portable pruning.
set -euo pipefail
umask 077

command -v sqlite3 >/dev/null 2>&1 || {
  echo "[zako-backup-db] sqlite3 not found in PATH" >&2
  exit 1
}

DB_PATH="${ZAKO_ACCESS_DB:-$HOME/.config/zako/access.db}"
BACKUP_DIR="${ZAKO_BACKUP_DIR:-$HOME/.local/share/zako-backups}"
RETENTION_DAYS="${ZAKO_BACKUP_RETENTION_DAYS:-14}"
MIN_KEEP="${ZAKO_BACKUP_MIN_KEEP:-3}"
OFFHOST_CMD="${ZAKO_BACKUP_OFFHOST_CMD:-}"

if [ ! -f "$DB_PATH" ]; then
  echo "[zako-backup-db] access.db not found at $DB_PATH" >&2
  exit 1
fi

mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR" 2>/dev/null || true

LOCK_FILE="$BACKUP_DIR/.backup.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[zako-backup-db] another backup is already running ($LOCK_FILE)" >&2
  exit 1
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DEST="$BACKUP_DIR/access-${STAMP}.db"
TMP="${DEST}.tmp.$$"
trap 'rm -f "$TMP"' EXIT

case "$TMP" in
  *$'
'*) echo "[zako-backup-db] refusing backup path containing newline" >&2; exit 2 ;;
esac
SQL_TMP="${TMP//\'/\'\'}"
sqlite3 "$DB_PATH" ".timeout 5000" "VACUUM INTO '${SQL_TMP}';"
CHECK="$(sqlite3 "$TMP" "PRAGMA integrity_check;")"
if [ "$CHECK" != "ok" ]; then
  echo "[zako-backup-db] integrity check failed: $CHECK" >&2
  exit 1
fi

chmod 600 "$TMP"
mv -f "$TMP" "$DEST"
trap - EXIT
echo "[zako-backup-db] verified backup saved: $DEST"

if [ -n "$OFFHOST_CMD" ]; then
  ZAKO_BACKUP_FILE="$DEST" bash -c "$OFFHOST_CMD"
fi

# POSIX-portable pruning: keep at least MIN_KEEP newest backups regardless of age.
NOW_EPOCH="$(date +%s)"
CUTOFF_EPOCH=$((NOW_EPOCH - RETENTION_DAYS * 86400))
mapfile -t ALL_BACKUPS < <(ls -1r "$BACKUP_DIR"/access-*.db 2>/dev/null || true)
KEPT=0
for f in "${ALL_BACKUPS[@]}"; do
  [ -f "$f" ] || continue
  KEPT=$((KEPT + 1))
  if [ "$KEPT" -le "$MIN_KEEP" ]; then
    continue
  fi
  MTIME="$(stat -c %Y "$f" 2>/dev/null || stat -f %m "$f" 2>/dev/null || echo "$NOW_EPOCH")"
  if [ "$MTIME" -lt "$CUTOFF_EPOCH" ]; then
    rm -f "$f"
  fi
done
