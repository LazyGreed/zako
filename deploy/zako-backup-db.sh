#!/usr/bin/env bash
# Online WAL-safe SQLite backup for zako-fe access.db using VACUUM INTO + integrity_check + retention pruning.
set -euo pipefail

DB_PATH="${ZAKO_ACCESS_DB:-$HOME/.config/zako/access.db}"
BACKUP_DIR="${ZAKO_BACKUP_DIR:-$HOME/.local/share/zako-backups}"
RETENTION_DAYS="${ZAKO_BACKUP_RETENTION_DAYS:-14}"
MIN_KEEP="${ZAKO_BACKUP_MIN_KEEP:-3}"

if [ ! -f "$DB_PATH" ]; then
  echo "[zako-backup-db] error: source database $DB_PATH does not exist" >&2
  exit 1
fi

mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"
exec {LOCK_FD}>"$BACKUP_DIR/.backup.lock"
flock -n "$LOCK_FD" || { echo "[zako-backup-db] another backup is already running" >&2; exit 1; }
ts="$(date -u +%Y%m%dT%H%M%SZ)"
tmp="$(mktemp "$BACKUP_DIR/.access-${ts}.XXXXXX.tmp")"
rm -f "$tmp"
trap 'rm -f "$tmp"' EXIT

case "$tmp" in
  *$'\n'*|*$'\r'*)
    echo "[zako-backup-db] unsafe backup path containing newline" >&2
    exit 1
    ;;
esac
sql_tmp="${tmp//\'/\'\'}"
sqlite3 -cmd ".timeout 5000" "$DB_PATH" "VACUUM INTO '$sql_tmp';"
check="$(sqlite3 "$tmp" "PRAGMA integrity_check;")"
if [ "$check" != "ok" ]; then
  echo "[zako-backup-db] integrity check failed: $check" >&2
  exit 1
fi

dest="$BACKUP_DIR/access-${ts}.db"
chmod 600 "$tmp"
mv -f "$tmp" "$dest"
trap - EXIT

# Keep at least $MIN_KEEP newest backups even if all are older than $RETENTION_DAYS.
cutoff_epoch=$(( $(date +%s) - RETENTION_DAYS * 86400 ))
mapfile -t backups < <(find "$BACKUP_DIR" -maxdepth 1 -name 'access-*.db' -type f -printf '%T@ %p\n' | sort -rn | cut -d' ' -f2-)
for ((i = MIN_KEEP; i < ${#backups[@]}; i++)); do
  mtime="$(stat -c%Y "${backups[$i]}")"
  if [ "$mtime" -lt "$cutoff_epoch" ]; then
    rm -f "${backups[$i]}"
  fi
done
echo "[zako-backup-db] verified backup -> $dest ($(stat -c%s "$dest") bytes)"
