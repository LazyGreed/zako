#!/usr/bin/env bash
# Online WAL-safe SQLite backup for zako-fe access.db using VACUUM INTO + integrity_check + retention pruning.
set -euo pipefail

DB_PATH="${ZAKO_ACCESS_DB:-$HOME/.config/zako/access.db}"
BACKUP_DIR="${ZAKO_BACKUP_DIR:-$HOME/.local/share/zako-backups}"
RETENTION_DAYS="${ZAKO_BACKUP_RETENTION_DAYS:-14}"

if [ ! -f "$DB_PATH" ]; then
  echo "[zako-backup-db] skipped: $DB_PATH does not exist"
  exit 0
fi

mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"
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

find "$BACKUP_DIR" -maxdepth 1 -name 'access-*.db' -type f -mtime +"$RETENTION_DAYS" -delete
echo "[zako-backup-db] verified backup -> $dest ($(stat -c%s "$dest") bytes)"
