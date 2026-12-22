#!/usr/bin/env bash
# Atomic, SHA256SUMS-verified rollback for zako-fe to the previous symlink
# (or an explicit --to release dir), with post-restart health probing.
set -euo pipefail

DEPLOY_ROOT="${ZAKO_FE_DEPLOY_ROOT:-$HOME/.local/share/zako-fe}"
SERVICE="${ZAKO_FE_SERVICE:-zako-fe.service}"
SYSTEMCTL="${SYSTEMCTL:-systemctl}"
resolve_fe_probe_url() {
  local listen="${ZAKO_FE_LISTEN:-}" env_file="${ZAKO_FE_ENV_FILE:-$HOME/.config/zako/fe.env}"
  if [ -z "$listen" ] && [ -r "$env_file" ]; then
    listen="$(awk -F= '/^ZAKO_FE_LISTEN=/{sub(/^[^=]*=/,""); print; exit}' "$env_file")"
  fi
  listen="${listen:-127.0.0.1:8990}"
  local host port
  if [[ "$listen" =~ ^\[([^]]+)\]:([0-9]+)$ ]]; then
    host="${BASH_REMATCH[1]}"; port="${BASH_REMATCH[2]}"
  else
    host="${listen%:*}"; port="${listen##*:}"
  fi
  case "$host" in
    0.0.0.0|"") host="127.0.0.1" ;;
    ::) host="::1" ;;
  esac
  if [[ "$host" == *:* ]]; then
    printf 'http://[%s]:%s/ready' "$host" "$port"
  else
    printf 'http://%s:%s/ready' "$host" "$port"
  fi
}
HEALTH_PROBE="${ZAKO_FE_HEALTH_PROBE:-curl -fsS --max-time 2 $(resolve_fe_probe_url)}" 
HEALTH_ATTEMPTS="${ZAKO_FE_HEALTH_ATTEMPTS:-10}"
HEALTH_INTERVAL="${ZAKO_FE_HEALTH_INTERVAL:-1}"
TARGET=""
REASON="manual"

usage() {
  echo "Usage: $0 [--to <release dir>] [--deploy-root <dir>] [--reason <text>]" >&2
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --to) TARGET="${2:-}"; shift 2 ;;
    --deploy-root) DEPLOY_ROOT="${2:-}"; shift 2 ;;
    --reason) REASON="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[rollback-fe] unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

mkdir -p "$DEPLOY_ROOT"
if [ "${ZAKO_DEPLOY_LOCK_HELD:-0}" -ne 1 ]; then
  exec {LOCK_FD}>"$DEPLOY_ROOT/.deploy.lock"
  flock -n "$LOCK_FD" || { echo "[rollback-fe] another deploy/rollback is already running for $DEPLOY_ROOT" >&2; exit 1; }
fi
if [ -z "$TARGET" ]; then
  [ -L "$DEPLOY_ROOT/previous" ] || { echo "[rollback-fe] No previous release at $DEPLOY_ROOT/previous" >&2; exit 1; }
  TARGET="$(readlink -f "$DEPLOY_ROOT/previous")"
fi

BINARY="$TARGET/zako-fe"
[ -x "$BINARY" ] || { echo "[rollback-fe] binary missing or not executable: $BINARY" >&2; exit 1; }
[ -r "$TARGET/SHA256SUMS" ] || { echo "[rollback-fe] missing digest file: $TARGET/SHA256SUMS" >&2; exit 1; }
command -v sha256sum >/dev/null 2>&1 || { echo "[rollback-fe] sha256sum is required" >&2; exit 1; }

expected="$(awk '$2 == "zako-fe" || $2 == "./zako-fe" { print $1; exit }' "$TARGET/SHA256SUMS")"
if [[ ! "$expected" =~ ^[0-9a-fA-F]{64}$ ]]; then
  echo "[rollback-fe] invalid or missing zako-fe entry in $TARGET/SHA256SUMS" >&2
  exit 1
fi
actual="$(sha256sum "$BINARY" | awk '{print $1}')"
if [ "${actual,,}" != "${expected,,}" ]; then
  echo "[rollback-fe] SHA-256 mismatch for $BINARY: expected $expected, got $actual" >&2
  exit 1
fi

ln -sfn "$TARGET" "$DEPLOY_ROOT/current.next"
mv -Tf "$DEPLOY_ROOT/current.next" "$DEPLOY_ROOT/current"

if ! "$SYSTEMCTL" --user restart "$SERVICE"; then
  echo "[rollback-fe] service restart failed after restoring $TARGET ($REASON)" >&2
  exit 1
fi
if ! "$SYSTEMCTL" --user is-active --quiet "$SERVICE"; then
  echo "[rollback-fe] $SERVICE is not active after restoring $TARGET ($REASON)" >&2
  exit 1
fi

rev="$(basename "$TARGET")"
for ((attempt = 1; attempt <= HEALTH_ATTEMPTS; attempt++)); do
  if ZAKO_PROBE_REVISION="$rev" ZAKO_PROBE_BINARY="$BINARY" \
    bash -c "$HEALTH_PROBE"; then
    echo "[rollback-fe] rolled back to $TARGET ($REASON) and it is healthy"
    exit 0
  fi
  if ((attempt < HEALTH_ATTEMPTS)); then
    sleep "$HEALTH_INTERVAL"
  fi
done

echo "[rollback-fe] rolled back to $TARGET ($REASON) but health probe failed" >&2
exit 1
