#!/usr/bin/env bash
# Atomic rollback helper for zako-fe releases.
set -euo pipefail

DEPLOY_ROOT="${ZAKO_FE_DEPLOY_ROOT:-$HOME/.local/share/zako-fe}"
SERVICE="${ZAKO_FE_SERVICE:-zako-fe.service}"
SYSTEMCTL="${SYSTEMCTL:-systemctl}"
HEALTH_ATTEMPTS="${ZAKO_FE_HEALTH_ATTEMPTS:-15}"
HEALTH_INTERVAL="${ZAKO_FE_HEALTH_INTERVAL:-1}"
CUSTOM_HEALTH_PROBE="${ZAKO_FE_HEALTH_PROBE:-}"
REASON="manual"
TO_DIR=""

read -r -a SYSTEMCTL_CMD <<< "$SYSTEMCTL"
if [[ ! " ${SYSTEMCTL_CMD[*]} " =~ " --user " ]] && [[ ! " ${SYSTEMCTL_CMD[*]} " =~ " --system " ]]; then
  SYSTEMCTL_CMD+=(--user)
fi

while [ "$#" -gt 0 ]; do
  case "$1" in
    --deploy-root) DEPLOY_ROOT="${2:-}"; shift 2 ;;
    --to) TO_DIR="${2:-}"; shift 2 ;;
    --reason) REASON="${2:-manual}"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--deploy-root <dir>] [--to <dir>] [--reason <text>]" >&2; exit 0 ;;
    *) echo "rollback-fe: unknown arg: $1" >&2; exit 2 ;;
  esac
done

strip_quotes() {
  local v="$1"
  v="${v#"${v%%[![:space:]]*}"}"
  v="${v%"${v##*[![:space:]]}"}"
  if [[ "$v" =~ ^\"(.*)\"$ ]]; then
    v="${BASH_REMATCH[1]}"
  elif [[ "$v" =~ ^\'(.*)\'$ ]]; then
    v="${BASH_REMATCH[1]}"
  fi
  printf '%s' "$v"
}

resolve_fe_probe_url() {
  local listen="${ZAKO_FE_LISTEN:-}" env_file="${ZAKO_FE_ENV_FILE:-$HOME/.config/zako/fe.env}"
  if [ -z "$listen" ] && [ -r "$env_file" ]; then
    listen="$(awk -F= '/^ZAKO_FE_LISTEN=/{sub(/^[^=]*=/,""); val=$0} END{print val}' "$env_file")"
  fi
  listen="$(strip_quotes "${listen:-127.0.0.1:8990}")"
  local host port
  if [[ "$listen" =~ ^\[([0-9A-Fa-f:.]+)\]:([0-9]+)$ ]]; then
    host="${BASH_REMATCH[1]}"; port="${BASH_REMATCH[2]}"
  elif [[ "$listen" =~ ^([A-Za-z0-9._-]+):([0-9]+)$ ]]; then
    host="${BASH_REMATCH[1]}"; port="${BASH_REMATCH[2]}"
  else
    echo "rollback-fe: invalid ZAKO_FE_LISTEN value: $listen" >&2
    return 1
  fi
  if (( port < 1 || port > 65535 )); then
    echo "rollback-fe: port out of range: $port" >&2
    return 1
  fi
  case "$host" in
    0.0.0.0|"") host="127.0.0.1" ;;
    ::) host="::1" ;;
  esac
  if [[ "$host" == *:* ]]; then
    printf 'http://[%s]:%s/health' "$host" "$port"
  else
    printf 'http://%s:%s/health' "$host" "$port"
  fi
}

run_health_probe() {
  if [ -n "$CUSTOM_HEALTH_PROBE" ]; then
    bash -c "$CUSTOM_HEALTH_PROBE" >/dev/null 2>&1
  else
    curl -fsS --max-time 2 "$PROBE_URL" >/dev/null 2>&1
  fi
}

atomic_symlink() {
  local target="$1" link="$2"
  local tmp="${link}.tmp.$$"
  ln -sfn "$target" "$tmp"
  mv -Tf "$tmp" "$link"
}

mkdir -p "$DEPLOY_ROOT"
if [ "${ZAKO_DEPLOY_LOCK_HELD:-0}" != "1" ]; then
  exec 9>"$DEPLOY_ROOT/.deploy.lock"
  if ! flock -n 9; then
    echo "rollback-fe: another deploy or rollback is in progress" >&2
    exit 1
  fi
  export ZAKO_DEPLOY_LOCK_HELD=1
fi

CURRENT="$DEPLOY_ROOT/current"
PREVIOUS="$DEPLOY_ROOT/previous"
if [ -n "$TO_DIR" ]; then
  PREV_TARGET="$(readlink -f "$TO_DIR" 2>/dev/null || true)"
else
  if [ ! -e "$PREVIOUS" ]; then
    echo "[rollback-fe] no previous release to restore ($PREVIOUS)" >&2
    exit 1
  fi
  PREV_TARGET="$(readlink -f "$PREVIOUS" 2>/dev/null || true)"
fi

PREV_BIN="$PREV_TARGET/zako-fe"
if [ -z "$PREV_TARGET" ] || [ ! -x "$PREV_BIN" ]; then
  echo "[rollback-fe] target binary missing or not executable: $PREV_BIN" >&2
  exit 1
fi

EXPECTED_SHA=""
if [ -f "$PREV_TARGET/SHA256" ]; then
  EXPECTED_SHA="$(awk '{print $1}' "$PREV_TARGET/SHA256" | head -n1)"
elif [ -f "$PREV_TARGET/SHA256SUMS" ]; then
  EXPECTED_SHA="$(awk '{print $1}' "$PREV_TARGET/SHA256SUMS" | head -n1)"
fi
if [ -n "$EXPECTED_SHA" ]; then
  ACTUAL_SHA="$(sha256sum "$PREV_BIN" | awk '{print $1}')"
  if [ "${ACTUAL_SHA,,}" != "${EXPECTED_SHA,,}" ]; then
    echo "[rollback-fe] digest mismatch for $PREV_BIN: expected $EXPECTED_SHA got $ACTUAL_SHA" >&2
    exit 1
  fi
fi

atomic_symlink "$PREV_TARGET" "$CURRENT"
PROBE_URL="$(resolve_fe_probe_url)"

if ! "${SYSTEMCTL_CMD[@]}" restart "$SERVICE"; then
  echo "[rollback-fe] service restart failed after restoring $PREV_TARGET ($REASON)" >&2
  exit 1
fi

if ! "${SYSTEMCTL_CMD[@]}" is-active --quiet "$SERVICE"; then
  echo "[rollback-fe] service not active after restoring $PREV_TARGET ($REASON)" >&2
  exit 1
fi

for (( i=1; i<=HEALTH_ATTEMPTS; i++ )); do
  if run_health_probe; then
    echo "[rollback-fe] restored $PREV_TARGET and healthy ($PROBE_URL) ($REASON)"
    exit 0
  fi
  sleep "$HEALTH_INTERVAL"
done

echo "[rollback-fe] health probe failed after restoring $PREV_TARGET ($REASON)" >&2
exit 1
