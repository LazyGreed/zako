#!/usr/bin/env bash
# Atomic, SHA-256 digest-verified release deployer for zako-fe.
# Stages into a temporary directory, validates revision + 64-hex SHA-256,
# acquires flock, atomically swaps current symlink, probes /health via direct
# curl argv, and automatically rolls back via rollback-fe.sh on failure.
set -euo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_ROOT="${ZAKO_FE_DEPLOY_ROOT:-$HOME/.local/share/zako-fe}"
SERVICE="${ZAKO_FE_SERVICE:-zako-fe.service}"
SYSTEMCTL="${SYSTEMCTL:-systemctl}"
HEALTH_ATTEMPTS="${ZAKO_FE_HEALTH_ATTEMPTS:-15}"
HEALTH_INTERVAL="${ZAKO_FE_HEALTH_INTERVAL:-1}"
CUSTOM_HEALTH_PROBE="${ZAKO_FE_HEALTH_PROBE:-}"
REVISION=""
BINARY=""
EXPECTED_SHA256=""
NO_RESTART=0

read -r -a SYSTEMCTL_CMD <<< "$SYSTEMCTL"
if [[ ! " ${SYSTEMCTL_CMD[*]} " =~ " --user " ]] && [[ ! " ${SYSTEMCTL_CMD[*]} " =~ " --system " ]]; then
  SYSTEMCTL_CMD+=(--user)
fi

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
    echo "deploy-fe: invalid ZAKO_FE_LISTEN value: $listen" >&2
    return 1
  fi
  if (( port < 1 || port > 65535 )); then
    echo "deploy-fe: port out of range: $port" >&2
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

usage() {
  echo "Usage: $0 --revision <rev> --binary <path> --sha256 <hex64> [--deploy-root <dir>] [--no-restart]" >&2
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --revision) REVISION="${2:-}"; shift 2 ;;
    --binary) BINARY="${2:-}"; shift 2 ;;
    --sha256) EXPECTED_SHA256="${2:-}"; shift 2 ;;
    --deploy-root) DEPLOY_ROOT="${2:-}"; shift 2 ;;
    --no-restart) NO_RESTART=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "deploy-fe: unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

[ -n "$REVISION" ] && [ -r "$BINARY" ] && [ -n "$EXPECTED_SHA256" ] || {
  usage
  exit 2
}

if [[ ! "$REVISION" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "deploy-fe: invalid revision: $REVISION" >&2
  exit 2
fi

EXPECTED_SHA256="${EXPECTED_SHA256,,}"
if [[ ! "$EXPECTED_SHA256" =~ ^[0-9a-f]{64}$ ]]; then
  echo "deploy-fe: expected 64-hex sha256 digest" >&2
  exit 2
fi

ACTUAL_SHA256="$(sha256sum "$BINARY" | awk '{print $1}')"
ACTUAL_SHA256="${ACTUAL_SHA256,,}"
if [ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]; then
  echo "deploy-fe: sha256 mismatch (expected $EXPECTED_SHA256, got $ACTUAL_SHA256)" >&2
  exit 1
fi

PROBE_URL="$(resolve_fe_probe_url)"

RELEASES_DIR="$DEPLOY_ROOT/releases"
CURRENT="$DEPLOY_ROOT/current"
PREVIOUS="$DEPLOY_ROOT/previous"
mkdir -p "$RELEASES_DIR"

if [ "${ZAKO_DEPLOY_LOCK_HELD:-0}" != "1" ]; then
  exec 9>"$DEPLOY_ROOT/.deploy.lock"
  if ! flock -n 9; then
    echo "deploy-fe: another deploy or rollback is in progress" >&2
    exit 1
  fi
  export ZAKO_DEPLOY_LOCK_HELD=1
fi

TARGET_DIR="$RELEASES_DIR/$REVISION"
STAGE_DIR="$(mktemp -d "$RELEASES_DIR/.stage-${REVISION}.XXXXXX")"
trap 'rm -rf "$STAGE_DIR"' EXIT

install -m 0755 "$BINARY" "$STAGE_DIR/zako-fe"
printf '%s  zako-fe\n' "$ACTUAL_SHA256" > "$STAGE_DIR/SHA256SUMS"
printf '%s\n' "$REVISION" > "$STAGE_DIR/REVISION"

if [ -d "$TARGET_DIR" ]; then
  OLD_DIR="$RELEASES_DIR/.replaced-${REVISION}.$$"
  mv "$TARGET_DIR" "$OLD_DIR"
  mv "$STAGE_DIR" "$TARGET_DIR"
  rm -rf "$OLD_DIR"
else
  mv "$STAGE_DIR" "$TARGET_DIR"
fi
trap - EXIT

PREV_TARGET=""
if [ -L "$CURRENT" ] || [ -e "$CURRENT" ]; then
  PREV_TARGET="$(readlink -f "$CURRENT" 2>/dev/null || true)"
fi

if [ "$NO_RESTART" -eq 0 ] && [ -n "$PREV_TARGET" ] && [ "$PREV_TARGET" != "$TARGET_DIR" ]; then
  atomic_symlink "$PREV_TARGET" "$PREVIOUS"
fi

atomic_symlink "$TARGET_DIR" "$CURRENT"
echo "[deploy-fe] staged $REVISION ($ACTUAL_SHA256) -> $CURRENT"

if [ "$NO_RESTART" -eq 1 ]; then
  exit 0
fi

trigger_rollback() {
  local reason="$1"
  echo "[deploy-fe] $reason; restoring previous release" >&2
  if ZAKO_FE_DEPLOY_ROOT="$DEPLOY_ROOT" \
     ZAKO_FE_SERVICE="$SERVICE" \
     SYSTEMCTL="${SYSTEMCTL_CMD[*]}" \
     ZAKO_FE_HEALTH_PROBE="$CUSTOM_HEALTH_PROBE" \
     ZAKO_FE_HEALTH_ATTEMPTS="$HEALTH_ATTEMPTS" \
     ZAKO_FE_HEALTH_INTERVAL="$HEALTH_INTERVAL" \
     "$SELF_DIR/rollback-fe.sh" --reason "$reason"; then
    exit 1
  else
    echo "[deploy-fe] ROLLBACK FAILED ($reason)" >&2
    exit 3
  fi
}

if ! "${SYSTEMCTL_CMD[@]}" restart "$SERVICE"; then
  trigger_rollback "restart-failed"
fi

if ! "${SYSTEMCTL_CMD[@]}" is-active --quiet "$SERVICE"; then
  trigger_rollback "service-not-active"
fi

for (( i=1; i<=HEALTH_ATTEMPTS; i++ )); do
  if run_health_probe; then
    echo "[deploy-fe] healthy ($PROBE_URL) on attempt $i/$HEALTH_ATTEMPTS"
    exit 0
  fi
  sleep "$HEALTH_INTERVAL"
done

trigger_rollback "health-probe-failed"
