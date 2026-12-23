#!/usr/bin/env bash
# Atomic rollback helper for zako-worker releases.
set -euo pipefail

DEPLOY_ROOT="${ZAKO_DEPLOY_ROOT:-$HOME/.local/share/zako-worker}"
SERVICE="${ZAKO_WORKER_SERVICE:-zako-worker.service}"
SYSTEMCTL="${SYSTEMCTL:-systemctl}"
HEALTH_ATTEMPTS="${ZAKO_HEALTH_ATTEMPTS:-20}"
HEALTH_INTERVAL="${ZAKO_HEALTH_INTERVAL:-2}"
CUSTOM_HEALTH_PROBE="${ZAKO_HEALTH_PROBE:-}"
REASON="manual"
TO_DIR=""

read -r -a SYSTEMCTL_CMD <<< "$SYSTEMCTL"
if [ "${SYSTEMCTL_CMD[0]}" = "systemctl" ] || [ "${SYSTEMCTL_CMD[0]}" = "/usr/bin/systemctl" ] || [ "${SYSTEMCTL_CMD[0]}" = "/bin/systemctl" ]; then
  if [[ ! " ${SYSTEMCTL_CMD[*]} " =~ " --user " ]] && [[ ! " ${SYSTEMCTL_CMD[*]} " =~ " --system " ]]; then
    SYSTEMCTL_CMD+=(--user)
  fi
fi

while [ "$#" -gt 0 ]; do
  case "$1" in
    --deploy-root) DEPLOY_ROOT="${2:-}"; shift 2 ;;
    --to) TO_DIR="${2:-}"; shift 2 ;;
    --reason) REASON="${2:-manual}"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--deploy-root <dir>] [--to <dir>] [--reason <text>]" >&2; exit 0 ;;
    *) echo "rollback-worker: unknown arg: $1" >&2; exit 2 ;;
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

read_env_key() {
  local key="$1" file="$2"
  [ -r "$file" ] || return 0
  awk -F= -v k="$key" '$1 == k {sub(/^[^=]*=/,""); val=$0} END{print val}' "$file"
}

resolve_worker_probe_url() {
  local host="${ZAKO_HOST:-}" port="${ZAKO_PORT:-}"
  local f
  for f in "${ZAKO_WORKER_ENV_FILE:-$HOME/.config/zako/worker.env}" "$HOME/.local/share/zako-cluster-release/worker.env"; do
    [ -z "$host" ] && host="$(read_env_key ZAKO_HOST "$f")"
    [ -z "$port" ] && port="$(read_env_key ZAKO_PORT "$f")"
  done
  host="$(strip_quotes "${host:-127.0.0.1}")"
  port="$(strip_quotes "${port:-8989}")"
  host="${host#[}"; host="${host%]}"
  if [[ ! "$host" =~ ^[A-Za-z0-9.:_-]+$ ]]; then
    echo "rollback-worker: invalid ZAKO_HOST value: $host" >&2
    return 1
  fi
  if [[ ! "$port" =~ ^[0-9]+$ ]] || (( port < 1 || port > 65535 )); then
    echo "rollback-worker: invalid ZAKO_PORT value: $port" >&2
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
  local rev="$1" bin="$2"
  if [ -n "$CUSTOM_HEALTH_PROBE" ]; then
    ZAKO_PROBE_REVISION="$rev" ZAKO_PROBE_BINARY="$bin" bash -c "$CUSTOM_HEALTH_PROBE" >/dev/null 2>&1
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

atomic_write() {
  local file="$1" content="$2"
  local tmp="${file}.tmp.$$"
  printf '%s\n' "$content" > "$tmp"
  mv -f "$tmp" "$file"
}

mkdir -p "$DEPLOY_ROOT"
if [ "${ZAKO_DEPLOY_LOCK_HELD:-0}" != "1" ]; then
  exec 9>"$DEPLOY_ROOT/.deploy.lock"
  if ! flock -n 9; then
    echo "rollback-worker: another deploy or rollback is in progress" >&2
    exit 1
  fi
  export ZAKO_DEPLOY_LOCK_HELD=1
fi

CURRENT="$DEPLOY_ROOT/current"
PREVIOUS="$DEPLOY_ROOT/previous"
REV_FILE="$DEPLOY_ROOT/revision"

if [ -n "$TO_DIR" ]; then
  PREV_TARGET="$(readlink -f "$TO_DIR" 2>/dev/null || true)"
else
  if [ ! -L "$PREVIOUS" ] && [ ! -f "$PREVIOUS" ]; then
    echo "[rollback-worker] no previous release to restore ($PREVIOUS)" >&2
    exit 1
  fi
  if [ -L "$PREVIOUS" ]; then
    PREV_TARGET="$(readlink -f "$PREVIOUS" 2>/dev/null || true)"
  else
    PREV_TARGET="$(head -n1 "$PREVIOUS" | tr -d '\r\n')"
  fi
fi

PREV_BIN="$PREV_TARGET/zako-worker"
if [ -z "$PREV_TARGET" ] || [ ! -x "$PREV_BIN" ]; then
  echo "[rollback-worker] target binary missing or not executable: $PREV_BIN" >&2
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
    echo "[rollback-worker] digest mismatch for $PREV_BIN: expected $EXPECTED_SHA got $ACTUAL_SHA" >&2
    exit 1
  fi
fi

PREV_REV="$(basename "$PREV_TARGET")"
if [ -f "$PREV_TARGET/REVISION" ]; then
  PREV_REV="$(head -n1 "$PREV_TARGET/REVISION" | tr -d '\r\n')"
fi

atomic_symlink "$PREV_TARGET" "$CURRENT"
atomic_write "$REV_FILE" "$PREV_REV"
PROBE_URL="$(resolve_worker_probe_url)"

if ! "${SYSTEMCTL_CMD[@]}" restart "$SERVICE"; then
  echo "[rollback-worker] service restart failed after restoring $PREV_TARGET ($REASON)" >&2
  exit 1
fi

if [ -z "$CUSTOM_HEALTH_PROBE" ] && ! "${SYSTEMCTL_CMD[@]}" is-active --quiet "$SERVICE"; then
  echo "[rollback-worker] service not active after restoring $PREV_TARGET ($REASON)" >&2
  exit 1
fi

for (( i=1; i<=HEALTH_ATTEMPTS; i++ )); do
  if run_health_probe "$PREV_REV" "$PREV_BIN"; then
    echo "[rollback-worker] restored $PREV_TARGET and healthy ($PROBE_URL) ($REASON)"
    exit 0
  fi
  sleep "$HEALTH_INTERVAL"
done

echo "[rollback-worker] health probe failed after restoring $PREV_TARGET ($REASON)" >&2
exit 1
