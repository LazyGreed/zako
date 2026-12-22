#!/usr/bin/env bash
# Atomic staged release deploy for zako-worker with digest verification,
# health probe, and automatic rollback on failure.
set -euo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_ROOT="${ZAKO_DEPLOY_ROOT:-$HOME/.local/share/zako-worker}"
SERVICE="${ZAKO_WORKER_SERVICE:-zako-worker.service}"
SYSTEMCTL="${SYSTEMCTL:-systemctl}"
HEALTH_ATTEMPTS="${ZAKO_HEALTH_ATTEMPTS:-20}"
HEALTH_INTERVAL="${ZAKO_HEALTH_INTERVAL:-2}"
CUSTOM_HEALTH_PROBE="${ZAKO_HEALTH_PROBE:-}"
REVISION=""
BINARY=""
EXPECTED_SHA256=""
NO_RESTART=0

read -r -a SYSTEMCTL_CMD <<< "$SYSTEMCTL"
if [[ "${SYSTEMCTL_CMD[0]}" == "systemctl" || "${SYSTEMCTL_CMD[0]}" == */systemctl ]]; then
  if [ "${SYSTEMCTL_CMD[0]}" = "systemctl" ] || [ "${SYSTEMCTL_CMD[0]}" = "/usr/bin/systemctl" ] || [ "${SYSTEMCTL_CMD[0]}" = "/bin/systemctl" ]; then
    if [[ ! " ${SYSTEMCTL_CMD[*]} " =~ " --user " ]] && [[ ! " ${SYSTEMCTL_CMD[*]} " =~ " --system " ]]; then
      SYSTEMCTL_CMD+=(--user)
    fi
  fi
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
    echo "deploy-worker: invalid ZAKO_HOST value: $host" >&2
    return 1
  fi
  if [[ ! "$port" =~ ^[0-9]+$ ]] || (( port < 1 || port > 65535 )); then
    echo "deploy-worker: invalid ZAKO_PORT value: $port" >&2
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

while [ "$#" -gt 0 ]; do
  case "$1" in
    --revision) REVISION="${2:-}"; shift 2 ;;
    --binary) BINARY="${2:-}"; shift 2 ;;
    --sha256) EXPECTED_SHA256="${2:-}"; shift 2 ;;
    --deploy-root) DEPLOY_ROOT="${2:-}"; shift 2 ;;
    --no-restart) NO_RESTART=1; shift ;;
    -h|--help)
      echo "Usage: $0 --revision <rev> --binary <path> --sha256 <hex64> [--deploy-root <dir>] [--no-restart]" >&2
      exit 0
      ;;
    *) echo "deploy-worker: unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$REVISION" ] || [ -z "$BINARY" ] || [ -z "$EXPECTED_SHA256" ]; then
  echo "deploy-worker: --revision, --binary, and --sha256 are required" >&2
  exit 2
fi

if [ "$REVISION" = "." ] || [ "$REVISION" = ".." ] || [[ ! "$REVISION" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "deploy-worker: invalid revision: $REVISION" >&2
  exit 2
fi

if [ ! -f "$BINARY" ]; then
  echo "deploy-worker: binary not found: $BINARY" >&2
  exit 2
fi

ACTUAL_SHA256="$(sha256sum "$BINARY" | awk '{print $1}')"
if [ "${ACTUAL_SHA256,,}" != "${EXPECTED_SHA256,,}" ]; then
  echo "deploy-worker: digest mismatch: expected $EXPECTED_SHA256 got $ACTUAL_SHA256" >&2
  exit 2
fi

RELEASES_DIR="$DEPLOY_ROOT/releases"
CURRENT="$DEPLOY_ROOT/current"
PREVIOUS="$DEPLOY_ROOT/previous"
REV_FILE="$DEPLOY_ROOT/revision"

mkdir -p "$RELEASES_DIR"
exec 9>"$DEPLOY_ROOT/.deploy.lock"
if ! flock -n 9; then
  echo "deploy-worker: another deploy or rollback is in progress" >&2
  exit 1
fi
export ZAKO_DEPLOY_LOCK_HELD=1

TARGET_DIR="$RELEASES_DIR/$REVISION"
if [ -d "$TARGET_DIR" ]; then
  if [ -f "$TARGET_DIR/zako-worker" ]; then
    EXISTING_SHA="$(sha256sum "$TARGET_DIR/zako-worker" | awk '{print $1}')"
    if [ "${EXISTING_SHA,,}" != "${ACTUAL_SHA256,,}" ]; then
      echo "deploy-worker: release $REVISION already exists with different binary digest" >&2
      exit 2
    fi
  else
    echo "deploy-worker: release $REVISION already exists" >&2
    exit 2
  fi
else
  STAGE_DIR="$(mktemp -d "$RELEASES_DIR/.stage-${REVISION}.XXXXXX")"
  trap 'rm -rf "$STAGE_DIR"' EXIT
  install -m 0755 "$BINARY" "$STAGE_DIR/zako-worker"
  printf '%s\n' "$ACTUAL_SHA256" > "$STAGE_DIR/SHA256"
  printf '%s  zako-worker\n' "$ACTUAL_SHA256" > "$STAGE_DIR/SHA256SUMS"
  printf '%s\n' "$REVISION" > "$STAGE_DIR/REVISION"
  mv "$STAGE_DIR" "$TARGET_DIR"
  trap - EXIT
fi

PREV_TARGET=""
if [ -L "$CURRENT" ] || [ -e "$CURRENT" ]; then
  PREV_TARGET="$(readlink -f "$CURRENT" 2>/dev/null || true)"
fi

OLD_PREV_CONTENT=""
HAD_OLD_PREV=0
if [ -L "$PREVIOUS" ]; then
  OLD_PREV_CONTENT="$(readlink -f "$PREVIOUS" 2>/dev/null || true)"
  HAD_OLD_PREV=1
elif [ -f "$PREVIOUS" ]; then
  OLD_PREV_CONTENT="$(cat "$PREVIOUS" 2>/dev/null || true)"
  HAD_OLD_PREV=1
fi

if [ "$NO_RESTART" -eq 0 ] && [ -n "$PREV_TARGET" ] && [ "$PREV_TARGET" != "$TARGET_DIR" ]; then
  rm -f "$PREVIOUS"
  atomic_write "$PREVIOUS" "$PREV_TARGET"
fi

atomic_symlink "$TARGET_DIR" "$CURRENT"
atomic_write "$REV_FILE" "$REVISION"
echo "[deploy-worker] staged $REVISION ($ACTUAL_SHA256) -> $CURRENT"

if [ "$NO_RESTART" -eq 1 ]; then
  exit 0
fi

PROBE_URL="$(resolve_worker_probe_url)"

restore_old_previous() {
  if [ "$HAD_OLD_PREV" -eq 1 ] && [ -n "$OLD_PREV_CONTENT" ]; then
    rm -f "$PREVIOUS"
    atomic_write "$PREVIOUS" "$OLD_PREV_CONTENT"
  else
    rm -f "$PREVIOUS"
  fi
}

trigger_rollback() {
  local reason="$1"
  echo "[deploy-worker] $reason; restoring previous release" >&2
  if [ -z "$PREV_TARGET" ]; then
    rm -f "$CURRENT" "$REV_FILE" "$PREVIOUS"
    echo "[rollback-worker] no previous release to restore ($PREVIOUS)" >&2
    exit 1
  fi
  if ZAKO_DEPLOY_ROOT="$DEPLOY_ROOT" \
     ZAKO_WORKER_SERVICE="$SERVICE" \
     SYSTEMCTL="${SYSTEMCTL_CMD[*]}" \
     ZAKO_HEALTH_PROBE="$CUSTOM_HEALTH_PROBE" \
     ZAKO_HEALTH_ATTEMPTS="$HEALTH_ATTEMPTS" \
     ZAKO_HEALTH_INTERVAL="$HEALTH_INTERVAL" \
     "$SELF_DIR/rollback-worker.sh" --reason "$reason"; then
    restore_old_previous
    exit 1
  else
    echo "[deploy-worker] ROLLBACK FAILED ($reason)" >&2
    exit 3
  fi
}

if ! "${SYSTEMCTL_CMD[@]}" restart "$SERVICE"; then
  trigger_rollback "restart-failed"
fi

if [ -z "$CUSTOM_HEALTH_PROBE" ] && ! "${SYSTEMCTL_CMD[@]}" is-active --quiet "$SERVICE"; then
  trigger_rollback "service-not-active"
fi

for (( i=1; i<=HEALTH_ATTEMPTS; i++ )); do
  if run_health_probe "$REVISION" "$TARGET_DIR/zako-worker"; then
    echo "[deploy-worker] healthy ($PROBE_URL) on attempt $i/$HEALTH_ATTEMPTS"
    exit 0
  fi
  sleep "$HEALTH_INTERVAL"
done

trigger_rollback "health-probe-failed"
