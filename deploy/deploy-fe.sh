#!/usr/bin/env bash
# Atomic, SHA-256 digest-verified release deployer for zako-fe.
# Stages into a temporary directory, validates the revision name, keeps the
# previous symlink intact on same-revision redeploys, probes /health after
# restart, and automatically rolls back via rollback-fe.sh on failure.
set -euo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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
REVISION=""
BINARY=""
EXPECTED_SHA256=""
NO_RESTART=0

usage() {
  echo "Usage: $0 --revision <rev> --binary <path> --sha256 <hex> [--deploy-root <dir>] [--no-restart]" >&2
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
if [[ ! "$REVISION" =~ ^[A-Za-z0-9._-]+$ ]] || [[ "$REVISION" =~ ^\.+$ ]]; then
  echo "deploy-fe: invalid revision name: $REVISION" >&2
  exit 2
fi
if ! command -v sha256sum >/dev/null 2>&1; then
  echo "deploy-fe: sha256sum is required" >&2
  exit 2
fi

EXPECTED_SHA256="${EXPECTED_SHA256,,}"

actual_sha="$(sha256sum "$BINARY" | awk '{print $1}')"
if [ "${actual_sha,,}" != "$EXPECTED_SHA256" ]; then
  echo "deploy-fe: SHA-256 mismatch: expected $EXPECTED_SHA256, got $actual_sha" >&2
  exit 1
fi

EXPECTED_SHA256="${EXPECTED_SHA256,,}"
if [[ ! "$EXPECTED_SHA256" =~ ^[0-9a-f]{64}$ ]]; then
  echo "deploy-fe: invalid SHA-256 digest (expected 64 hex chars)" >&2
  exit 2
fi
mkdir -p "$DEPLOY_ROOT"
exec {LOCK_FD}>"$DEPLOY_ROOT/.deploy.lock"
flock -n "$LOCK_FD" || { echo "deploy-fe: another deploy/rollback is already running for $DEPLOY_ROOT" >&2; exit 1; }
export ZAKO_DEPLOY_LOCK_HELD=1
RELEASES="$DEPLOY_ROOT/releases" 
CURRENT="$DEPLOY_ROOT/current"
PREVIOUS="$DEPLOY_ROOT/previous"

prev=""
if [ -L "$CURRENT" ]; then
  prev="$(readlink -f "$CURRENT" 2>/dev/null || readlink "$CURRENT")"
fi
prior_previous=""
if [ -L "$PREVIOUS" ]; then
  prior_previous="$(readlink -f "$PREVIOUS" 2>/dev/null || readlink "$PREVIOUS")"
fi

probe_health() {
  local release="$1" rev="$2" attempt
  for ((attempt = 1; attempt <= HEALTH_ATTEMPTS; attempt++)); do
    if ZAKO_PROBE_REVISION="$rev" ZAKO_PROBE_BINARY="$release/zako-fe" \
      bash -c "$HEALTH_PROBE"; then
      return 0
    fi
    if ((attempt < HEALTH_ATTEMPTS)); then
      sleep "$HEALTH_INTERVAL"
    fi
  done
  return 1
}

restore_previous_link() {
  rm -f "$PREVIOUS.next"
  if [ -n "$prior_previous" ]; then
    ln -sfn "$prior_previous" "$PREVIOUS.next"
    mv -Tf "$PREVIOUS.next" "$PREVIOUS"
  else
    rm -f "$PREVIOUS"
  fi
}

restore_on_failure() {
  local reason="$1"
  rm -f "$CURRENT.next"
  if [ -n "$prev" ] && [ -x "$prev/zako-fe" ] && [ -r "$prev/SHA256SUMS" ]; then
    if ZAKO_FE_DEPLOY_ROOT="$DEPLOY_ROOT" \
      ZAKO_FE_SERVICE="$SERVICE" \
      SYSTEMCTL="$SYSTEMCTL" \
      ZAKO_FE_HEALTH_PROBE="$HEALTH_PROBE" \
      ZAKO_FE_HEALTH_ATTEMPTS="$HEALTH_ATTEMPTS" \
      ZAKO_FE_HEALTH_INTERVAL="$HEALTH_INTERVAL" \
      "$SELF_DIR/rollback-fe.sh" --to "$prev" --reason "$reason"; then
      restore_previous_link
      echo "[deploy-fe] rollback to $(basename "$prev") succeeded ($reason)" >&2
      return 0
    fi
    echo "[deploy-fe] ROLLBACK FAILED for $prev ($reason)" >&2
    return 1
  fi
  rm -f "$CURRENT"
  if [ -n "$prev" ]; then
    ln -sfn "$prev" "$CURRENT.next"
    mv -Tf "$CURRENT.next" "$CURRENT"
  fi
  restore_previous_link
  if [ -n "$prev" ]; then
    if "$SYSTEMCTL" --user restart "$SERVICE"; then
      echo "[deploy-fe] restored prior link $prev ($reason)" >&2
      return 0
    fi
    echo "[deploy-fe] ROLLBACK FAILED: restart of restored $prev failed ($reason)" >&2
    return 1
  fi
  echo "[deploy-fe] no previous release; restored empty install state ($reason)" >&2
  return 0
}

mkdir -p "$RELEASES"
staging="$(mktemp -d "$RELEASES/.staging.XXXXXX")"
trap 'rm -rf "$staging"' EXIT

install -m 0755 "$BINARY" "$staging/zako-fe"
staged_sha="$(sha256sum "$staging/zako-fe" | awk '{print $1}')"
if [ "$staged_sha" != "$EXPECTED_SHA256" ]; then
  echo "deploy-fe: staged binary SHA-256 mismatch: expected $EXPECTED_SHA256, got $staged_sha" >&2
  exit 1
fi
printf '%s  zako-fe\n' "$staged_sha" > "$staging/SHA256SUMS"

rel_dir="$RELEASES/$REVISION"
if [ -e "$rel_dir" ]; then
  existing_expected="$(awk '$2 == "zako-fe" || $2 == "./zako-fe" { print $1; exit }' "$rel_dir/SHA256SUMS" 2>/dev/null || true)"
  existing_actual="$(sha256sum "$rel_dir/zako-fe" 2>/dev/null | awk '{print $1}' || true)"
  if [ "${existing_expected,,}" != "$EXPECTED_SHA256" ] || [ "${existing_actual,,}" != "$EXPECTED_SHA256" ]; then
    echo "deploy-fe: release $REVISION already exists with a different digest" >&2
    exit 1
  fi
else
  mv "$staging" "$rel_dir"
fi
target="$(readlink -f "$rel_dir")"

# A redeploy of the active release must not clobber the previous rollback symlink.
if [ -n "$prev" ] && [ "$prev" != "$target" ] && [ -x "$prev/zako-fe" ]; then
  ln -sfn "$prev" "$PREVIOUS.next"
  mv -Tf "$PREVIOUS.next" "$PREVIOUS"
fi

ln -sfn "$target" "$CURRENT.next"
mv -Tf "$CURRENT.next" "$CURRENT"
echo "[deploy-fe] staged $REVISION ($actual_sha) -> $CURRENT"

if [ "$NO_RESTART" -eq 0 ]; then
  if ! "$SYSTEMCTL" --user restart "$SERVICE"; then
    echo "[deploy-fe] service restart failed; restoring previous release" >&2
    if restore_on_failure restart-failed; then exit 1; else exit 3; fi
  fi
  if ! "$SYSTEMCTL" --user is-active --quiet "$SERVICE"; then
    echo "[deploy-fe] $SERVICE is not active after restart; restoring previous release" >&2
    if restore_on_failure not-active; then exit 1; else exit 3; fi
  fi
  if ! probe_health "$target" "$REVISION"; then
    echo "[deploy-fe] revision $REVISION failed health probe; restoring previous release" >&2
    if restore_on_failure health-failed; then exit 1; else exit 3; fi
  fi
  echo "[deploy-fe] $SERVICE active and healthy"
fi
