#!/usr/bin/env bash
# Stage a revision-bound zako-worker binary, restart the user service, and
# keep the candidate only if it stays healthy.
#
#   deploy/deploy-worker.sh --revision <rev> --binary <path> --sha256 <digest>
#
# Layout (override ZAKO_DEPLOY_ROOT):
#   $ZAKO_DEPLOY_ROOT/releases/<rev>/zako-worker   immutable release binary
#   $ZAKO_DEPLOY_ROOT/current -> releases/<rev>    what the service runs
#   $ZAKO_DEPLOY_ROOT/previous                    rollback target
#   $ZAKO_DEPLOY_ROOT/revision                    last persisted revision
#
# Every external control is overridable so the flow can be simulated:
#   SYSTEMCTL, ZAKO_HEALTH_PROBE, ZAKO_HEALTH_ATTEMPTS, ZAKO_HEALTH_INTERVAL
set -euo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_ROOT="${ZAKO_DEPLOY_ROOT:-$HOME/.local/share/zako-worker}"
RELEASES="$DEPLOY_ROOT/releases"
CURRENT="$DEPLOY_ROOT/current"
PREVIOUS="$DEPLOY_ROOT/previous"
REVISION_FILE="$DEPLOY_ROOT/revision"
SERVICE="${ZAKO_WORKER_SERVICE:-zako-worker.service}"
SYSTEMCTL="${SYSTEMCTL:-systemctl}"
HEALTH_PROBE="${ZAKO_HEALTH_PROBE:-curl -fsS --max-time 2 http://127.0.0.1:8989/health}"
HEALTH_ATTEMPTS="${ZAKO_HEALTH_ATTEMPTS:-10}"
HEALTH_INTERVAL="${ZAKO_HEALTH_INTERVAL:-1}"

REVISION=""
BINARY=""
DIGEST=""

usage() {
    echo "usage: $0 --revision <rev> --binary <path> --sha256 <hex digest>" >&2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --revision) REVISION="${2:-}"; shift 2 ;;
        --binary) BINARY="${2:-}"; shift 2 ;;
        --sha256) DIGEST="${2:-}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "deploy-worker: unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

if [[ -z "$REVISION" || -z "$BINARY" || -z "$DIGEST" ]]; then
    usage
    exit 2
fi
if [[ ! "$REVISION" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "deploy-worker: invalid revision name: $REVISION" >&2
    exit 2
fi
if [[ ! -r "$BINARY" ]]; then
    echo "deploy-worker: binary not readable: $BINARY" >&2
    exit 2
fi
if ! command -v sha256sum >/dev/null 2>&1; then
    echo "deploy-worker: sha256sum is required" >&2
    exit 2
fi

actual="$(sha256sum "$BINARY" | awk '{print $1}')"
if [[ "$actual" != "$DIGEST" ]]; then
    echo "deploy-worker: digest mismatch for $BINARY: expected $DIGEST, got $actual" >&2
    exit 1
fi

restart_service() {
    "$SYSTEMCTL" --user restart "$SERVICE"
}

probe_health() {
    local release="$1" rev="$2" attempt
    for ((attempt = 1; attempt <= HEALTH_ATTEMPTS; attempt++)); do
        if ZAKO_PROBE_REVISION="$rev" ZAKO_PROBE_BINARY="$release/zako-worker" \
            bash -c "$HEALTH_PROBE"; then
            return 0
        fi
        if ((attempt < HEALTH_ATTEMPTS)); then
            sleep "$HEALTH_INTERVAL"
        fi
    done
    return 1
}

prev=""
if [[ -L "$CURRENT" ]]; then
    prev="$(readlink "$CURRENT")"
fi

mkdir -p "$RELEASES"
staging="$RELEASES/.staging.$$"
rm -rf "$staging"
mkdir -p "$staging"
trap 'rm -rf "$staging"' EXIT

install -m 0755 "$BINARY" "$staging/zako-worker"
printf '%s\n' "$DIGEST" > "$staging/SHA256"
printf '%s\n' "$REVISION" > "$staging/REVISION"

target="$RELEASES/$REVISION"
if [[ -e "$target" ]]; then
    staged_digest="$(cat "$target/SHA256" 2>/dev/null || true)"
    if [[ "$staged_digest" != "$DIGEST" ]]; then
        echo "deploy-worker: release $REVISION already exists with a different digest" >&2
        exit 1
    fi
else
    mv "$staging" "$target"
fi

if [[ -n "$prev" && -x "$prev/zako-worker" ]]; then
    printf '%s\n' "$prev" > "$PREVIOUS"
fi

ln -sfn "$target" "$CURRENT.tmp"
mv -Tf "$CURRENT.tmp" "$CURRENT"
printf '%s\n' "$REVISION" > "$REVISION_FILE"

if ! restart_service; then
    echo "deploy-worker: service restart failed; restoring previous release" >&2
    "$SELF_DIR/rollback-worker.sh" --reason restart-failed || true
    exit 1
fi

if ! probe_health "$target" "$REVISION"; then
    echo "deploy-worker: revision $REVISION failed its health probe; restoring previous release" >&2
    "$SELF_DIR/rollback-worker.sh" --reason health-failed || true
    exit 1
fi

echo "deploy-worker: revision $REVISION is staged at $target and healthy"
