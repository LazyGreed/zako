#!/usr/bin/env bash
# Restore the previously staged zako-worker release, restart the user service,
# and probe the restored binary.
#
#   deploy/rollback-worker.sh [--to <release dir>] [--reason <text>]
#
# Without --to the release recorded in $ZAKO_DEPLOY_ROOT/previous is used.
# Exits nonzero when there is nothing to restore, the restored binary fails its
# digest check, or the restarted service does not become healthy.
set -euo pipefail

DEPLOY_ROOT="${ZAKO_DEPLOY_ROOT:-$HOME/.local/share/zako-worker}"
CURRENT="$DEPLOY_ROOT/current"
PREVIOUS="$DEPLOY_ROOT/previous"
REVISION_FILE="$DEPLOY_ROOT/revision"
SERVICE="${ZAKO_WORKER_SERVICE:-zako-worker.service}"
SYSTEMCTL="${SYSTEMCTL:-systemctl}"
HEALTH_PROBE="${ZAKO_HEALTH_PROBE:-curl -fsS --max-time 2 http://127.0.0.1:8989/ready}"
HEALTH_ATTEMPTS="${ZAKO_HEALTH_ATTEMPTS:-10}"
HEALTH_INTERVAL="${ZAKO_HEALTH_INTERVAL:-1}"

TARGET=""
REASON="manual"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --to) TARGET="${2:-}"; shift 2 ;;
        --reason) REASON="${2:-}"; shift 2 ;;
        -h|--help) echo "usage: $0 [--to <release dir>] [--reason <text>]" >&2; exit 0 ;;
        *) echo "rollback-worker: unknown argument: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$DEPLOY_ROOT"
if [[ "${ZAKO_DEPLOY_LOCK_HELD:-0}" -ne 1 ]]; then
    exec {LOCK_FD}>"$DEPLOY_ROOT/.deploy.lock"
    flock -n "$LOCK_FD" || { echo "rollback-worker: another deploy/rollback is already running for $DEPLOY_ROOT" >&2; exit 1; }
fi
if [[ -z "$TARGET" ]]; then
    if [[ ! -r "$PREVIOUS" ]]; then
        echo "rollback-worker: no previous release recorded ($PREVIOUS)" >&2
        exit 1
    fi
    TARGET="$(cat "$PREVIOUS")"
fi

BINARY="$TARGET/zako-worker"
if [[ ! -x "$BINARY" ]]; then
    echo "rollback-worker: previous binary missing or not executable: $BINARY" >&2
    exit 1
fi
if [[ ! -r "$TARGET/SHA256" ]]; then
    echo "rollback-worker: previous release has no recorded digest: $TARGET/SHA256" >&2
    exit 1
fi
if ! command -v sha256sum >/dev/null 2>&1; then
    echo "rollback-worker: sha256sum is required" >&2
    exit 1
fi

expected="$(cat "$TARGET/SHA256")"
actual="$(sha256sum "$BINARY" | awk '{print $1}')"
if [[ "$actual" != "$expected" ]]; then
    echo "rollback-worker: digest mismatch for $BINARY: expected $expected, got $actual" >&2
    exit 1
fi

revision="$(cat "$TARGET/REVISION" 2>/dev/null || basename "$TARGET")"

ln -sfn "$TARGET" "$CURRENT.tmp"
mv -Tf "$CURRENT.tmp" "$CURRENT"
printf '%s\n' "$revision" > "$REVISION_FILE"

if ! "$SYSTEMCTL" --user restart "$SERVICE"; then
    echo "rollback-worker: service restart failed after restoring $revision ($REASON)" >&2
    exit 1
fi

for ((attempt = 1; attempt <= HEALTH_ATTEMPTS; attempt++)); do
    if ZAKO_PROBE_REVISION="$revision" ZAKO_PROBE_BINARY="$BINARY" \
        bash -c "$HEALTH_PROBE"; then
        echo "rollback-worker: restored $revision after $REASON and it is healthy"
        exit 0
    fi
    if ((attempt < HEALTH_ATTEMPTS)); then
        sleep "$HEALTH_INTERVAL"
    fi
done

echo "rollback-worker: restored $revision after $REASON but it is not healthy" >&2
exit 1
