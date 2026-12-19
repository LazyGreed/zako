#!/usr/bin/env bash
# Atomic rollback for zako-fe to previous symlink.
set -euo pipefail
DEPLOY_ROOT="${ZAKO_FE_DEPLOY_ROOT:-$HOME/.local/share/zako-fe}"
[ -L "$DEPLOY_ROOT/previous" ] || { echo "No previous release at $DEPLOY_ROOT/previous" >&2; exit 1; }
target="$(readlink -f "$DEPLOY_ROOT/previous")"
ln -sfn "$target" "$DEPLOY_ROOT/current.next"
mv -Tf "$DEPLOY_ROOT/current.next" "$DEPLOY_ROOT/current"
systemctl --user restart zako-fe.service
systemctl --user is-active --quiet zako-fe.service
echo "[rollback-fe] rolled back to $target"
