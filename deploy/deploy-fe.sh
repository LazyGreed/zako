#!/usr/bin/env bash
# Atomic, SHA-256 digest-verified release deployer for zako-fe.
set -euo pipefail

DEPLOY_ROOT="${ZAKO_FE_DEPLOY_ROOT:-$HOME/.local/share/zako-fe}"
REVISION=""
BINARY=""
EXPECTED_SHA256=""
NO_RESTART=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --revision) REVISION="$2"; shift 2 ;;
    --binary) BINARY="$2"; shift 2 ;;
    --sha256) EXPECTED_SHA256="$2"; shift 2 ;;
    --deploy-root) DEPLOY_ROOT="$2"; shift 2 ;;
    --no-restart) NO_RESTART=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

[ -n "$REVISION" ] && [ -f "$BINARY" ] && [ -n "$EXPECTED_SHA256" ] || {
  echo "Usage: $0 --revision <rev> --binary <path> --sha256 <hex> [--deploy-root <dir>] [--no-restart]" >&2
  exit 2
}

actual_sha="$(sha256sum "$BINARY" | cut -d' ' -f1)"
if [ "$actual_sha" != "$EXPECTED_SHA256" ]; then
  echo "SHA-256 mismatch: expected $EXPECTED_SHA256, got $actual_sha" >&2
  exit 1
fi

rel_dir="$DEPLOY_ROOT/releases/$REVISION"
mkdir -p "$rel_dir"
install -m 0755 "$BINARY" "$rel_dir/zako-fe.tmp"
mv -f "$rel_dir/zako-fe.tmp" "$rel_dir/zako-fe"
printf '%s  zako-fe\n' "$actual_sha" > "$rel_dir/SHA256SUMS"

if [ -L "$DEPLOY_ROOT/current" ]; then
  prev="$(readlink -f "$DEPLOY_ROOT/current")"
  ln -sfn "$prev" "$DEPLOY_ROOT/previous"
fi
ln -sfn "$rel_dir" "$DEPLOY_ROOT/current.next"
mv -Tf "$DEPLOY_ROOT/current.next" "$DEPLOY_ROOT/current"
echo "[deploy-fe] staged $REVISION ($actual_sha) -> $DEPLOY_ROOT/current"

if [ "$NO_RESTART" -eq 0 ]; then
  systemctl --user restart zako-fe.service
  systemctl --user is-active --quiet zako-fe.service
  echo "[deploy-fe] zako-fe.service active"
fi
