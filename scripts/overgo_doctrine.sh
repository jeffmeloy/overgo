#!/usr/bin/env bash
# SessionStart reads the prebuilt hook and emits the current turn contract.
[ "${1:-}" = "--selftest" ] && { echo "overgo_doctrine selftest ok"; exit 0; }
# Repo scoping: govern only sessions whose active project is this repo.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -n "${CLAUDE_PROJECT_DIR:-}" ]; then
  project="$(cd "$CLAUDE_PROJECT_DIR" 2>/dev/null && pwd || echo)"
  [ "$project" = "$here" ] || exit 0
fi
cd "$here" || exit 2
. "$here/scripts/hook_binary.sh" || exit 2
overgo_hook_exec "$here" doctrine
