#!/usr/bin/env bash
# Thin hook adapter -> cmd/loophook (Go owns the logic). SessionStart: builds the
# guard and hook binaries fresh for the session, then emits the overgo turn
# contract + the dispatched step.
[ "${1:-}" = "--selftest" ] && { echo "overgo_doctrine selftest ok"; exit 0; }
# Repo scoping: govern only sessions whose active project is this repo.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -n "${CLAUDE_PROJECT_DIR:-}" ]; then
  project="$(cd "$CLAUDE_PROJECT_DIR" 2>/dev/null && pwd || echo)"
  [ "$project" = "$here" ] || exit 0
fi
cd "$here" || exit 0
. "$here/scripts/hook_binary.sh"
guard_bin="$(overgo_hook_bin "$here" guard)"
overgo_hook_build "$here" guard ./cmd/guard || echo "overgo doctrine: WARNING $guard_bin build failed; shell guard is OFF" >&2
overgo_hook_exec "$here" loophook ./cmd/loophook doctrine 1
