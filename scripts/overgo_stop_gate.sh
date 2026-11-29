#!/usr/bin/env bash
# Thin hook adapter -> cmd/loophook (Go owns the logic). Stop hook: exit 2 blocks
# a turn-end that orphans work, 0 allows. Never bricks the session (missing
# binary -> allow with warning).
[ "${1:-}" = "--selftest" ] && { echo "overgo_stop_gate selftest ok"; exit 0; }
# Repo scoping: govern only sessions whose active project is this repo.
# CLAUDE_PROJECT_DIR is the harness-typed signal (probe 2026-08-16: populated).
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -n "${CLAUDE_PROJECT_DIR:-}" ]; then
  project="$(cd "$CLAUDE_PROJECT_DIR" 2>/dev/null && pwd || echo)"
  [ "$project" = "$here" ] || exit 0
fi
cd "$here" || exit 0
. "$here/scripts/hook_binary.sh"
overgo_hook_exec "$here" loophook ./cmd/loophook stop 1
