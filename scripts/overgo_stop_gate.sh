#!/usr/bin/env bash
# Stop may refuse a turn that leaves work orphaned.
[ "${1:-}" = "--selftest" ] && { echo "overgo_stop_gate selftest ok"; exit 0; }
# Repo scoping: govern only sessions whose active project is this repo.
# CLAUDE_PROJECT_DIR is the harness-typed signal (probe 2026-08-16: populated).
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -n "${CLAUDE_PROJECT_DIR:-}" ]; then
  project="$(cd "$CLAUDE_PROJECT_DIR" 2>/dev/null && pwd || echo)"
  [ "$project" = "$here" ] || exit 0
fi
cd "$here" || exit 2
. "$here/scripts/hook_binary.sh" || exit 2
overgo_hook_exec "$here" stop
