#!/usr/bin/env bash
# PreToolUse runs the verified guard. A missing guard cannot authorize a write.
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 2
if [ -n "${CLAUDE_PROJECT_DIR:-}" ]; then
  project="$(cd "$CLAUDE_PROJECT_DIR" 2>/dev/null && pwd)" || exit 2
  [ "$project" = "$repo" ] || exit 0
fi
. "$repo/scripts/hook_binary.sh" || exit 2
overgo_hook_exec "$repo" guard
