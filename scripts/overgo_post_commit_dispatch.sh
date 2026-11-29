#!/usr/bin/env bash
# Thin hook adapter -> cmd/loophook (Go owns the logic). PostToolUse:
# re-baselines the turn-dirt snapshot at gate-commit boundaries so the Stop
# gate's orphan check measures only post-commit work.
[ "${1:-}" = "--selftest" ] && { echo "overgo_post_commit_dispatch selftest ok"; exit 0; }
# Repo scoping: govern only sessions whose active project is this repo.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -n "${CLAUDE_PROJECT_DIR:-}" ]; then
  project="$(cd "$CLAUDE_PROJECT_DIR" 2>/dev/null && pwd || echo)"
  [ "$project" = "$here" ] || exit 0
fi
cd "$here" || exit 0
. "$here/scripts/hook_binary.sh"
overgo_hook_exec "$here" loophook ./cmd/loophook post-commit 1
