#!/usr/bin/env bash
# PreToolUse safety adapter. Go owns parsing and policy; builds the platform
# guard binary under bin/ when missing and fails open with a one-line warning
# if it cannot run so a build gap never bricks a session silently.
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Repo scoping: govern only sessions whose active project is this repo.
if [ -n "${CLAUDE_PROJECT_DIR:-}" ]; then
  project="$(cd "$CLAUDE_PROJECT_DIR" 2>/dev/null && pwd || echo)"
  [ "$project" = "$repo" ] || exit 0
fi
. "$repo/scripts/hook_binary.sh"
bin="$(overgo_hook_bin "$repo" guard)"
if [ ! -x "$bin" ]; then
  overgo_hook_build "$repo" guard ./cmd/guard || true
fi
if [ ! -x "$bin" ]; then
  echo "overgo guard: $bin is unavailable and build failed; shell guard is OFF" >&2
  exit 0
fi
exec "$bin"
