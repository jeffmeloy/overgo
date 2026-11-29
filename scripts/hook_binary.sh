# Shared binary resolution for hook adapters under scripts/.
# Uses one name per binary on each system: bin/<name>.exe on Windows, bin/<name> elsewhere.

overgo_hook_ext() {
  case "${OSTYPE:-}" in
    msys*|cygwin*|win32*) echo ".exe"; return ;;
    linux*|darwin*|freebsd*|openbsd*|netbsd*) echo ""; return ;;
  esac
  case "$(uname -s 2>/dev/null || true)" in
    MINGW*|MSYS*|CYGWIN*) echo ".exe" ;;
    *) echo "" ;;
  esac
}

overgo_hook_bin() {
  local repo="$1" name="$2"
  printf '%s/bin/%s%s\n' "$repo" "$name" "$(overgo_hook_ext)"
}

overgo_hook_build() {
  local repo="$1" name="$2" pkg="$3"
  local bin
  bin="$(overgo_hook_bin "$repo" "$name")"
  mkdir -p "$repo/bin" 2>/dev/null || true
  (cd "$repo" && "${OVERGO_GO:-go}" build -o "$bin" "$pkg") >/dev/null 2>&1
}

overgo_hook_exec() {
  local repo="$1" name="$2" pkg="$3" subcmd="$4" rebuild="${5:-1}"
  local bin
  bin="$(overgo_hook_bin "$repo" "$name")"
  if [ "$rebuild" = "1" ] || [ ! -x "$bin" ]; then
    overgo_hook_build "$repo" "$name" "$pkg" || true
  fi
  if [ -x "$bin" ]; then
    exec "$bin" "$subcmd"
  fi
  if command -v "${OVERGO_GO:-go}" >/dev/null 2>&1; then
    (cd "$repo" && "${OVERGO_GO:-go}" run "$pkg" "$subcmd") && exit 0
  fi
  echo "overgo $name: $bin is unavailable and build failed; hook $subcmd is OFF" >&2
  exit 0
}
