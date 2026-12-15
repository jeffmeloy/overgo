# Session adapters only read the generation published by loop -prepare-hooks.
# A measurement must never have to compete with a compiler started by a hook.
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

overgo_hook_exec() {
  local repo="$1" op="$2" common trunk revision key slot guard hook loop exe expected actual current
  local -a args=()
  # Linked checkouts share the tools prepared by loop in the main checkout.
  # Keep the process in the caller's checkout for the operation itself.
  if [[ -e "$repo/.git" ]] &&
      common="$(git -C "$repo" rev-parse --path-format=absolute --git-common-dir)" &&
      [[ "$common" == */.git ]] && trunk="${common%/.git}" &&
      [[ -f "$trunk/bin/hooks.ready" ]] &&
      read -r revision key slot guard hook loop < "$trunk/bin/hooks.ready" &&
      [[ "$slot" == hooks-a || "$slot" == hooks-b ]]; then
    case "$op" in
      guard) exe=guard; expected="$guard" ;;
      status) exe=loop; expected="$loop"; args=(-status) ;;
      repair) exe=loop; expected="$loop"; args=(-prepare-hooks) ;;
      *) exe=loophook; expected="$hook"; args=("$op") ;;
    esac
    exe="$trunk/bin/$slot/$exe$(overgo_hook_ext)"
    if [[ -x "$exe" && -f "$exe" && ! -L "$exe" && ! -L "$trunk/bin/$slot" ]] &&
        current="$(git -C "$trunk" rev-parse HEAD)" &&
        [[ "$current" == "$revision" || "$op" == repair || "$op" == status ]] &&
        actual="$(git -C "$trunk" hash-object --no-filters "$exe")" && [[ "$expected" == "$actual" ]]; then
      "$exe" "${args[@]}"
      return $?
    fi
  fi
  echo "overgo $op: unavailable or stale. Run bash scripts/hook_binary.sh repair. For initial setup on a quiet machine run go run ./cmd/loop -prepare-hooks." >&2
  case "$op" in
    session-end|post-commit|doctrine) return 0 ;;
    *) return 2 ;;
  esac
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 2
  cd "$repo" || exit 2
  case "${1:-}" in
    status|repair) overgo_hook_exec "$repo" "$1" ;;
    *) echo "usage: bash scripts/hook_binary.sh status|repair" >&2; exit 2 ;;
  esac
fi
