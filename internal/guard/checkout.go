package guard

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/pathidentity"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
)

// heldBy is the session the hold of the checkout at root names (processlock.WorktreeHolder), when that is another session than
// session and its process still runs, or was not recorded: a hold whose process has exited names a session that has
// ended, which the next implementing session's turn clears.
func heldBy(root, session string) string {
	raw, err := os.ReadFile(processlock.WorktreeHolder.Path(root))
	if errors.Is(err, fs.ErrNotExist) {
		return ""
	}
	if err != nil {
		// A hold that cannot be read may name another session, so the checkout is held until it can be read: an unknown
		// holder is no free checkout (SQA-384's class). It stands, where a message names the session holding, as why.
		return "(unknown: its hold cannot be read: " + err.Error() + ")"
	}
	held, process, start := ReadHold(raw)
	if held == session || process > 0 && !processcontrol.Running(process, start) {
		return ""
	}
	return held
}

// within is path relative to directory, and whether it lies inside it.
func within(directory, path string) (string, bool) {
	relative, inside := pathidentity.Relative(directory, path)
	return relative, directory != "" && inside && relative != "."
}

// trackedWrite is the refusal of who's write of the path relative to checkout, which the repository tracks or would
// track; a path it ignores is scratch, and nothing.
func trackedWrite(checkout, relative, who, instead string) string {
	// git check-ignore names a path it ignores and exits 1, saying nothing, for one it does not (Matches).
	ignored, err := gitauthority.Matches(context.Background(), checkout, "check-ignore", relative)
	if err != nil {
		return who + " writes no file the repository tracks or would track (" + filepath.ToSlash(relative) + ", which git cannot say it ignores: " + err.Error() + "); " + instead + ", or write to a scratch path"
	}
	if len(bytes.TrimSpace(ignored)) != 0 {
		return ""
	}
	return who + " writes no file the repository tracks or would track (" + filepath.ToSlash(relative) + "); " + instead + ", or write to a scratch path"
}

// written are the files a call writes, each as an absolute path: the one a Write or Edit names, and those a shell
// command writes (writes), a relative one read from the directory the call works in. A flag, or a path the shell
// expands, names no file the guard can read.
func written(call ToolCall, root string) []string {
	named := []string{call.ToolInput.Path, call.ToolInput.Notebook}
	for _, payload := range payloads(call.ToolInput.Command, 0) {
		for _, run := range readShell(payload).programs() {
			named = append(named, writes(run)...)
		}
	}
	var paths []string
	for _, name := range named {
		if name == "" || harmlessSink(name) || strings.HasPrefix(name, "-") || strings.ContainsAny(name, "$`*?") {
			continue
		}
		if !filepath.IsAbs(name) {
			name = filepath.Join(cmp.Or(call.Directory, root), name)
		}
		paths = append(paths, filepath.Clean(name))
	}
	return paths
}
