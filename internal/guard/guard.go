// Package guard checks session records before the loop removes scratch files.
package guard

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
)

// ReadHold reads a hold file's content: the holding session, its process and the process's start, zero where the
// hold names none, as a hold written before either was recorded does.
func ReadHold(raw []byte) (session string, process int, start int64) {
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if len(lines) > 1 {
		process, _ = strconv.Atoi(strings.TrimSpace(lines[1]))
	}
	if len(lines) > 2 {
		start, _ = strconv.ParseInt(strings.TrimSpace(lines[2]), 10, 64)
	}
	return strings.TrimSpace(lines[0]), process, start
}

// SessionSuffix isolates session records by a single path element.
func SessionSuffix(session string) string {
	if session == "" || filepath.Base(session) != session {
		return ""
	}
	return "-" + session
}

// sessionEnded is the suffix, after a session's own, of the file that records the session ended.
const sessionEnded = "-ended"

// RecordSessionEnd marks the given session as ended for scratch cleanup.
func RecordSessionEnd(root, session string) error {
	if SessionSuffix(session) == "" {
		return errors.New("guard: a session's end is recorded only for a session named by one path element")
	}
	path, err := processlock.SessionState.Place(root, SessionSuffix(session), sessionEnded)
	if err != nil {
		return err
	}
	return os.WriteFile(path, []byte(time.Now().UTC().Format(time.RFC3339)+"\n"), 0o600)
}

// SessionEnded reports whether session has ended, by a positive sign alone: the checkout's hold naming it and a process
// that has exited, or, where the hold names it with no process, its end recorded. A sign of life outranks an old end: a
// session the hold names with a running process resumed after its end was recorded, and its new scratch is not
// finished (SQA-384). A session with no sign may be running, a review session among them, which holds nothing, so it
// is never taken to have ended; a folder's age is no sign. A sign that cannot be read leaves the end unknown, so no
// end, and says why.
func SessionEnded(root, session string) (bool, error) {
	raw, err := os.ReadFile(processlock.WorktreeHolder.Path(root))
	switch {
	case err == nil:
		if held, process, start := ReadHold(raw); held == session && process > 0 {
			return !processcontrol.Running(process, start), nil
		}
	case !errors.Is(err, fs.ErrNotExist):
		// A hold that cannot be read may name the session, so its end is unknown, and an unknown end is no end.
		return false, fmt.Errorf("guard: the worktree's hold, which may name session %s: %w", session, err)
	}
	end, err := statSession(processlock.SessionState.Path(root, SessionSuffix(session), sessionEnded))
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("guard: session %s's end record: %w", session, err)
	}
	// A more recent turn supersedes the end record, even in an older checkout.
	turn, err := statSession(processlock.SessionState.Path(root, SessionSuffix(session)))
	if errors.Is(err, fs.ErrNotExist) {
		return true, nil
	}
	if err != nil {
		return false, fmt.Errorf("guard: session %s's state, which may hold a turn after its end: %w", session, err)
	}
	return !turn.ModTime().After(end.ModTime()), nil
}

// statSession reads a session file's metadata: os.Stat, which a test replaces to fail as the file system can.
var statSession = os.Stat
