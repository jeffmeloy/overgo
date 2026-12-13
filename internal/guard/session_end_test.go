package guard

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestASessionsEndIsRecordedAndRead holds the end of a session, the one sign the leftovers' session line finishes its
// scratch folder by, to a positive sign alone: a recorded end, which the session-end hook and cmd/loop -end-session
// write, or the checkout's hold naming the session with a process that has exited. A session with neither has not
// ended, whatever else is so, a hold naming a running process among them; a session not named by one path element has
// no end recorded.
func TestASessionsEndIsRecordedAndRead(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	if testcheck.Must(SessionEnded(root, "quiet"))(t) {
		t.Fatal("a session with no record and no hold has ended; want it running")
	}
	testcheck.NoError(t, RecordSessionEnd(root, "recorded"))
	if !testcheck.Must(SessionEnded(root, "recorded"))(t) || testcheck.Must(SessionEnded(root, "quiet"))(t) {
		t.Fatal("a recorded end was not read, or was read for another session")
	}
	if err := RecordSessionEnd(root, filepath.Join("a", "b")); err == nil {
		t.Fatal("an end was recorded for a session named by two path elements")
	}
	hold := filepath.Join(root, processlock.StateDirectory, processlock.WorktreeHolder.Name())
	testcheck.NoError(t, os.WriteFile(hold, []byte("held\n"+strconv.Itoa(os.Getpid())+"\n"), 0o600))
	if testcheck.Must(SessionEnded(root, "held"))(t) {
		t.Fatal("a session whose hold names a running process has ended")
	}
	// The holder exited and a running process took its id, as Windows hands an exited id on at once: the hold names
	// this live process's id with a start that is not its own, which no exited id's reuse can match.
	exited := os.Getpid()
	start, _ := processcontrol.ProcessStart(exited)
	start++
	testcheck.NoError(t, os.WriteFile(hold, []byte("held\n"+strconv.Itoa(exited)+"\n"+strconv.FormatInt(start, 10)+"\n"), 0o600))
	if !testcheck.Must(SessionEnded(root, "held"))(t) || testcheck.Must(SessionEnded(root, "quiet"))(t) {
		t.Fatal("a hold whose process exited did not end its session alone")
	}
}
