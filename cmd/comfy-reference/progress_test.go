package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestProgressEndsWithTheProducer holds the recorder's wait on ComfyUI's websocket to ComfyUI, never a clock: once the
// history says the run succeeded, a socket that tells its last word on the prompt without the success, or closes before
// it, refuses the recording when it does, not when a wait the recorder fixed runs out. A socket that tells the success
// and then its last word, as ComfyUI does, is recorded by every other recording test. It is not parallel: recordWith sets
// the process's flags and arguments.
func TestProgressEndsWithTheProducer(t *testing.T) {
	install := t.TempDir()
	commitIn(t, install)
	testcheck.NoError(t, os.MkdirAll(filepath.Join(install, "custom_nodes"), 0o755))
	for _, ending := range []string{endsWithoutSuccess, endsClosed} {
		comfy := newFake(900, 700, 300, 800)
		comfy.ending = ending
		if err := recordWith(t, comfy, install, t.TempDir()); err == nil || !strings.Contains(err.Error(), "ended the run without telling its success") {
			t.Errorf("a socket that ended with %s ended the recording as %v; want it refused at once for the untold success", ending, err)
		}
	}
}
