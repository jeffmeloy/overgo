package dataroot

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestAnUntaggedTestCannotReachTheLiveDataRoot holds a test binary built without the cycle's tags to fixture data
// roots: the root it was started with, the live one outside the temporary directory, is refused through OpenBase and
// Resolve alike, by any path that names it, naming the tag that admits it, and a fixture's root opens, as does the
// root a child process was started on under the temporary directory (SQA-707: untagged tests in nine packages loaded
// the real models in every commit's test stage).
func TestAnUntaggedTestCannotReachTheLiveDataRoot(t *testing.T) {
	// Serial: it sets the process's data root, its temporary directory and the root the binary was started with.
	live := t.TempDir()
	// The live root stands outside the temporary directory, as the machine's does.
	t.Setenv("TMPDIR", t.TempDir())
	testcheck.NoError(t, os.Mkdir(filepath.Join(live, "overgodb-store"), 0o700))
	started := liveRoot
	liveRoot = live
	t.Cleanup(func() { liveRoot = started })
	t.Setenv(Env, live+string(filepath.Separator)+".")
	for name, open := range map[string]func() (Roots, error){"OpenBase": func() (Roots, error) { return OpenBase(live) }, "Resolve": Resolve} {
		if _, err := open(); err == nil || !strings.Contains(err.Error(), "//go:build modeltest") {
			t.Errorf("%s opened the live data root in an untagged test (%v); want it refused, naming the tag", name, err)
		}
	}
	fixture := t.TempDir()
	testcheck.NoError(t, os.Mkdir(filepath.Join(fixture, "overgodb-store"), 0o700))
	if _, err := OpenBase(fixture); err != nil {
		t.Fatalf("a fixture's root was refused: %v", err)
	}
	// A child process a test starts on a fixture's root under the temporary directory opens it.
	liveRoot = fixture
	t.Setenv("TMPDIR", filepath.Dir(fixture))
	if _, err := OpenBase(fixture); err != nil {
		t.Fatalf("a child started on a fixture's root under the temporary directory was refused it: %v", err)
	}
}
