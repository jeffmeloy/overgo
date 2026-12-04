package latentvideo

import (
	"path/filepath"
	"testing"

	"overgo/internal/jsonfile"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// recordedRuntimes points the test's data root at a directory of its own whose record of the clip runtimes is
// runtimes, written as it stands, so a runtime the machine does not hold can be named. Its caller runs serially.
func recordedRuntimes(t *testing.T, runtimes media.ClipRuntimes) {
	t.Helper()
	roots, _ := overgodbtest.DataRoot(t)
	t.Setenv("OVERGO_DATA_ROOT", filepath.Dir(roots.Store))
	_, record, err := media.ReadClipRuntimes()
	testcheck.NoError(t, err)
	testcheck.NoError(t, jsonfile.Write(record, runtimes, 0o600))
}
