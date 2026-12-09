package inferencesurface

import (
	"os"
	"testing"

	"overgo/internal/suitetest"
)

// TestMain holds the suite to reading its own package (suitetest.OwnReads) and the surface-move record, which
// TestTheSurfaceRecordKeepsItsProbesSets reads beside its revision from git, run in the module's root folder.
func TestMain(m *testing.M) {
	os.Exit(suitetest.OwnReads(m.Run(), ".", "docs/verification/surface-moves.txt"))
}
