package main

import (
	"os"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/suitetest"
)

// TestMain runs the gate's fixture landings on a data root of the package's own, where they keep their temporary
// folders (overgodbtest.MainDataRoot), and holds the suite to reading its own package (suitetest.OwnReads) and the
// deleted paths its tests hold absent (goneDependencies), read once the tests have run.
func TestMain(m *testing.M) {
	code := overgodbtest.MainDataRoot(m)
	os.Exit(suitetest.OwnReads(code, goneDependencies()...))
}
