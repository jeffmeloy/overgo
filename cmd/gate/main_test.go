package main

import (
	"os"
	"testing"

	"overgo/internal/overgodbtest"
)

// TestMain runs the gate's fixture landings on a data root of the package's own, where they keep their temporary
// folders (overgodbtest.MainDataRoot).
func TestMain(m *testing.M) {
	os.Exit(overgodbtest.MainDataRoot(m))
}
