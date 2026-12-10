package main

import (
	"os"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/suitetest"
)

// TestMain runs the suite on a data root of its own and holds it to reading its own package (suitetest.OwnReads) and
// the long sequences' test, which
// TestChecksRunTheLongSequences runs in its fixture as the cycle runs it.
func TestMain(m *testing.M) {
	// The landing environment test's child prints the environment its tool was given, the data root among it, so it
	// runs on that root; every other run of the suite runs on a data root of its own (overgodbtest.MainDataRoot), never
	// the live one (SQA-725).
	if os.Getenv(landingEnvironmentChild) != "" {
		os.Exit(m.Run())
	}
	os.Exit(suitetest.OwnReads(overgodbtest.MainDataRoot(m), "internal/overgodb/long_sequences_test.go"))
}
