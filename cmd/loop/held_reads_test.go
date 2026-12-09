package main

import (
	"os"
	"testing"

	"overgo/internal/suitetest"
)

// TestMain holds the suite to reading its own package (suitetest.OwnReads) and the long sequences' test, which
// TestChecksRunTheLongSequences runs in its fixture as the cycle runs it.
func TestMain(m *testing.M) {
	os.Exit(suitetest.OwnReads(m.Run(), "internal/overgodb/long_sequences_test.go"))
}
