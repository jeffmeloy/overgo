package testevidence

import (
	"os"
	"testing"

	"overgo/internal/suitetest"
)

// TestMain holds the suite to reading its own package (suitetest.OwnReads).
func TestMain(m *testing.M) {
	os.Exit(suitetest.OwnReads(m.Run()))
}
