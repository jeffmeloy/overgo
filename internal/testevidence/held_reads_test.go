// Package testevidence_test holds testevidence's suite to reading its own package, from outside it, since
// suitetest reads test logs through testevidence.
package testevidence_test

import (
	"os"
	"testing"

	"overgo/internal/suitetest"
)

// TestMain holds the suite to reading its own package (suitetest.OwnReads). It is the external test package's, since
// suitetest reads test logs through this package.
func TestMain(m *testing.M) {
	os.Exit(suitetest.OwnReads(m.Run()))
}
