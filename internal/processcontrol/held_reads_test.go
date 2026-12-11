package processcontrol

import (
	"os"
	"testing"

	"overgo/internal/suitetest"
)

// TestMain holds the suite to reading its own package (suitetest.OwnReads), the turns held among what it may not read:
// two of its tests had set them through t.Setenv, which reads them, so the suite ran again at every landing (SQA-750).
func TestMain(m *testing.M) {
	os.Exit(suitetest.OwnReads(m.Run()))
}
