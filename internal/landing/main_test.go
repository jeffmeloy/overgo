package landing

import (
	"os"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/suitetest"
)

// TestMain keeps the fixture landings' temporary folders in a data root of the package's own
// (overgodbtest.MainDataRoot). The suite reads its own package and the hook a trunk carries, which the hook tests install
// (suitetest.OwnReads).
func TestMain(m *testing.M) {
	os.Exit(suitetest.OwnReads(overgodbtest.MainDataRoot(m), "scripts/githooks/reference-transaction"))
}
