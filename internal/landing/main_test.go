package landing

import (
	"os"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/suitetest"
)

// TestMain names a test turn of the package's own for its fixture landings (testTurn), so these tests run by hand beside
// a run of the cycle's lanes do not wait out its packages; a test that holds the turn to a process names its own. The
// fixture landings keep their temporary folders in a data root of the package's own (overgodbtest.MainDataRoot). The
// suite reads its own package and the hook a trunk carries, which the hook tests install (suitetest.OwnReads).
func TestMain(m *testing.M) {
	testTurn = func() string { return "overgo-landing-fixtures-test-turn" }
	os.Exit(suitetest.OwnReads(overgodbtest.MainDataRoot(m), "scripts/githooks/reference-transaction"))
}
