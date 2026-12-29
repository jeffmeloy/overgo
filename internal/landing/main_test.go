package landing

import (
	"os"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/plan"
	"overgo/internal/suitetest"
)

// sessionEnvironment names the settings a calling session is known by: its lane role, its worker and its execution mode.
var sessionEnvironment = []string{plan.AutomationRoleEnvironment, plan.AutomationWorkerEnvironment, plan.AutomationModeEnvironment}

// TestMain keeps the fixture landings' temporary folders in a data root of the package's own
// (overgodbtest.MainDataRoot). The suite reads its own package, the hook a trunk carries, which the hook tests install,
// and the guard a checkout's covered builds run through (scripts/coverguard), which a fixture carries
// (suitetest.OwnReads). It runs as no session: a fixture's landing that names no worker of its own took the calling
// session's, and was refused as that worker's (SQA-923).
func TestMain(m *testing.M) {
	for _, name := range sessionEnvironment {
		if err := os.Unsetenv(name); err != nil {
			panic(err)
		}
	}
	// TestWebUIAssetReach compiles these two files in its own module.
	// Changes to the embedded scripts themselves do not rebuild this fixture.
	os.Exit(suitetest.OwnReads(overgodbtest.MainDataRoot(m),
		"scripts/githooks/reference-transaction", "scripts/coverguard",
		"internal/server/main_test.go", "internal/server/webui_static.go",
		// The launch and fusion tests replay storage changes in these sources.
		profileSource, workerSource, graphSource, launchSource, rewritesSource, spatialSource, attentionSource))
}
