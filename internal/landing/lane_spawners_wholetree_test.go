//go:build wholetree

// The lane spawner rule lists the lanes' tests as the re-test does (landing.RetestLanes), which reads the whole tree, so
// it is built apart, under the whole-tree tag, and the invariants stage runs it at every landing.

package landing_test

import (
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestEveryLaneSpawnerStartsItsChildrenCovered holds every test of every lane the re-test runs to starting the module's
// code, its own binary again or a command built from the module, through processcontrol (plan.TestSpawns finds none in
// its source): a covered run hands such a child its coverage folder and names it there, so the test's record says what
// its children executed. A test that starts one by exec or os.StartProcess runs without coverage, and its lane's package
// reach judges it at every commit: cmd/plan's TestCheckingAStepJudgesItsCheckAsTheAttemptDoes, started through
// planCommandReading's plain exec, ran again at 148 of 300 commits (fb3217b7a).
func TestEveryLaneSpawnerStartsItsChildrenCovered(t *testing.T) {
	t.Parallel()
	root := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	var uncovered []string
	for _, lane := range testcheck.Must(landing.RetestLanes(t.Context(), root))(t) {
		for _, pkg := range lane.Packages {
			for _, test := range testcheck.Must(lane.Tests(root, pkg))(t) {
				if plan.TestSpawns(root, pkg, test) {
					uncovered = append(uncovered, lane.Name+" "+strings.TrimPrefix(pkg, "./")+" "+test)
				}
			}
		}
	}
	if len(uncovered) > 0 {
		t.Fatalf("%d lane tests start the module's code other than through processcontrol, so no covered run reads what their children executed:\n%s", len(uncovered), strings.Join(uncovered, "\n"))
	}
}
