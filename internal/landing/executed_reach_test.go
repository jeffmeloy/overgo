package landing

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestAnOlderReachOwesAnotherMachineAndAStaleSpawn holds a pass to the machine its reach was taken on, whatever commit
// that reach was kept at, and a spawning mark kept at another commit than the pass to holding nothing (SQA-835): each is
// owed, so the test runs again, where both had fallen through to its lane's package reach, which reads no machine and
// had let a mark kept before its child's code was read stand over a later pass for ever. A reach of another commit
// taken on this machine that names what it executed is still judged by package reach.
func TestAnOlderReachOwesAnotherMachineAndAStaleSpawn(t *testing.T) {
	t.Parallel()
	kept := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(kept, processlock.StateDirectory), 0o700))
	trunk := trunkAt(t, kept)
	machine, ran := plan.MachineIdentity(), []string{"work/work.go Double"}
	testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{
		plan.PassedTest("fixture/work", "TestElsewhere"): {Commit: "older", Machine: "another machine", Functions: ran},
		plan.PassedTest("fixture/work", "TestSpawned"):   {Commit: "older", Machine: machine, Spawns: true},
		plan.PassedTest("fixture/work", "TestHere"):      {Commit: "older", Machine: machine, Functions: ran},
	}))
	unchanged := codeChanges{functions: map[string]bool{}, packages: map[string]bool{}, testPackages: map[string]bool{}, testEntries: map[string]bool{}}
	judge := testcheck.Must(executedReach(func(string) (codeChanges, error) { return unchanged, nil }, trunk))(t)
	pass := plan.TestResult{Commit: "newer", Lane: "models"}
	for test, want := range map[string]ReachFallback{"TestElsewhere": "", "TestSpawned": "", "TestHere": fallbackStale} {
		if fallback, holds, _ := judge("./work", plan.PassedTest("fixture/work", test), pass); fallback != want || holds {
			t.Errorf("a pass at another commit than %s's reach is judged %q, holding %v; want %q, holding nothing", test, fallback, holds, want)
		}
	}
}
