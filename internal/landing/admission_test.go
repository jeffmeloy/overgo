package landing

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// Check the same discovered suite with a full receipt and after a runner
// yielded. Neither a changed data file nor a failed sibling can be hidden
// by an unrelated landing or by another test in the same package passing.
func TestCommandAdmissionMatchesFullSweep(t *testing.T) {
	t.Parallel()
	const tests = "//go:build modeltest\n\npackage tiny\nimport \"testing\"\nfunc TestA(t *testing.T) {}\nfunc TestB(t *testing.T) {}\n"
	f := newRepoFixture(t, map[string]string{"internal/tiny/pair_test.go": tests})
	trunk := trunkAt(t, f.repo)
	base := f.git("rev-parse", "HEAD")
	f.write("other.go", "package other\n")
	f.git("add", "other.go")
	f.git("commit", "-qm", "unrelated landing")
	head := f.git("rev-parse", "HEAD")
	testcheck.NoError(t, NameLanesDue(trunk, head))
	ended := time.Now()
	data := filepath.Join(t.TempDir(), "weights")
	testcheck.NoError(t, os.WriteFile(data, []byte("first"), 0600))
	result := plan.TestResult{Commit: base, Ended: ended, Lane: "models-host", Reads: map[string]string{data: plan.DataReadDigest(data)}}
	key := func(name string) string { return plan.PassedTest("fixture/internal/tiny", name) }
	save := func(name string, r plan.TestResult) {
		t.Helper()
		testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{key(name): r}))
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key(name): {Commit: r.Commit, Machine: plan.MachineIdentity()}}))
	}
	check := func(want bool) {
		t.Helper()
		for _, how := range []string{RetestPassed, RetestYielded + "new landing", RetestFailed + "failed check", RetestWithoutVerdict} {
			run := LanesRun{Commit: base, Ended: ended, How: how}
			testcheck.NoError(t, jsonfile.Write(processlock.LanesRun.Path(trunk), run, 0600))
			got, err := RequirePassingSweep(t.Context(), f.repo)
			admit := want && (how == RetestPassed || strings.HasPrefix(how, RetestYielded))
			if (err == nil) != admit || err == nil && got != head {
				t.Errorf("%s: got %q, %v, want admission %t at %s", how, got, err, admit, head)
			}
		}
	}
	save("TestA", result)
	check(false)
	failed := result
	failed.Failed = true
	save("TestB", failed)
	check(false)
	save("TestB", result)
	check(true)
	testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key("TestB"): {Commit: base, Machine: "another driver"}}))
	check(false)
	yield := LanesRun{Commit: base, Ended: ended, How: RetestYielded + "new landing"}
	testcheck.NoError(t, jsonfile.Write(processlock.LanesRun.Path(trunk), yield, 0600))
	refuse := func() {
		t.Helper()
		if got, err := RequirePassingSweep(t.Context(), f.repo); err == nil {
			t.Fatalf("unverified result admitted at %s", got)
		}
	}
	unknown := result
	unknown.Lane = ""
	save("TestB", unknown)
	refuse()
	save("TestB", result)
	testcheck.NoError(t, os.Remove(processlock.TestReach.Path(trunk)))
	refuse()
	save("TestA", result)
	save("TestB", result)
	check(true)
	testcheck.NoError(t, os.WriteFile(data, []byte("other"), 0600))
	check(false)
	testcheck.NoError(t, os.WriteFile(data, []byte("first"), 0600))
	testcheck.NoError(t, jsonfile.Write(processlock.LanesRun.Path(trunk), yield, 0600))
	// A different line with the same source tree cannot authorize a start.
	other := result
	other.Commit = f.git("commit-tree", "HEAD^{tree}", "-p", base, "-m", "other line")
	save("TestB", other)
	refuse()
}
