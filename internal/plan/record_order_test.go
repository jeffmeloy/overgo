package plan

import (
	"slices"
	"testing"
	"time"

	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestAnOlderCommitNeverOverwritesANewerRecord verifies that a test's result or reach kept at a commit stands over one
// a run reports later at a commit it descends from, on the same data or machine (SQA-660: a re-test on an older
// commit wrote its passes over the newer landing's): an older pass or failure leaves the newer pass, an older reach
// leaves the newer reach, while a result on other data, a reach on another machine, and one at a commit git does not
// relate both write as before.
func TestAnOlderCommitNeverOverwritesANewerRecord(t *testing.T) {
	t.Parallel()
	repository := planRepository(t, Plan{Campaign: "order"})
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), repository))(t)
	older := git(t, repository, "rev-parse", "HEAD")
	git(t, repository, "commit", "-q", "--allow-empty", "-m", "newer")
	newer := git(t, repository, "rev-parse", "HEAD")
	test, now := PassedTest("overgo/internal/x", "TestX"), time.Now()

	testcheck.NoError(t, RecordEachTestResult(trunk, map[string]TestResult{test: TestResult{Commit: newer, DataDigest: "d", Ended: now}}))
	testcheck.NoError(t, RecordEachTestResult(trunk, map[string]TestResult{test: TestResult{Commit: older, DataDigest: "d", Failed: true, Ended: now}}))
	if kept := testcheck.Must(ReadTestResults(trunk))(t)[test]; kept.Commit != newer || kept.Failed {
		t.Fatalf("an older failure overwrote the newer pass: %+v", kept)
	}
	testcheck.NoError(t, RecordEachTestResult(trunk, map[string]TestResult{test: TestResult{Commit: older, DataDigest: "other", Ended: now}}))
	if kept := testcheck.Must(ReadTestResults(trunk))(t)[test]; kept.Commit != older || kept.DataDigest != "other" {
		t.Fatalf("a result on other data did not write: %+v", kept)
	}

	testcheck.NoError(t, RecordTestReaches(trunk, map[string]ExecutedReach{test: ExecutedReach{Commit: newer, Machine: "m", Functions: []string{"internal/x/x.go New"}}}))
	testcheck.NoError(t, RecordTestReaches(trunk, map[string]ExecutedReach{test: ExecutedReach{Commit: older, Machine: "m", Functions: []string{"internal/x/x.go Old"}}}))
	if kept := testcheck.Must(ReadTestReach(trunk))(t)[test]; kept.Commit != newer || !slices.Equal(slices.Collect(kept.Functions()), []string{"internal/x/x.go New"}) {
		t.Fatalf("an older reach overwrote the newer one: %+v", kept)
	}
	testcheck.NoError(t, RecordTestReaches(trunk, map[string]ExecutedReach{test: ExecutedReach{Commit: older, Machine: "another", Functions: []string{"internal/x/x.go Old"}}}))
	if kept := testcheck.Must(ReadTestReach(trunk))(t)[test]; kept.Commit != older || kept.Machine != "another" {
		t.Fatalf("a reach on another machine did not write: %+v", kept)
	}
	testcheck.NoError(t, RecordTestReaches(trunk, map[string]ExecutedReach{test: ExecutedReach{Commit: "unknown", Machine: "another"}}))
	if kept := testcheck.Must(ReadTestReach(trunk))(t)[test]; kept.Commit != "unknown" {
		t.Fatalf("a reach at a commit git does not relate did not write: %+v", kept)
	}
	// On one machine a historical capture must not rotate the pair.
	for _, at := range []string{older, newer, older} {
		testcheck.NoError(t, RecordCellReach(trunk, "cell", ExecutedReach{Commit: at, Machine: "m", Functions: []string{at}}))
	}
	if pair := testcheck.Must(CellReach(trunk))(t)["cell"]; len(pair) != 2 || pair[0].Commit != older || pair[1].Commit != newer {
		t.Fatalf("historical measurement displaced the cell's trunk history: %+v", pair)
	}
	testcheck.NoError(t, RecordCellReach(trunk, "cell", ExecutedReach{Commit: older, Machine: "another", Functions: []string{older}}))
	if pair := testcheck.Must(CellReach(trunk))(t)["cell"]; len(pair) != 2 || pair[0].Commit != newer || pair[1].Machine != "another" || pair[1].Commit != older {
		t.Fatalf("the prior machine displaced the current machine's capture: %+v", pair)
	}
}
