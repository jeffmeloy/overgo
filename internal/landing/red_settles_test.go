package landing

import (
	"maps"
	"slices"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestARedVerdictBlocksOnlyWhileItsTestsFail verifies that a red verdict's failing test, kept as the runner keeps it
// ("overgo/cmd/evaluate TestJudge", plan.PassedTest), names its package, so the red blocks what does not reach it, where
// it had named none and blocked nothing (SQA-652); and that the verdict counts as failing only the tests whose last
// result is still a failure: one that passed since the verdict ended is settled, the verdict is no longer red once each
// is, and a test that failed again keeps it red.
func TestARedVerdictBlocksOnlyWhileItsTestsFail(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	ended := time.Now().Add(-time.Hour)
	judge, server := "overgo/cmd/evaluate TestJudge", "overgo/internal/server: TestServes"
	testcheck.NoError(t, WriteLanesVerdict(root, LanesVerdict{Commit: "red", Failed: []string{judge, server}, Error: "exit status 1", Ended: ended}))
	read := func() LanesVerdict {
		verdict, _, err := ReadLanesVerdict(root)
		testcheck.NoError(t, err)
		return verdict
	}
	verdict := read()
	if packages := verdict.FailedPackages(); !verdict.IsRed() || !maps.Equal(packages, map[string]bool{"./cmd/evaluate": true, "./internal/server": true}) {
		t.Fatalf("a red verdict reads red %v naming packages %v, want red naming ./cmd/evaluate and ./internal/server", verdict.IsRed(), packages)
	}

	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: "later", Ended: time.Now()}, plan.PassedTest("overgo/cmd/evaluate", "TestJudge")))
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: "earlier", Failed: true, Ended: ended.Add(-time.Minute)}, plan.PassedTest("overgo/internal/server", "TestServes")))
	verdict = read()
	if !verdict.IsRed() || !slices.Equal(verdict.Failed, []string{server}) || !slices.Equal(verdict.Settled, []string{judge}) {
		t.Fatalf("with one failing test passed since, the verdict reads %+v, want red on the other alone", verdict)
	}

	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: "later", Ended: time.Now()}, plan.PassedTest("overgo/internal/server", "TestServes")))
	verdict = read()
	if verdict.IsRed() || len(verdict.Failed) != 0 || len(verdict.Settled) != 2 {
		t.Fatalf("with every failing test passed since, the verdict reads %+v, want it settled, not red", verdict)
	}

	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: "latest", Failed: true, Ended: time.Now()}, plan.PassedTest("overgo/cmd/evaluate", "TestJudge")))
	if verdict = read(); !verdict.IsRed() {
		t.Fatalf("with a failing test failed again, the verdict reads %+v, want red", verdict)
	}
}

// TestARedVerdictWithoutTestsAdmitsOnlyTheRunnersFix verifies that a red verdict whose failures name no package (a lane
// that failed before any test reported) admits only a change to the runner that wrote it, cmd/loop or cmd/validate, and
// refuses any other change, where it had admitted any change reaching a cycle lane (red-verdict-names-its-tests).
func TestARedVerdictWithoutTestsAdmitsOnlyTheRunnersFix(t *testing.T) {
	t.Parallel()
	verdict := LanesVerdict{Commit: "red", Failed: []string{"cycle lane device"}, Error: "exit status 1"}
	for paths, admitted := range map[string]bool{"cmd/loop/lanes_on_close.go": true, "cmd/validate/run.go": true, "internal/server/route.go": false, "README.md": false} {
		if got := (&landing{paths: []string{paths}}).fixesRedVerdict(verdict); got != admitted {
			t.Errorf("a red verdict naming no package admits a change to %s: %v, want %v", paths, got, admitted)
		}
	}
}
