package plan

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/testcheck"
)

// TestResolveDispatchNamesFailedLaneTests verifies SQA-618: -next surfaces
// every lane test whose latest record failed (excluding yielded lanes and
// deleted tests) so reds cannot sit unnoticed behind an empty plan.
func TestResolveDispatchNamesFailedLaneTests(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git(t, root, "init", "-q")
	git(t, root, "config", "user.name", "Fixture")
	git(t, root, "config", "user.email", "fixture@example.com")
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), []byte("module overgo\n\ngo 1.26\n"), 0o600))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "docs"), 0o700))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, "internal", "alpha"), 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "internal", "alpha", "alpha_test.go"), []byte("package alpha\n\nimport \"testing\"\n\nfunc TestStillBroken(t *testing.T) {}\n"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, Path), []byte(`{"campaign":"fixture","lane":"master-lead","items":[]}`), 0o600))
	git(t, root, "add", ".")
	git(t, root, "commit", "-q", "-m", "seed")

	now := time.Now()
	testcheck.NoError(t, RecordTestResults(root, TestResult{Commit: "abc123", Failed: true, Ended: now},
		PassedTest("overgo/internal/alpha", "TestStillBroken"),
		PassedTest("overgo/internal/alpha", "TestDeletedLongAgo"),
	))
	testcheck.NoError(t, RecordTestResults(root, TestResult{Commit: "abc123", Yielded: true, Ended: now}, LaneTest("models")))

	dispatched := testcheck.Must(ResolveDispatch(t.Context(), root, DispatchRequest{}))(t)
	want := []string{"overgo/internal/alpha TestStillBroken"}
	if !slices.Equal(dispatched.FailedTests, want) {
		t.Fatalf("FailedTests = %v; want %v (excluding deleted test and yielded lane)", dispatched.FailedTests, want)
	}
	if !strings.Contains(dispatched.Line, "fix or retire the failed lane tests: overgo/internal/alpha TestStillBroken") {
		t.Fatalf("dispatch Line = %q; want failed lane test named before measurement run", dispatched.Line)
	}
}
