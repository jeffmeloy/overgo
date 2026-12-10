package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestARunLikeALandingRecordsWhatItRan verifies cmd/loop's -run-tests command
// runs packages in the landing's environment, emits a structured report, and
// records passing and failing results in test_passes.json.
func TestARunLikeALandingRecordsWhatItRan(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(repo, "go.mod"), []byte("module loopfixture\n\ngo 1.26\n"), 0o600))
	testcheck.NoError(t, os.MkdirAll(filepath.Join(repo, "pkg"), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(repo, "pkg", "pkg_test.go"), []byte(`package pkg

import "testing"

func TestGood(t *testing.T) {}
func TestBad(t *testing.T) { t.Fatal("boom") }
`), 0o600))

	// What runs is kept as the commit's only where the checkout holds nothing else (SQA-684).
	gitFixture(t, repo, "init", "-q")
	gitFixture(t, repo, "add", "-A")
	gitFixture(t, repo, "commit", "-q", "-m", "the fixture")
	var stdout, stderr bytes.Buffer
	err := runTestsCommand(t.Context(), repo, false, "", "./pkg", &stdout, &stderr)
	if err == nil {
		t.Fatal("runTestsCommand succeeded despite failing test")
	}
	var report landing.RunLikeReport
	testcheck.NoError(t, json.Unmarshal(stdout.Bytes(), &report))
	if !slices.Equal(report.Passed, []string{"loopfixture/pkg TestGood"}) || !slices.Equal(report.Failed, []string{"loopfixture/pkg TestBad"}) {
		t.Fatalf("report = %+v; want TestGood passed and TestBad failed", report)
	}
	results := testcheck.Must(plan.ReadTestResults(repo))(t)
	if res, ok := results["loopfixture/pkg TestGood"]; !ok || res.Failed {
		t.Fatalf("missing recorded pass in test_passes.json: %+v", results)
	}
	if res, ok := results["loopfixture/pkg TestBad"]; !ok || !res.Failed {
		t.Fatalf("missing recorded failure in test_passes.json: %+v", results)
	}
}
