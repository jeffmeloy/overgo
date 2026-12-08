package landing

import (
	"bytes"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestARunLikeALandingRecordsWhatItRan verifies tools-not-hands/run-like-a-landing:
// RunLikeLanding runs tests in the landing's stable environment (TMPDIR,
// driver identity, OVERGO_DATA_DIGEST, and OVERGO_CUDA_TEST=1 when Card is
// set), continues past the first failure without -failfast, and records both
// passing and failing results in test_passes.json under the commit it ran; and
// that a checkout holding uncommitted changes keeps nothing of what it ran,
// saying why, as its results kept under HEAD would read as HEAD's (SQA-684).
func TestARunLikeALandingRecordsWhatItRan(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n",
		"p/p_test.go": `package p

import (
	"os"
	"strings"
	"testing"
)

func TestFirstFails(t *testing.T) {
	if os.Getenv("` + driver.IdentityEnvironment + `") == "" {
		t.Fatal("missing driver identity")
	}
	if _, ok := os.LookupEnv("` + dataroot.DataDigestEnvironment + `"); !ok {
		t.Fatal("missing data digest env")
	}
	if os.Getenv("OVERGO_CUDA_TEST") != "1" {
		t.Fatal("missing OVERGO_CUDA_TEST=1")
	}
	if !strings.Contains(os.Getenv("TMPDIR"), "overgo-gate-tmp") {
		t.Fatalf("TMPDIR=%q is not the landing temp dir", os.Getenv("TMPDIR"))
	}
	t.Fatal("expected failure")
}

func TestSecondStillRunsAndPasses(t *testing.T) {
	if os.Getenv("OVERGO_CUDA_TEST") != "1" {
		t.Fatal("missing OVERGO_CUDA_TEST=1")
	}
}
`,
	})
	git := fixtureGit(t, repo)
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	var log bytes.Buffer
	report, err := RunLikeLanding(t.Context(), RunLikeOptions{
		Repo:     repo,
		Packages: []string{"./p"},
		Card:     true,
		Log:      &log,
	})
	if err == nil {
		t.Fatal("RunLikeLanding returned nil error despite failing test")
	}
	if !strings.Contains(log.String(), "expected failure") || !strings.Contains(err.Error(), "expected failure") {
		t.Fatalf("failing assertion text missing from log/error:\nlog=%s\nerr=%v", log.String(), err)
	}
	if !slices.Equal(report.Passed, []string{"fixture/p TestSecondStillRunsAndPasses"}) {
		t.Fatalf("report.Passed = %v; want TestSecondStillRunsAndPasses (must not stop at first failure)", report.Passed)
	}
	if !slices.Equal(report.Failed, []string{"fixture/p TestFirstFails"}) {
		t.Fatalf("report.Failed = %v; want TestFirstFails", report.Failed)
	}
	if report.Recorded != 2 || !strings.Contains(report.TempDir, "overgo-gate-tmp") {
		t.Fatalf("report = %+v; want Recorded=2 and landing TempDir", report)
	}
	results := testcheck.Must(plan.ReadTestResults(repo))(t)
	if passRes, ok := results["fixture/p TestSecondStillRunsAndPasses"]; !ok || passRes.Failed {
		t.Fatalf("test_passes.json missing pass record: %+v", results)
	}
	if failRes, ok := results["fixture/p TestFirstFails"]; !ok || !failRes.Failed {
		t.Fatalf("test_passes.json missing fail record: %+v", results)
	}
	if _, statErr := os.Stat(report.TempDir); statErr != nil {
		testcheck.NoError(t, statErr)
	}
	kept := testcheck.Must(os.ReadFile(filepath.Join(repo, processlock.StateDirectory, processlock.TestResults.Name())))(t)
	testcheck.WriteTextFile(t, repo, "p/extra_test.go", "package p\n\nimport \"testing\"\n\nfunc TestUncommitted(t *testing.T) {}\n")
	dirty, _ := RunLikeLanding(t.Context(), RunLikeOptions{Repo: repo, Packages: []string{"./p"}, Card: true, Log: io.Discard})
	if dirty.Recorded != 0 || dirty.Unkept == "" || !slices.Contains(dirty.Passed, "fixture/p TestUncommitted") ||
		string(testcheck.Must(os.ReadFile(filepath.Join(repo, processlock.StateDirectory, processlock.TestResults.Name())))(t)) != string(kept) {
		t.Fatalf("a run of a checkout holding uncommitted changes reported %+v and kept its results; want them run and none kept, saying why", dirty)
	}

	// Build/compile stderr is surfaced directly too, so a broken package never
	// needs a separate raw go test or go vet command to read the compiler error.
	broken := t.TempDir()
	writeModule(t, broken, map[string]string{
		"go.mod": "module broken\n\ngo 1.26\n",
		"b/b_test.go": `package b
import "testing"
func TestBroken(t *testing.T) { _ = missingSymbol }
`,
	})
	brokenGit := fixtureGit(t, broken)
	brokenGit("init", "-q")
	brokenGit("add", "-A")
	brokenGit("commit", "-q", "-m", "base")
	var buildLog bytes.Buffer
	_, buildErr := RunLikeLanding(t.Context(), RunLikeOptions{
		Repo:     broken,
		Packages: []string{"./b"},
		Log:      &buildLog,
	})
	if buildErr == nil || !strings.Contains(buildLog.String(), "undefined: missingSymbol") || !strings.Contains(buildErr.Error(), "undefined: missingSymbol") {
		t.Fatalf("build stderr missing compiler diagnostic:\nlog=%s\nerr=%v", buildLog.String(), buildErr)
	}
}
