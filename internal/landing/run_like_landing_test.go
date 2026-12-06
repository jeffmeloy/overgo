package landing

import (
	"bytes"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/cuda/driver"
	"overgo/internal/dataroot"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestARunLikeALandingRecordsWhatItRan verifies tools-not-hands/run-like-a-landing:
// RunLikeLanding runs tests in the landing's stable environment (TMPDIR,
// driver identity, OVERGO_DATA_DIGEST, and OVERGO_CUDA_TEST=1 when Card is
// set), continues past the first failure without -failfast, and records both
// passing and failing results in test_passes.json.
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
	if !slices.Equal(report.Passed, []string{"fixture/p TestSecondStillRunsAndPasses"}) {
		t.Fatalf("report.Passed = %v; want TestSecondStillRunsAndPasses (must not stop at first failure)", report.Passed)
	}
	if !slices.Equal(report.Failed, []string{"fixture/p TestFirstFails"}) {
		t.Fatalf("report.Failed = %v; want TestFirstFails", report.Failed)
	}
	if report.Recorded != 2 || !strings.Contains(report.TempDir, "overgo-gate-tmp") {
		t.Fatalf("report = %+v; want Recorded=2 and landing TempDir", report)
	}
	results := plan.ReadTestResults(repo)
	if passRes, ok := results["fixture/p TestSecondStillRunsAndPasses"]; !ok || passRes.Failed {
		t.Fatalf("test_passes.json missing pass record: %+v", results)
	}
	if failRes, ok := results["fixture/p TestFirstFails"]; !ok || !failRes.Failed {
		t.Fatalf("test_passes.json missing fail record: %+v", results)
	}
	if _, statErr := os.Stat(report.TempDir); statErr != nil {
		testcheck.NoError(t, statErr)
	}
}
