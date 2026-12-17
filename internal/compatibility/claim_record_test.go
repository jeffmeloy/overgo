package compatibility

import (
	"bytes"
	"os/exec"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestTheMatrixReadsEachClaimTestsLastPass holds a claim's standing to its test's last pass as the trunk's record keeps
// it (single-source/claim-record): a claim whose test passed at the head says so, one whose bound source moved after
// the pass says which file moved, and one whose test has no pass kept says that; none is refused. A claim had been
// rebound only by its test run again in a landing's fix stage, under an environment of its own.
func TestTheMatrixReadsEachClaimTestsLastPass(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	fixtureGit(t, root, "init", "-q")
	commit := func(message string) string {
		fixtureGit(t, root, "add", "-A")
		fixtureGit(t, root, "commit", "-qm", message)
		return fixtureGit(t, root, "rev-parse", "HEAD")
	}
	source := writeEvidence(t, root, "feature/feature.go", "package feature\n\nfunc Feature() {}\n", "func Feature(", roleSource)
	proof := writeEvidence(t, root, "feature/feature_test.go", "package feature\n\nfunc TestFeature() {}\n", "func TestFeature(", roleArtifact)
	other := writeEvidence(t, root, "feature/other_test.go", "package feature\n\nfunc TestOther() {}\n", "func TestOther(", roleArtifact)
	writeTestManifest(t, root, []claim{
		{ID: "feature", EvidenceTier: tierContract, Summary: "Feature works.", Evidence: []evidence{source, proof}},
		{ID: "other", EvidenceTier: tierContract, Summary: "Other works.", Evidence: []evidence{source, other}},
	}, testModels())
	passed := commit("claims")
	testcheck.NoError(t, plan.RecordEachTestResult(testcheck.Must(processlock.TrunkOf(t.Context(), root))(t), map[string]plan.TestResult{plan.PassedTest("overgo/feature", "TestFeature"): plan.TestResult{Commit: passed, Ended: time.Now()}}))
	standing := func() string {
		var out bytes.Buffer
		testcheck.NoError(t, Standings(t.Context(), &out, root))
		return out.String()
	}
	if got := standing(); !strings.Contains(got, "claim feature: TestFeature passed at "+passed[:12]) || strings.Contains(got, "moved") ||
		!strings.Contains(got, "claim other: TestOther has no pass kept") {
		t.Fatalf("the claims read before any source moved:\n%s", got)
	}
	testcheck.WriteTextFile(t, root, "feature/feature.go", "package feature\n\nfunc Feature() int { return 1 }\n")
	commit("move the source")
	if got := standing(); !strings.Contains(got, "claim feature: TestFeature passed at "+passed[:12]+", and feature/feature.go moved since") {
		t.Fatalf("the claims read after the source moved:\n%s", got)
	}
}

func fixtureGit(t *testing.T, root string, args ...string) string {
	t.Helper()
	command := exec.Command("git", append([]string{"-C", root, "-c", "user.name=fixture", "-c", "user.email=fixture@example.com"}, args...)...)
	out, err := command.CombinedOutput()
	if err != nil {
		t.Fatalf("git %v: %v: %s", args, err, out)
	}
	return strings.TrimSpace(string(out))
}
