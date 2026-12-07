package landing

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestOneRuleDecidesWhatRuns verifies that a landing selects a directly edited package's card tests by the one rule
// over records the re-test reads (CurrentTests): of a package whose one function the candidate changes, the test whose
// recorded pass executed that function runs, the test whose pass executed only another function does not, a test with
// no record runs, and a test whose pass was kept at other data runs; where the static reach of changed symbols ran every
// test that could name either function.
func TestOneRuleDecidesWhatRuns(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := func(arguments ...string) string {
		t.Helper()
		out, err := exec.Command("git", append([]string{"-C", root, "-c", "user.name=test", "-c", "user.email=test@example.com"}, arguments...)...).CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v\n%s", arguments, err, out)
		}
		return strings.TrimSpace(string(out))
	}
	git("init", "-q")
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "work/work.go", "package work\n\n// First doubles.\nfunc First(x int) int { return 2 * x }\n\n// Second triples.\nfunc Second(x int) int { return 3 * x }\n")
	testcheck.WriteTextFile(t, root, "work/work_model_test.go", "//go:build modeltest\n\npackage work\n\nimport \"testing\"\n\n"+
		"func TestFirst(t *testing.T) { _ = First(1) }\n\nfunc TestSecond(t *testing.T) { _ = Second(1) }\n\n"+
		"func TestNew(t *testing.T) { _ = t.Name() }\n\nfunc TestOtherData(t *testing.T) { _ = Second(2) }\n")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, processlock.StateDirectory), 0o700))
	key := func(test string) string { return plan.PassedTest("fixture/work", test) }
	digest, machine := plan.CurrentDataDigest(), plan.MachineIdentity()
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: base, DataDigest: digest, Ended: time.Now()}, key("TestFirst"), key("TestSecond")))
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: base, DataDigest: digest + "-other", Ended: time.Now()}, key("TestOtherData")))
	for test, function := range map[string]string{"TestFirst": "work/work.go First", "TestSecond": "work/work.go Second", "TestOtherData": "work/work.go Second"} {
		testcheck.NoError(t, plan.RecordTestReach(root, key(test), plan.ExecutedReach{Commit: base, Machine: machine, Functions: []string{function}}))
	}
	// The candidate changes First alone, as a landing's stage worktree holds it: in the working tree over the base.
	testcheck.WriteTextFile(t, root, "work/work.go", "package work\n\n// First doubles.\nfunc First(x int) int { return x + x }\n\n// Second triples.\nfunc Second(x int) int { return 3 * x }\n")

	l := &landing{Options: Options{Repo: root}}
	selected := testcheck.Must(l.reachedTests(t.Context(), lane{name: "models", tags: "modeltest"}, []string{"./work"}))(t)
	if got, want := selected["./work"], []string{"TestFirst", "TestNew", "TestOtherData"}; !slices.Equal(got, want) {
		t.Fatalf("the landing selects %q of ./work; want %q: the test that executed First, the one never recorded and the one kept at other data", got, want)
	}
}
