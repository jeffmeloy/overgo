package landing

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// fixtureGit runs git in the fixture repository at root as a fixed author, saying its output trimmed, and fails t on
// an error.
func fixtureGit(t *testing.T, root string) func(arguments ...string) string {
	return func(arguments ...string) string {
		t.Helper()
		out, err := exec.Command("git", append([]string{"-C", root, "-c", "user.name=test", "-c", "user.email=test@example.com"}, arguments...)...).CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v\n%s", arguments, err, out)
		}
		return strings.TrimSpace(string(out))
	}
}

// TestAnUnjudgedTestFallsBackToItsOwnLanesReach verifies that a test executed reach cannot judge (a pass with no
// reach kept, or one that starts a process) is judged by the package reach of its own lane, a gate lane as well as the
// cycle's (SQA-661: the fallback knew only the cycle's lanes and called every cuda and models-host test current): a
// change to an unrelated package keeps the cuda lane's tests current, a change to their own package runs them, and a
// lane the reach does not know runs its tests.
func TestAnUnjudgedTestFallsBackToItsOwnLanesReach(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	testcheck.WriteTextFile(t, root, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, root, "internal/work/work.go", "package work\n\n// Do works.\nfunc Do() int { return 1 }\n")
	testcheck.WriteTextFile(t, root, "internal/work/work_cuda_test.go", "//go:build cudatest\n\npackage work\n\nimport \"testing\"\n\n"+
		"func TestWork(t *testing.T) { _ = Do() }\n\nfunc TestSpawns(t *testing.T) { _ = Do() }\n")
	testcheck.WriteTextFile(t, root, "internal/other/other.go", "package other\n\n// Else is elsewhere.\nfunc Else() int { return 2 }\n")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	base := git("rev-parse", "HEAD")
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, processlock.StateDirectory), 0o700))
	key := func(test string) string { return plan.PassedTest("fixture/internal/work", test) }
	testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: base, DataDigest: plan.CurrentDataDigest(), Ended: time.Now()}, key("TestWork"), key("TestSpawns")))
	testcheck.NoError(t, plan.RecordTestReach(root, key("TestSpawns"), plan.ExecutedReach{Commit: base, Machine: plan.MachineIdentity(), Spawns: true, Functions: []string{"internal/work/work.go Do"}}))
	current := func() func(lane, pkg, key string) bool {
		return CurrentTests(t.Context(), root, root, plan.ReadTestResults(root))
	}

	testcheck.WriteTextFile(t, root, "internal/other/other.go", "package other\n\n// Else is elsewhere.\nfunc Else() int { return 3 }\n")
	elsewhere := current()
	for _, test := range []string{"TestWork", "TestSpawns"} {
		if !elsewhere("cuda", "./internal/work", key(test)) {
			t.Errorf("a change to an unrelated package ran the cuda lane's %s", test)
		}
	}
	if elsewhere("nonesuch", "./internal/work", key("TestWork")) {
		t.Error("a lane the reach does not know kept its test current")
	}

	testcheck.WriteTextFile(t, root, "internal/work/work.go", "package work\n\n// Do works.\nfunc Do() int { return 4 }\n")
	own := current()
	for _, test := range []string{"TestWork", "TestSpawns"} {
		if own("cuda", "./internal/work", key(test)) {
			t.Errorf("a change to its own package kept the cuda lane's %s current", test)
		}
	}
}
