package landing

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestTrunkIsRedOnlyWhileATestFails holds the trunk's red to the tests' own records (red-from-records, the owner's
// "why red if no failure"): one row a case over a fixture whose model test TestConsumerModel reads shared.Value, a
// later commit editing unrelated or shared. The trunk is red while the test's last result failed at inputs no commit
// since changed, by what the failing run executed where its record says, else at the trunk's HEAD alone; a failure
// whose inputs changed is owed a rerun and a test that passed since is no failure; a run that failed no test leaves the
// trunk green. While red the gate refuses a change reaching no failing test and admits one reaching it, which runs the
// failing package before its commit, and a plan-only change; while green it admits any.
func TestTrunkIsRedOnlyWhileATestFails(t *testing.T) {
	// Serial: the rows read the lane table, set here to the fixture's.
	previous := lanes
	t.Cleanup(func() { lanes = previous })
	lanes = []lane{{
		name: "models", tags: CycleTags, command: []string{"test", "-json", "-p=1", "-timeout=0"},
		find: func(string) ([]string, error) { return []string{"./shared", "./consumer", "./unrelated"}, nil },
	}}
	key := plan.PassedTest("overgo/consumer", "TestConsumerModel")
	ran := plan.ExecutedReach{Machine: plan.MachineIdentity(), Functions: []string{"shared/shared.go Value"}}
	type commits struct{ base, head string }
	for _, row := range []struct {
		name, later string
		record      func(t *testing.T, root string, at commits)
		red         bool
	}{
		{"no failure", "unrelated", func(t *testing.T, root string, at commits) {
			testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: at.base, Ended: time.Now()}, key))
		}, false},
		{"failed at the trunk's HEAD", "unrelated", func(t *testing.T, root string, at commits) {
			testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: at.head, Failed: true, Ended: time.Now()}, key))
		}, true},
		{"failed before, what it ran unknown", "unrelated", func(t *testing.T, root string, at commits) {
			testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: at.base, Failed: true, Ended: time.Now()}, key))
		}, false},
		{"failed before, what it ran unchanged", "unrelated", func(t *testing.T, root string, at commits) {
			testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: at.base, Failed: true, Ended: time.Now()}, key))
			reach := ran
			reach.Commit = at.base
			testcheck.NoError(t, plan.RecordTestReach(root, key, reach))
		}, true},
		{"failed before, what it ran changed", "shared", func(t *testing.T, root string, at commits) {
			testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: at.base, Failed: true, Ended: time.Now()}, key))
			reach := ran
			reach.Commit = at.base
			testcheck.NoError(t, plan.RecordTestReach(root, key, reach))
		}, false},
		{"failed, then passed", "unrelated", func(t *testing.T, root string, at commits) {
			testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: at.base, Failed: true, Ended: time.Now()}, key))
			testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: at.head, Ended: time.Now()}, key))
		}, false},
		{"a run that failed no test", "unrelated", func(t *testing.T, root string, at commits) {
			testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: at.head, Failed: true, Ended: time.Now()}, plan.LaneTest("models")))
		}, false},
	} {
		t.Run(row.name, func(t *testing.T) {
			root := t.TempDir()
			git := fixtureGit(t, root)
			git("init", "-q")
			writeModule(t, root, map[string]string{
				"go.mod":                          "module overgo\n\ngo 1.26\n",
				"shared/shared.go":                "package shared\n\n// Value returns the shared value.\nfunc Value() int { return 1 }\n",
				"consumer/consumer.go":            "package consumer\n\nimport \"overgo/shared\"\n\n// Read returns shared.Value.\nfunc Read() int { return shared.Value() }\n",
				"consumer/consumer_model_test.go": "//go:build modeltest\n\npackage consumer\n\nimport \"testing\"\n\nfunc TestConsumerModel(t *testing.T) { _ = Read() }\n",
				"unrelated/unrelated.go":          "package unrelated\n\n// Other returns an unrelated value.\nfunc Other() int { return 1 }\n",
				".gitignore":                      "/" + processlock.StateDirectory + "/\n",
			})
			git("add", "-A")
			git("commit", "-q", "-m", "base")
			var at commits
			at.base = git("rev-parse", "HEAD")
			later := map[string]string{
				"unrelated": "package unrelated\n\n// Other returns an unrelated value.\nfunc Other() int { return 2 }\n",
				"shared":    "package shared\n\n// Value returns the shared value.\nfunc Value() int { return 2 }\n",
			}[row.later]
			testcheck.WriteTextFile(t, root, row.later+"/"+row.later+".go", later)
			git("commit", "-q", "-am", "later")
			at.head = git("rev-parse", "HEAD")
			testcheck.NoError(t, os.MkdirAll(filepath.Join(root, processlock.StateDirectory), 0o700))
			row.record(t, root, at)

			if failing := FailingTests(t.Context(), root); (len(failing) > 0) != row.red || row.red && !slices.Equal(failing, []string{key}) {
				t.Fatalf("the trunk fails %v; want red %t on %s", failing, row.red, key)
			}
			unrelated := &landing{Options: Options{Repo: root, Ref: "other/do"}, paths: []string{"unrelated/unrelated.go"}}
			if err := unrelated.checkRedRetest(t.Context()); (err != nil) != row.red || row.red && !strings.Contains(err.Error(), key) {
				t.Fatalf("a change reaching no failing test reads %v; want it refused %t, naming %s", err, row.red, key)
			}
			planOnly := &landing{Options: Options{Repo: root, Ref: PlanOnlyRef}, paths: []string{plan.Path}}
			if err := planOnly.checkRedRetest(t.Context()); err != nil {
				t.Fatalf("a plan-only change was refused: %v", err)
			}
			if !row.red {
				return
			}
			fix := &landing{Options: Options{Repo: root, Ref: "fix/do", Log: &bytes.Buffer{}}, paths: []string{"shared/shared.go"}, details: map[string]string{}}
			testcheck.NoError(t, fix.checkRedRetest(t.Context()))
			resolved, _, err := fix.resolveLanes(t.Context())
			testcheck.NoError(t, err)
			if len(resolved) != 1 || !slices.Equal(resolved[0].packages, []string{"./consumer"}) {
				t.Fatalf("a fix reaching the failing test resolves %+v; want ./consumer run before its commit", resolved)
			}
		})
	}
}
