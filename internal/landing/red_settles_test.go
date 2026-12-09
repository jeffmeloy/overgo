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
// later commit changing one file. The trunk is red while the test's last result failed and still holds by the one rule
// a pass is judged by (SQA-679), in the lane it was kept in: what the failing run executed, where its record says, else
// its lane's package reach, read the plan, an unrelated package's declarations and a spawning run as a pass's would; its
// own function or the data changing owes it a rerun. A failure kept in a lane the index lacks, the real-data lane or
// none, is judged by its package's own reach, so it stands at the trunk's HEAD and across the plan's edits, and goes
// once what it reads changes. A test that passed since is no failure, and a run that failed no test leaves the trunk
// green. While red the gate
// refuses a change reaching no failing test and admits one reaching it, which runs the failing package before its
// commit, and a plan-only change; while green it admits any.
func TestTrunkIsRedOnlyWhileATestFails(t *testing.T) {
	// Serial: the rows read the lane table, set here to the fixture's, and the data root, none but where a row sets one.
	t.Setenv("OVERGO_DATA_ROOT", "")
	previous := lanes
	t.Cleanup(func() { lanes = previous })
	lanes = []lane{{
		name: "models", tags: CycleTags, command: []string{"test", "-json", "-p=1", "-timeout=0"},
		find: func(string) ([]string, error) { return []string{"./shared", "./consumer", "./unrelated"}, nil },
	}}
	key := plan.PassedTest("overgo/consumer", "TestConsumerModel")
	ran := plan.ExecutedReach{Machine: plan.MachineIdentity(), Functions: []string{"shared/shared.go Value"}}
	const (
		consumerTest    = "//go:build modeltest\n\npackage consumer\n\nimport \"testing\"\n\nfunc TestConsumerModel(t *testing.T) { _ = Read() }\n"
		unrelatedSource = "package unrelated\n\n// Other returns an unrelated value.\nfunc Other() int { return 1 }\n"
	)
	type commits struct{ base, head string }
	// failedIn keeps the test failed in lane, at the trunk's HEAD where head says so and else at base, with what it ran
	// where reach is given; failedAt keeps it so at base in the models lane.
	failedIn := func(lane string, head bool, reach *plan.ExecutedReach) func(t *testing.T, root string, at commits) {
		return func(t *testing.T, root string, at commits) {
			commit := at.base
			if head {
				commit = at.head
			}
			testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: commit, Lane: lane, Failed: true, Ended: time.Now()}, key))
			if reach != nil {
				kept := *reach
				kept.Commit = commit
				testcheck.NoError(t, plan.RecordTestReach(root, key, kept))
			}
		}
	}
	failedAt := func(reach *plan.ExecutedReach) func(t *testing.T, root string, at commits) {
		return failedIn("models", false, reach)
	}
	spawning := &plan.ExecutedReach{Machine: plan.MachineIdentity(), Spawns: true}
	for _, row := range []struct {
		name, later, content string
		record               func(t *testing.T, root string, at commits)
		red                  bool
	}{
		{"no failure", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), func(t *testing.T, root string, at commits) {
			testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: at.base, Lane: "models", Ended: time.Now()}, key))
		}, false},
		{"failed at the trunk's HEAD", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), failedIn("models", true, nil), true},
		{"failed before, what it ran unknown, its lane unreached", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), failedAt(nil), true},
		{"failed at the trunk's HEAD, kept with no lane", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), failedIn("", true, nil), true},
		{"failed before, kept with no lane, nothing it reads changed", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), failedIn("", false, nil), true},
		{"failed before, kept with no lane, what it reads changed", "shared/shared.go", "package shared\n\n// Value returns the shared value.\nfunc Value() int { return 2 }\n", failedIn("", false, nil), false},
		{"failed reading the real data, the plan changed since", plan.Path, "{\"later\": true}\n", failedIn(RealDataLane, false, &ran), true},
		{"failed reading the real data starting a process, the plan changed since", plan.Path, "{\"later\": true}\n", failedIn(RealDataLane, false, spawning), true},
		{"failed before, what it ran unchanged", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), failedAt(&ran), true},
		{"failed before, what it ran changed", "shared/shared.go", "package shared\n\n// Value returns the shared value.\nfunc Value() int { return 2 }\n", failedAt(&ran), false},
		{"failed before, the plan changed since", plan.Path, "{\"later\": true}\n", failedAt(&ran), true},
		{"failed before starting a process, the plan changed since", plan.Path, "{\"later\": true}\n", failedAt(spawning), true},
		{"failed before, an unrelated package's declarations changed", "unrelated/unrelated.go", unrelatedSource + "\n// K is an unrelated constant.\nconst K = 1\n", failedAt(&ran), true},
		{"failed before, its own function changed", "consumer/consumer_model_test.go", strings.Replace(consumerTest, "_ = Read()", "_ = Read() + 1", 1), failedAt(&ran), false},
		{"failed before, its own function deleted", "consumer/consumer_model_test.go", "//go:build modeltest\n\npackage consumer\n", failedAt(&ran), false},
		{"failed before, the data changed", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), func(t *testing.T, root string, at commits) {
			failedAt(&ran)(t, root, at)
			t.Setenv("OVERGO_DATA_ROOT", t.TempDir())
		}, false},
		{"failed, then passed", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), func(t *testing.T, root string, at commits) {
			failedAt(nil)(t, root, at)
			testcheck.NoError(t, plan.RecordTestResults(root, plan.TestResult{Commit: at.head, Lane: "models", Ended: time.Now()}, key))
		}, false},
		{"a run that failed no test", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), func(t *testing.T, root string, at commits) {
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
				"consumer/consumer_model_test.go": consumerTest,
				"unrelated/unrelated.go":          unrelatedSource,
				plan.Path:                         "{}\n",
				".gitignore":                      "/" + processlock.StateDirectory + "/\n",
			})
			git("add", "-A")
			git("commit", "-q", "-m", "base")
			var at commits
			at.base = git("rev-parse", "HEAD")
			testcheck.WriteTextFile(t, root, row.later, row.content)
			git("commit", "-q", "-am", "later")
			at.head = git("rev-parse", "HEAD")
			testcheck.NoError(t, os.MkdirAll(filepath.Join(root, processlock.StateDirectory), 0o700))
			row.record(t, root, at)

			if failing := testcheck.Must(FailingTests(t.Context(), root))(t); (len(failing) > 0) != row.red || row.red && !slices.Equal(failing, []string{key}) {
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
			if len(resolved) != 0 || len(fix.deferredLanes) == 0 {
				t.Fatalf("a fix reaching the failing test resolves %+v, leaving %v; want ./consumer left to the re-test after its commit", resolved, fix.deferredLanes)
			}
		})
	}
}
