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
// own function or the data changing owes it a rerun. A failure kept in a lane the index lacks, a retired lane or
// none, is judged by its package's own reach, so it stands at the trunk's HEAD and across the plan's edits, and goes
// once what it reads changes. A test that passed since is no failure, and a run that failed no test leaves the trunk
// green. While red the gate
// refuses a change reaching no failing test and admits one reaching it, which runs the failing package before its
// commit, and a plan-only change; while green it admits any.
func TestTrunkIsRedOnlyWhileATestFails(t *testing.T) {
	// Serial: the data root is none but where a row sets one.
	t.Setenv("OVERGO_DATA_ROOT", "")
	ctx := withLanes(t.Context(), []lane{{
		name: "models", tags: CycleTags, command: []string{"test", "-json", "-p=1", "-timeout=0"},
		find: func(string) ([]string, error) { return []string{"./shared", "./consumer", "./unrelated"}, nil },
	}})
	key := plan.PassedTest("overgo/consumer", "TestConsumerModel")
	ran := plan.ExecutedReach{Machine: plan.MachineIdentity(), Functions: []string{"shared/shared.go Value"}}
	const (
		changedData     = "failed before, the data changed"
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
			testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{key: plan.TestResult{Commit: commit, Lane: lane, Failed: true, Ended: time.Now()}}))
			if reach != nil {
				kept := *reach
				kept.Commit = commit
				testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, root), map[string]plan.ExecutedReach{key: kept}))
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
			testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{key: plan.TestResult{Commit: at.base, Lane: "models", Ended: time.Now()}}))
		}, false},
		{"failed at the trunk's HEAD", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), failedIn("models", true, nil), true},
		{"failed before, what it ran unknown, its lane unreached", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), failedAt(nil), true},
		{"failed at the trunk's HEAD, kept with no lane", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), failedIn("", true, nil), true},
		{"failed before, kept with no lane, nothing it reads changed", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), failedIn("", false, nil), true},
		{"failed before, kept with no lane, what it reads changed", "shared/shared.go", "package shared\n\n// Value returns the shared value.\nfunc Value() int { return 2 }\n", failedIn("", false, nil), false},
		{"failed before, what it ran unchanged", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), failedAt(&ran), true},
		{"failed before, what it ran changed", "shared/shared.go", "package shared\n\n// Value returns the shared value.\nfunc Value() int { return 2 }\n", failedAt(&ran), false},
		{"failed before, the plan changed since", plan.Path, "{\"later\": true}\n", failedAt(&ran), true},
		{"failed before starting a process, the plan changed since", plan.Path, "{\"later\": true}\n", failedAt(spawning), true},
		{"failed before, an unrelated package's declarations changed", "unrelated/unrelated.go", unrelatedSource + "\n// K is an unrelated constant.\nconst K = 1\n", failedAt(&ran), true},
		{"failed before, its own function changed", "consumer/consumer_model_test.go", strings.Replace(consumerTest, "_ = Read()", "_ = Read() + 1", 1), failedAt(&ran), false},
		{"failed before, its own function deleted", "consumer/consumer_model_test.go", "//go:build modeltest\n\npackage consumer\n", failedAt(&ran), false},
		{changedData, "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), func(t *testing.T, root string, at commits) {
			failedAt(&ran)(t, root, at)
			t.Setenv("OVERGO_DATA_ROOT", t.TempDir())
		}, false},
		{"failed, then passed", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), func(t *testing.T, root string, at commits) {
			failedAt(nil)(t, root, at)
			testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{key: plan.TestResult{Commit: at.head, Lane: "models", Ended: time.Now()}}))
		}, false},
		{"a run that failed no test", "unrelated/unrelated.go", strings.Replace(unrelatedSource, "1", "2", 1), func(t *testing.T, root string, at commits) {
			testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, root), map[string]plan.TestResult{plan.LaneTest("models"): plan.TestResult{Commit: at.head, Failed: true, Ended: time.Now()}}))
		}, false},
	} {
		t.Run(row.name, func(t *testing.T) {
			// The one row that changes the environment restores it before
			// any of the independent checkouts resume.
			if row.name != changedData {
				t.Parallel()
			}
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

			if failing := testcheck.Must(FailingTests(ctx, trunkAt(t, root)))(t); (len(failing) > 0) != row.red || row.red && !slices.Equal(failing, []string{key}) {
				t.Fatalf("the trunk fails %v; want red %t on %s", failing, row.red, key)
			}
			unrelated := &landing{home: trunkAt(t, root), Options: Options{Repo: root, Ref: "other/do"}, paths: []string{"unrelated/unrelated.go"}}
			if err := unrelated.checkRedRetest(ctx); (err != nil) != row.red || row.red && !strings.Contains(err.Error(), key) {
				t.Fatalf("a change reaching no failing test reads %v; want it refused %t, naming %s", err, row.red, key)
			}
			planOnly := &landing{home: trunkAt(t, root), Options: Options{Repo: root, Ref: PlanOnlyRef}, paths: []string{plan.Path}}
			if err := planOnly.checkRedRetest(ctx); err != nil {
				t.Fatalf("a plan-only change was refused: %v", err)
			}
			if !row.red {
				return
			}
			fix := &landing{home: trunkAt(t, root), Options: Options{Repo: root, Ref: "fix/do", Log: &bytes.Buffer{}}, paths: []string{"shared/shared.go"}, details: map[string]string{}}
			testcheck.NoError(t, fix.checkRedRetest(ctx))
		})
	}
}

// TestADeletedTestLeavesTheRecords holds the trunk's records to the tests and lanes it still has (SQA-749): a failure
// kept for a test since deleted, from its package's files or with its package, fails nothing, so the trunk reads green;
// and a landing's record of its passes drops it, with what it executed, and the lanes kept whole that the re-test no
// longer runs, a retired lane's and one kept with a package, keeping the lane it runs. Six deleted tests' failures had
// kept every reading of the trunk's red off its fast path, and 87 retired lane keys stayed in test_passes.json.
func TestADeletedTestLeavesTheRecords(t *testing.T) {
	t.Parallel()
	ctx := withLanes(t.Context(), []lane{{name: "models", tags: CycleTags, command: []string{"test", "-json"}, packages: []string{"./internal/p"}}})
	source := func(answer string) string { return "package p\n\nfunc a() string { return \"" + answer + "\" }\n" }
	// The module is overgo's, whose import paths name a failing test's package (moduleRelativePackage).
	fixture := newCheckedFixture(t, map[string]string{
		"go.mod":               "module overgo\n\ngo 1.26\n",
		"internal/p/p.go":      source("base"),
		"internal/p/p_test.go": "package p\n\nimport \"testing\"\n\nfunc TestKept(t *testing.T) { _ = a() }\n",
	}, shippedCheck)
	head := fixture.git("rev-parse", "HEAD")
	deleted, gone := plan.PassedTest("overgo/internal/p", "TestDeleted"), plan.PassedTest("overgo/internal/gone", "TestGone")
	live, retired, perPackage := plan.LaneTest("models"), plan.LaneTest("real-data"), plan.LaneTest("models")+" ./internal/p"
	failure := plan.TestResult{Commit: head, Lane: "models", Failed: true, Ended: time.Now(), Reads: map[string]string{}}
	testcheck.NoError(t, plan.RecordEachTestResult(trunkAt(t, fixture.repo), map[string]plan.TestResult{deleted: failure, gone: failure,
		live: {Commit: head, Ended: time.Now()}, retired: {Commit: head, Ended: time.Now()}, perPackage: {Commit: head, Ended: time.Now()}}))
	testcheck.NoError(t, plan.RecordTestReaches(trunkAt(t, fixture.repo), map[string]plan.ExecutedReach{deleted: {Commit: head, Machine: plan.MachineIdentity(), Functions: []string{"internal/p/p.go a"}}}))
	if failing := testcheck.Must(FailingTests(ctx, trunkAt(t, fixture.repo)))(t); len(failing) != 0 {
		t.Errorf("the trunk is red with %v, tests it no longer has", failing)
	}
	fixture.write("internal/p/p.go", source("shipped"))
	var said strings.Builder
	if _, err := Run(ctx, Options{Repo: fixture.repo, Ref: "row/do", Log: &said,
		Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")}); err != nil {
		t.Fatalf("the landing was refused: %v\n%s", err, said.String())
	}
	results := testcheck.Must(plan.ReadTestResults(trunkAt(t, fixture.repo)))(t)
	for key, want := range map[string]bool{plan.PassedTest("overgo/internal/p", "TestKept"): true, live: true, deleted: false, gone: false, retired: false, perPackage: false} {
		if _, held := results[key]; held != want {
			t.Errorf("after a landing test_passes.json holds %s: %t; want %t", key, held, want)
		}
	}
	if _, held := testcheck.Must(plan.ReadTestReach(trunkAt(t, fixture.repo)))(t)[deleted]; held {
		t.Errorf("after a landing test_reach.json holds %s, deleted", deleted)
	}
}

// TestUncommittedDeletionKeepsTheTrunkFailure checks the record a background lane writes while the lead edits a test.
func TestUncommittedDeletionKeepsTheTrunkFailure(t *testing.T) {
	t.Parallel()
	const file = "internal/p/live_test.go"
	const source = "//go:build modeltest\n\npackage p\nimport \"testing\"\nfunc TestLive(t *testing.T) { _ = a() }\n"
	fixture := newCheckedFixture(t, map[string]string{
		"go.mod":          "module overgo\n\ngo 1.26\n",
		"internal/p/p.go": "package p\nfunc a() int { return 1 }\n",
		file:              source,
	}, shippedCheck)
	root := fixture.repo
	trunk := trunkAt(t, root)
	ctx := withLanes(t.Context(), []lane{{name: "models", tags: CycleTags, command: []string{"test", "-json"}, packages: []string{"./internal/p"}}})
	key := plan.PassedTest("overgo/internal/p", "TestLive")
	result := plan.TestResult{Commit: fixture.git("rev-parse", "HEAD"), Lane: "models", Ended: time.Now(), Reads: map[string]string{}}
	reach := plan.ExecutedReach{Commit: result.Commit, Machine: plan.MachineIdentity(), Functions: []string{"internal/p/p.go a"}}
	result.Failed = true
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{key: result}))
	testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: reach}))
	result.Failed = false
	check := func(stage string, held bool) {
		t.Helper()
		// A different package finishes in the background, flushing both tables.
		other := plan.PassedTest("fixture/elsewhere", "TestOther")
		testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{other: result}))
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{other: reach}))
		failed := testcheck.Must(FailingTests(ctx, trunk))(t)
		record := testcheck.Must(plan.ReadTestResults(trunk))(t)[key]
		_, covered := testcheck.Must(plan.ReadTestReach(trunk))(t)[key]
		if slices.Contains(failed, key) != held || record.Failed != held || covered != held {
			t.Errorf("%s: failing %q, recorded failure %t, coverage %t, want held %t", stage, failed, record.Failed, covered, held)
		}
	}
	check("committed", true)
	fixture.write(file, "package p\n// TestLive is being edited.\n")
	check("editing", true)
	testcheck.NoError(t, os.Remove(filepath.Join(root, file)))
	fixture.git("add", "-u")
	check("staged", true)
	fixture.git("restore", "--source=HEAD", "--staged", "--worktree", file)
	check("restored", true)
	fixture.git("rm", "-q", file)
	fixture.git("commit", "-qm", "remove the check")
	check("removed", false)
}
