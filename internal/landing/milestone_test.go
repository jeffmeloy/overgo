package landing

import (
	"path/filepath"
	"slices"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

// TestCheckpointSurvivesLaterPartialRuns overwrites both individual results
// and one successful whole lane. Only the earlier complete run has both lanes.
func TestCheckpointSurvivesLaterPartialRuns(t *testing.T) {
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("full-lanes"))
	data := t.TempDir()
	t.Setenv("OVERGO_DATA_ROOT", data)
	testcheck.WriteTextFile(t, data, "overgodb-store/fixture", "")
	testcheck.WriteTextFile(t, data, "models/input", "original")
	digest := testcheck.Must(plan.CurrentDataDigest())(t)
	const file = "internal/p/p.go"
	const pkg = "./internal/p"
	f := newRepoFixture(t, map[string]string{
		"go.mod": "module overgo\n\ngo 1.26\n", ".gitignore": "/.overgo-runtime/\n",
		file:                          "package p\nfunc Read() int {return 0}\n",
		"internal/p/p_device_test.go": "//go:build cudatest\n\npackage p\nimport \"testing\"\nfunc TestDevice(t *testing.T){_=Read()}\n",
		"internal/p/p_model_test.go":  "//go:build modeltest\n\npackage p\nimport \"testing\"\nfunc TestModel(t *testing.T){_=Read()}\n",
	})
	f.git("update-ref", "refs/remotes/origin/main", "HEAD")
	ctx := withLanes(t.Context(), []lane{{name: "cuda", tags: cudaTag, packages: []string{pkg}}, {name: "models", tags: CycleTags, packages: []string{pkg}}})
	trunk := trunkAt(t, f.repo)
	land := func(path, body string) string {
		f.write(path, body)
		f.git("add", path)
		f.git("commit", "-qm", "fixture")
		return f.git("rev-parse", "HEAD")
	}
	green := land(file, "package p\nfunc Read() int {return 1}\n")
	save := func(records map[string]plan.TestResult) {
		t.Helper()
		testcheck.NoError(t, plan.RecordEachTestResult(trunk, records, "cuda", "models"))
	}
	check := func(want string) {
		t.Helper()
		if got := testcheck.Must(PendingCheckpoint(ctx, trunk))(t); got != want {
			t.Fatalf("pending %q, want %q", got, want)
		}
	}
	now := time.Now()
	model, device := plan.LaneTest("models"), plan.LaneTest("cuda")
	key := plan.PassedTest("overgo/internal/p", "TestDevice")
	save(map[string]plan.TestResult{device: {Commit: green, Ended: now, Reads: map[string]string{}}})
	testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: {Commit: green, Machine: plan.MachineIdentity(), Functions: []string{file + " Read"}}}))
	check("")
	save(map[string]plan.TestResult{model: {Commit: green, Ended: now, DataDigest: digest}})
	milestone := land(plan.Path, "{}\n")
	changed := land(file, "package p\nfunc Read() int {return 2}\n")
	save(map[string]plan.TestResult{
		key:   {Lane: "cuda", Commit: changed, Ended: time.Now(), Reads: map[string]string{}},
		model: {Commit: changed, Ended: time.Now(), Yielded: true, DataDigest: "different inputs"},
	})
	check(milestone)
	save(map[string]plan.TestResult{device: {Commit: changed, Ended: time.Now(), Reads: map[string]string{}}})
	check(milestone)
	if got := testcheck.Must(PendingCheckpoint(withLanes(ctx, append(retestLanes(ctx), lane{name: "additional", tags: "extra", packages: []string{pkg}})), trunk))(t); got != "" {
		t.Fatalf("changed lanes inherited %s", got)
	}
	testcheck.WriteTextFile(t, data, "models/input", "different inputs")
	check("")
	testcheck.WriteTextFile(t, data, "models/input", "original")
	// Even a matching data digest cannot override a failure on the checkpoint.
	save(map[string]plan.TestResult{model: {Commit: changed, Ended: time.Now(), DataDigest: testcheck.Must(plan.CurrentDataDigest())(t)}})
	check(changed)
	save(map[string]plan.TestResult{key: {Lane: "cuda", Commit: changed, Ended: time.Now(), Failed: true, Reads: map[string]string{}}})
	check("")
	newer := land(file, "package p\nfunc Read() int {return 3}\n")
	save(map[string]plan.TestResult{key: {Lane: "cuda", Commit: newer, Ended: time.Now(), Reads: map[string]string{}}})
	check("")
}

// TestOwedCheckpointSkipsCheckout refuses discovery until enough results
// have arrived to cover the recorded debt, including on a dirty plan edit.
func TestOwedCheckpointSkipsCheckout(t *testing.T) {
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("owed-checkpoint"))
	f := newRepoFixture(t, map[string]string{"go.mod": "module overgo\n\ngo 1.26\n", ".gitignore": "/.overgo-runtime/\n", "internal/p/p_device_test.go": "//go:build cudatest\n\npackage p\nimport \"testing\"\nfunc TestDevice(t *testing.T){}\nfunc TestSecond(t *testing.T){}\n"})
	f.git("update-ref", "refs/remotes/origin/main", "HEAD")
	f.write("internal/p/p.go", "package p\nfunc Read() int {return 1}\n")
	f.git("add", "internal/p/p.go")
	f.git("commit", "-qm", "source")
	base := f.git("rev-parse", "HEAD")
	f.write(plan.Path, "{}\n")
	f.git("add", plan.Path)
	f.git("commit", "-qm", "plan")
	f.write("docs/readme.md", "dirty\n")
	trunk := trunkAt(t, f.repo)
	before := time.Now()
	keys := []string{"overgo/internal/p TestDevice", "overgo/internal/p TestSecond"}
	testcheck.NoError(t, plan.RecordResults(trunk, nil, map[string]plan.LaneOwed{"cuda": {Commit: base, Read: before, Owed: 2, Tests: 2}}, "cuda"))
	found := 0
	ctx := withLanes(t.Context(), []lane{{name: "cuda", tags: cudaTag, find: func(string) ([]string, error) { found++; return []string{"./internal/p"}, nil }}})
	for i, key := range keys {
		testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{key: {Lane: "cuda", Commit: base, Ended: before.Add(time.Duration(i+1) * time.Second), Reads: map[string]string{}}}, "cuda"))
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: {Commit: base, Machine: plan.MachineIdentity(), Functions: []string{"internal/p/p.go Read"}}}))
		if i == 0 {
			// The lane still owes TestSecond on base. New landings leave
			// that declaration in place. None needs a checkout or go list.
			for _, file := range []string{"other.go", "another.go"} {
				f.write("internal/p/"+file, "package p\n")
				f.git("add", "internal/p/"+file)
				f.git("commit", "-qm", "unrelated production edit")
			}
		}
		got := testcheck.Must(PendingCheckpoint(ctx, trunk))(t)
		if i == 0 && (found != 0 || got != "") {
			t.Fatalf("still owed a test, discovered %d times, got %q", found, got)
		}
		if i == 1 && (found != 1 || got != f.git("rev-parse", "HEAD")) {
			t.Fatalf("debt cleared, discovered %d times, got %q", found, got)
		}
	}
}

// TestUnchangedTestBoundsTheCheckpointSearch checks the negative bound
// independently of a saved full run. Discovery sees a dirty checkout.
func TestUnchangedTestBoundsTheCheckpointSearch(t *testing.T) {
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("checkpoint-sibling"))
	const header = "//go:build cudatest\n\npackage p\nimport \"testing\"\n"
	const fixed = "internal/p/fixed_test.go"
	f := newRepoFixture(t, map[string]string{
		"go.mod": "module overgo\n\ngo 1.26\n", ".gitignore": "/.overgo-runtime/\n",
		fixed: header + "func TestFixed(t *testing.T){_=Read()}\n",
	})
	f.git("update-ref", "refs/remotes/origin/main", "HEAD")
	const source = "internal/p/p.go"
	f.write(source, "package p\nfunc Read() int {return 1}\n")
	f.git("add", source)
	f.git("commit", "-qm", "source")
	older := f.git("rev-parse", "HEAD")
	const sibling = "internal/p/new_test.go"
	f.write(sibling, header+"func TestNew(t *testing.T){}\n")
	f.git("add", sibling)
	f.git("commit", "-qm", "new test")
	head := f.git("rev-parse", "HEAD")
	trunk := trunkAt(t, f.repo)
	found := 0
	ctx := withLanes(t.Context(), []lane{{name: "cuda", tags: cudaTag, find: func(string) ([]string, error) { found++; return []string{"./internal/p"}, nil }}})
	save := func(name, commit string) {
		t.Helper()
		key := plan.PassedTest("overgo/internal/p", name)
		testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{key: {Commit: commit, Lane: "cuda", Ended: time.Now(), Reads: map[string]string{}}}, "cuda"))
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: {Commit: commit, Machine: plan.MachineIdentity(), Functions: []string{source + " Read"}}}))
	}
	// Head still owes a result. Its new test never ran at the old
	// revision and must not prevent discovery of the earlier pass.
	save("TestFixed", older)
	f.write(fixed, "package p\n")
	if got := testcheck.Must(PendingCheckpoint(ctx, trunk))(t); got != older || found != 1 {
		t.Fatalf("unrun sibling: searched %d inventories, got %q, want only %q", found, got, older)
	}
	f.git("restore", fixed)
	save("TestNew", head)
	testcheck.NoError(t, plan.RecordResults(trunk, nil, map[string]plan.LaneOwed{"cuda": {Commit: head, Read: time.Now(), Owed: 2, Tests: 2}}, "cuda"))
	f.write(fixed, "package p\n")
	if got := testcheck.Must(PendingCheckpoint(ctx, trunk))(t); got != older {
		t.Fatalf("new test hid earlier pass, got %q, want %q", got, older)
	}
	// Replacing the unchanged test's only result removes the earlier
	// proof. No historical inventory is necessary even in this package.
	f.git("restore", fixed)
	save("TestFixed", head)
	f.write(fixed, "package p\n")
	found = 0
	if got := testcheck.Must(PendingCheckpoint(ctx, trunk))(t); got != "" || found != 0 {
		t.Fatalf("searched %d inventories despite the unchanged test, got %q", found, got)
	}
}

// TestCheckpointSearchSkipsUncoveredHistory compares dispatch with the re-test
// rule at every revision. The one test present at all of them executed
// a function that changed before the runner reported any new results.
func TestCheckpointSearchSkipsUncoveredHistory(t *testing.T) {
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("checkpoint-history"))
	data := t.TempDir()
	t.Setenv("OVERGO_DATA_ROOT", data)
	testcheck.WriteTextFile(t, data, "overgodb-store/fixture", "")
	testcheck.WriteTextFile(t, data, "models/input", "original")
	const source = "internal/p/p.go"
	const original = "package p\nfunc Read() int {return 0}\n"
	const test = "internal/p/p_device_test.go"
	const header = "//go:build cudatest\n\npackage p\nimport \"testing\"\n"
	f := newRepoFixture(t, map[string]string{
		"go.mod": "module overgo\n\ngo 1.26\n", ".gitignore": "/.overgo-runtime/\n",
		source: original, test: header + "func TestDevice(t *testing.T){_=Read()}\n",
	})
	base := f.git("rev-parse", "HEAD")
	f.git("update-ref", "refs/remotes/origin/main", base)
	trunk := trunkAt(t, f.repo)
	key := plan.PassedTest("overgo/internal/p", "TestDevice")
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{
		key: {Lane: "cuda", Commit: base, Ended: time.Now(), Reads: map[string]string{}},
	}, "cuda"))
	testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{
		key: {Commit: base, Machine: plan.MachineIdentity(), Functions: []string{source + " Read"}},
	}))
	inventories := 0
	ctx := withLanes(t.Context(), []lane{{name: "cuda", tags: cudaTag, find: func(string) ([]string, error) {
		inventories++
		return []string{"./internal/p"}, nil
	}}})
	var commits []string
	land := func(file, contents string) {
		f.write(file, contents)
		f.git("add", file)
		f.git("commit", "-qm", "fixture")
		commits = append(commits, f.git("rev-parse", "HEAD"))
	}
	check := func(want string, maxInventories int) {
		t.Helper()
		results := testcheck.Must(plan.ReadTestResults(trunk))(t)
		var exhaustive string
		for _, commit := range slices.Backward(commits) {
			current := testcheck.Must(CurrentTestsAt(ctx, f.repo, commit, trunk, results))(t)
			if current("cuda", "./internal/p", key) {
				exhaustive = commit
				break
			}
		}
		if exhaustive != want {
			t.Fatalf("exhaustive search got %q, want %q", exhaustive, want)
		}
		for _, dirty := range []bool{false, true} {
			if dirty {
				f.write(source, original+"// local edit\n")
			}
			inventories = 0
			got := testcheck.Must(PendingCheckpoint(ctx, trunk))(t)
			if got != exhaustive || inventories > maxInventories {
				t.Errorf("dirty %t: got %q after %d inventories, want %q after at most %d", dirty, got, inventories, exhaustive, maxInventories)
			}
			if dirty {
				f.git("restore", source)
			}
		}
	}
	land(source, "package p\nfunc Read() int {return 1}\n")
	testcheck.NoError(t, plan.RecordResults(trunk, nil, map[string]plan.LaneOwed{"cuda": {Commit: commits[0], Read: time.Now(), Owed: 1, Tests: 1}}, "cuda"))
	land("internal/p/other.go", "package p\n")
	land("internal/p/more.go", "package p\n")
	check("", 0)
	// Restoring the executed function makes the old pass useful again.
	land(source, original)
	green := commits[3]
	check(green, 1)
	land(source, "package p\nfunc Read() int {return 2}\n")
	check(green, 1)
	// The surviving revision ran the same code. A changed external input
	// or machine rules it out before even its lane packages are listed.
	save := func(digest string, reads map[string]string) {
		t.Helper()
		testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{
			key: {Lane: "cuda", Commit: base, Ended: time.Now(), DataDigest: digest, Reads: reads},
		}, "cuda"))
	}
	digest := testcheck.Must(plan.CurrentDataDigest())(t)
	path := filepath.Join(data, "models", "input")
	reads := map[string]string{path: plan.DataReadDigest(path)}
	save(digest, nil)
	check(green, 1)
	testcheck.WriteTextFile(t, data, "references/new", "another model")
	check("", 0)
	save(digest, reads)
	check(green, 1)
	testcheck.WriteTextFile(t, data, "models/input", "changed weights")
	check("", 0)
	save("", map[string]string{})
	for _, reach := range []plan.ExecutedReach{
		{Commit: base, Machine: "another machine", Functions: []string{source + " Read"}},
		{Commit: commits[0], Machine: plan.MachineIdentity(), Spawns: true},
		{Commit: commits[1], Machine: plan.MachineIdentity()},
	} {
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: reach}))
		check("", 0)
	}
}
