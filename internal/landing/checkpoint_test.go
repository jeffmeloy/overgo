package landing

import (
	"context"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/testcheck"
)

// TestPushableCountsCarriedPasses uses the same test inventory and on-disk
// results as a re-test. No full run, local main branch or network is needed.
func TestPushableCountsCarriedPasses(t *testing.T) {
	t.Setenv(quietmachine.TestEnvironment, testcheck.MachineName("checkpoint"))
	const file = "internal/sample/sample.go"
	const source = "package sample\nfunc Used() int { return 1 }\n"
	fixture := newRepoFixture(t, map[string]string{
		"go.mod":                         "module overgo\n\ngo 1.26\n",
		".gitignore":                     "/.overgo-runtime/\n",
		file:                             source,
		"internal/sample/sample_test.go": "//go:build cudatest\n\npackage sample\nimport \"testing\"\nfunc TestOne(t *testing.T){ _=Used() }\nfunc TestTwo(t *testing.T){ _=Used() }\n",
	})
	ctx := context.WithValue(t.Context(), laneTableKey{}, []lane{{name: "cuda", tags: "cudatest", packages: []string{"./internal/sample"}}})
	trunk := testcheck.Must(processlock.TrunkOf(ctx, fixture.repo))(t)
	head := func() string { return fixture.git("rev-parse", "HEAD") }
	land := func(path, text string) string {
		fixture.write(path, text)
		fixture.git("add", path)
		fixture.git("commit", "-qm", "fixture")
		return head()
	}
	base := head()
	fixture.git("update-ref", "refs/remotes/origin/main", base)
	first := land(file, source+"func Other() int { return 0 }\n")
	check := func(want string) {
		t.Helper()
		got := testcheck.Must(PendingCheckpoint(ctx, trunk))(t)
		if got != want {
			t.Fatalf("pushable %q, want %q", got, want)
		}
	}
	one, two := plan.PassedTest("overgo/internal/sample", "TestOne"), plan.PassedTest("overgo/internal/sample", "TestTwo")
	save := func(key, commit string, failed, yielded bool) {
		t.Helper()
		result := plan.TestResult{Commit: commit, Lane: "cuda", Ended: time.Now(), Reads: map[string]string{}, Failed: failed, Yielded: yielded}
		testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{key: result}, "cuda"))
		reach := plan.ExecutedReach{Commit: commit, Machine: plan.MachineIdentity(), Functions: []string{file + " Used"}}
		testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: reach}))
	}
	save(one, base, false, false)
	check("")
	// A pass without its matching reach must not acquire credit from an
	// unchanged package or a later run on another device.
	unbound := plan.TestResult{Commit: first, Lane: "cuda", Ended: time.Now(), Reads: map[string]string{}}
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{two: unbound}, "cuda"))
	check("")
	save(two, first, false, false)
	check(first)
	release, _, err := quietmachine.Await(ctx, quietmachine.Current(), true, func() { t.Fatal("private resource is busy") })
	testcheck.NoError(t, err)
	check("")
	testcheck.NoError(t, release())
	// An interrupted lane does not erase the passes it actually recorded.
	yield := plan.TestResult{Commit: first, Lane: "cuda", Ended: time.Now(), Yielded: true}
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{plan.LaneTest("cuda"): yield}, "cuda"))
	check(first)
	milestone := land("docs/plan.json", "{}\n")
	check(milestone)
	changed := land(file, "package sample\nfunc Used() int {return 2}\n")
	check(milestone)
	// Several later edits leave the same changed function in place. A
	// historical search must stop at the change, including on a dirty tree.
	next := land("internal/sample/other.go", "package sample\nconst More = true\n")
	check(milestone)
	fixture.write(file, source)
	check(milestone)
	fixture.write(file, "package sample\nfunc Used() int {return 2}\n")
	changed = next
	save(one, changed, false, false)
	check("")
	save(two, changed, false, true)
	check("")
	save(two, changed, true, false)
	check("")
	save(two, changed, false, false)
	check(changed)
	stale := plan.ExecutedReach{Commit: changed, Machine: "another device", Functions: []string{file + " Used"}}
	testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{one: stale}))
	check("")
	save(one, changed, false, false)
	check(changed)
	data := t.TempDir()
	input := filepath.Join(data, "input")
	testcheck.WriteTextFile(t, data, "input", "before")
	read := plan.TestResult{Commit: changed, Lane: "cuda", Ended: time.Now(), Reads: map[string]string{input: plan.DataReadDigest(input)}}
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{one: read}, "cuda"))
	check(changed)
	testcheck.WriteTextFile(t, data, "input", "after changed")
	check("")
	save(one, changed, false, false)
	check(changed)
	// A verified exclusion is valid only for the lane and environment that
	// recorded it. An entire lane of exclusions is not a successful run.
	excluded := plan.TestResult{Commit: changed, Lane: "cuda", Ended: time.Now(), Reads: map[string]string{}, Inapplicable: true}
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{one: excluded}, "cuda"))
	check(changed)
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{two: excluded}, "cuda"))
	check("")
	save(two, changed, false, false)
	excluded.Lane = "models"
	excluded.Ended = time.Now()
	testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{one: excluded}, "cuda"))
	check("")
	save(one, changed, false, false)
	check(changed)
	// A new required test with no result leaves the previous milestone
	// available. An unrelated change cannot satisfy the missing test.
	land("internal/sample/new_test.go", "//go:build cudatest\n\npackage sample\nimport \"testing\"\nfunc TestNew(t *testing.T){}\n")
	check(changed)
	// On a divergent tracking ref a covered revision cannot fast-forward.
	side := fixture.git("commit-tree", "HEAD^{tree}", "-p", base, "-m", "diverged")
	save(one, side, false, false)
	check("")
	save(one, changed, false, false)
	check(changed)
	fixture.git("update-ref", "refs/remotes/origin/main", side)
	check("")
	fixture.git("update-ref", "refs/remotes/origin/main", changed)
	check("")
}
