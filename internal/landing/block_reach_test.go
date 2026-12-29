package landing

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

// A case expression is evaluated even when its body never runs. The
// expression lies between native coverage blocks. An edit outside the
// positive blocks can therefore change the result of the very same input.
func TestBlockReachReplaysFailures(t *testing.T) {
	t.Parallel()
	const source = `package work
func Pick(v int) int {
	switch {
	case v < 0:
		return -1
	default:
		return v
	}
}
`
	f := newRepoFixture(t, map[string]string{
		"work/pick.go": source,
		"work/pick_test.go": `package work
import "testing"
func TestPick(t *testing.T) {
	if Pick(0) != 0 { t.Fatal("wrong route") }
}
`,
	})
	covered := plan.NewCoveredRun(f.repo, "fixture", t.TempDir(), []string{"test", "-count=1", "./work"}, "./work", "TestPick", false)
	defer covered.Close()
	profile := filepath.Join(covered.Folder(), "profile.out")
	run := func() (string, error) {
		out, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{
			Path: "go", Args: covered.Arguments, Dir: f.repo,
		})
		return string(out), err
	}
	if out, err := run(); err != nil {
		t.Fatalf("baseline: %v\n%s", err, out)
	}
	raw := testcheck.Must(os.ReadFile(profile))(t)
	guard := strings.Count(strings.SplitN(source, "case ", 2)[0], "\n") + 1
	var hit, missed int
	for line := range strings.Lines(string(raw)) {
		if !strings.HasPrefix(line, "fixture/work/pick.go:") {
			continue
		}
		var first, col, last, end, statements, count int
		if _, err := fmt.Sscanf(line, "fixture/work/pick.go:%d.%d,%d.%d %d %d", &first, &col, &last, &end, &statements, &count); err != nil {
			t.Fatal(err)
		}
		if count == 0 {
			missed++
		} else {
			hit++
			if first <= guard && guard <= last {
				t.Fatalf("coverage now includes the guard, recheck block selection:\n%s", raw)
			}
		}
	}
	if hit == 0 || missed == 0 {
		t.Fatalf("wanted both taken and untaken blocks:\n%s", raw)
	}
	trunk := trunkAt(t, t.TempDir())
	base := f.git("rev-parse", "HEAD")
	const key = "fixture/work TestPick"
	reach := testcheck.Must(covered.Reach())(t)
	reach.Commit = base
	testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{key: reach}))
	results := map[string]plan.TestResult{key: {Commit: base, Lane: "models", Reads: map[string]string{}}}
	current := func() bool {
		return testcheck.Must(CurrentTestsAt(t.Context(), f.repo, "", trunk, results))(t)("models", "./work", key)
	}
	if !current() {
		t.Fatal("unchanged pass is already due")
	}
	f.write("work/pick.go", replaceOnce(t, source, "v < 0", "v <= 0"))
	f.git("commit", "-qam", "change only the case guard")
	if current() {
		t.Fatal("the pass survived a changed guard outside every covered block")
	}
	if out, err := run(); err == nil || !strings.Contains(out, "wrong route") {
		t.Fatalf("the replay did not fail its assertion: %v\n%s", err, out)
	}
}

// Use go test's own counters, the saved reach and the ordinary lane judgment.
func TestRetestImpact(t *testing.T) {
	t.Parallel()
	const file = "work/pick.go"
	const source = `package work
const (left = 1; right = 2)
func Pick(v int) int {
	switch v {
	case left:
		return scale(v)
	case right:
		return 7
	}
	return 0
}
func scale(v int) int { return v*2 }
`
	f := newRepoFixture(t, map[string]string{file: source, "work/pick_test.go": `package work
import "testing"
func TestPick(t *testing.T) {
	if Pick(left) != 2 { t.Fatal("wrong route") }
}
`})
	const key = "fixture/work TestPick"
	base := f.git("rev-parse", "HEAD")
	home := trunkAt(t, t.TempDir())
	ctx := withLanes(t.Context(), []lane{{name: "models", packages: []string{"./work"}}})
	run := plan.NewCoveredRun(f.repo, "fixture", t.TempDir(), []string{"test", "-count=1", "./work"}, "./work", "TestPick", false)
	defer run.Close()
	if out, err := processcontrol.CombinedOutput(ctx, processcontrol.Command{Path: "go", Args: run.Arguments, Dir: f.repo}); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	reach := testcheck.Must(run.Reach())(t)
	reach.Commit = base
	testcheck.NoError(t, plan.RecordTestReaches(home, map[string]plan.ExecutedReach{key: reach}))
	results := map[string]plan.TestResult{key: {Commit: base, Lane: "models", Wall: 3 * time.Second, Reads: map[string]string{}}}
	testcheck.NoError(t, plan.RecordEachTestResult(home, results))
	for _, tc := range []struct {
		name, edit      string
		overlap, shadow bool
	}{
		{"other case", strings.Replace(source, "return 7", "return 8", 1), false, true},
		{"executed case", strings.Replace(source, "scale(v)", "scale(v+1)", 1), false, false},
		{"guard", strings.Replace(source, "switch v", "switch v+1", 1), false, false},
		{"overlap", strings.Replace(strings.Replace(source, "return 7", "return 8", 1), "v*2", "v*3", 1), true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f.write(file, tc.edit)
			var log strings.Builder
			l := &landing{Options: Options{Repo: f.repo, Log: &log}, home: home, paths: []string{file}, details: map[string]string{}}
			testcheck.NoError(t, l.invariants(ctx))
			got := testcheck.Must(StandingResults(ctx, f.repo, home, results))(t)("models", "./work", key)
			if got.Holds || !strings.Contains(got.Due, "pick.go Pick") || strings.Contains(got.Due, "pick.go scale") != tc.overlap {
				t.Errorf("wrong rerun reasons: %+v", got)
			}
			if !strings.Contains(log.String(), "models 1 affected, 3s") || strings.Contains(log.String(), "1 overlapping") != tc.overlap || strings.Contains(log.String(), "1 predicted miss") != tc.shadow {
				t.Errorf("impact: %q", log.String())
			}
		})
	}
}
