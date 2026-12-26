package landing

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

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
	profile := filepath.Join(t.TempDir(), "profile.out")
	run := func() (string, error) {
		out, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{
			Path: "go", Args: []string{"test", "-count=1", "-coverprofile=" + profile, "./work"}, Dir: f.repo,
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
	reach := plan.ExecutedReach{Commit: base, Machine: plan.MachineIdentity(), Functions: testcheck.Must(plan.ExecutedFunctions(f.repo, "fixture", profile))(t)}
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
