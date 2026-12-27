package landing

import (
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestBrowserReachReuseMatchesFreshSelection compares the lane's shared
// binary with fresh builds under the original linker settings. Each test
// must execute the shared initializer independently, including on failure.
func TestBrowserReachReuseMatchesFreshSelection(t *testing.T) {
	t.Parallel()
	const pkg = "./internal/server"
	const file = "internal/server/page.go"
	const source = `package server
import "sync"
func setup() int { return 10 }
var once = sync.OnceValue(setup)
func left() int { return once()+1 }
func right() int { return once()+2 }
`
	f := newRepoFixture(t, map[string]string{
		file: source,
		"internal/server/page_test.go": `package server
import "testing"
func TestWebUIBrowserLeft(t *testing.T) { if left()!=11 { t.Fatal("bad left") } }
func TestWebUIBrowserRight(t *testing.T) { if right()!=12 { t.Fatal("bad right") } }
`,
	})
	base := f.git("rev-parse", "HEAD")
	trunk := trunkAt(t, f.repo)
	web := hostLanes()[0]
	web.packages = []string{pkg}
	web.shared = nil
	ctx := withLanes(t.Context(), []lane{web})
	candidate := web.cycle(web.command)
	fresh := candidate
	fresh.Command = slices.DeleteFunc(slices.Clone(candidate.Command), func(arg string) bool { return strings.HasPrefix(arg, "-ldflags=") })
	names := testcheck.Must(candidate.Tests(f.repo, pkg))(t)
	if len(names) != 2 {
		t.Fatalf("listed %v", names)
	}
	run := func(lane CycleLane, scratch, name string, fail bool) []string {
		t.Helper()
		result, err := RunLaneTest(ctx, LaneTest{Root: f.repo, Module: "fixture", Scratch: scratch, Lane: lane, Package: pkg, Test: name})
		if (err != nil) != fail || fail && !strings.Contains(result.Report.FailedAssertion(name), "bad left") {
			t.Fatalf("%s: got %v, want failure %t", name, err, fail)
		}
		testcheck.NoError(t, result.ReachErr)
		return result.Reach.Functions
	}
	scratch := t.TempDir()
	results := map[string]plan.TestResult{}
	reaches := map[string]plan.ExecutedReach{}
	for _, name := range names {
		want := run(fresh, t.TempDir(), name, false)
		got := run(candidate, scratch, name, false)
		if !slices.Equal(got, want) || !slices.Contains(got, file+" setup") {
			t.Fatalf("%s executed %v, fresh %v", name, got, want)
		}
		key := plan.PassedTest("fixture/internal/server", name)
		reaches[key] = plan.ExecutedReach{Commit: base, Machine: plan.MachineIdentity(), Functions: got}
		results[key] = plan.TestResult{Commit: base, Lane: "webui", Reads: map[string]string{}}
	}
	if files := testcheck.Must(filepath.Glob(filepath.Join(scratch, "lane-binaries", "*.test")))(t); len(files) != 1 {
		t.Fatalf("want one shared test binary, got %v", files)
	}
	// A caller requesting the ordinary link must not receive the
	// browser binary just because it shares the same scratch directory.
	run(fresh, scratch, names[0], false)
	if files := testcheck.Must(filepath.Glob(filepath.Join(scratch, "lane-binaries", "*.test")))(t); len(files) != 2 {
		t.Fatalf("different linker settings shared a binary: %v", files)
	}
	testcheck.NoError(t, plan.RecordTestReaches(trunk, reaches))
	for _, change := range []struct {
		from, to string
		shared   bool
	}{{"once()+1", "once()+3", false}, {"return 10", "return 30", true}} {
		f.write(file, strings.Replace(source, change.from, change.to, 1))
		current := testcheck.Must(CurrentTestsAt(ctx, f.repo, "", trunk, results))(t)
		for _, name := range names {
			due := change.shared || strings.HasSuffix(name, "Left")
			if current("webui", pkg, plan.PassedTest("fixture/internal/server", name)) == due {
				t.Fatalf("%s after %s: want due %t", name, change.from, due)
			}
		}
		if !change.shared {
			for _, lane := range []CycleLane{candidate, fresh} {
				run(lane, t.TempDir(), "TestWebUIBrowserLeft", true)
			}
		}
	}
}
