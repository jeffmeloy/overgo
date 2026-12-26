package landing

import (
	"io"
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// pageLane is the fixture's webui lane: the browser tests of internal/p, run by go test under the switch that runs them.
var pageLane = lane{name: "webui", packages: []string{"./internal/p"}, command: []string{"test", "-json"},
	environment: []string{"OVERGO_WEBUI_LANE=1"}, testPrefix: "TestWebUIBrowser", gateOnly: true}

// pageTest is the fixture's browser test: it starts a program that is no Go of the module, and runs b alone.
const pageTest = "package p\n\nimport (\n\t\"os\"\n\t\"os/exec\"\n\t\"testing\"\n)\n\nfunc TestWebUIBrowserPage(t *testing.T) {\n\tif os.Getenv(\"OVERGO_WEBUI_LANE\") != \"1\" {\n\t\tt.Skip(\"a browser test runs in its lane\")\n\t}\n\tif err := exec.Command(\"git\", \"--version\").Run(); err != nil {\n\t\tt.Fatal(err)\n\t}\n\t_ = b()\n}\n"

// pageSource is internal/p, whose a answers answer and whose b the browser test runs.
func pageSource(answer string) string {
	return "package p\n\nfunc a() string { return \"" + answer + "\" }\n\nfunc b() string { return \"page\" }\n"
}

// TestTheWebUILaneKeepsItsBrowserTestsPasses holds SQA-689: the webui lane runs its browser tests by go test as every
// lane runs its tests, under the switch that runs them (without it a browser test skips, which is no pass), and keeps
// each one's pass and what it executed, though it starts a program that is no Go of the module (git here, a browser in
// the lane), so a later landing whose change the test did not run leaves it current and runs nothing (SQA-691: any
// process a test started had discarded its reach, rerunning it at every commit). The lane had its own runner, cmd/webui-lane, which ran all 168
// browser tests by -count=1 at every landing that reached them and kept no pass of any.
func TestTheWebUILaneKeepsItsBrowserTestsPasses(t *testing.T) {
	t.Parallel()
	t.Run("assembly callers", browserAssemblyCallers)
	ctx := withLanes(t.Context(), []lane{pageLane})
	fixture := newCheckedFixture(t, map[string]string{"internal/p/p.go": pageSource("base"), "internal/p/page_test.go": pageTest}, shippedCheck)
	land := func(answer string) string {
		t.Helper()
		fixture.write("internal/p/p.go", pageSource(answer))
		var said strings.Builder
		if _, err := Run(ctx, Options{Repo: fixture.repo, Ref: "row/do", Log: &said,
			Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")}); err != nil {
			t.Fatalf("the landing was refused: %v\n%s", err, said.String())
		}
		return said.String()
	}
	first := land("shipped")
	kept := testcheck.Must(plan.ReadTestResults(trunkAt(t, fixture.repo)))(t)
	var passed bool
	for key, result := range kept {
		passed = passed || strings.HasSuffix(key, "TestWebUIBrowserPage") && !result.Failed
	}
	if !passed || !strings.Contains(first, "webui passed") {
		t.Fatalf("the webui lane's browser test kept no pass (%v); the landing said:\n%s", kept, first)
	}
	// The next change edits what the browser test did not run: the one rule finds its kept pass current.
	fixture.write("internal/p/p.go", pageSource("shipped again"))
	next := &landing{home: trunkAt(t, fixture.repo), Options: Options{Repo: fixture.repo, Ref: "row/next", Log: io.Discard}, paths: []string{"internal/p/p.go"}, details: map[string]string{}}
	resolved, skipped, err := next.resolveLanes(ctx)
	if err != nil || len(resolved) != 0 || !slices.Contains(skipped, "webui") {
		t.Errorf("a change to what the browser test did not run resolved the lanes %+v, skipping %v (%v); want the webui lane skipped", resolved, skipped, err)
	}
}

// A browser pass through the old macro user survives an independent leaf.
// A pass through a guard of the new leaf is owed even if the guard returned early.
func browserAssemblyCallers(t *testing.T) {
	const file = "internal/p/leaf.s"
	const source = "internal/p/p.go"
	const stubs = `package p
func old()
func extra()
func guarded()
func page() { old() }
func optional(enabled bool) { if enabled { guarded() } }
`
	const prefix = `#include "textflag.h"
#define STEP(R) \
 ADDQ $1, R; \
 ADDQ $2, R
TEXT ·old(SB), NOSPLIT, $0-0
 STEP(AX)
 RET
`
	const leaf = "TEXT ·guarded(SB), NOSPLIT, $0-0\n"
	const added = leaf + " RET\n"
	for _, row := range []struct {
		name, before, after, other string
		narrow                     bool
	}{
		{"independent leaves", prefix, prefix + "\n// new leaves\nTEXT ·extra(SB),0,$0-0\n RET\n" + added, "", true},
		{"macro changed", prefix, strings.Replace(prefix, "$1", "$3", 1) + added, "", false},
		{"old user changed", prefix, strings.Replace(prefix, "STEP(AX)", "STEP(BX)", 1) + added, "", false},
		{"conditional", "#ifdef FAST\n" + prefix + "#endif\n", "#ifdef FAST\n" + prefix + "#endif\n" + added, "", false},
		{"shared macro", prefix, prefix + leaf + " STEP(AX)\n RET\n", "", false},
		{"new directive", prefix, prefix + "#define VALUE 1\n" + added, "", false},
		{"unknown symbol", prefix, prefix + strings.Replace(added, "guarded", "unknown", 1), "", false},
		{"indirect call", prefix, prefix + leaf + " CALL AX\n RET\n", "", false},
		{"symbol reference", prefix, prefix + leaf + " MOVQ ·old(SB), AX\n RET\n", "", false},
		{"shared data", prefix, prefix + added + "GLOBL ·word(SB), $8\n", "", false},
		{"existing leaf called from assembly", added, leaf + " NOP\n RET\n", "TEXT ·other(SB),0,$0-0\n CALL ·guarded(SB)\n RET\n", false},
		{"assembly caller", prefix, prefix + added, "TEXT ·other(SB),0,$0-0\n CALL ·guarded(SB)\n RET\n", false},
		{"extends old body", prefix, prefix + " NOP\n" + added, "", false},
		{"unfinished body", prefix, prefix + leaf, "", false},
	} {
		t.Run(row.name, func(t *testing.T) {
			f := newRepoFixture(t, map[string]string{source: stubs, file: row.before, "internal/p/other.s": row.other})
			f.write(file, row.after)
			changes := testcheck.Must(changesSince(newTreeAt(t.Context(), f.repo, ""), "HEAD"))(t)
			if !row.narrow {
				if !slices.Contains(changes.packageLevel, file) {
					t.Errorf("uncertain assembly lost package reach: %+v", changes)
				}
				return
			}
			home := trunkAt(t, f.repo)
			testcheck.NoError(t, plan.RecordTestReaches(home, map[string]plan.ExecutedReach{
				"page":  {Functions: []string{source + " page"}},
				"guard": {Functions: []string{source + " optional"}},
			}))
			kept := testcheck.Must(plan.ReadTestReach(home))(t)
			page, built := holdsAcross(kept["page"], "internal/p", changes)
			if !kept["page"].Ran(source+" page") || !page || len(built) != 0 || reachStillHolds(kept["guard"], "internal/p", changes) {
				t.Errorf("want only the guarded caller reached, got %+v", changes)
			}
		})
	}
}
