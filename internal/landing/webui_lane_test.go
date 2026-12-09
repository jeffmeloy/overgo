package landing

import (
	"io"
	"slices"
	"strings"
	"testing"

	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestTheWebUILaneKeepsItsBrowserTestsPasses holds SQA-689: the webui lane runs its browser tests by go test as every
// lane runs its tests, under the switch that runs them (without it a browser test skips, which is no pass), and keeps
// each one's pass and what it executed, though it starts a program that is no Go of the module (git here, a browser in
// the lane), so a later landing whose change the test did not run leaves it current and runs nothing (SQA-691: any
// process a test started had discarded its reach, rerunning it at every commit). The lane had its own runner, cmd/webui-lane, which ran all 168
// browser tests by -count=1 at every landing that reached them and kept no pass of any.
func TestTheWebUILaneKeepsItsBrowserTestsPasses(t *testing.T) {
	// Serial: it names the lanes the landings take, not the host's own.
	gated := lanes
	lanes = []lane{{name: "webui", packages: []string{"./internal/p"}, command: []string{"test", "-json"},
		environment: []string{"OVERGO_WEBUI_LANE=1"}, testPrefix: "TestWebUIBrowser", gateOnly: true}}
	t.Cleanup(func() { lanes = gated })
	browserTest := "package p\n\nimport (\n\t\"os\"\n\t\"os/exec\"\n\t\"testing\"\n)\n\nfunc TestWebUIBrowserPage(t *testing.T) {\n\tif os.Getenv(\"OVERGO_WEBUI_LANE\") != \"1\" {\n\t\tt.Skip(\"a browser test runs in its lane\")\n\t}\n\tif err := exec.Command(\"git\", \"--version\").Run(); err != nil {\n\t\tt.Fatal(err)\n\t}\n\t_ = b()\n}\n"
	source := func(answer string) string {
		return "package p\n\nfunc a() string { return \"" + answer + "\" }\n\nfunc b() string { return \"page\" }\n"
	}
	fixture := newCheckedFixture(t, map[string]string{"internal/p/p.go": source("base"), "internal/p/page_test.go": browserTest}, shippedCheck)
	land := func(answer string) string {
		t.Helper()
		fixture.write("internal/p/p.go", source(answer))
		var said strings.Builder
		if _, err := Run(t.Context(), Options{Repo: fixture.repo, Ref: "row/do", Log: &said,
			Message: []byte("Change the fixture\n\nCause: the fixture needs a change.\nPredicted effect: first-output holds.\n")}); err != nil {
			t.Fatalf("the landing was refused: %v\n%s", err, said.String())
		}
		return said.String()
	}
	first := land("shipped")
	kept := testcheck.Must(plan.ReadTestResults(fixture.repo))(t)
	var passed bool
	for key, result := range kept {
		passed = passed || strings.HasSuffix(key, "TestWebUIBrowserPage") && !result.Failed
	}
	if !passed || !strings.Contains(first, "webui passed") {
		t.Fatalf("the webui lane's browser test kept no pass (%v); the landing said:\n%s", kept, first)
	}
	// The next change edits what the browser test did not run: the one rule finds its kept pass current.
	fixture.write("internal/p/p.go", source("shipped again"))
	next := &landing{Options: Options{Repo: fixture.repo, Ref: "row/next", Log: io.Discard}, paths: []string{"internal/p/p.go"}, details: map[string]string{}}
	resolved, skipped, err := next.resolveLanes(t.Context())
	if err != nil || len(resolved) != 0 || !slices.Contains(skipped, "webui") {
		t.Errorf("a change to what the browser test did not run resolved the lanes %+v, skipping %v (%v); want the webui lane skipped", resolved, skipped, err)
	}
}
