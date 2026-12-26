package landing

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/gomodule"
	"overgo/internal/plan"
	"overgo/internal/testcheck"
)

// TestWebUIAssetReach runs the server's actual embedded asset cache under
// lane coverage. The fixture requests a computed path, including revalidation
// and an alias for the shell. Each test has its own process and cache.
func TestWebUIAssetReach(t *testing.T) {
	t.Parallel()
	const (
		pkg    = "./internal/server"
		dir    = "internal/server/"
		static = dir + "webui_static.go"
		files  = dir + "webui/"
		shell  = files + "index.html"
		shared = files + "mod/shared.js"
		studio = files + "studio.js"
		lazy   = files + "nested/import.js"
	)
	checkout := testcheck.Must(filepath.Abs("../.."))(t)
	source := string(testcheck.Must(os.ReadFile("../server/webui_static.go"))(t))
	fixture := newRepoFixture(t, map[string]string{
		"go.mod":             "module " + childModule + "\n\ngo 1.26\n",
		"go.work":            "go " + gomodule.GoVersion(checkout) + "\n\nuse (\n\t.\n\t" + checkout + "\n)\n",
		static:               source,
		dir + "main_test.go": string(testcheck.Must(os.ReadFile("../server/main_test.go"))(t)),
		dir + "server.go": `package server
import "net/http"
type Handler struct {config struct{ WebUIDir string }}
func writeError(w http.ResponseWriter, status int, code, message string) { w.WriteHeader(status) }
`,
		dir + "browser_test.go": `package server
import ("net/http/httptest";"testing";"strings";"os")
func get(t *testing.T, file ...string) {
 w:=httptest.NewRecorder()
 serveWebUIAssets(w,httptest.NewRequest("GET","/"+strings.Join(file,"/")+"?v=1",nil),"")
 if w.Code!=200 { t.Fatal(w.Code) }
 r:=httptest.NewRequest("HEAD","/"+strings.Join(file,"/"),nil)
 r.Header.Set("If-None-Match",w.Header().Get("ETag"))
 w=httptest.NewRecorder()
 serveWebUIAssets(w,r,"")
 if w.Code!=304 { t.Fatal(w.Code) }
}
func TestWebUIBrowserChat(t *testing.T) { get(t,"app.html"); get(t,"mod","shared.js") }
func TestWebUIBrowserLegacy(t *testing.T) { get(t,"") }
func TestWebUIBrowserUnmeasured(t *testing.T) { get(t,"") }
func TestWebUIBrowserMissing(t *testing.T) { get(t,"") }
func TestWebUIBrowserDisk(t *testing.T) {
 get(t,"app.html")
 if _,err:=os.ReadFile(strings.Join([]string{"webui/","studio",".js"},"")); err!=nil { t.Fatal(err) }
}
func TestWebUIBrowserStudio(t *testing.T) { get(t,""); get(t,"mod","shared.js"); get(t,"studio"+".js"); get(t,"nested","import"+".js") }
`,
		shell: "page", shared: "shared", studio: "studio", lazy: "lazy",
	})
	base := fixture.git("rev-parse", "HEAD")
	home := trunkAt(t, fixture.repo)
	scratch := t.TempDir()
	reaches := map[string]plan.ExecutedReach{}
	key := func(test string) string {
		return plan.PassedTest(childModule+"/internal/server", clioptions.BrowserTestPrefix+test)
	}
	browser := pageLane
	browser.packages = []string{pkg}
	browser.prefixes = []string{files}
	for _, test := range []string{"Chat", "Studio", "Disk"} {
		run := testcheck.Must(RunLaneTest(t.Context(), LaneTest{
			Root: fixture.repo, Module: childModule, Scratch: scratch,
			Lane: browser.cycle(browser.command), Package: pkg, Test: clioptions.BrowserTestPrefix + test, Reads: true,
			Environment: append(os.Environ(), "GOWORK="+filepath.Join(fixture.repo, "go.work"), "GOFLAGS=", clioptions.WebUILaneEnvironment+"=1"),
		}))(t)
		testcheck.NoError(t, run.ReachErr)
		testcheck.NoError(t, run.ReadsErr)
		run.Reach.Commit = base
		reaches[key(test)] = run.Reach
	}
	chat := reaches[key("Chat")]
	reaches[key("Legacy")] = plan.ExecutedReach{Commit: base, Machine: chat.Machine, Functions: []string{static + " serveWebUIAssets"}}
	reaches[key("Unmeasured")] = plan.ExecutedReach{Commit: base, Machine: chat.Machine, Functions: chat.Functions}
	testcheck.NoError(t, plan.RecordTestReaches(home, reaches))
	if got := len(testcheck.Must(plan.ReadTestReach(home))(t)); got != len(reaches) {
		t.Fatalf("retained %d reach records, want %d", got, len(reaches))
	}
	results := map[string]plan.TestResult{}
	for name := range reaches {
		results[name] = plan.TestResult{Commit: base, Lane: "webui", Reads: map[string]string{}}
	}
	results[key("Missing")] = results[key("Chat")]
	for _, row := range []struct {
		name  string
		edits map[string]string
		keep  []string
	}{
		{"studio", map[string]string{studio: "next"}, []string{key("Chat")}},
		{"dynamic", map[string]string{lazy: "next"}, []string{key("Chat")}},
		{"shell", map[string]string{shell: "next"}, nil},
		{"shared", map[string]string{shared: "next"}, nil},
		{"both lazy", map[string]string{studio: "next", lazy: "next"}, []string{key("Chat")}},
		{"unrelated test", map[string]string{studio: "next", dir + "another_test.go": "package server\n"}, []string{key("Chat")}},
		{"mixed", map[string]string{studio: "next", shared: "next"}, nil},
		{"added", map[string]string{files + "added.js": "next"}, nil},
		{"removed", map[string]string{studio: ""}, nil},
		{"server", map[string]string{static: strings.Replace(source, "no-cache", "no-store", 1)}, nil},
		{"embed and script", map[string]string{studio: "next", static: strings.Replace(source, "webui embed sub", "webui directory", 1)}, nil},
	} {
		t.Run(row.name, func(t *testing.T) {
			for file, body := range row.edits {
				if body == "" {
					testcheck.NoError(t, os.Remove(filepath.Join(fixture.repo, file)))
				} else {
					fixture.write(file, body)
				}
			}
			fixture.git("add", "-A")
			defer fixture.git("restore", "--staged", "--worktree", "--source="+base, ".")
			ctx := withLanes(t.Context(), []lane{browser})
			current := testcheck.Must(CurrentTestsAt(ctx, fixture.repo, "", home, results))(t)
			for test := range results {
				if got := current("webui", pkg, test); got != slices.Contains(row.keep, test) {
					t.Errorf("%s held = %t, want only %v retained", test, got, row.keep)
				}
			}
		})
	}
}
