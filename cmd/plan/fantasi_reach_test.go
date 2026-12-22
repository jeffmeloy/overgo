package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// Replay the preview edit against the startup functions recorded by the
// browser lane, including the former job factory, and the actual readers.
func TestFantasiJobReach(t *testing.T) {
	t.Parallel()
	const server = "internal/server/server.go"
	const fantasi = "internal/server/fantasi.go"
	root, checkout := t.TempDir(), testcheck.RepoRoot(t)
	git := func(args ...string) string {
		return strings.TrimSpace(string(testcheck.Must(commandInput(root, nil, "git", args...))(t)))
	}
	git("init", "-q")
	files := map[string]string{}
	for _, name := range []string{"go.mod", server, fantasi, "internal/server/routes.go"} {
		files[name] = string(testcheck.Must(os.ReadFile(filepath.Join(checkout, name)))(t))
		testcheck.WriteTextFile(t, root, name, files[name])
	}
	git("add", "-A")
	base := git("write-tree")
	home := testcheck.Must(processlock.TrunkOf(t.Context(), root))(t)
	readers := map[string]plan.ExecutedReach{
		"web": {Commit: base, Functions: []string{server + " New", server + " Handler.ServeHTTP", "internal/server/routes.go matchRoute", fantasi + " fantasiRoute", fantasi + " fantasiJob"}},
	}
	for _, fn := range []string{"Handler.submitFantasi", "Handler.fantasiResult", "fantasiSettings.serve"} {
		readers[fn] = plan.ExecutedReach{Commit: base, Functions: []string{fantasi + " " + fn}}
	}
	testcheck.NoError(t, plan.RecordTestReaches(home, readers))
	kept := testcheck.Must(plan.ReadTestReach(home))(t)
	edit := strings.Replace(files[fantasi], "type fantasiSettings struct {", "type fantasiSettings struct {\nextra bool", 1)
	edit = strings.Replace(edit, `answer["preview"] = frame`, `answer["preview"] = frame.PNG`, 1)
	testcheck.WriteTextFile(t, root, fantasi, edit)
	holds := landing.ExecutionHolds(t.Context(), root)
	for name, reach := range kept {
		valid, built, err := holds("", base, reach)
		testcheck.NoError(t, err)
		if valid != (name == "web") || len(built) > 0 {
			t.Errorf("preview change left %s valid=%v, build changes %v", name, valid, built)
		}
	}
	testcheck.WriteTextFile(t, root, fantasi, files[fantasi])
	testcheck.WriteTextFile(t, root, server, strings.Replace(files[server], "type Config struct {", "type Config struct {\nextra bool", 1))
	valid, _, err := landing.ExecutionHolds(t.Context(), root)("", base, kept["web"])
	testcheck.NoError(t, err)
	if valid {
		t.Fatal("server configuration edit missed the Web UI")
	}
}
