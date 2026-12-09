package landing

import (
	"os"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/envsetting"
	"overgo/internal/testcheck"
)

// TestASpawningTestsPassFollowsTheTreeItRuns holds native-go-test/in-process-commands and SQA-692: a test that starts go
// on the tree's packages reads the tree's identity the gate gives every stage that runs tests (envsetting.TreeIdentity,
// which processcontrol reads for it), so go test's cache replays its pass while what go loads stands and runs it again
// after an edit only the child builds, tests or lists: a command it runs, a test file of a package a child go test runs,
// which the commands' build identity had left out, and a package a child go list guards, which a list guard replayed
// passes over. An edit outside the packages, a document or the plan, keeps the pass; every tracked file had run each
// such test again on any edit. A repository with no file has an identity too.
func TestASpawningTestsPassFollowsTheTreeItRuns(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":        "module fixture\n\ngo 1.26\n",
		"cmd/x/main.go": "package main\n\nimport \"fmt\"\n\nfunc main() { fmt.Print(\"first\") }\n",
		"q/q.go":        "package q\n",
		"q/q_test.go":   "package q\n\nimport \"testing\"\n\nfunc TestQ(t *testing.T) {}\n",
		"p/p.go":        "package p\n",
		"p/spawn_test.go": "package p\n\nimport (\n\t\"os\"\n\t\"os/exec\"\n\t\"strings\"\n\t\"testing\"\n)\n\nfunc TestSpawns(t *testing.T) {\n\t_ = os.Getenv(\"" + envsetting.TreeIdentity + "\")\n" +
			"\tout, err := exec.Command(\"go\", \"run\", \"../cmd/x\").Output()\n\tif err != nil {\n\t\tt.Fatal(err)\n\t}\n\tt.Log(\"ran \" + string(out))\n" +
			"\tif out, err := exec.Command(\"go\", \"test\", \"-count=1\", \"../q\").CombinedOutput(); err != nil {\n\t\tt.Fatalf(\"the target's tests: %v\\n%s\", err, out)\n\t}\n" +
			"\tif out, err := exec.Command(\"go\", \"list\", \"-deps\", \"../q\").Output(); err != nil || strings.Contains(string(out), \"net/http\") {\n\t\tt.Fatalf(\"q's boundary: %v\\n%s\", err, out)\n\t}\n}\n",
	})
	git := func(arguments ...string) {
		t.Helper()
		_, err := clioptions.CombinedOutputIn(repo, nil, "git", arguments...)
		testcheck.NoError(t, err)
	}
	git("init", "-q")
	git("add", "-A")
	cache := t.TempDir()
	run := func() (string, error) {
		t.Helper()
		identity := testcheck.Must((&landing{Options: Options{Repo: repo}}).treeIdentity(t.Context()))(t)
		return clioptions.CombinedOutputIn(repo, append(os.Environ(), "GOCACHE="+cache, "GOFLAGS=", envsetting.TreeIdentity+"="+identity), "go", "test", "-v", "./p")
	}
	testcheck.Must(run())(t)
	if again := testcheck.Must(run())(t); !strings.Contains(again, "(cached)") {
		t.Errorf("a run with nothing changed was not replayed from go test's cache:\n%s", again)
	}
	writeModule(t, repo, map[string]string{"docs/notes.md": "a note\n", "docs/plan.json": "{}\n"})
	if kept := testcheck.Must(run())(t); !strings.Contains(kept, "(cached)") {
		t.Errorf("an edit outside the packages ran the spawning test again:\n%s", kept)
	}
	writeModule(t, repo, map[string]string{"cmd/x/main.go": "package main\n\nimport \"fmt\"\n\nfunc main() { fmt.Print(\"second\") }\n"})
	if after := testcheck.Must(run())(t); strings.Contains(after, "(cached)") || !strings.Contains(after, "ran second") {
		t.Errorf("after an edit to the command the test runs, its pass was replayed or ran the old command:\n%s", after)
	}
	writeModule(t, repo, map[string]string{"q/q.go": "package q\n\nimport _ \"net/http\"\n"})
	if crossed, err := run(); err == nil || strings.Contains(crossed, "(cached)") {
		t.Errorf("after the listed package crossed its boundary, the guard passed (%v) or replayed its pass:\n%s", err, crossed)
	}
	writeModule(t, repo, map[string]string{"q/q.go": "package q\n"})
	writeModule(t, repo, map[string]string{"q/q_test.go": "package q\n\nimport \"testing\"\n\nfunc TestQ(t *testing.T) { t.Fatal(\"broken\") }\n"})
	if broken, err := run(); err == nil || strings.Contains(broken, "(cached)") {
		t.Errorf("after the target's test file broke, the spawning test passed (%v) or replayed its pass:\n%s", err, broken)
	}
	empty := t.TempDir()
	_, err := clioptions.CombinedOutputIn(empty, nil, "git", "init", "-q")
	testcheck.NoError(t, err)
	testcheck.Must((&landing{Options: Options{Repo: empty}}).treeIdentity(t.Context()))(t)
}
