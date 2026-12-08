package landing

import (
	"os"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/envsetting"
	"overgo/internal/testcheck"
)

// TestASpawningTestsPassFollowsTheCommandsItBuilds holds native-go-test/in-process-commands: a test that runs one of the
// tree's commands in a child process reads the commands' identity the gate gives it (envsetting.CommandsIdentity), so
// go test's cache replays its pass while the commands stand and runs it again after an edit to the command alone, which
// its own test binary does not link. Without the setting, the cache had replayed such a pass through any edit to the
// command: go test keys a pass on the test binary, what it read and the module files it opened, not on what its child
// built.
func TestASpawningTestsPassFollowsTheCommandsItBuilds(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	writeModule(t, repo, map[string]string{
		"go.mod":        "module fixture\n\ngo 1.26\n",
		"cmd/x/main.go": "package main\n\nimport \"fmt\"\n\nfunc main() { fmt.Print(\"first\") }\n",
		"p/p.go":        "package p\n",
		"p/spawn_test.go": "package p\n\nimport (\n\t\"os\"\n\t\"os/exec\"\n\t\"testing\"\n)\n\nfunc TestSpawns(t *testing.T) {\n\t_ = os.Getenv(\"" + envsetting.CommandsIdentity + "\")\n" +
			"\tout, err := exec.Command(\"go\", \"run\", \"../cmd/x\").Output()\n\tif err != nil {\n\t\tt.Fatal(err)\n\t}\n\tt.Log(\"ran \" + string(out))\n}\n",
	})
	cache := t.TempDir()
	run := func() string {
		t.Helper()
		identity := testcheck.Must((&landing{Options: Options{Repo: repo}}).commandsIdentity(t.Context()))(t)
		out := testcheck.Must(clioptions.CombinedOutputIn(repo, append(os.Environ(), "GOCACHE="+cache, "GOFLAGS=", envsetting.CommandsIdentity+"="+identity), "go", "test", "-v", "./p"))(t)
		return out
	}
	run()
	if again := run(); !strings.Contains(again, "(cached)") {
		t.Errorf("a run with nothing changed was not replayed from go test's cache:\n%s", again)
	}
	writeModule(t, repo, map[string]string{"cmd/x/main.go": "package main\n\nimport \"fmt\"\n\nfunc main() { fmt.Print(\"second\") }\n"})
	if after := run(); strings.Contains(after, "(cached)") || !strings.Contains(after, "ran second") {
		t.Errorf("after an edit to the command the test runs, its pass was replayed or ran the old command:\n%s", after)
	}
}
