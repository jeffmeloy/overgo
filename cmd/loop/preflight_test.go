package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestAPreflightRunsInTheCommitsEnvironment holds a preflight through the commit command to being the commit's own
// beginning (clone-process/preflight-as-commit): the gate built from the trunk's commit, told to preflight the steps
// named, under the environment a commit's tools run in. The clone's second commit attempt failed in its seventh stage
// on a test the gate's own preflight had passed minutes before: started from the session, that preflight ran the
// session's build under the session's settings, where the commit ran the committed checker under the configuration's
// (2026-11-25). In a fixture repository whose committed gate writes what it was told and what it ran under, and whose
// checkout holds an uncommitted gate that would write otherwise, a preflight runs the committed gate with -preflight
// and the steps, under a setting the configuration holds and the session lacks; and a gate that fails fails the
// preflight with the gate's own words.
func TestAPreflightRunsInTheCommitsEnvironment(t *testing.T) {
	// Serial: it changes the process's directory and environment.
	const told, role = "OVERGO_TEST_PREFLIGHT_TOLD", "OVERGO_AUTOMATION_ROLE"
	root := t.TempDir()
	gate := func(build string) string {
		return "package main\n\nimport (\n\t\"fmt\"\n\t\"os\"\n\t\"strings\"\n)\n\nfunc main() {\n" +
			"\tsaid := \"" + build + " | \" + strings.Join(os.Args[1:], \" \") + \" | \" + os.Getenv(\"" + role + "\")\n" +
			"\tif err := os.WriteFile(os.Getenv(\"" + told + "\"), []byte(said), 0o600); err != nil {\n\t\tpanic(err)\n\t}\n" +
			"\tif os.Getenv(\"OVERGO_TEST_PREFLIGHT_FAILS\") != \"\" {\n\t\tfmt.Fprintln(os.Stderr, \"gate: land: vet: the fixture's refusal\")\n\t\tos.Exit(1)\n\t}\n}\n"
	}
	for path, content := range map[string]string{
		"go.mod": "module fixture\n\ngo 1.26\n", "cmd/gate/main.go": gate("committed"),
	} {
		testcheck.NoError(t, os.MkdirAll(filepath.Dir(filepath.Join(root, path)), 0o755))
		testcheck.NoError(t, os.WriteFile(filepath.Join(root, path), []byte(content), 0o644))
	}
	for _, arguments := range [][]string{{"init", "-q"}, {"add", "."}, {"-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "commit", "-q", "-m", "fixture"}} {
		testcheck.NoError(t, gitWrite(root, arguments...))
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "cmd/gate/main.go"), []byte(gate("uncommitted")), 0o644))
	configuration := testcheck.Must(json.Marshal(map[string]any{"name": "fixture", "environment": map[string]string{role: "master-lead"}}))(t)
	testcheck.NoError(t, os.MkdirAll(filepath.Join(root, processlock.StateDirectory), 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, processlock.StateDirectory, processcontrol.LoopConfigFile), configuration, 0o600))
	t.Chdir(root)
	t.Setenv(role, "")
	heard := filepath.Join(t.TempDir(), "told.txt")
	t.Setenv(told, heard)

	testcheck.NoError(t, run([]string{"-preflight", "row/step,row/other"}))
	if got, want := string(testcheck.Must(os.ReadFile(heard))(t)), "committed | -plan row/step,row/other -preflight | master-lead"; got != want {
		t.Fatalf("the preflight's gate was %q; want %q: the committed gate, the steps, -preflight, and the configuration's role", got, want)
	}

	t.Setenv("OVERGO_TEST_PREFLIGHT_FAILS", "1")
	if err := run([]string{"-preflight", "row/step"}); err == nil || !strings.Contains(err.Error(), "row/step fails its preflight") {
		t.Fatalf("a preflight whose gate fails = %v; want it failed, the step named", err)
	}
	if err := run([]string{"-preflight", "row"}); err == nil || !strings.Contains(err.Error(), "usage") {
		t.Fatalf("a preflight of no step = %v; want its usage", err)
	}
}
