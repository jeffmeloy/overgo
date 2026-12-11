package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/landing"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestEachToolIsBuiltOncePerRun holds SQA-756's tools: a validate -run builds each tool its cells start once, as go run
// builds it, with no version control stamp, into a folder of the run's own, and every cell of it runs that binary, in
// the preflight and in the measurement alike. Each had gone through go run, which loaded the module, hashed its sources
// and checked or linked the tool again for every cell, 150 to 200 times a cycle for five tools. The run here
// preflights and measures two long-form guards, two benchmarks and a serving cell, whose measurement the run's context
// ends as a signal ends it (processcontrol.SignalContext); the folder goes with the run all the same. The builds are
// counted through the go its commands find on PATH (goCommands).
func TestEachToolIsBuiltOncePerRun(t *testing.T) {
	// Serial: it puts a go of its own first on the process's PATH and names no credit file or run record.
	t.Setenv(clioptions.CycleCreditEnvironment, "")
	t.Setenv(clioptions.MeasurementRunEnvironment, "")
	commands := goCommands(t)
	root, ran := t.TempDir(), filepath.Join(t.TempDir(), "ran.log")
	testcheck.WriteTextFile(t, root, "go.mod", "module overgo\n\ngo 1.26\n")
	tools := []string{"longform", "evaluate", "recipe"}
	for _, tool := range tools {
		testcheck.WriteTextFile(t, root, "cmd/"+tool+"/main.go", fmt.Sprintf(`package main

import (
	"os"
	"strings"
)

func main() {
	executable, err := os.Executable()
	if err != nil {
		panic(err)
	}
	log, err := os.OpenFile(%q, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		panic(err)
	}
	defer log.Close()
	if _, err := log.WriteString(strings.Join([]string{%q, os.Getenv(%q), executable}, "\t") + "\n"); err != nil {
		panic(err)
	}
}
`, ran, tool, clioptions.PreflightEnvironment))
	}
	cell := func(name string, task recipe.Task, validation string) Selected {
		return Selected{ModelValidation: ModelValidation{
			Model: testutil.ArtifactID(t, artifact.KindModel, name), ModelName: name, Kind: task, Validation: validation,
			Location: "C:/models/" + name, Directory: "C:/models/" + name,
		}}
	}
	cells := []Selected{
		cell("Guard-A", recipe.TaskInference, guardValidation), cell("Guard-B", recipe.TaskInference, guardValidation),
		cell("Bench-A", recipe.TaskInference, "mmlu-pro"), cell("Bench-B", recipe.TaskInference, "mmlu-pro"),
		cell("Serving", recipe.TaskImageGen, servingValidation),
	}
	ctx, signalled := context.WithCancel(t.Context())
	defer signalled()
	measure := func(_ context.Context, _ io.Writer, run func() error) (landing.Reading, error) {
		signalled()
		return landing.Reading{}, run()
	}
	var out strings.Builder
	err := executeMeasured(ctx, &out, root, "C:/stores/selected", nil, Plan{Run: cells}, scopeCycle, measure)

	built, stamped := map[string]int{}, map[string]bool{}
	for _, command := range commands() {
		verb, _ := processcontrol.GoVerb(command)
		for _, tool := range tools {
			if (verb == "run" || verb == "build") && slices.Contains(command, "./cmd/"+tool) {
				built[tool]++
				stamped[tool] = stamped[tool] || verb == "build" && !slices.Contains(command, "-buildvcs=false")
			}
		}
	}
	type runs struct {
		preflight, measured int
		executables         []string
	}
	started := map[string]*runs{}
	for _, tool := range tools {
		started[tool] = &runs{}
	}
	lines, readErr := os.ReadFile(ran)
	testcheck.NoError(t, readErr)
	for line := range strings.Lines(string(lines)) {
		fields := strings.Split(strings.TrimSuffix(line, "\n"), "\t")
		if len(fields) != 3 || started[fields[0]] == nil {
			t.Fatalf("a tool wrote %q", line)
		}
		of := started[fields[0]]
		if fields[1] == "" {
			of.measured++
		} else {
			of.preflight++
		}
		if !slices.Contains(of.executables, fields[2]) {
			of.executables = append(of.executables, fields[2])
		}
	}
	want := map[string]runs{"longform": {preflight: 2, measured: 2}, "evaluate": {preflight: 2, measured: 2}, "recipe": {preflight: 1}}
	for _, tool := range tools {
		if built[tool] != 1 || stamped[tool] {
			t.Errorf("the run built ./cmd/%s %d times, stamped with its version control (%t); want once for its %d cells' runs, unstamped as go run builds it\n%s",
				tool, built[tool], stamped[tool], want[tool].preflight+want[tool].measured, out.String())
		}
		got := started[tool]
		if got.preflight != want[tool].preflight || got.measured != want[tool].measured || len(got.executables) != 1 {
			t.Errorf("./cmd/%s ran %d times in the preflight and %d in the measurement, from %v; want %d and %d, from one binary (the run ended with %v)",
				tool, got.preflight, got.measured, got.executables, want[tool].preflight, want[tool].measured, err)
		}
		for _, executable := range got.executables {
			if _, statErr := os.Stat(executable); !errors.Is(statErr, fs.ErrNotExist) {
				t.Errorf("./cmd/%s's binary %s outlived the run its context ended (%v); want its folder gone with the run", tool, executable, statErr)
			}
		}
	}
}

// goCommands puts a go first on this process's PATH for the test t, which keeps the arguments of each command it is
// given and runs it with the go found on PATH before, and returns the arguments of the commands so far: the go every
// process a run starts finds, which counts its builds and go runs. It sets PATH with t.Setenv, so the test runs
// serially; the go it puts is a shell script.
func goCommands(t *testing.T) func() [][]string {
	t.Helper()
	real := testcheck.Must(filepath.Abs(testcheck.Must(exec.LookPath("go"))(t)))(t)
	log, folder := filepath.Join(t.TempDir(), "go-commands.log"), t.TempDir()
	if strings.ContainsRune(real+log, '\'') {
		t.Fatalf("the go commands' paths %s and %s hold a quote the script cannot", real, log)
	}
	// One write a command, its arguments a tab apart, so commands started side by side keep their lines whole.
	testcheck.WriteTextFile(t, folder, "go", fmt.Sprintf("#!/bin/sh\nline=$(printf '%%s\\t' \"$@\")\nprintf '%%s\\n' \"$line\" >> '%s'\nexec '%s' \"$@\"\n", log, real), 0o755)
	t.Setenv("PATH", folder+string(os.PathListSeparator)+os.Getenv("PATH"))
	return func() [][]string {
		t.Helper()
		kept, err := os.ReadFile(log)
		if errors.Is(err, fs.ErrNotExist) {
			return nil
		}
		testcheck.NoError(t, err)
		var commands [][]string
		for line := range strings.Lines(string(kept)) {
			commands = append(commands, strings.Split(strings.TrimSuffix(strings.TrimSuffix(line, "\n"), "\t"), "\t"))
		}
		return commands
	}
}
