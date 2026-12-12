package main

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/landing"
	"overgo/internal/testcheck"
)

// TestEachToolIsBuiltOncePerRun holds SQA-756's validate builds: a measurement run builds cmd/validate once from its
// cycle checkout and starts that binary for each of its validate runs, the dry run, the preflight, the lanes, the
// cells, the publication and the fill, where each had counted the checkout's identities and built and linked validate
// again; the binary goes as the run ends. Each build goes to a folder of its own, so the binaries the runs ran count the
// builds. The run holds the gate's folder its binary is in from its first validate to its end: a sweep between its
// publication and its fill, when the run starts no process, empties nothing, where the cycle of 2026-12-11's fill
// found its validate removed by one (SQA-788).
func TestEachToolIsBuiltOncePerRun(t *testing.T) {
	t.Parallel()
	repository, ran := t.TempDir(), filepath.Join(t.TempDir(), "ran.log")
	gitFixture(t, repository, "init", "-q", "-b", "master")
	testcheck.WriteTextFile(t, repository, "go.mod", "module fixture\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, repository, "internal/mediacapability/catalog.go", "package mediacapability\n\nimport _ \"fixture/internal/capabilityruntime\"\n")
	testcheck.WriteTextFile(t, repository, "internal/capabilityruntime/runtime.go", "package capabilityruntime\n")
	testcheck.WriteTextFile(t, repository, "cmd/validate/main.go", fmt.Sprintf(`package main

import (
	"fmt"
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
	if _, err := fmt.Fprintf(log, "%%s\t%%s\n", strings.Join(os.Args[1:], " "), executable); err != nil {
		panic(err)
	}
	if len(os.Args) == 1 {
		fmt.Print("{\"run\":[],\"background\":[]}")
	}
}
`, ran))
	gitFixture(t, repository, "add", "-A")
	gitFixture(t, repository, "commit", "-q", "-m", "measured")
	checkout := filepath.Join(repository, "cycle")
	gitFixture(t, repository, "worktree", "add", "-q", "--detach", checkout, "HEAD")
	store := filepath.Join(t.TempDir(), "overgodb-store")
	testcheck.NoError(t, os.MkdirAll(store, 0o700))

	run := &runRecorder{trunk: trunkAt(t, repository)}
	testcheck.NoError(t, measureScorecard(t.Context(), checkout, store, nil, run, trunkAt(t, repository), validateTo, onTheHost))
	if dir, removed, err := landing.SweepGateTemp([]string{dataroot.Env + "=" + filepath.Dir(store)}); removed != 0 || err != nil {
		t.Fatalf("between the run's publication and its fill, a sweep removed %d entries from %s (%v); want none", removed, dir, err)
	}
	testcheck.NoError(t, fillCycle(t.Context(), checkout, store, run, validateTo))
	run.end()

	var runs, binaries []string
	for line := range strings.Lines(string(testcheck.Must(os.ReadFile(ran))(t))) {
		arguments, binary, _ := strings.Cut(strings.TrimSuffix(line, "\n"), "\t")
		runs = append(runs, arguments)
		if !slices.Contains(binaries, binary) {
			binaries = append(binaries, binary)
		}
	}
	want := []string{"", "-run -preflight", "-run -lanes -reached", "-run -cells -reached", "-scorecard -publish", "-run -background"}
	if !slices.Equal(runs, want) || len(binaries) != 1 {
		t.Errorf("the run started validate %q from %d binaries %v; want %q from the one it built", runs, len(binaries), binaries, want)
	}
	for _, binary := range binaries {
		if _, err := os.Stat(binary); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("the validate built at %s outlived the run (%v); want it gone as the run ends", binary, err)
		}
	}
}
