package suitetest

import (
	"flag"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	"overgo/internal/envsetting"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/testlog"
)

// TestASuiteIsHeldToItsOwnPackage holds a held suite's end (OwnReads) to what it read (SQA-721): a file of its own
// package, the go.mod files above it, a dependency it names, by a file or a folder, and a file outside the module pass;
// a file of another package and the tree's identity are each said and fail a passing run, and a failed run keeps its
// own code.
func TestASuiteIsHeldToItsOwnPackage(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	directory, other := filepath.Join(root, "internal", "held"), filepath.Join(root, "internal", "other")
	ownReads := func() testlog.Reads {
		return testlog.Reads{
			Opened: map[string]bool{filepath.Join(directory, "own.txt"): true, filepath.Join(root, "docs", "data", "a.json"): true,
				filepath.Join(root, "README.md"): true, filepath.Join(t.TempDir(), "elsewhere"): true},
			Looked:      map[string]bool{filepath.Join(root, "internal", "go.mod"): false, filepath.Join(root, "go.mod"): true},
			Environment: map[string]string{"HOME": "/home"},
		}
	}
	dependencies := []string{"docs/data/", "README.md"}
	var said strings.Builder
	if code := held(0, ownReads(), root, directory, dependencies, &said); code != 0 || said.Len() != 0 {
		t.Errorf("a suite that read its own package and its dependencies ended %d, saying %q", code, said.String())
	}
	reads := ownReads()
	reads.Opened[filepath.Join(other, "other.go")] = true
	reads.Looked[filepath.Join(other, "absent.go")] = false
	reads.Environment[envsetting.TreeIdentity] = "a tree"
	if code := held(0, reads, root, directory, dependencies, &said); code != 1 {
		t.Errorf("a passing suite that read outside its package ended %d, want 1", code)
	}
	for _, read := range []string{"internal/other/other.go", "internal/other/absent.go", "the tree's identity " + envsetting.TreeIdentity} {
		if !strings.Contains(said.String(), "read "+read+",") {
			t.Errorf("the end said %q, want %s named", said.String(), read)
		}
	}
	if strings.Count(said.String(), "\n") != 3 {
		t.Errorf("the end said %q, want the three reads outside alone", said.String())
	}
	if code := held(2, reads, root, directory, dependencies, io.Discard); code != 2 {
		t.Errorf("a failed suite that read outside its package ended %d, want its own 2", code)
	}
}

// turnsSetter names, to the run of TestOwnReadsRefusesTheTurnEnvironment its parent starts, how it sets the turns held.
const turnsSetter = "OVERGO_TEST_SUITETEST_TURNS_SETTER"

// TestOwnReadsRefusesTheTurnEnvironment holds a held suite's end (OwnReads) to refusing a read of the turns a landing
// holds (envsetting.TurnEnvironment) its test log names (SQA-750): each landing names its own process there, and
// go test keeps a pass under the value a read setting held where go test started, so cmd/validate's suite, which set
// them through t.Setenv, ran again at every landing. A run of this test that sets them through t.Setenv, which reads
// them (os.LookupEnv), is refused by its own log; one that sets them through testcheck.SetenvUnlogged logs no read of
// them and passes.
func TestOwnReadsRefusesTheTurnEnvironment(t *testing.T) {
	const turns = `{"overgo-commit-attempt:1:2":2}`
	switch os.Getenv(turnsSetter) {
	case "t.Setenv":
		t.Setenv(envsetting.TurnEnvironment, turns)
		return
	case "testcheck.SetenvUnlogged":
		testcheck.SetenvUnlogged(t, envsetting.TurnEnvironment, turns)
		if value, _ := syscall.Getenv(envsetting.TurnEnvironment); value != turns {
			t.Fatalf("the turns held read %q once set; want %q", value, turns)
		}
		return
	}
	// Go parses -list but returns before opening the requested test log.
	if !wholeTreeBuild {
		t.Run("listing alone needs no log", func(t *testing.T) {
			saved := flag.CommandLine
			defer func() { flag.CommandLine = saved }()
			flag.CommandLine = flag.NewFlagSet("suite", flag.ContinueOnError)
			flag.String("test.testlogfile", filepath.Join(t.TempDir(), "missing"), "")
			list := flag.String("test.list", ".", "")
			for _, code := range []int{0, 2} {
				if got := OwnReads(code); got != code {
					t.Errorf("listing ended %d, want %d", got, code)
				}
			}
			*list = ""
			if OwnReads(0) == 0 {
				t.Error("an actual run passed without its requested log")
			}
		})
	}
	t.Parallel()
	self := testcheck.Must(os.Executable())(t)
	root := t.TempDir()
	directory := filepath.Join(root, "internal", "held")
	for setter, refused := range map[string]bool{"t.Setenv": true, "testcheck.SetenvUnlogged": false} {
		logged := filepath.Join(t.TempDir(), "test.log")
		if out, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: self,
			Args: []string{"-test.run=^TestOwnReadsRefusesTheTurnEnvironment$", "-test.testlogfile=" + logged},
			Env:  append(os.Environ(), turnsSetter+"="+setter)}); err != nil {
			t.Fatalf("the run that sets the turns through %s: %v\n%s", setter, err, out)
		}
		reads := testcheck.Must(testlog.Read(logged, directory))(t)
		if _, read := reads.Environment[envsetting.TurnEnvironment]; read != refused {
			t.Errorf("the log of a run that sets the turns through %s names their read %t; want %t", setter, read, refused)
		}
		var said strings.Builder
		code := held(0, reads, root, directory, nil, &said)
		if refused && (code != 1 || !strings.Contains(said.String(), "read the turns held "+envsetting.TurnEnvironment+",")) {
			t.Errorf("a passing suite whose log names the turns held read, set through %s, ended %d, saying %q; want 1, the turns named", setter, code, said.String())
		}
		if !refused && (code != 0 || said.Len() != 0) {
			t.Errorf("a passing suite that set the turns through %s ended %d, saying %q; want 0 and nothing said", setter, code, said.String())
		}
	}
}
