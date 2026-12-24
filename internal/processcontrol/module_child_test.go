package processcontrol

import (
	"errors"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// unlinkedProbeEnvironment tells a copy of this test binary to remove its own program before it starts a command
// (TestOnlyAChildRunningTheModulesCodeIsReadAsSpawning).
const unlinkedProbeEnvironment = "OVERGO_TEST_UNLINKED_PROGRAM"

// TestOnlyAChildRunningTheModulesCodeIsReadAsSpawning holds SQA-691: a process the module starts is a child whose code
// a coverage profile cannot see when it runs the module's own Go code (go run or go test, the running binary again, a
// binary built from the module), and no other: git, a shell, go list, go test -c, a Go binary of another module and go
// test in a module that cannot load this one run none of it, and a test that starts only those keeps the functions it
// executed.
func TestOnlyAChildRunningTheModulesCodeIsReadAsSpawning(t *testing.T) {
	// A copy of this binary told so removes its program, as a later start removed a lanes runner's directory, and still
	// reads git as no child of the module's code and runs it (SQA-826: every command had been refused).
	if os.Getenv(unlinkedProbeEnvironment) != "" {
		testcheck.NoError(t, os.Remove(testcheck.Must(os.Executable())(t)))
		runs, again, _, err := runsModuleCode("git", "", []string{"--version"})
		if err != nil || runs || again {
			t.Fatalf("with its program unlinked, git runs the module's code %t, is the program %t (%v); want neither, and no error", runs, again, err)
		}
		testcheck.Must(Output(t.Context(), Command{Path: "git", Args: []string{"--version"}}))(t)
		return
	}
	self := testcheck.Must(os.Executable())(t)
	// A plain go test nested in a covered lane inherits the folder. Its own
	// binary must still start without a flag only a covered binary accepts.
	folder := t.TempDir()
	t.Setenv(CoverFolderEnvironment, folder)
	cmd, _, err := commandFor(t.Context(), self, "", nil, []string{"-test.run=^TestChild$"}, true)
	testcheck.NoError(t, err)
	if slices.Contains(cmd.Args, "-test.gocoverdir="+folder) != (testing.CoverMode() != "") {
		t.Errorf("self with cover mode %q started with %q", testing.CoverMode(), cmd.Args)
	}
	other := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(other, "go.mod"), []byte("module elsewhere\n\ngo 1.26\n"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(other, "main.go"), []byte("package main\n\nfunc main() {}\n"), 0o600))
	built := filepath.Join(t.TempDir(), "elsewhere")
	if out, err := CombinedOutput(t.Context(), Command{Path: "go", Args: []string{"build", "-o", built, "."}, Dir: other}); err != nil {
		t.Fatalf("go build: %v\n%s", err, out)
	}
	for _, command := range []struct {
		path string
		args []string
		runs bool
	}{
		{"go", []string{"run", "./cmd/evaluate"}, true},
		{"go", []string{"-C", "elsewhere", "run", "."}, true},
		{"go", []string{"-C", "elsewhere", "list", "-m"}, false},
		{"go", []string{"test", "./internal/x"}, true},
		{self, []string{"-test.run=^TestChild$"}, true},
		{"git", []string{"rev-parse", "HEAD"}, false},
		{"sh", []string{"-c", "true"}, false},
		{"go", []string{"list", "-m"}, false},
		{"go", []string{"build", "./cmd/server"}, false},
		{"go", []string{"test", "-c", "-o", built, "."}, false},
		{"go", []string{"-C", other, "test", "./..."}, false},
		{built, nil, false},
	} {
		runs, again, _, err := runsModuleCode(command.path, "", command.args)
		testcheck.NoError(t, err)
		if runs != command.runs || again != (command.path == self) {
			t.Errorf("%s %v runs the module's code: %t, the running binary: %t; want %t and %t", command.path, command.args, runs, again, command.runs, command.path == self)
		}
	}

	// A binary of this module, a program whose main module is this one, is read alike whatever its executable format,
	// a Windows one, one stripped of its symbols and a covered one among them; another module's Windows binary runs none
	// of this module's code (SQA-826: an ELF-only reading took no Windows binary for one of the module's).
	own := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(own, "go.mod"), []byte("module overgo\n\ngo 1.26\n"), 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(own, "main.go"), []byte("package main\n\nfunc main() {}\n"), 0o600))
	binaries := t.TempDir()
	build := func(directory, name string, environment []string, flags ...string) string {
		output := filepath.Join(binaries, name)
		arguments := append(append([]string{"build"}, flags...), "-o", output, ".")
		if out, err := CombinedOutput(t.Context(), Command{Path: "go", Args: arguments, Dir: directory, Env: append(os.Environ(), environment...)}); err != nil {
			t.Fatalf("go %v: %v\n%s", arguments, err, out)
		}
		return output
	}
	native := build(own, "own", nil)
	for _, binary := range []struct {
		path          string
		runs, covered bool
	}{
		{build(own, "own.exe", []string{"GOOS=windows", "GOARCH=amd64"}), true, false},
		{build(other, "elsewhere.exe", []string{"GOOS=windows", "GOARCH=amd64"}), false, false},
		{build(own, "own-stripped", nil, "-ldflags=-s -w"), true, false},
		{build(own, "own-covered", nil, "-cover"), true, true},
	} {
		runs, again, covered, err := runsModuleCode(binary.path, "", nil)
		if err != nil || runs != binary.runs || again || covered != binary.covered {
			t.Errorf("%s runs the module's code: %t, covered %t, the running binary %t (%v); want %t, covered %t", filepath.Base(binary.path), runs, covered, again, err, binary.runs, binary.covered)
		}
	}
	// A binary that cannot be read is an error, where a file go did not write is none.
	unreadable := filepath.Join(binaries, "unreadable")
	testcheck.NoError(t, os.WriteFile(unreadable, testcheck.Must(os.ReadFile(native))(t), 0o711))
	testcheck.NoError(t, os.Chmod(unreadable, 0o111))
	if _, _, _, err := runsModuleCode(unreadable, "", nil); !errors.As(err, new(*fs.PathError)) {
		t.Errorf("a module binary no one may read read as %v; want the failure to read it", err)
	}

	// The probe above, in a copy of this binary that removes its own program.
	probe := filepath.Join(t.TempDir(), "probe.test")
	testcheck.NoError(t, os.WriteFile(probe, testcheck.Must(os.ReadFile(self))(t), 0o755))
	child := exec.Command(probe, "-test.run=^TestOnlyAChildRunningTheModulesCodeIsReadAsSpawning$", "-test.count=1")
	child.Env = append(os.Environ(), unlinkedProbeEnvironment+"=1")
	if out, err := child.CombinedOutput(); err != nil {
		t.Errorf("a process whose program was unlinked could not start git: %v\n%s", err, out)
	}
}

// TestAGoCommandOnTheModuleKeysItsStarterOnTheTree holds SQA-692's class: a go command that loads packages, run inside
// the module this process runs in, is one whose start reads the tree's identity (readsTheTree), whatever helper starts
// it and whatever package it names beyond the test's own, a list among them; one in another module's directory, by its
// own directory or go's -C, and a go command that loads no packages are not.
func TestAGoCommandOnTheModuleKeysItsStarterOnTheTree(t *testing.T) {
	t.Parallel()
	fixture := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(fixture, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o600))
	for _, command := range []struct {
		path, directory string
		args            []string
		reads           bool
	}{
		{"go", "", []string{"list", "-deps", "../cuda/executor"}, true},
		{"go", "", []string{"list", "-m", "all"}, true},
		{"go", "", []string{"build", "-o", filepath.Join(fixture, "server"), "overgo/cmd/server"}, true},
		{"go", "", []string{"test", "-tags", "crashpoints", "./..."}, true},
		{"go", "../..", []string{"run", "./cmd/evaluate"}, true},
		{"go", "", []string{"-C", "../..", "vet", "./..."}, true},
		{"go", fixture, []string{"test", "./..."}, false},
		{"go", "", []string{"-C", fixture, "build", "."}, false},
		{"go", "", []string{"-C=" + fixture, "list", "./..."}, false},
		{"go", "", []string{"version"}, false},
		{"go", "", []string{"tool", "dist", "list"}, false},
		{"git", "", []string{"status"}, false},
	} {
		if got, _, _ := treeRead(command.path, command.directory, command.args); got != command.reads {
			t.Errorf("%s %v in %q reads the tree: %t; want %t", command.path, command.args, command.directory, got, command.reads)
		}
	}
}

// TestAGoCommandOnItsOwnPackageKeysNoTree holds a go command a test starts on its own package, in its own directory, to
// keying the test on that package's files and not on the tree (SQA-699): go test's cache keys the test's pass on the
// package already, and each such command had read the tree's identity, so any Go edit anywhere emptied the cache of
// about 26 packages, 4 to 5 minutes of every landing. A flag's value is no package; a package named beside "." is.
func TestAGoCommandOnItsOwnPackageKeysNoTree(t *testing.T) {
	t.Parallel()
	working := testcheck.Must(os.Getwd())(t)
	for _, command := range []struct {
		directory string
		args      []string
		own       bool
	}{
		{"", []string{"test", "-count=1", "-tags", "crashpoints", "-overlay", filepath.Join(t.TempDir(), "overlay.json"), "-run", "^(TestA|TestB)$", "-v", "."}, true},
		{"", []string{"test", "-run", "^TestResolveKeysGoTestCacheOnDataDigest$", "."}, true},
		{"", []string{"build", "-o", filepath.Join(t.TempDir(), "loop"), "."}, true},
		{working, []string{"vet"}, true},
		{"", []string{"test", ".", "./..."}, false},
		{"", []string{"run", "../../cmd/plan", "-help"}, false},
		{"..", []string{"build", "."}, false},
	} {
		whole, own, _ := treeRead("go", command.directory, command.args)
		if (own == working) != command.own || whole == command.own {
			t.Errorf("go %v in %q reads the tree %t and keys on the package in %q; want the test's own package alone %t", command.args, command.directory, whole, own, command.own)
		}
	}
}

// TestAFixtureModuleIsNotTheTree holds a go command a test starts after changing to a module of its own making
// (t.Chdir), a fixture's, to reading no tree and none of the fixture's files (SQA-751): cmd/gate's preflight test ran
// its fixture landing in a t.TempDir() holding "module fixture", treeRead took the fixture's go.mod for the module this
// process runs in, and the test read the tree's identity, so cmd/gate's suite ran again at every Go landing. The module
// this process started in is still the tree, and its package still the test's own, where the command names them.
func TestAFixtureModuleIsNotTheTree(t *testing.T) {
	started := testcheck.Must(os.Getwd())(t)
	fixture := t.TempDir()
	testcheck.NoError(t, os.WriteFile(filepath.Join(fixture, "go.mod"), []byte("module fixture\n\ngo 1.26\n"), 0o600))
	t.Chdir(fixture)
	for _, command := range []struct {
		directory string
		args      []string
		whole     bool
		own       string
	}{
		{"", []string{"test", "./..."}, false, ""},
		{"", []string{"list", "-m", "all"}, false, ""},
		{"", []string{"test", "-count=1", "."}, false, ""},
		{fixture, []string{"build", "./..."}, false, ""},
		{"", []string{"-C", started, "list", "./..."}, true, ""},
		{filepath.Join(started, "..", ".."), []string{"vet", "./..."}, true, ""},
		{started, []string{"test", "-run", "^TestA$", "."}, false, started},
	} {
		if whole, own, _ := treeRead("go", command.directory, command.args); whole != command.whole || own != command.own {
			t.Errorf("go %v in %q, run from a fixture module, reads the tree %t and keys on the package in %q; want %t and %q", command.args, command.directory, whole, own, command.whole, command.own)
		}
	}
}

// TestACoveredRunBuildsTheModuleCovered holds a go command that builds the module's packages under a covered run to
// building them covered over the whole module through the checkout's guard (coveredBuild), so the binary it makes
// writes what it executed where its run reads it: go build and go test -c are; go test that runs, a build that names
// its own coverage and one that replaces files by an overlay, whose lines are not the checkout's, are left as they are.
func TestACoveredRunBuildsTheModuleCovered(t *testing.T) {
	t.Parallel()
	whole := "-coverpkg=overgo/..."
	guard := `-toolexec=sh "` + filepath.Join(testcheck.RepoRoot(t), "scripts", "coverguard") + `"`
	for _, command := range []struct {
		args, want []string
	}{
		{[]string{"build", "-o", "server", "./cmd/server"}, []string{"build", whole, guard, "-o", "server", "./cmd/server"}},
		{[]string{"-C", "..", "build", "."}, []string{"-C", "..", "build", whole, guard, "."}},
		{[]string{"test", "-c", "-o", "x.test", "."}, []string{"test", whole, guard, "-c", "-o", "x.test", "."}},
		{[]string{"test", "-run", "^TestA$", "."}, []string{"test", "-run", "^TestA$", "."}},
		{[]string{"build", "-cover", "-o", "x", "."}, []string{"build", "-cover", "-o", "x", "."}},
		{[]string{"test", "-c", "-overlay", "overlay.json", "."}, []string{"test", "-c", "-overlay", "overlay.json", "."}},
		{[]string{"list", "./..."}, []string{"list", "./..."}},
	} {
		if got := coveredBuild("", command.args); !slices.Equal(got, command.want) {
			t.Errorf("go %v under a covered run is go %v; want go %v", command.args, got, command.want)
		}
	}
}

// TestAGoCommandRunsTheModulesCodeWhereItsModuleCanLoadIt holds go run and go test to running this module's code only
// where the module they run in can load it (loadsModule): this module, one whose go.mod requires or replaces it, and one
// a workspace brings it into; a fixture module of another name, as cmd/plan's -verify fixture is, runs none of it.
func TestAGoCommandRunsTheModulesCodeWhereItsModuleCanLoadIt(t *testing.T) {
	t.Parallel()
	module := func(declared string, work bool) string {
		directory := t.TempDir()
		testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "go.mod"), []byte(declared), 0o600))
		if work {
			testcheck.NoError(t, os.WriteFile(filepath.Join(directory, "go.work"), []byte("go 1.26\n\nuse .\n"), 0o600))
		}
		return directory
	}
	for name, row := range map[string]struct {
		directory string
		loads     bool
	}{
		"this module":            {testcheck.Must(os.Getwd())(t), true},
		"a fixture of its own":   {module("module fixture\n\ngo 1.26\n", false), false},
		"a name this one begins": {module("module overgo/fixture\n\ngo 1.26\n", false), false},
		"one that requires it":   {module("module fixture\n\ngo 1.26\n\nrequire overgo v0.0.0\n\nreplace overgo => ../..\n", false), true},
		"one in a workspace":     {module("module fixture\n\ngo 1.26\n", true), true},
	} {
		if got := loadsModule(row.directory); got != row.loads {
			t.Errorf("a go command in %s loads this module: %t; want %t", name, got, row.loads)
		}
	}
}

// TestAudioChildCoverageFollowsVerifiedSource checks both the clean audio build and its independent source snapshot.
// Naming the module alone must never attribute a fixture's counters to the checkout.
func TestAudioChildCoverageFollowsVerifiedSource(t *testing.T) {
	root := t.TempDir()
	t.Chdir(root)
	t.Setenv(CoverFolderEnvironment, t.TempDir())
	git := func(args ...string) {
		t.Helper()
		if out, err := CombinedOutput(t.Context(), Command{Path: "git", Args: args, Dir: root}); err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
	}
	module := []byte("module overgo\n\ngo 1.26\n")
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "go.mod"), module, 0o600))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "main.go"), []byte("package main\nfunc main() {}\n"), 0o600))
	git("init", "-q")
	git("add", ".")
	git("-c", "user.name=fixture", "-c", "user.email=fixture@invalid", "commit", "--no-gpg-sign", "-qm", "source")
	clone, fixture := t.TempDir(), t.TempDir()
	git("clone", "-q", "--shared", root, clone)
	testcheck.NoError(t, os.WriteFile(filepath.Join(fixture, "go.mod"), module, 0o600))
	check := func(dir string, want bool) {
		t.Helper()
		cmd, _, err := commandFor(t.Context(), "go", dir, nil, []string{"build", "-buildvcs=true", "-trimpath", "."}, true)
		testcheck.NoError(t, err)
		if slices.Contains(cmd.Args, "-coverpkg=overgo/...") != want {
			t.Errorf("build in %s got %q, want module coverage %t", dir, cmd.Args, want)
		}
	}
	check(clone, true)
	check(fixture, false)
	testcheck.NoError(t, os.WriteFile(filepath.Join(clone, "extra.go"), []byte("package main\n"), 0o600))
	check(clone, false)
	testcheck.NoError(t, os.Remove(filepath.Join(clone, "extra.go")))
	testcheck.NoError(t, os.WriteFile(filepath.Join(root, "main.go"), []byte("package main\nfunc main() { panic(1) }\n"), 0o600))
	check(clone, false)
}
