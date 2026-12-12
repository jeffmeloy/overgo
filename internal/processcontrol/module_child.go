package processcontrol

import (
	"debug/buildinfo"
	"os"
	"os/exec"
	pathpkg "path"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"

	"overgo/internal/envsetting"
	"overgo/internal/gomodule"
)

// goVerbsRunningCode are the go tool's verbs that run the module's code; a build, a list or a vet compiles it and runs
// none.
var goVerbsRunningCode = []string{"run", "test", "generate"}

// goVerbsLoadingPackages are the go tool's verbs that load packages from the source tree they run in.
var goVerbsLoadingPackages = []string{"build", "generate", "install", "list", "run", "test", "vet"}

// GoVerb is the verb of a go command's arguments, past the flags before it (-C takes its directory), and whether the
// arguments name one.
func GoVerb(args []string) (string, bool) {
	for index := 0; index < len(args); index++ {
		switch {
		case args[index] == "-C":
			index++
		case !strings.HasPrefix(args[index], "-"):
			return args[index], true
		}
	}
	return "", false
}

// GoVerbRunsCode says the go tool's verb runs the module's own code.
func GoVerbRunsCode(verb string) bool { return slices.Contains(goVerbsRunningCode, verb) }

// runsModuleCode says a process a command starts runs this module's own Go code, which the starting process's coverage
// cannot see unless the child writes its own (coveredChild): go run, go test or go generate, the running binary run
// again (self), or a binary whose build names the same main module. git, ffmpeg, a browser and go's other verbs run none
// of it, and a test that starts only those keeps its executed reach (SQA-691: each had been read as spawning, its reach
// discarded and the test rerun at every commit).
func runsModuleCode(path, directory string, args []string) (runs, self bool) {
	if filepath.Base(path) == "go" {
		verb, named := GoVerb(args)
		return named && GoVerbRunsCode(verb), false
	}
	// A relative path with a separator is the command's directory's, as exec reads it.
	if !filepath.IsAbs(path) && strings.ContainsRune(path, filepath.Separator) && directory != "" {
		path = filepath.Join(directory, path)
	}
	resolved, lookErr := exec.LookPath(path)
	started, startedErr := os.Stat(resolved)
	running, selfErr := os.Executable()
	runningInfo, runningErr := os.Stat(running)
	if lookErr == nil && startedErr == nil && selfErr == nil && runningErr == nil && os.SameFile(started, runningInfo) {
		return true, true
	}
	// A file go wrote is read for the module it was built from; one it did not write is no module's.
	child, readErr := buildinfo.ReadFile(resolved)
	own, known := debug.ReadBuildInfo()
	return lookErr == nil && readErr == nil && known && child.Main.Path != "" && child.Main.Path == own.Main.Path, false
}

// moduleChild is the command that starts a process running the module's own code (runsModuleCode) that writes no
// coverage of its own to the run's folder (coveredChild), apart from every other command, so a coverage profile names it
// when, and only when, its process started one (plan's spawnStarters).
func moduleChild(path string, args ...string) *exec.Cmd { return exec.Command(path, args...) }

// treeRead says what of the module a go command started with args in directory loads: whole where it loads packages of
// the checkout this process runs in (a verb that loads them, goVerbsLoadingPackages, run in a directory under the
// checkout's root, its -C directory read as go reads it and a relative one from the working directory), and own, the
// directory, where the one package it loads is the running test's own (ownPackageOnly), the package this binary tests.
// The checkout's root is the nearest go.mod above the working directory, where a test binary runs, that declares the
// module this binary was built from (debug.ReadBuildInfo). A test that changed to a module of another name, a fixture's
// (t.Chdir), is in no checkout of this module, and the root is read above the command's own directory instead: taken
// for the tree, cmd/gate's preflight test read the tree's identity at every landing (SQA-751). A fixture that declares
// this module but lies outside the checkout, as the landing's do, is not the tree. Nothing is read as the process
// starts: a package-level reading of the starting directory had owed every test of the 150 packages that import this
// one (SQA-759). A working directory that cannot be read, or a binary that names no module of its own, is taken as the
// module's.
func treeRead(path, directory string, args []string) (whole bool, own string) {
	verb, named := GoVerb(args)
	if filepath.Base(path) != "go" || !named || !slices.Contains(goVerbsLoadingPackages, verb) {
		return false, ""
	}
	working, err := os.Getwd()
	for index := 0; index < len(args) && args[index] != verb; index++ {
		if value, joined := strings.CutPrefix(args[index], "-C="); joined {
			directory = within(directory, value)
		} else if args[index] == "-C" && index+1 < len(args) {
			directory = within(directory, args[index+1])
		}
	}
	if !filepath.IsAbs(directory) {
		directory = filepath.Join(working, directory)
	}
	built, known := debug.ReadBuildInfo()
	if err != nil || !known || built.Main.Path == "" {
		return true, ""
	}
	root, module, found := gomodule.Enclosing(working)
	if !found || module != built.Main.Path {
		root, module, found = gomodule.Enclosing(directory)
	}
	relative, relErr := filepath.Rel(root, filepath.Clean(directory))
	if !found || module != built.Main.Path || relErr != nil || relative == ".." || strings.HasPrefix(relative, ".."+string(filepath.Separator)) {
		return false, ""
	}
	if pathpkg.Join(module, filepath.ToSlash(relative)) == strings.TrimSuffix(built.Path, ".test") && ownPackageOnly(verb, args) {
		return false, filepath.Clean(directory)
	}
	return true, ""
}

// goFlagsWithValue are the go flags, the build's and go test's, whose value is the next argument where no "=" joins it.
var goFlagsWithValue = []string{"-C", "-o", "-overlay", "-tags", "-run", "-skip", "-bench", "-benchtime", "-count", "-cpu",
	"-parallel", "-timeout", "-coverprofile", "-covermode", "-coverpkg", "-cpuprofile", "-memprofile", "-blockprofile",
	"-mutexprofile", "-outputdir", "-exec", "-p", "-ldflags", "-gcflags", "-asmflags", "-modfile", "-mod", "-pkgdir",
	"-toolexec", "-list", "-shuffle", "-fuzz", "-fuzztime", "-test.run", "-test.count"}

// ownPackageOnly says a go command names no package but the one in its directory: "." or none. Run in the starting
// test's own directory, it loads that test's package, which go test's cache keys the test's pass on already, so the
// tree's identity is not read, and the package's own files are, where a build tag can bring in one the test's build
// leaves out (ownPackageFiles; SQA-699: each such command keyed its test on the whole tree, and any Go edit anywhere
// emptied the cache of about 26 packages). An argument it cannot tell from a package is taken for another package.
func ownPackageOnly(verb string, args []string) bool {
	after := slices.Index(args, verb) + 1
	for index := after; index < len(args); index++ {
		argument := args[index]
		switch {
		case strings.HasPrefix(argument, "-"):
			if !strings.Contains(argument, "=") && slices.Contains(goFlagsWithValue, argument) {
				index++
			}
		case argument != ".":
			return false
		}
	}
	return true
}

// ownPackageFiles reads each Go file of the package in directory, so go test's cache keys the starting test's pass
// on them: a file a build tag leaves out of the test's own build, which the command's tags can bring in, among them.
func ownPackageFiles(directory string) {
	names, _ := filepath.Glob(filepath.Join(directory, "*.go"))
	for _, name := range names {
		_, _ = os.ReadFile(name)
	}
}

// within is the directory go -C names, read from directory: itself where it is absolute.
func within(directory, named string) string {
	if filepath.IsAbs(named) {
		return named
	}
	return filepath.Join(directory, named)
}

// commandFor is the command that starts path with args in directory, and the coverage folder of the run it is part of
// where the process is one of the module's code that its starter names there (coveredChild; named says the starter can):
// a child of the running binary under such a folder writes its coverage there, and every other process that runs the
// module's own code is moduleChild. A go command that loads the module's packages reads the tree's identity the gate
// gives the tests it runs (envsetting.TreeIdentity), so go test's cache keys the pass of a test that starts one, through
// any helper, on the tree the child read: it keys a pass on the test binary and the files the test opens, not on what a
// child built or listed (SQA-692: go list guards and a command a test reached through a helper replayed passes over
// broken code).
func commandFor(path, directory string, args []string, named bool) (*exec.Cmd, string) {
	switch whole, own := treeRead(path, directory, args); {
	case whole:
		_ = envsetting.Neutral(envsetting.TreeIdentity, "keys a test that starts go on the module's packages on the tree, which go test's cache does not see")
	case own != "":
		ownPackageFiles(own)
	}
	runs, self := runsModuleCode(path, directory, args)
	folder := ""
	if runs && named {
		folder = coverFolder()
	}
	switch {
	case runs && (!self || folder == ""):
		return moduleChild(path, args...), folder
	case runs:
		args = coveredArguments(args, folder)
	}
	return exec.Command(path, args...), folder
}
