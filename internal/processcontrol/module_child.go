package processcontrol

import (
	"debug/buildinfo"
	"os"
	"os/exec"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"

	"overgo/internal/envsetting"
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
// cannot see: go run, go test or go generate, the running binary run again, or a binary whose build names the same main
// module. git, ffmpeg, a browser and go's other verbs run none of it, and a test that starts only those keeps its
// executed reach (SQA-691: each had been read as spawning, its reach discarded and the test rerun at every commit).
func runsModuleCode(path, directory string, args []string) bool {
	if strings.TrimSuffix(filepath.Base(path), ".exe") == "go" {
		verb, named := GoVerb(args)
		return named && GoVerbRunsCode(verb)
	}
	// A relative path with a separator is the command's directory's, as exec reads it.
	if !filepath.IsAbs(path) && strings.ContainsRune(path, filepath.Separator) && directory != "" {
		path = filepath.Join(directory, path)
	}
	resolved, lookErr := exec.LookPath(path)
	started, startedErr := os.Stat(resolved)
	self, selfErr := os.Executable()
	running, runningErr := os.Stat(self)
	if lookErr == nil && startedErr == nil && selfErr == nil && runningErr == nil && os.SameFile(started, running) {
		return true
	}
	// A file go wrote is read for the module it was built from; one it did not write is no module's.
	child, readErr := buildinfo.ReadFile(resolved)
	own, known := debug.ReadBuildInfo()
	return lookErr == nil && readErr == nil && known && child.Main.Path != "" && child.Main.Path == own.Main.Path
}

// moduleChild is the command that starts a process running the module's own code (runsModuleCode), apart from every
// other command, so a coverage profile names it when, and only when, its process started one (plan's spawnStarters).
func moduleChild(path string, args ...string) *exec.Cmd { return exec.Command(path, args...) }

// readsTheTree says a go command started with args in directory loads packages of the module this process runs in: a
// verb that loads them (goVerbsLoadingPackages), run in a directory under the module's root (the nearest go.mod above
// this process's working directory, where a test binary runs), its -C directory read as go reads it. A working
// directory that cannot be read is taken as the module's.
func readsTheTree(path, directory string, args []string) bool {
	verb, named := GoVerb(args)
	if strings.TrimSuffix(filepath.Base(path), ".exe") != "go" || !named || !slices.Contains(goVerbsLoadingPackages, verb) {
		return false
	}
	working, err := os.Getwd()
	root := working
	for root != filepath.Dir(root) {
		if _, statErr := os.Stat(filepath.Join(root, "go.mod")); statErr == nil {
			break
		}
		root = filepath.Dir(root)
	}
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
	relative, relErr := filepath.Rel(root, directory)
	_, rooted := os.Stat(filepath.Join(root, "go.mod"))
	return err != nil || rooted == nil && relErr == nil && relative != ".." && !strings.HasPrefix(relative, ".."+string(filepath.Separator))
}

// within is the directory go -C names, read from directory: itself where it is absolute.
func within(directory, named string) string {
	if filepath.IsAbs(named) {
		return named
	}
	return filepath.Join(directory, named)
}

// commandFor is the command that starts path with args in directory: moduleChild where the process runs the module's
// own code. A go command that loads the module's packages reads the tree's identity the gate gives the tests it runs
// (envsetting.TreeIdentity), so go test's cache keys the pass of a test that starts one, through any helper, on the
// tree the child read: it keys a pass on the test binary and the files the test opens, not on what a child built or
// listed (SQA-692: go list guards and a command a test reached through a helper replayed passes over broken code).
func commandFor(path, directory string, args []string) *exec.Cmd {
	if readsTheTree(path, directory, args) {
		_ = envsetting.Neutral(envsetting.TreeIdentity, "keys a test that starts go on the module's packages on the tree, which go test's cache does not see")
	}
	if runsModuleCode(path, directory, args) {
		return moduleChild(path, args...)
	}
	return exec.Command(path, args...)
}
