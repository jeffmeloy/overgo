package processcontrol

import (
	"context"
	"debug/buildinfo"
	"errors"
	"io/fs"
	"os"
	"os/exec"
	pathpkg "path"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"

	"overgo/internal/envsetting"
	"overgo/internal/gomodule"
	"overgo/internal/pathidentity"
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
// cannot see unless the child writes its own (coveredChild): go run, go test (but go test -c, which builds alone) or go
// generate where its module can load this one (loadsModule), the running binary run again (self), or a binary whose
// build names the same main module, and whether that binary was built covered (-cover, as coveredBuild builds one), so
// it writes its counters where GOCOVERDIR says. git, ffmpeg, a browser and go's other verbs run none of it, and a test
// that starts only those keeps its executed reach (SQA-691: each had been read as spawning, its reach discarded and the
// test rerun at every commit).
// A command no file answers starts nothing, so runs none; one whose file cannot be read otherwise is an error. The
// running binary unlinked or replaced on disk, as a lanes runner's directory a later start removed, is no file a command
// names, and a file is read for its build whatever its executable format (SQA-826: a failed stat of the running binary
// had refused every command, git's among them, and an ELF-only reading had read no Windows binary of the module as
// one).
func runsModuleCode(path, directory string, args []string) (runs, self, covered bool, err error) {
	if filepath.Base(path) == "go" {
		verb, named := GoVerb(args)
		return named && GoVerbRunsCode(verb) && !(verb == "test" && slices.Contains(args, "-c")) && loadsModule(goDirectory(directory, args)), false, false, nil
	}
	// A relative path with a separator is the command's directory's, as exec reads it.
	if !filepath.IsAbs(path) && strings.ContainsRune(path, filepath.Separator) && directory != "" {
		path = filepath.Join(directory, path)
	}
	// A command no file answers, or one not executable, starts nothing, and its start says why.
	resolved, err := exec.LookPath(path)
	if errors.Is(err, exec.ErrNotFound) || errors.Is(err, fs.ErrNotExist) || errors.Is(err, fs.ErrPermission) {
		return false, false, false, nil
	}
	if err != nil {
		return false, false, false, err
	}
	started, err := os.Stat(resolved)
	if err != nil {
		return false, false, false, err
	}
	running, err := os.Executable()
	if err != nil {
		return false, false, false, err
	}
	runningInfo, present, err := pathidentity.Present(running)
	if err != nil {
		return false, false, false, err
	}
	own, known := debug.ReadBuildInfo()
	cover := debug.BuildSetting{Key: "-cover", Value: "true"}
	if present && os.SameFile(started, runningInfo) {
		// A nested go test may inherit a covered caller's folder even when
		// its own binary was built plain and would refuse -test.gocoverdir.
		return true, true, known && slices.Contains(own.Settings, cover), nil
	}
	if !known {
		return false, false, false, nil
	}
	// A file go wrote is read for the module it was built from, an ELF, PE or Mach-O file, its symbols stripped or not,
	// alike (debug/buildinfo); one go did not write, or one buildinfo cannot read, is no module's. Only a failure to
	// read the file is an error.
	file, err := os.Open(resolved)
	if err != nil {
		return false, false, false, err
	}
	defer file.Close()
	child, err := buildinfo.Read(file)
	if _, unread := errors.AsType[*fs.PathError](err); unread {
		return false, false, false, err
	}
	if err != nil || child.Main.Path == "" || child.Main.Path != own.Main.Path {
		return false, false, false, nil
	}
	return true, false, slices.Contains(child.Settings, cover), nil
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
// module's. For a command outside the checkout, outside names the checkout against which to verify a snapshot.
func treeRead(path, directory string, args []string) (whole bool, own, outside string) {
	verb, named := GoVerb(args)
	if filepath.Base(path) != "go" || !named || !slices.Contains(goVerbsLoadingPackages, verb) {
		return false, "", ""
	}
	working, err := os.Getwd()
	directory = goDirectory(directory, args)
	built, known := debug.ReadBuildInfo()
	if err != nil || !known || built.Main.Path == "" {
		return true, "", ""
	}
	root, module, found := gomodule.Enclosing(working)
	if !found || module != built.Main.Path {
		root, module, found = gomodule.Enclosing(directory)
	}
	relative, relErr := filepath.Rel(root, filepath.Clean(directory))
	if !found || module != built.Main.Path {
		return false, "", ""
	}
	if relErr != nil || relative == ".." || strings.HasPrefix(relative, ".."+string(filepath.Separator)) {
		return false, "", root
	}
	if pathpkg.Join(module, filepath.ToSlash(relative)) == strings.TrimSuffix(built.Path, ".test") && ownPackageOnly(verb, args) {
		return false, filepath.Clean(directory), ""
	}
	return true, "", ""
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

// goDirectory is the absolute directory a go command started with args in directory loads its packages from: its -C
// directory, read as go reads it, and a relative one from the working directory.
func goDirectory(directory string, args []string) string {
	verb, _ := GoVerb(args)
	for index := 0; index < len(args) && args[index] != verb; index++ {
		if value, joined := strings.CutPrefix(args[index], "-C="); joined {
			directory = within(directory, value)
		} else if args[index] == "-C" && index+1 < len(args) {
			directory = within(directory, args[index+1])
		}
	}
	if !filepath.IsAbs(directory) {
		working, _ := os.Getwd()
		directory = filepath.Join(working, directory)
	}
	return directory
}

// loadsModule says a go command run in directory can load this binary's module, so a run or test of it may run the
// module's code: its own module is this one, its go.mod names this one (a require or a replace), or a workspace
// (GOWORK, a go.work above it) can bring this one in. A module of another name that names none of these, a fixture's,
// runs none of it: cmd/plan's -verify fixture ran go test in one, and its test was held to its package reach. A
// directory in no module, a binary that names no module of its own and a go.mod that cannot be read are taken as able.
func loadsModule(directory string) bool {
	built, known := debug.ReadBuildInfo()
	root, module, found := gomodule.Enclosing(directory)
	if !known || built.Main.Path == "" || !found || module == built.Main.Path {
		return true
	}
	// A go.mod that cannot be read is taken as naming this module.
	declared, unread := os.ReadFile(filepath.Join(root, "go.mod"))
	names := unread != nil
	for line := range strings.Lines(string(declared)) {
		fields := strings.Fields(line)
		names = names || len(fields) > 0 && fields[0] != "module" && slices.Contains(fields, built.Main.Path)
	}
	if names {
		return true
	}
	if workspace := envsetting.Neutral("GOWORK", "says which modules a go command a process starts loads, so whether it runs this module's code"); workspace != "" && workspace != "off" {
		return true
	}
	for above := root; ; above = filepath.Dir(above) {
		// A workspace file that cannot be read is taken as one, as a go.mod that cannot be read is.
		if _, present, err := pathidentity.Present(filepath.Join(above, "go.work")); present || err != nil {
			return true
		}
		if filepath.Dir(above) == above {
			return false
		}
	}
}

// within is the directory go -C names, read from directory: itself where it is absolute.
func within(directory, named string) string {
	if filepath.IsAbs(named) {
		return named
	}
	return filepath.Join(directory, named)
}

// coveredSnapshot accepts a separate build tree only when its clean Git snapshot also describes the working
// module exactly. Audio tests snapshot dirty candidates. A same-named fixture or a changed clone must still
// report an uncovered child. The common in-tree build never needs Git.
func coveredSnapshot(ctx context.Context, root, directory string, args []string) bool {
	verb, _ := GoVerb(args)
	if verb != "build" && verb != "run" && !(verb == "test" && slices.Contains(args, "-c")) {
		return false
	}
	clone, module, found := gomodule.Enclosing(goDirectory(directory, args))
	if !found || module != gomodule.Declared(root) {
		return false
	}
	// Read both directories against the snapshot's index without refreshing it or changing either tree.
	for _, tree := range []string{clone, root} {
		status, err := Output(ctx, Command{Path: "git", Dir: clone, Args: []string{
			"--no-optional-locks", "--git-dir=" + filepath.Join(clone, ".git"), "--work-tree=" + tree,
			"status", "--porcelain=v1", "--untracked-files=normal",
		}})
		if err != nil || len(status) != 0 {
			return false
		}
	}
	return true
}

// commandFor is the command that starts path with args in directory under env, and the coverage folder of the run it
// is part of where the process is one of the module's code that its starter names there (coveredChild; named says the
// starter can). Under such a folder, a go command that builds the module's packages builds them covered (coveredBuild)
// and go run of them runs the binary so built (coveredRun), so every child of the module's code a covered run starts
// writes its counters there when built covered, including the running binary again. Every other process that runs the
// module's own code is moduleChild. A go command that loads the module's packages reads the tree's identity the gate
// gives the tests it runs (envsetting.TreeIdentity), so go test's cache keys the pass of a test that starts one, through
// any helper, on the tree the child read: it keys a pass on the test binary and the files the test opens, not on what a
// child built or listed (SQA-692: go list guards and a command a test reached through a helper replayed passes over
// broken code).
func commandFor(ctx context.Context, path, directory string, env, args []string, named bool) (*exec.Cmd, string, error) {
	whole, own, outside := treeRead(path, directory, args)
	switch {
	case whole:
		_ = envsetting.Neutral(envsetting.TreeIdentity, "keys a test that starts go on the module's packages on the tree, which go test's cache does not see")
	case own != "":
		ownPackageFiles(own)
	}
	folder := ""
	if named {
		folder = CoverFolder()
	}
	if folder != "" && (whole || own != "" || outside != "" && coveredSnapshot(ctx, outside, directory, args)) {
		args = coveredBuild(args)
		var err error
		if path, args, err = coveredRun(ctx, folder, path, directory, env, args); err != nil {
			return nil, "", err
		}
	}
	runs, _, covered, err := runsModuleCode(path, directory, args)
	if err != nil {
		return nil, "", err
	}
	switch {
	case runs && folder != "" && covered:
		args = coveredArguments(args, folder)
	case runs:
		return moduleChild(path, args...), folder, nil
	default:
		folder = ""
	}
	return exec.Command(path, args...), folder, nil
}
