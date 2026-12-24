package processcontrol

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/envsetting"
	"overgo/internal/gomodule"
	"overgo/internal/pathidentity"
)

// CoverFolderEnvironment names the coverage folder of a covered run (plan's CoveredRun): the folder its test binary
// writes its own counters to, and every process of the module's code it starts through here, and theirs in turn, writes
// its counters to and is named in (StartedFile). go test sets GOCOVERDIR to a folder of its own, which the run cannot
// read, so the run's folder goes by a name go does not set.
const CoverFolderEnvironment = "OVERGO_COVER_FOLDER"

// StartedFile is the file of a run's coverage folder that names, one process id a line, each process of the module's
// code started under the run (coveredChild): each must have written its counters, or what the run executed is not known.
const StartedFile = "started"

// CoverFolder is the coverage folder of the covered run this process is part of, none outside one. It governs only
// where coverage goes, so go test's cache does not key on it.
func CoverFolder() string {
	return envsetting.UncachedNeutral(CoverFolderEnvironment, "names where a covered run's processes write their coverage")
}

// coveredArguments are the arguments of the running binary started again under the run's coverage folder: a run of it as
// a test, its arguments holding a -test. flag, is told the folder, since a test binary writes its counters where
// -test.gocoverdir says and, where none is said, to a folder of its own it removes; a run of it as a command (its
// TestMain's) writes them where GOCOVERDIR says (coveredChild).
func coveredArguments(args []string, folder string) []string {
	if !slices.ContainsFunc(args, func(argument string) bool {
		return strings.HasPrefix(argument, "-test.") || strings.HasPrefix(argument, "--test.")
	}) {
		return args
	}
	return append([]string{"-test.gocoverdir=" + folder}, args...)
}

// coveredChild readies run, a process of the module's code started under the run's coverage folder (commandFor), to
// write its counters there, even where its starter gave it an environment of its own: a covered child without
// GOCOVERDIR writes none, and says so on its standard error, which a test reading its child's output took for the child's
// own last line (TestTrainingCommandRunsAWorkbenchRewardRun failed the Linux baseline's lanes, 2026-12-09). The folder is
// handed on, so the child's own children are covered as it is.
func coveredChild(run *exec.Cmd, folder string) {
	run.Env = append(run.Environ(), CoverFolderEnvironment+"="+folder, "GOCOVERDIR="+folder)
	// Like coverage, read notes must survive a caller-supplied environment.
	if notes := envsetting.UncachedNeutral(envsetting.DataReads, "names the covered run's data read log"); notes != "" {
		run.Env = append(run.Env, envsetting.DataReads+"="+notes)
	}
}

// privateFileMode is the mode of a file this package writes that only its user reads.
const privateFileMode = 0o600

// nameStarted names the started process pid in the run's coverage folder (StartedFile). A name that cannot be written
// leaves the process's counters unnamed, and the run, whose writers then outnumber its named processes, is read as one
// whose processes' code is not known (plan's coveredChildren); the error says why.
func nameStarted(folder string, pid int) error {
	started, err := os.OpenFile(filepath.Join(folder, StartedFile), os.O_APPEND|os.O_CREATE|os.O_WRONLY, privateFileMode)
	if err != nil {
		return err
	}
	_, err = started.WriteString(strconv.Itoa(pid) + "\n")
	return errors.Join(err, started.Close())
}

// coverGuard is the file a checkout keeps that its covered builds run go's tools through (CoverFlags), from its root
// with forward slashes.
const coverGuard = "scripts/coverguard"

// CoverFlags are the go build flags under which a build in the checkout at root counts what it executes of the whole of
// module, the one home of them: a lane test's binary (plan's CoveredRun), a cell's covered tool (cmd/validate's
// runTool) and every build a covered run starts (coveredBuild) are built under them. -coverpkg alone turns coverage on.
// Where the checkout holds the guard (coverGuard), go runs its tools through it, and each store cover writes to a
// counter tests the counter first: every worker of a parallel host kernel stored to the same words, whose cache line
// then moved between their cores, and cmd/train's TestCodecRouteTrainsADecoderOrNamesTheMissingOperator took 126.1 s
// covered where it takes 29.5 s plain; guarded it took 29.0 s and its profile named the blocks the unguarded one did
// (2026-12-24). The guard changes the cover tool's identity, so go keeps guarded objects apart from the tool's own. A
// guarded store counts against the inliner's budget where cover's own does not: 93 of internal/hostmath's 122 inlinable
// functions stay inlinable, so a covered run's allocation counts and timings are not the plain build's. A checkout
// without the file, as a fixture's, builds covered as it did, and so does a build with no checkout known; a guard that
// cannot be read is named all the same, and go then fails the build where it would have run unguarded.
func CoverFlags(root, module string) []string {
	flags := []string{"-coverpkg=" + module + "/..."}
	if root == "" {
		return flags
	}
	// The guard is named in full: go runs each tool in a folder of the build's, not the one go was started in.
	guard, _ := filepath.Abs(filepath.Join(root, filepath.FromSlash(coverGuard)))
	if _, present, err := pathidentity.Present(guard); present || err != nil {
		flags = append(flags, `-toolexec=sh "`+guard+`"`)
	}
	return flags
}

// coveredBuild are the arguments of a go command, started in directory, that builds the module's packages (go build,
// go test -c) under a covered run, so the binary it makes counts what it executes of the whole module, as the run's
// test binary does (CoverFlags, in the checkout its directory is in): a binary its starter runs then writes its
// counters to the run's folder and is named there (commandFor), where one built plain had been moduleChild, and its
// starter kept its package reach (the model journeys' server, fb3217b7a). A build that names its own coverage is left
// as it is, and so is one that replaces files by an -overlay, whose lines are not the checkout's, so its counters could
// not name the checkout's functions.
func coveredBuild(directory string, args []string) []string {
	verb, named := GoVerb(args)
	own, known := debug.ReadBuildInfo()
	builds := verb == "build" || verb == "test" && slices.Contains(args, "-c")
	if !named || !builds || !known || own.Main.Path == "" || slices.ContainsFunc(args, func(argument string) bool {
		return strings.HasPrefix(argument, "-cover") || strings.HasPrefix(argument, "-overlay")
	}) {
		return args
	}
	at := slices.Index(args, verb) + 1
	root, _, _ := gomodule.Enclosing(goDirectory(directory, args))
	return slices.Concat(args[:at], CoverFlags(root, own.Main.Path), args[at:])
}

// coveredRun is what starts go run of the module's packages, args, under a covered run whose folder is folder: the go
// command's build of them, made covered (coveredBuild) into the folder, and that binary run with the program's
// arguments, so the process of the module's code is the one started, named and read; go run's own process writes no
// counters and names no child, so its program's counters had been read as no one's. The build runs in directory under
// env, as go run would have. Any other command, and a go run that names -exec or an -overlay, is path and args as they
// are.
func coveredRun(ctx context.Context, folder, path, directory string, env, args []string) (string, []string, error) {
	verb, named := GoVerb(args)
	if filepath.Base(path) != "go" || !named || verb != "run" || slices.ContainsFunc(args, func(argument string) bool {
		return strings.HasPrefix(argument, "-exec") || strings.HasPrefix(argument, "-overlay")
	}) {
		return path, args, nil
	}
	// go run's words: its flags, each with its value, then its package or its .go files, then the program's arguments.
	at := slices.Index(args, verb) + 1
	program := at
	for program < len(args) && strings.HasPrefix(args[program], "-") {
		if !strings.Contains(args[program], "=") && slices.Contains(goFlagsWithValue, args[program]) {
			program++
		}
		program++
	}
	if program < len(args) && strings.HasSuffix(args[program], ".go") {
		for program < len(args) && strings.HasSuffix(args[program], ".go") {
			program++
		}
	} else {
		program++
	}
	if program > len(args) {
		return path, args, nil
	}
	out, err := os.MkdirTemp(folder, "run-")
	if err != nil {
		return "", nil, err
	}
	binary := filepath.Join(out, "program")
	build := slices.Concat(args[:at-1], []string{"build", "-o", binary}, args[at:program])
	if output, err := CombinedOutput(ctx, Command{Path: path, Args: build, Dir: directory, Env: env}); err != nil {
		return "", nil, fmt.Errorf("processcontrol: go run %s, built covered: %w: %s", strings.Join(args[at:program], " "), err, strings.TrimSpace(string(output)))
	}
	return binary, slices.Clone(args[program:]), nil
}
