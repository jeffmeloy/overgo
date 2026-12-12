package processcontrol

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/envsetting"
)

// CoverFolderEnvironment names the coverage folder of a covered run (plan's CoveredRun): the folder its test binary
// writes its own counters to, and every process of the module's code it starts through here, and theirs in turn, writes
// its counters to and is named in (StartedFile). go test sets GOCOVERDIR to a folder of its own, which the run cannot
// read, so the run's folder goes by a name go does not set.
const CoverFolderEnvironment = "OVERGO_COVER_FOLDER"

// StartedFile is the file of a run's coverage folder that names, one process id a line, each process of the module's
// code started under the run (coveredChild): each must have written its counters, or what the run executed is not known.
const StartedFile = "started"

// coverFolder is the coverage folder of the run this process is part of, none outside one. It governs only where
// coverage goes, so go test's cache does not key on it.
func coverFolder() string {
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
}

// privateFileMode is the mode of a file this package writes that only its user reads.
const privateFileMode = 0o600

// nameStarted names the started process pid in the run's coverage folder (StartedFile). A name that cannot be written
// leaves the process's counters unnamed, and the run, whose writers then outnumber its named processes, is read as one
// whose processes' code is not known (plan's coveredChildren).
func nameStarted(folder string, pid int) {
	if started, err := os.OpenFile(filepath.Join(folder, StartedFile), os.O_APPEND|os.O_CREATE|os.O_WRONLY, privateFileMode); err == nil {
		_, _ = started.WriteString(strconv.Itoa(pid) + "\n")
		_ = started.Close()
	}
}
