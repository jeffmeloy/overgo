package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/clioptions"
	"overgo/internal/gitauthority"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
)

// A row's closing commit runs the cycle's lanes at that commit (lanes-on-close): the landing that completes a row's last
// open step names its commit the one the lanes run at next and starts a runner of them, which runs them in a checkout of
// their own under the trunk's process state, so the working folder stays free, then again at the newest commit that
// closed a row while they ran, until none is newer. A close while a run goes waits for it rather than end it: the lanes
// take turns with each commit (lanes-turns), so a run can outlast the time between two closes, and a run each close
// overtook would never end. Two of the five lanes had failed at 1ab2ac601, 66 commits after their last run, since
// nothing ran them while the plan held rows. A run runs only what the changes since each lane's last pass reach
// (validate -reached): running every lane on every close held the card from 11:57 to 19:30 on 2026-11-18 (lanes-reach).
const (
	// lanesCheckout is the detached worktree the lanes run in on a row's close, and lanesLock the lock a runner holds
	// while it runs them there.
	lanesCheckout = "lanes"
	lanesLock     = lanesCheckout + ".lock"
	// lanesDueFile keeps the newest commit that closed a row, the commit the lanes run at next, which a closing landing
	// writes, and lanesVerdictFile the commit a runner last completed with a verdict, which only the runner holding the
	// lock writes after the run ends (pass or fail). A run killed before reaching a verdict leaves the commit due.
	lanesDueFile     = "lanes_due.json"
	lanesVerdictFile = landing.LanesVerdictFile
	// lanesLogFile is where a runner says what it runs and how each run ended.
	lanesLogFile = "lanes.log"
	// lanesRunnerPrefix begins the directory each runner's program is built into.
	lanesRunnerPrefix = "lanes-runner-"
)

// lanesDue is the newest commit that closed a row, the rows it closed, and the lanes the landings since the last run
// that reached a verdict put off that the cycle's own lanes do not run, which the run at the commit runs too.
type lanesDue struct {
	Commit   string                `json:"commit"`
	Rows     []string              `json:"rows"`
	Deferred landing.DeferredLanes `json:"deferred,omitempty"`
}

// closedRows are the rows of reference that commit's plan no longer holds: the landing that completes a row's last open
// step removes the row (plan.Item).
func closedRows(root, reference, commit string) ([]string, error) {
	if landing.IsPlanOnlyRef(reference) {
		return nil, nil
	}
	published, err := gitauthority.Query(context.Background(), root, "show", commit+":"+plan.Path)
	if err != nil {
		return nil, err
	}
	document, err := plan.Parse(published)
	if err != nil {
		return nil, err
	}
	var closed []string
	for row := range strings.SplitSeq(reference, ",") {
		item, _, _ := strings.Cut(strings.TrimSpace(row), "/")
		if !slices.ContainsFunc(document.Items, func(open plan.Item) bool { return open.ID == item }) && !slices.Contains(closed, item) {
			closed = append(closed, item)
		}
	}
	return closed, nil
}

// lanesAfterLanding schedules the post-commit re-test runner whenever commit
// closed a row or deferred reached GPU/model tests (slow-tests-after-commit/do), or landed code while an earlier
// commit's re-test was unfinished (SQA-660). The lanes putOff names, those the
// cycle's own lanes do not run, are kept in the due record with those an earlier commit put off that no passing verdict
// at that commit ran, so the run at commit runs them all (every-deferred-lane-runs): a red verdict stops at the first
// failing lane, so it does not say the lanes after it ran (SQA-650); of those, what the run at the earlier commit passed
// leaves (DeferredLanes.Owed, SQA-651).
func lanesAfterLanding(root, reference, commit string, deferred bool, putOff landing.DeferredLanes, start func() error) (string, error) {
	closed, err := closedRows(root, reference, commit)
	if err != nil {
		return "", err
	}
	if err := processlock.EnsureStateDirectory(root); err != nil {
		return "", err
	}
	state := filepath.Join(root, processlock.StateDirectory)
	earlier, completed, err := lanesRecords(state)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return "", err
	}
	unfinished := earlier.Commit != "" && (earlier.Commit != completed.Commit || !completed.Passed)
	var rows []string
	var label string
	switch {
	case len(closed) > 0:
		rows = closed
		label = strings.Join(closed, ", ") + " closed"
	case (deferred || len(putOff) > 0) && !landing.IsPlanOnlyRef(reference):
		rows = []string{reference}
		label = reference + " deferred GPU/model tests"
	// A landing of code while an earlier commit's re-test is unfinished moves it to this commit, so the runner yields
	// to the code that stands (SQA-660: 13b82f90e stayed due, its runner on obsolete code, after two later landings).
	case unfinished && !landing.IsPlanOnlyRef(reference):
		rows = earlier.Rows
		label = fmt.Sprintf("%s moved the unfinished re-test at %.12s", reference, earlier.Commit)
	default:
		return "", nil
	}
	if unfinished {
		owed, err := earlier.Deferred.Owed(root, earlier.Commit)
		if err != nil {
			return "", err
		}
		putOff = owed.Merge(putOff)
	}
	if err := jsonfile.Write(filepath.Join(state, lanesDueFile), lanesDue{Commit: commit, Rows: rows, Deferred: putOff}, clioptions.PrivateFileMode); err != nil {
		return "", err
	}
	// A checkout that puts the card off names the commit due and starts nothing (landing.DeferCardEnvironment).
	if start == nil {
		return fmt.Sprintf("%s: the cycle's lanes are due at %.12s and no run starts, this checkout putting the card off (%s); go run ./cmd/loop -lanes-due runs them",
			label, commit, landing.DeferCardEnvironment), nil
	}
	said := fmt.Sprintf("%s: the cycle's lanes run at %.12s in %s", label, commit, filepath.Join(state, lanesCheckout))
	lock, err := processlock.Acquire(filepath.Join(state, lanesLock), clioptions.PrivateFileMode)
	if errors.Is(err, processlock.ErrBusy) {
		return said + " once the run going there ends, said in " + filepath.Join(state, lanesLogFile), nil
	}
	if err != nil {
		return "", err
	}
	if err := lock.Close(); err != nil {
		return "", err
	}
	return said + ", said in " + filepath.Join(state, lanesLogFile), start()
}

// startLanesRunner starts the lanes runner (runLanesDue) as a process that outlives the landing
// (processcontrol.StartDetached), built from the trunk's commit (buildChecker) into a directory of its own under the
// process state, in the environment a landing's tools run in (landingEnvironment), its output appended to the lanes log.
func startLanesRunner() error {
	state, err := filepath.Abs(filepath.Join(loopWorktree, processlock.StateDirectory))
	if err != nil {
		return err
	}
	// Windows keeps a running program's file: the programs of runners that ended are removed here, and one still
	// running is left for a later start to remove.
	built, err := filepath.Glob(filepath.Join(state, lanesRunnerPrefix+"*"))
	if err != nil {
		return err
	}
	for _, directory := range built {
		_ = os.RemoveAll(directory)
	}
	directory, err := os.MkdirTemp(state, lanesRunnerPrefix)
	if err != nil {
		return err
	}
	runner := filepath.Join(directory, artifact.ExecutableName("loop"))
	var said bytes.Buffer
	if refusal, err := buildChecker(loopWorktree, runner, "./cmd/loop", func(arguments ...string) (string, error) {
		err := runToolEnv(os.Environ(), nil, io.Discard, &said, arguments...)
		return strings.TrimSpace(said.String()), err
	}); err != nil {
		return fmt.Errorf("the lanes runner does not build: %s", refusal)
	}
	configured, err := configuredEnvironment()
	if err != nil {
		return err
	}
	// The runner outlives the session that starts it, so it keeps its files in the gate's temporary folder and not
	// in the session's, which ends with the session: the runner at dce1fd7a1 died when it did (SQA-647).
	environment, err := toolEnvironment(os.Environ(), configured)
	if err != nil {
		return err
	}
	log, err := os.OpenFile(filepath.Join(state, lanesLogFile), os.O_APPEND|os.O_CREATE|os.O_WRONLY, clioptions.PrivateFileMode)
	if err != nil {
		return err
	}
	trunk, err := filepath.Abs(loopWorktree)
	if err == nil {
		_, err = processcontrol.StartDetached(processcontrol.Command{
			Path: runner, Args: []string{"-lanes-due"}, Dir: trunk, Env: environment, Stdout: log, Stderr: log,
		})
	}
	return errors.Join(err, log.Close())
}

// runLanesDue runs the cycle's lanes with run at the commit due (lanesDue), in the lanes checkout moved there, once. A
// commit named due while it ran is run by the runner next starts, built from the trunk (startLanesRunner), once this
// one lets the lanes go: a runner that ran each later commit itself supervised every run with its own build, and the
// one built at f46760944 ended the runs at d0eaf0f9a and 9b40546f8 on 2026-11-20 at the bound verdict-steady had
// replaced (lanes-runner-current). Where another runner holds the lanes it runs nothing: that runner starts the next
// once its run ends. A run that fails is said, and the next commit due still runs.
func runLanesDue(root string, output io.Writer, run func(checkout string) error, next func() error) error {
	state := filepath.Join(root, processlock.StateDirectory)
	checkout, err := filepath.Abs(filepath.Join(state, lanesCheckout))
	if err != nil {
		return err
	}
	lock, err := processlock.Acquire(filepath.Join(state, lanesLock), clioptions.PrivateFileMode)
	if errors.Is(err, processlock.ErrBusy) {
		fmt.Fprintln(output, "loop: another runner holds the lanes, and starts the next for the commit due")
		return nil
	}
	if err != nil {
		return err
	}
	lockClosed := false
	defer func() {
		if !lockClosed {
			_ = lock.Close()
		}
	}()
	due, completed, err := lanesRecords(state)
	if err == nil && due.Commit != completed.Commit {
		// The commit is marked completed only after its run reaches a verdict (pass or fail), so both a failed setup
		// (SQA-496) and a runner killed mid-run (SQA-551) leave it due for the next runner.
		err = runLanesAt(root, checkout, due, lanesRunnerBuild(), output, run, func(runErr error) error {
			verdict := landing.LanesVerdict{
				Commit: due.Commit,
				Rows:   due.Rows,
				Passed: runErr == nil,
				Ended:  time.Now(),
			}
			if runErr != nil {
				verdict.Error = runErr.Error()
				verdict.Failed = landing.MergeFailedTargets(plan.FailedLaneTests(root), landing.ParseFailedTargets(runErr.Error()))
			}
			return landing.WriteLanesVerdict(root, verdict)
		})
	}
	lockClosed = true
	if err = errors.Join(err, lock.Close()); err != nil {
		return err
	}
	return laterDue(state, output, next)
}

// laterDue starts the runner (next) for a commit named due that no run began: a close that named its commit while the
// lanes were held left its run to it. Nothing is due where no close named one.
func laterDue(state string, output io.Writer, next func() error) error {
	switch due, began, err := lanesRecords(state); {
	case errors.Is(err, fs.ErrNotExist):
		return nil
	case err != nil || due.Commit == began.Commit:
		return err
	}
	fmt.Fprintln(output, "loop: a later commit is due; the runner built from the trunk runs it")
	return next()
}

// holdingTheLanes runs work, a measurement's phases, holding the lanes lock a close's runner holds (runLanesDue), waited
// for where a runner holds it, taken before the card's turn the phases take so no runner holding it waits for the card
// beneath: one run at a time runs the lanes (lanes-record/one-runner). A close during work names its commit due and
// starts no run (lanesOnClose), and once work lets the lanes go the runner starts for that commit (laterDue), taking only
// what the later commits reach. The closing run of 2026-11-25 held no lock: it waited 130 times for the card a runner
// held beside it, its own lane tests 1 h 48 min of 4 h 50 min.
func holdingTheLanes(root string, output io.Writer, work, next func() error) error {
	state := filepath.Join(root, processlock.StateDirectory)
	if err := processlock.EnsureStateDirectory(root); err != nil {
		return err
	}
	lock, err := processlock.AcquireContext(context.Background(), filepath.Join(state, lanesLock), clioptions.PrivateFileMode)
	if err != nil {
		return err
	}
	return errors.Join(work(), lock.Close(), laterDue(state, output, next))
}

// lanesRecords reads the commit due and the one a runner last completed with a verdict, none where none completed:
// a runner started as another let the lock go, after it ran the commit due, does not run it again once its verdict is recorded.
func lanesRecords(state string) (due lanesDue, completed landing.LanesVerdict, err error) {
	err = jsonfile.Decode(filepath.Join(state, lanesDueFile), &due)
	if verdictErr := jsonfile.Decode(filepath.Join(state, lanesVerdictFile), &completed); !errors.Is(verdictErr, fs.ErrNotExist) {
		err = errors.Join(err, verdictErr)
	}
	return due, completed, err
}

// lanesRunnerBuild is the build of the runner supervising the lanes, as its first line names it: the commit it was
// built at, with its tree's changes where the build stamped any, or an unstamped build. A runner built before the lanes'
// code changed runs that code still, so a run's verdict is its runner's build's (lanes-trunk: the runner built at
// 28390a169 ran three later commits under the hand-off and bound they had replaced).
func lanesRunnerBuild() string {
	info, _ := debug.ReadBuildInfo()
	return describeBuild(builtCommit, info)
}

// builtCommit is the commit buildChecker built this program from, in a checkout of that commit alone; empty for a build
// made otherwise.
var builtCommit string

// describeBuild names a build: the commit buildChecker built it from, clean, where built names one; otherwise the
// commit go stamped and whether the tree it found held changes; otherwise an unstamped build. A build buildChecker made
// is named by its commit alone, since go stamps it from the main checkout above its worktree (runner-from-commit).
func describeBuild(built string, info *debug.BuildInfo) string {
	if built != "" {
		return fmt.Sprintf("%.12s", built)
	}
	revision, modified := "", false
	if info != nil {
		for _, setting := range info.Settings {
			switch setting.Key {
			case "vcs.revision":
				revision = setting.Value
			case "vcs.modified":
				modified = setting.Value == "true"
			}
		}
	}
	switch {
	case revision == "":
		return "an unstamped build"
	case modified:
		return fmt.Sprintf("%.12s with its tree's changes", revision)
	}
	return fmt.Sprintf("%.12s", revision)
}

// runLanesAt moves checkout to the commit due (moveTree) and runs the lanes there with run,
// saying when they began, under the runner's build (lanesRunnerBuild), and how they ended; only a checkout that cannot
// be moved or a verdict record that cannot be written fails it. A run ends without a failure where every test it took
// passed or it yielded to a newer commit due between packages, each test it ran kept as it ended (lanes-record), as its
// own output says. completed, where given, records the commit after the run finishes with a verdict (pass or fail), so
// a run interrupted before reaching a verdict remains due (SQA-551).
func runLanesAt(root, checkout string, due lanesDue, runner string, output io.Writer, run func(checkout string) error, completed func(error) error) error {
	if err := moveTree(root, checkout, due.Commit); err != nil {
		return err
	}
	began := time.Now()
	sayLastLanesRun(root, output)
	end, stop, err := beginLanesRun(root, due.Commit, runner, began)
	if err != nil {
		return err
	}
	defer stop()
	fmt.Fprintf(output, "loop: %s the cycle's lanes run at %.12s, which closed %s, under the runner built at %s\n",
		began.Format(time.DateTime), due.Commit, strings.Join(due.Rows, ", "), runner)
	verdict := "ended without a failure"
	runErr := run(checkout)
	if errors.Is(runErr, processcontrol.ErrIncompleteRun) {
		verdict = "stopped incomplete (yielded): " + runErr.Error()
	} else if runErr != nil {
		verdict = "did not pass: " + runErr.Error()
	}
	fmt.Fprintf(output, "loop: %s the lanes at %.12s %s after %s\n", time.Now().Format(time.DateTime), due.Commit, verdict, time.Since(began).Round(time.Second))
	if err := end(verdict); err != nil {
		return err
	}
	if completed != nil && !errors.Is(runErr, processcontrol.ErrIncompleteRun) {
		return completed(runErr)
	}
	return nil
}

// moveTree checks a worktree of root's repository out at commit, adding it on first use and discarding what its last
// use wrote there.
func moveTree(root, checkout, commit string) error {
	if _, err := os.Lstat(filepath.Join(checkout, ".git")); errors.Is(err, os.ErrNotExist) {
		return gitWrite(root, "worktree", "add", "--quiet", "--detach", checkout, commit)
	}
	return errors.Join(gitWrite(checkout, "checkout", "--quiet", "--detach", "--force", commit), gitWrite(checkout, "clean", "--quiet", "-d", "--force"))
}
