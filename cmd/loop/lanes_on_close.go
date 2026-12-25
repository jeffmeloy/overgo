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
	"overgo/internal/quietmachine"
)

// A landing that changes code names its commit the one the cycle's lanes run at next and starts nothing
// (lanesAfterLanding). The lanes run when they are asked for (-lanes-revive), in a checkout of their own under the trunk's
// process state, so the working folder stays free, once at the newest commit due however many landed before it. They had
// run after every landing, and again at each session's start, each prompt and each test run by hand, so a pause held none
// of them back (verification/pause-and-batch). A run passes over each test a commit due while it runs reaches, runs
// the rest and ends incomplete, and the runner started next runs the newest commit due (laterDue). A run runs only
// what the changes since each lane's last pass reach (validate -reached): running every lane on every close held the
// card from 11:57 to 19:30 on 2026-11-18 (lanes-reach).

type lanesDue = landing.LanesDue

// lanesAfterLanding makes commit due to the re-test whenever it landed code, which runs at it, once asked for, what
// the one rule finds not current (cmd/validate -reached): the tests the gate put off, those of a row it closed, and those
// an earlier commit's unfinished re-test owed, the runner yielding to the code that stands (SQA-660). A commit's due no
// longer waits on the gate's saying it put tests off, which the loop had read from the gate's standard output while the
// gate says it on its standard error, so a landing that put model tests off started no re-test (SQA-680). What the
// landings put off is recorded nowhere: the runner runs every lane, and a test put off is owed because it is not
// current (landing.RetestLanes).
func lanesAfterLanding(trunk processlock.Trunk, reference, commit string) (string, error) {
	planOnly, err := landing.PlanOnlyCommit(context.Background(), trunk.Checkout(), commit)
	if err != nil || planOnly {
		return "", err
	}
	label := reference + " landed code"
	earlier, _, err := lanesRecords(trunk)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return "", err
	}
	if earlier.Commit != commit {
		detail, superseded, err := recoverLanesDue(trunk, commit)
		if err != nil || superseded {
			return label + detail, err
		}
		label += detail
	}
	return fmt.Sprintf("%s: the re-test is due at %.12s and starts when asked: go run ./cmd/loop -lanes-revive", label, commit), nil
}

// unpaused refuses where a recorded stop holds the trunk's unattended work (go run ./cmd/plan -stop), or where its record
// cannot be read: no run of the lanes is started, begun or handed on under a pause, whoever asks, and the commit due
// stays due for the one start after the resume.
func unpaused(ctx context.Context, trunk processlock.Trunk) error {
	stop, err := plan.ReadStop(ctx, trunk.Checkout(), "", plan.ExecutionUnattended)
	return errors.Join(err, stop.RequireExecution())
}

// recoverLanesDue repairs a missed write, including when the checker was
// built before the gate took ownership of publication. Recheck under the
// existing commit lock so a newer worktree landing can never be lost.
func recoverLanesDue(trunk processlock.Trunk, commit string) (detail string, superseded bool, err error) {
	ctx := context.Background()
	path, err := processlock.LandingTurnLock.Place(trunk)
	if err != nil {
		return "", false, err
	}
	lock, err := processlock.AcquireContext(ctx, path, clioptions.PrivateFileMode)
	if err != nil {
		return "", false, err
	}
	defer func() { err = errors.Join(err, lock.Close()) }()
	earlier, completed, err := lanesRecords(trunk)
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return "", false, err
	}
	if earlier.Commit == commit {
		return "", false, nil
	}
	if earlier.Commit != "" {
		base, err := gitauthority.Query(ctx, trunk.Checkout(), "merge-base", earlier.Commit, commit)
		if err != nil {
			return "", false, err
		}
		if strings.TrimSpace(string(base)) == commit {
			return fmt.Sprintf(", superseded by %.12s", earlier.Commit), true, nil
		}
		if earlier.Commit != completed.Commit || !completed.passed() {
			detail = fmt.Sprintf(", moving the unfinished re-test at %.12s", earlier.Commit)
		}
	}
	return detail, false, landing.NameLanesDue(trunk, commit)
}

// startLanesRunner starts the lanes runner (runLanesDue) as a process that outlives the command that asks for it, and
// none under a pause (unpaused): detached (processcontrol.StartDetached), built from the trunk's commit (buildChecker) into a directory of its own under the
// trunk's process state, in the environment a landing's tools run in (landingEnvironment), its output appended to the
// lanes log. It runs in the trunk's checkout, so a landing from a linked worktree starts the trunk's runner, which its
// one lanes lock keeps to one (SQA-792: one started in the worktree took a lock of its own and ran beside the
// trunk's). The build runs under ctx, the run's: a run a signal ended starts no runner after it (SQA-736).
func startLanesRunner(ctx context.Context, trunk processlock.Trunk) (err error) {
	if err := unpaused(ctx, trunk); err != nil {
		return err
	}
	// Each runner's program is built into a directory of its own, which its lock keeps (runnerLock): this start holds
	// it from the directory's making and passes it to the runner, which holds it while it and its tests run. The
	// directories of runners that ended are removed, each proven ended by its lock (reapRunners).
	runners, err := processlock.LanesRunner.Place(trunk, "*")
	if err != nil {
		return err
	}
	reaped := reapRunners(runners)
	directory, err := os.MkdirTemp(filepath.Split(runners))
	if err != nil {
		return errors.Join(err, reaped)
	}
	held, err := processlock.AcquireFresh(filepath.Join(directory, runnerLock), clioptions.PrivateFileMode)
	if err != nil {
		return errors.Join(err, reaped)
	}
	defer func() { err = errors.Join(err, held.Close()) }()
	runner := filepath.Join(directory, artifact.ExecutableName("loop"))
	var said bytes.Buffer
	if refusal, err := buildChecker(ctx, trunk, trunk.Checkout(), runner, "./cmd/loop", func(arguments ...string) (string, error) {
		err := runToolEnv(ctx, os.Environ(), nil, io.Discard, &said, arguments...)
		return strings.TrimSpace(said.String()), err
	}); err != nil {
		return fmt.Errorf("the lanes runner does not build: %s", refusal)
	}
	configured, err := configuredEnvironment(trunk)
	if err != nil {
		return err
	}
	// The runner outlives the session that starts it, so it keeps its files in the gate's temporary folder and not
	// in the session's, which ends with the session: the runner at dce1fd7a1 died when it did (SQA-647).
	// The runner holds the folder for its own run once it starts (-lanes-due); this process holds it until then.
	gateTemp, environment, err := toolEnvironment(os.Environ(), configured)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, gateTemp.Release()) }()
	// The runner says what it runs and how each run ended in the lanes log, where a runner's directory that could not
	// be removed is said too.
	log, err := os.OpenFile(processlock.LanesLog.Path(trunk), os.O_APPEND|os.O_CREATE|os.O_WRONLY, clioptions.PrivateFileMode)
	if err != nil {
		return err
	}
	if reaped != nil {
		fmt.Fprintf(log, "loop: an ended runner's directory is not removed: %v\n", reaped)
	}
	err = held.Pass(func(passed string) error {
		_, started := processcontrol.StartDetached(processcontrol.Command{
			Path: runner, Args: []string{"-lanes-due"}, Dir: trunk.Checkout(), Env: append(environment, passed), Stdout: log, Stderr: log,
		})
		return started
	})
	return errors.Join(err, log.Close())
}

// runnerLock is the lock in each runner's directory (processlock.LanesRunner): the start that makes the directory
// holds it from the directory's making and passes it to the runner it starts (processlock.Lock.Pass), which keeps it
// while it runs (runLanesDue, processlock.TakePassed).
const runnerLock = landing.LanesRunnerLock

// reapRunners removes the runners' directories pattern names whose lock no process holds, which taking it proves: those
// of runners that ended, and of starts that failed. A directory whose lock is held stays, the running runner's and one
// a start is making alike, and so does one holding no lock, which a runner built before runners held their
// directories may run from still. A runner had removed every runner's directory, its own among them, and the git
// rev-parse that began its successor's build failed, processcontrol finding its own program gone
// (retest-progress/affected). Why a directory that holds no runner could not be removed is the error.
func reapRunners(pattern string) error {
	built, err := filepath.Glob(pattern)
	if err != nil {
		return err
	}
	var failed error
	for _, directory := range built {
		lock := filepath.Join(directory, runnerLock)
		if _, err := os.Lstat(lock); errors.Is(err, fs.ErrNotExist) {
			continue
		} else if err != nil {
			failed = errors.Join(failed, err)
			continue
		}
		held, err := processlock.Acquire(lock, clioptions.PrivateFileMode)
		if errors.Is(err, processlock.ErrBusy) {
			continue
		} else if err != nil {
			failed = errors.Join(failed, err)
			continue
		}
		failed = errors.Join(failed, os.RemoveAll(directory), held.Close())
	}
	return failed
}

// runLanesDue runs the cycle's lanes with run at the commit due (lanesDue), in the lanes checkout moved there, once. A
// commit named due while it ran is run by the runner next starts, built from the trunk (startLanesRunner), once this
// one lets the lanes go: a runner that ran each later commit itself supervised every run with its own build, and the
// one built at f46760944 ended the runs at d0eaf0f9a and 9b40546f8 on 2026-11-20 at the bound verdict-steady had
// replaced (lanes-runner-current). Where another runner holds the lanes it runs nothing: that runner starts the next
// once its run ends. A run that fails is said, and the next commit due still runs. The checkout is moved under ctx, the
// run's (SQA-736).
func runLanesDue(ctx context.Context, trunk processlock.Trunk, output io.Writer, run func(checkout string) error, next func() error) error {
	// The runner keeps the lock on its own directory its start passed it, so no start removes the program it runs, and
	// the tests it starts inherit no hold on it (runnerLock).
	if err := processlock.TakePassed(); err != nil {
		return err
	}
	// A pause recorded since the runner was started holds it too.
	if err := unpaused(ctx, trunk); err != nil {
		return fmt.Errorf("loop: the re-test does not begin and its commit stays due: %w", err)
	}
	checkout := processlock.Lanes.Path(trunk)
	locked, err := processlock.LanesLock.Place(trunk)
	if err != nil {
		return err
	}
	lock, err := processlock.Acquire(locked, clioptions.PrivateFileMode)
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
	due, completed, err := lanesRecords(trunk)
	var needed bool
	if err == nil {
		needed, err = due.NeedsRun(ctx, trunk, landing.LanesRun(completed))
	}
	if needed {
		// The commit is marked completed only after its run reaches a verdict (pass or fail), so both a failed setup
		// (SQA-496) and a runner killed mid-run (SQA-551) leave it due for the next runner.
		err = runLanesAt(ctx, trunk, checkout, due, lanesRunnerBuild(), output, run)
	}
	lockClosed = true
	if err = errors.Join(err, lock.Close()); err != nil {
		return err
	}
	return laterDue(ctx, trunk, output, due.Commit, next)
}

// lanesHow is how a run of the lanes that returned runErr ended (lanesRun.How): passed, yielded, ended by a signal
// before its verdict (processcontrol.SignalError), or not passed with what failed.
func lanesHow(runErr error) string {
	var signalled processcontrol.SignalError
	switch {
	case runErr == nil:
		return landing.RetestPassed
	case errors.As(runErr, &signalled):
		return landing.RetestWithoutVerdict + ": " + signalled.Signal.String()
	case errors.Is(runErr, processcontrol.ErrIncompleteRun):
		return landing.RetestYielded + runErr.Error()
	}
	return landing.RetestFailed + runErr.Error()
}

// laterDue hands a newer commit to the next runner only if the finished
// sweep leaves work for it. A yielded run still needs its successor.
// Nothing is due where no landing named one, and nothing starts under a pause
// (unpaused) or once ctx, the run's, has ended: the commit stays due until the re-test is asked for (SQA-801: the runner SIGTERM stopped at 11:48:32
// on 2026-12-12 began building the next under its ended context, and said only that the build failed).
func laterDue(ctx context.Context, trunk processlock.Trunk, output io.Writer, checked string, next func() error) error {
	if ended := context.Cause(ctx); ended != nil {
		fmt.Fprintf(output, "loop: no later run starts, as this one was stopped: %v\n", ended)
		return nil
	}
	switch due, began, err := lanesRecords(trunk); {
	case errors.Is(err, fs.ErrNotExist):
		return nil
	case err != nil || due.Commit == began.Commit || began.passed() && due.Commit == checked:
		return err
	case began.passed():
		if needed, err := due.NeedsRun(ctx, trunk, landing.LanesRun(began)); err != nil || !needed {
			return err
		}
	}
	if err := unpaused(ctx, trunk); err != nil {
		fmt.Fprintf(output, "loop: the later commit stays due: %v\n", err)
		return nil
	}
	fmt.Fprintln(output, "loop: a later commit is due; the runner built from the trunk runs it")
	return next()
}

// reviveLanes starts the runner (start) the re-test is asked for by, where one is owed (landing.LanesStalled): a commit
// is due, no runner runs or is being started, and nothing holds the lanes. It is the one way a re-test starts, after a
// landing as after a runner the machine's stop or a kill ended (SQA-926), and a pause refuses it. Where the re-test is
// caught up, runs or waits on a holder, nothing starts and nothing is said.
func reviveLanes(ctx context.Context, trunk processlock.Trunk, output io.Writer, start func() error) error {
	commit, err := landing.LanesStalled(ctx, trunk)
	if err != nil || commit == "" {
		return err
	}
	if err := unpaused(ctx, trunk); err != nil {
		return fmt.Errorf("loop: the re-test stays due at %.12s: %w", commit, err)
	}
	fmt.Fprintf(output, "loop: the re-test due at %.12s starts, said in %s\n", commit, processlock.LanesLog.Path(trunk))
	return start()
}

// holdingTheLanes runs work, a measurement's phases, holding the lanes lock a close's runner holds (runLanesDue), waited
// for where a runner holds it, taken before the card's turn the phases take so no runner holding it waits for the card
// beneath: one run at a time runs the lanes (lanes-record/one-runner). A landing during work names its commit due, and the
// lanes let go start no re-test of it: that waits to be asked for (reviveLanes). The closing run of 2026-11-25 held no lock: it waited 130 times for the card a runner
// held beside it, its own lane tests 1 h 48 min of 4 h 50 min. The wait is the run's (ctx): a signal that ends the run
// ends the wait, and work never starts; under no context, a SIGTERM to a measurement waiting on a re-test was swallowed
// and the measurement began once the lock freed (SQA-736).
func holdingTheLanes(ctx context.Context, trunk processlock.Trunk, output io.Writer, work func() error) error {
	locked, err := processlock.LanesLock.Place(trunk)
	if err != nil {
		return err
	}
	lock, err := processlock.Acquire(locked, clioptions.PrivateFileMode)
	if errors.Is(err, processlock.ErrBusy) {
		// A wait for the re-test says whose it is, as it starts: the Linux baseline's run of 2026-12-09 sat behind the
		// re-test of c7d16c843 with its log empty.
		holder := "a run of the lanes"
		switch run, found, readErr := lastLanesRun(trunk); {
		case readErr != nil:
			holder += ", whose record cannot be read (" + readErr.Error() + ")"
		case found && run.running():
			holder = "the " + run.said(time.Now())
		}
		fmt.Fprintf(output, "loop: the measurement waits for %s, which holds the lanes, to finish\n", holder)
		lock, err = processlock.AcquireContext(ctx, locked, clioptions.PrivateFileMode)
	}
	if err != nil {
		return err
	}
	// A lock granted as the signal came is let go unused: the run has ended.
	if ended := context.Cause(ctx); ended != nil {
		return errors.Join(ended, lock.Close())
	}
	return errors.Join(work(), lock.Close())
}

// lanesRecords reads the commit due and the run that last completed one (lanesRun.completed), none where the last run
// reached no verdict: a runner started as another let the lock go, after it ran the commit due, does not run it again
// once its run completed. Whether the trunk is red is the tests' records' to say (landing.FailingTests), not the run's.
func lanesRecords(trunk processlock.Trunk) (due lanesDue, completed lanesRun, err error) {
	err = jsonfile.Decode(processlock.LanesDue.Path(trunk), &due)
	var last lanesRun
	if runErr := jsonfile.Decode(processlock.LanesRun.Path(trunk), &last); !errors.Is(runErr, fs.ErrNotExist) {
		err = errors.Join(err, runErr)
	}
	if last.completed() {
		completed = last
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

// runLanesAt moves checkout to the commit due (moveTree) and runs the lanes there with run, saying when they began,
// under the runner's build (lanesRunnerBuild), and how they ended, which the run record keeps (processlock.LanesRun): passed, not
// passed with what failed, or yielded to a later commit, which leaves the commit due (SQA-551); only a checkout that
// cannot be moved or a run record that cannot be written fails it. Each test it ran is kept as it ended (lanes-record).
func runLanesAt(ctx context.Context, trunk processlock.Trunk, checkout string, due lanesDue, runner string, output io.Writer, run func(checkout string) error) error {
	// Yield before preparing a checkout too. Validate shares the machine
	// separately for planning and each test so an exclusive waiter gets a turn.
	if err := quietmachine.Run(ctx, "the lanes checkout", output, func() error {
		return moveTree(ctx, trunk.Checkout(), checkout, due.Commit)
	}); err != nil {
		return err
	}
	began := time.Now()
	sayLastLanesRun(trunk, output)
	end, err := beginLanesRun(trunk, due.Commit, runner, began)
	if err != nil {
		return err
	}
	fmt.Fprintln(output, landing.RetestBeganLine(began, due.Commit, runner))
	how := lanesHow(run(checkout))
	fmt.Fprintln(output, landing.RetestEndedLine(time.Now(), due.Commit, how, time.Since(began)))
	return end(how)
}

// howSaid is how a run of the lanes ended as the lanes log and status say it, the first line of what its record keeps
// (lanesRun.How): how it ended and what validate ended on, naming the failed tests (runValidate). What follows in the
// record, the last of what validate printed, the log holds already above this line, where the runner's line had
// printed it again whole, 4,000 bytes a red re-test (SQA-747).
func howSaid(how string) string {
	said, _, _ := strings.Cut(how, "\n")
	return said
}

// moveTree checks a worktree of root's repository out at commit under ctx, adding it on first use and discarding what
// its last use wrote there.
func moveTree(ctx context.Context, root, checkout, commit string) error {
	if _, err := os.Lstat(filepath.Join(checkout, ".git")); errors.Is(err, os.ErrNotExist) {
		return gitWrite(ctx, root, "worktree", "add", "--quiet", "--detach", checkout, commit)
	}
	return errors.Join(gitWrite(ctx, checkout, "checkout", "--quiet", "--detach", "--force", commit), gitWrite(ctx, checkout, "clean", "--quiet", "-d", "--force"))
}
