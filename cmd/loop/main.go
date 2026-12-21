// Command loop lands rows and runs what landings leave due: -land lands one row through the gate and confirms it
// from git, -lanes-due runs the re-test a landing names due, -improve runs one measurement cycle, -status reads the
// state of the work, and -session-prompt prints what a scheduled session follows. The small-model loop's driver,
// which ran a worker over the plan, was retired on 2026-12-07 (delete-dead-code/retire-the-driver).
//
//	go run ./cmd/loop -land <item>/<step> -from <clone directory>:<branch>
//
// lands the change a delegate's clone holds on that branch in one commit, its step's files widened by what it writes
// beyond them, and leaves this checkout's own edits as they are.
//
//	go run ./cmd/loop -leftovers
//
// lists every place files accumulate and removes nothing.
//
//	go run ./cmd/loop -leftovers -delete <place> [-confirm <token>]
//
// lists the finished entries of one place with a token, and removes them when
// it is given that token back.
//
//	go run ./cmd/loop -leftovers -withdraw <directory> [-confirm <token>]
//
// lists the locations the store registers for the checkpoints of one run with
// a token, and withdraws them, and no file, when it is given that token back.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
	"overgo/internal/guard"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
)

// pushRemote is the remote -push publishes the named commit to.
const pushRemote = "origin"

type config struct {
	// Name is the lane's worker identity a session of the Claude app's scheduled task works as (-session-prompt).
	Name string `json:"name"`
	// Environment is what every command of such a session runs with, and what a landing's tools run with: the data
	// roots and the role among it, since a scheduled task sets none.
	Environment map[string]string `json:"environment,omitempty"`
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "loop:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	// One signal context ends every mode's work as SIGTERM or an interrupt asks, each supervised child that keeps what
	// it ran asked to end and waited for (a run a signal ended asks its children to end, processcontrol.SignalContext), where the loop had died and its children been
	// killed with it, unflushed (SQA-723, SQA-728).
	signalled, stop := processcontrol.SignalContext(context.Background())
	defer stop()
	flags := flag.NewFlagSet("loop", flag.ContinueOnError)
	prepare := flags.Bool("prepare-hooks", false, "build the committed guard, session hooks and status command together under a shared machine hold")
	configPath := flags.String("config", "", "machine-local loop configuration (default .overgo-runtime/loop.json)")
	resourceLanesSpec := flags.String("compare-resource-fitness", "", "replay one resource no-regression proof from this lanes spec")
	resourceRunsSpec := flags.String("compare-resource-runs", "", "judge a baseline and a candidate run's committed resource observations through the resource no-regression owner from this spec ({name, baseline_run, repeat_runs, candidate_run, required_metrics}; repeat_runs are identical-protocol repeats of the baseline that set the measured noise envelope)")
	moeCoverageSpec := flags.String("moe-coverage", "", "run one indexed MoE router observation read from this spec")
	publishTaskSpec := flags.String("publish-task", "", "publish one agent task contract from this spec")
	publishDelegationSpec := flags.String("publish-delegation", "", "publish one delegated agent invocation from this spec")
	landReference := flags.String("land", "", "land one row through the small gate over the dirty tree and confirm the landing from git: -land <item>/<step>; the landing writes the commit message")
	landFrom := flags.String("from", "", "with -land: land the change a ref holds in place of this checkout's, its step's files widened by what it writes beyond them in the same commit: a branch or commit of this repository, a ref fetched into refs/landing/, or <clone directory>[:<branch>] fetched from a delegate's clone; this checkout's own edits stay as they are")
	landMessage := flags.String("message-file", "", "with -land: optional words of the lead the landing's message opens with, from a file; - reads them from standard input")
	runTests := flags.Bool("run-tests", false, "run named packages or tests in the landing's own environment without stopping at the first failure and record every result into test_passes.json")
	runTestsPackages := flags.String("packages", "", "with -run-tests: comma-separated package patterns (default ./...)")
	runTestsSelection := flags.String("run", "", "with -run-tests: go test's -run pattern selecting the tests of the packages to run (default all); a selection that runs no test is an error")
	runTestsTags := flags.String("tags", "", "with -run-tests: Go build tags such as modeltest,integration or cudatest")
	wanMode := flags.String("wan-clock", "", "with -run-tests -card: start a resumable systemd user batch of wall, launches, allocations, profile or paired clocks. -run selects variant/precision pairs. Paired compares both eight-bit schedules and records full precision RGB")
	wanBase := flags.String("wan-base", "", "with -wan-clock paired: take only the control attention entry from this full commit. Other modes consult its recorded launches for an isolated kernel change")
	wanCommit := flags.String("wan-commit", "", "with -wan-clock: run in the foreground on this exact clean commit (used by the user service)")
	runTestsCard := flags.Bool("card", false, "with -run-tests: the run uses the GPU card: queue for the card's turn as the cycle's card lanes do, then start go test with OVERGO_CUDA_TEST=1 holding it, so its tests ride the turn and time execution alone; an interrupt while queued starts nothing")
	publishScorecard := flags.Bool("publish-scorecard", false, "publish the scorecard of what the store holds at HEAD and file its gaps as rows, as a measurement run's publication does; cmd/validate publishes only for the loop")
	improveOnce := flags.Bool("improve", false, "run one improvement cycle now if one is due (HandStartDue says why when none is), for a dispatched measurement row once lanes are green: measure the scorecard, judge each cell against what its earlier readings held, and file the declines and the other gaps as rows")
	measureBaseline := flags.String("measure-baseline", "", "measure only open regression and workflow comparisons at an earlier trunk commit. Run other cells at HEAD")
	baselineKeys := flags.String("baseline-keys", "", "with -measure-baseline: explicitly select comma-separated scorecard comparison keys")
	statusView := flags.Bool("status", false, "read the state of the work in this checkout, the dispatched step, the last commit, the decisions waiting for an answer and the week's pace, keep it in the process state as status.json and print it; runs nothing")
	sessionPrompt := flags.Bool("session-prompt", false, "print the instructions a session the Claude app's scheduled task starts follows, with the environment its commands run in from loop.json; runs nothing")
	initialize := flags.Bool("init", false, "set this checkout up: in a clone of the repository, switch the commit hook on and refuse, naming everything to give, where git holds no name and email or no data folder holds a store that opens; then write the driver's machine configuration, loop.json and its worker's prompt, into the trunk checkout's process state from the defaults the repository holds, leaving both where they stand")
	pushCommit := flags.String("push", "", "the owner's command: push the named commit to origin's main, fast-forward only; refused from a worker's environment and without -confirm-push")
	confirmPush := flags.Bool("confirm-push", false, "with -push: say the push is wanted")
	leftovers := flags.Bool("leftovers", false, "list every place files accumulate (helper copies, worktrees, branches, stashes, experiment outputs, temporary folders, bin, tmp, store backups), one line an entry with its bytes and the rule that decided it, and every directory no line of the table names; writes the same listing to the trunk checkout's process state and removes nothing")
	deletePlace := flags.String("delete", "", "with -leftovers: list the finished entries of one place whose finished entries are deleted (helper-copy, branch, experiment, session-scratch, temporary-build, tmp), each with its bytes and its rule, and print a token; removes nothing without -confirm. A confirmed commit clears the same places with no token")
	withdrawRun := flags.String("withdraw", "", "with -leftovers: list the locations the store registers for the checkpoints in one run's output directory, which lies in the experiments folder and is named itself by a committed record, and print a token; withdraws nothing without -confirm, never a location of a model no checkpoint of the run produced, and nothing when a served model or such a model would be left a component with no location")
	endSession := flags.String("end-session", "", "with -leftovers: record that the session of this id has ended, as the session-end hook does, for a session that ended before the hook was there; its scratch folder may then be finished, and nothing is removed")
	confirmToken := flags.String("confirm", "", "with -leftovers -delete or -withdraw: the token the listing printed; removes or withdraws exactly the entries that listing showed, a line each, appended to a receipt in the trunk checkout's process state, and is refused when the listing is no longer the same")
	lanesDueRun := flags.Bool("lanes-due", false, "run the cycle's lanes at the newest commit that landed code, which its landing names due, in the lanes checkout under the trunk's process state, and again at the newest that landed while they ran, until none is newer; runs nothing where another run holds the lanes or a stop is recorded (-lanes-revive starts it)")
	lanesRevive := flags.Bool("lanes-revive", false, "ask for the re-test: start its runner where a commit is due, no runner runs or is being started and nothing holds the lanes; nothing where the re-test is caught up or runs, and refused under a recorded stop. Nothing else starts one, not a landing, a session, a prompt or -run-tests")
	checkCampaign := flags.Bool("check-campaign", false, "the verdict of a campaign's close against the closing baseline the plan names (closing_baseline): report the campaign's history from the plan's baseline commit, never refusing for it, and certify current behaviour apart: the restoration controls of both timings, the plan's paired protocols and obligations, the newest record's observations, and, without -preflight, the publication against the baseline, the lanes at the measured commit and the zero targets since the measurement run; reads and writes nothing, and grants no cycle credit")
	campaignPreflight := flags.Bool("preflight", false, "with -check-campaign: check before a cycle that its criteria can be met, requiring no publication, no lanes and no measurement run of it")
	trainReference := flags.String("train-attempt", "", "start the one approved run at a declared training target, or say how its attempt stands where one was started: -train-attempt <item>/<step> -model <the model's directory> -out <a new directory, by its whole path>; the row's check reads the target's gap and its words hold the target's run; the start is recorded in the store before the run is launched, a second start is refused, and nothing is retried, activated or published")
	trainModel := flags.String("model", "", "with -train-attempt: the directory of the model to train")
	trainOut := flags.String("out", "", "with -train-attempt: the new directory the run writes, by its whole path")
	campaignRoot := flags.String("root", loopWorktree, "with -check-campaign: the checkout whose plan, trunk records and tools the verdict reads")
	if err := flags.Parse(args); err != nil {
		return err
	}
	// No flag reads an argument that stands alone. Rows given to -land with spaces between them were
	// read as the first row and the rest dropped unsaid, so a commit of three rows made one (2026-11-28).
	if flags.NArg() != 0 {
		return fmt.Errorf("loop: %q is read by no flag: a flag takes one value, and -land takes its rows joined by commas", flags.Args())
	}
	if err := removalFlags(*leftovers, *deletePlace, *withdrawRun, *confirmToken); err != nil {
		return err
	}
	if *wanMode != "" || *wanCommit != "" || *wanBase != "" {
		if !*runTests || !*runTestsCard || *runTestsTags != "" || *runTestsPackages != "" {
			return errors.New("use -run-tests -card -wan-clock <mode> without -tags or -packages")
		}
		return wanCommand(signalled, *wanMode, *runTestsSelection, *wanCommit, *wanBase)
	}
	if *checkCampaign {
		var binaries gosource.Binaries
		err := campaignVerdict(signalled, os.Stdout, *campaignRoot, *campaignPreflight, builtTool(&binaries))
		return errors.Join(err, binaries.Remove())
	}
	if *campaignPreflight || *campaignRoot != loopWorktree {
		return errors.New("usage: loop -check-campaign [-preflight] [-root <checkout>]: -preflight and -root go with -check-campaign")
	}
	// The trunk's checkout keeps the loop's configuration, the lanes' records and their runner, resolved once whichever
	// worktree the loop runs in (SQA-792).
	trunk, err := processlock.TrunkOf(signalled, loopWorktree)
	if err != nil {
		return err
	}
	if *prepare {
		return prepareHooks(signalled, trunk, true)
	}
	if *lanesRevive {
		return reviveLanes(signalled, trunk, os.Stderr, func() error { return startLanesRunner(signalled, trunk) })
	}
	if *runTests {
		return runTestsCommand(signalled, landing.RunLikeOptions{Repo: loopWorktree, Run: *runTestsSelection, Tags: *runTestsTags, Card: *runTestsCard,
			Log: os.Stderr}, *runTestsPackages, os.Stdout)
	}
	if *landFrom != "" && *landReference == "" {
		return errors.New("usage: loop -land <item>/<step> -from <ref, or clone directory[:branch]>: -from names the change a landing takes")
	}
	if *landReference != "" {
		sweepGateTemp(os.Stdout)
		return landCommand(signalled, trunk, *landReference, *landFrom, *landMessage, os.Stdin, os.Stdout)
	}
	if *endSession != "" {
		if !*leftovers {
			return errors.New("usage: loop -leftovers -end-session <session id>")
		}
		if err := guard.RecordSessionEnd(loopWorktree, *endSession); err != nil {
			return err
		}
		fmt.Printf("loop: the end of session %s is recorded; its scratch folder is finished once nothing in it is kept\n", *endSession)
		return nil
	}
	if *leftovers {
		return leftoversFor(signalled, trunk, *deletePlace, *withdrawRun, *confirmToken, os.Stdout)
	}
	if *initialize {
		if *configPath == "" {
			placed, err := processlock.LoopConfig.Place(trunk)
			if err != nil {
				return err
			}
			*configPath = placed
		}
		return writeDefaultConfig(signalled, *configPath, os.Stdout)
	}
	if *lanesDueRun {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		sweepGateTemp(os.Stdout)
		// The runner's starter named the gate's folder its temporary folder, so the runner holds it for its run (SQA-788).
		gateTemp, err := landing.HoldGateTemp(nil)
		if err != nil {
			return err
		}
		// A signal asks validate to end and waits while it keeps what it ran, and the run records that the signal ended
		// it (SQA-723).
		ran := runLanesDue(signalled, trunk, os.Stdout, func(checkout string) error {
			current, found, err := lastLanesRun(trunk)
			if err != nil {
				return err
			}
			if !found {
				return errors.New("loop: missing record for the running re-test")
			}
			if current.Pinned {
				fmt.Printf("loop: pinned sweep at %.12s, watching for runner changes\n", current.Commit)
			}
			// The run is work no one waits on: it and each process it starts take no new turn while a commit attempt
			// exists (turn-priority).
			env := append(current.watchEnvironment(trunk), processcontrol.BackgroundEnvironment+"="+landing.AttemptTurnsOf(loopWorktree))
			ran := validateTo(signalled, os.Stdout, checkout, roots.Store, env, "-run", "-lanes", "-reached")
			return errors.Join(ran, context.Cause(signalled))
		}, func() error { return startLanesRunner(signalled, trunk) })
		return errors.Join(ran, gateTemp.Release())
	}
	if *trainReference != "" {
		return trainAttemptCommand(signalled, trunk, *trainReference, *trainModel, *trainOut, os.Stdout)
	}
	if *trainModel != "" || *trainOut != "" {
		return errors.New("usage: loop -train-attempt <item>/<step> -model <directory> -out <new directory>: -model and -out go with -train-attempt")
	}
	if *pushCommit != "" {
		commit, err := pushNamed(signalled, loopWorktree, *pushCommit, pushRemote, *confirmPush, os.Getenv(plan.AutomationWorkerEnvironment) != "")
		if err == nil {
			fmt.Printf("loop: %s/main holds %s\n", pushRemote, commit)
		}
		return err
	}
	if *publishScorecard {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		head, err := gitauthority.Query(signalled, loopWorktree, "rev-parse", "HEAD")
		if err != nil {
			return err
		}
		world := improvementFor(signalled, trunk, roots.Store)
		return publishThenFile(strings.TrimSpace(string(head)), func(environment []string) error {
			return validateTo(signalled, os.Stdout, loopWorktree, roots.Store, environment, "-scorecard", "-publish")
		}, world.file)
	}
	if *measureBaseline != "" {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		world := improvementFor(signalled, trunk, roots.Store)
		var keys []string
		if *baselineKeys != "" {
			keys = strings.Split(*baselineKeys, ",")
		}
		world.run.validate.Source = loopWorktree
		return world.MeasureBaseline(*measureBaseline, func(ctx context.Context, checkout string, environment []string, arguments ...string) error {
			return validateTo(ctx, os.Stdout, checkout, roots.Store, environment, arguments...)
		}, keys...)
	}
	if *improveOnce {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		// A cycle started by hand is due by the trigger's terms, never for a fix its own check judges (HandStartDue),
		// and lands the dispatched measurement row once the cycle publishes (SQA-632).
		world := improvementFor(signalled, trunk, roots.Store)
		return runImproveOnce(&world, func() (plan.Dispatch, error) { return dispatched(signalled) }, func(reference string) error {
			return landCommand(signalled, trunk, reference, "", "", strings.NewReader(""), os.Stdout)
		}, os.Stdout)
	}
	evidence := func(spec string, run func(context.Context, string, string, io.Writer) error) error {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		return run(signalled, roots.Store, spec, os.Stdout)
	}
	switch {
	case *resourceLanesSpec != "":
		return evidence(*resourceLanesSpec, compareResourceLanes)
	case *resourceRunsSpec != "":
		return evidence(*resourceRunsSpec, compareResourceRuns)
	case *moeCoverageSpec != "":
		return evidence(*moeCoverageSpec, queryMoECoverage)
	case *publishTaskSpec != "":
		return evidence(*publishTaskSpec, publishTaskContract)
	case *publishDelegationSpec != "":
		return evidence(*publishDelegationSpec, publishDelegation)
	}
	if *configPath == "" {
		// A state directory that cannot be made leaves no path; reading it fails.
		*configPath, _ = processlock.LoopConfig.Place(trunk)
	}
	switch {
	case *sessionPrompt:
		return writeSessionPrompt(*configPath, os.Stdout)
	case *statusView:
		return writeStatus(signalled, loopWorktree, trunk, os.Stdout)
	}
	return errors.New("loop: name an operation, such as -land <item>/<step>, -lanes-due, -improve, -status or -leftovers; go run ./cmd/loop -h lists them")
}

// removalFlags refuses the flags of a removal where they do not belong: a
// place to delete from, or a run's directory to withdraw, goes with
// -leftovers, a token with one of the two, and the two never together, so a
// flag mistyped or left out never turns a removal into another command, or a
// listing into one.
func removalFlags(leftovers bool, place, directory, token string) error {
	if named := place + directory; named != "" && !leftovers || token != "" && named == "" || place != "" && directory != "" {
		return errors.New("usage: loop -leftovers (-delete <place> | -withdraw <directory>) [-confirm <token>]")
	}
	return nil
}

// dispatched is the plan's current row, as data: the prose line is never parsed back.
func dispatched(ctx context.Context) (plan.Dispatch, error) {
	out, err := planCommand(ctx, "-prompt", "-json")
	if err != nil {
		return plan.Dispatch{}, err
	}
	var dispatch plan.Dispatch
	if err := json.Unmarshal([]byte(strings.TrimSpace(out)), &dispatch); err != nil {
		return plan.Dispatch{}, fmt.Errorf("unparseable dispatch %q: %w", strings.TrimSpace(out), err)
	}
	return dispatch, nil
}

func planCommand(ctx context.Context, verbs ...string) (string, error) {
	out, err := runTool(ctx, append([]string{"go", "run", "./cmd/plan"}, verbs...)...)
	if err != nil {
		return "", fmt.Errorf("plan %s: %w: %s", strings.Join(verbs, " "), err, tailOf(out, 500))
	}
	return string(out), nil
}

// runTool supervises one repository tool invocation under ctx and returns its
// combined output.
func runTool(ctx context.Context, arguments ...string) (string, error) {
	var combined bytes.Buffer
	err := runToolEnv(ctx, loopEnvironment(), nil, &combined, &combined, arguments...)
	return combined.String(), err
}

// toolExit is a tool's nonzero exit status; the resource-busy status is
// processcontrol.ErrResourceBusy, so a caller tells contention from failure.
type toolExit int

// Error reads as the process status.
func (code toolExit) Error() string { return fmt.Sprintf("exit status %d", int(code)) }

// Is reports resource contention as processcontrol.ErrResourceBusy and an
// incomplete yielded run as processcontrol.ErrIncompleteRun.
func (code toolExit) Is(target error) bool {
	return target == processcontrol.ErrResourceBusy && int(code) == processcontrol.ResourceBusyExitCode ||
		target == processcontrol.ErrIncompleteRun && int(code) == processcontrol.IncompleteRunExitCode
}

func tailOf(value string, limit int) string {
	value = strings.TrimSpace(value)
	if len(value) <= limit {
		return value
	}
	return value[len(value)-limit:]
}

// Every tool and worker subprocess inherits unattended scope, including gates.
func loopEnvironment() []string {
	return append(os.Environ(), plan.AutomationModeEnvironment+"="+plan.ExecutionUnattended)
}

// The loop executes against its current registered checkout.
const loopWorktree = "."

// runTestsCommand runs named packages or tests, the comma-separated packagesArg as run's packages, in the landing's
// own environment without stopping at the first failure and writes the JSON report to output, how long the run queued
// for the card and how long it executed among it.
func runTestsCommand(ctx context.Context, run landing.RunLikeOptions, packagesArg string, output io.Writer) error {
	for part := range strings.SplitSeq(packagesArg, ",") {
		if trimmed := strings.TrimSpace(part); trimmed != "" {
			run.Packages = append(run.Packages, trimmed)
		}
	}
	report, runErr := landing.RunLikeLanding(ctx, run)
	encodeErr := json.NewEncoder(output).Encode(report)
	return errors.Join(runErr, encodeErr)
}

// runToolEnv supervises one tool under ctx, the caller's environment,
// and streams. A tool whose context ends is asked to end and waited for
// (a run a signal ended asks its children to end, processcontrol.SignalContext), so the gate and validate keep what they ran
// and leave no state behind them (SQA-728). Every tool runs under the run's context: one run under none outlived the
// signal that ended the run, and the run went on once it returned (SQA-736).
func runToolEnv(ctx context.Context, environment []string, input io.Reader, stdout, stderr io.Writer, arguments ...string) error {
	receipt, err := processcontrol.Run(ctx, processcontrol.Command{
		Path:   arguments[0],
		Env:    environment,
		Args:   arguments[1:],
		Stdin:  input,
		Stdout: stdout,
		Stderr: stderr,
	})
	if err == nil && receipt.ExitCode != 0 {
		err = toolExit(receipt.ExitCode)
	}
	return err
}
