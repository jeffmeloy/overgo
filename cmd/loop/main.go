// Command loop lands rows and runs what landings leave due: -land lands one row through the gate and confirms it
// from git, -lanes-due runs the re-test a landing names due, -improve runs one measurement cycle, -status reads the
// state of the work, and -session-prompt prints what a scheduled session follows. The small-model loop's driver,
// which ran a worker over the plan, was retired on 2026-12-07 (delete-dead-code/retire-the-driver).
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
//
//	go run ./cmd/loop -closeout
//
// is a campaign's close-out check: the listing without sizes, which fails
// while a finished entry remains on a line whose action is delete.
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
	"path/filepath"
	"strings"

	"overgo/internal/dataroot"
	"overgo/internal/gitauthority"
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
	flags := flag.NewFlagSet("loop", flag.ContinueOnError)
	configPath := flags.String("config", "", "machine-local loop configuration (default .overgo-runtime/loop.json)")
	resourceLanesSpec := flags.String("compare-resource-fitness", "", "replay one resource no-regression proof from this lanes spec")
	resourceRunsSpec := flags.String("compare-resource-runs", "", "judge a baseline and a candidate run's committed resource observations through the resource no-regression owner from this spec ({name, baseline_run, repeat_runs, candidate_run, required_metrics}; repeat_runs are identical-protocol repeats of the baseline that set the measured noise envelope)")
	moeCoverageSpec := flags.String("moe-coverage", "", "run one indexed MoE router observation read from this spec")
	publishTaskSpec := flags.String("publish-task", "", "publish one agent task contract from this spec")
	publishDelegationSpec := flags.String("publish-delegation", "", "publish one delegated agent invocation from this spec")
	efficiencyTraceSpecPath := flags.String("publish-efficiency-trace", "", "publish one measured interaction-work trace from this spec")
	landReference := flags.String("land", "", "land one row through the small gate over the dirty tree and confirm the landing from git: -land <item>/<step>; the landing writes the commit message")
	landMessage := flags.String("message-file", "", "with -land: optional words of the lead the landing's message opens with, from a file; - reads them from standard input")
	runTests := flags.Bool("run-tests", false, "run named packages or tests in the landing's own environment without stopping at the first failure and record every result into test_passes.json")
	runTestsPackages := flags.String("packages", "", "with -run-tests: comma-separated package patterns (default ./...)")
	runTestsTags := flags.String("tags", "", "with -run-tests: Go build tags such as modeltest,integration or cudatest")
	runTestsFilter := flags.String("test-run", "", "with -run-tests: Go -run test filter regex")
	runTestsCard := flags.Bool("card", false, "with -run-tests: run with OVERGO_CUDA_TEST=1 on the GPU card")
	publishScorecard := flags.Bool("publish-scorecard", false, "publish the scorecard of what the store holds at HEAD and file its gaps as rows, as a measurement run's publication does; cmd/validate publishes only for the loop")
	improveOnce := flags.Bool("improve", false, "run one improvement cycle now if one is due (HandStartDue says why when none is), for a dispatched measurement row once lanes are green: measure the scorecard, judge each cell against what its earlier readings held, and file the declines and the other gaps as rows")
	statusView := flags.Bool("status", false, "read the state of the work in this checkout, the dispatched step, the last commit, the decisions waiting for an answer and the week's pace, keep it in the process state as status.json and print it; runs nothing")
	sessionPrompt := flags.Bool("session-prompt", false, "print the instructions a session the Claude app's scheduled task starts follows, with the environment its commands run in from loop.json; runs nothing")
	initialize := flags.Bool("init", false, "set this checkout up: in a clone of the repository, switch the commit hook on and refuse, naming everything to give, where git holds no name and email or no data folder holds a store that opens; then write the driver's machine configuration, loop.json and its worker's prompt, into the checkout's process state from the defaults the repository holds, leaving both where they stand")
	pushCommit := flags.String("push", "", "the owner's command: push the named commit to origin's main, fast-forward only; refused from a worker's environment and without -confirm-push")
	confirmPush := flags.Bool("confirm-push", false, "with -push: say the push is wanted")
	leftovers := flags.Bool("leftovers", false, "list every place files accumulate (helper copies, worktrees, branches, stashes, experiment outputs, temporary folders, bin, tmp, store backups), one line an entry with its bytes and the rule that decided it, and every directory no line of the table names; writes the same listing to the trunk checkout's process state and removes nothing")
	deletePlace := flags.String("delete", "", "with -leftovers: list the finished entries of one place whose finished entries are deleted (helper-copy, branch, experiment, session-scratch, temporary-build, build-cache, tmp), each with its bytes and its rule, and print a token; removes nothing without -confirm. A confirmed commit clears the same places with no token")
	withdrawRun := flags.String("withdraw", "", "with -leftovers: list the locations the store registers for the checkpoints in one run's output directory, which lies in the experiments folder and is named itself by a committed record, and print a token; withdraws nothing without -confirm, never a location of a model no checkpoint of the run produced, and nothing when a served model or such a model would be left a component with no location")
	endSession := flags.String("end-session", "", "with -leftovers: record that the session of this id has ended, as the session-end hook does, for a session that ended before the hook was there; its scratch folder may then be finished, and nothing is removed")
	confirmToken := flags.String("confirm", "", "with -leftovers -delete or -withdraw: the token the listing printed; removes or withdraws exactly the entries that listing showed, a line each, appended to a receipt in the trunk checkout's process state, and is refused when the listing is no longer the same")
	closeout := flags.Bool("closeout", false, "the campaign's close-out check: list every place files accumulate, without sizes, write the listing to the trunk checkout's process state, and fail while an entry of a line whose action is delete is finished; removes nothing, and takes no -delete and no -withdraw")
	lanesDueRun := flags.Bool("lanes-due", false, "run the cycle's lanes at the newest commit that closed a row, which its landing names and starts this run for, in the lanes checkout under the trunk's process state, and again at the newest commit that closed one while they ran, until none is newer; runs nothing where another run holds the lanes")
	if err := flags.Parse(args); err != nil {
		return err
	}
	// No flag reads an argument that stands alone. Rows given to -land with spaces between them were
	// read as the first row and the rest dropped unsaid, so a commit of three rows made one (2026-11-28).
	if flags.NArg() != 0 {
		return fmt.Errorf("loop: %q is read by no flag: a flag takes one value, and -land takes its rows joined by commas", flags.Args())
	}
	// A close-out is never a removal: with -closeout a place or a run's directory is refused as it is without -leftovers.
	if err := removalFlags(*leftovers && !*closeout, *deletePlace, *withdrawRun, *confirmToken); err != nil {
		return err
	}
	if *runTests {
		return runTestsCommand(loopWorktree, *runTestsCard, *runTestsTags, *runTestsFilter, *runTestsPackages, os.Stdout, os.Stderr)
	}
	if *landReference != "" {
		sweepGateTemp(os.Stdout)
		return landCommand(*landReference, *landMessage, os.Stdin, os.Stdout)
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
	if *leftovers || *closeout {
		return leftoversFor(*deletePlace, *withdrawRun, *confirmToken, *closeout, os.Stdout)
	}
	if *initialize {
		if *configPath == "" {
			*configPath, _ = processlock.StateFile(".", processcontrol.LoopConfigFile, processcontrol.LegacyLoopConfigFile)
		}
		return writeDefaultConfig(*configPath, os.Stdout)
	}
	if *lanesDueRun {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		sweepGateTemp(os.Stdout)
		return runLanesDue(loopWorktree, os.Stdout, func(checkout string) error {
			// The run yields between packages to a newer commit due (lanes-first/yield).
			due, err := filepath.Abs(filepath.Join(loopWorktree, processlock.StateDirectory, lanesDueFile))
			if err != nil {
				return err
			}
			// The run is work no one waits on: it and each process it starts take no new turn while a commit attempt
			// exists (turn-priority).
			return validateTo(context.Background(), os.Stdout, checkout, roots.Store, []string{plan.LanesDueEnvironment + "=" + due,
				processcontrol.BackgroundEnvironment + "=" + landing.AttemptTurnsOf(loopWorktree)}, "-run", "-lanes", "-reached")
		}, startLanesRunner)
	}
	if *pushCommit != "" {
		commit, err := pushNamed(loopWorktree, *pushCommit, pushRemote, *confirmPush, os.Getenv(plan.AutomationWorkerEnvironment) != "")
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
		head, err := gitauthority.Query(context.Background(), loopWorktree, "rev-parse", "HEAD")
		if err != nil {
			return err
		}
		world := improvementFor(roots.Store)
		return publishThenFile(strings.TrimSpace(string(head)), func(environment []string) error {
			return validateTo(context.Background(), os.Stdout, loopWorktree, roots.Store, environment, "-scorecard", "-publish")
		}, world.file)
	}
	if *improveOnce {
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		// A cycle started by hand is due by the trigger's terms, never for a fix its own check judges (HandStartDue),
		// and lands the dispatched measurement row once the cycle publishes (SQA-632).
		world := improvementFor(roots.Store)
		return runImproveOnce(&world, dispatched, func(reference string) error {
			return landCommand(reference, "", strings.NewReader(""), os.Stdout)
		}, os.Stdout)
	}
	for _, door := range []struct {
		spec string
		run  func(string, string, io.Writer) error
	}{
		{*resourceLanesSpec, compareResourceLanes},
		{*resourceRunsSpec, compareResourceRuns},
		{*moeCoverageSpec, queryMoECoverage},
		{*publishTaskSpec, publishTaskContract},
		{*publishDelegationSpec, publishDelegation},
		{*efficiencyTraceSpecPath, publishEfficiencyTrace},
	} {
		if door.spec == "" {
			continue
		}
		roots, err := dataroot.Resolve()
		if err != nil {
			return err
		}
		return door.run(roots.Store, door.spec, os.Stdout)
	}
	if *configPath == "" {
		// A state directory that cannot be made leaves no path; reading it fails.
		*configPath, _ = processlock.StateFile(".", processcontrol.LoopConfigFile, processcontrol.LegacyLoopConfigFile)
	}
	switch {
	case *sessionPrompt:
		return writeSessionPrompt(*configPath, os.Stdout)
	case *statusView:
		return writeStatus(loopWorktree, os.Stdout)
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
func dispatched() (plan.Dispatch, error) {
	out, err := planCommand("-prompt", "-json")
	if err != nil {
		return plan.Dispatch{}, err
	}
	var dispatch plan.Dispatch
	if err := json.Unmarshal([]byte(strings.TrimSpace(out)), &dispatch); err != nil {
		return plan.Dispatch{}, fmt.Errorf("unparseable dispatch %q: %w", strings.TrimSpace(out), err)
	}
	return dispatch, nil
}

func planCommand(verbs ...string) (string, error) {
	out, err := runTool(append([]string{"go", "run", "./cmd/plan"}, verbs...)...)
	if err != nil {
		return "", fmt.Errorf("plan %s: %w: %s", strings.Join(verbs, " "), err, tailOf(out, 500))
	}
	return string(out), nil
}

// runTool supervises one repository tool invocation and returns its
// combined output.
func runTool(arguments ...string) (string, error) {
	var combined bytes.Buffer
	err := runToolEnv(loopEnvironment(), nil, &combined, &combined, arguments...)
	return combined.String(), err
}

// runToolEnv supervises one tool under the caller's environment and streams.
func runToolEnv(environment []string, input io.Reader, stdout, stderr io.Writer, arguments ...string) error {
	return runToolEnvContext(context.Background(), environment, input, stdout, stderr, arguments...)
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

// runTestsCommand runs named packages or tests in the landing's own environment
// without stopping at the first failure and writes the JSON report to output.
func runTestsCommand(root string, card bool, tags, filter, packagesArg string, output, progress io.Writer) error {
	var packages []string
	for part := range strings.SplitSeq(packagesArg, ",") {
		if trimmed := strings.TrimSpace(part); trimmed != "" {
			packages = append(packages, trimmed)
		}
	}
	report, runErr := landing.RunLikeLanding(context.Background(), landing.RunLikeOptions{
		Repo:     root,
		Packages: packages,
		Tags:     tags,
		Run:      filter,
		Card:     card,
		Log:      progress,
	})
	encodeErr := json.NewEncoder(output).Encode(report)
	return errors.Join(runErr, encodeErr)
}

// runToolEnvContext supervises one tool under ctx, the caller's environment,
// and streams.
func runToolEnvContext(ctx context.Context, environment []string, input io.Reader, stdout, stderr io.Writer, arguments ...string) error {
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
