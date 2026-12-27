package landing

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"io"
	"io/fs"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/cuda/driver"
	"overgo/internal/fsatomic"
	"overgo/internal/gitauthority"
	"overgo/internal/gomodule"
	"overgo/internal/pathidentity"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/testevidence"
	"overgo/internal/verifycmd"
)

// RunLikeOptions configures RunLikeLanding to execute named tests, packages,
// or all packages in the landing's own stable environment without stopping at
// the first failure and record every result into test_passes.json.
type RunLikeOptions struct {
	Repo     string
	Packages []string
	// Run is go test's -run pattern over Packages: the tests selected, all of them where it is empty.
	Run  string
	Tags string
	// Card says the run uses the card: it queues for the card's turn and starts go test only once it holds it.
	Card bool
	// Turn is the card's admission a run with Card queues through; its zero value is the one the cycle's lanes on the
	// card take (laneCardTurn).
	Turn CardTurn
	Log  io.Writer
	// WanClock runs a batch of the Wan benchmarks in the same environment and
	// turns as a recorded test. Benchmarks never publish a lane pass.
	WanClock func(ctx context.Context, repo string, environment []string) error
}

// CardTurn is how a run on the card queues for the card's turn: Take waits for it for purpose, saying on output whom it
// waits behind, and returns its release; Holders names the processes that hold it now. A process the holder starts
// rides its place and queues no more (processcontrol.TakeCard).
type CardTurn struct {
	Take    func(purpose string, output io.Writer) (release func() error, err error)
	Holders func() ([]string, error)
}

// RunLikeReport summarizes one RunLikeLanding invocation.
type RunLikeReport struct {
	Commit string   `json:"commit,omitzero"`
	Passed []string `json:"passed,omitempty"`
	Failed []string `json:"failed,omitempty"`
	// Unfinished names the selected tests that started and never ended, which nothing records.
	Unfinished []string `json:"unfinished,omitempty"`
	TempDir    string   `json:"temp_dir"`
	Recorded   int      `json:"recorded"`
	// Queued is how long the run waited for the card's turn before go test started, and Executed how long go test ran
	// from then: a test's own time and the run's deadline cover the queue no more. Queued is only reported here; a
	// result test_passes.json keeps holds no time of the queue.
	Queued   time.Duration `json:"queued_ns,omitzero"`
	Executed time.Duration `json:"executed_ns,omitzero"`
	// Unkept says why nothing ran was recorded, where nothing was.
	Unkept string `json:"unkept,omitzero"`
	// Output is the directory in the trunk's process state that keeps what each test of the run said, passing or not
	// and its subtests' included, as go test -json attributes it (TestOutputs).
	Output string `json:"output,omitzero"`
}

const playbackPackage = "./internal/server"

// PlaybackDeadline identifies the model tests that judge frames against
// Web Audio time. An unlisted package can run all three checks.
func PlaybackDeadline(pkg, test string) bool {
	return pkg == playbackPackage && (test == "" || strings.HasPrefix(test, "TestLocalAvatar"))
}

// A direct run holds one turn across its selection. Use the same top-level
// matching as the test runner, including when it selects only a subtest.
func (opts RunLikeOptions) timesPlayback() (bool, error) {
	if !slices.Contains(strings.Split(opts.Tags, ","), "modeltest") ||
		len(opts.Packages) != 0 && !namesPackage(gomodule.Declared(opts.Repo), opts.Packages, playbackPackage) {
		return false, nil
	}
	selects, err := runSelects(opts.Run)
	if err != nil {
		return false, err
	}
	built, err := testsBuilt(opts.Repo, playbackPackage, opts.Tags)
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("playback tests: %w", err)
	}
	for test := range built {
		if PlaybackDeadline(playbackPackage, test) {
			if _, selected := selects(test); selected {
				return true, nil
			}
		}
	}
	return false, nil
}

// RunLikeLanding runs go test over opts.Packages (defaulting to ./...), the tests opts.Run selects, in the landing's
// own stable environment (TMPDIR, PATH, driver identity, and OVERGO_CUDA_TEST=1 when opts.Card is true) without
// -failfast, recording every top-level pass and failure in test_passes.json, held to the data as its build tags say
// (plan.DataHeld) (tools-not-hands/run-like-a-landing). Where what ran is kept, a test a declared lane lists runs as
// its lane runs it, alone and covered (RunLaneTest), and keeps its lane, what it read and what it executed beside its
// result, as the lanes' runs keep theirs (laneSelection); the run's other tests run in one go test. A run on the card
// queues for the card's turn first and starts go test only once it holds it, so go test, the test binary and what it
// starts ride that turn and queue no more, and only execution is timed (device-checks/turn). A selection that runs no
// test, and a test that fails or never ends, is an error.
func RunLikeLanding(ctx context.Context, opts RunLikeOptions) (_ RunLikeReport, err error) {
	// Take the machine before the card. A child cannot upgrade a shared
	// parent, so a workflow recording has to start with the exclusive turn.
	log := cmp.Or[io.Writer](opts.Log, io.Discard)
	if opts.WanClock != nil && !opts.Card {
		return RunLikeReport{}, errors.New("the Wan clock requires the card")
	}
	playback, err := opts.timesPlayback()
	if err != nil {
		return RunLikeReport{}, err
	}
	if playback || opts.WanClock != nil || os.Getenv(quietmachine.WorkflowRecord) != "" {
		release, _, err := quietmachine.Exclusive(ctx, quietmachine.Current(), func() {
			fmt.Fprintln(log, "run-tests: waiting for the machine to measure timings")
		})
		if err != nil {
			return RunLikeReport{}, err
		}
		defer func() { err = errors.Join(err, release()) }()
		return runTestsHeld(ctx, opts, quietmachine.HeldExclusive)
	}
	var report RunLikeReport
	err = quietmachine.Run(ctx, "run-tests", log, func() error {
		var runErr error
		report, runErr = runTestsHeld(ctx, opts, quietmachine.HeldShared)
		return runErr
	})
	return report, err
}

// runTestsHeld queues for the card and passes the machine hold to the test binary.
func runTestsHeld(ctx context.Context, opts RunLikeOptions, held string) (_ RunLikeReport, err error) {
	repo, err := filepath.Abs(opts.Repo)
	if err != nil {
		return RunLikeReport{}, err
	}
	gateTemp, err := HoldGateTemp(nil)
	if err != nil {
		return RunLikeReport{}, err
	}
	defer func() { err = errors.Join(err, gateTemp.Release()) }()
	log := cmp.Or[io.Writer](opts.Log, io.Discard)
	packages := opts.Packages
	if len(packages) == 0 {
		packages = []string{"./..."}
	}
	var queued time.Duration
	if opts.Card {
		// The turn is taken before the environment is read: holding it names this process its holder to the processes
		// it starts (processcontrol.TakeTurn), so go test and its test binary ride the turn where they had queued for it
		// inside the binary, behind go test's -timeout clock (device-checks/turn).
		turn := opts.Turn
		if turn.Take == nil {
			turn = laneCardTurn(ctx)
		}
		release, waited, err := queueForCard(ctx, turn, runPurpose(packages, opts.Run), log)
		queued = waited
		if err != nil {
			return RunLikeReport{TempDir: gateTemp.Dir(), Queued: queued}, err
		}
		defer func() { err = errors.Join(err, release()) }()
		fmt.Fprintf(log, "run-tests: holds the card's turn after queueing %s\n", queued.Round(time.Millisecond))
	}
	env, err := stableTestEnvironment(gateTemp, nil)
	if err != nil {
		return RunLikeReport{TempDir: gateTemp.Dir(), Queued: queued}, err
	}
	tempDir := gateTemp.Dir()
	env = append(env,
		driver.IdentityEnvironment+"="+driver.LibraryIdentity(),
		quietmachine.HeldEnvironment+"="+held,
	)
	if opts.Card {
		env = append(env, cudaTestEnvironment)
	}
	if opts.WanClock != nil {
		start := time.Now()
		err := opts.WanClock(ctx, repo, env)
		return RunLikeReport{Queued: queued, Executed: time.Since(start), Unkept: "workflow timings are not test passes"}, err
	}
	// The data a run's results are held to is read as it starts, and none for a run built without the cycle's tags.
	reads, digest, err := plan.DataHeld(opts.Tags, plan.CurrentDataDigest)
	if err != nil {
		return RunLikeReport{}, err
	}

	// What ran is kept under HEAD only where HEAD is what ran: a checkout with uncommitted changes ran them, and its
	// results kept under HEAD would read as HEAD's, a reverted pass skipping a test that fails there and a reverted
	// failure turning a green trunk red (SQA-684). They are kept in the trunk's checkout, whose records every runner reads.
	commit, clean, err := gitauthority.CleanHead(ctx, repo)
	if err != nil {
		return RunLikeReport{}, err
	}
	trunk, err := processlock.TrunkOf(ctx, repo)
	if err != nil {
		return RunLikeReport{}, err
	}
	// A lane test the run selects runs as its lane runs it where what ran is kept, so its pass keeps what it executed: run
	// in the one go test, uncovered, TestModelJourneyFirstRun's pass at d24350236 had been kept over a spawning mark of an
	// older commit, and the re-test left it out for ever (SQA-835). Where nothing is kept it runs in the go test, and so
	// does every test where the lanes' tests cannot be told from the rest, none of what ran kept.
	var unkept string
	var lanes laneSelection
	flags := strings.TrimSpace(envLookup(env, "GOFLAGS"))
	switch {
	case envLookup(env, clioptions.RecordExactPinsEnvironment) != "":
		unkept = "recording exact pins cannot verify them"
	case !clean:
		unkept = "the checkout holds uncommitted changes, so what ran is not kept as " + commit + "'s"
	case flags != "" && flags != trimmedBuilds:
		// The caller's build flags decide what is compiled as its uncommitted changes do: a failing overlay had put a
		// failure under HEAD, and one asserting nothing a pass (SQA-1030).
		unkept = "GOFLAGS holds " + flags + ", so what ran is not kept as " + commit + "'s"
	default:
		if lanes, err = selectLaneTests(ctx, repo, packages, opts.Tags, opts.Run); err != nil {
			unkept, lanes = "the tests the declared lanes list cannot be read, so what ran is not kept: "+err.Error(), laneSelection{}
		}
	}
	args := []string{"test", "-json", "-count=1", "-p=1", "-timeout=0"}
	if tags := strings.TrimSpace(opts.Tags); tags != "" {
		args = append(args, "-tags", tags)
	}
	if opts.Run != "" {
		args = append(args, "-run", opts.Run)
	}
	if lanes.skip != "" {
		args = append(args, "-skip", lanes.skip)
	}
	args = append(args, packages...)
	// What each test says is kept whether or not the run's results are: a passing experiment's measurements were lost,
	// costing a second card run (run-tests-keep-output).
	said, err := KeepTestOutputs(trunk)
	if err != nil {
		return RunLikeReport{}, err
	}
	outputs := said.directory
	fmt.Fprintf(log, "run-tests: each test's output is kept in %s\n", outputs)
	progress := testProgress(opts.Log, "run-tests")
	started := time.Now()
	report, runErr := testevidence.RunGoTestCommand(ctx, processcontrol.Command{Path: "go", Args: args, Dir: repo, Env: env},
		testevidence.GoTestOptions{DiagnosticBytes: clioptions.DiagnosticTailBytes, Output: said.write,
			Tests: func(test testevidence.TestProgress) { said.end(test); progress(test) }})
	ended := lanes.run(ctx, laneRunPlace{repo: repo, scratch: tempDir, environment: env, commit: commit, trunk: trunk, outputs: said, progress: progress, log: log})
	executed := time.Since(started)
	said.unfinished()
	outputErr := said.Close(repo, trunk.Checkout())
	// Only a test that ran to its end is kept: one a deadline, a cancel or a panic beside it cut off reports no end
	// (report.Unfinished) and is neither passed nor failed. A lane test the go test ran too, as a name another package
	// shares, keeps its lane's run alone.
	passed, failed, _ := plan.ReportResults(report)
	passed = slices.Concat(slices.DeleteFunc(passed, lanes.runsWhole), ended.passed)
	failed = slices.Concat(slices.DeleteFunc(failed, lanes.runsWhole), ended.failed)
	slices.Sort(passed)
	slices.Sort(failed)
	unfinished := slices.Concat(report.Unfinished, ended.unfinished)
	ran := RunLikeReport{Commit: commit, Passed: passed, Failed: failed, Unfinished: unfinished, TempDir: tempDir, Queued: queued,
		Executed: executed, Output: outputs}
	fmt.Fprintf(log, "run-tests: queued %s, executed %s\n", queued.Round(time.Millisecond), executed.Round(time.Millisecond))
	recordErr := outputErr
	if unkept == "" {
		unkept = testCreditRefusal(ctx, repo, commit)
	}
	if unkept != "" {
		ran.Unkept = unkept
		fmt.Fprintln(log, "run-tests: "+ran.Unkept)
	} else {
		now, each := time.Now(), map[string]plan.TestResult{}
		for _, outcome := range []struct {
			failed bool
			tests  []string
		}{{false, passed}, {true, failed}} {
			for _, test := range outcome.tests {
				// A lane test the run selected by some of its subtests alone ran part of itself, uncovered: no result of
				// the whole test is kept of it.
				if lanes.partial[test] {
					fmt.Fprintf(log, "run-tests: %s ran by some of its subtests alone, so no result of it is kept\n", test)
					continue
				}
				each[test] = plan.TestResult{Commit: ran.Commit, DataDigest: digest, Reads: reads, Failed: outcome.failed, Ended: now}
			}
		}
		maps.Copy(each, ended.results)
		if err := plan.RecordEachTestResult(trunk, each, RetestLaneNames(ctx)...); err != nil {
			recordErr = errors.Join(recordErr, err)
		} else {
			ran.Recorded = len(each)
		}
		if err := plan.RecordTestReaches(trunk, ended.reaches); err != nil {
			recordErr = errors.Join(recordErr, fmt.Errorf("what the lane tests executed: %w", err))
		}
	}
	switch {
	case runErr != nil:
		// What failed and why, a failing test's assertion tail or the compiler's diagnostic, comes from the run's own
		// report, so no separate raw go test is needed to read it.
		detail := strings.Join(report.Diagnostics, "\n")
		if detail != "" {
			fmt.Fprintln(log, detail)
		}
		failure := fmt.Errorf("go test: %w (%d passed, %d failed, %d did not finish)", runErr, len(passed), len(failed), len(unfinished))
		if detail != "" {
			failure = fmt.Errorf("%w\n%s", failure, detail)
		}
		return ran, errors.Join(failure, ended.failure, recordErr)
	case ended.failure != nil:
		return ran, errors.Join(ended.failure, recordErr)
	case len(unfinished) > 0:
		return ran, errors.Join(fmt.Errorf("go test: %s did not finish", strings.Join(unfinished, ", ")), recordErr)
	case len(report.TestCosts())+ended.reported == 0:
		// go test passes a selection that matches nothing ("no tests to run", or no test files): it checked nothing.
		return ran, errors.Join(fmt.Errorf("go test: %s ran no test: the selection matches none", runPurpose(packages, opts.Run)), recordErr)
	}
	return ran, recordErr
}

// testCreditRefusal explains why a run begun clean at commit cannot update
// the trunk's results and reach. A linked checkout can run a private commit.
func testCreditRefusal(ctx context.Context, repo, commit string) string {
	head, clean, err := gitauthority.CleanHead(ctx, repo)
	switch {
	case err != nil:
		return "cannot verify the checkout after testing: " + err.Error()
	case head != commit:
		return "HEAD moved during testing from " + commit + " to " + head
	case !clean:
		return "the checkout acquired uncommitted changes during testing"
	}
	_, ref, err := trunkOf(ctx, repo)
	if err != nil {
		return "cannot identify the trunk: " + err.Error()
	}
	if ref == "" {
		return "no trunk branch is checked out or configured"
	}
	if _, err := gitauthority.Query(ctx, repo, "merge-base", "--is-ancestor", commit, ref); err != nil {
		return fmt.Sprintf("cannot establish that %s belongs to trunk %s: %v", commit, ref, err)
	}
	return ""
}

// laneSelection is what a run-like run selects of the tests the declared lanes list (lanesOf): those it selects whole,
// each run as its lane runs it (run) and left out of its go test by skip, go test's -skip pattern (skipping), and the
// keys of those it selects by some of their subtests alone, which run in its go test as asked and keep no result. A
// lane test so keeps no result without what it executed: one passed in the run's go test kept none (SQA-835).
type laneSelection struct {
	// module is the module the lane tests are covered in, by whose import paths their results are kept.
	module  string
	whole   []laneSelected
	skip    string
	partial map[string]bool
}

// laneSelected is a lane test a run-like run selects whole: its lane, as the re-test runs it, or the gate a lane of
// its own (lane.gateOnly), its package directory, its name and the key its results are kept under (plan.PassedTest).
type laneSelected struct {
	lane           CycleLane
	pkg, test, key string
}

// selectLaneTests are the tests of the lanes of the run under ctx, as the checkout at repo holds them (lanesOf), that a
// go test of packages built with tags selects by run, as go test selects them: those of its packages that its test files
// under tags declare and run names (runSelects), with the pattern that leaves those it selects whole out of that go test.
func selectLaneTests(ctx context.Context, repo string, packages []string, tags, run string) (laneSelection, error) {
	selected := laneSelection{module: gomodule.Declared(repo), partial: map[string]bool{}}
	if selected.module == "" {
		return selected, nil
	}
	selects, err := runSelects(run)
	if err != nil {
		return laneSelection{}, err
	}
	found, err := lanesOf(ctx, repo)
	if err != nil {
		return laneSelection{}, err
	}
	for _, candidate := range found {
		command := retestRun
		if candidate.gateOnly {
			command = candidate.command
		}
		cycle := candidate.cycle(command)
		for _, pkg := range candidate.packages {
			if !namesPackage(selected.module, packages, pkg) {
				continue
			}
			listed, err := cycle.Tests(repo, pkg)
			if errors.Is(err, fs.ErrNotExist) {
				// A lane package this checkout does not hold, as in a fixture repository, holds no test.
				continue
			}
			if err != nil {
				return laneSelection{}, fmt.Errorf("the %s lane's tests of %s: %w", candidate.name, pkg, err)
			}
			built, err := testsBuilt(repo, pkg, tags)
			if err != nil {
				return laneSelection{}, fmt.Errorf("the tests of %s built with tags %q: %w", pkg, tags, err)
			}
			for _, test := range listed {
				whole, some := selects(test)
				key := plan.PassedTest(selected.module+"/"+strings.TrimPrefix(pkg, "./"), test)
				switch {
				case !built[test] || !some:
				case whole:
					selected.whole = append(selected.whole, laneSelected{lane: cycle, pkg: pkg, test: test, key: key})
				default:
					selected.partial[key] = true
				}
			}
		}
	}
	selected.skip, err = selected.skipping(repo, packages, tags)
	return selected, err
}

// runsWhole says the lanes' runs run the test key names (laneSelection.whole).
func (selected laneSelection) runsWhole(key string) bool {
	return slices.ContainsFunc(selected.whole, func(one laneSelected) bool { return one.key == key })
}

// skipping is the -skip pattern of the run's go test of packages built with tags: the names of the tests the lanes'
// runs run, as go test matches a pattern against names alone, but for a name a test of another package the run names
// declares too, which the pattern would leave out with them: that name runs in the go test as well, where its lane
// test's result is not kept (runsWhole). None where the lanes' runs run nothing.
func (selected laneSelection) skipping(repo string, packages []string, tags string) (string, error) {
	homes := map[string][]string{}
	for _, one := range selected.whole {
		homes[one.test] = append(homes[one.test], strings.TrimPrefix(one.pkg, "./"))
	}
	if len(homes) == 0 {
		return "", nil
	}
	shared := map[string]bool{}
	for _, pattern := range packages {
		base, tree := patternDirectory(selected.module, pattern)
		top := filepath.Join(repo, filepath.FromSlash(base))
		walkErr := filepath.WalkDir(top, func(directory string, entry fs.DirEntry, err error) error {
			if err != nil || !entry.IsDir() {
				return err
			}
			// go test's ./... passes over testdata and folders named from . or _, as a pattern of one folder does its
			// subfolders.
			if name := entry.Name(); directory != top && (!tree || name == "testdata" || strings.HasPrefix(name, ".") || strings.HasPrefix(name, "_")) {
				return filepath.SkipDir
			}
			relative, err := filepath.Rel(repo, directory)
			if err != nil {
				return err
			}
			relative = filepath.ToSlash(relative)
			built, err := testsBuilt(repo, "./"+relative, tags)
			if err != nil {
				return fmt.Errorf("the tests of %s: %w", relative, err)
			}
			for test := range built {
				if owners, routed := homes[test]; routed && !slices.Contains(owners, relative) {
					shared[test] = true
				}
			}
			return nil
		})
		if errors.Is(walkErr, fs.ErrNotExist) {
			// A pattern naming no folder of the checkout, which go test refuses itself.
			continue
		}
		if walkErr != nil {
			return "", walkErr
		}
	}
	var names []string
	for _, name := range slices.Sorted(maps.Keys(homes)) {
		// A test's name is a Go identifier, which holds nothing a pattern reads as more than itself.
		if !shared[name] {
			names = append(names, name)
		}
	}
	if len(names) == 0 {
		return "", nil
	}
	return "^(?:" + strings.Join(names, "|") + ")$", nil
}

// laneRunPlace is where a run-like run runs its lane tests: the checkout and the scratch its runs build and cover in,
// the run's environment, the commit what ran is kept as, the trunk whose records say what each test last executed
// (plan.ReadTestReach), what keeps what each says, and what says each start and end.
type laneRunPlace struct {
	repo, scratch string
	environment   []string
	commit        string
	trunk         processlock.Trunk
	outputs       *TestOutputs
	progress      func(testevidence.TestProgress)
	log           io.Writer
}

// laneEnds is how a run-like run's lane tests ended: the keys of those that passed, failed and never ended, the result
// and reach each kept, by its key, how many tests go test reported, and what failed and why.
type laneEnds struct {
	passed, failed, unfinished []string
	results                    map[string]plan.TestResult
	reaches                    map[string]plan.ExecutedReach
	reported                   int
	failure                    error
}

// run runs each lane test selected whole in place, one at a time, as the re-test runs it (RunLaneTest), in the run's
// environment, covered in the module, and keeps its result and what it executed, at the run's commit, as the re-test
// keeps them: its lane and what it read, its failure as its pass. A test that skipped, its reason declared or not, keeps
// nothing and fails nothing, as one of the go test: the run's environment is not its lane's, so a skip there says
// nothing of the test. A test that never ended, or that go test reported no end of, keeps nothing either, and fails the
// run; once ctx ends, no test starts, and the tests left are a failure of the run.
func (selected laneSelection) run(ctx context.Context, place laneRunPlace) laneEnds {
	ends := laneEnds{results: map[string]plan.TestResult{}, reaches: map[string]plan.ExecutedReach{}}
	if len(selected.whole) == 0 {
		return ends
	}
	known, err := plan.ReadTestReach(place.trunk)
	if err != nil {
		ends.failure = fmt.Errorf("what the lane tests last executed: %w", err)
		return ends
	}
	dataDigest := sync.OnceValues(plan.CurrentDataDigest)
	for index, one := range selected.whole {
		if cause := context.Cause(ctx); cause != nil {
			ends.failure = errors.Join(ends.failure, fmt.Errorf("%d lane tests from %s on were not started: %w", len(selected.whole)-index, one.key, cause))
			break
		}
		tested, err := RunLaneTest(ctx, LaneTest{Root: place.repo, Module: selected.module, Scratch: place.scratch, Lane: one.lane, Package: one.pkg,
			Test: one.test, Environment: place.environment, Spawns: plan.StillSpawns(place.repo, one.pkg, known[one.key]), Reads: true,
			Options: testevidence.GoTestOptions{Tests: place.progress}, Outputs: place.outputs})
		report := tested.Report
		ends.reported += len(report.TestCosts())
		ends.unfinished = append(ends.unfinished, report.Unfinished...)
		skipped := slices.ContainsFunc(report.TestCosts(), func(test testevidence.TestExecution) bool { return test.Name == one.test && test.Action == "skip" })
		if err != nil && !errors.Is(err, testevidence.ErrInapplicable) {
			if skipped {
				fmt.Fprintf(place.log, "run-tests: %s skipped in the run's environment, which is not its lane's, so nothing of it is kept: %v\n", one.key, err)
			} else {
				if detail := strings.Join(report.Diagnostics, "\n"); detail != "" {
					fmt.Fprintln(place.log, detail)
				}
				ends.failure = errors.Join(ends.failure, fmt.Errorf("%s: %w", one.key, err))
			}
		}
		passed, failed, _ := plan.ReportResults(report)
		outcome := plan.TestResult{Commit: place.commit, Lane: one.lane.Name, Reads: tested.Reads, Ended: time.Now(), Wall: tested.Wall(one.key)}
		switch {
		case slices.Contains(passed, one.key):
			ends.passed = append(ends.passed, one.key)
		case slices.Contains(failed, one.key):
			outcome.Failed = true
			ends.failed = append(ends.failed, one.key)
		default:
			continue
		}
		if tested.ReadsErr != nil {
			fmt.Fprintf(place.log, "run-tests: what %s read of the data is not kept, so its result is held by the whole data root: %v\n", one.key, tested.ReadsErr)
		}
		if outcome.Reads == nil {
			digest, err := dataDigest()
			if err != nil {
				ends.failure = errors.Join(ends.failure, fmt.Errorf("%s's result is not kept: the data root's digest: %w", one.key, err))
				continue
			}
			outcome.DataDigest = digest
		}
		if tested.ReachErr != nil {
			fmt.Fprintf(place.log, "run-tests: what %s executed is not read, so its result keeps the machine it ran on alone: %v\n", one.key, tested.ReachErr)
		}
		reach := tested.Reach
		reach.Commit = place.commit
		ends.results[one.key], ends.reaches[one.key] = outcome, reach
	}
	return ends
}

// runSelects reads go test's -run pattern run as every verifier's selector is read (verifycmd.GoTestTarget), from a go
// test command naming it: whether a top-level test of the name given is selected whole, by an alternative of one pattern
// (MatchString), and whether it is selected at all, its subtests' alternatives among them (RunsTest). An empty pattern
// selects every test whole.
func runSelects(run string) (func(test string) (whole, some bool), error) {
	if run == "" {
		return func(string) (bool, bool) { return true, true }, nil
	}
	parsed, err := verifycmd.ParseVerify("go test -run '" + strings.ReplaceAll(run, "'", `'\''`) + "'")
	if err != nil {
		return nil, fmt.Errorf("the -run pattern %q: %w", run, err)
	}
	targets := parsed.Targets()
	if len(targets) != 1 {
		return nil, fmt.Errorf("the -run pattern %q reads as %d selectors", run, len(targets))
	}
	return func(test string) (bool, bool) { return targets[0].MatchString(test), targets[0].RunsTest(test) }, nil
}

// patternDirectory is the folder of the checkout a go test package argument names, slash-separated and relative to its
// root (. for the root), as go test reads ./directory, ./directory/..., ./..., . and the module's import paths, and
// whether it names the folders beneath it too.
func patternDirectory(module, pattern string) (string, bool) {
	if rest, inModule := strings.CutPrefix(pattern, module); inModule && (rest == "" || strings.HasPrefix(rest, "/")) {
		pattern = "." + rest
	}
	base, tree := strings.CutSuffix(pattern, "/...")
	return path.Clean(base), tree
}

// namesPackage says the go test package arguments patterns name the package directory pkg (./directory) of the checkout
// of module (patternDirectory).
func namesPackage(module string, patterns []string, pkg string) bool {
	directory := path.Clean(strings.TrimPrefix(pkg, "./"))
	return slices.ContainsFunc(patterns, func(pattern string) bool {
		base, tree := patternDirectory(module, pattern)
		return directory == base || tree && (base == "." || strings.HasPrefix(directory, base+"/"))
	})
}

// testsBuilt are the tests of the package directory pkg, in the checkout at repo, that a go test built with tags runs:
// those its test files compiled under tags declare, as a lane names its tests (CycleLane.names).
func testsBuilt(repo, pkg, tags string) (map[string]bool, error) {
	directory := filepath.Join(repo, filepath.FromSlash(strings.TrimPrefix(pkg, "./")))
	entries, err := os.ReadDir(directory)
	if err != nil {
		return nil, err
	}
	compiler := build.Default
	if tags = strings.TrimSpace(tags); tags != "" {
		compiler.BuildTags = strings.Split(tags, ",")
	}
	built, files := map[string]bool{}, token.NewFileSet()
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), "_test.go") {
			continue
		}
		compiled, err := compiler.MatchFile(directory, entry.Name())
		if err != nil {
			return nil, fmt.Errorf("%s: %w", entry.Name(), err)
		}
		if !compiled {
			continue
		}
		parsed, err := parser.ParseFile(files, filepath.Join(directory, entry.Name()), nil, parser.SkipObjectResolution)
		if err != nil {
			return nil, err
		}
		for _, declared := range parsed.Decls {
			if function, ok := declared.(*ast.FuncDecl); ok && function.Recv == nil && (CycleLane{}).names(function.Name.Name) {
				built[function.Name.Name] = true
			}
		}
	}
	return built, nil
}

// TestOutputs keeps what each test of a run says, whole, in a file of its own under the trunk's TestOutput directory
// (testOutputPath), as go test -json attributes it, written as it streams so nothing is held or bounded in memory: a
// failure's diagnostic is only its tail (testevidence.GoTestOptions.DiagnosticBytes), and a stalled lane test's
// goroutine dump had kept the tail's last 2,000 bytes alone, its test's frames and its server child's last words lost
// (journey-stall/do). A test's file is emptied as its first output of the run arrives, so it holds that run's alone,
// and closed as the test ends. A run that does not pass, one that failed or that ended without its result (its process
// killed, crashed or stopped), is kept apart (failedOutputPath), so the test's next run, a pass among them, empties
// nothing of it: the first such run since the test last passed, as the results record says, stays kept, and a later one
// that did not pass either stays the test's last run. The run-like runs and the lane tests keep their tests' output
// through it (RunLikeLanding, LaneTest.Outputs). Its methods may be called from several goroutines.
type TestOutputs struct {
	directory string
	trunk     processlock.Trunk
	mu        sync.Mutex
	open      map[string]*os.File
	written   map[string]bool
	// kept is where each test that ended keeps its output (Kept).
	kept map[string]string
	err  error
}

// KeepTestOutputs keeps the output of the tests of a run in the trunk's TestOutput directory (TestOutputs).
func KeepTestOutputs(trunk processlock.Trunk) (*TestOutputs, error) {
	directory, err := processlock.TestOutput.Place(trunk)
	if err != nil {
		return nil, err
	}
	return &TestOutputs{directory: directory, trunk: trunk, open: map[string]*os.File{}, written: map[string]bool{}, kept: map[string]string{}}, nil
}

// testOutputPath is the file under directory that keeps what test, a top-level test of the package pkg, said in its
// last run.
func testOutputPath(directory, pkg, test string) string {
	return filepath.Join(directory, filepath.FromSlash(pkg), test+testOutputExtension)
}

// failedOutputPath is the file under directory that keeps what test, a top-level test of the package pkg, said in its
// first run since it last passed that did not pass (TestOutputs).
func failedOutputPath(directory, pkg, test string) string {
	return filepath.Join(directory, filepath.FromSlash(pkg), test+failedOutputExtension)
}

// testOutputExtension ends the name of each test's output file (testOutputPath), and failedOutputExtension that of a
// run kept apart (failedOutputPath).
const (
	testOutputExtension   = ".txt"
	failedOutputExtension = ".failed.txt"
)

// write appends one piece of a test's output to its file (testevidence.GoTestOptions.Output).
func (outputs *TestOutputs) write(said testevidence.TestProgress) {
	outputs.mu.Lock()
	defer outputs.mu.Unlock()
	key := plan.PassedTest(said.Package, said.Test)
	file := outputs.open[key]
	if file == nil {
		path, flags := testOutputPath(outputs.directory, said.Package, said.Test), os.O_WRONLY|os.O_CREATE|os.O_APPEND
		if !outputs.written[key] {
			flags |= os.O_TRUNC
		}
		err := os.MkdirAll(filepath.Dir(path), fsatomic.DirectoryMode)
		if err == nil {
			file, err = os.OpenFile(path, flags, clioptions.PrivateFileMode)
		}
		if err != nil {
			outputs.err = errors.Join(outputs.err, fmt.Errorf("keep %s's output: %w", key, err))
			return
		}
		outputs.open[key], outputs.written[key] = file, true
		delete(outputs.kept, key)
	}
	if _, err := file.WriteString(said.Output); err != nil {
		outputs.err = errors.Join(outputs.err, fmt.Errorf("keep %s's output: %w", key, err))
	}
}

// end closes the file of a test that ended, keeping a failure's apart (testevidence.GoTestOptions.Tests).
func (outputs *TestOutputs) end(test testevidence.TestProgress) {
	if test.Action == "run" {
		return
	}
	outputs.mu.Lock()
	defer outputs.mu.Unlock()
	outputs.ended(plan.PassedTest(test.Package, test.Test), test.Package, test.Test, test.Action == "fail")
}

// unfinished closes the file of each test that started and never ended, as a process that is killed, crashes or is
// stopped leaves it, and keeps each apart: none of them passed.
func (outputs *TestOutputs) unfinished() {
	outputs.mu.Lock()
	defer outputs.mu.Unlock()
	for key := range outputs.open {
		pkg, test, _ := strings.Cut(key, " ")
		outputs.ended(key, pkg, test, true)
	}
}

// ended closes the file of the test key names, test of the package pkg, and keeps it apart where it did not pass and is
// the first such run since the test last passed; the caller holds the lock.
func (outputs *TestOutputs) ended(key, pkg, test string, unpassed bool) {
	file := outputs.open[key]
	if file == nil {
		return
	}
	delete(outputs.open, key)
	outputs.err = errors.Join(outputs.err, file.Close())
	path := testOutputPath(outputs.directory, pkg, test)
	outputs.kept[key] = path
	if !unpassed {
		return
	}
	apart := failedOutputPath(outputs.directory, pkg, test)
	_, kept, err := pathidentity.Present(apart)
	if err != nil {
		outputs.err = errors.Join(outputs.err, fmt.Errorf("keep %s's output apart: %w", key, err))
		return
	}
	if kept {
		// The results record is read once a run is to keep a run apart, which is rare.
		results, err := plan.ReadTestResults(outputs.trunk)
		if err != nil {
			outputs.err = errors.Join(outputs.err, fmt.Errorf("keep %s's output apart: %w", key, err))
			return
		}
		if results[key].Failed {
			// The run before failed too: the first since the test passed stays kept.
			return
		}
	}
	// The run kept apart is what a stall leaves to read, so its name reaches the disk.
	if err := fsatomic.Replace(path, apart); err != nil {
		outputs.err = errors.Join(outputs.err, fmt.Errorf("keep %s's output apart: %w", key, err))
		return
	}
	outputs.kept[key] = apart
}

// Kept is the file that keeps what test, a top-level test of the package pkg, said in the run, once it has ended or the
// run left it unfinished; empty before then, and for a test that said nothing.
func (outputs *TestOutputs) Kept(pkg, test string) string {
	outputs.mu.Lock()
	defer outputs.mu.Unlock()
	return outputs.kept[plan.PassedTest(pkg, test)]
}

// Close closes what is still open, a test that never ended, and removes the files of each test neither the checkout
// that ran nor the trunk's checkout still holds (plan.HeldTests), as the records of results drop such tests as they are
// written (SQA-749), so the directory holds no more files than the tests that are, each its last run and the run kept
// apart: no size bounds it.
func (outputs *TestOutputs) Close(ran, trunk string) error {
	outputs.mu.Lock()
	defer outputs.mu.Unlock()
	for _, file := range outputs.open {
		outputs.err = errors.Join(outputs.err, file.Close())
	}
	clear(outputs.open)
	heldHere, heldInTrunk := plan.HeldTests(ran), plan.HeldTests(trunk)
	walkErr := filepath.WalkDir(outputs.directory, func(path string, entry fs.DirEntry, err error) error {
		if err != nil || entry.IsDir() {
			return err
		}
		relative, err := filepath.Rel(outputs.directory, path)
		if err != nil {
			return err
		}
		test, named := strings.CutSuffix(filepath.Base(relative), failedOutputExtension)
		if !named {
			test, named = strings.CutSuffix(filepath.Base(relative), testOutputExtension)
		}
		key := plan.PassedTest(filepath.ToSlash(filepath.Dir(relative)), test)
		if !named || outputs.written[key] || heldHere(key) || heldInTrunk(key) {
			return nil
		}
		return os.Remove(path)
	})
	return errors.Join(outputs.err, walkErr)
}

// runPurpose is what a run of packages, its tests selected by run, holds the card's turn for, as a waiter reads it.
func runPurpose(packages []string, run string) string {
	purpose := "loop -run-tests " + strings.Join(packages, " ")
	if run != "" {
		purpose += " -run " + run
	}
	return purpose
}

// queueForCard waits for the card's turn through turn for purpose, saying on output whom it waits behind, and returns
// its release and how long it queued. A turn is a lock the system hands over and its wait cannot be broken off, so a
// context that ends while the run waits ends the run at once, the target never started, and the place, should it be
// handed over later, is given straight back; a process that ends meanwhile gives it up with its end. A turn the run
// cannot take is an error: the target never runs without it.
func queueForCard(ctx context.Context, turn CardTurn, purpose string, output io.Writer) (release func() error, queued time.Duration, err error) {
	type taken struct {
		release func() error
		err     error
	}
	started, got := time.Now(), make(chan taken, 1)
	go func() {
		release, err := turn.Take(purpose, output)
		got <- taken{release, err}
	}()
	giveBack := func(took taken) {
		if took.err != nil {
			return
		}
		if err := took.release(); err != nil {
			fmt.Fprintf(output, "%s: giving the card's turn back: %v\n", purpose, err)
		}
	}
	select {
	case took := <-got:
		queued = time.Since(started)
		if took.err != nil {
			return nil, queued, fmt.Errorf("%s could not take the card's turn, so it was never started: %w", purpose, took.err)
		}
		if cause := context.Cause(ctx); cause != nil {
			giveBack(took)
			return nil, queued, fmt.Errorf("%s ended as it took the card's turn, so it was never started: %w", purpose, cause)
		}
		return took.release, queued, nil
	case <-ctx.Done():
		queued = time.Since(started)
		go func() { giveBack(<-got) }()
		holders, holdersErr := turn.Holders()
		behind := "a process that has written no record"
		if len(holders) > 0 {
			behind = strings.Join(holders, "; ")
		}
		return nil, queued, errors.Join(fmt.Errorf("%s was still queued for the card's turn after %s, behind %s, and was never started: %w",
			purpose, queued.Round(time.Millisecond), behind, context.Cause(ctx)), holdersErr)
	}
}
