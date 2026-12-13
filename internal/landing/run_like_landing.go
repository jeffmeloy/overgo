package landing

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/cuda/driver"
	"overgo/internal/fsatomic"
	"overgo/internal/gitauthority"
	"overgo/internal/pathidentity"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/quietmachine"
	"overgo/internal/testevidence"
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

// RunLikeLanding runs go test over opts.Packages (defaulting to ./...), the tests opts.Run selects, in the landing's
// own stable environment (TMPDIR, PATH, driver identity, and OVERGO_CUDA_TEST=1 when opts.Card is true) without
// -failfast, recording every top-level pass and failure in test_passes.json, held to the data as its build tags say
// (plan.DataHeld) (tools-not-hands/run-like-a-landing). A run on the card queues for the card's turn first and starts
// go test only once it holds it, so go test, the test binary and what it starts ride that turn and queue no more, and
// only execution is timed (device-checks/turn). A selection that runs no test, and a test that fails or never ends, is
// an error.
func RunLikeLanding(ctx context.Context, opts RunLikeOptions) (_ RunLikeReport, err error) {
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
		_, _ = fmt.Fprintf(log, "run-tests: holds the card's turn after queueing %s\n", queued.Round(time.Millisecond))
	}
	env, err := stableTestEnvironment(gateTemp, nil)
	if err != nil {
		return RunLikeReport{TempDir: gateTemp.Dir(), Queued: queued}, err
	}
	tempDir := gateTemp.Dir()
	// The data a run's results are held to is read as it starts, and none for a run built without the cycle's tags.
	reads, digest, err := plan.DataHeld(opts.Tags, plan.CurrentDataDigest)
	if err != nil {
		return RunLikeReport{}, err
	}
	env = append(env,
		driver.IdentityEnvironment+"="+driver.LibraryIdentity(),
		quietmachine.HeldEnvironment+"=1",
	)
	if opts.Card {
		env = append(env, cudaTestEnvironment)
	}
	args := []string{"test", "-json", "-p=1", "-timeout=0"}
	if tags := strings.TrimSpace(opts.Tags); tags != "" {
		args = append(args, "-tags", tags)
	}
	if opts.Run != "" {
		args = append(args, "-run", opts.Run)
	}
	args = append(args, packages...)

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
	// What each test says is kept whether or not the run's results are: a passing experiment's measurements were lost,
	// costing a second card run (run-tests-keep-output).
	said, err := KeepTestOutputs(trunk)
	if err != nil {
		return RunLikeReport{}, err
	}
	outputs := said.directory
	_, _ = fmt.Fprintf(log, "run-tests: each test's output is kept in %s\n", outputs)
	progress := testProgress(opts.Log, "run-tests")
	started := time.Now()
	report, runErr := testevidence.RunGoTestCommand(ctx, processcontrol.Command{Path: "go", Args: args, Dir: repo, Env: env},
		testevidence.GoTestOptions{DiagnosticBytes: clioptions.DiagnosticTailBytes, Output: said.write,
			Tests: func(test testevidence.TestProgress) { said.end(test); progress(test) }})
	executed := time.Since(started)
	said.unfinished()
	outputErr := said.Close(repo, trunk.Checkout())
	// Only a test that ran to its end is kept: one a deadline, a cancel or a panic beside it cut off reports no end
	// (report.Unfinished) and is neither passed nor failed.
	passed, failed, _ := plan.ReportResults(report)
	slices.Sort(passed)
	slices.Sort(failed)
	ran := RunLikeReport{Commit: commit, Passed: passed, Failed: failed, Unfinished: report.Unfinished, TempDir: tempDir, Queued: queued,
		Executed: executed, Output: outputs}
	_, _ = fmt.Fprintf(log, "run-tests: queued %s, executed %s\n", queued.Round(time.Millisecond), executed.Round(time.Millisecond))
	recordErr := outputErr
	if !clean {
		ran.Unkept = "the checkout holds uncommitted changes, so what ran is not kept as " + ran.Commit + "'s"
		_, _ = fmt.Fprintln(log, "run-tests: "+ran.Unkept)
	} else {
		ended, each := time.Now(), map[string]plan.TestResult{}
		for _, outcome := range []struct {
			failed bool
			tests  []string
		}{{false, passed}, {true, failed}} {
			for _, test := range outcome.tests {
				each[test] = plan.TestResult{Commit: ran.Commit, DataDigest: digest, Reads: reads, Failed: outcome.failed, Ended: ended}
			}
		}
		if err := plan.RecordEachTestResult(trunk, each, RetestLaneNames(ctx)...); err != nil {
			recordErr = errors.Join(recordErr, err)
		} else {
			ran.Recorded = len(each)
		}
	}
	switch {
	case runErr != nil:
		// What failed and why, a failing test's assertion tail or the compiler's diagnostic, comes from the run's own
		// report, so no separate raw go test is needed to read it.
		detail := strings.Join(report.Diagnostics, "\n")
		if detail != "" {
			_, _ = fmt.Fprintln(log, detail)
		}
		failure := fmt.Errorf("go test: %w (%d passed, %d failed, %d did not finish)", runErr, len(passed), len(failed), len(report.Unfinished))
		if detail != "" {
			failure = fmt.Errorf("%w\n%s", failure, detail)
		}
		return ran, errors.Join(failure, recordErr)
	case len(report.Unfinished) > 0:
		return ran, errors.Join(fmt.Errorf("go test: %s did not finish", strings.Join(report.Unfinished, ", ")), recordErr)
	case len(report.TestCosts()) == 0:
		// go test passes a selection that matches nothing ("no tests to run", or no test files): it checked nothing.
		return ran, errors.Join(fmt.Errorf("go test: %s ran no test: the selection matches none", runPurpose(packages, opts.Run)), recordErr)
	}
	return ran, recordErr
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
			_, _ = fmt.Fprintf(output, "run-tests: giving the card's turn back: %v\n", err)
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
