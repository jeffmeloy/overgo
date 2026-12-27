package landing

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"overgo/internal/dataroot"
	"overgo/internal/dataroot/readnotes"
	"overgo/internal/gomodule"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/repoanalysis"
	"overgo/internal/testevidence"
	"overgo/internal/testlog"
)

// LaneTest is one test of a lane's package run alone, as the gate's lanes and the re-test run each (RunLaneTest): the
// checkout it runs in, the module whose coverage records what it executed (none where nothing keeps that), where its
// profile is made, its lane, its package (./directory) and test, none running the tests of the package the lane names,
// as where they cannot be read, the environment it runs in, whether the spawning mark its last probe kept still stands
// (plan.StillSpawns), so it runs without coverage and keeps that probe, and what watches its run.
type LaneTest struct {
	Root, Module, Scratch string
	Lane                  CycleLane
	Package, Test         string
	Environment           []string
	Spawns                bool
	// Reads asks the run to keep what the test read of the data root (LaneTestRun.Reads), for a caller that keeps it
	// with its pass.
	Reads   bool
	Options testevidence.GoTestOptions
	// Outputs, where given, keeps what each test of the run says, whole (TestOutputs): a lane test's failure is
	// otherwise said by its tail alone.
	Outputs *TestOutputs
}

// LaneTestRun is how a lane test ran: go test's report, and the reach a result of it keeps (plan.RecordTestReaches):
// what it executed, where its coverage read that, a declared inapplicability's as a pass's; else the machine it ran on
// alone, ReachErr saying why, so its lane's package reach judges its code there and a driver, CUDA toolkit or cuDNN
// change owes it (SQA-769).
type LaneTestRun struct {
	Browser  plan.BrowserTiming
	Report   testevidence.GoTestReport
	Reach    plan.ExecutedReach
	ReachErr error
	// Reads are the paths of the data root the test opened or looked at, each by what its pass holds it by, as its
	// binary's test log says; none, an empty map, for a test its lane builds without the cycle's tags, which cannot open
	// the live data root (plan.DataHeld); nil where the run kept no log (landing-speed/reads-key-real-data), or its log
	// could not be read (ReadsErr).
	Reads    map[string]string
	ReadsErr error
}

// RunLaneTest runs test by its lane's command (CycleLane.Run) under go test's events, covering its module where one is
// given (plan.CoveredRun), and judges it as every lane test is judged (testevidence.RequiredPass): nil for a pass,
// wrapping testevidence.ErrInapplicable where the tests it selects only declared themselves inapplicable here, and a
// failure, an unfinished test or a skip that declares no reason otherwise. The gate's lanes and the re-test run their
// tests through it alike, keeping what it gives each their own way (one-lane-kind/one-runner): the re-test had parsed
// its own step's arguments back to judge them, and the gate had read go test's exit alone.
func RunLaneTest(ctx context.Context, test LaneTest) (LaneTestRun, error) {
	begin := time.Now()
	arguments := test.Lane.Run(test.Package, test.Test)
	if !slices.Contains(arguments, "-json") {
		arguments = slices.Insert(arguments, 1, "-json")
	}
	covered := plan.CoveredRun{Arguments: arguments}
	if test.Module != "" && test.Test != "" {
		covered = plan.NewCoveredRun(test.Root, test.Module, test.Scratch, arguments, test.Package, test.Test, test.Spawns)
	}
	defer covered.Close()
	options := test.Options
	options.DiagnosticBytes = cmp.Or(options.DiagnosticBytes, clioptions.DiagnosticTailBytes)
	if outputs := test.Outputs; outputs != nil {
		// A test's output file closes, a failure's kept apart, before the caller hears the test ended, so it can name it.
		said, tests := options.Output, options.Tests
		options.Output = func(progress testevidence.TestProgress) {
			outputs.write(progress)
			if said != nil {
				said(progress)
			}
		}
		options.Tests = func(progress testevidence.TestProgress) {
			outputs.end(progress)
			if tests != nil {
				tests(progress)
			}
		}
		defer outputs.unfinished()
	}
	command := processcontrol.Command{Path: "go", Args: covered.Arguments, Dir: test.Root, Env: test.Environment}
	// The package's test binary, built once, runs the test where go test's arguments allow it (binaryRun), and its test
	// log says what it read, where it can read the data: a test built without the cycle's tags read none of it, whatever
	// processes it started (SQA-744: the cuda lane's spawning tests had kept no reads, and were held to the whole data
	// root).
	barred := plan.BarredFromData(test.Lane.Tags)
	testLog := ""
	if test.Reads && !barred && test.Scratch != "" && test.Test != "" {
		made, err := os.CreateTemp(test.Scratch, "overgo-test-*.log")
		if err != nil {
			return LaneTestRun{ReachErr: err}, err
		}
		testLog = made.Name()
		defer os.Remove(testLog)
		if err := made.Close(); err != nil {
			return LaneTestRun{ReachErr: err}, err
		}
	}
	webui := barred && test.Lane.Name == "webui" && test.Package == "./internal/server" && covered.Folder() != ""
	if webui {
		testLog = filepath.Join(covered.Folder(), "webui.log")
	}
	binary, built, err := binaryRun(ctx, test.Root, test.Module, test.Scratch, testLog, covered.Folder(), covered.Arguments, test.Environment)
	if err != nil {
		return LaneTestRun{ReachErr: err}, err
	}
	base := os.Getenv(dataroot.Env)
	if test.Environment != nil {
		base = envLookup(test.Environment, dataroot.Env)
	}
	notes := ""
	if built {
		command = binary
	}
	// A test barred from the data still notes its external runtimes. A test
	// that spawns may have no coverage folder, so give it a private log too.
	if test.Reads && (barred || built && testLog != "" && base != "") {
		folder := covered.Folder()
		if folder == "" {
			folder, err = os.MkdirTemp(test.Scratch, "overgo-reads-*")
			if err != nil {
				return LaneTestRun{ReadsErr: err}, err
			}
			defer os.RemoveAll(folder)
		}
		notes, err = filepath.Abs(filepath.Join(folder, "data-reads"))
		monitored := base
		if barred {
			monitored = filepath.Dir(notes)
		}
		if err == nil {
			err = dataroot.StartReadNotes(notes, monitored)
		}
		if err != nil {
			return LaneTestRun{ReadsErr: err}, err
		}
		if command.Env == nil {
			command.Env = os.Environ()
		}
		command.Env = append(command.Env, dataroot.ReadsEnvironment+"="+notes)
	}
	start := time.Now()
	report, err := testevidence.RunGoTestCommand(ctx, command, options)
	end := time.Now()
	selected := func(name string) bool { return strings.HasPrefix(name, test.Lane.TestPrefix) }
	if test.Test != "" {
		selected = func(name string) bool { return name == test.Test }
	}
	ran := LaneTestRun{Report: report, ReachErr: errors.New("no module is covered")}
	if test.Module != "" && test.Test != "" {
		coverage := time.Now()
		ran.Reach, ran.ReachErr = covered.Reach()
		// Only this process observed its cache. A child, incomplete run or
		// missing inventory leaves the ordinary embed dependency intact.
		if webui && built && ran.ReachErr == nil && !ran.Reach.Spawns && ran.Reach.Children == 0 && err == nil {
			ran.Reach.UnopenedWebUI, ran.ReachErr = unopenedWebUI(binary.Dir, covered.Folder(), testLog)
		}
		if test.Lane.Name == "webui" {
			ran.Browser = plan.BrowserTiming{Setup: start.Sub(begin), Process: end.Sub(start), Coverage: time.Since(coverage)}
		}
	}
	// A reach read whole is kept as read, a declared inapplicability's too: its guard and its declaration ran, and a
	// change to either, to the test, to the machine or to what it read owes it again, while one to what it never ran
	// does not (SQA-817: inapplicable results had kept the machine alone though their coverage was read, so their lane's
	// package reach judged them, 152 of 198 package-reach owes in a day). One not read, an inapplicability's as any,
	// names no function, and its lane's package reach judges it (reachFallback).
	if ran.ReachErr != nil {
		ran.Reach = plan.ExecutedReach{Machine: plan.MachineIdentity(), Children: ran.Reach.Children}
	}
	if test.Reads && barred {
		ran.Reads, ran.ReadsErr = runtimeReads(notes)
	}
	if built && testLog != "" && !barred {
		ran.Reads, ran.ReadsErr = logReads(test, ran, base, testLog, notes)
	}
	verdict := testevidence.RequiredPass(report, []string{test.Package}, selected)
	if err != nil && errors.Is(verdict, testevidence.ErrInapplicable) {
		// A process that failed is a failure, whatever its declared skips say.
		verdict = nil
	}
	return ran, errors.Join(err, verdict)
}

// A test can also read an asset directly from the checkout. Keep the
// full embed dependency on any such access, including directory reads.
func unopenedWebUI(dir, folder, log string) ([]string, error) {
	var unopened []string
	if _, err := jsonfile.DecodeKept(filepath.Join(folder, "webui-unopened.json"), &unopened); err != nil || len(unopened) == 0 {
		return nil, err
	}
	reads, err := testlog.Read(log, dir)
	if err != nil {
		return nil, err
	}
	root := filepath.Join(dir, "webui")
	for _, paths := range []map[string]bool{reads.Opened, reads.Looked} {
		for path := range paths {
			if name := filepath.Clean(path); name == root || strings.HasPrefix(name, root+string(filepath.Separator)) {
				return nil, nil
			}
		}
	}
	return unopened, nil
}

// runtimeReads are the programs and runtimes a test barred from the data noted (readnotes.Runtime), each by what its
// result holds it by (plan.RuntimeDigest); empty where it kept no notes, and none, held by the whole data root, where
// its notes or a runtime cannot be read.
func runtimeReads(notes string) (map[string]string, error) {
	reads := map[string]string{}
	if notes == "" {
		return reads, nil
	}
	names, err := dataroot.ReadNotes(notes, filepath.Dir(notes))
	for _, name := range names {
		if err == nil {
			err = holdNoted(reads, filepath.Dir(notes), name)
		}
	}
	if err != nil {
		return nil, err
	}
	return reads, nil
}

// holdNoted adds to reads what the noted name is held by: a program or runtime by its digest (plan.RuntimeDigest), and
// an input of the data root at base by its whole subtree (plan.TreeReadDigest).
func holdNoted(reads map[string]string, base, name string) error {
	path, err := plan.NotedPath(base, name)
	if err != nil {
		return err
	}
	digest := plan.TreeReadDigest
	if _, runtime := readnotes.NotedRuntime(name); runtime {
		digest = plan.RuntimeDigest
	}
	reads[path], err = digest(path)
	return err
}

// logReads combines a test's own file log with its covered processes'
// notes. Unknown processes and incomplete logs leave the whole root due.
func logReads(test LaneTest, ran LaneTestRun, base, testLog, notes string) (map[string]string, error) {
	// An untagged test may not read the live data root's files (dataroot.Admit, SQA-725): its reads are not kept.
	if err := dataroot.Admit(base); err != nil || base == "" {
		return nil, err
	}
	if test.Spawns || ran.Reach.Spawns || ran.ReachErr != nil {
		return nil, nil
	}
	reads, err := dataReads(base, filepath.Join(test.Root, filepath.FromSlash(strings.TrimPrefix(test.Package, "./"))), testLog)
	children := ran.Reach.Children > 0
	if err != nil || notes == "" && !children {
		return reads, err
	}

	// A Go child's file log is private. Bind its recorded input
	// choices, and hold the trees whose readers can bypass those accessors.
	// A test that started no covered child keeps its own notes too: a path it named and handed to a program that is no
	// Go process, as a clip to ffmpeg, is in no file log, and the notes had been dropped whole for it (SQA-927). What
	// its own log already holds keeps that stamp, so a folder it only looked at is not widened to all it holds, and
	// the whole trees are a child's loader's alone.
	names, err := dataroot.ReadNotes(notes, base)
	if err != nil {
		return nil, err
	}
	if reads == nil {
		reads = map[string]string{}
	}
	paths := map[string]bool{}
	if children {
		for _, tree := range dataroot.WholeInputTrees() {
			paths[filepath.Join(base, tree)] = true
		}
	}
	for _, name := range names {
		path, err := plan.NotedPath(base, name)
		if err != nil {
			return nil, err
		}
		if _, runtime := readnotes.NotedRuntime(name); runtime {
			if err := holdNoted(reads, base, name); err != nil {
				return nil, err
			}
			continue
		}
		if _, logged := reads[path]; children || !logged {
			paths[path] = true
		}
	}
	for path := range paths {
		digest, err := plan.TreeReadDigest(path)
		if err != nil {
			return nil, err
		}
		reads[path] = digest
	}
	return reads, nil
}

// laneRun is what a lane's run passed: the tests, by the keys their results are kept under (plan.PassedTest).
type laneRun struct {
	passed []string
}

// laneTestRuns runs the tests of the package directory pkg a lane named, each alone in a process of its own as the
// re-test runs it (RunLaneTest), and keeps the reach of each that passed, which the landing records under the commit it
// lands as (recordReaches), as the re-test keeps its own: every lane test leaves a record of what it executed, which one
// rule over records reads (one-rule-decides-what-runs/lane-tests-recorded). The tests that run in parallel
// (repoanalysis.ParallelTests) run side by side, as many at once as go test runs a package's parallel tests
// (GOMAXPROCS), and the rest one at a time after them: the web UI lane had run its 168 browser tests one after another,
// 6 min 49 s to 8 min 4 s on 8 of 11 code landings (SQA-714). A test that declared itself inapplicable here neither
// passes nor fails the lane; the first other failure refuses it, by the tests that failed, and ends the tests beside it,
// whose ending is no failure of theirs. Where the lane's tests share a runtime, each test is handed the one of the place
// it runs in (laneRuntimes); a runtime that cannot start fails the lane as a test does.
func (l *landing) laneTestRuns(ctx context.Context, run CycleLane, environment []string, pkg string, tests []string, runtimes *laneRuntimes) (laneRun, error) {
	module := gomodule.Declared(l.stageRoot())
	known, err := plan.ReadTestReach(l.home)
	if err != nil {
		return laneRun{}, err
	}
	parallel, err := parallelTests(l.stageRoot(), pkg)
	if err != nil {
		return laneRun{}, err
	}
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	var (
		mu      sync.Mutex
		ran     laneRun
		failure error
	)
	one := func(test string, place int) {
		key := plan.PassedTest(module+"/"+strings.TrimPrefix(pkg, "./"), test)
		handed, startup, err := runtimes.at(ctx, place)
		var tested LaneTestRun
		if err == nil {
			tested, err = RunLaneTest(ctx, LaneTest{Root: l.stageRoot(), Module: module, Scratch: l.scratch, Lane: run, Package: pkg, Test: test, Reads: true,
				Environment: l.commandEnvironment(l.stageRoot(), append(slices.Clone(environment), handed...)), Spawns: plan.StillSpawns(l.stageRoot(), pkg, known[key]),
				Options: testevidence.GoTestOptions{Tests: testProgress(l.Log, run.Name)}})
			if run.Name == "webui" {
				tested.Browser.Startup = startup
			}
		}
		mu.Lock()
		defer mu.Unlock()
		switch {
		case failure != nil:
			return
		case err != nil && !errors.Is(err, testevidence.ErrInapplicable):
			failure = err
			if summary := testevidence.Failures(tested.Report); summary != "" {
				failure = errors.New(testevidence.FailedTests + summary)
			}
			cancel(failure)
			return
		}
		passed, _, _ := plan.ReportResults(tested.Report)
		ran.passed = append(ran.passed, passed...)
		if module == "" || !slices.Contains(passed, key) {
			return
		}
		if tested.ReachErr != nil {
			fmt.Fprintf(l.Log, "land: what %s executed is not read, so its pass keeps the machine it ran on alone: %v\n", key, tested.ReachErr)
		}
		if tested.ReadsErr != nil {
			failure = fmt.Errorf("cannot keep the runtime reads of %s: %w", key, tested.ReadsErr)
			cancel(failure)
			return
		}
		l.keepLanePass(key, run.Name, tested)
	}
	sideBySide(ctx, tests, parallel, runtime.GOMAXPROCS(0), one)
	return ran, failure
}

// sideBySide runs each of tests by run: those parallel names width at a time, in their order, and then the rest one at a
// time, starting none once ctx ends. Each runs in one of width places, which no two tests hold at once, and run is told
// which; the tests one at a time run in the first.
func sideBySide(ctx context.Context, tests, parallel []string, width int, run func(test string, place int)) {
	places := make(chan int, width)
	for place := range width {
		places <- place
	}
	var group sync.WaitGroup
	for _, test := range tests {
		if slices.Contains(parallel, test) && ctx.Err() == nil {
			place := <-places
			group.Go(func() { defer func() { places <- place }(); run(test, place) })
		}
	}
	group.Wait()
	for _, test := range tests {
		if !slices.Contains(parallel, test) && ctx.Err() == nil {
			run(test, 0)
		}
	}
}

// laneRuntimes are the runtimes a run of a lane whose tests share one (lane.shared) starts: one for each place its tests
// run side by side in (sideBySide), started as a test first runs there and kept for every test that runs there after it,
// in each of the run's packages. A runtime so serves one test at a time, as one a test started for itself did: one
// browser serving 32 pages at once ran the webui lane in 171 s against 154 s, its main thread busy throughout, where
// one for each place starts 32 browsers in place of 184 (SQA-760). None, for a lane whose tests share nothing.
type laneRuntimes struct {
	start   func(context.Context) (laneRuntime, error)
	mu      sync.Mutex
	started map[int]laneRuntime
}

const runtimeSetup = "the runtime the lane's tests share"

// at is the environment that hands the test running in place the runtime of that place, which it starts where none
// runs there yet; nothing where the lane's tests share none.
func (runtimes *laneRuntimes) at(ctx context.Context, place int) ([]string, time.Duration, error) {
	var startup time.Duration
	if runtimes == nil {
		return nil, 0, nil
	}
	runtimes.mu.Lock()
	held, running := runtimes.started[place]
	runtimes.mu.Unlock()
	// A place is held by one test at a time, so no other starts its runtime meanwhile, and places start theirs at once.
	if !running {
		begin := time.Now()
		started, err := runtimes.start(ctx)
		startup = time.Since(begin)
		if err != nil {
			return nil, startup, fmt.Errorf("%s: %w", runtimeSetup, err)
		}
		runtimes.mu.Lock()
		runtimes.started[place] = started
		runtimes.mu.Unlock()
		held = started
	}
	return []string{held.Environment()}, startup, nil
}

// end ends every runtime the run started, and says in log, for a run that failed, what each wrote.
func (runtimes *laneRuntimes) end(failed bool, log io.Writer, name string) error {
	if runtimes == nil {
		return nil
	}
	runtimes.mu.Lock()
	defer runtimes.mu.Unlock()
	var ended error
	for place, started := range runtimes.started {
		if output := started.Output(); failed && output != "" {
			fmt.Fprintf(log, "land: lane %s's shared runtime in place %d wrote: %s\n", name, place, output)
		}
		ended = errors.Join(ended, started.Close())
	}
	runtimes.started = nil
	return ended
}

// parallelTests are the tests of the package directory pkg, in the checkout at root, that run in parallel
// (repoanalysis.ParallelTests), read from every test file of the package.
func parallelTests(root, pkg string) ([]string, error) {
	files, err := filepath.Glob(filepath.Join(root, filepath.FromSlash(strings.TrimPrefix(pkg, "./")), "*_test.go"))
	if err != nil {
		return nil, err
	}
	var parallel []string
	for _, file := range files {
		source, err := os.ReadFile(file)
		if err != nil {
			return nil, err
		}
		tests, err := repoanalysis.ParallelTests(string(source))
		if err != nil {
			return nil, fmt.Errorf("%s: %w", file, err)
		}
		parallel = append(parallel, tests...)
	}
	return parallel, nil
}

// Wall reports only the named test's elapsed time. Package and child
// times can overlap it. Missing or ambiguous measurements stay unknown.
func (r LaneTestRun) Wall(key string) time.Duration {
	for _, execution := range r.Report.TestCosts() {
		if execution.Elapsed != nil && plan.PassedTest(execution.Package, execution.Name) == key {
			return time.Duration(*execution.Elapsed * float64(time.Second))
		}
	}
	return 0
}

// keepLanePass retains the same per-test evidence for the gate's lanes
// and for a verifier that ran a complete lane test.
func (l *landing) keepLanePass(key, lane string, result LaneTestRun) {
	l.reachMu.Lock()
	defer l.reachMu.Unlock()
	if l.reaches == nil {
		l.reaches = map[string]plan.ExecutedReach{}
	}
	if l.verified == nil {
		l.verified = map[string]plan.TestResult{}
	}
	l.reaches[key] = result.Reach
	l.verified[key] = plan.TestResult{Lane: lane, Reads: result.Reads, Ended: time.Now(), Wall: result.Wall(key), Browser: result.Browser}
}

// recordReaches records, in the trunk's record, what each lane test the landing passed executed, under landed, the
// commit it landed as.
func (l *landing) recordReaches(landed string) error {
	l.reachMu.Lock()
	defer l.reachMu.Unlock()
	reaches := make(map[string]plan.ExecutedReach, len(l.reaches))
	for key, reach := range l.reaches {
		reach.Commit = landed
		reaches[key] = reach
	}
	return plan.RecordTestReaches(l.home, reaches)
}

// dataReads are the paths of the data root at base a test's binary opened or looked at, as its test log says, read from
// the package's folder, each by what its pass holds it by: what it opened by what it read (plan.DataReadDigest), a
// folder by its listing, and what it only looked at by that look (plan.LookedReadDigest), a folder as one (SQA-745).
func dataReads(base, packageDir, testLog string) (map[string]string, error) {
	logged, err := testlog.Read(testLog, packageDir)
	if err != nil {
		return nil, fmt.Errorf("the test's log of what it read: %w", err)
	}
	reads := map[string]string{}
	for path := range logged.Opened {
		if plan.IsDataRead(base, path) {
			reads[path] = plan.DataReadDigest(path)
		}
	}
	for path := range logged.Looked {
		if _, opened := reads[path]; !opened && plan.IsDataRead(base, path) {
			reads[path] = plan.LookedReadDigest(path)
		}
	}
	return reads, nil
}
