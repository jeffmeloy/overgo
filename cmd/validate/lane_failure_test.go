package main

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/processlock"
	"overgo/internal/testcheck"
)

// TestALaneStopsAtItsFirstFailingTest verifies SQA-618: a lane records earlier
// passes and the failing test immediately (in both measurement_run.json and
// test_passes.json), stops before running subsequent tests, packages, or lanes,
// and inherits no measurement-run variable inside the lane's own tests.
func TestALaneStopsAtItsFirstFailingTest(t *testing.T) {
	root, head := fixtureRepository(t)
	write := func(name, content string) { testcheck.WriteTextFile(t, root, name, content, 0o600) }
	write("go.mod", "module lanefixture\n\ngo 1.26\n")
	write("alpha/alpha_test.go", "package alpha\n\nimport (\n\t\"os\"\n\t\"testing\"\n)\n\n"+
		"func TestEarlierPasses(t *testing.T) {\n\tif os.Getenv(\""+clioptions.MeasurementRunEnvironment+"\") != \"\" {\n\t\tt.Fatal(\"the lane's test was given the run record\")\n\t}\n}\n"+
		"func TestFails(t *testing.T) { t.Fatal(\"the answer is 5, want 4\") }\n")
	write("beta/beta_test.go", "package beta\n\nimport \"testing\"\n\nfunc TestShouldNotRun(t *testing.T) { t.Fatal(\"beta ran after alpha failed\") }\n")
	write("gamma/gamma_test.go", "package gamma\n\nimport \"testing\"\n\nfunc TestLaterLaneShouldNotRun(t *testing.T) { t.Fatal(\"gamma lane ran after models failed\") }\n")
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	record := filepath.Join(t.TempDir(), "measurement_run.json")
	started := time.Now()
	running := plan.MeasurementRun{Commit: "measured", Process: os.Getpid(), Started: started, Phases: []plan.MeasurementPhase{
		{Name: "preflight", Started: started, Ended: started, Passed: true}, {Name: "lanes", Started: started},
	}}
	testcheck.NoError(t, jsonfile.Write(record, running, clioptions.PrivateFileMode))
	// Serial: the process environment names the run record, as the loop names it to validate, and the lane's own tests
	// must not inherit it (testEnvironment); the run reads it from its context, as run reads it once.
	t.Setenv(clioptions.MeasurementRunEnvironment, record)

	kept := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), kept))(t)
	suites := Plan{
		LanesKept: trunk,
		Suites: []landing.CycleLane{
			{
				Name:    "models",
				Command: []string{"test", "-count=1", "-p=1"}, Packages: []string{"./alpha", "./beta"},
			},
			{
				Name:    "later",
				Command: []string{"test", "-count=1"}, Packages: []string{"./gamma"},
			},
		},
	}
	var output bytes.Buffer
	head = commitFixture(t, root, "the fixture's packages")
	err := executeRun(withRecords(t.Context(), runRecords{record: record}), &output, root, "C:/stores/selected", nil, suites, scopeLanes)
	reported := output.String()
	if err == nil || !strings.Contains(err.Error(), "TestFails") {
		t.Fatalf("executeRun = %v; want failure naming TestFails\n%s", err, reported)
	}
	if !strings.Contains(reported, "validate -run: lanefixture/alpha TestFails failed:") || !strings.Contains(reported, "the answer is 5, want 4") {
		t.Fatalf("the failing test was not reported with its output:\n%s", reported)
	}
	if strings.Contains(reported, "TestShouldNotRun") || strings.Contains(reported, "TestLaterLaneShouldNotRun") {
		t.Fatalf("tests after the first failure still ran:\n%s", reported)
	}
	if !strings.Contains(reported, "cycle lane later does not run: stopped at first failing test") {
		t.Fatalf("later lane was not reported stopped on earlier failure:\n%s", reported)
	}
	results := testcheck.Must(plan.ReadTestResults(trunk))(t)
	if pass := results["lanefixture/alpha TestEarlierPasses"]; pass.Commit != head || pass.Failed {
		t.Fatalf("earlier pass was not preserved: %+v", results)
	}
	if fail := results["lanefixture/alpha TestFails"]; fail.Commit != head || !fail.Failed {
		t.Fatalf("failing test was not recorded failed: %+v", results)
	}
	var keptRun plan.MeasurementRun
	testcheck.NoError(t, jsonfile.Decode(record, &keptRun))
	if lanes := keptRun.Phases[1]; !slices.Equal(lanes.Failed, []string{"lanefixture/alpha TestFails"}) || len(keptRun.Phases[0].Failed) != 0 {
		t.Fatalf("the run record's phases = %+v, want the failed test in the running lanes phase alone", keptRun.Phases)
	}
	if report := keptRun.Report(); !strings.Contains(report, "lanes running since") || !strings.Contains(report, "failed: lanefixture/alpha TestFails") {
		t.Fatalf("the run reads %q", report)
	}
}

// TestStepsAfterTheFailureAreNotBroken holds a lane that stops at its first failing test to failing on that test
// alone (SQA-747): the steps after it, in its package and the next, did not run and are no failure of their own, where
// each had kept its "did not run" verdict and been joined to the lane's error, 294 such lines at a03e880db3a7, which
// evicted the failing test from the re-test's record. The lane is kept failed, not yielded.
func TestStepsAfterTheFailureAreNotBroken(t *testing.T) {
	t.Parallel()
	root, _ := fixtureRepository(t)
	write := func(name, content string) { testcheck.WriteTextFile(t, root, name, content, 0o600) }
	write("go.mod", "module lanefixture\n\ngo 1.26\n")
	write("alpha/alpha_test.go", "package alpha\n\nimport \"testing\"\n\n"+
		"func TestEarlierPasses(t *testing.T) {}\n"+
		"func TestFails(t *testing.T) { t.Fatal(\"the answer is 5, want 4\") }\n"+
		"func TestLaterInItsPackage(t *testing.T) {}\n")
	write("beta/beta_test.go", "package beta\n\nimport \"testing\"\n\nfunc TestInTheNextPackage(t *testing.T) {}\n")
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	kept := t.TempDir()
	trunk := testcheck.Must(processlock.TrunkOf(t.Context(), kept))(t)
	lanes := Plan{LanesKept: trunk, Suites: []landing.CycleLane{
		{Name: "models", Command: []string{"test", "-count=1", "-p=1"}, Packages: []string{"./alpha", "./beta"}},
	}}
	var output bytes.Buffer
	commitFixture(t, root, "the fixture's packages")
	err := executeRun(t.Context(), &output, root, "C:/stores/selected", nil, lanes, scopeLanes)
	reported := output.String()
	if err == nil || !strings.Contains(err.Error(), "TestFails") {
		t.Fatalf("executeRun = %v; want a failure naming TestFails\n%s", err, reported)
	}
	for _, unrun := range []string{"did not run", "TestLaterInItsPackage", "TestInTheNextPackage"} {
		if strings.Contains(err.Error(), unrun) {
			t.Fatalf("the lane's error holds %q, a step it did not run, beside its failure:\n%v", unrun, err)
		}
	}
	if !strings.Contains(reported, "cycle lane models stops at its first failing test TestFails; 2 of its tests after it do not run") {
		t.Fatalf("the lane did not say what its failure left unrun:\n%s", reported)
	}
	results := testcheck.Must(plan.ReadTestResults(trunk))(t)
	if lane := results[plan.LaneTest("models")]; !lane.Failed || lane.Yielded {
		t.Fatalf("the lane is kept as %+v; want it failed, not yielded", lane)
	}
	for _, unrun := range []string{"lanefixture/alpha TestLaterInItsPackage", "lanefixture/beta TestInTheNextPackage"} {
		if result, found := results[unrun]; found {
			t.Fatalf("%s, which did not run, is kept as %+v", unrun, result)
		}
	}
}

// TestAnEndedTestIsLoggedAsItEnds ends a lane's test command from outside as a tree's bound ends one, so go test
// reports no result for its running test (lanes-ended): the test is reported as failed the moment its
// process ends, with how it ended, and recorded in the run, where ten tests the run at f46760944 ended at its bound
// reached the lanes log only in the run's summary, 8h32m after the run began.
func TestAnEndedTestIsLoggedAsItEnds(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	write := func(name, content string) { testcheck.WriteTextFile(t, root, name, content, 0o600) }
	write("go.mod", "module lanefixture\n\ngo 1.26\n")
	write("ran/ran_test.go", "package ran\n\nimport \"testing\"\n\nfunc TestRuns(t *testing.T) {}\n")
	write("ended/ended_test.go", `package ended

import (
	"os"
	"os/signal"
	"strconv"
	"testing"
)

func init() {
	if err := os.WriteFile("pid", []byte(strconv.Itoa(os.Getpid())), 0600); err != nil {
		panic(err)
	}
}

func TestEndsItsRun(t *testing.T) {
	ctx, stop := signal.NotifyContext(t.Context(), os.Interrupt)
	defer stop()
	<-ctx.Done()
}
`)
	testcheck.Must(processlock.StateIgnore.Place(root))(t)
	record := filepath.Join(t.TempDir(), "measurement_run.json")
	started := time.Now()
	testcheck.NoError(t, jsonfile.Write(record, plan.MeasurementRun{Commit: "measured", Process: os.Getpid(), Started: started,
		Phases: []plan.MeasurementPhase{{Name: "lanes", Started: started}}}, clioptions.PrivateFileMode))

	// End just the supervised command tree when the run observes the test.
	// The run itself stays live to record a failure, not an interruption.
	run, release := stoppable(withRecords(t.Context(), runRecords{record: record}))
	defer release()
	command, cancel := context.WithCancel(run)
	defer cancel()
	output := &stopOn{needle: "run\tlanefixture/ended\tTestEndsItsRun", stop: func(error) { cancel() }}
	_, err := acquire(command, output, root, "go", []string{"test", "-count=1", "-p=1", "-timeout=0", "./ran", "./ended"})
	reported := output.said.String()
	if !errors.Is(err, context.Canceled) || run.Err() != nil || !strings.Contains(reported, "fail\tlanefixture/ended\tTestEndsItsRun\t") ||
		!strings.Contains(reported, "validate -run: lanefixture/ended TestEndsItsRun ended without its result: ") {
		t.Fatalf("a test whose process ended without its result ended the lane with %v, said as:\n%s", err, reported)
	}
	if !strings.Contains(reported, "pass\tlanefixture/ran\t") {
		t.Fatalf("the package that ran was not reported:\n%s", reported)
	}
	var kept plan.MeasurementRun
	testcheck.NoError(t, jsonfile.Decode(record, &kept))
	if !slices.Equal(kept.Phases[0].Failed, []string{"lanefixture/ended TestEndsItsRun"}) {
		t.Fatalf("the run record's lanes phase = %+v, want the ended test failed", kept.Phases[0])
	}
	written := testcheck.Must(os.ReadFile(filepath.Join(root, "ended", "pid")))(t)
	pid := testcheck.Must(strconv.Atoi(string(written)))(t)
	if processcontrol.ProcessAlive(pid) {
		t.Fatalf("ended.test (pid %d) still runs after the command ended", pid)
	}
}

// stopOn is the output of a run that stops the run (stop, with the cause SIGTERM gives a run, processcontrol.SignalError)
// once the run has said needle, as the lead's SIGTERM stopped the re-test once go test had said
// TestUMT5EncodesOnTheCardAsTheHostDoes runs (SQA-801); it keeps all the run said.
type stopOn struct {
	mu     sync.Mutex
	said   strings.Builder
	needle string
	stop   context.CancelCauseFunc
}

// Write keeps what the run says and stops the run once it has said the needle.
func (output *stopOn) Write(said []byte) (int, error) {
	output.mu.Lock()
	defer output.mu.Unlock()
	output.said.Write(said)
	if strings.Contains(output.said.String(), output.needle) {
		output.stop(processcontrol.SignalError{Signal: syscall.SIGTERM})
	}
	return len(said), nil
}

// TestAnInterruptedLaneTestRecordsNoFailure holds the re-test's lanes to SQA-801: a run stopped by SIGTERM while a lane
// test runs, after go test has said it runs, keeps that test unfinished: its earlier result and reach stay as they were,
// nothing is recorded failed in the results or the run record, its lane is kept yielded, and no lane after it runs, while
// the test that passed before the stop keeps its pass and its reach. A test that failed by its own assertion before the
// stop, and one whose binary its own signal ended while the run ran, stay failures. A pass at the next run replaces the
// failure such a stop had kept, with what the test executed.
func TestAnInterruptedLaneTestRecordsNoFailure(t *testing.T) {
	t.Parallel()
	// lanes runs a lane models over ./alpha and a lane later over ./gamma in a fixture whose alpha tests are tests, with
	// results and reaches seeded before, under a run record, stopping the run once its output says stopAt (none: never),
	// and returns the run's error, its output, the run record, and the results and reaches kept after.
	type ran struct {
		err      error
		said     string
		run      plan.MeasurementRun
		head     string
		results  map[string]plan.TestResult
		reaches  map[string]plan.TestReach
		previous string
	}
	lanes := func(t *testing.T, tests string, seed func(trunk processlock.Trunk, previous string), stopAt string) ran {
		t.Helper()
		root, previous := fixtureRepository(t)
		write := func(name, content string) { testcheck.WriteTextFile(t, root, name, content, 0o600) }
		write("go.mod", "module lanefixture\n\ngo 1.26\n")
		write("alpha/alpha.go", "package alpha\n\n// Value is the code the fixture's tests execute.\nfunc Value() int { return 4 }\n")
		write("alpha/alpha_test.go", "package alpha\n\nimport (\n\t\"os\"\n\t\"syscall\"\n\t\"testing\"\n\t\"time\"\n)\n\n"+
			"var _, _, _ = os.Getpid, syscall.Kill, time.Sleep\n\n"+tests)
		write("gamma/gamma_test.go", "package gamma\n\nimport \"testing\"\n\nfunc TestLaterLane(t *testing.T) {}\n")
		testcheck.Must(processlock.StateIgnore.Place(root))(t)
		trunk := testcheck.Must(processlock.TrunkOf(t.Context(), t.TempDir()))(t)
		seed(trunk, previous)
		record := filepath.Join(t.TempDir(), "measurement_run.json")
		started := time.Now()
		testcheck.NoError(t, jsonfile.Write(record, plan.MeasurementRun{Commit: "measured", Process: os.Getpid(), Started: started,
			Phases: []plan.MeasurementPhase{{Name: "lanes", Started: started}}}, clioptions.PrivateFileMode))
		head := commitFixture(t, root, "the fixture's packages")
		ctx, stop := context.WithCancelCause(withRecords(t.Context(), runRecords{record: record}))
		defer stop(nil)
		output := &stopOn{needle: cmp.Or(stopAt, "\x00never"), stop: stop}
		suites := Plan{LanesKept: trunk, Suites: []landing.CycleLane{
			{Name: "models", Command: []string{"test", "-count=1"}, Packages: []string{"./alpha"}},
			{Name: "later", Command: []string{"test", "-count=1"}, Packages: []string{"./gamma"}},
		}}
		err := executeRun(ctx, output, root, "C:/stores/selected", nil, suites, scopeLanes)
		output.mu.Lock()
		got := ran{err: err, said: output.said.String(), head: head, previous: previous}
		output.mu.Unlock()
		testcheck.NoError(t, jsonfile.Decode(record, &got.run))
		got.results = testcheck.Must(plan.ReadTestResults(trunk))(t)
		got.reaches = testcheck.Must(plan.ReadTestReach(trunk))(t)
		return got
	}
	// Results are kept by the package go test names, and reaches as the run's steps name it (testKey).
	const (
		earlier = "lanefixture/alpha TestEarlierPasses"
		blocks  = "lanefixture/alpha TestStoppedWhileItRuns"
	)
	earlierReach, blocksReach := testKey("./alpha", "TestEarlierPasses"), testKey("./alpha", "TestStoppedWhileItRuns")
	seeded := "alpha/alpha.go Value"
	machine := plan.MachineIdentity()
	executed := func(reach plan.TestReach) []string { return slices.Collect(reach.Functions()) }

	t.Run("stopped while a test runs", func(t *testing.T) {
		t.Parallel()
		// What the test executed and how it ended at the commit before: a pass, which the stop must leave as it was.
		passedBefore := time.Now().Add(-time.Hour).Round(0)
		got := lanes(t, "func TestEarlierPasses(t *testing.T) { _ = Value() }\n\nfunc TestStoppedWhileItRuns(t *testing.T) { time.Sleep(time.Hour) }\n",
			func(trunk processlock.Trunk, previous string) {
				testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{blocks: {Commit: previous, Lane: "models", Ended: passedBefore}}))
				testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{blocksReach: {Commit: previous, Machine: machine, Functions: []string{seeded}}}))
			}, "run\tlanefixture/alpha\tTestStoppedWhileItRuns")
		if !errors.Is(got.err, processcontrol.ErrIncompleteRun) || errors.Is(got.err, errStoppedAfterFailure) || strings.Contains(fmt.Sprint(got.err), "failed") {
			t.Errorf("the stopped run ended %v; want it incomplete, naming no failure\n%s", got.err, got.said)
		}
		for key, result := range got.results {
			if result.Failed {
				t.Errorf("%s is kept failed after the stop: %+v", key, result)
			}
		}
		if blocked := got.results[blocks]; blocked.Failed || blocked.Commit != got.previous || !blocked.Ended.Equal(passedBefore) {
			t.Errorf("the test the stop interrupted is kept as %+v; want its pass at %.12s as it was", blocked, got.previous)
		}
		if reach := got.reaches[blocksReach]; reach.Commit != got.previous || !slices.Equal(executed(reach), []string{seeded}) {
			t.Errorf("the interrupted test's reach is %+v naming %v; want the reach kept at %.12s naming %s", reach, executed(reach), got.previous, seeded)
		}
		if pass := got.results[earlier]; pass.Failed || pass.Commit != got.head {
			t.Errorf("the test that passed before the stop is kept as %+v; want its pass at %.12s", pass, got.head)
		}
		if reach := got.reaches[earlierReach]; reach.Commit != got.head || len(executed(reach)) == 0 {
			t.Errorf("the test that passed before the stop kept the reach %+v; want what it executed at %.12s", reach, got.head)
		}
		if lane := got.results[plan.LaneTest("models")]; lane.Failed || !lane.Yielded {
			t.Errorf("the stopped lane is kept as %+v; want it yielded, not failed", lane)
		}
		if lane, found := got.results[plan.LaneTest("later")]; found || strings.Contains(got.said, "run\tlanefixture/gamma") {
			t.Errorf("the lane after the stop ran, kept as %+v:\n%s", lane, got.said)
		}
		if failed := got.run.Phases[0].Failed; len(failed) != 0 {
			t.Errorf("the run record names %v failed; want none\n%s", failed, got.said)
		}
	})
	t.Run("a failure before the stop", func(t *testing.T) {
		t.Parallel()
		// The run is stopped as go test says the test failed: the test failed by its own assertion first.
		got := lanes(t, "func TestFails(t *testing.T) { t.Fatal(\"the answer is 5, want 4\") }\n", func(processlock.Trunk, string) {}, "fail\tlanefixture/alpha\tTestFails")
		if fail := got.results["lanefixture/alpha TestFails"]; !fail.Failed || fail.Commit != got.head {
			t.Errorf("the test that failed before the stop is kept as %+v; want it failed at %.12s\n%s", fail, got.head, got.said)
		}
		if !slices.Equal(got.run.Phases[0].Failed, []string{"lanefixture/alpha TestFails"}) {
			t.Errorf("the run record names %v failed; want the test that failed before the stop", got.run.Phases[0].Failed)
		}
	})
	t.Run("a test ended by its own signal", func(t *testing.T) {
		t.Parallel()
		// No stop: the test's binary ends by a signal it sends itself, while the run runs.
		got := lanes(t, "func TestAborts(t *testing.T) { _ = syscall.Kill(os.Getpid(), syscall.SIGABRT); time.Sleep(time.Hour) }\n", func(processlock.Trunk, string) {}, "")
		if fail := got.results["lanefixture/alpha TestAborts"]; !fail.Failed || fail.Commit != got.head {
			t.Errorf("the test its own SIGABRT ended is kept as %+v; want it failed at %.12s\n%s", fail, got.head, got.said)
		}
		if lane := got.results[plan.LaneTest("models")]; !lane.Failed || lane.Yielded {
			t.Errorf("the lane of the test its own signal ended is kept as %+v; want it failed", lane)
		}
		if !slices.Equal(got.run.Phases[0].Failed, []string{"lanefixture/alpha TestAborts"}) {
			t.Errorf("the run record names %v failed; want the test its own signal ended", got.run.Phases[0].Failed)
		}
	})
	t.Run("a pass replaces a stop's failure", func(t *testing.T) {
		t.Parallel()
		// The record the stop at 11:48:32 left: the test failed, with a reach naming the machine alone.
		got := lanes(t, "func TestStoppedWhileItRuns(t *testing.T) { _ = Value() }\n", func(trunk processlock.Trunk, previous string) {
			testcheck.NoError(t, plan.RecordEachTestResult(trunk, map[string]plan.TestResult{blocks: {Commit: previous, Lane: "models", Failed: true, Ended: time.Now()}}))
			testcheck.NoError(t, plan.RecordTestReaches(trunk, map[string]plan.ExecutedReach{blocksReach: {Commit: previous, Machine: machine}}))
		}, "")
		if pass := got.results[blocks]; pass.Failed || pass.Commit != got.head {
			t.Errorf("the test that passed is kept as %+v; want its pass at %.12s\n%s", pass, got.head, got.said)
		}
		if reach := got.reaches[blocksReach]; reach.Commit != got.head || !slices.Contains(executed(reach), seeded) {
			t.Errorf("the test that passed kept the reach %+v naming %v; want what it executed at %.12s", reach, executed(reach), got.head)
		}
	})
}
