package landing

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	"overgo/internal/clioptions"
	"overgo/internal/plan"
	"overgo/internal/processcontrol"
	"overgo/internal/testevidence"
)

// LaneTest is one test of a lane's package run alone, as the gate's lanes and the re-test run each (RunLaneTest): the
// checkout it runs in, the module whose coverage records what it executed (none where nothing keeps that), where its
// profile is made, its lane, its package (./directory) and test, none running the tests of the package the lane names,
// as where they cannot be read, the environment it runs in, whether its last kept reach started a process, and what
// watches its run.
type LaneTest struct {
	Root, Module, Scratch string
	Lane                  CycleLane
	Package, Test         string
	Environment           []string
	Spawns                bool
	Options               testevidence.GoTestOptions
}

// LaneTestRun is how a lane test ran: go test's report, and what it executed where its module was covered, or why
// that is not known.
type LaneTestRun struct {
	Report   testevidence.GoTestReport
	Reach    plan.ExecutedReach
	ReachErr error
}

// RunLaneTest runs test by its lane's command (CycleLane.Run) under go test's events, covering its module where one is
// given (plan.CoveredRun), and judges it as every lane test is judged (testevidence.RequiredPass): nil for a pass,
// wrapping testevidence.ErrInapplicable where the tests it selects only declared themselves inapplicable here, and a
// failure, an unfinished test or a skip that declares no reason otherwise. The gate's lanes and the re-test run their
// tests through it alike, keeping what it gives each their own way (one-lane-kind/one-runner): the re-test had parsed
// its own step's arguments back to judge them, and the gate had read go test's exit alone.
func RunLaneTest(ctx context.Context, test LaneTest) (LaneTestRun, error) {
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
	report, err := testevidence.RunGoTestCommand(ctx, processcontrol.Command{Path: "go", Args: covered.Arguments, Dir: test.Root, Env: test.Environment}, options)
	selected := func(name string) bool { return strings.HasPrefix(name, test.Lane.TestPrefix) }
	if test.Test != "" {
		selected = func(name string) bool { return name == test.Test }
	}
	ran := LaneTestRun{Report: report, ReachErr: errors.New("no module is covered")}
	if test.Module != "" && test.Test != "" {
		ran.Reach, ran.ReachErr = covered.Reach()
	}
	verdict := testevidence.RequiredPass(report, []string{test.Package}, selected)
	if err != nil && errors.Is(verdict, testevidence.ErrInapplicable) {
		// A process that failed is a failure, whatever its declared skips say.
		verdict = nil
	}
	return ran, errors.Join(err, verdict)
}

// laneRun is what a lane's run passed: the tests, by the keys their results are kept under (plan.PassedTest).
type laneRun struct {
	passed []string
}

// laneTestRuns runs the tests of the package directory pkg a card lane named, each alone as the re-test runs it
// (RunLaneTest), and keeps the reach of each that passed, which the landing records under the commit it lands as
// (recordReaches), as the re-test keeps its own: every lane test leaves a record of what it executed, which one rule
// over records reads (one-rule-decides-what-runs/lane-tests-recorded). A test that declared itself inapplicable here
// neither passes nor fails the lane, and any other failure refuses it, by the tests that failed.
func (l *landing) laneTestRuns(ctx context.Context, run CycleLane, environment []string, pkg string, tests []string) (laneRun, error) {
	module := ModulePath(l.stageRoot())
	known, err := plan.ReadTestReach(cmp.Or(l.trunk, l.Repo))
	if err != nil {
		return laneRun{}, err
	}
	var ran laneRun
	for _, test := range tests {
		key := plan.PassedTest(module+"/"+strings.TrimPrefix(pkg, "./"), test)
		tested, err := RunLaneTest(ctx, LaneTest{Root: l.stageRoot(), Module: module, Scratch: l.scratch, Lane: run, Package: pkg, Test: test,
			Environment: l.commandEnvironment(l.stageRoot(), environment), Spawns: known[key].Spawns,
			Options: testevidence.GoTestOptions{Tests: testProgress(l.Log, run.Name)}})
		if err != nil && !errors.Is(err, testevidence.ErrInapplicable) {
			if summary := testevidence.Failures(tested.Report); summary != "" {
				return ran, errors.New(testevidence.FailedTests + summary)
			}
			return ran, err
		}
		passed, _, _ := plan.ReportResults(tested.Report)
		ran.passed = append(ran.passed, passed...)
		switch {
		case module == "" || !slices.Contains(passed, key):
		case tested.ReachErr != nil:
			fmt.Fprintf(l.Log, "land: what %s executed is not kept: %v\n", key, tested.ReachErr)
		default:
			l.keepReach(key, tested.Reach)
		}
	}
	return ran, nil
}

// keepReach keeps what the pass of the test named key executed until the landing lands; lanes beside each other keep
// theirs at once.
func (l *landing) keepReach(key string, reach plan.ExecutedReach) {
	l.reachMu.Lock()
	defer l.reachMu.Unlock()
	if l.reaches == nil {
		l.reaches = map[string]plan.ExecutedReach{}
	}
	l.reaches[key] = reach
}

// recordReaches records, at root, what each lane test the landing passed executed, under landed, the commit it landed
// as.
func (l *landing) recordReaches(root, landed string) error {
	l.reachMu.Lock()
	defer l.reachMu.Unlock()
	for _, key := range slices.Sorted(maps.Keys(l.reaches)) {
		reach := l.reaches[key]
		reach.Commit = landed
		if err := plan.RecordTestReach(root, key, reach); err != nil {
			return err
		}
	}
	return nil
}
