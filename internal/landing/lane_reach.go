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

// laneRun is what a lane's run passed: the tests, by the keys their results are kept under (plan.PassedTest).
type laneRun struct {
	passed []string
}

// laneTestRuns runs the tests of the package directory pkg a card lane named, each in a go test of its own as the
// re-test runs it (run's Run, under the coverage of the whole module where it can see what the test runs, plan.CoveredRun),
// judged as the re-test judges it (testevidence.RequiredPass: a failure, an unfinished test or a skip that declares no
// reason refuses the lane, and a test that declared itself inapplicable here neither passes nor fails it), and keeps the
// reach of each that passed, which the landing records under the commit it lands as (recordReaches), as the re-test
// runner keeps its own: every lane test leaves a record of what it executed, which one rule over records reads
// (one-rule-decides-what-runs/lane-tests-recorded). The gate had read go test's exit alone, so a skip the re-test
// failed passed the gate.
func (l *landing) laneTestRuns(ctx context.Context, run CycleLane, environment []string, pkg string, tests []string) (laneRun, error) {
	module, known := ModulePath(l.stageRoot()), plan.ReadTestReach(cmp.Or(l.trunk, l.Repo))
	var ran laneRun
	for _, test := range tests {
		key := plan.PassedTest(module+"/"+strings.TrimPrefix(pkg, "./"), test)
		covered := plan.NewCoveredRun(l.stageRoot(), module, l.scratch, run.Run(pkg, test), pkg, test, known[key].Spawns)
		report, err := testevidence.RunGoTestCommand(ctx, processcontrol.Command{
			Path: "go", Args: covered.Arguments, Dir: l.stageRoot(), Env: l.commandEnvironment(l.stageRoot(), environment),
		}, testevidence.GoTestOptions{DiagnosticBytes: clioptions.DiagnosticTailBytes, Tests: testProgress(l.Log, run.Name)})
		verdict := errors.Join(err, testevidence.RequiredPass(report, []string{pkg}, func(name string) bool { return name == test }))
		if verdict != nil && (err != nil || !errors.Is(verdict, testevidence.ErrInapplicable)) {
			covered.Close()
			if summary := testevidence.Failures(report); summary != "" {
				return ran, errors.New(testevidence.FailedTests + summary)
			}
			return ran, verdict
		}
		passed, _, _ := plan.ReportResults(report)
		ran.passed = append(ran.passed, passed...)
		if module != "" && slices.Contains(passed, key) {
			if reach, reachErr := covered.Reach(); reachErr == nil {
				l.keepReach(key, reach)
			} else {
				fmt.Fprintf(l.Log, "land: what %s executed is not kept: %v\n", key, reachErr)
			}
		}
		covered.Close()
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
