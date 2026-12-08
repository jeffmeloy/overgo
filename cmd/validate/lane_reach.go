package main

import (
	"context"
	"fmt"
	"io"
	"slices"
	"strings"
	"time"

	"overgo/internal/landing"
	"overgo/internal/plan"
)

// testKey is how a test of a lane's package, as its arguments name the package, is kept (plan.PassedTest), and, with no
// package, how a lane run whole named test is kept (plan.LaneTest).
func testKey(pkg, test string) string {
	if pkg == "" {
		return plan.LaneTest(test)
	}
	return plan.PassedTest(modulePrefix+strings.TrimPrefix(pkg, "./"), test)
}

// orderKept orders items using the test results kept at kept, returning items
// unchanged when kept is empty or there is at most one item.
func orderKept[T any](items []T, kept string, order func([]T, map[string]plan.TestResult) []T) []T {
	if kept == "" || len(items) <= 1 {
		return items
	}
	return order(items, plan.ReadTestResults(kept))
}

// orderSuitesOldestFinished orders cycle suites by each lane's last finished
// run record (plan.LaneTest), oldest first (never-run lanes first, preserving
// declaration order on ties), so steady landings that yield partway through do
// not starve later lanes (SQA-608).
func orderSuitesOldestFinished(suites []SelectedSuite, results map[string]plan.TestResult) []SelectedSuite {
	ordered := slices.Clone(suites)
	slices.SortStableFunc(ordered, func(a, b SelectedSuite) int {
		return results[plan.LaneTest(a.Lane)].Ended.Compare(results[plan.LaneTest(b.Lane)].Ended)
	})
	return ordered
}

// compareStepPriority puts failed records first (oldest failure first) and
// remaining records oldest-ended first (never-run zero times first).
func compareStepPriority(aFailed bool, aEnded time.Time, bFailed bool, bEnded time.Time) int {
	if aFailed != bFailed {
		if aFailed {
			return -1
		}
		return 1
	}
	return aEnded.Compare(bEnded)
}

// orderStepsOldestPackageFirst orders a lane's due package steps so failed
// packages run first (oldest failure first) and remaining packages run
// oldest-recorded first (never-run packages first, preserving declaration order
// on ties), using results from test_passes.json (SQA-627).
func orderStepsOldestPackageFirst(steps []laneStep, results map[string]plan.TestResult) []laneStep {
	type pkgGroup struct {
		pkg    int
		steps  []laneStep
		failed bool
		oldest time.Time
	}
	stepResult := func(step laneStep) plan.TestResult {
		if step.test == "" || len(step.arguments) == 0 {
			return plan.TestResult{}
		}
		return results[testKey(step.arguments[len(step.arguments)-1], step.test)]
	}
	var groups []pkgGroup
	indexByPkg := map[int]int{}
	for _, step := range steps {
		idx, ok := indexByPkg[step.pkg]
		if !ok {
			idx = len(groups)
			indexByPkg[step.pkg] = idx
			groups = append(groups, pkgGroup{pkg: step.pkg})
		}
		groups[idx].steps = append(groups[idx].steps, step)
	}
	for i := range groups {
		slices.SortStableFunc(groups[i].steps, func(a, b laneStep) int {
			ra, rb := stepResult(a), stepResult(b)
			return compareStepPriority(ra.Failed, ra.Ended, rb.Failed, rb.Ended)
		})
		head := stepResult(groups[i].steps[0])
		groups[i].failed = head.Failed
		groups[i].oldest = head.Ended
	}
	slices.SortStableFunc(groups, func(a, b pkgGroup) int {
		return compareStepPriority(a.failed, a.oldest, b.failed, b.oldest)
	})
	ordered := make([]laneStep, 0, len(steps))
	for _, group := range groups {
		ordered = append(ordered, group.steps...)
	}
	return ordered
}

// reachedSuites are the lanes a re-test runs (landing.RetestLanes), as a run at a commit due runs them (lanes-record):
// a lane run test by test takes each test whose last result kept at kept is not a pass current at root's HEAD, and a
// lane run whole runs unless its own is; it says on output each lane it leaves out. What the landings put off is owed
// so, by the same rule, recorded nowhere else (retest-every-lane): a yield had restarted put-off lanes whole (SQA-650),
// a pass at any commit but HEAD had not counted (SQA-668), and a put-off lane had been read from a record the gate
// never wrote (SQA-680).
func reachedSuites(ctx context.Context, output io.Writer, root, kept string) ([]SelectedSuite, error) {
	results := plan.ReadTestResults(kept)
	current := landing.CurrentTests(ctx, root, kept, results)
	var suites []SelectedSuite
	for _, suite := range suitesOf(landing.RetestLanes(root, kept)) {
		lane := suite.Lane
		if len(suite.Each) == 0 && current(lane, "", testKey("", lane)) {
			fmt.Fprintf(output, "validate -run: cycle lane %s passed at a commit since which nothing it reads changed\n", lane)
			continue
		}
		suite.Current = func(pkg, test string) bool { return current(lane, pkg, testKey(pkg, test)) }
		suites = append(suites, suite)
	}
	return orderSuitesOldestFinished(suites, results), nil
}
