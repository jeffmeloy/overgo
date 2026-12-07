package main

import (
	"context"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/landing"
	"overgo/internal/plan"
)

// stillCurrent says whether a result kept under key, a test of pkg in lane, or the lane itself run whole (pkg empty),
// is a pass that is current: one whose commit's changes, as diff reads them, reach neither the package nor, for a lane
// run whole, the lane (landing.CycleLanesReached), and whose recorded external data digest matches dataDigest when
// dataDigest is non-empty (SQA-315, SQA-631). A failure, a test with no result, a changed external data root, and a
// commit whose changes diff cannot read are never current (lanes-record).
func stillCurrent(root string, results map[string]plan.TestResult, dataDigest string, diff func(base string) ([]string, error)) func(lane, pkg, key string) bool {
	reached := map[[2]string]map[string]bool{}
	return func(lane, pkg, key string) bool {
		result, held := results[key]
		if !held || result.Failed || result.Yielded || result.Commit == "" {
			return false
		}
		if dataDigest != "" && result.DataDigest != dataDigest {
			return false
		}
		at := [2]string{result.Commit, lane}
		packages, read := reached[at]
		if !read {
			paths, err := diff(result.Commit)
			lanes, reachErr := landing.CycleLanesReached(root, map[string][]string{lane: paths})
			if err == nil && reachErr == nil {
				packages = map[string]bool{}
				// A lane the changes are not given for is returned whole, so only the lane asked about is read.
				for _, each := range lanes {
					if each.Name != lane {
						continue
					}
					packages[""] = true
					for _, arguments := range each.Each {
						packages[arguments[len(arguments)-1]] = true
					}
				}
			}
			reached[at] = packages
		}
		return packages != nil && !packages[pkg]
	}
}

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

// reachedSuites are the cycle's lanes as a run on a row's close runs them (lanes-record): a lane run test by test takes
// each test whose last result kept at kept is not a pass current at root's HEAD, and a lane run whole runs unless its own
// is; it says on output each lane it leaves out. The lanes the landings since the last verdict put off that the cycle's
// lanes do not run, which the due record its runner names keeps, run but for what a run at HEAD itself passed before it
// yielded, since no other pass of theirs is at the code they were put off for (every-deferred-lane-runs); a yield had
// restarted them whole (SQA-650).
func reachedSuites(ctx context.Context, output io.Writer, root, kept string) ([]SelectedSuite, error) {
	putOff, err := deferredSuites(output)
	if err != nil {
		return nil, err
	}
	results := plan.ReadTestResults(kept)
	if putOff, err = passedHere(ctx, output, root, results, putOff); err != nil {
		return nil, err
	}
	current := stillCurrent(root, results, plan.CurrentDataDigest(), func(base string) ([]string, error) {
		listed, err := gitauthority.Query(ctx, root, "diff", "--name-only", base, "HEAD")
		return strings.Fields(string(listed)), err
	})
	var suites []SelectedSuite
	for _, suite := range cycleSuites(root) {
		lane := suite.Lane
		if len(suite.Each) == 0 && current(lane, "", testKey("", lane)) {
			fmt.Fprintf(output, "validate -run: cycle lane %s passed at a commit since which nothing it reads changed\n", lane)
			continue
		}
		suite.Current = func(pkg, test string) bool { return current(lane, pkg, testKey(pkg, test)) }
		suites = append(suites, suite)
	}
	return orderSuitesOldestFinished(append(suites, putOff...), results), nil
}

// passedHere leaves out of suites, the lanes put off, what a run at root's HEAD passed already on the data it reads now:
// a lane run whole that passed there, and in a lane run test by test each test that did; of the real-data lane it
// leaves out too every test the real-data record does not name.
func passedHere(ctx context.Context, output io.Writer, root string, results map[string]plan.TestResult, suites []SelectedSuite) ([]SelectedSuite, error) {
	if len(suites) == 0 {
		return nil, nil
	}
	head, err := gitauthority.Query(ctx, root, "rev-parse", "HEAD")
	if err != nil {
		return nil, err
	}
	at, dataDigest := strings.TrimSpace(string(head)), plan.CurrentDataDigest()
	passed := func(key string) bool {
		result, held := results[key]
		return held && !result.Failed && !result.Yielded && result.Commit == at && (dataDigest == "" || result.DataDigest == dataDigest)
	}
	// The real-data lane owes only the tests the record beside the due record names: a landing skipped those alone and
	// ran the rest of their packages before its commit (SQA-651: every test of 18 packages ran one by one).
	recorded := map[string][]string{}
	if due := os.Getenv(plan.LanesDueEnvironment); due != "" {
		if recorded, err = landing.RealDataReaders(filepath.Dir(filepath.Dir(due))); err != nil {
			return nil, err
		}
	}
	var left []SelectedSuite
	for _, suite := range suites {
		if len(suite.Each) == 0 && passed(testKey("", suite.Lane)) {
			fmt.Fprintf(output, "validate -run: lane %s, put off, passed at %.12s before the run yielded\n", suite.Lane, at)
			continue
		}
		owed := func(string, string) bool { return true }
		if suite.Lane == landing.RealDataLane {
			owed = func(pkg, test string) bool { return slices.Contains(recorded[pkg], test) }
		}
		suite.Current = func(pkg, test string) bool { return !owed(pkg, test) || passed(testKey(pkg, test)) }
		left = append(left, suite)
	}
	return left, nil
}

// deferredSuites are the lanes put off that the due record a runner names (plan.LanesDueEnvironment) keeps, given as
// suites by the gate's own lane definitions (landing.DeferredCycleLanes); none for a run no runner started.
func deferredSuites(output io.Writer) ([]SelectedSuite, error) {
	due := os.Getenv(plan.LanesDueEnvironment)
	if due == "" {
		return nil, nil
	}
	deferred, err := landing.ReadDeferredLanes(due)
	if err != nil || len(deferred) == 0 {
		return nil, err
	}
	changed, err := os.CreateTemp("", "overgo-deferred-paths-*.txt")
	if err != nil {
		return nil, err
	}
	if err := changed.Close(); err != nil {
		return nil, err
	}
	lanes, err := landing.DeferredCycleLanes(deferred, changed.Name())
	if err != nil {
		return nil, err
	}
	for _, name := range slices.Sorted(maps.Keys(deferred)) {
		fmt.Fprintf(output, "validate -run: lane %s runs what landings put off: %s\n", name, strings.Join(deferred[name], ", "))
	}
	return suitesOf(lanes), nil
}
