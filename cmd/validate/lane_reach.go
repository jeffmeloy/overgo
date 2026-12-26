package main

import (
	"context"
	"errors"
	"slices"
	"strings"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testevidence"
)

// modulePrefix opens the repository's own import paths.
const modulePrefix = "overgo/"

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
func orderKept[T any](items []T, kept processlock.Trunk, order func([]T, map[string]plan.TestResult) []T) ([]T, error) {
	if kept.Checkout() == "" || len(items) <= 1 {
		return items, nil
	}
	results, err := plan.ReadTestResults(kept)
	if err != nil {
		return nil, err
	}
	return order(items, results), nil
}

// dueLane is a cycle lane with the steps it owes (testSteps): its due tests, the tests a standing pass leaves out, by
// package, and those a standing failure leaves out.
type dueLane struct {
	skipped map[string]bool
	suite   landing.CycleLane
	steps   []laneStep
	left    map[int]int
	failing map[int][]string
}

// owes is what the lane owes as the run read it (plan.LaneOwed): its steps of all the tests it holds, those a standing
// pass leaves out and those a standing failure leaves out, those it owes whose last result failed, those with
// no recorded result and the oldest pass a test it owes kept in results; less, of
// steps as it ordered them, those whose test's outcome the run kept (answered): a pass or a declared inapplicability
// pays the step, and a failure stands in its place.
func (lane dueLane) owes(results map[string]plan.TestResult, steps []laneStep, answered []bool, verdicts []error) plan.LaneOwed {
	var owed plan.LaneOwed
	for _, tests := range lane.failing {
		owed.Failing += len(tests)
	}
	for _, current := range lane.left {
		owed.Tests += current
	}
	owed.Tests += owed.Failing + len(steps)
	for index, step := range steps {
		if index < len(answered) && answered[index] {
			if verdicts[index] != nil && !errors.Is(verdicts[index], testevidence.ErrInapplicable) {
				owed.Failing++
			}
			continue
		}
		owed.Owed++
		key := testKey(step.path, step.test)
		if lane.skipped[key] || index < len(verdicts) && errors.Is(verdicts[index], errYielded) {
			if owed.Skipped == nil {
				owed.Skipped = make(map[string]bool)
			}
			owed.Skipped[key] = true
		}
		if step.test == "" {
			continue // An unlisted package is due, but its individual tests are unknown.
		}
		result, seen := results[key]
		if !seen {
			owed.NeverRun++
			continue
		}
		if result.Failed {
			owed.FailedDue++
		}
		if pass := result.LastPassed(); pass.Commit != "" && (owed.OldestPass.Commit == "" || pass.Ended.Before(owed.OldestPass.Ended)) {
			owed.OldestPass = pass
		}
	}
	return owed
}

// orderLanesWaitedLongestFirst orders the cycle's lanes as the re-test takes them up (plan.CompareWaited), by what each
// owes as results keep it (dueLane.owes), declaration order on ties. A run that yields loses no finished work: a test it
// passed stays current at the next commit wherever that commit reaches nothing it executed (landing.StandingResults), so
// the next run takes up a lane where the last left it while its owed tests remain the oldest, a lane owing a test that
// last failed ahead of them, so a fix is judged first (SQA-720, SQA-797). Ordered after that by a due test as near as an
// edit, then by the walls per due test, the cheapest lane that any landing reached went first at every landing and the
// dearer lanes behind it went unjudged (SQA-763, retest-no-lane-starves).
func orderLanesWaitedLongestFirst(lanes []dueLane, results map[string]plan.TestResult) []dueLane {
	owed := make(map[string]plan.LaneOwed, len(lanes))
	for _, lane := range lanes {
		owed[lane.suite.Name] = lane.owes(results, lane.steps, nil, nil)
	}
	ordered := slices.Clone(lanes)
	slices.SortStableFunc(ordered, func(a, b dueLane) int { return plan.CompareWaited(owed[a.suite.Name], owed[b.suite.Name]) })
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

// stepWall is how long go test measured the step's own test to run, none where it measured none.
func stepWall(report testevidence.GoTestReport, step laneStep) time.Duration {
	for _, execution := range report.TestCosts() {
		if execution.Name == step.test && execution.Elapsed != nil {
			return time.Duration(*execution.Elapsed * float64(time.Second))
		}
	}
	return 0
}

// orderStepsOldestFirst orders a lane's due steps by package, each package's tests together: a package's own tests run
// failed first (oldest failure first), then those never run, then the oldest ended (compareStepPriority), and the
// packages run in the same order, each ranked by the first of its tests so ordered, its oldest owed test, declaration
// order on ties. So a newer test of a package runs before an older test of the package after it. A run passes over a
// test a newer commit due reaches and goes on (dueReach), so a stream of landings in one package keeps the run from no
// older pass in another: ordered by the packages nearest an edit and each package's fastest test first, a run that
// yielded ran an edited package's fast test again at every landing in it and came to no older pass (SQA-808).
func orderStepsOldestFirst(steps []laneStep, results map[string]plan.TestResult) []laneStep {
	var groups [][]laneStep
	indexByPkg := map[int]int{}
	for _, step := range steps {
		idx, ok := indexByPkg[step.pkg]
		if !ok {
			idx = len(groups)
			indexByPkg[step.pkg] = idx
			groups = append(groups, nil)
		}
		groups[idx] = append(groups[idx], step)
	}
	priority := func(a, b laneStep) int {
		left, right := stepResult(a, results), stepResult(b, results)
		return compareStepPriority(left.Failed, left.Ended, right.Failed, right.Ended)
	}
	for _, group := range groups {
		slices.SortStableFunc(group, priority)
	}
	slices.SortStableFunc(groups, func(a, b []laneStep) int { return priority(a[0], b[0]) })
	return slices.Concat(groups...)
}

// stepResult is the result kept in results of the step's own test, none for a step that runs its package whole.
func stepResult(step laneStep, results map[string]plan.TestResult) plan.TestResult {
	if step.test == "" {
		return plan.TestResult{}
	}
	return results[testKey(step.path, step.test)]
}

// reachedStanding is how a re-test leaves out what it would only repeat (lanes-record): a lane's test whose last result
// kept at kept still holds at root's HEAD, by the one rule (landing.StandingResults), a pass as current and a failure as
// failing again at the inputs it failed at. What the landings put off is owed so, by the same rule, recorded nowhere
// else (retest-every-lane): a yield had restarted put-off lanes whole (SQA-650), a pass at any commit but HEAD had not
// counted (SQA-668), and a put-off lane had been read from a record the gate never wrote (SQA-680).
func reachedStanding(ctx context.Context, root string, kept processlock.Trunk) (func(lane, pkg, test string) landing.Standing, error) {
	results, err := plan.ReadTestResults(kept)
	if err != nil {
		return nil, err
	}
	standing, err := landing.StandingResults(ctx, root, kept, results)
	if err != nil {
		return nil, err
	}
	return func(lane, pkg, test string) landing.Standing { return standing(lane, pkg, testKey(pkg, test)) }, nil
}

// changedFiles lists both paths of a rename once per pair of commits.
func changedFiles(ctx context.Context, root string, cache map[string][]string, base, at string) ([]string, error) {
	if listed, read := cache[base+".."+at]; read {
		return listed, nil
	}
	listed, err := gitauthority.Query(ctx, root, "diff", "--name-only", "--no-renames", "-z", base, at)
	if err != nil {
		return nil, err
	}
	// A renamed file is listed under both its names (--no-renames): the name it leaves may be a source only the tree
	// before held.
	cache[base+".."+at] = strings.FieldsFunc(string(listed), func(separator rune) bool { return separator == 0 })
	return cache[base+".."+at], nil
}
