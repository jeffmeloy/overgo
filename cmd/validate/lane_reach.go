package main

import (
	"cmp"
	"context"
	"path"
	"slices"
	"strings"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/landing"
	"overgo/internal/plan"
	"overgo/internal/testevidence"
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
func orderKept[T any](items []T, kept string, order func([]T, map[string]plan.TestResult) []T) ([]T, error) {
	if kept == "" || len(items) <= 1 {
		return items, nil
	}
	results, err := plan.ReadTestResults(kept)
	if err != nil {
		return nil, err
	}
	return order(items, results), nil
}

// orderSuitesOldestFinished orders cycle suites by each lane's last finished
// run record (plan.LaneTest), oldest first (never-run lanes first, preserving
// declaration order on ties), so steady landings that yield partway through do
// not starve later lanes (SQA-608).
func orderSuitesOldestFinished(suites []landing.CycleLane, results map[string]plan.TestResult) []landing.CycleLane {
	ordered := slices.Clone(suites)
	slices.SortStableFunc(ordered, func(a, b landing.CycleLane) int {
		return results[plan.LaneTest(a.Name)].Ended.Compare(results[plan.LaneTest(b.Name)].Ended)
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

// compareTestsInPackage orders a package's tests: failed first (oldest failure first), then those never run, then the
// fastest its last run measured, ties oldest-ended first. The re-test of 1168e7186 ran 71 min of Wan tests in
// internal/latentvideo before a 1.33 s failure in the same package, which had ended last in its run before (SQA-710).
func compareTestsInPackage(a, b plan.TestResult) int {
	if a.Failed != b.Failed || a.Failed {
		return compareStepPriority(a.Failed, a.Ended, b.Failed, b.Ended)
	}
	if aRun, bRun := !a.Ended.IsZero(), !b.Ended.IsZero(); aRun != bRun {
		return compareStepPriority(false, a.Ended, false, b.Ended)
	}
	return cmp.Or(cmp.Compare(a.Wall, b.Wall), a.Ended.Compare(b.Ended))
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

// orderStepsNearestFirst orders a lane's due package steps, by package: packages with a failed test first (oldest
// failure first), then those never run, then those something in whose folder changed since the commit their tests
// last ran at, in the checkout at root, then the rest oldest-recorded first, declaration order on ties (SQA-627); a
// package's own tests run failed first, then never run, then fastest (compareTestsInPackage). The re-test of 1168e7186
// spent 4 h 42 min in unrelated packages before a 1.33 s failure beside the edited one (SQA-710).
func orderStepsNearestFirst(root string, steps []laneStep, results map[string]plan.TestResult) []laneStep {
	type pkgGroup struct {
		steps        []laneStep
		failed, near bool
		oldest       time.Time
	}
	stepResult := func(step laneStep) plan.TestResult {
		if step.test == "" {
			return plan.TestResult{}
		}
		return results[testKey(step.path, step.test)]
	}
	edited := editedSince(root)
	var groups []pkgGroup
	indexByPkg := map[int]int{}
	for _, step := range steps {
		idx, ok := indexByPkg[step.pkg]
		if !ok {
			idx = len(groups)
			indexByPkg[step.pkg] = idx
			groups = append(groups, pkgGroup{})
		}
		groups[idx].steps = append(groups[idx].steps, step)
	}
	for i := range groups {
		slices.SortStableFunc(groups[i].steps, func(a, b laneStep) int { return compareTestsInPackage(stepResult(a), stepResult(b)) })
		head := stepResult(groups[i].steps[0])
		groups[i].failed, groups[i].oldest = head.Failed, head.Ended
		groups[i].near = !head.Ended.IsZero() && edited(groups[i].steps[0].path, head.Commit)
	}
	tier := func(group pkgGroup) int {
		switch {
		case group.failed:
			return 0
		case group.oldest.IsZero():
			return 1
		case group.near:
			return 2
		}
		return 3
	}
	slices.SortStableFunc(groups, func(a, b pkgGroup) int {
		return cmp.Or(cmp.Compare(tier(a), tier(b)), compareStepPriority(a.failed, a.oldest, b.failed, b.oldest))
	})
	ordered := make([]laneStep, 0, len(steps))
	for _, group := range groups {
		ordered = append(ordered, group.steps...)
	}
	return ordered
}

// editedSince says whether something in a package's folder (./dir) changed between a commit and the checkout at
// root's HEAD, reading each commit's changes once; a commit that cannot be compared to reads as no change.
func editedSince(root string) func(pkg, commit string) bool {
	changed := map[string][]string{}
	return func(pkg, commit string) bool {
		if root == "" || commit == "" {
			return false
		}
		files, read := changed[commit]
		if !read {
			if listed, err := gitauthority.Query(context.Background(), root, "diff", "--name-only", commit, "HEAD"); err == nil {
				files = strings.Fields(string(listed))
			}
			changed[commit] = files
		}
		dir := strings.TrimPrefix(pkg, "./")
		return slices.ContainsFunc(files, func(file string) bool { return path.Dir(file) == dir })
	}
}

// reachedStanding is how a re-test leaves out what it would only repeat (lanes-record): a lane's test whose last result
// kept at kept still holds at root's HEAD, by the one rule (landing.StandingResults), a pass as current and a failure as
// failing again at the inputs it failed at. What the landings put off is owed so, by the same rule, recorded nowhere
// else (retest-every-lane): a yield had restarted put-off lanes whole (SQA-650), a pass at any commit but HEAD had not
// counted (SQA-668), and a put-off lane had been read from a record the gate never wrote (SQA-680).
func reachedStanding(ctx context.Context, root, kept string) (func(lane, pkg, test string) (holds, failed bool), error) {
	results, err := plan.ReadTestResults(kept)
	if err != nil {
		return nil, err
	}
	standing, err := landing.StandingResults(ctx, root, kept, results)
	if err != nil {
		return nil, err
	}
	return func(lane, pkg, test string) (bool, bool) { return standing(lane, pkg, testKey(pkg, test)) }, nil
}
