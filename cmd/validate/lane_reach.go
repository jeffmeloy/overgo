package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
	"overgo/internal/landing"
	"overgo/internal/plan"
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

// dueLane is a cycle lane with the steps it owes (testSteps): its due tests, the tests a standing pass leaves out, by
// package, and those a standing failure leaves out; and whether it holds a due test as near as an edit (holdsEdited).
type dueLane struct {
	suite   landing.CycleLane
	steps   []laneStep
	left    map[int]int
	failing map[int][]string
	edited  bool
}

// holdsEdited says whether the lane owes a test as near as an edit, as orderStepsNearestFirst tiers a lane's packages
// (stepTier): one that failed, one never run, or one of a package something in whose folder changed since the commit
// the test last ran at (near).
func (lane dueLane) holdsEdited(near nearFunc, results map[string]plan.TestResult) bool {
	return slices.ContainsFunc(lane.steps, func(step laneStep) bool { return stepTier(near, step, stepResult(step, results)) <= editedTier })
}

// owes is what the lane owes as the run read it (plan.LaneOwed): its steps of all the tests it holds, those a standing
// pass leaves out and those a standing failure leaves out, and the oldest pass a test it owes kept in results; less, of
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
		if pass := stepResult(step, results).LastPassed(); pass.Commit != "" && (owed.OldestPass.Commit == "" || pass.Ended.Before(owed.OldestPass.Ended)) {
			owed.OldestPass = pass
		}
	}
	return owed
}

// orderLanesCheapestFirst orders the cycle's lanes by what they owe, from the records alone, nothing kept of the runs
// before: a lane among whose due tests one last failed first (SQA-720), then lanes holding a due test as near as an edit
// (dueLane.edited), as a lane's own packages run (orderStepsNearestFirst), then the cheapest per due test, by the mean of
// the walls its due tests last took, then the lane finished longest ago, declaration order on ties. A run that yields
// loses no finished work: a test it passed stays current at the next commit wherever that commit reaches nothing it
// executed (landing.StandingResults), so the next run takes up the cheap lane where the last left it. Ordered by the
// walls summed, model-journey's five tests of minutes ran before the cuda lane's 494 of seconds, yielded at each of five
// landings in a row, and the cuda tests of two changes to the CUDA driver waited behind it (SQA-763); a dear lane a cheap
// one keeps preempting stays in sight in what it owes (plan.LaneOwed).
func orderLanesCheapestFirst(lanes []dueLane, results map[string]plan.TestResult) []dueLane {
	owes := func(lane dueLane) (failed bool, perTest time.Duration) {
		var walls time.Duration
		timed := 0
		for _, step := range lane.steps {
			result := stepResult(step, results)
			failed = failed || result.Failed
			if result.Wall > 0 {
				walls += result.Wall
				timed++
			}
		}
		if timed > 0 {
			perTest = walls / time.Duration(timed)
		}
		return failed, perTest
	}
	ordered := slices.Clone(lanes)
	slices.SortStableFunc(ordered, func(a, b dueLane) int {
		aFailed, aCost := owes(a)
		bFailed, bCost := owes(b)
		switch {
		case aFailed != bFailed && aFailed:
			return -1
		case aFailed != bFailed:
			return 1
		case a.edited != b.edited && a.edited:
			return -1
		case a.edited != b.edited:
			return 1
		case aCost != bCost:
			return cmp.Compare(aCost, bCost)
		}
		return results[plan.LaneTest(a.suite.Name)].Ended.Compare(results[plan.LaneTest(b.suite.Name)].Ended)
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
// failure first), then those with a test never run, then those something in whose folder changed since a commit one
// of their tests last ran at, then those that import such a package, in the checkout at root, then the rest, each tier
// oldest-recorded first, declaration order on ties (SQA-627); a package's own tests run failed first, then never run,
// then fastest (compareTestsInPackage). A package is as old as its oldest due test and as near as its nearest: read from
// its first test after the fastest-first order, a fast test run since an edit had hidden the older tests beside it
// (SQA-716). The re-test of 1168e7186 spent 4 h 42 min in unrelated packages before a 1.33 s failure in a direct caller
// of the edited package (SQA-710).
func orderStepsNearestFirst(root string, imports map[string][]string, steps []laneStep, results map[string]plan.TestResult) []laneStep {
	type pkgGroup struct {
		steps  []laneStep
		failed bool
		tier   int
		oldest time.Time
	}
	near := nearness(root, imports)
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
		slices.SortStableFunc(groups[i].steps, func(a, b laneStep) int {
			return compareTestsInPackage(stepResult(a, results), stepResult(b, results))
		})
		groups[i].tier = restTier
		for at, step := range groups[i].steps {
			result := stepResult(step, results)
			tier := stepTier(near, step, result)
			groups[i].failed = groups[i].failed || tier == failedTier
			groups[i].tier = min(groups[i].tier, tier)
			if at == 0 || result.Ended.Before(groups[i].oldest) {
				groups[i].oldest = result.Ended
			}
		}
	}
	slices.SortStableFunc(groups, func(a, b pkgGroup) int {
		return cmp.Or(cmp.Compare(a.tier, b.tier), compareStepPriority(a.failed, a.oldest, b.failed, b.oldest))
	})
	ordered := make([]laneStep, 0, len(steps))
	for _, group := range groups {
		ordered = append(ordered, group.steps...)
	}
	return ordered
}

// The tiers of how near a due test stands (stepTier), nearest first.
const (
	failedTier = iota
	neverRunTier
	editedTier
	importerTier
	restTier
)

// stepResult is the result kept in results of the step's own test, none for a step that runs its package whole.
func stepResult(step laneStep, results map[string]plan.TestResult) plan.TestResult {
	if step.test == "" {
		return plan.TestResult{}
	}
	return results[testKey(step.path, step.test)]
}

// stepTier is how near a due test stands, its last result given: failed, never run, or as near as its package stands to
// what changed since the commit it last ran at (near): edited, an importer of an edited package, or neither.
func stepTier(near nearFunc, step laneStep, result plan.TestResult) int {
	switch {
	case result.Failed:
		return failedTier
	case result.Ended.IsZero():
		return neverRunTier
	}
	return near(step.path, result.Commit, editedTier, importerTier, restTier)
}

// nearFunc says how near a package (./dir) stands to what changed since a commit (nearness): edited, importer or far.
type nearFunc func(pkg, commit string, edited, importer, far int) int

// nearness says how near a package (./dir) stands to what changed between a commit and the checkout at root's HEAD:
// edited where something in its folder changed, importer where it imports a package so edited (imports, by folder),
// else far. Each commit's changes are read once; a commit that cannot be compared to reads as no change.
func nearness(root string, imports map[string][]string) nearFunc {
	changed := map[string]map[string]bool{}
	return func(pkg, commit string, edited, importer, far int) int {
		if root == "" || commit == "" {
			return far
		}
		dirs, read := changed[commit]
		if !read {
			dirs = map[string]bool{}
			if listed, err := gitauthority.Query(context.Background(), root, "diff", "--name-only", commit, "HEAD"); err == nil {
				for file := range strings.FieldsSeq(string(listed)) {
					dirs[path.Dir(file)] = true
				}
			}
			changed[commit] = dirs
		}
		dir := strings.TrimPrefix(pkg, "./")
		if dirs[dir] {
			return edited
		}
		if slices.ContainsFunc(imports[dir], func(imported string) bool { return dirs[imported] }) {
			return importer
		}
		return far
	}
}

// moduleImports are the module's packages' imports of each other, by folder from the module's root.
func moduleImports(ctx context.Context, root string) (map[string][]string, error) {
	listed, err := gosource.ListGraph(ctx, root, false, "./...")
	if err != nil {
		return nil, fmt.Errorf("the module's imports: %w", err)
	}
	dirOf := map[string]string{}
	for _, pkg := range listed {
		if relative, err := filepath.Rel(root, pkg.Dir); err == nil {
			dirOf[pkg.ImportPath] = filepath.ToSlash(relative)
		}
	}
	imports := map[string][]string{}
	for _, pkg := range listed {
		dir := dirOf[pkg.ImportPath]
		for _, imported := range pkg.Imports {
			if importedDir, local := dirOf[imported]; local {
				imports[dir] = append(imports[dir], importedDir)
			}
		}
	}
	return imports, nil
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
