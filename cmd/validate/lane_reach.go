package main

import (
	"cmp"
	"context"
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
// package, and those a standing failure leaves out.
type dueLane struct {
	suite   landing.CycleLane
	steps   []laneStep
	left    map[int]int
	failing map[int][]string
}

// orderLanesCheapestFirst orders the cycle's lanes by what they owe (SQA-720): a lane among whose due tests one last
// failed first, then by the walls its due tests last took, summed, cheapest first, then the lane finished longest ago,
// declaration order on ties. The lanes had run oldest finished first, so the Linux baseline's models lane, 471 tests and
// hours, ran before the cuda lane's minute, whose last run had failed, and a failure surfaced 1 h 33 min in.
func orderLanesCheapestFirst(lanes []dueLane, results map[string]plan.TestResult) []dueLane {
	owes := func(lane dueLane) (failed bool, wall time.Duration) {
		for _, step := range lane.steps {
			result := results[testKey(step.path, step.test)]
			failed = failed || result.Failed
			wall += result.Wall
		}
		return failed, wall
	}
	ordered := slices.Clone(lanes)
	slices.SortStableFunc(ordered, func(a, b dueLane) int {
		aFailed, aWall := owes(a)
		bFailed, bWall := owes(b)
		switch {
		case aFailed != bFailed && aFailed:
			return -1
		case aFailed != bFailed:
			return 1
		case aWall != bWall:
			return cmp.Compare(aWall, bWall)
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
	stepResult := func(step laneStep) plan.TestResult {
		if step.test == "" {
			return plan.TestResult{}
		}
		return results[testKey(step.path, step.test)]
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
	const (
		failedTier = iota
		neverRunTier
		editedTier
		importerTier
		restTier
	)
	for i := range groups {
		slices.SortStableFunc(groups[i].steps, func(a, b laneStep) int { return compareTestsInPackage(stepResult(a), stepResult(b)) })
		groups[i].tier = restTier
		for at, step := range groups[i].steps {
			result := stepResult(step)
			switch {
			case result.Failed:
				groups[i].failed = true
				groups[i].tier = failedTier
			case result.Ended.IsZero():
				groups[i].tier = min(groups[i].tier, neverRunTier)
			default:
				groups[i].tier = min(groups[i].tier, near(step.path, result.Commit, editedTier, importerTier, restTier))
			}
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

// nearness says how near a package (./dir) stands to what changed between a commit and the checkout at root's HEAD:
// edited where something in its folder changed, importer where it imports a package so edited (imports, by folder),
// else far. Each commit's changes are read once; a commit that cannot be compared to reads as no change.
func nearness(root string, imports map[string][]string) func(pkg, commit string, edited, importer, far int) int {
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
