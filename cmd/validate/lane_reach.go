package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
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
		if step.test == "" {
			continue // An unlisted package is due, but its individual tests are unknown.
		}
		result, seen := results[testKey(step.path, step.test)]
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

// orderStepsNearestFirst orders a full cycle's due package steps, by package: packages with a failed test first (oldest
// failure first), then those with a test never run, then those something in whose folder changed since a commit one
// of their tests last ran at, then those that import such a package, in the checkout at root, then the rest, each tier
// oldest-recorded first, declaration order on ties (SQA-627); a package's own tests run failed first, then never run,
// then fastest (compareTestsInPackage). A package is as old as its oldest due test and as near as its nearest: read from
// its first test after the fastest-first order, a fast test run since an edit had hidden the older tests beside it
// (SQA-716). The re-test of 1168e7186 spent 4 h 42 min in unrelated packages before a 1.33 s failure in a direct caller
// of the edited package (SQA-710). A pinned sweep uses age within and across packages.
func orderStepsNearestFirst(root string, imports map[string][]string, steps []laneStep, results map[string]plan.TestResult, pinned ...bool) []laneStep {
	oldestFirst := len(pinned) != 0 && pinned[0]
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
			left, right := stepResult(a, results), stepResult(b, results)
			if oldestFirst {
				return compareStepPriority(left.Failed, left.Ended, right.Failed, right.Ended)
			}
			return compareTestsInPackage(left, right)
		})
		if oldestFirst {
			first := stepResult(groups[i].steps[0], results)
			groups[i].failed, groups[i].oldest = first.Failed, first.Ended
			continue
		}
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
		if oldestFirst {
			return compareStepPriority(a.failed, a.oldest, b.failed, b.oldest)
		}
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
// else far. Each commit's changes are read once; a commit that cannot be compared to reads as a change to every package,
// so what cannot be placed runs first, and that is said.
func nearness(root string, imports map[string][]string) nearFunc {
	changed := map[string]map[string]bool{}
	return func(pkg, commit string, edited, importer, far int) int {
		if root == "" || commit == "" {
			return far
		}
		dirs, read := changed[commit]
		if !read {
			listed, err := gitauthority.Query(context.Background(), root, "diff", "--name-only", commit, "HEAD")
			if err != nil {
				fmt.Fprintf(os.Stderr, "validate: the changes since %s cannot be read, so every package stands as edited: %v\n", commit, err)
			} else {
				dirs = map[string]bool{}
				for file := range strings.FieldsSeq(string(listed)) {
					dirs[path.Dir(file)] = true
				}
			}
			changed[commit] = dirs
		}
		dir := strings.TrimPrefix(pkg, "./")
		if dirs == nil || dirs[dir] {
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
	root, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	listed, err := gosource.ListGraph(ctx, root, false, "./...")
	if err != nil {
		return nil, fmt.Errorf("the module's imports: %w", err)
	}
	dirOf := map[string]string{}
	for _, pkg := range listed {
		relative, err := filepath.Rel(root, pkg.Dir)
		if err != nil {
			return nil, err
		}
		dirOf[pkg.ImportPath] = filepath.ToSlash(relative)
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
