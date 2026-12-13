package landing

import (
	"context"
	"fmt"
	"maps"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/plan"
	"overgo/internal/processlock"
)

// deferredRetestMarker opens what the lanes stage's detail, and so the landing's message, says of the reached GPU and
// model tests of packages it did not edit that it puts off to the post-commit re-test, which every landing of code makes
// its commit due for (cmd/loop): it is said, and nothing reads it back (SQA-680).
const deferredRetestMarker = "deferred to post-commit re-test"

// FailingTests are the tests failing on the trunk, as the results and reaches its checkout keeps say, whichever checkout
// asks (SQA-796: from a linked worktree, dispatch, the cycle's refusal and status read none of the trunk's failures): each whose
// last result failed (a yield is none) and still holds at the trunk's HEAD by the one rule a pass is judged by
// (holdingAt), in the lane its result was kept in: nothing it executed or reads changed since, nor its own function, nor
// the data, a lane the index lacks reading as its package's own. A failure whose inputs changed is owed a rerun, which
// says again whether it fails; a run that recorded no failed test leaves none:
// trunk is red only while a test fails (red-from-records, the owner's "why red if no failure"). It is the one reader of
// the failures kept: the measurement's refusal and the plan's dispatch read them through it, where each had read the
// raw records and named a failure a fix had since owed a rerun (SQA-694). A test the checkout no longer holds fails
// nothing (plan.HeldTests): six deleted tests' failures had kept every reading off the fast path, to the one rule and a
// walk of the data root (SQA-749).
func FailingTests(ctx context.Context, trunk processlock.Trunk) ([]string, error) {
	results, err := plan.ReadTestResults(trunk)
	if err != nil {
		return nil, err
	}
	root := trunk.Checkout()
	held := plan.HeldTests(root)
	var failed []string
	for key, result := range results {
		if result.Failed && !result.Yielded && !strings.HasPrefix(key, plan.LaneTest("")) && held(key) {
			failed = append(failed, key)
		}
	}
	if len(failed) == 0 {
		return nil, nil
	}
	head, err := gitauthority.Query(ctx, root, "rev-parse", "HEAD")
	if err != nil {
		return nil, err
	}
	holds, err := holdingAt(ctx, root, strings.TrimSpace(string(head)), trunk, results, nil, true)
	if err != nil {
		return nil, err
	}
	slices.Sort(failed)
	return slices.DeleteFunc(failed, func(key string) bool { return !holds(results[key].Lane, moduleRelativePackage(key), key) }), nil
}

// moduleRelativePackage normalizes a failing target such as
// "overgo/internal/foo: TestBar", "overgo/internal/foo", or "./internal/foo"
// into "./internal/foo".
func moduleRelativePackage(entry string) string {
	pkg, _, _ := strings.Cut(entry, ":")
	// A test kept as the runner keeps it, "overgo/internal/foo TestBar" (plan.PassedTest), names its package first; a lane
	// ("cycle lane models") names none. It had been read as naming no package, so a red verdict blocked nothing
	// (SQA-652).
	fields := strings.Fields(pkg)
	if len(fields) == 0 {
		return ""
	}
	pkg = fields[0]
	if strings.HasPrefix(pkg, "./") {
		return pkg
	}
	if rest, ok := strings.CutPrefix(pkg, "overgo/"); ok && rest != "" {
		return "./" + rest
	}
	if strings.Contains(pkg, "/") {
		return "./" + strings.TrimPrefix(pkg, "/")
	}
	return ""
}

// editedPackages returns the set of module-relative package directories
// directly touched by paths (such as "./internal/landing").
func editedPackages(paths []string) map[string]bool {
	edited := map[string]bool{}
	for _, changed := range paths {
		dir := path.Dir(filepath.ToSlash(changed))
		if dir == "." {
			edited["."] = true
		} else {
			edited["./"+dir] = true
		}
	}
	return edited
}

// checkRedRetest refuses a landing while a test fails on the trunk (FailingTests) unless the change reaches one of them,
// so only a failure's fix lands until the line turns green.
func (l *landing) checkRedRetest(ctx context.Context) error {
	if l.planOnly() {
		return nil
	}
	failing, err := FailingTests(ctx, l.home)
	if err != nil || len(failing) == 0 {
		return err
	}
	if reaches, err := l.reachesFailing(failingPackages(failing)); err != nil || reaches {
		return err
	}
	return fmt.Errorf("land: %s, %s failing at inputs no commit since changed; only a change reaching them may land",
		trunkRed, strings.Join(failing, ", "))
}

// trunkRed opens the refusal of a change while a test fails on the trunk, which the history puts down to that failure.
const trunkRed = "the trunk is red"

// failingPackages are the module-relative package directories of failing tests, as plan.PassedTest names them.
func failingPackages(failing []string) map[string]bool {
	packages := map[string]bool{}
	for _, key := range failing {
		if pkg := moduleRelativePackage(key); pkg != "" {
			packages[pkg] = true
		}
	}
	return packages
}

// reachesFailing reports whether l.paths directly edits or transitively reaches a package of red.
func (l *landing) reachesFailing(red map[string]bool) (bool, error) {
	edited := editedPackages(l.paths)
	for pkg := range red {
		if edited[pkg] {
			return true, nil
		}
	}
	pkgList := slices.Sorted(maps.Keys(red))
	probes := []lane{
		{name: "red-models", packages: pkgList, tags: CycleTags},
		{name: "red-cuda", packages: pkgList, tags: cudaTag},
		{name: "red-host", packages: pkgList},
	}
	reaches, err := discover(l.stageRoot(), l.census(), probes...)
	if err != nil {
		return false, err
	}
	for _, probe := range probes {
		if reaches(probe, l.paths).by != "" {
			return true, nil
		}
	}
	return false, nil
}
