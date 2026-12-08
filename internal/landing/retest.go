package landing

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/plan"
)

// deferredRetestMarker opens what the lanes stage's detail, and so the landing's message, says of the reached GPU and
// model tests of packages it did not edit that it puts off to the post-commit re-test, which every landing of code makes
// its commit due for (cmd/loop): it is said, and nothing reads it back (SQA-680).
const deferredRetestMarker = "deferred to post-commit re-test"

// FailingTests are the tests failing on the trunk checkout at root, as the results and reaches it keeps say: each whose
// last result failed (a yield is none) and still holds at the trunk's HEAD by the one rule a pass is judged by
// (holdingAt), in the lane its result was kept in: nothing it executed or reads changed since, nor its own function, nor
// the data. A failure whose inputs changed is owed a rerun, which says again whether it fails, and a failure kept with
// no lane is owed one too, no lane's reach deciding what reaches it; a run that recorded no failed test leaves none:
// trunk is red only while a test fails (red-from-records, the owner's "why red if no failure").
func FailingTests(ctx context.Context, root string) []string {
	failed := slices.DeleteFunc(plan.FailedLaneTests(root), func(key string) bool { return strings.HasPrefix(key, "cycle lane ") })
	if len(failed) == 0 {
		return nil
	}
	head, err := gitauthority.Query(ctx, root, "rev-parse", "HEAD")
	if err != nil {
		return failed
	}
	results := plan.ReadTestResults(root)
	holds := holdingAt(ctx, root, strings.TrimSpace(string(head)), root, results, nil, true)
	return slices.DeleteFunc(failed, func(key string) bool { return !holds(results[key].Lane, moduleRelativePackage(key), key) })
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
	failing := FailingTests(ctx, cmp.Or(l.trunk, l.Repo))
	if len(failing) == 0 || l.reachesFailing(failingPackages(failing)) {
		return nil
	}
	return fmt.Errorf("land: the trunk is red, %s failing at inputs no commit since changed; only a change reaching them may land",
		strings.Join(failing, ", "))
}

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
func (l *landing) reachesFailing(red map[string]bool) bool {
	edited := editedPackages(l.paths)
	for pkg := range red {
		if edited[pkg] {
			return true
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
		return false
	}
	for _, probe := range probes {
		if reaches(probe, l.paths).by != "" {
			return true
		}
	}
	return false
}
