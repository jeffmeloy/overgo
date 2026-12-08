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

// DeferredRetestMarker appears in the lanes stage detail whenever reached non-edited GPU/model tests are deferred to the
// post-commit re-test runner.
const DeferredRetestMarker = "deferred to post-commit re-test"

// FailingTests are the tests failing on the trunk checkout at root, as the results and reaches it keeps say: each whose
// last result failed (a yield is none) at inputs no commit since has changed, the one rule reading a failure as it reads
// a pass (executedReach); a failure whose record says nothing of what it executed stands only at the trunk's HEAD. A
// failure whose inputs changed is owed a rerun, which says again whether it fails, and a run that recorded no failed
// test leaves none: trunk is red only while a test fails (red-from-records, the owner's "why red if no failure": the
// verdict file's red at b5158e298 named no test and blocked every landing but the runner's for hours after its fix
// landed, its settlement waiting on a whole run that each admitted landing restarted).
func FailingTests(ctx context.Context, root string) []string {
	failed := slices.DeleteFunc(plan.FailedLaneTests(root), func(key string) bool { return strings.HasPrefix(key, "cycle lane ") })
	if len(failed) == 0 {
		return nil
	}
	head, err := gitauthority.Query(ctx, root, "rev-parse", "HEAD")
	if err != nil {
		return failed
	}
	at, results := strings.TrimSpace(string(head)), plan.ReadTestResults(root)
	judge := executedReach(changesAt(treeAt{ctx: ctx, root: root, at: at}), root)
	return slices.DeleteFunc(failed, func(key string) bool {
		result := results[key]
		if judged, holds, elsewhere := judge(moduleRelativePackage(key), key, result.Commit); judged {
			return !holds || len(elsewhere) > 0
		}
		return result.Commit != at
	})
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
