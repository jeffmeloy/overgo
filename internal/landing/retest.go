package landing

import (
	"cmp"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"overgo/internal/clioptions"
	"overgo/internal/jsonfile"
	"overgo/internal/plan"
	"overgo/internal/processlock"
	"overgo/internal/testevidence"
)

const (
	// LanesVerdictFile keeps the newest completed post-commit re-test verdict
	// in the checkout's process state directory (slow-tests-after-commit/do).
	LanesVerdictFile = "lanes_verdict.json"
	// DeferredRetestMarker appears in the lanes stage detail whenever reached
	// non-edited GPU/model tests are deferred to the post-commit re-test runner.
	DeferredRetestMarker = "deferred to post-commit re-test"
)

// LanesVerdict records the completed verdict of a post-commit lanes re-test
// run: which commit ran, which rows triggered it, whether it passed, and any
// failing targets when red (slow-tests-after-commit/do).
type LanesVerdict struct {
	Commit string    `json:"commit"`
	Rows   []string  `json:"rows,omitempty"`
	Passed bool      `json:"passed,omitempty"`
	Failed []string  `json:"failed,omitempty"`
	Error  string    `json:"error,omitempty"`
	Ended  time.Time `json:"ended,omitzero"`
	// Settled are the failing tests of Failed whose last result, kept since the verdict ended, is a pass: a red verdict
	// counts as failing only the tests whose last result is still a failure (SQA-652: the red at dce1fd7a1 named one test
	// that passed again at fbc7a5e21). ReadLanesVerdict moves them here from Failed; the runner writes none.
	Settled []string `json:"settled,omitempty"`
}

// IsRed reports whether the verdict records a failing post-commit re-test.
// Legacy records written before Passed existed carry no Error or Failed entries
// and are treated as non-red.
func (v LanesVerdict) IsRed() bool {
	return v.Commit != "" && !v.Passed && (len(v.Failed) > 0 || v.Error != "" && len(v.Settled) == 0)
}

// Summary formats the failing targets or error text for refusal and status lines.
func (v LanesVerdict) Summary() string {
	if len(v.Failed) > 0 {
		return strings.Join(v.Failed, ", ")
	}
	line, _, _ := strings.Cut(strings.TrimSpace(v.Error), "\n")
	return cmp.Or(line, "failed")
}

// FailedPackages returns the module-relative package paths (such as
// "./internal/latentvideo") named by v.Failed.
func (v LanesVerdict) FailedPackages() map[string]bool {
	packages := map[string]bool{}
	for _, entry := range v.Failed {
		if pkg := moduleRelativePackage(entry); pkg != "" {
			packages[pkg] = true
		}
	}
	return packages
}

// ReadLanesVerdict reads LanesVerdictFile from root's process state directory.
func ReadLanesVerdict(root string) (LanesVerdict, bool, error) {
	if root == "" {
		return LanesVerdict{}, false, nil
	}
	var verdict LanesVerdict
	err := jsonfile.Decode(filepath.Join(root, processlock.StateDirectory, LanesVerdictFile), &verdict)
	if errors.Is(err, fs.ErrNotExist) {
		return LanesVerdict{}, false, nil
	}
	if err != nil {
		return LanesVerdict{}, false, err
	}
	results := plan.ReadTestResults(root)
	verdict.Failed = slices.DeleteFunc(verdict.Failed, func(entry string) bool {
		key, named := failedTest(entry)
		result, kept := results[key]
		settled := named && kept && !result.Failed && !result.Yielded && result.Ended.After(verdict.Ended)
		if settled {
			verdict.Settled = append(verdict.Settled, entry)
		}
		return settled
	})
	return verdict, verdict.Commit != "", nil
}

// failedTest is the key a failing target that names a test is kept under (plan.PassedTest): "overgo/internal/foo
// TestBar" or "overgo/internal/foo: TestBar"; none for a target that names no test, a package or a lane.
func failedTest(entry string) (string, bool) {
	pkg, test, cut := strings.Cut(entry, ":")
	if !cut {
		pkg, test, cut = strings.Cut(entry, " ")
	}
	pkg, test = strings.TrimSpace(pkg), strings.TrimSpace(test)
	if !cut || moduleRelativePackage(pkg) == "" || !strings.HasPrefix(test, "Test") || strings.ContainsAny(test, " \t") {
		return "", false
	}
	return plan.PassedTest(pkg, test), true
}

// WriteLanesVerdict writes verdict to LanesVerdictFile in root's process state directory.
func WriteLanesVerdict(root string, verdict LanesVerdict) error {
	if err := processlock.EnsureStateDirectory(root); err != nil {
		return err
	}
	return jsonfile.Write(filepath.Join(root, processlock.StateDirectory, LanesVerdictFile), verdict, clioptions.PrivateFileMode)
}

// ParseFailedTargets extracts failing test or package targets from runner error text.
func ParseFailedTargets(text string) []string {
	seen := map[string]bool{}
	var targets []string
	add := func(target string) {
		target = strings.TrimSpace(target)
		if target == "" || seen[target] {
			return
		}
		seen[target] = true
		targets = append(targets, target)
	}
	for _, entry := range madeBy(text) {
		if strings.Contains(entry, "/") || strings.Contains(entry, ": Test") {
			add(entry)
		}
	}
	for line := range strings.Lines(text) {
		trimmed := strings.TrimSpace(line)
		if _, rest, ok := strings.Cut(trimmed, testevidence.FailedTests); ok {
			for item := range strings.SplitSeq(rest, ",") {
				item = strings.TrimSpace(item)
				if strings.Contains(item, "/") || strings.Contains(item, ": Test") {
					add(item)
				}
			}
		}
		if rest, ok := strings.CutPrefix(trimmed, "FAIL\t"); ok {
			fields := strings.Fields(rest)
			if len(fields) > 0 && strings.Contains(fields[0], "/") {
				add(fields[0])
			}
		}
	}
	slices.Sort(targets)
	return targets
}

// MergeFailedTargets returns a deduplicated, sorted slice combining multiple
// sources of failing target names.
func MergeFailedTargets(groups ...[]string) []string {
	seen := map[string]bool{}
	var merged []string
	for _, group := range groups {
		for _, item := range group {
			item = strings.TrimSpace(item)
			if item == "" || seen[item] {
				continue
			}
			seen[item] = true
			merged = append(merged, item)
		}
	}
	slices.Sort(merged)
	return merged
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

// pathMatchesPackagePatterns reports whether rel lies inside any Go package
// pattern in patterns (exact "./a/b" or recursive "./a/...").
func pathMatchesPackagePatterns(rel string, patterns []string) bool {
	dir := "./" + path.Dir(filepath.ToSlash(rel))
	if dir == "./." {
		dir = "."
	}
	for _, pattern := range patterns {
		if base, recursive := strings.CutSuffix(pattern, "/..."); recursive {
			if dir == base || strings.HasPrefix(dir, base+"/") {
				return true
			}
			continue
		}
		if dir == pattern {
			return true
		}
	}
	return false
}

// checkRedRetest refuses a landing while the newest post-commit re-test
// verdict is red unless the change reaches the recorded failure (so only that
// failure's fix can land until the line turns green).
func (l *landing) checkRedRetest() error {
	if l.planOnly() {
		return nil
	}
	verdict, present, err := ReadLanesVerdict(cmp.Or(l.trunk, l.Repo))
	if err != nil || !present || !verdict.IsRed() {
		return nil
	}
	if l.fixesRedVerdict(verdict) {
		return nil
	}
	return fmt.Errorf("land: post-commit re-test at %.12s is red (%s); only a fix reaching that failure may land",
		verdict.Commit, verdict.Summary())
}

// fixesRedVerdict reports whether l.paths directly edits or transitively
// reaches at least one failing target recorded in verdict.
func (l *landing) fixesRedVerdict(verdict LanesVerdict) bool {
	redPkgs := verdict.FailedPackages()
	edited := editedPackages(l.paths)
	if len(redPkgs) > 0 {
		for pkg := range redPkgs {
			if edited[pkg] {
				return true
			}
		}
		pkgList := slices.Sorted(maps.Keys(redPkgs))
		probes := []lane{
			{name: "red-models", packages: pkgList, tags: CycleTags},
			{name: "red-cuda", packages: pkgList, tags: cudaTag},
			{name: "red-host", packages: pkgList},
		}
		reaches, err := discover(l.stageRoot(), probes...)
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
	// A verdict whose failures name no package (a lane that failed before any test reported, a run's own error) says
	// nothing a change could reach, so it admits only a change to the runner that wrote it; it had admitted any change
	// reaching a cycle lane, and 91864f4b6 and 727a5d4d4 landed on the red line so (red-verdict-names-its-tests).
	return slices.ContainsFunc(l.paths, func(path string) bool {
		return strings.HasPrefix(path, "cmd/loop/") || strings.HasPrefix(path, "cmd/validate/")
	})
}
