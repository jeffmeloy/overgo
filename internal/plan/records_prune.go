package plan

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// ModulePath is the module the checkout at root declares, empty where it declares none.
func ModulePath(root string) string {
	declared, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if errors.Is(err, fs.ErrNotExist) {
		return ""
	}
	for line := range strings.Lines(string(declared)) {
		if module, found := strings.CutPrefix(strings.TrimSpace(line), "module "); found {
			return strings.TrimSpace(module)
		}
	}
	return ""
}

// HeldTests says whether the checkout at root still holds the test a result or reach is kept under (PassedTest): its
// package's test files declare it, whatever their build constraints, as parsed (packageCalls), each package's once a
// reading. A package outside the module at root, whose test files do not parse, or that cannot be looked at is not
// judged, and holds its tests; a package whose folder is gone holds none. The records had kept every deleted test for
// ever: 491 keys and 2.31 MB of test_passes.json, 54 tests of test_reach.json, and six failures of deleted tests that
// kept the reading of a red trunk off its fast path (SQA-749).
func HeldTests(root string) func(key string) bool {
	module := ModulePath(root)
	declared := map[string]func(test string) bool{}
	return func(key string) bool {
		pkg, test, named := strings.Cut(key, " ")
		relative, inModule := strings.CutPrefix(pkg+"/", module+"/")
		if !named || module == "" || !inModule {
			return true
		}
		holds, read := declared[pkg]
		if !read {
			holds = packageTests(filepath.Join(root, filepath.FromSlash(relative)))
			declared[pkg] = holds
		}
		return holds(test)
	}
}

// packageTests says which tests the package folder dir declares (HeldTests).
func packageTests(dir string) func(test string) bool {
	if _, err := os.Stat(dir); err != nil {
		gone := errors.Is(err, fs.ErrNotExist)
		return func(string) bool { return !gone }
	}
	graph := packageCalls(dir)
	return func(test string) bool { return graph.unreadable || graph.declared[test] }
}

// pruneRecords drops from kept, the results or reaches kept at root by key, each test the checkout no longer holds
// (HeldTests) and, where lanes names the lanes the re-test runs, each lane kept whole that is none of them, a retired
// lane's or one kept in a form no run writes now, a lane with a package ("cycle lane models ./internal/x"); it says
// whether it dropped any. The records of results and of reaches are pruned by it alike as each is written (SQA-749).
func pruneRecords[T any](root string, lanes []string, kept map[string]T) (pruned bool) {
	held := HeldTests(root)
	for key := range kept {
		lane, whole := strings.CutPrefix(key, LaneTest(""))
		if whole && lanes != nil && !slices.Contains(lanes, lane) || !whole && !held(key) {
			delete(kept, key)
			pruned = true
		}
	}
	return pruned
}
