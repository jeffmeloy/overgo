package plan

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"overgo/internal/gitauthority"
	"overgo/internal/gomodule"
)

// HeldTests reports whether the checkout or its HEAD declares a recorded test.
// Check each package once across all build constraints. Keep results for
// unreadable packages and other modules. Committed deletions should still
// clear obsolete failures and their coverage (SQA-749).
func HeldTests(root string) func(key string) bool {
	module := gomodule.Declared(root)
	declared := map[string]func(test string) bool{}
	return func(key string) bool {
		pkg, test, named := strings.Cut(key, " ")
		relative, inModule := strings.CutPrefix(pkg+"/", module+"/")
		if !named || module == "" || !inModule {
			return true
		}
		holds, read := declared[pkg]
		if !read {
			holds = packageTests(root, relative)
			declared[pkg] = holds
		}
		return holds(test)
	}
}

// packageTests checks HEAD only on a miss. An editor can temporarily remove a
// declaration while an unrelated lane writes its results and prunes the records.
func packageTests(root, relative string) func(test string) bool {
	dir := filepath.Join(root, filepath.FromSlash(relative))
	if _, err := os.Stat(dir); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return func(string) bool { return true }
	}
	graph := packageCalls(dir)
	committed := sync.OnceValue(func() map[string]bool {
		names, err := committedTests(root, relative)
		if err != nil {
			log.Printf("plan: keeping test records for %s, cannot read HEAD: %v", dir, err)
		}
		return names
	})
	return func(test string) bool {
		if graph.unreadable != nil || graph.declared[test] {
			return true
		}
		held := committed()
		return held == nil || held[test]
	}
}

// committedTests reads one package's test declarations at HEAD. A nil result
// keeps all its records when the revision or a source file cannot be read.
func committedTests(root, relative string) (map[string]bool, error) {
	names := map[string]bool{}
	if _, err := os.Lstat(filepath.Join(root, ".git")); errors.Is(err, fs.ErrNotExist) {
		return names, nil
	} else if err != nil {
		return nil, err
	}
	if relative == "" {
		relative = "./"
	}
	ctx := context.Background()
	list, err := gitauthority.Query(ctx, root, "ls-tree", "-z", "--format=%(objectname) %(path)", "HEAD", "--", relative)
	if err != nil {
		return nil, err
	}
	var ids []string
	for entry := range strings.SplitSeq(string(list), "\x00") {
		if id, name, ok := strings.Cut(entry, " "); ok && strings.HasSuffix(name, "_test.go") {
			ids = append(ids, id)
		}
	}
	blobs, err := gitauthority.Objects(ctx, root, ids)
	if err != nil {
		return nil, err
	}
	for _, id := range ids {
		source, found := blobs[id]
		if !found {
			return nil, fmt.Errorf("missing test source %s", id)
		}
		spans, err := functionSpans("", source)
		if err != nil {
			return nil, fmt.Errorf("test source %s: %w", id, err)
		}
		for _, span := range spans {
			names[strings.TrimPrefix(span.key, " ")] = true
		}
	}
	return names, nil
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
