package landing

import (
	"fmt"
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/testevidence"
)

// laneTests are the tests, examples and fuzz targets go test runs on their own (testFunction, no benchmark) that a lane
// run with tags owns in the package pkg of the checkout at repo: with a prefix, the lane's -run naming its tests by
// name, those of that name in every test file the tags build (the model-journey lane's TestModelJourney tests, tagged
// or not, SQA-665); without one, those declared in files that build only under the tags, where the untagged tests
// beside them are the native test stage's (SQA-664: the re-test listed every test go test -list names under the tags,
// 2,150 untagged among the models lane's 2,550, and 165 browser tests that skip outside their lane, so no run of the
// lane could pass them all); with neither, every test the package's files declare (the real-data lane's, which names its
// tests itself). The gate's lanes and the re-test read the same list (CycleLane.Tests).
func laneTests(repo, pkg string, tags []string, prefix string) ([]string, error) {
	dir := filepath.Join(repo, filepath.FromSlash(strings.TrimPrefix(pkg, "./")))
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	withTags, withoutTags := build.Default, build.Default
	withTags.BuildTags, withoutTags.BuildTags = tags, nil
	var tests []string
	fset := token.NewFileSet()
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), "_test.go") {
			continue
		}
		with, matchErr := withTags.MatchFile(dir, entry.Name())
		if matchErr != nil || !with {
			continue
		}
		without, baseErr := withoutTags.MatchFile(dir, entry.Name())
		if baseErr != nil || without && prefix == "" && len(tags) > 0 {
			continue
		}
		parsed, parseErr := parser.ParseFile(fset, filepath.Join(dir, entry.Name()), nil, parser.SkipObjectResolution)
		if parseErr != nil {
			return nil, parseErr
		}
		for _, decl := range parsed.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if ok && fn.Recv == nil && testFunction(fn.Name.Name) && !strings.HasPrefix(fn.Name.Name, "Benchmark") && strings.HasPrefix(fn.Name.Name, prefix) {
				tests = append(tests, fn.Name.Name)
			}
		}
	}
	slices.Sort(tests)
	return slices.Compact(tests), nil
}

// testProgress logs each top-level test of a run as it starts and ends (testevidence.GoTestOptions.Tests), as lane
// names it, so a long lane says where it is; nothing where log is nil.
func testProgress(log io.Writer, lane string) func(testevidence.TestProgress) {
	return func(progress testevidence.TestProgress) {
		switch {
		case log == nil:
		case progress.Action == "run":
			fmt.Fprintf(log, "land: %s: run %s %s\n", lane, progress.Package, progress.Test)
		case progress.Action == "pass" || progress.Action == "fail":
			fmt.Fprintf(log, "land: %s: %s %s %s (%.1fs)\n", lane, progress.Action, progress.Package, progress.Test, progress.Elapsed.Seconds())
		}
	}
}
