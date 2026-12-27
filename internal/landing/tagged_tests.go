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

// laneTests are the tests, examples and fuzz targets go test runs on their own (testFunction, no benchmark) that the
// lane run owns in the package pkg of the checkout at repo: those it reads (CycleLane.reads) that no lane ahead of it
// holding the package reads too (CycleLane.Ahead), so no test belongs to two lanes. With a prefix, the lane's -run naming
// its tests by name, it reads those of that name in every test file its tags build (the model-journey lane's
// TestModelJourney tests, tagged or not, SQA-665); without one, those declared in files that build only under its tags,
// where the untagged tests beside them are the native test stage's (SQA-664: the re-test listed every test go test
// -list names under the tags, 2,150 untagged among the models lane's 2,550, and 165 browser tests that skip outside
// their lane, so no run of the lane could pass them all); with neither, every test the package's files declare. The
// gate's lanes and the re-test read the same list (CycleLane.Tests). The models lane had listed the journey
// TestModelJourneyNativeASRMicrophone, whose file builds only under the cycle's tags, beside the model-journey lane,
// and ran it without the journeys' switch, so its record said it was inapplicable (SQA-768).
func laneTests(repo, pkg string, run CycleLane) ([]string, error) {
	dir := filepath.Join(repo, filepath.FromSlash(strings.TrimPrefix(pkg, "./")))
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	ahead := slices.DeleteFunc(slices.Clone(run.Ahead), func(other CycleLane) bool { return !slices.Contains(other.Packages, pkg) })
	var tests []string
	fset := token.NewFileSet()
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), "_test.go") {
			continue
		}
		reads, err := run.readsFileIn(build.Default, dir, entry.Name())
		if err != nil {
			return nil, err
		}
		if !reads {
			continue
		}
		parsed, parseErr := parser.ParseFile(fset, filepath.Join(dir, entry.Name()), nil, parser.SkipObjectResolution)
		if parseErr != nil {
			return nil, parseErr
		}
		var owners []CycleLane
		for _, other := range ahead {
			reads, err := other.readsFileIn(build.Default, dir, entry.Name())
			if err != nil {
				return nil, err
			}
			if reads {
				owners = append(owners, other)
			}
		}
		for _, decl := range parsed.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if ok && fn.Recv == nil && run.names(fn.Name.Name) && !slices.ContainsFunc(owners, func(other CycleLane) bool { return other.names(fn.Name.Name) }) {
				tests = append(tests, fn.Name.Name)
			}
		}
	}
	slices.Sort(tests)
	return slices.Compact(tests), nil
}

// readsFileIn applies the same build constraints to scheduling and historical
// coverage. A file that cannot be classified cannot count as absent. Only
// tagged lanes without a prefix also need to exclude ordinary host files.
func (c CycleLane) readsFileIn(withoutTags build.Context, dir, name string) (bool, error) {
	withTags := withoutTags
	withTags.BuildTags = c.tags()
	with, err := withTags.MatchFile(dir, name)
	if err != nil || !with || c.TestPrefix != "" || len(withTags.BuildTags) == 0 {
		return with, err
	}
	without, err := withoutTags.MatchFile(dir, name)
	return !without, err
}

// names says the lane reads the test function named so from a file it reads (laneTests): a test, example or fuzz
// target go test runs on its own (testFunction), no benchmark, whose name begins with the lane's prefix.
func (c CycleLane) names(name string) bool {
	return testFunction(name) && !strings.HasPrefix(name, "Benchmark") && strings.HasPrefix(name, c.TestPrefix)
}

// testProgress logs each top-level test of a run as it starts and ends (testevidence.GoTestOptions.Tests), as lane
// names it, so a long lane says where it is; nothing where log is nil.
func testProgress(log io.Writer, lane string) func(testevidence.TestProgress) {
	return func(progress testevidence.TestProgress) {
		if log != nil && progress.Action != "skip" {
			fmt.Fprintf(log, "land: %s: %s\n", lane, progress)
		}
	}
}
