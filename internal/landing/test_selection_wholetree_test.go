//go:build wholetree

package landing

import (
	"cmp"
	"fmt"
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/clioptions"
	"overgo/internal/testcheck"
)

// untaggedBuild names the build of the gate's own run of every package, which no tag selects: plain go test.
const untaggedBuild = "untagged"

// buildName names a run's build by its tags, the gate's own run by none.
func buildName(tags []string) string { return cmp.Or(strings.Join(tags, ","), untaggedBuild) }

// crashHarnessTag builds overgodb's crash recorder and the tests it drives, which no lane runs: overgodb's durable
// operations test builds and runs them itself, in a go test of its own under this tag.
const crashHarnessTag = "crashpoints"

// testIdentity is one test the tree declares: its package, as go names it from the checkout's root (./directory), and
// its name.
type testIdentity struct{ pkg, name string }

// String is the identity as a run's record keys its test, package then name.
func (identity testIdentity) String() string { return identity.pkg + " " + identity.name }

// testSelection is, for each test the tree declares, the builds of the runs of tests that compile it (laneBuildContexts)
// and whether the crash harness's build does (crashHarnessTag).
type testSelection struct {
	built   map[testIdentity][]string
	harness map[testIdentity]bool
}

// selectionOf reads every test function, example and fuzz target the test files under cmd/ and internal/ of the checkout
// at root declare, each with the builds of the runs, builds, that compile its file: go's own reading of its constraint
// and name on this host, whose builds use cgo as the tree's CUDA libraries need, by exact identity, so no count stands
// in for which tests a build holds.
func selectionOf(t *testing.T, root string, builds [][]string) testSelection {
	t.Helper()
	selection := testSelection{built: map[testIdentity][]string{}, harness: map[testIdentity]bool{}}
	harness := build.Default
	harness.BuildTags = []string{crashHarnessTag}
	for _, top := range []string{"internal", "cmd"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(root, top), func(path string, entry fs.DirEntry, err error) error {
			// go builds no package under testdata, or a directory named with a leading dot or underscore.
			if err == nil && entry.IsDir() && (entry.Name() == "testdata" || strings.HasPrefix(entry.Name(), ".") || strings.HasPrefix(entry.Name(), "_")) {
				return fs.SkipDir
			}
			if err != nil || entry.IsDir() || !strings.HasSuffix(path, "_test.go") {
				return err
			}
			directory, name := filepath.Split(path)
			var compiled []string
			for _, tags := range builds {
				context := build.Default
				context.BuildTags = tags
				if testcheck.Must(context.MatchFile(directory, name))(t) {
					compiled = append(compiled, buildName(tags))
				}
			}
			harnessed := testcheck.Must(harness.MatchFile(directory, name))(t)
			pkg := "./" + filepath.ToSlash(testcheck.Must(filepath.Rel(root, filepath.Clean(directory)))(t))
			for _, declaration := range testcheck.Must(parser.ParseFile(token.NewFileSet(), path, nil, parser.SkipObjectResolution))(t).Decls {
				function, ok := declaration.(*ast.FuncDecl)
				if ok && function.Recv == nil && testFunction(function.Name.Name) && !strings.HasPrefix(function.Name.Name, "Benchmark") {
					identity := testIdentity{pkg, function.Name.Name}
					selection.built[identity], selection.harness[identity] = compiled, harnessed
				}
			}
			return nil
		}))
	}
	return selection
}

// problems are the tests the selection leaves out of every run, each named: one no run's build compiles and the crash
// harness's does not; one the untagged build leaves out that two runs' builds compile, which no portability boundary
// gives one run; and one a lane names by its prefix in a package the lane does not run, which runs only where it skips.
func (selection testSelection) problems(lanes []lane) []string {
	var problems []string
	for _, identity := range slices.SortedFunc(maps.Keys(selection.built), func(a, b testIdentity) int { return strings.Compare(a.String(), b.String()) }) {
		built := selection.built[identity]
		switch {
		case len(built) == 0 && !selection.harness[identity]:
			problems = append(problems, fmt.Sprintf("%s: no run's build compiles it: give its file one run's tags", identity))
		case len(built) > 1 && !slices.Contains(built, untaggedBuild):
			problems = append(problems, fmt.Sprintf("%s: the builds %s each compile it and the untagged build does not, so no one run owns it: give its file one run's tags", identity, strings.Join(built, " and ")))
		}
		for _, candidate := range lanes {
			if candidate.testPrefix != "" && strings.HasPrefix(identity.name, candidate.testPrefix) && !slices.Contains(candidate.packages, identity.pkg) {
				problems = append(problems, fmt.Sprintf("%s: the %s lane runs its tests by that name, in %s alone, and it skips elsewhere: move it there", identity, candidate.name, strings.Join(candidate.packages, ", ")))
			}
		}
	}
	return problems
}

// TestSelectionPreservesPortableBuildsAndCoverage holds the test selectors the tree keeps (SQA-779) to what they are
// for: plain go test of every package stays portable, building no device, real-model or whole-tree test, and every
// test the tree declares is compiled by the build of a run of tests, by exact package and name, the untagged build's
// or one tagged run's alone, and a test a lane names by its prefix sits where that lane runs it. The builds are the
// runs' own (laneBuildContexts). Every selector stands: each tagged build compiles tests the others leave out, and no
// test is run by two (6,437 tests at fa8867657, none uncovered, none run twice), so a consolidation saves no run and
// moves device or real-model tests into the portable build. It replaces the file-by-file check
// (TestEveryTestFileBuildsWhereARunBuildsIt), whose faults it replays: a tag no run builds (SQA-737's two files under
// //go:build models), a constraint two runs' tags meet in, ignore, and a file renamed to build on Windows alone. A test
// moved out of every run beside one added is named though the count of compiled tests holds, a browser test outside
// the webui lane's packages is named, and a test the crash harness builds stands.
func TestSelectionPreservesPortableBuildsAndCoverage(t *testing.T) {
	t.Parallel()
	repo := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	builds := laneBuildContexts(t.Context())
	lanes := testcheck.Must(lanesOf(t.Context(), repo))(t)
	tree := selectionOf(t, repo, builds)
	for _, problem := range tree.problems(lanes) {
		t.Error(problem)
	}
	owned := map[string]int{}
	for _, built := range tree.built {
		switch {
		case slices.Contains(built, untaggedBuild):
			owned[untaggedBuild]++
		case len(built) == 1:
			owned[built[0]]++
		}
	}
	for _, tags := range builds {
		if owned[buildName(tags)] == 0 {
			t.Errorf("the %s build compiles no test the others leave out; it selects nothing", buildName(tags))
		}
	}

	fixture := t.TempDir()
	write := func(files map[string]string) {
		t.Helper()
		for name, body := range files {
			testcheck.WriteTextFile(t, fixture, name, body)
		}
	}
	test := func(constraint, name string) string {
		if constraint != "" {
			constraint = "//go:build " + constraint + "\n\n"
		}
		return constraint + "package p\n\nimport \"testing\"\n\nfunc " + name + "(t *testing.T) {}\n"
	}
	write(map[string]string{
		"cmd/c/c_test.go":              test("", "TestCommand"),
		"internal/p/p_test.go":         test("", "TestHost"),
		"internal/p/device_test.go":    test(cudaTag, "TestDevice"),
		"internal/p/models_test.go":    test("models", "TestModels"),
		"internal/p/meet_test.go":      test(cudaTag+" && modeltest", "TestMeet"),
		"internal/p/ignored_test.go":   test("ignore", "TestIgnored"),
		"internal/p/p_windows_test.go": test("", "TestWindows"),
		"internal/p/either_test.go":    test(cudaTag+" || modeltest", "TestEither"),
		"internal/p/browser_test.go":   test("", clioptions.BrowserTestPrefix+"Stray"),
		"internal/h/faults_test.go":    test(crashHarnessTag, "TestFault"),
	})
	webui := slices.IndexFunc(lanes, func(candidate lane) bool { return candidate.testPrefix == clioptions.BrowserTestPrefix })
	if webui < 0 {
		t.Fatalf("no lane runs the tests named %s", clioptions.BrowserTestPrefix)
	}
	want := []string{
		"./internal/p TestEither: the builds " + cudaTag + " and " + CycleTags + " each compile it and the untagged build does not, so no one run owns it: give its file one run's tags",
		"./internal/p TestIgnored: no run's build compiles it: give its file one run's tags",
		"./internal/p TestMeet: no run's build compiles it: give its file one run's tags",
		"./internal/p TestModels: no run's build compiles it: give its file one run's tags",
		"./internal/p " + clioptions.BrowserTestPrefix + "Stray: the webui lane runs its tests by that name, in " + strings.Join(lanes[webui].packages, ", ") + " alone, and it skips elsewhere: move it there",
		"./internal/p TestWindows: no run's build compiles it: give its file one run's tags",
	}
	slices.Sort(want)
	got := selectionOf(t, fixture, builds).problems(lanes[webui : webui+1])
	if slices.Sort(got); !slices.Equal(got, want) {
		t.Errorf("the replayed faults were judged\n%s\nwant\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
	compiled := func(selection testSelection) (count int) {
		for _, built := range selection.built {
			if len(built) > 0 {
				count++
			}
		}
		return count
	}
	before := selectionOf(t, fixture, builds)
	testcheck.NoError(t, os.Remove(filepath.Join(fixture, "internal/p/device_test.go")))
	write(map[string]string{"internal/p/device_meet_test.go": test(cudaTag+" && modeltest", "TestDevice"), "internal/p/added_test.go": test(cudaTag, "TestAdded")})
	after := selectionOf(t, fixture, builds)
	if moved := "./internal/p TestDevice: no run's build compiles it: give its file one run's tags"; compiled(after) != compiled(before) || !slices.Contains(after.problems(nil), moved) {
		t.Errorf("with TestDevice moved out of every run beside TestAdded, %d tests compile where %d did, judged\n%s\nwant it named though the count holds", compiled(after), compiled(before), strings.Join(after.problems(nil), "\n"))
	}
}
