//go:build wholetree

package repoanalysis

import (
	"maps"
	"path"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// testedPackage is what one package of the module imports of the module, by the files of each kind, under any build:
// production, internal test and external test (package p_test).
type testedPackage struct {
	production, internal, external map[string]bool
}

// testLayers are the packages of the tree's Go files, by import path, each with what its files import of the module
// under any build that takes them (neverBuilt files and testdata aside, as go builds neither).
func testLayers(tree gosyntax.Snapshot) (map[string]*testedPackage, error) {
	packages := map[string]*testedPackage{}
	for _, file := range tree.Files {
		directory := path.Dir(file.Path)
		if slices.ContainsFunc(strings.Split(directory, "/"), func(part string) bool {
			return part == "testdata" || strings.HasPrefix(part, "_") || strings.HasPrefix(part, ".")
		}) {
			continue
		}
		syntax, err := file.Syntax()
		if err != nil {
			return nil, err
		}
		if neverBuilt(syntax) {
			continue
		}
		importPath := modulePrefix + directory
		tested := packages[importPath]
		if tested == nil {
			tested = &testedPackage{production: map[string]bool{}, internal: map[string]bool{}, external: map[string]bool{}}
			packages[importPath] = tested
		}
		kind := tested.production
		if strings.HasSuffix(file.Path, "_test.go") {
			kind = tested.internal
			if strings.HasSuffix(syntax.Name.Name, "_test") {
				kind = tested.external
			}
		}
		for _, spec := range syntax.Imports {
			imported, err := strconv.Unquote(spec.Path.Value)
			if err != nil {
				return nil, err
			}
			if strings.HasPrefix(imported, modulePrefix) && imported != importPath {
				kind[imported] = true
			}
		}
	}
	return packages, nil
}

// testsAboveTheirLayer are the imports of each package's external tests that reach a package above it, said one to a
// line and sorted. A package is above p where its production code reaches p: only an external test can import one,
// since in an internal test it would close an import cycle, which Go refuses, so such a test exercises the higher
// layer and belongs in its package. A test helper, a package that only tests and other helpers import, may be above
// p, as p's own helpers are (overgodbtest, modeltest), but what it reaches above p is held as the test's own import.
func testsAboveTheirLayer(packages map[string]*testedPackage) []string {
	closures := map[string]map[string]bool{}
	var closure func(string) map[string]bool
	closure = func(importPath string) map[string]bool {
		if reached, done := closures[importPath]; done {
			return reached
		}
		reached := map[string]bool{importPath: true}
		closures[importPath] = reached
		if tested := packages[importPath]; tested != nil {
			for imported := range tested.production {
				maps.Copy(reached, closure(imported))
			}
		}
		return reached
	}
	// The helpers are the largest set of packages, each imported by some test, that no production code outside the set
	// imports: a command or a package any command or library imports is none.
	helpers := map[string]bool{}
	for _, tested := range packages {
		for imported := range tested.internal {
			helpers[imported] = true
		}
		for imported := range tested.external {
			helpers[imported] = true
		}
	}
	for changed := true; changed; {
		changed = false
		for importPath, tested := range packages {
			if helpers[importPath] {
				continue
			}
			for imported := range tested.production {
				changed = changed || helpers[imported]
				delete(helpers, imported)
			}
		}
	}
	var above []string
	for importPath, tested := range packages {
		for imported := range tested.external {
			reached := slices.Sorted(maps.Keys(closure(imported)))
			reached = slices.DeleteFunc(reached, func(reached string) bool {
				return reached == importPath || helpers[reached] || !closure(reached)[importPath]
			})
			if len(reached) > 0 {
				above = append(above, importPath+"'s external tests import "+imported+", which reaches "+strings.Join(reached, ", ")+" above it")
			}
		}
	}
	slices.Sort(above)
	return above
}

// TestNoTestImportsAboveItsLayer holds each package's external tests to importing no package above it
// (testsAboveTheirLayer), each test that exercises a higher layer living in that layer's package (SQA-765). go test
// builds a package's tests with every package they import and keeps their pass until one changes: internal/overgodb's
// catalog-retention tests imported internal/modelrecipe and internal/dataset, 30 packages its own 12 do not reach, so
// the models-host lane ran TestLongStoreLifecycles again for 5 minutes on commits that changed none of them, and
// eight more packages' tests took in 11 to 67 packages from above. The layers are the import graph's own, so no list
// is kept: a fixture pins a test of a low package importing one above it, directly or through a helper, as refused,
// and one importing a package beside it or its own helper as held.
func TestNoTestImportsAboveItsLayer(t *testing.T) {
	t.Parallel()
	fixture := t.TempDir()
	files := map[string]string{
		"internal/low/low.go":                 "package low\n",
		"internal/low/low_test.go":            "package low_test\n\nimport (\n\t_ \"overgo/internal/beside\"\n\t_ \"overgo/internal/low/lowtest\"\n)\n",
		"internal/low/lowtest/lowtest.go":     "package lowtest\n\nimport _ \"overgo/internal/low\"\n",
		"internal/beside/beside.go":           "package beside\n",
		"internal/high/high.go":               "package high\n\nimport _ \"overgo/internal/low\"\n",
		"internal/high/high_test.go":          "package high_test\n\nimport _ \"overgo/internal/higher/highertest\"\n",
		"internal/higher/higher.go":           "package higher\n\nimport _ \"overgo/internal/high\"\n",
		"internal/higher/highertest/ht.go":    "package highertest\n\nimport _ \"overgo/internal/higher\"\n",
		"internal/beside/beside_test.go":      "package beside_test\n\nimport _ \"overgo/internal/high\"\n",
		"internal/low/generate_ignored.go":    "//go:build ignore\n\npackage main\n\nimport _ \"overgo/internal/high\"\n",
		"internal/low/testdata/fixture.go":    "package fixture\n\nimport _ \"overgo/internal/high\"\n",
		"internal/low/upward_cuda_test.go":    "//go:build cudatest\n\npackage low_test\n\nimport _ \"overgo/internal/high\"\n",
		"cmd/tool/main.go":                    "package main\n\nimport _ \"overgo/internal/higher\"\n",
		"internal/high/high_internal_test.go": "package high\n\nimport _ \"overgo/internal/beside\"\n",
	}
	var relatives []string
	for name, content := range files {
		testcheck.WriteTextFile(t, fixture, name, content)
		relatives = append(relatives, name)
	}
	got := testsAboveTheirLayer(testcheck.Must(testLayers(testcheck.Must(gosyntax.LoadGo(fixture, relatives))(t)))(t))
	want := []string{
		"overgo/internal/high's external tests import overgo/internal/higher/highertest, which reaches overgo/internal/higher above it",
		"overgo/internal/low's external tests import overgo/internal/high, which reaches overgo/internal/high above it",
	}
	if !slices.Equal(got, want) {
		t.Fatalf("the fixture's tests above their layer are\n%s\nwant\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
	for _, above := range testsAboveTheirLayer(testcheck.Must(testLayers(testcheck.Must(liveTree())(t)))(t)) {
		t.Errorf("%s: move the test into the package it exercises", above)
	}
}
