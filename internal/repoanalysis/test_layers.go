package repoanalysis

import (
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"maps"
	"path"
	"reflect"
	"slices"
	"strings"

	"overgo/internal/gosyntax"
)

const ignoreTag = "ignore"

func neverBuilt(syntax *ast.File) bool {
	expr, err := buildConstraint(syntax)
	return err == nil && expr != nil && expr.Eval(func(string) bool { return true }) &&
		!expr.Eval(func(tag string) bool { return tag != ignoreTag })
}

// A changed edge can put an unchanged external test above its layer, or an unchanged package's closure across a
// boundary (brokenBoundaries). Read the remaining packages' imports only if the local graph changed.
func checkTestLayers(root string, base, candidate gosyntax.Snapshot) error {
	before, err := testLayers(base)
	if err != nil {
		return err
	}
	after, err := testLayers(candidate)
	if err != nil || reflect.DeepEqual(before, after) {
		return err
	}
	tree, err := gosyntax.DiscoverGo(root, "cmd", "internal")
	if err != nil {
		return err
	}
	packages, err := testLayers(tree)
	if err != nil {
		return err
	}
	var findings []error
	for _, above := range testsAboveTheirLayer(packages) {
		findings = append(findings, fmt.Errorf("%s, edit: move the test into the package it exercises", above))
	}
	for _, broken := range brokenBoundaries(packages) {
		findings = append(findings, fmt.Errorf("%s, edit: drop the first import of the chain that the package can do without, or move what needs it out of the package", broken))
	}
	return errors.Join(findings...)
}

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
		syntax, err := parser.ParseFile(token.NewFileSet(), file.Path, file.Data, parser.ImportsOnly|parser.ParseComments|parser.SkipObjectResolution)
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
			imported := gosyntax.ImportPath(spec)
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
