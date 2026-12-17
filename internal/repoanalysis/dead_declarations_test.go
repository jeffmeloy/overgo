package repoanalysis

import (
	"go/ast"
	"go/token"
	"maps"
	"path"
	"regexp"
	"slices"
	"strconv"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// reachedByNothing lists the keys of the functions and methods of the module at root that no command and no test reaches.
func reachedByNothing(t *testing.T, root string, outside map[string]bool) []string {
	t.Helper()
	reach := testcheck.Must(reachTypes(t.Context(), root, outside, true))(t)
	var nothing []string
	for _, function := range reach.functions {
		if !reach.entered[function.at] {
			nothing = append(nothing, function.key)
		}
	}
	// Declarations reached only in platform-tagged tests on the other supported
	// system (windows or linux) are still reached by tests.
	for _, targetOS := range []string{"windows", "linux"} {
		if len(nothing) == 0 {
			break
		}
		if otherReach, err := reachTypesEnv(t.Context(), root, outside, true, []string{"GOOS=" + targetOS, "CGO_ENABLED=0"}); err == nil {
			reached := map[string]bool{}
			for _, function := range otherReach.functions {
				if otherReach.entered[function.at] {
					reached[function.key] = true
				}
			}
			nothing = slices.DeleteFunc(nothing, func(key string) bool { return reached[key] })
		}
	}
	slices.Sort(nothing)
	return slices.Compact(nothing)
}

// testEntry is the name of a function go test calls itself, which no file need name.
var testEntry = regexp.MustCompile(`^(Test|Benchmark|Fuzz|Example)([^a-z]|$)`)

// unnamedTestHelpers lists, for the module at root, the functions and the unexported methods its test files declare
// that nothing in their directory reaches by name, behind any build tag: go test calls a test itself, and a helper only
// by its name, in code or as a string that is exactly the name (internal/overgodb's crash recorder rewrites calls to
// its helpers with ast.NewIdent("crashSync")). What is not such a helper (a test, a variable, production code) reaches
// what it names, and a helper reached reaches what it names, so one only itself or another unreached helper names is
// unreached. An exported method may answer an interface outside the package, so only unexported ones are read.
func unnamedTestHelpers(t *testing.T, root string) []string {
	t.Helper()
	// names are the names node says, own aside.
	names := func(node ast.Node, own *ast.Ident) (said []string) {
		ast.Inspect(node, func(inner ast.Node) bool {
			switch value := inner.(type) {
			case *ast.Ident:
				if value != own {
					said = append(said, value.Name)
				}
			case *ast.BasicLit:
				if text, err := strconv.Unquote(value.Value); value.Kind == token.STRING && err == nil && token.IsIdentifier(text) {
					said = append(said, text)
				}
			}
			return true
		})
		return said
	}
	var unnamed []string
	var snapshot gosyntax.Snapshot
	if root == checkoutRoot {
		snapshot = testcheck.Must(liveTreeCmdFirst())(t)
	} else {
		snapshot = testcheck.Must(gosyntax.DiscoverGo(root, "cmd", "internal"))(t)
	}
	byDir := map[string][]gosyntax.File{}
	for _, file := range snapshot.Files {
		if !Testdata(file.Path) {
			dir := path.Dir(file.Path)
			byDir[dir] = append(byDir[dir], file)
		}
	}
	for _, files := range byDir {
		helpers, says := map[string][]string{}, map[string][]string{}
		var named []string
		for _, file := range files {
			syntax := testcheck.Must(file.Syntax())(t)
			relative := file.Path
			for _, declaration := range syntax.Decls {
				function, isFunction := declaration.(*ast.FuncDecl)
				if !isFunction || !file.Test || function.Name.Name == "init" || function.Name.Name == "TestMain" ||
					testEntry.MatchString(function.Name.Name) || function.Recv != nil && ast.IsExported(function.Name.Name) {
					named = append(named, names(declaration, nil)...)
					continue
				}
				helpers[function.Name.Name] = append(helpers[function.Name.Name], relative+" "+declarationName(function))
				says[function.Name.Name] = append(says[function.Name.Name], names(declaration, function.Name)...)
			}
		}
		reached := map[string]bool{}
		for len(named) > 0 {
			name := named[len(named)-1]
			named = named[:len(named)-1]
			if helpers[name] != nil && !reached[name] {
				reached[name] = true
				named = append(named, says[name]...)
			}
		}
		for name, at := range helpers {
			if !reached[name] {
				unnamed = append(unnamed, at...)
			}
		}
	}
	slices.Sort(unnamed)
	return unnamed
}

// TestNoDeclarationIsReachedByNothing holds the census's dead class to what nothing reaches: a function or method no
// command and no test reaches is kept as dead, or as a prototype of a model family, which stays, and one kept as dead
// is reached by nothing. A test reaches what it names, and what test support it calls names, behind any build tag the
// tests build behind. The dead outside the inference surface are deleted, and those inside wait for surface-folds,
// which moves the surface's keys once. Test support is held to the same: a function of a package no command links, or
// one that takes a testing.TB, that no test reaches, and a helper a test file declares that no file of its package
// names, is reported (delete-dead-code: the survey at 6c50922d5 found 7 and 15 such the check had let pass).
func TestNoDeclarationIsReachedByNothing(t *testing.T) {
	t.Parallel()
	fixture := fixtureModule(t, map[string]string{
		"cmd/tool/main.go":    "package main\n\nimport \"overgo/internal/lib\"\n\nfunc main() { lib.Use() }\n",
		"internal/lib/lib.go": "package lib\n\nfunc Use() {}\n\nfunc Tested() {}\n\nfunc Supported() {}\n\nfunc Idle() {}\n",
		"internal/lib/lib_test.go": "package lib\n\nimport \"testing\"\n\nfunc TestTested(t *testing.T) { Tested(); named() }\n\n" +
			"func named() {}\n\nfunc unnamed() {}\n\nfunc recursive(n int) int { if n == 0 { return 0 }; return recursive(n - 1) }\n\ntype probe struct{}\n\nfunc (probe) String() string { return \"\" }\n\nfunc (probe) quiet() {}\n",
		"internal/libtest/libtest.go": "package libtest\n\nimport (\n\t\"testing\"\n\n\t\"overgo/internal/lib\"\n)\n\nfunc Fixture() { lib.Supported() }\n\n" +
			"func Unused() {}\n\nfunc Helper(t testing.TB) { t.Helper() }\n",
		"internal/other/other.go": "package other\n",
		"internal/other/other_test.go": "package other\n\nimport (\n\t\"testing\"\n\n\t\"overgo/internal/libtest\"\n)\n\n" +
			"func TestOther(t *testing.T) { libtest.Fixture() }\n",
	})
	want := []string{"internal/lib/lib.go Idle", "internal/libtest/libtest.go Helper", "internal/libtest/libtest.go Unused"}
	if got := reachedByNothing(t, fixture, nil); !slices.Equal(got, want) {
		t.Errorf("a function a test calls, and one test support calls for a test, are reached, and those nothing calls, test support's among them, are not: reached by nothing = %q, want %q", got, want)
	}
	if got := unnamedTestHelpers(t, fixture); !slices.Equal(got, []string{"internal/lib/lib_test.go probe.quiet", "internal/lib/lib_test.go recursive", "internal/lib/lib_test.go unnamed"}) {
		t.Errorf("a test file's helpers no file names = %q, want unnamed, the one only itself calls and probe.quiet, not the test, the named helper or the exported method", got)
	}

	outside := testcheck.Must(liveOutside())(t)
	// The tagged walk shares its input with readers of the ordinary build.
	host := testcheck.Must(liveModule())(t)
	exports := maps.Clone(host.exports)
	listings := map[string]listedPackage{}
	for name, checked := range host.module {
		listings[name] = *checked.listed
	}
	nothing := reachedByNothing(t, checkoutRoot, outside)
	if !maps.Equal(exports, host.exports) {
		t.Error("tagged test imports changed production export paths")
	}
	for name, before := range listings {
		after := host.module[name].listed
		if !slices.Equal(before.TestGoFiles, after.TestGoFiles) || !slices.Equal(before.XTestGoFiles, after.XTestGoFiles) ||
			!slices.Equal(before.TestImports, after.TestImports) || !slices.Equal(before.XTestImports, after.XTestImports) {
			t.Errorf("tagged tests changed the ordinary build of %s", name)
		}
	}
	for _, key := range nothing {
		t.Errorf("no command and no test reaches %s, so delete it", key)
	}
	for _, key := range unnamedTestHelpers(t, checkoutRoot) {
		t.Errorf("no file of its package names the test helper %s, so delete it", key)
	}
}
