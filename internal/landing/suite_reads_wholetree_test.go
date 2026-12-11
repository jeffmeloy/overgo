//go:build wholetree

// The check of the held suites reads their packages' test files, so go test would key this package's suite on each of
// them: built apart, it runs in the landing's invariants stage, which holds every landing to it (SQA-721).

package landing

import (
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// heldSuites are the suites held to reading their own packages: the commit tool's and the driver's, each whose tests
// read the whole tree until its whole-tree tests were built apart and its fixtures given modules of their own
// (SQA-721), processcontrol's, two of whose tests read the turns a landing holds (SQA-750), the gate's, whose
// fixture landing read the tree's identity (SQA-751), and the store's, which could not end through suitetest while it
// read test logs through testevidence, whose run records import the store (SQA-765).
var heldSuites = []string{"./internal/landing", "./cmd/loop", "./cmd/validate", "./cmd/overgodb", "./internal/inferencesurface", "./internal/testevidence",
	"./internal/processcontrol", "./cmd/gate", "./internal/overgodb"}

// TestTheLoopsSuitesReadOnlyTheirOwnPackages holds each held suite (heldSuites), as the test stage builds it, to ending
// its run through suitetest.OwnReads, which fails a run whose own test log names a file of the module outside the
// package that is no dependency its TestMain names, or the tree's identity read, so go test keeps no pass of it. go test
// counts what a suite reads among its inputs: on 2026-11-11 the driver's identity carry copied the tree and the commit
// tool's reach invariants ran the lane discovery over it, so any change ran both suites whole again, cmd/loop for 226 s
// at e9b82cdf6 on a change it does not import (test-reuse); on 2026-12-08 an edit anywhere ran 18 to 20 suites again,
// cmd/validate's for 54 to 84 s (SQA-721). Built here and run whole with a log of this check's own, the six suites
// added 48 s to the invariants stage at d0d0199fe; each reads the log go test gives it instead, which costs nothing.
func TestTheLoopsSuitesReadOnlyTheirOwnPackages(t *testing.T) {
	t.Parallel()
	repo := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	for _, suite := range heldSuites {
		directory := filepath.Join(repo, filepath.FromSlash(suite))
		pkg := testcheck.Must(build.ImportDir(directory, 0))(t)
		ends := false
		for _, name := range slices.Concat(pkg.TestGoFiles, pkg.XTestGoFiles) {
			parsed := testcheck.Must(parser.ParseFile(token.NewFileSet(), filepath.Join(directory, name), nil, parser.SkipObjectResolution))(t)
			for _, declaration := range parsed.Decls {
				function, isFunction := declaration.(*ast.FuncDecl)
				if !isFunction || function.Recv != nil || function.Name.Name != "TestMain" {
					continue
				}
				ast.Inspect(function.Body, func(node ast.Node) bool {
					if call, isCall := node.(*ast.CallExpr); isCall {
						switch called := call.Fun.(type) {
						case *ast.SelectorExpr:
							ends = ends || called.Sel.Name == "OwnReads"
						case *ast.Ident:
							ends = ends || called.Name == "OwnReads"
						}
					}
					return !ends
				})
			}
		}
		if !ends {
			t.Errorf("%s's tests end through no suitetest.OwnReads: give the suite a TestMain that ends with it, naming what its tests depend on", suite)
		}
	}
}
