package landing

import (
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"strings"
)

// wholeTreeTag builds the tests that read the whole tree: a measurement's checkout copied from it, the lane discovery
// run over it, a suite's reads of other packages. go test counts what a test reads among its package's inputs, so built
// with the rest of their package's tests they would run all of that suite again on any change; built apart, the
// invariants stage runs them on every landing, and their packages' other tests are replayed until their own code
// changes (test-reuse).
const wholeTreeTag = "wholetree"

// WholeTreeRun is the go test arguments that run the whole-tree tests of root: those of every test file under cmd/ and
// internal/ that builds only under wholeTreeTag, found by that constraint as the lanes find their tagged packages
// (walkTestPackages); none when it has none (a fixture's tree). The invariants stage and validate -tests, which CI
// runs, take them from here. A hand-kept list of packages and a file suffix had left a whole-tree test elsewhere run by
// no stage (SQA-724).
func WholeTreeRun(root string) ([]string, error) {
	withTag, withoutTag := build.Default, build.Default
	withTag.BuildTags, withoutTag.BuildTags = []string{wholeTreeTag}, nil
	var names []string
	packages, err := walkTestPackages(root, func(string) bool { return false }, func(dir, name, path string) (bool, error) {
		with, err := withTag.MatchFile(dir, name)
		if err != nil || !with {
			return false, err
		}
		if without, err := withoutTag.MatchFile(dir, name); err != nil || without {
			return false, err
		}
		parsed, err := parser.ParseFile(token.NewFileSet(), path, nil, parser.SkipObjectResolution)
		if err != nil {
			return false, err
		}
		for _, declaration := range parsed.Decls {
			if function, ok := declaration.(*ast.FuncDecl); ok && function.Recv == nil && strings.HasPrefix(function.Name.Name, "Test") {
				names = append(names, function.Name.Name)
			}
		}
		return true, nil
	})
	if err != nil || len(names) == 0 {
		return nil, err
	}
	return append([]string{"-tags", wholeTreeTag, "-run", "^(" + strings.Join(names, "|") + ")$"}, packages...), nil
}
