package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

// valueThenCheckLines returns the line numbers of pairs in a test file that
// take a call's value and check its error in two statements, v, err := f() then
// testcheck.NoError(t, err), which testcheck.Must says in one expression.
func valueThenCheckLines(fset *token.FileSet, file *ast.File) []int {
	pairs := ValueThenChecks(file, "testcheck")
	lines := make([]int, 0, len(pairs))
	for _, pair := range pairs {
		lines = append(lines, fset.Position(pair.Assign.Pos()).Line)
	}
	return lines
}

// TestATestTakesACallsValueInOneExpression pins the value-then-check matcher
// used by the gate fix stage and logs the whole-tree shape count without
// refusing landings (SQA-603).
func TestATestTakesACallsValueInOneExpression(t *testing.T) {
	t.Parallel()
	const fixture = `package p

func checked(t *testing.T) {
	data, err := os.ReadFile(path)
	testcheck.NoError(t, err)
	data, err = os.ReadFile(path)
	testcheck.NoError(t, err)
	other, err := os.ReadFile(path)
	require.NoError(t, err)
	err := run()
	testcheck.NoError(t, err)
	value, err := cached, nil
	testcheck.NoError(t, err)
}
`
	fset := token.NewFileSet()
	parsed := testcheck.Must(parser.ParseFile(fset, "p_test.go", fixture, parser.SkipObjectResolution))(t)
	if got := len(valueThenCheckLines(fset, parsed)); got != 2 {
		t.Fatalf("the fixture holds %d value-then-check pairs, want the defined and the assigned one", got)
	}
	total, _ := scanGoFiles(t, checkoutRoot, addedLineSet{}, true, valueThenCheckLines)
	t.Logf("%svalue_then_check=%d", testevidence.ShapeCountPrefix, total)
}
