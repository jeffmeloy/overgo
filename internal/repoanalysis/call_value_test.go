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
	var lines []int
	ast.Inspect(file, func(node ast.Node) bool {
		block, isBlock := node.(*ast.BlockStmt)
		if !isBlock {
			return true
		}
		for index := 0; index+1 < len(block.List); index++ {
			assign, isAssign := block.List[index].(*ast.AssignStmt)
			if !isAssign || len(assign.Lhs) != 2 || len(assign.Rhs) != 1 || !isNamed(assign.Lhs[1], "err") {
				continue
			}
			if _, isCall := assign.Rhs[0].(*ast.CallExpr); !isCall {
				continue
			}
			check, isExpression := block.List[index+1].(*ast.ExprStmt)
			if !isExpression {
				continue
			}
			call, isCall := check.X.(*ast.CallExpr)
			if !isCall || len(call.Args) != 2 || !isNamed(call.Args[1], "err") {
				continue
			}
			if selector, isSelector := call.Fun.(*ast.SelectorExpr); isSelector && isNamed(selector.X, "testcheck") && selector.Sel.Name == "NoError" {
				lines = append(lines, fset.Position(assign.Pos()).Line)
				index++
			}
		}
		return true
	})
	return lines
}

// TestATestTakesACallsValueInOneExpression refuses any new value-then-check
// pair added by a change, while logging the whole-tree count without failing on
// pre-existing lines.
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
	total, added := scanTestFiles(t, checkoutRoot, readAddedLines(t, checkoutRoot), valueThenCheckLines)
	t.Logf("%svalue_then_check=%d", testevidence.ShapeCountPrefix, total)
	for _, site := range added {
		t.Errorf("%s:%d: takes a call's value and checks its error in two statements; use testcheck.Must", site.file, site.line)
	}
}
