package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

// unnamedErrorBranches are the lines of the if statements of a file whose condition compares an error with nil alone
// and whose body neither names that error nor fails loud: the failure becomes whatever the branch does instead, a
// built-in value, a skipped item or a silent return. An error is a name err or one ending in Err, as the tree names them;
// a branch that returns, wraps, tests (errors.Is) or says the error names it, and so does one whose condition asks more
// of it; one that returns an error of its own words from a function whose last result is an error, or panics, fails
// loud.
func unnamedErrorBranches(fset *token.FileSet, file *ast.File) []int {
	var lines []int
	var visit func(node ast.Node, results *ast.FieldList) bool
	visit = func(node ast.Node, results *ast.FieldList) bool {
		switch typed := node.(type) {
		case *ast.FuncDecl:
			if typed.Body != nil {
				ast.Inspect(typed.Body, func(inner ast.Node) bool { return inner == typed.Body || visit(inner, typed.Type.Results) })
			}
			return false
		case *ast.FuncLit:
			ast.Inspect(typed.Body, func(inner ast.Node) bool { return inner == typed.Body || visit(inner, typed.Type.Results) })
			return false
		case *ast.IfStmt:
			if unnamedErrorBranch(typed, results) {
				lines = append(lines, fset.Position(typed.Pos()).Line)
			}
		}
		return true
	}
	ast.Inspect(file, func(node ast.Node) bool { return visit(node, nil) })
	return lines
}

// unnamedErrorBranch says statement compares an error with nil alone and its body neither names it nor fails loud, in
// a function whose results are results.
func unnamedErrorBranch(statement *ast.IfStmt, results *ast.FieldList) bool {
	compared, isBinary := statement.Cond.(*ast.BinaryExpr)
	if !isBinary || compared.Op != token.NEQ {
		return false
	}
	failure, isName := compared.X.(*ast.Ident)
	against, isNil := compared.Y.(*ast.Ident)
	if !isName || !isNil || against.Name != "nil" || failure.Name != "err" && !strings.HasSuffix(failure.Name, "Err") {
		return false
	}
	returnsError := false
	if results != nil && len(results.List) > 0 {
		last, isIdent := results.List[len(results.List)-1].Type.(*ast.Ident)
		returnsError = isIdent && last.Name == "error"
	}
	answered := false
	ast.Inspect(statement.Body, func(inner ast.Node) bool {
		switch typed := inner.(type) {
		case *ast.Ident:
			answered = answered || typed.Name == failure.Name
		case *ast.ReturnStmt:
			if returnsError && len(typed.Results) > 0 {
				last, isIdent := typed.Results[len(typed.Results)-1].(*ast.Ident)
				answered = answered || !isIdent || last.Name != "nil"
			}
		case *ast.CallExpr:
			called, isIdent := typed.Fun.(*ast.Ident)
			answered = answered || isIdent && called.Name == "panic"
		case *ast.FuncLit:
			return false
		}
		return !answered
	})
	return !answered
}

// TestNoErrorFallsBackToABuiltInValue refuses an error branch a change adds that answers the error without naming it
// (implicit-invariants): a fallback hides the failure it answers, as CycleLanes' compiled-in list answered a lane whose
// packages could not be found on 2026-12-05, and RetestLanes dropped such a lane from the re-test. The branch returns
// or wraps the error, tests it for the case it means (errors.Is(err, fs.ErrNotExist)), or says it. The whole tree's
// count is logged, falling as each area is cleaned. A branch that refuses in words of its own, as one that leaves
// out git's words, which carry a person's name and address, fails loud and stands.
func TestNoErrorFallsBackToABuiltInValue(t *testing.T) {
	t.Parallel()
	const fixture = `package p

func read() (int, error) {
	value, err := load()
	if err != nil {
		return 0, nil
	}
	if statErr := stat(); statErr != nil {
		return 0, statErr
	}
	if err != nil {
		say(err)
	}
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return 0, err
	}
	if err != nil {
		return 0, errors.New("the load failed")
	}
	for range items {
		if _, err := open(); err != nil {
			continue
		}
	}
	return value, nil
}
`
	fset := token.NewFileSet()
	parsed := testcheck.Must(parser.ParseFile(fset, "p.go", fixture, parser.SkipObjectResolution))(t)
	if got := unnamedErrorBranches(fset, parsed); !slices.Equal(got, []int{5, 21}) {
		t.Fatalf("the fixture's unnamed error branches are on lines %v, want the built-in return and the skipped item, 5 and 21", got)
	}
	total, added := scanGoFiles(t, checkoutRoot, readAddedLines(t, checkoutRoot), false, unnamedErrorBranches)
	t.Logf("%sunnamed_error_branch=%d", testevidence.ShapeCountPrefix, total)
	for _, site := range added {
		t.Errorf("%s:%d: answers an error without naming it; return, wrap, test (errors.Is) or say it", site.file, site.line)
	}
}
