package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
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

// unnamedErrorBranch says statement compares an error with nil and its body neither names it nor fails loud, in a
// function whose results are results: an error named alone in the condition (comparedWithNil), or a call's result
// anywhere in it, which leaves nothing to name (SQA-685: an unreadable record read as empty through an inline
// `if jsonfile.Decode(...) != nil` that the rule had not seen).
func unnamedErrorBranch(statement *ast.IfStmt, results *ast.FieldList) bool {
	name, call := comparedWithNil(statement.Cond, true)
	if name == "" && !call {
		return false
	}
	failure := &ast.Ident{Name: name}
	returnsError := false
	if results != nil && len(results.List) > 0 {
		last, isIdent := results.List[len(results.List)-1].Type.(*ast.Ident)
		returnsError = isIdent && last.Name == "error"
	}
	answered := false
	ast.Inspect(statement.Body, func(inner ast.Node) bool {
		switch typed := inner.(type) {
		case *ast.Ident:
			answered = answered || failure.Name != "" && typed.Name == failure.Name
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

// comparedWithNil finds in cond what it compares with nil and answers unnamed: an error named err or ending in Err that
// the whole condition compares with nil alone (a condition that asks more of it, as errors.Is, names it), and whether a
// call's result is compared with nil anywhere among conditions joined by && and ||. A call's result compared with nil
// is read as an error's, as it most often is; one that is not is named first (if found := f(); found != nil), and a
// context's Err() is no error to answer.
func comparedWithNil(cond ast.Expr, alone bool) (name string, call bool) {
	compared, isBinary := ast.Unparen(cond).(*ast.BinaryExpr)
	if !isBinary {
		return "", false
	}
	if compared.Op == token.LAND || compared.Op == token.LOR {
		_, left := comparedWithNil(compared.X, false)
		_, right := comparedWithNil(compared.Y, false)
		return "", left || right
	}
	against, isNil := compared.Y.(*ast.Ident)
	if compared.Op != token.NEQ || !isNil || against.Name != "nil" {
		return "", false
	}
	switch typed := ast.Unparen(compared.X).(type) {
	case *ast.CallExpr:
		// A context's Err says whether it is cancelled, a state to act on, not a failure to answer.
		method, isMethod := typed.Fun.(*ast.SelectorExpr)
		return "", !isMethod || method.Sel.Name != "Err" || len(typed.Args) != 0
	case *ast.Ident:
		if alone && (typed.Name == "err" || strings.HasSuffix(typed.Name, "Err")) {
			return typed.Name, false
		}
	}
	return "", false
}

// TestNoErrorFallsBackToABuiltInValue refuses an error branch a change adds that answers the error without naming it
// (implicit-invariants): a fallback hides the failure it answers, as CycleLanes' compiled-in list answered a lane whose
// packages could not be found on 2026-12-05, and RetestLanes dropped such a lane from the re-test. The branch returns
// or wraps the error, tests it for the case it means (errors.Is(err, fs.ErrNotExist)), or says it. The whole tree's
// count is logged, falling as each area is cleaned. A branch that refuses in words of its own, as one that leaves
// out git's words, which carry a person's name and address, fails loud and stands.
// namedAreas are the directories whose error branches have been read (implicit-invariants/rest-of-tree): the rule refuses
// every unnamed one there, not only an added one, so an area once read stays named. The list grows area by area until it
// holds the tree.
var namedAreas = []string{"internal/jinja", "internal/latentimage", "internal/overgodbimport"}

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
	if decode(path) != nil {
		return 0, nil
	}
	if ready && decode(path) != nil {
		return 0, errors.New("the record cannot be read")
	}
	if ctx.Err() != nil {
		return 0, nil
	}
	return value, nil
}
`
	fset := token.NewFileSet()
	parsed := testcheck.Must(parser.ParseFile(fset, "p.go", fixture, parser.SkipObjectResolution))(t)
	if got := unnamedErrorBranches(fset, parsed); !slices.Equal(got, []int{5, 21, 25}) {
		t.Fatalf("the fixture's unnamed error branches are on lines %v, want the built-in return, the skipped item and the inline call's built-in return, 5, 21 and 25", got)
	}
	lines := readAddedLines(t, checkoutRoot)
	// A named area is read whole: every line of its files is held as an added one.
	for _, area := range namedAreas {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(checkoutRoot, filepath.FromSlash(area)), func(path string, entry fs.DirEntry, err error) error {
			if err != nil || entry.IsDir() || !strings.HasSuffix(path, ".go") {
				return err
			}
			lines[filepath.ToSlash(testcheck.Must(filepath.Rel(checkoutRoot, path))(t))] = fileAddedLines{all: true}
			return nil
		}))
	}
	total, added := scanGoFiles(t, checkoutRoot, lines, false, unnamedErrorBranches)
	t.Logf("%sunnamed_error_branch=%d", testevidence.ShapeCountPrefix, total)
	for _, site := range added {
		t.Errorf("%s:%d: answers an error without naming it; return, wrap, test (errors.Is) or say it", site.file, site.line)
	}
}
