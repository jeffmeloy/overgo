package repoanalysis

import (
	"go/ast"
	"go/token"
	"go/types"
	"slices"
	"testing"
)

// joinedErrorDrops are the lines of the if statements of a file whose condition joins an error held in a variable to
// another reason by ||, and whose branch returns from a function that returns an error without that one: the caller
// reads the other reason, or none, where the failure was at hand. An error the branch reads is answered, and one that
// is the function's own named result reaches the caller. An error asked by calling for it in the condition is a
// question the code put, and one kept in a field is what a record or a builder says of itself: neither is held here. info is the file's package's types.
func joinedErrorDrops(fset *token.FileSet, file *ast.File, info *types.Info, _ []byte) []int {
	var lines []int
	var functions []ast.Node
	ast.Inspect(file, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.FuncDecl, *ast.FuncLit:
			functions = append(functions, node)
		case *ast.IfStmt:
			if len(typed.Body.List) == 0 || !returnsError(enclosingFunction(functions, typed), info) {
				return true
			}
			if _, returns := typed.Body.List[len(typed.Body.List)-1].(*ast.ReturnStmt); !returns {
				return true
			}
			if slices.ContainsFunc(joinedErrors(typed.Cond, info), func(failure ast.Expr) bool {
				_, held := ast.Unparen(failure).(*ast.Ident)
				return held && !readsError(typed.Body, failure, info, token.NoPos, token.NoPos) && !returnedResult(functions, typed, failure, info)
			}) {
				lines = append(lines, fset.Position(typed.Pos()).Line)
			}
		}
		return true
	})
	return lines
}

// joinedErrors are the errors cond asks != nil joined by || to what else it asks.
func joinedErrors(cond ast.Expr, info *types.Info) []ast.Expr {
	compared, isBinary := ast.Unparen(cond).(*ast.BinaryExpr)
	if !isBinary || compared.Op != token.LOR {
		return nil
	}
	var asked []ast.Expr
	for _, side := range []ast.Expr{compared.X, compared.Y} {
		if failure, isFailure := nilCompared(side, token.NEQ, info); isFailure {
			asked = append(asked, failure)
		} else {
			asked = append(asked, joinedErrors(side, info)...)
		}
	}
	return asked
}

// returnsError says function declares a result of type error.
func returnsError(function ast.Node, info *types.Info) bool {
	var results *ast.FieldList
	switch typed := function.(type) {
	case *ast.FuncDecl:
		results = typed.Type.Results
	case *ast.FuncLit:
		results = typed.Type.Results
	}
	return results != nil && slices.ContainsFunc(results.List, func(field *ast.Field) bool {
		return types.Identical(info.Types[field.Type].Type, types.Universe.Lookup("error").Type())
	})
}

// TestNoErrorIsJoinedToAnotherReasonAndDropped refuses a production branch taken for an error or another reason that
// returns without the error (cleanup/errors): `if err != nil || len(rows) == 0 { return errors.New("no rows") }` tells
// the caller the table is empty where it could not be read. errors.Join(err, errors.New("no rows")) says both.
func TestNoErrorIsJoinedToAnotherReasonAndDropped(t *testing.T) {
	t.Parallel()
	const fixture = `package p

import "errors"

func load() (int, error) { return 0, nil }

func dropped() (int, error) {
	value, err := load()
	if err != nil || value < 0 {
		return 0, errors.New("negative")
	}
	if _, other := load(); value > 9 || (other != nil || value == 3) {
		return value, nil
	}
	return value, nil
}

func kept() (int, error) {
	value, err := load()
	if err != nil || value < 0 {
		return 0, errors.Join(err, errors.New("negative"))
	}
	if load2() != nil || value == 4 {
		return 0, errors.New("a question put, not an error held")
	}
	return value, nil
}

func load2() error { return nil }

func named() (value int, err error) {
	if value, err = load(); err != nil || value < 0 {
		return
	}
	return value, nil
}

func question() bool {
	value, err := load()
	if err != nil || value < 0 {
		return false
	}
	literal := func() error {
		if _, err := load(); err != nil || value == 7 {
			return errors.New("seven")
		}
		return nil
	}
	return literal() == nil
}

func loop() error {
	for range 3 {
		if _, err := load(); err != nil || len("x") == 2 {
			continue
		}
	}
	return nil
}
`
	checkErrorSites(t, fixture, []int{9, 12, 44}, joinedErrorDrops, "joined_error_dropped", "a branch taken for an error or another reason returns without the error; return errors.Join(err, ...) (internal/repoanalysis/joined_error_test.go)")
}
