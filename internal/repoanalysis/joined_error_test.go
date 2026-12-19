package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

// joinedErrorDrops are the lines of the if statements of a file whose condition joins an error held in a variable to
// another reason by ||, and whose branch returns from a function that returns an error without that one: the caller
// reads the other reason, or none, where the failure was at hand. An error the branch reads is answered, and one that
// is the function's own named result reaches the caller. An error asked by calling for it in the condition is a
// question the code put, and one kept in a field is what a record or a builder says of itself: neither is held here. info is the file's package's types.
func joinedErrorDrops(fset *token.FileSet, file *ast.File, info *types.Info) []int {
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
	fset := token.NewFileSet()
	parsed := testcheck.Must(parser.ParseFile(fset, "p.go", fixture, parser.SkipObjectResolution))(t)
	info := &types.Info{Uses: map[*ast.Ident]types.Object{}, Defs: map[*ast.Ident]types.Object{}, Types: map[ast.Expr]types.TypeAndValue{}}
	load := testcheck.Must(liveModule())(t)
	errorsOnly := importerFunc(func(string) (*types.Package, error) {
		stated := types.NewPackage("errors", "errors")
		failure := types.Universe.Lookup("error").Type()
		text := types.NewVar(token.NoPos, stated, "text", types.Typ[types.String])
		all := types.NewVar(token.NoPos, stated, "errs", types.NewSlice(failure))
		result := types.NewTuple(types.NewVar(token.NoPos, stated, "", failure))
		stated.Scope().Insert(types.NewFunc(token.NoPos, stated, "New", types.NewSignatureType(nil, nil, nil, types.NewTuple(text), result, false)))
		stated.Scope().Insert(types.NewFunc(token.NoPos, stated, "Join", types.NewSignatureType(nil, nil, nil, types.NewTuple(all), result, true)))
		stated.MarkComplete()
		return stated, nil
	})
	testcheck.Must((&types.Config{Importer: errorsOnly}).Check("p", fset, []*ast.File{parsed}, info))(t)
	if got := joinedErrorDrops(fset, parsed, info); !slices.Equal(got, []int{9, 12, 44}) {
		t.Fatalf("the fixture's dropped errors are on lines %v, want the one beside another reason, the nested one returned as none and the one in the literal: [9 12 44]", got)
	}
	var sites []string
	for _, checked := range load.module {
		for _, file := range checked.files {
			if name := load.fset.Position(file.Pos()).Filename; !strings.HasSuffix(name, "_test.go") {
				for _, line := range joinedErrorDrops(load.fset, file, checked.info) {
					sites = append(sites, strings.TrimPrefix(name, load.root+"/")+":"+strconv.Itoa(line))
				}
			}
		}
	}
	slices.Sort(sites)
	t.Logf("%sjoined_error_dropped=%d", testevidence.ShapeCountPrefix, len(sites))
	for _, site := range sites {
		t.Errorf("%s: a branch taken for an error or another reason returns without the error; return errors.Join(err, ...) (internal/repoanalysis/joined_error_test.go)", site)
	}
}
