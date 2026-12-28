package repoanalysis

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

// infallibleWriters are the types whose writes return an error only to be io.Writers: each documents it as always nil.
var infallibleWriters = []string{"hash.Hash", "hash.Hash32", "hash.Hash64", "strings.Builder", "bytes.Buffer"}

// blankedErrors are the lines of a file that assign an error to the blank identifier in a function that returns an
// error, and so could have returned that one. An error of a writer that has none (infallibleWriters) is nothing lost,
// and one a comment on the line or directly above it speaks for was dropped for a reason the reader is given, which
// the blanks directly below it share. source is the file's text and info its package's types.
func blankedErrors(fset *token.FileSet, file *ast.File, info *types.Info, source []byte) []int {
	text := strings.Split(string(source), "\n")
	var lines []int
	var functions []ast.Node
	spoken := map[int]bool{}
	ast.Inspect(file, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.FuncDecl, *ast.FuncLit:
			functions = append(functions, node)
		case *ast.AssignStmt:
			if !blanksError(typed, info) || !returnsError(enclosingFunction(functions, typed), info) {
				return true
			}
			first, last := fset.Position(typed.Pos()).Line, fset.Position(typed.End()).Line
			above := strings.TrimSpace(text[max(first-2, 0)])
			if strings.HasPrefix(above, "//") || spoken[first-1] || strings.Contains(text[last-1], " // ") {
				spoken[last] = true
				return true
			}
			lines = append(lines, first)
		}
		return true
	})
	return lines
}

// blanksError says assigned gives the blank identifier an error a call returned, other than an infallible writer's.
func blanksError(assigned *ast.AssignStmt, info *types.Info) bool {
	failure := types.Universe.Lookup("error").Type()
	for index, target := range assigned.Lhs {
		if named, isIdent := target.(*ast.Ident); !isIdent || named.Name != "_" {
			continue
		}
		value, result := assigned.Rhs[0], 0
		if len(assigned.Rhs) == len(assigned.Lhs) {
			value = assigned.Rhs[index]
		} else {
			result = index
		}
		call, isCall := ast.Unparen(value).(*ast.CallExpr)
		if !isCall || infallible(call, info) {
			continue
		}
		given := info.Types[value].Type
		if several, isTuple := given.(*types.Tuple); isTuple && result < several.Len() {
			given = several.At(result).Type()
		}
		if given != nil && types.Identical(given, failure) {
			return true
		}
	}
	return false
}

// infallible says call writes to a writer whose error is always nil: by its own method, or as a function's first
// argument (fmt.Fprintf, io.WriteString, binary.Write).
func infallible(call *ast.CallExpr, info *types.Info) bool {
	var writers []ast.Expr
	if method, isSelector := ast.Unparen(call.Fun).(*ast.SelectorExpr); isSelector {
		writers = append(writers, method.X)
	}
	if len(call.Args) > 0 {
		writers = append(writers, call.Args[0])
	}
	return slices.ContainsFunc(writers, func(writer ast.Expr) bool {
		known := info.Types[writer]
		return known.Type != nil && slices.Contains(infallibleWriters, strings.TrimPrefix(known.Type.String(), "*"))
	})
}

// TestNoBlankDiscardsAnError refuses a production error assigned to _ where its function returns one (cleanup/errors):
// a file that did not close, a removal that failed or a value read from a failed call was gone without a word. Return
// it, joined to the failure at hand (errors.Join), or say above it why nothing is owed for it.
func TestNoBlankDiscardsAnError(t *testing.T) {
	t.Parallel()
	const fixture = `package p

func load() (int, error) { return 0, nil }
func close() error       { return nil }

func dropped() (int, error) {
	_ = close()
	value, _ := load()
	_, _ = load()
	return value, nil
}

func spoken() error {
	// The file was only read.
	_ = close()
	_ = close()
	value, _ := load() // absent is zero
	_ = value
	return close()
}

func alone() int {
	_ = close()
	value, _ := load()
	return value
}

func literal() error {
	defer func() { _ = close() }()
	return func() error {
		_ = close()
		return nil
	}()
}
`
	checkErrorSites(t, fixture, []int{7, 8, 9, 31}, blankedErrors, "blanked_error", "an error this function could return is dropped; return it joined to the one at hand (errors.Join), or say above it why nothing is owed for it")
}

func checkErrorSites[T int | string](t *testing.T, fixture string, want []T, check func(*token.FileSet, *ast.File, *types.Info, []byte) []T, key, edit string) {
	t.Helper()
	load := testcheck.Must(liveModule())(t)
	file := testcheck.Must(parser.ParseFile(load.fset, "p.go", fixture, parser.SkipObjectResolution))(t)
	_, info, err := load.check(&listedPackage{}, "p", []*ast.File{file}, nil, nil)
	testcheck.NoError(t, err)
	if got := check(load.fset, file, info, []byte(fixture)); !slices.Equal(got, want) {
		t.Fatalf("%s: got lines %v, want %v", key, got, want)
	}
	var sites []string
	for _, checked := range load.module {
		for _, file := range checked.files {
			name := load.fset.Position(file.Pos()).Filename
			if strings.HasSuffix(name, "_test.go") {
				continue
			}
			var source []byte
			if key == "blanked_error" {
				source = testcheck.Must(os.ReadFile(name))(t)
			}
			for _, line := range check(load.fset, file, checked.info, source) {
				sites = append(sites, strings.TrimPrefix(name, load.root+"/")+":"+fmt.Sprint(line))
			}
		}
	}
	slices.Sort(sites)
	t.Logf("%s%s=%d", testevidence.ShapeCountPrefix, key, len(sites))
	for _, site := range sites {
		t.Errorf("%s: %s", site, edit)
	}
}
