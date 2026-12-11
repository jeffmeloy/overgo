package scorecard

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestNoPublishedRecordIsReadUnjudged holds the package to handing out the records published beside a store only as
// that store judges them, a History (scorecard-history-boundary, SQA-764). Records had returned them raw, so the web
// UI's history, the README and the record a run reaches its cells from each read a serving reading the store set aside
// after its record was published: a false move, a figure that is none, a cell counted as read. Moves took two records,
// which a caller read raw, and ReadHistory judged a list its caller had read. Here no exported function that lists the
// records directory returns a record, none but History's own takes or returns a list of records, and none takes two
// records to compare: a caller compares published records only through a History.
func TestNoPublishedRecordIsReadUnjudged(t *testing.T) {
	t.Parallel()
	declared := map[string]*ast.FuncDecl{}
	calls := map[string][]string{}
	var lists []string
	for _, name := range testcheck.Must(filepath.Glob("*.go"))(t) {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		file := testcheck.Must(parser.ParseFile(token.NewFileSet(), name, nil, parser.SkipObjectResolution))(t)
		for _, declaration := range file.Decls {
			function, isFunction := declaration.(*ast.FuncDecl)
			if !isFunction || function.Body == nil {
				continue
			}
			key := functionKey(function)
			declared[key] = function
			ast.Inspect(function.Body, func(node ast.Node) bool {
				call, isCall := node.(*ast.CallExpr)
				if !isCall {
					return true
				}
				switch called := call.Fun.(type) {
				case *ast.Ident:
					calls[key] = append(calls[key], called.Name)
				case *ast.SelectorExpr:
					if pkg, isIdent := called.X.(*ast.Ident); isIdent && pkg.Name == "os" && called.Sel.Name == "ReadDir" && !slices.Contains(lists, key) {
						lists = append(lists, key)
					}
				}
				return true
			})
		}
	}
	if len(lists) == 0 {
		t.Fatal("no function of the package lists the records directory; this check reads nothing")
	}
	// A function lists the directory where it, or a function of the package it calls, lists it.
	for grown := true; grown; {
		grown = false
		for key, called := range calls {
			if !slices.Contains(lists, key) && slices.ContainsFunc(called, func(name string) bool { return slices.Contains(lists, name) }) {
				lists, grown = append(lists, key), true
			}
		}
	}
	for key, function := range declared {
		if !function.Name.IsExported() {
			continue
		}
		if slices.Contains(lists, key) && slices.ContainsFunc(fieldTypes(function.Type.Results), isRecord) {
			t.Errorf("%s lists the published records and returns a record: a caller reads it without the store's judgement", key)
		}
		if !strings.HasPrefix(key, "History.") && slices.ContainsFunc(slices.Concat(fieldTypes(function.Type.Params), fieldTypes(function.Type.Results)), isRecordList) {
			t.Errorf("%s takes or returns a list of records, which a caller reads or hands over raw; the published records are a History", key)
		}
		if compared := slices.DeleteFunc(fieldTypes(function.Type.Params), func(field ast.Expr) bool { return !isRecord(field) }); len(compared) >= 2 {
			t.Errorf("%s compares %d records a caller may have read raw; two published records are compared through a History", key, len(compared))
		}
	}
}

// functionKey names a function as a call within the package does, and a method by its receiver's type and its name.
func functionKey(function *ast.FuncDecl) string {
	if function.Recv == nil || len(function.Recv.List) == 0 {
		return function.Name.Name
	}
	receiver := function.Recv.List[0].Type
	if star, isStar := receiver.(*ast.StarExpr); isStar {
		receiver = star.X
	}
	if named, isIdent := receiver.(*ast.Ident); isIdent {
		return named.Name + "." + function.Name.Name
	}
	return function.Name.Name
}

// fieldTypes is the type of each parameter or result a field list declares, once per name.
func fieldTypes(fields *ast.FieldList) []ast.Expr {
	if fields == nil {
		return nil
	}
	var types []ast.Expr
	for _, field := range fields.List {
		for range max(1, len(field.Names)) {
			types = append(types, field.Type)
		}
	}
	return types
}

// isRecord says a type is a Record or a pointer to one.
func isRecord(expression ast.Expr) bool {
	if star, isStar := expression.(*ast.StarExpr); isStar {
		expression = star.X
	}
	named, isIdent := expression.(*ast.Ident)
	return isIdent && named.Name == "Record"
}

// isRecordList says a type is a slice of records.
func isRecordList(expression ast.Expr) bool {
	list, isList := expression.(*ast.ArrayType)
	return isList && list.Len == nil && isRecord(list.Elt)
}
