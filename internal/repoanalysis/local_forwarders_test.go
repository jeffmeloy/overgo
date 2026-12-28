package repoanalysis

import (
	"cmp"
	"fmt"
	"go/ast"
	"go/types"
	"path/filepath"
	"slices"
)

// forwarderMost is the most calls a local forwarder may have: past it a name stands for enough code to keep.
const forwarderMost = 3

// localForwarder records one local one-call forwarder function, its name and location.
type localForwarder struct {
	file    string
	name    string
	pkg     string
	summary string
}

// localForwarders reads the local forwarders of the loaded module's linked packages outside generated files and outside
// inside: functions, not methods, whose body is one statement that makes one call, a conversion aside, called from
// production code of their own package alone, at least once and at most forwarderMost times, and never used as a value.
// It returns each with where it stands and its nodes, and their nodes in all.
func localForwarders(load *moduleLoad, linked map[string]bool, inside func(directory string) bool) ([]localForwarder, int) {
	calls, values := map[types.Object]int{}, map[types.Object]bool{}
	callers := map[types.Object]map[*types.Package]bool{}
	for _, checked := range load.module {
		called := map[*ast.Ident]bool{}
		for _, file := range checked.files {
			ast.Inspect(file, func(node ast.Node) bool {
				if call, isCall := node.(*ast.CallExpr); isCall {
					switch fun := ast.Unparen(call.Fun).(type) {
					case *ast.Ident:
						called[fun] = true
					case *ast.SelectorExpr:
						called[fun.Sel] = true
					case *ast.IndexExpr:
						if name, isName := fun.X.(*ast.Ident); isName {
							called[name] = true
						}
					}
				}
				return true
			})
		}
		for ident, object := range checked.info.Uses {
			if _, isFunc := object.(*types.Func); !isFunc {
				continue
			}
			if !called[ident] {
				values[object] = true
				continue
			}
			calls[object]++
			if callers[object] == nil {
				callers[object] = map[*types.Package]bool{}
			}
			callers[object][checked.pkg] = true
		}
	}
	var found []localForwarder
	total := 0
	for importPath, checked := range load.module {
		directory, _ := filepath.Rel(load.root, checked.listed.Dir)
		if !linked[importPath] || inside(filepath.ToSlash(directory)) {
			continue
		}
		for _, file := range checked.files {
			if ast.IsGenerated(file) {
				continue
			}
			for _, declaration := range file.Decls {
				function, isFunction := declaration.(*ast.FuncDecl)
				if !isFunction || !oneCall(function, checked.info) {
					continue
				}
				object := checked.info.Defs[function.Name]
				if calls[object] == 0 || calls[object] > forwarderMost || values[object] || len(callers[object]) != 1 || !callers[object][checked.pkg] {
					continue
				}
				nodes := 0
				for _, part := range []ast.Node{function.Name, function.Type, function.Body} {
					ast.Inspect(part, func(node ast.Node) bool {
						if node != nil {
							nodes++
						}
						return true
					})
				}
				place := load.fset.Position(function.Pos())
				relative, _ := filepath.Rel(load.root, place.Filename)
				relSlash := filepath.ToSlash(relative)
				found = append(found, localForwarder{
					file:    relSlash,
					name:    function.Name.Name,
					pkg:     importPath,
					summary: fmt.Sprintf("%s:%d %s %d nodes, %d calls", relSlash, place.Line, function.Name.Name, nodes, calls[object]),
				})
				total += nodes
			}
		}
	}
	slices.SortFunc(found, func(a, b localForwarder) int { return cmp.Compare(a.summary, b.summary) })
	return found, total
}

// oneCall describes the body independently of who still calls the function.
func oneCall(function *ast.FuncDecl, info *types.Info) bool {
	if function.Recv != nil || function.Body == nil || len(function.Body.List) != 1 {
		return false
	}
	var expression ast.Expr
	switch statement := function.Body.List[0].(type) {
	case *ast.ReturnStmt:
		if len(statement.Results) != 1 {
			return false
		}
		expression = statement.Results[0]
	case *ast.ExprStmt:
		expression = statement.X
	default:
		return false
	}
	_, call := ast.Unparen(expression).(*ast.CallExpr)
	return call && madeCalls(function.Body, info) == 1
}

// madeCalls counts the calls node makes, conversions aside, and a function literal as two, since its body is code of
// its own.
func madeCalls(node ast.Node, info *types.Info) int {
	count := 0
	ast.Inspect(node, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.CallExpr:
			if !info.Types[typed.Fun].IsType() {
				count++
			}
		case *ast.FuncLit:
			count += 2
		}
		return true
	})
	return count
}
