package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// goStartsOutsideProcesscontrol are the lines of a function's calls that start go through os/exec, where go test's cache
// cannot see what it loads: exec.Command or exec.CommandContext of the program "go", of a program the function's caller
// names (a parameter of it or of a function literal in it, which a caller may name go), and an exec.Cmd whose Path is
// "go".
func goStartsOutsideProcesscontrol(fset *token.FileSet, function *ast.FuncDecl) []int {
	parameters := map[string]bool{}
	ast.Inspect(function, func(node ast.Node) bool {
		var fields *ast.FieldList
		switch typed := node.(type) {
		case *ast.FuncDecl:
			fields = typed.Type.Params
		case *ast.FuncLit:
			fields = typed.Type.Params
		}
		if fields != nil {
			for _, field := range fields.List {
				for _, name := range field.Names {
					parameters[name.Name] = true
				}
			}
		}
		return true
	})
	startsGo := func(program ast.Expr) bool {
		switch typed := program.(type) {
		case *ast.BasicLit:
			return typed.Value == `"go"`
		case *ast.Ident:
			return parameters[typed.Name]
		}
		return false
	}
	execCall := func(call *ast.CallExpr) (string, bool) {
		selector, isSelector := call.Fun.(*ast.SelectorExpr)
		if !isSelector {
			return "", false
		}
		pkg, isIdent := selector.X.(*ast.Ident)
		return selector.Sel.Name, isIdent && pkg.Name == "exec"
	}
	var lines []int
	ast.Inspect(function.Body, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.CallExpr:
			name, isExec := execCall(typed)
			program := -1
			switch {
			case isExec && name == "Command" && len(typed.Args) > 0:
				program = 0
			case isExec && name == "CommandContext" && len(typed.Args) > 1:
				program = 1
			}
			if program >= 0 && startsGo(typed.Args[program]) {
				lines = append(lines, fset.Position(typed.Pos()).Line)
			}
		case *ast.CompositeLit:
			selector, isSelector := typed.Type.(*ast.SelectorExpr)
			if !isSelector || selector.Sel.Name != "Cmd" {
				return true
			}
			if pkg, isIdent := selector.X.(*ast.Ident); !isIdent || pkg.Name != "exec" {
				return true
			}
			if slices.ContainsFunc(typed.Elts, func(element ast.Expr) bool {
				field, isField := element.(*ast.KeyValueExpr)
				key, isKey := field.Key.(*ast.Ident)
				return isField && isKey && key.Name == "Path" && startsGo(field.Value)
			}) {
				lines = append(lines, fset.Position(typed.Pos()).Line)
			}
		}
		return true
	})
	return lines
}

// TestNoTestStartsGoOutsideProcesscontrol holds native-go-test/in-process-commands and SQA-692: a test starts go through
// processcontrol, whose start of a go command that loads the module's packages reads the tree's identity the gate gives
// the tests it runs (readsTheTree), so go test's cache keys the test's pass on the tree whatever the child built,
// tested or listed, and through whatever helper, production's among them, the test reached it. A go command a test
// started itself through os/exec keyed nothing: a per-function marker, kept by matching the literal packages a call
// named, missed go list, sibling packages, argument slices and the commands production helpers ran, and replayed
// passes over broken code.
func TestNoTestStartsGoOutsideProcesscontrol(t *testing.T) {
	t.Parallel()
	const fixture = `package p

func spawns(t *testing.T) {
	_ = exec.Command("go", "run", "./cmd/evaluate")
	_ = exec.CommandContext(t.Context(), "go", args...)
	_ = &exec.Cmd{Path: "go", Args: []string{"go", "list", "../q"}}
	_ = exec.Command(built, "-x")
	_ = exec.CommandContext(t.Context(), "git", "status")
	_, _ = processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: "go", Args: []string{"list", "../q"}})
}

func helper(t *testing.T, name string, arguments ...string) {
	_ = exec.CommandContext(t.Context(), name, arguments...)
}
`
	fset := token.NewFileSet()
	parsed := testcheck.Must(parser.ParseFile(fset, "p_test.go", fixture, parser.SkipObjectResolution))(t)
	var found []int
	for _, declaration := range parsed.Decls {
		if function, isFunction := declaration.(*ast.FuncDecl); isFunction && function.Body != nil {
			found = append(found, goStartsOutsideProcesscontrol(fset, function)...)
		}
	}
	if want := []int{4, 5, 6, 13}; !slices.Equal(found, want) {
		t.Fatalf("the fixture's go starts outside processcontrol are on lines %v, want %v: go itself, by any arguments, and a program a caller names", found, want)
	}
	unkeyed := map[string][]int{}
	scanGoFiles(t, checkoutRoot, addedLineSet{}, true, func(fset *token.FileSet, file *ast.File) []int {
		for _, declaration := range file.Decls {
			if function, isFunction := declaration.(*ast.FuncDecl); isFunction && function.Body != nil {
				if lines := goStartsOutsideProcesscontrol(fset, function); len(lines) > 0 {
					name := fset.Position(file.Pos()).Filename
					unkeyed[name] = append(unkeyed[name], lines...)
				}
			}
		}
		return nil
	})
	for _, name := range slices.Sorted(func(yield func(string) bool) {
		for name := range unkeyed {
			if !yield(name) {
				return
			}
		}
	}) {
		t.Errorf("%s:%v starts go through os/exec, so go test's cache keys the test's pass on nothing the child loads; start it through processcontrol", name, unkeyed[name])
	}
}
