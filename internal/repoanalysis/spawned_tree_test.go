package repoanalysis

import (
	"go/ast"
	"slices"
	"testing"

	"overgo/internal/gosyntax"
)

// goStartsOutsideProcesscontrol are the lines of a function's calls that start go through os/exec, where go test's cache
// cannot see what it loads: exec.Command or exec.CommandContext of the program "go", of a program the function's caller
// names (a parameter of it or of a function literal in it, which a caller may name go), and an exec.Cmd whose Path is
// "go".
func goStartsOutsideProcesscontrol(source gosyntax.File, function *ast.FuncDecl) []int {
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
				lines = append(lines, source.Line(typed.Pos()))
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
				lines = append(lines, source.Line(typed.Pos()))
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
	scan := func(source gosyntax.File, file *ast.File) []int {
		var lines []int
		for _, declaration := range file.Decls {
			if function, ok := declaration.(*ast.FuncDecl); ok && function.Body != nil {
				lines = append(lines, goStartsOutsideProcesscontrol(source, function)...)
			}
		}
		return lines
	}
	if got := scanFixture(t, "p_test.go", fixture, scan); !slices.Equal(got, []int{4, 5, 6, 13}) {
		t.Fatalf("go starts outside processcontrol on lines %v, want [4 5 6 13]", got)
	}
	_, sites := scanGoFiles(t, checkoutRoot, nil, true, scan)
	for _, site := range sites {
		t.Errorf("%s:%d starts go through os/exec; use processcontrol so the cache sees what it loads", site.file, site.line)
	}
}
