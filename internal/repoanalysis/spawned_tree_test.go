package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// treeSpawns are the lines of a test file's calls and literals that run go on the tree's own code in a child process:
// "go" with run, build or test beside a package path of the tree (./cmd/..., overgo/cmd/..., a path up to cmd/ or
// internal/) in one argument list.
func treeSpawns(fset *token.FileSet, file *ast.File) []int {
	var lines []int
	literals := func(nodes []ast.Expr) []string {
		var values []string
		for _, node := range nodes {
			ast.Inspect(node, func(inner ast.Node) bool {
				if literal, isLiteral := inner.(*ast.BasicLit); isLiteral && literal.Kind == token.STRING {
					if value, err := strconv.Unquote(literal.Value); err == nil {
						values = append(values, value)
					}
				}
				return true
			})
		}
		return values
	}
	spawns := func(values []string) bool {
		verb := slices.ContainsFunc(values, func(value string) bool { return value == "run" || value == "build" || value == "test" })
		tree := slices.ContainsFunc(values, func(value string) bool {
			trimmed := strings.TrimLeft(value, "./")
			return strings.HasPrefix(value, "overgo/cmd/") || strings.HasPrefix(value, "./cmd/") || strings.HasPrefix(value, "./internal/") ||
				strings.HasPrefix(value, "../") && (strings.HasPrefix(trimmed, "cmd/") || strings.HasPrefix(trimmed, "internal/"))
		})
		return slices.Contains(values, "go") && verb && tree
	}
	isGo := func(node ast.Expr) bool {
		literal, isLiteral := node.(*ast.BasicLit)
		return isLiteral && literal.Value == `"go"`
	}
	ast.Inspect(file, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.CallExpr:
			// go names the tool the call starts: a direct argument, not a word in a table of arguments.
			if slices.ContainsFunc(typed.Args, isGo) && spawns(literals(typed.Args)) {
				lines = append(lines, fset.Position(typed.Pos()).Line)
				return false
			}
		case *ast.CompositeLit:
			// A command a struct names by its Path.
			names := slices.ContainsFunc(typed.Elts, func(element ast.Expr) bool {
				field, isField := element.(*ast.KeyValueExpr)
				if !isField {
					return false
				}
				key, isKey := field.Key.(*ast.Ident)
				return isKey && key.Name == "Path" && isGo(field.Value)
			})
			if names && spawns(literals(typed.Elts)) {
				lines = append(lines, fset.Position(typed.Pos()).Line)
				return false
			}
		}
		return true
	})
	return lines
}

// TestNoUntaggedTestBuildsTheTree holds native-go-test/in-process-commands: a test that runs go on the tree's own code
// in a child process says so (testutil.SpawnsTheTree), reading the commands' identity the gate gives it, since go
// test's cache keys a pass on the test binary and what it read, not on what its child built, and would replay the pass
// through an edit to the command. A test that builds its own package or a fixture module is no such test.
func TestNoUntaggedTestBuildsTheTree(t *testing.T) {
	t.Parallel()
	const fixture = `package p

func spawns(t *testing.T) {
	_ = exec.Command("go", "run", "./cmd/evaluate", "-x")
	_ = processcontrol.Command{Path: "go", Args: []string{"build", "-o", out, "overgo/cmd/server"}}
	_ = exec.Command("go", "build", "-o", out, ".")
	_ = exec.Command("go", "test", "./p")
	_ = []struct{ name string; args []string }{{"go", []string{"test", "./internal/cuda/..."}}}
}
`
	fset := token.NewFileSet()
	parsed := testcheck.Must(parser.ParseFile(fset, "p_test.go", fixture, parser.SkipObjectResolution))(t)
	if got := treeSpawns(fset, parsed); !slices.Equal(got, []int{4, 5}) {
		t.Fatalf("the fixture's spawns of the tree are on lines %v, want 4 and 5; its own package and a fixture's are none", got)
	}
	unsaid := map[string][]int{}
	scanGoFiles(t, checkoutRoot, addedLineSet{}, true, func(fset *token.FileSet, file *ast.File) []int {
		lines := treeSpawns(fset, file)
		name := fset.Position(file.Pos()).Filename
		said := false
		ast.Inspect(file, func(node ast.Node) bool {
			if selector, isSelector := node.(*ast.SelectorExpr); isSelector && selector.Sel.Name == "SpawnsTheTree" {
				said = true
			}
			return !said
		})
		if len(lines) > 0 && !said {
			unsaid[name] = lines
		}
		return nil
	})
	for _, name := range slices.Sorted(func(yield func(string) bool) {
		for name := range unsaid {
			if !yield(name) {
				return
			}
		}
	}) {
		t.Errorf("%s:%v runs go on the tree's code in a child process without testutil.SpawnsTheTree, so go test's cache would replay its pass through an edit to that code", name, unsaid[name])
	}
}
