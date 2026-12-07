package repoanalysis

import (
	"go/ast"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// shortSettings lists, as "file:line", each call of testing.Short in snapshot: a test that skips on -short lets a
// setting decide whether it runs, where its lane should.
func shortSettings(t *testing.T, snapshot gosyntax.Snapshot) []string {
	t.Helper()
	var found []string
	for _, file := range snapshot.Files {
		syntax := testcheck.Must(file.Syntax())(t)
		ast.Inspect(syntax, func(node ast.Node) bool {
			call, isCall := node.(*ast.CallExpr)
			if !isCall {
				return true
			}
			selector, isSelector := call.Fun.(*ast.SelectorExpr)
			if !isSelector {
				return true
			}
			if owner, isIdent := selector.X.(*ast.Ident); isIdent && owner.Name == "testing" && selector.Sel.Name == "Short" {
				found = append(found, file.Path+":"+strconv.Itoa(file.Line(call.Pos())))
			}
			return true
		})
	}
	slices.Sort(found)
	return found
}

// TestNoTestSkipsOnASetting holds every test to running where its lane runs it (one-rule-decides-what-runs/
// short-guards): a call of testing.Short, which skips a test under -short, is refused in a fixture and found nowhere in
// the tree, and validate -tests, the only caller that passed -short, passes none.
func TestNoTestSkipsOnASetting(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	testcheck.WriteTextFile(t, root, "probe/slow_test.go", "package probe\n\nimport \"testing\"\n\nfunc TestSlow(t *testing.T) {\n\tif testing.Short() {\n\t\tt.Skip(\"slow\")\n\t}\n}\n")
	testcheck.WriteTextFile(t, root, "probe/fast_test.go", "package probe\n\nimport \"testing\"\n\nfunc TestFast(t *testing.T) { _ = t.Name() }\n")
	if found := shortSettings(t, testcheck.Must(gosyntax.DiscoverGo(root, "."))(t)); !slices.Equal(found, []string{"probe/slow_test.go:6"}) {
		t.Fatalf("the fixture's settings read %q, want the one call in slow_test.go", found)
	}
	repository := testcheck.Must(filepath.Abs(filepath.Join("..", "..")))(t)
	if found := shortSettings(t, testcheck.Must(gosyntax.DiscoverGo(repository, "internal", "cmd"))(t)); len(found) != 0 {
		t.Errorf("tests skip on -short at %q: delete the guard; the test's lane decides where it runs", found)
	}
	if source := string(testcheck.Must(os.ReadFile(filepath.Join(repository, "cmd", "validate", "tests.go")))(t)); strings.Contains(source, `"-short"`) {
		t.Error("validate -tests passes -short, which lets a setting skip a test")
	}
}
