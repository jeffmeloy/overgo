//go:build wholetree

package repoanalysis

import (
	"fmt"
	"go/ast"
	"go/token"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// fixedMachineNames are the machine-wide names the tree's test files give by a fixed word, said one to a line and
// sorted: a whole string that begins as a test's machine name does (testcheck.MachineName), and a fixed word joined to
// a turn prefix. A word joined to what varies (a fixture's key) is no fixed name, and testcheck makes the names.
func fixedMachineNames(tree gosyntax.Snapshot) ([]string, error) {
	var fixed []string
	for _, file := range tree.Files {
		if !strings.HasSuffix(file.Path, "_test.go") || strings.HasPrefix(file.Path, "internal/testcheck/") {
			continue
		}
		syntax, err := file.Syntax()
		if err != nil {
			return nil, err
		}
		word := func(node ast.Expr) (string, bool) {
			literal, isLiteral := node.(*ast.BasicLit)
			if !isLiteral || literal.Kind != token.STRING {
				return "", false
			}
			value, err := strconv.Unquote(literal.Value)
			return value, err == nil
		}
		completed := map[ast.Expr]bool{}
		quiet := "quietmachine"
		for _, entry := range syntax.Imports {
			if gosyntax.ImportPath(entry) == "overgo/internal/quietmachine" && entry.Name != nil {
				quiet = entry.Name.Name
			}
		}
		ast.Inspect(syntax, func(node ast.Node) bool {
			switch node := node.(type) {
			case *ast.SelectorExpr:
				if pkg, ok := node.X.(*ast.Ident); ok && pkg.Name == quiet && node.Sel.Name == "Name" &&
					!strings.HasSuffix(file.Path, "_model_test.go") && !strings.HasSuffix(file.Path, "_modeltest_test.go") {
					fixed = append(fixed, fmt.Sprintf("%s:%d: a unit test names the host quiet machine", file.Path, file.Line(node.Pos())))
				}
			case *ast.BinaryExpr:
				if node.Op != token.ADD {
					break
				}
				if _, right := word(node.Y); !right {
					completed[node.X] = true
					break
				}
				prefix := node.X
				if selected, isSelected := prefix.(*ast.SelectorExpr); isSelected {
					prefix = selected.Sel
				}
				if name, isName := prefix.(*ast.Ident); isName && strings.HasSuffix(name.Name, "TurnPrefix") {
					fixed = append(fixed, fmt.Sprintf("%s:%d: a fixed word names a turn under %s", file.Path, file.Line(node.Pos()), name.Name))
				}
			case *ast.BasicLit:
				if value, isWord := word(node); isWord && strings.HasPrefix(value, testcheck.MachineNamePrefix) && !completed[node] {
					fixed = append(fixed, fmt.Sprintf("%s:%d: %q is a fixed machine name", file.Path, file.Line(node.Pos()), value))
				}
			}
			return true
		})
	}
	slices.Sort(fixed)
	return fixed, nil
}

// TestNoTestNamesAMachineResourceByAFixedWord holds every machine-wide name a test invents to its own run
// (testcheck.MachineName). The names of processcontrol and quietmachine meet every process on the host, so a test that
// named a turn or a quiet machine by a fixed word met the same test run from another checkout: on 2026-12-12 thirteen
// suites of internal/landing in as many checkouts stood until their ten-minute limits, two runs of
// TestALandingBesideARunWaitsOnlyForTheDevice each holding a side of the one quiet machine while one waited for the
// other's turn. A fixture pins a fixed name and a fixed word under a turn prefix as refused, and a name made by
// testcheck or completed by a key as held.
func TestNoTestNamesAMachineResourceByAFixedWord(t *testing.T) {
	t.Parallel()
	fixture := t.TempDir()
	files := map[string]string{
		"internal/p/p_test.go": "package p\n\nconst turn = \"overgo-test-fixed-turn\"\n\nvar card = processcontrol.CardTurnPrefix + \"test-card\"\n\n" +
			"var own = testcheck.MachineName(\"own-turn\")\n\nvar keyed = \"overgo-test-turn-\" + key\n\nvar under = CardTurnPrefix + testcheck.MachineName(\"card\")\n",
		"internal/p/p.go":                "package p\n\nconst pattern = \"overgo-test-*.log\"\n",
		"internal/testcheck/own_test.go": "package testcheck\n\nconst prefix = \"overgo-test-prefix\"\n",
		"internal/p/quiet_test.go":       "package p\nimport q \"overgo/internal/quietmachine\"\nvar name = q.Name\n",
	}
	var relatives []string
	for name, content := range files {
		testcheck.WriteTextFile(t, fixture, name, content)
		relatives = append(relatives, name)
	}
	got := testcheck.Must(fixedMachineNames(testcheck.Must(gosyntax.LoadGo(fixture, relatives))(t)))(t)
	want := []string{
		`internal/p/p_test.go:3: "overgo-test-fixed-turn" is a fixed machine name`,
		`internal/p/p_test.go:5: a fixed word names a turn under CardTurnPrefix`,
		`internal/p/quiet_test.go:3: a unit test names the host quiet machine`,
	}
	if !slices.Equal(got, want) {
		t.Fatalf("the fixture's fixed machine names are\n%s\nwant\n%s", strings.Join(got, "\n"), strings.Join(want, "\n"))
	}
	for _, name := range testcheck.Must(fixedMachineNames(testcheck.Must(liveTree())(t)))(t) {
		t.Errorf("%s: name it with testcheck.MachineName", name)
	}
}
