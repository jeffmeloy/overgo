package landing

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

func missingDraws(pkg string, f *ast.File, archives map[string]bool) []string {
	var findings []string
	for _, decl := range f.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || !strings.HasPrefix(fn.Name.Name, "Test") || archives[pkg+" "+fn.Name.Name] || pkg == "overgo/cmd/evaluate" && fn.Name.Name == "TestStillServerSupport" {
			continue
		}
		var replay, experiment, packed bool
		for node := range ast.Preorder(fn) {
			switch n := node.(type) {
			case *ast.Ident:
				replay = replay || n.Name == "replayRoots"
				experiment = experiment || n.Name == "RoleExperiments"
			case *ast.BasicLit:
				packed = packed || n.Value == `"packed-http"` || n.Value == `"packed-server"`
			}
		}
		if replay || experiment && packed {
			findings = append(findings, fmt.Sprintf("%s %s has no matching live draw, edit: add this replay to its renderer's replays in stillDraws in internal/landing/executed_reach.go", pkg, fn.Name))
		}
	}
	return findings
}

func reachFailure(entered reach, lane, reason string) string {
	return fmt.Sprintf("an edit to %s reaches lane %s through %s: %s", entered.by, lane, strings.Join(entered.packages, ", "), reason)
}

func TestReachFailureNamesTheRepair(t *testing.T) {
	t.Parallel()
	const source = `package render
func TestOld() { replayRoots() }
func TestNew() { load(RoleExperiments, "packed-http") }
func TestLive() { draw() }
`
	f := testcheck.Must(parser.ParseFile(token.NewFileSet(), "render_test.go", source, parser.SkipObjectResolution))(t)
	missing := missingDraws("fixture/render", f, map[string]bool{"fixture/render TestOld": true})
	if len(missing) != 1 || !strings.Contains(missing[0], "fixture/render TestNew") || !strings.Contains(missing[0], "stillDraws in internal/landing/executed_reach.go") {
		t.Errorf("want the unpaired replay and table to edit, got %v", missing)
	}
	const test = "internal/render/render_test.go"
	fixture := newRepoFixture(t, map[string]string{test: "package render\n"})
	candidate := lane{name: "pictures", packages: []string{"./internal/render"}}
	lookup := testcheck.Must(discoverBuilds(fixture.repo, candidate))(t)
	entered := lookup(checkoutCensus(fixture.repo), candidate, []string{test})
	if got := reachFailure(entered, candidate.name, "test import"); !strings.Contains(got, test+" reaches lane pictures through ./internal/render: test import") {
		t.Errorf("want path, lane, entering package and reason, got %q", got)
	}
}
