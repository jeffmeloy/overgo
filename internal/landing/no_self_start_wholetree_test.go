//go:build wholetree

package landing

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/gitauthority"
	"overgo/internal/testcheck"
)

// TestNoCardTestStartsItself holds that no test helper of the module, a file beside a package's code that imports
// testing, starts the running test binary again (os.Args[0]) or names a test for it to run (-test.run): each lane runs
// every test alone in a process of its own (RunLaneTest), covered and with its test log, and a copy the test starts of
// itself is neither, so its pass keeps no reach and no reads (SQA-742: cudatest.MeasurementProcess re-ran 20 card tests
// so, and 18 kept spawns with no function executed and nothing read). A test that starts itself for a reason of its own,
// as a process's start or end measured, does so in its own test file, which names why. The helpers are found by git
// and read here, so go test keys this package's cache on them alone.
func TestNoCardTestStartsItself(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	listed := testcheck.Must(gitauthority.Matches(t.Context(), root, "grep", "-l", "-F", "-e", "os.Args[0]", "-e", "-test.run", "--", "*.go", ":!*_test.go"))(t)
	for name := range strings.FieldsSeq(string(listed)) {
		file := filepath.Join(root, filepath.FromSlash(name))
		parsed := testcheck.Must(parser.ParseFile(token.NewFileSet(), file, testcheck.Must(os.ReadFile(file))(t), parser.SkipObjectResolution))(t)
		if !slices.ContainsFunc(parsed.Imports, func(spec *ast.ImportSpec) bool { return spec.Path.Value == strconv.Quote("testing") }) {
			continue
		}
		ast.Inspect(parsed, func(node ast.Node) bool {
			switch typed := node.(type) {
			case *ast.IndexExpr:
				if selector, isSelector := typed.X.(*ast.SelectorExpr); isSelector && selector.Sel.Name == "Args" {
					if owner, isIdent := selector.X.(*ast.Ident); isIdent && owner.Name == "os" {
						t.Errorf("%s: a test helper reads os.Args to start the test binary again; the lane runs each test in a process of its own", name)
					}
				}
			case *ast.BasicLit:
				if text, err := strconv.Unquote(typed.Value); typed.Kind == token.STRING && err == nil && strings.HasPrefix(text, "-test.run") {
					t.Errorf("%s: a test helper names a test for the test binary to run (%s); the lane runs each test in a process of its own", name, text)
				}
			}
			return true
		})
	}
}
