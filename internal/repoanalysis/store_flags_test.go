package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// storeFlagNames are the retired flags that once named an OvergoDB store apart
// from OVERGO_DATA_ROOT.
var storeFlagNames = []string{"repo", "store"}

// storeFlagFindings reports any production file under root that declares a
// -repo or -store CLI flag: every command resolves its store and role folders
// together from OVERGO_DATA_ROOT (SQA-622).
func storeFlagFindings(t *testing.T, root string) []string {
	t.Helper()
	var findings []string
	files := token.NewFileSet()
	err := filepath.WalkDir(root, func(path string, entry fs.DirEntry, err error) error {
		if err != nil || entry.IsDir() || filepath.Ext(path) != ".go" || strings.HasSuffix(path, "_test.go") {
			return err
		}
		syntax, err := parser.ParseFile(files, path, nil, 0)
		if err != nil {
			return err
		}
		ast.Inspect(syntax, func(node ast.Node) bool {
			call, ok := node.(*ast.CallExpr)
			if !ok {
				return true
			}
			selector, ok := call.Fun.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			nameAt := -1
			switch selector.Sel.Name {
			case "String":
				nameAt = 0
			case "StringVar":
				nameAt = 1
			}
			if nameAt < 0 || len(call.Args) <= nameAt+1 {
				return true
			}
			name, ok := call.Args[nameAt].(*ast.BasicLit)
			if !ok || name.Kind != token.STRING {
				return true
			}
			text, err := strconv.Unquote(name.Value)
			if err != nil || !slices.Contains(storeFlagNames, text) {
				return true
			}
			findings = append(findings, filepath.ToSlash(path)+": declares -"+text+" flag; resolve the store through OVERGO_DATA_ROOT instead")
			return true
		})
		return nil
	})
	testcheck.NoError(t, err)
	return findings
}

// TestEveryStoreFlagResolvesThroughTheDataRoot holds the tree to SQA-622: no
// command or modelcli package declares a -repo or -store flag apart from
// OVERGO_DATA_ROOT.
func TestEveryStoreFlagResolvesThroughTheDataRoot(t *testing.T) {
	t.Parallel()
	for _, root := range []string{
		filepath.Join("..", "..", "cmd"),
		filepath.Join("..", "..", "internal", "modelcli"),
	} {
		for _, finding := range storeFlagFindings(t, root) {
			t.Error(finding)
		}
	}
}
