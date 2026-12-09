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

// windowsNames are what a string in production code names only on Windows: a suffix, a directory, a setting, a tool.
var windowsNames = []string{"System32", "Program Files", "SystemRoot", "PATHEXT", "ComSpec", "USERPROFILE", "ProgramFiles", "LocalAppData", "tasklist"}

// TestNoProductionCodeNamesWindows holds the production code to Linux, which overgo runs on (linux-only): no string in it
// names a Windows executable or library suffix, directory, setting or tool. After the Windows code went (20a8077e4),
// such names survived in the identity the readings carry, the release, the SBOM, the Stop hook and the landing's tool
// path, and each found nothing on Linux (SQA-706, linux-truth/windows-remnants). Comments, which tell what was, are not
// read.
func TestNoProductionCodeNamesWindows(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	for _, top := range []string{"cmd", "internal"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(root, top), func(path string, entry fs.DirEntry, err error) error {
			if err != nil || entry.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return err
			}
			parsed, err := parser.ParseFile(token.NewFileSet(), path, nil, parser.SkipObjectResolution)
			if err != nil {
				return err
			}
			ast.Inspect(parsed, func(node ast.Node) bool {
				literal, isLiteral := node.(*ast.BasicLit)
				if !isLiteral || literal.Kind != token.STRING {
					return true
				}
				text, err := strconv.Unquote(literal.Value)
				if err != nil {
					return true
				}
				lower := strings.ToLower(text)
				windows := strings.HasSuffix(lower, ".exe") || strings.HasSuffix(lower, ".dll") || lower == "windows" ||
					slices.ContainsFunc(windowsNames, func(name string) bool { return strings.Contains(text, name) })
				if windows {
					relative, _ := filepath.Rel(root, path)
					t.Errorf("%s names %q, which only Windows has", filepath.ToSlash(relative), text)
				}
				return true
			})
			return nil
		}))
	}
}
