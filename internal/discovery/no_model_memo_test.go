package discovery

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestNoModelBytesAreNamedByTheirSizeAndTime holds that discovery exposes no
// size-and-time file identity helper (FileIdentity) and that neither the video
// runtime nor the media capability package imports discovery's size-and-time
// memo to name model or tokenizer bytes.
func TestNoModelBytesAreNamedByTheirSizeAndTime(t *testing.T) {
	t.Parallel()
	root := testutil.RepoRoot(t)
	fset := token.NewFileSet()

	readProductionFiles := func(relDir string) []*ast.File {
		t.Helper()
		dir := filepath.Join(root, filepath.FromSlash(relDir))
		entries := testcheck.Must(os.ReadDir(dir))(t)
		var parsed []*ast.File
		for _, entry := range entries {
			name := entry.Name()
			if entry.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
				continue
			}
			parsed = append(parsed, testcheck.Must(parser.ParseFile(fset, filepath.Join(dir, name), nil, parser.SkipObjectResolution))(t))
		}
		return parsed
	}

	for _, file := range readProductionFiles("internal/discovery") {
		for _, decl := range file.Decls {
			fn, ok := decl.(*ast.FuncDecl)
			if ok && fn.Recv == nil && fn.Name.Name == "FileIdentity" {
				t.Errorf("%s exports FileIdentity; model bytes must not be named by size and modification time", fset.Position(fn.Pos()))
			}
		}
	}

	for _, pkg := range []string{"internal/latentvideo", "internal/mediacapability"} {
		for _, file := range readProductionFiles(pkg) {
			for _, imp := range file.Imports {
				if strings.Trim(imp.Path.Value, `"`) == "overgo/internal/discovery" {
					t.Errorf("%s imports overgo/internal/discovery; video models must hold and hash files through internal/heldfile instead of a size-and-time memo", fset.Position(imp.Pos()))
				}
			}
		}
	}
}
