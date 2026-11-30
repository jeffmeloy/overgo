package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestNoOtherPackageReadsADriveLetter holds Windows drive-path recognition and
// mapping to internal/artifact alone: no production Go file outside
// internal/artifact may inspect a path's drive-letter colon or construct a
// drive-letter prefix (":/" or ":\").
func TestNoOtherPackageReadsADriveLetter(t *testing.T) {
	t.Parallel()
	root := checkoutRoot
	fset := token.NewFileSet()
	var violations []string
	err := filepath.WalkDir(root, func(full string, entry fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if entry.IsDir() {
			name := entry.Name()
			if name == ".git" || name == ".overgo-runtime" || name == "testdata" || name == "vendor" || name == "node_modules" {
				return fs.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(entry.Name(), ".go") || strings.HasSuffix(entry.Name(), "_test.go") {
			return nil
		}
		rel := filepath.ToSlash(testcheck.Must(filepath.Rel(root, full))(t))
		if strings.HasPrefix(rel, "internal/artifact/") {
			return nil
		}
		file := testcheck.Must(parser.ParseFile(fset, full, nil, 0))(t)
		ast.Inspect(file, func(node ast.Node) bool {
			switch typed := node.(type) {
			case *ast.BinaryExpr:
				if (typed.Op == token.EQL || typed.Op == token.NEQ) && (isDriveColonIndex(typed.X, typed.Y) || isDriveColonIndex(typed.Y, typed.X)) {
					pos := fset.Position(typed.Pos())
					violations = append(violations, rel+":"+strconv.Itoa(pos.Line)+": inspects drive-letter colon outside internal/artifact")
				}
			case *ast.BasicLit:
				if typed.Kind == token.STRING && (typed.Value == `":/"` || typed.Value == `":\\"` || typed.Value == "`:\\`") {
					pos := fset.Position(typed.Pos())
					violations = append(violations, rel+":"+strconv.Itoa(pos.Line)+": writes Windows drive prefix "+typed.Value+" outside internal/artifact")
				}
			}
			return true
		})
		return nil
	})
	testcheck.NoError(t, err)
	for _, violation := range violations {
		t.Error(violation)
	}
}

func isDriveColonIndex(indexNode, litNode ast.Expr) bool {
	idx, ok := indexNode.(*ast.IndexExpr)
	if !ok {
		return false
	}
	indexLit, ok := idx.Index.(*ast.BasicLit)
	if !ok || indexLit.Kind != token.INT || indexLit.Value != "1" {
		return false
	}
	charLit, ok := litNode.(*ast.BasicLit)
	return ok && charLit.Kind == token.CHAR && charLit.Value == "':'"
}
