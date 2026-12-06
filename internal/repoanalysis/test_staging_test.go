package repoanalysis

import (
	"go/ast"
	"go/build/constraint"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestRealModelTestsStageThroughOvergodbtest holds SQA-622 at rest: real-model
// tests (//go:build modeltest) stage read-only data through internal/overgodbtest
// rather than calling os.Link directly or creating os.MkdirTemp directories
// beside a model directory, and internal/servingtest carries no os.MkdirTemp
// placement fallback of its own.
func TestRealModelTestsStageThroughOvergodbtest(t *testing.T) {
	t.Parallel()
	const (
		badModelLink  = "//go:build modeltest\n\npackage p\n\nimport \"os\"\n\nfunc f(a, b string) error { return os.Link(a, b) }\n"
		badModelTemp  = "//go:build modeltest\n\npackage p\n\nimport (\"os\"; \"path/filepath\")\n\nfunc f(dir string) (string, error) { return os.MkdirTemp(filepath.Dir(dir), \"x-*\") }\n"
		badServingTmp = "package servingtest\n\nimport \"os\"\n\nfunc f(dir string) (string, error) { return os.MkdirTemp(dir, \"x-*\") }\n"
		goodModel     = "//go:build modeltest\n\npackage p\n\nimport \"overgo/internal/overgodbtest\"\n\nvar _ = overgodbtest.StageFile\n"
		goodUnitLink  = "package p\n\nimport \"os\"\n\nfunc f(a, b string) error { return os.Link(a, b) }\n"
	)
	if reason := testStagingViolation("internal/foo/bar_test.go", []byte(badModelLink)); reason == "" {
		t.Fatal("modeltest fixture calling os.Link was not refused")
	}
	if reason := testStagingViolation("internal/foo/bar_test.go", []byte(badModelTemp)); reason == "" {
		t.Fatal("modeltest fixture calling os.MkdirTemp(filepath.Dir(...)) was not refused")
	}
	if reason := testStagingViolation("internal/servingtest/active_gguf.go", []byte(badServingTmp)); reason == "" {
		t.Fatal("servingtest fixture calling os.MkdirTemp was not refused")
	}
	if reason := testStagingViolation("internal/foo/bar_test.go", []byte(goodModel)); reason != "" {
		t.Fatalf("clean modeltest fixture was wrongly refused: %s", reason)
	}
	if reason := testStagingViolation("internal/foo/bar_test.go", []byte(goodUnitLink)); reason != "" {
		t.Fatalf("synthetic non-modeltest fixture calling os.Link was wrongly refused: %s", reason)
	}

	for _, tree := range []string{"cmd", "internal"} {
		err := filepath.WalkDir(filepath.Join(checkoutRoot, tree), func(full string, entry fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if entry.IsDir() {
				if entry.Name() == "testdata" {
					return filepath.SkipDir
				}
				return nil
			}
			if !strings.HasSuffix(entry.Name(), ".go") {
				return nil
			}
			rel := filepath.ToSlash(testcheck.Must(filepath.Rel(checkoutRoot, full))(t))
			data := testcheck.Must(os.ReadFile(full))(t)
			if reason := testStagingViolation(rel, data); reason != "" {
				t.Errorf("%s: %s", rel, reason)
			}
			return nil
		})
		testcheck.NoError(t, err)
	}
}

func testStagingViolation(rel string, data []byte) string {
	isServingTest := strings.HasPrefix(rel, "internal/servingtest/") && !strings.HasSuffix(rel, "_test.go")
	isModelTest := strings.HasSuffix(rel, "_test.go") && !strings.HasPrefix(rel, "internal/overgodbtest/") && hasModelTestTag(data)
	if !isServingTest && !isModelTest {
		return ""
	}
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, rel, data, 0)
	if err != nil {
		return "parse error: " + err.Error()
	}
	var violation string
	ast.Inspect(file, func(node ast.Node) bool {
		if violation != "" {
			return false
		}
		call, ok := node.(*ast.CallExpr)
		if !ok {
			return true
		}
		sel, ok := call.Fun.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		pkg, ok := sel.X.(*ast.Ident)
		if !ok || pkg.Name != "os" {
			return true
		}
		if isServingTest && sel.Sel.Name == "MkdirTemp" {
			violation = "calls os.MkdirTemp; stage through overgodbtest.ScratchDataRoot or overgodbtest.DataRoot (SQA-622)"
			return false
		}
		if isModelTest && sel.Sel.Name == "Link" {
			violation = "calls os.Link directly in a modeltest file; stage through overgodbtest.StageFile, StageDir, or StageModel (SQA-622)"
			return false
		}
		if isModelTest && sel.Sel.Name == "MkdirTemp" && len(call.Args) > 0 && isFilepathDirCall(call.Args[0]) {
			violation = "calls os.MkdirTemp(filepath.Dir(...)) in a modeltest file; stage under OVERGO_DATA_ROOT/scratch via overgodbtest.ScratchDataRootDir (SQA-622)"
			return false
		}
		return true
	})
	return violation
}

func hasModelTestTag(data []byte) bool {
	for line := range strings.Lines(string(data)) {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "package ") {
			return false
		}
		if expr, err := constraint.Parse(trimmed); err == nil {
			matched := false
			expr.Eval(func(tag string) bool {
				if tag == "modeltest" {
					matched = true
				}
				return true
			})
			if matched {
				return true
			}
		}
	}
	return false
}

func isFilepathDirCall(expr ast.Expr) bool {
	call, ok := expr.(*ast.CallExpr)
	if !ok {
		return false
	}
	sel, ok := call.Fun.(*ast.SelectorExpr)
	if !ok {
		return false
	}
	pkg, ok := sel.X.(*ast.Ident)
	return ok && pkg.Name == "filepath" && sel.Sel.Name == "Dir"
}
