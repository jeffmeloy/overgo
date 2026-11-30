package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestProductionAsksTheDeviceNotTheSystem verifies os-homes/device-code:
// production code outside the OS homes asks the driver or a declared
// capability, never runtime.GOOS or an operating-system build tag.
func TestProductionAsksTheDeviceNotTheSystem(t *testing.T) {
	t.Parallel()
	const (
		badBuildTag  = "//go:build windows || linux\n\npackage p\n\nfunc F() {}\n"
		badGOOS      = "package p\n\nimport \"runtime\"\n\nfunc F() bool { return runtime.GOOS == \"windows\" }\n"
		goodFact     = "package p\n\nimport \"runtime\"\n\ntype env struct{ OS string }\n\nfunc F() env { return env{OS: runtime.GOOS} }\n"
		goodHomeGOOS = "package dynlib\n\nimport \"runtime\"\n\nfunc F() bool { return runtime.GOOS == \"windows\" }\n"
	)
	if reason := productionDeviceOSViolation("internal/foo/bar.go", []byte(badBuildTag), false); reason == "" {
		t.Fatal("fixture with //go:build windows || linux was not refused")
	}
	if reason := productionDeviceOSViolation("internal/foo/bar_windows.go", []byte("package p\n\nfunc F() {}\n"), false); reason == "" {
		t.Fatal("fixture with _windows.go suffix was not refused")
	}
	if reason := productionDeviceOSViolation("internal/foo/bar.go", []byte(badGOOS), false); reason == "" {
		t.Fatal("fixture branching on runtime.GOOS was not refused")
	}
	if reason := productionDeviceOSViolation("internal/foo/bar.go", []byte(goodFact), false); reason != "" {
		t.Fatalf("fixture recording OS: runtime.GOOS fact was wrongly refused: %s", reason)
	}
	if reason := productionDeviceOSViolation("internal/cuda/dynlib/bar.go", []byte(goodHomeGOOS), false); reason != "" {
		t.Fatalf("fixture inside an OS home was wrongly refused: %s", reason)
	}

	root := checkoutRoot
	type prodFile struct {
		rel    string
		dir    string
		source []byte
	}
	var files []prodFile
	pkgHasSyscall := map[string]bool{}
	for _, tree := range []string{"cmd", "internal"} {
		err := filepath.WalkDir(filepath.Join(root, tree), func(full string, entry fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if entry.IsDir() {
				if entry.Name() == "testdata" {
					return fs.SkipDir
				}
				return nil
			}
			if !strings.HasSuffix(entry.Name(), ".go") || strings.HasSuffix(entry.Name(), "_test.go") {
				return nil
			}
			rel := filepath.ToSlash(testcheck.Must(filepath.Rel(root, full))(t))
			dir := filepath.ToSlash(filepath.Dir(rel))
			source := testcheck.Must(os.ReadFile(full))(t)
			files = append(files, prodFile{rel: rel, dir: dir, source: source})
			if (hasOSBuildConstraint(source) || hasOSProdSuffix(rel)) && importsSystemAPI(rel, source) {
				pkgHasSyscall[dir] = true
			}
			return nil
		})
		testcheck.NoError(t, err)
	}
	for _, file := range files {
		if reason := productionDeviceOSViolation(file.rel, file.source, pkgHasSyscall[file.dir]); reason != "" {
			t.Errorf("%s: %s", file.rel, reason)
		}
	}
}

func productionDeviceOSViolation(rel string, source []byte, pkgHasSyscall bool) string {
	for _, prefix := range osTestHomePrefixes {
		if strings.HasPrefix(rel, prefix) {
			return ""
		}
	}
	osTag := hasOSBuildConstraint(source)
	osSuffix := hasOSProdSuffix(rel)
	if (osTag || osSuffix) && !pkgHasSyscall {
		if osTag && osSuffix {
			return "names an operating system in both //go:build and filename outside OS homes"
		}
		if osTag {
			return "names an operating system in //go:build outside OS homes"
		}
		return "uses an operating-system filename suffix outside OS homes"
	}
	if rel == "internal/landing/landing.go" {
		return ""
	}
	if hasNonFactRuntimeGOOS(rel, source) {
		return "branches on runtime.GOOS outside OS homes"
	}
	return ""
}

func hasOSProdSuffix(rel string) bool {
	stem, ok := strings.CutSuffix(rel, ".go")
	if !ok || strings.HasSuffix(stem, "_test") {
		return false
	}
	cut := strings.LastIndexByte(stem, '_')
	if cut < 0 {
		return false
	}
	return osBuildTags[stem[cut+1:]]
}

func importsSystemAPI(rel string, source []byte) bool {
	file, err := parser.ParseFile(token.NewFileSet(), rel, source, parser.ImportsOnly)
	if err != nil {
		return false
	}
	for _, spec := range file.Imports {
		imported, err := strconv.Unquote(spec.Path.Value)
		if err != nil {
			continue
		}
		if imported == "syscall" || strings.HasPrefix(imported, "golang.org/x/sys") {
			return true
		}
	}
	return false
}

func hasNonFactRuntimeGOOS(rel string, source []byte) bool {
	file, err := parser.ParseFile(token.NewFileSet(), rel, source, 0)
	if err != nil {
		return false
	}
	runtimeAliases := map[string]bool{}
	for _, spec := range file.Imports {
		imported, err := strconv.Unquote(spec.Path.Value)
		if err != nil || imported != "runtime" {
			continue
		}
		if spec.Name != nil {
			runtimeAliases[spec.Name.Name] = true
		} else {
			runtimeAliases["runtime"] = true
		}
	}
	if len(runtimeAliases) == 0 {
		return false
	}
	isGOOS := func(expr ast.Expr) bool {
		sel, ok := expr.(*ast.SelectorExpr)
		if !ok || sel.Sel.Name != "GOOS" {
			return false
		}
		ident, ok := sel.X.(*ast.Ident)
		return ok && runtimeAliases[ident.Name]
	}
	allowed := map[*ast.SelectorExpr]bool{}
	ast.Inspect(file, func(n ast.Node) bool {
		kv, ok := n.(*ast.KeyValueExpr)
		if !ok {
			return true
		}
		key, ok := kv.Key.(*ast.Ident)
		if !ok || key.Name != "OS" {
			return true
		}
		if sel, ok := kv.Value.(*ast.SelectorExpr); ok && isGOOS(sel) {
			allowed[sel] = true
		}
		return true
	})
	found := false
	ast.Inspect(file, func(n ast.Node) bool {
		if found {
			return false
		}
		if sel, ok := n.(*ast.SelectorExpr); ok && isGOOS(sel) && !allowed[sel] {
			found = true
			return false
		}
		return true
	})
	return found
}
