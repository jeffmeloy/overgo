package repoanalysis

import (
	"errors"
	"go/ast"
	"go/build/constraint"
	"go/parser"
	"go/token"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// osBuildTags are the operating-system identifiers a Go build constraint or
// filename suffix can restrict a file to.
var osBuildTags = map[string]bool{
	"windows": true, "linux": true, "unix": true, "darwin": true,
	"freebsd": true, "netbsd": true, "openbsd": true, "dragonfly": true,
	"solaris": true, "aix": true, "plan9": true, "android": true, "ios": true,
}

// osHomes are the sole packages and file prefixes permitted to hold
// operating-system build tags, OS filename suffixes, or runtime.GOOS branches,
// each with the mechanic it owns. Adding a home is a reviewed edit of this map.
var osHomes = map[string]string{
	"internal/cuda/dynlib/":    "native shared-library loading and platform CUDA library names and search paths",
	"internal/fsatomic/":       "atomic file replacement, file/volume sync, volume free space, open-file rename semantics, supported systems list, and directory-link and page-cache eviction test fixtures",
	"internal/processcontrol/": "process supervision, turns, process listing, and directory change watches",
	"internal/processlock/":    "OS file locks",
	"internal/processmeasure/": "OS process memory and CPU counters, and a file's page-cache drop and residency",
}

// TestOperatingSystemCodeLivesInItsHomes verifies os-homes/homes-held,
// SQA-535, and SQA-542: every Go file (production or test) outside osHomes
// carries no operating-system build tag, no OS filename suffix, and no
// runtime.GOOS branch (recording an OS fact field excepted), with no file or
// import exemption. Every declared home must hold OS-specific code.
func TestOperatingSystemCodeLivesInItsHomes(t *testing.T) {
	t.Parallel()
	const (
		badBuildTag  = "//go:build windows || linux\n\npackage p\n\nfunc F() {}\n"
		badTestTag   = "//go:build windows\n\npackage p\n\nimport (\n\t\"overgo/internal/artifact\"\n\t\"testing\"\n)\n\nvar _ = artifact.KindFile\nfunc TestX(t *testing.T) {}\n"
		badGOOS      = "package p\n\nimport \"runtime\"\n\nfunc F() bool { return runtime.GOOS == \"windows\" }\n"
		goodFact     = "package p\n\nimport \"runtime\"\n\ntype env struct{ OS string }\n\nfunc F() env { return env{OS: runtime.GOOS} }\n"
		goodHomeGOOS = "package dynlib\n\nimport \"runtime\"\n\nfunc F() bool { return runtime.GOOS == \"windows\" }\n"
	)
	if _, reason := osHomeViolation("internal/foo/bar.go", []byte(badBuildTag)); reason == "" {
		t.Fatal("production fixture with //go:build windows || linux was not refused")
	}
	if _, reason := osHomeViolation("internal/foo/bar_test.go", []byte(badTestTag)); reason == "" {
		t.Fatal("test fixture with //go:build windows importing internal/artifact was not refused")
	}
	if _, reason := osHomeViolation("internal/foo/bar_windows.go", []byte("package p\n\nfunc F() {}\n")); reason == "" {
		t.Fatal("production fixture with _windows.go suffix was not refused")
	}
	if _, reason := osHomeViolation("internal/foo/bar_windows_test.go", []byte("package p\n\nimport \"testing\"\n\nfunc TestX(t *testing.T) {}\n")); reason == "" {
		t.Fatal("test fixture with _windows_test.go suffix was not refused")
	}
	if _, reason := osHomeViolation("cmd/foo/judge_windows_model_test.go", []byte("package p\n")); reason == "" {
		t.Fatal("a file naming windows where Go reads no constraint was not refused")
	}
	if _, reason := osHomeViolation("internal/cuda/dynlib/load_linux_amd64.go", []byte("package dynlib\n")); reason != "" {
		t.Fatalf("a GOOS_GOARCH file name, which Go reads, was refused: %s", reason)
	}
	if _, reason := osHomeViolation("internal/foo/bar.go", []byte(badGOOS)); reason == "" {
		t.Fatal("production fixture branching on runtime.GOOS was not refused")
	}
	if _, reason := osHomeViolation("internal/landing/landing.go", []byte(badGOOS)); reason == "" {
		t.Fatal("internal/landing/landing.go branching on runtime.GOOS was not refused")
	}
	if _, reason := osHomeViolation("internal/foo/bar.go", []byte(goodFact)); reason != "" {
		t.Fatalf("fixture recording OS: runtime.GOOS fact was wrongly refused: %s", reason)
	}
	if home, reason := osHomeViolation("internal/cuda/dynlib/bar.go", []byte(goodHomeGOOS)); reason != "" || home != "internal/cuda/dynlib/" {
		t.Fatalf("fixture inside an OS home got home=%q reason=%q; want internal/cuda/dynlib/ and empty", home, reason)
	}

	homeUsed := map[string]bool{}
	for _, tree := range []string{"cmd", "internal"} {
		err := filepath.WalkDir(filepath.Join(checkoutRoot, tree), func(full string, entry fs.DirEntry, walkErr error) error {
			if walkErr != nil {
				return walkErr
			}
			if entry.IsDir() {
				if entry.Name() == "testdata" {
					return fs.SkipDir
				}
				return nil
			}
			if !strings.HasSuffix(entry.Name(), ".go") {
				return nil
			}
			rel := filepath.ToSlash(testcheck.Must(filepath.Rel(checkoutRoot, full))(t))
			source := testcheck.Must(os.ReadFile(full))(t)
			home, reason := osHomeViolation(rel, source)
			if home != "" {
				homeUsed[home] = true
			}
			if reason != "" {
				t.Errorf("%s: %s", rel, reason)
			}
			return nil
		})
		testcheck.NoError(t, err)
	}
	for _, home := range slices.Sorted(maps.Keys(osHomes)) {
		if !homeUsed[home] {
			t.Errorf("osHomes entry %q (%s) holds no OS-specific code; remove it", home, osHomes[home])
		}
	}
}

func osHomeViolation(rel string, source []byte) (home, reason string) {
	// An operating system named where Go reads no constraint builds the file everywhere while its name says otherwise,
	// in its home or out of it: judge_calibration_windows_model_test.go and 121 more built and ran on Linux, and were
	// read as Windows-only (os-names-in-filenames).
	if hasOSNameAsNoConstraint(rel) {
		return "", "names an operating system in its file name where Go reads no constraint, so it builds everywhere"
	}
	osTag, tagErr := hasOSBuildConstraint(source)
	osSuffix := hasOSFilenameSuffix(rel)
	// Production and test files outside osHomes may only record OS: runtime.GOOS facts.
	osBranch, parseErr := hasNonFactRuntimeGOOS(rel, source)
	if err := errors.Join(tagErr, parseErr); err != nil {
		return "", "cannot be read for the operating systems it names: " + err.Error()
	}
	hasOS := osTag || osSuffix || osBranch
	for prefix := range osHomes {
		if strings.HasPrefix(rel, prefix) {
			if hasOS {
				return prefix, ""
			}
			return "", ""
		}
	}
	if osTag && osSuffix {
		return "", "names an operating system in both //go:build and filename outside osHomes"
	}
	if osTag {
		return "", "names an operating system in //go:build outside osHomes"
	}
	if osSuffix {
		return "", "uses an operating-system filename suffix outside osHomes"
	}
	if osBranch {
		return "", "branches on runtime.GOOS outside osHomes"
	}
	return "", ""
}

// hasOSBuildConstraint says source's //go:build line names an operating system, or why the line cannot be read.
func hasOSBuildConstraint(source []byte) (bool, error) {
	for line := range strings.Lines(string(source)) {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "package ") {
			return false, nil
		}
		if !constraint.IsGoBuild(trimmed) {
			continue
		}
		expr, err := constraint.Parse(trimmed)
		if err != nil {
			return false, err
		}
		if exprNamesOS(expr) {
			return true, nil
		}
	}
	return false, nil
}

func exprNamesOS(expr constraint.Expr) bool {
	switch typed := expr.(type) {
	case *constraint.TagExpr:
		return osBuildTags[typed.Tag]
	case *constraint.NotExpr:
		return exprNamesOS(typed.X)
	case *constraint.AndExpr:
		return exprNamesOS(typed.X) || exprNamesOS(typed.Y)
	case *constraint.OrExpr:
		return exprNamesOS(typed.X) || exprNamesOS(typed.Y)
	default:
		return false
	}
}

func hasOSFilenameSuffix(rel string) bool {
	stem, ok := strings.CutSuffix(rel, ".go")
	if !ok {
		return false
	}
	stem = strings.TrimSuffix(stem, "_test")
	cut := strings.LastIndexByte(stem, '_')
	if cut < 0 {
		return false
	}
	return osBuildTags[stem[cut+1:]]
}

// archBuildTags are the architectures Go reads after an operating system at a file name's end (name_GOOS_GOARCH).
var archBuildTags = map[string]bool{
	"386": true, "amd64": true, "arm": true, "arm64": true, "loong64": true, "mips": true, "mips64": true, "mips64le": true,
	"mipsle": true, "ppc64": true, "ppc64le": true, "riscv64": true, "s390x": true, "wasm": true,
}

// hasOSNameAsNoConstraint says a Go file's name holds an operating system's name as an element before its last, where Go
// reads no build constraint (a name_GOOS_GOARCH pair apart, which Go does read).
func hasOSNameAsNoConstraint(rel string) bool {
	stem, ok := strings.CutSuffix(filepath.Base(rel), ".go")
	if !ok {
		return false
	}
	elements := strings.Split(strings.TrimSuffix(stem, "_test"), "_")
	for index, element := range elements[1:max(1, len(elements)-1)] {
		if osBuildTags[element] && !(index+2 == len(elements)-1 && archBuildTags[elements[len(elements)-1]]) {
			return true
		}
	}
	return false
}

// hasNonFactRuntimeGOOS says source branches on runtime.GOOS other than to record it as a fact (OS: runtime.GOOS), or
// why it cannot be parsed.
func hasNonFactRuntimeGOOS(rel string, source []byte) (bool, error) {
	file, err := parser.ParseFile(token.NewFileSet(), rel, source, 0)
	if err != nil {
		return false, err
	}
	runtimeAliases := map[string]bool{}
	for local, imported := range fileImports(file) {
		if imported == "runtime" {
			runtimeAliases[local] = true
		}
	}
	if len(runtimeAliases) == 0 {
		return false, nil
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
	return found, nil
}
