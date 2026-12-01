package repoanalysis

import (
	"go/ast"
	"go/build/constraint"
	"go/parser"
	"go/token"
	"io/fs"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strconv"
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
	"internal/artifact/":               "host path rules, drive-letter normalization, and executable suffix",
	"internal/cuda/driver/commit_":     "Windows VirtualAlloc commit reservation beside the CUDA driver",
	"internal/cuda/dynlib/":            "native shared-library loading and platform CUDA library names and search paths",
	"internal/cuda/nvvfx/":             "NVIDIA Video Effects Windows library binding",
	"internal/fsatomic/":               "atomic file replacement, file/volume sync, volume free space, open-file rename semantics, supported systems list, and directory-link test fixtures",
	"internal/heldfile/":               "Windows share-locked file handles and write-refusal capability",
	"internal/hostexpert/cores_":       "Windows physical-core topology and thread affinity",
	"internal/modeldevice/shard_file_": "Windows unbuffered shard reads",
	"internal/processcontrol/":         "process supervision, turns, process listing, and directory change watches",
	"internal/processlock/":            "OS file locks",
	"internal/processmeasure/":         "OS process memory and CPU counters",
	"internal/quietmachine/":           "host-wide quiet-machine coordination",
	"internal/testprocess/":            "test-child process counters",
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
	osTag := hasOSBuildConstraint(source)
	osSuffix := hasOSFilenameSuffix(rel)
	// Production and test files outside osHomes may only record OS: runtime.GOOS facts.
	osBranch := hasNonFactRuntimeGOOS(rel, source)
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

func hasOSBuildConstraint(source []byte) bool {
	for line := range strings.Lines(string(source)) {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, "package ") {
			return false
		}
		if !constraint.IsGoBuild(trimmed) {
			continue
		}
		expr, err := constraint.Parse(trimmed)
		if err != nil {
			continue
		}
		if exprNamesOS(expr) {
			return true
		}
	}
	return false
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
