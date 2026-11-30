package repoanalysis

import (
	"go/build/constraint"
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

// osBuildTags are the operating-system identifiers a Go build constraint or
// filename suffix can restrict a test to.
var osBuildTags = map[string]bool{
	"windows": true, "linux": true, "unix": true, "darwin": true,
	"freebsd": true, "netbsd": true, "openbsd": true, "dragonfly": true,
	"solaris": true, "aix": true, "plan9": true, "android": true, "ios": true,
}

// osTestHomePrefixes are the packages and file prefixes that own OS-specific
// mechanics and may hold OS-tagged tests directly.
var osTestHomePrefixes = []string{
	"internal/cuda/dynlib/",
	"internal/cuda/nvvfx/",
	"internal/cuda/driver/commit_",
	"internal/processlock/",
	"internal/processcontrol/",
	"internal/processmeasure/",
	"internal/testprocess/",
	"internal/fsatomic/",
	"internal/quietmachine/",
	"internal/artifact/",
	"internal/heldfile/",
	"internal/landing/space_sync_",
}

// osHomeImportPaths are the OS-home packages whose direct import justifies an
// OS-constrained test outside the home itself.
var osHomeImportPaths = map[string]bool{
	"overgo/internal/cuda/dynlib":    true,
	"overgo/internal/cuda/nvvfx":     true,
	"overgo/internal/processlock":    true,
	"overgo/internal/processcontrol": true,
	"overgo/internal/processmeasure": true,
	"overgo/internal/testprocess":    true,
	"overgo/internal/fsatomic":       true,
	"overgo/internal/quietmachine":   true,
	"overgo/internal/artifact":       true,
	"overgo/internal/heldfile":       true,
}

// TestADeviceTestNamesNoOperatingSystem verifies os-homes/device-tests: no test
// file outside the OS homes may carry an operating-system build tag or filename
// suffix unless it imports syscall, golang.org/x/sys, or an OS-home package.
// Device tests carry no OS tag; testutil.Require skips them where no card is
// admitted.
func TestADeviceTestNamesNoOperatingSystem(t *testing.T) {
	t.Parallel()
	// Pin the detector on synthetic fixtures first.
	const badTag = "//go:build windows && modeltest\n\npackage p\n\nimport \"testing\"\n\nfunc TestX(t *testing.T) {}\n"
	const badSuffix = "package p\n\nimport \"testing\"\n\nfunc TestX(t *testing.T) {}\n"
	const goodSys = "//go:build windows\n\npackage p\n\nimport (\n\t\"syscall\"\n\t\"testing\"\n)\n\nvar _ = syscall.EACCES\nfunc TestX(t *testing.T) {}\n"
	const goodHome = "//go:build windows\n\npackage p\n\nimport (\n\t\"overgo/internal/fsatomic\"\n\t\"testing\"\n)\n\nvar _ = fsatomic.SyncFile\nfunc TestX(t *testing.T) {}\n"
	const goodModel = "//go:build modeltest\n\npackage p\n\nimport \"testing\"\n\nfunc TestX(t *testing.T) {}\n"

	if reason := deviceTestOSViolation("internal/foo/bar_test.go", []byte(badTag)); reason == "" {
		t.Fatal("fixture with //go:build windows && modeltest was not refused")
	}
	if reason := deviceTestOSViolation("internal/foo/bar_windows_test.go", []byte(badSuffix)); reason == "" {
		t.Fatal("fixture with _windows_test.go suffix was not refused")
	}
	if reason := deviceTestOSViolation("internal/foo/bar_windows_test.go", []byte(goodSys)); reason != "" {
		t.Fatalf("fixture importing syscall was wrongly refused: %s", reason)
	}
	if reason := deviceTestOSViolation("internal/foo/bar_windows_test.go", []byte(goodHome)); reason != "" {
		t.Fatalf("fixture importing an OS home was wrongly refused: %s", reason)
	}
	if reason := deviceTestOSViolation("internal/foo/bar_model_test.go", []byte(goodModel)); reason != "" {
		t.Fatalf("untagged modeltest fixture was wrongly refused: %s", reason)
	}

	root := checkoutRoot
	var violations []string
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
			if !strings.HasSuffix(entry.Name(), "_test.go") {
				return nil
			}
			rel := filepath.ToSlash(testcheck.Must(filepath.Rel(root, full))(t))
			source := testcheck.Must(os.ReadFile(full))(t)
			if reason := deviceTestOSViolation(rel, source); reason != "" {
				violations = append(violations, rel+": "+reason)
			}
			return nil
		})
		testcheck.NoError(t, err)
	}
	for _, violation := range violations {
		t.Error(violation)
	}
}

func deviceTestOSViolation(rel string, source []byte) string {
	osTag := hasOSBuildConstraint(source)
	osSuffix := hasOSFilenameSuffix(rel)
	if !osTag && !osSuffix {
		return ""
	}
	for _, prefix := range osTestHomePrefixes {
		if strings.HasPrefix(rel, prefix) {
			return ""
		}
	}
	file, err := parser.ParseFile(token.NewFileSet(), rel, source, parser.ImportsOnly)
	if err != nil {
		return "cannot parse imports: " + err.Error()
	}
	for _, spec := range file.Imports {
		imported, err := strconv.Unquote(spec.Path.Value)
		if err != nil {
			continue
		}
		if imported == "syscall" || strings.HasPrefix(imported, "golang.org/x/sys") || osHomeImportPaths[imported] {
			return ""
		}
	}
	switch {
	case osTag && osSuffix:
		return "names an operating system in both //go:build and filename without importing syscall, golang.org/x/sys, or an OS home"
	case osTag:
		return "names an operating system in //go:build without importing syscall, golang.org/x/sys, or an OS home"
	default:
		return "uses an operating-system filename suffix without importing syscall, golang.org/x/sys, or an OS home"
	}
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
	stem, ok := strings.CutSuffix(rel, "_test.go")
	if !ok {
		return false
	}
	cut := strings.LastIndexByte(stem, '_')
	if cut < 0 {
		return false
	}
	return osBuildTags[stem[cut+1:]]
}
