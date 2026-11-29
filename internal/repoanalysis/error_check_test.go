package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// threeLineCheckCeiling is the most three-line error checks the module's tests may keep: what
// compact-tests/fatal-check left, in tests that a compatibility claim or a pinned record binds, which change with a
// verification of their own, in the CUDA executor's and driver's, which change with the next landing that runs the
// device lane in full, and those whose init spans lines or assigns an err declared before it.
const threeLineCheckCeiling = 1906

// threeLineChecks counts the checks of a test file that say in three lines what testcheck.NoError says in one
// (ThreeLineChecks).
func threeLineChecks(file *ast.File) int { return len(ThreeLineChecks(file)) }

// testFileCount is what count reads in the module's test files outside testdata, each parsed from its syntax alone.
func testFileCount(t *testing.T, count func(*ast.File) int) int {
	t.Helper()
	total := 0
	for _, top := range []string{"cmd", "internal"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(checkoutRoot, top), func(path string, entry fs.DirEntry, err error) error {
			if err != nil || entry.IsDir() || !strings.HasSuffix(path, "_test.go") || strings.Contains(filepath.ToSlash(path), "/testdata/") {
				return err
			}
			source, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			file, err := parser.ParseFile(token.NewFileSet(), path, source, parser.SkipObjectResolution)
			if err != nil {
				return err
			}
			total += count(file)
			return nil
		}))
	}
	return total
}

// TestATestChecksAnErrorInOneCall holds the module's tests to threeLineCheckCeiling three-line error checks, so a test
// says the check in one call, testcheck.NoError, and the three-line form does not come back. A fixture pins the
// reading: the bare check and its init form count, and an else-if, a check with an else, another receiver's and a
// formatted failure do not.
func TestATestChecksAnErrorInOneCall(t *testing.T) {
	t.Parallel()
	const fixture = `package p

import "testing"

func checked(t *testing.T) {
	var err error
	if err != nil {
		t.Fatal(err)
	}
	if err := run(); err != nil {
		t.Fatal(err)
	}
	if err == nil {
	} else if err != nil {
		t.Fatal(err)
	}
	if err != nil {
		t.Fatal(err)
	} else {
		t.Log("ran")
	}
	if err != nil {
		other.Fatal(err)
	}
	if err != nil {
		t.Fatalf("run: %v", err)
	}
}
`
	parsed := testcheck.Must(parser.ParseFile(token.NewFileSet(), "p_test.go", fixture, parser.SkipObjectResolution))(t)
	if got := threeLineChecks(parsed); got != 2 {
		t.Fatalf("the fixture holds %d three-line checks, want the bare check and its init form", got)
	}
	total := testFileCount(t, threeLineChecks)
	if total > threeLineCheckCeiling {
		t.Errorf("the module's tests hold %d three-line error checks, over the ceiling of %d, so say each in one call with testcheck.NoError", total, threeLineCheckCeiling)
	}
	fellUnder(t, "error_check_test.go", "threeLineCheckCeiling", threeLineCheckCeiling, total)
}
