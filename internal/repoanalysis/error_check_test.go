package repoanalysis

import (
	"go/ast"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testevidence"
)

// threeLineCheckLines returns the line numbers of checks in a test file that
// say in three lines what testcheck.NoError says in one (ThreeLineChecks).
func threeLineCheckLines(source gosyntax.File, file *ast.File) []int {
	checks := ThreeLineChecks(file)
	lines := make([]int, 0, len(checks))
	for _, check := range checks {
		lines = append(lines, source.Line(check.Pos()))
	}
	return lines
}

// TestATestChecksAnErrorInOneCall refuses any new three-line error check added
// by a change, while logging the whole-tree count without failing on
// pre-existing lines.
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
	if err = run(); err != nil {
		t.Fatal(err)
	}
	if err != nil {
		// Preserve the reason for checking this assignment.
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
	if got := len(scanFixture(t, "p_test.go", fixture, threeLineCheckLines)); got != 2 {
		t.Fatalf("the fixture holds %d three-line checks, want only the bare check and short declaration", got)
	}
	total, added := scanGoFiles(t, checkoutRoot, readAddedLines(t, checkoutRoot), true, threeLineCheckLines)
	t.Logf("%sthree_line_check=%d", testevidence.ShapeCountPrefix, total)
	for _, site := range added {
		t.Errorf("%s:%d: checks an error in three lines; use testcheck.NoError", site.file, site.line)
	}
}
