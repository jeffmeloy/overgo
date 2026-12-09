package landing

import (
	"go/ast"
	"go/parser"
	"go/token"
	"testing"

	"overgo/internal/testcheck"
)

// TestAValueMadeAtItsFirstUseActsOnNothingAsItsPackageInitializes holds the reach rule's reading of a package
// variable to what its initializer does: a value sync makes at its first use, by one type argument or two
// (sync.OnceValues[A, B], SQA-700), or a sentinel error, acts on nothing as the package initializes, and an edit to it
// owes only its readers; an initializer that calls anything else, or builds a function, acts at every test binary's
// start.
func TestAValueMadeAtItsFirstUseActsOnNothingAsItsPackageInitializes(t *testing.T) {
	t.Parallel()
	for source, want := range map[string]bool{
		"var x = sync.OnceValue(load)":              false,
		"var x = sync.OnceValue[int](load)":         false,
		"var x = sync.OnceValues[int, error](load)": false,
		"var errX = errors.New(\"x\")":              false,
		"var x = regexp.MustCompile(\"a\")":         true,
		"var x = func() int { return 1 }()":         true,
		"var _ = register()":                        true,
	} {
		parsed := testcheck.Must(parser.ParseFile(token.NewFileSet(), "x.go", "package p\n\n"+source+"\n", parser.SkipObjectResolution))(t)
		if got := effectful(parsed.Decls[0].(*ast.GenDecl)); got != want {
			t.Errorf("%q acts as its package initializes: %t; want %t", source, got, want)
		}
	}
}
