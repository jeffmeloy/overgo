package landing

import (
	"go/ast"
	"go/parser"
	"go/token"
	"testing"

	"overgo/internal/testcheck"
)

// TestAValueMadeAtItsFirstUseActsOnNothingAsItsPackageInitializes holds the reach rule's reading of a package
// variable to what its initializer runs: a value sync makes at its first use, by one type argument or two
// (sync.OnceValues[A, B], SQA-700), a sentinel error, a standard library function that computes from its arguments, a
// command-line flag's declaration, a conversion, a pure builtin and a function built but not called run none of the
// module's code as the package initializes, and an edit to it owes only its readers; an initializer that calls the
// module's code, a package imported under a standard library's name among it, or calls a function it builds, runs it
// at every test binary's start. The flag, joined path and repeated string a test declares are among the first: a test
// variable that runs code as its package starts makes any change it names owe every test of its package.
func TestAValueMadeAtItsFirstUseActsOnNothingAsItsPackageInitializes(t *testing.T) {
	t.Parallel()
	const imports = "import (\n\t\"errors\"\n\t\"flag\"\n\t\"path/filepath\"\n\t\"regexp\"\n\t\"strings\"\n\t\"sync\"\n\n\t\"overgo/internal/artifact\"\n\tlocal \"overgo/internal/strings\"\n)\n\n"
	for source, want := range map[string]bool{
		"var x = sync.OnceValue(load)":                         false,
		"var x = sync.OnceValue[int](load)":                    false,
		"var x = sync.OnceValues[int, error](load)":            false,
		"var x = sync.OnceValue(func() int { return load() })": false,
		"var errX = errors.New(\"x\")":                         false,
		"var x = regexp.MustCompile(\"a\")":                    false,
		"var x = strings.Split(\"a,b\", \",\")":                false,
		"var x = flag.Bool(\"update\", false, \"\")":           false,
		"var x = flag.String(\"out\", \"\", \"\")":             false,
		"var x = flag.Int(\"budget\", 0, \"\")":                false,
		"var x = flag.Duration(\"pause\", 0, \"\")":            false,
		"var x = filepath.Join(root, \"models\")":              false,
		"var x = strings.Repeat(\"a\", 40) + suffix":           false,
		"var x = uint32(1)":                                    false,
		"var x = []byte(\"a\")":                                false,
		"var x = append(make([]int, 0, 2), len(y))":            false,
		"var _ artifact.Repository = (*Store)(nil)":            false,
		"var x = func() int { return load() }":                 false,
		"var x = table{run: func() { load() }}":                false,
		"var x = func() int { return 1 }()":                    true,
		"var x = artifact.JSONContract(kind, schema)":          true,
		"var x = strings.Split(load(), \",\")":                 true,
		"var x = local.Split(\"a,b\", \",\")":                  true,
		"var x = op.at(\"key\")":                               true,
		"var _ = register()":                                   true,
	} {
		parsed := testcheck.Must(parser.ParseFile(token.NewFileSet(), "x.go", "package p\n\n"+imports+source+"\n", parser.SkipObjectResolution))(t)
		if got := effectful(parsed.Decls[len(parsed.Decls)-1].(*ast.GenDecl), parsed); got != want {
			t.Errorf("%q acts as its package initializes: %t; want %t", source, got, want)
		}
	}
}
