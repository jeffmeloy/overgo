package landing

import (
	"slices"
	"strings"
	"testing"
)

// TestADirectiveOrImportChangeReachesItsPackage verifies that a change the toolchain reads as code outside any function
// changes the file at its package's level, so every pass that executed the package reruns (SQA-659): the cgo preamble
// and its #cgo lines above import "C", a //go:build line; that a //go:embed line changes the variable it fills, by name,
// as a constant's value does (SQA-740); that an import path added or removed, a blank one among them, is named for its
// binary to judge (startupChanged, test-helper-reach); while an import's alias, a function's doc comment, an ordinary
// comment and the layout change nothing.
func TestADirectiveOrImportChangeReachesItsPackage(t *testing.T) {
	t.Parallel()
	const base = `//go:build linux

package work

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
*/
import "C"

import (
	_ "embed"
	"strings"
)

//go:embed kernel.ptx
var kernel string

// Upper raises its argument.
func Upper(s string) string { return strings.ToUpper(s) + kernel }
`
	for _, row := range []struct {
		name, from, to string
		packageLevel   bool
		imports, names []string
	}{
		{"a #cgo line", "#cgo LDFLAGS: -ldl", "#cgo LDFLAGS: -ldl -lm", true, nil, nil},
		{"the C code of the preamble", "#include <dlfcn.h>", "#include <dlfcn.h>\n#include <math.h>", true, nil, nil},
		{"a //go:embed path", "//go:embed kernel.ptx", "//go:embed kernel_sm80.ptx", false, nil, []string{"kernel"}},
		{"a //go:build line", "//go:build linux", "//go:build linux && amd64", true, nil, nil},
		{"an import's alias", "\t\"strings\"", "\ttext \"strings\"", false, nil, nil},
		{"a blank import", "\t_ \"embed\"", "\t_ \"embed\"\n\t_ \"net/http/pprof\"", false, []string{"net/http/pprof"}, nil},
		{"a function's doc comment", "// Upper raises its argument.", "// Upper raises its argument to capitals.", false, nil, nil},
		{"an ordinary comment and layout", "var kernel string", "var kernel string // the PTX the card loads", false, nil, nil},
	} {
		to := replaceOnce(t, base, row.from, row.to)
		functions, names, imports, packageLevel, err := changedDeclarations("work/work.go", []byte(base), []byte(to))
		if err != nil || packageLevel != row.packageLevel || !slices.Equal(imports, row.imports) || !slices.Equal(names, row.names) || len(functions) != 0 && !row.packageLevel {
			t.Errorf("%s: package level %t, imports %q, functions %q, names %q (%v); want package level %t, imports %q, names %q and no function changed",
				row.name, packageLevel, imports, functions, names, err, row.packageLevel, row.imports, row.names)
		}
	}
}

// replaceOnce is source with from, which it holds once, replaced by to.
func replaceOnce(t *testing.T, source, from, to string) string {
	t.Helper()
	if strings.Count(source, from) != 1 {
		t.Fatalf("the fixture does not hold %q once", from)
	}
	return strings.Replace(source, from, to, 1)
}
