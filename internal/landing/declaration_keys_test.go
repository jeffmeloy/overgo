package landing

import (
	"slices"
	"testing"
)

// TestOneDeclarationNotifiesOnlyItsUsers holds executed reach to keying each spec of a grouped declaration alone
// (SQA-700): one lock name added to processlock's group of entries made 941 of 1,076 recorded lane tests owed, the
// group read as one declaration and its stateEntry calls as package-level effects. A spec added beside others changes
// its own name alone; a sentinel error and a value made once at first use are no package-level effect; a constant
// group whose values follow their order (iota) is one key, since a spec added in it changes the values after it; and a
// variable whose initializer computes at init still changes the package.
func TestOneDeclarationNotifiesOnlyItsUsers(t *testing.T) {
	t.Parallel()
	const head = "package p\n\nimport (\n\t\"errors\"\n\t\"sync\"\n)\n\n"
	for _, change := range []struct {
		name          string
		before, after string
		names         []string
		packageLevel  bool
	}{
		{"a spec added to a group", head + "var (\n\tA = Entry{name: \"a\"}\n\tB = Entry{name: \"b\"}\n)\n",
			head + "var (\n\tA = Entry{name: \"a\"}\n\tC = Entry{name: \"c\"}\n\tB = Entry{name: \"b\"}\n)\n", []string{"C"}, false},
		{"a sentinel error", head + "var (\n\tErrA = errors.New(\"a\")\n)\n", head + "var (\n\tErrA = errors.New(\"a\")\n\tErrB = errors.New(\"b\")\n)\n", []string{"ErrB"}, false},
		{"a value made once", head + "var load = sync.OnceValue(func() int { return 1 })\n", head + "var load = sync.OnceValue(func() int { return 2 })\n", []string{"load"}, false},
		{"an ordered constant group", head + "const (\n\tA = iota\n\tB\n)\n", head + "const (\n\tA = iota\n\tC\n\tB\n)\n", []string{"A", "B", "C"}, false},
		{"an initializer computing at init", head + "var (\n\tA = 1\n)\n", head + "var (\n\tA = 1\n\tB = compute()\n)\n", nil, true},
	} {
		_, names, _, packageLevel, err := changedDeclarations("p/p.go", []byte(change.before), []byte(change.after))
		slices.Sort(names)
		names = slices.Compact(names)
		if err != nil || !slices.Equal(names, change.names) || packageLevel != change.packageLevel {
			t.Errorf("%s changes %q, the package %t (%v); want %q, the package %t", change.name, names, packageLevel, err, change.names, change.packageLevel)
		}
	}
}
