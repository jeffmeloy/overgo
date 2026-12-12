package landing

import (
	"fmt"
	"maps"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// The fixture of TestATypesChangeOwesTheTestsThatCouldSeeIt: package a declares Director, which gains an unexported
// field, Speaker, which gains a method, and nothing else changed; package c an iota group a constant is inserted into;
// package b holds each way Go lets those changes reach code whose own text did not change, and code that names nothing
// changed. typeReachHolders' functions are each owed; Unrelated is not.
const (
	typeReachA       = "package a\n\n// Director holds a session.\ntype Director struct {\n\tname string\n%s}\n\n// Name says its name.\nfunc (d *Director) Name() string { return d.name }\n\n// Speaker speaks.\ntype Speaker interface {\n\tSpeak() string\n%s}\n\n// Untouched names nothing changed.\nfunc Untouched() int { return 1 }\n"
	typeReachC       = "package c\n\nconst (\n\t// First is first.\n\tFirst = iota\n%s\t// Second follows First.\n\tSecond\n)\n"
	typeReachHolders = "package b\n\nimport (\n\t\"fmt\"\n\t\"reflect\"\n\t\"unsafe\"\n\n\t\"fixture/a\"\n\t\"fixture/c\"\n)\n\n" +
		// A field holding it by value: layout, comparison and printing change with it.
		"type ByValue struct{ d a.Director }\n\nfunc ShowValue(v ByValue) string { return fmt.Sprintf(\"%v\", v) }\n\n" +
		// Embedding: promoted fields and methods.
		"type Embedded struct{ *a.Director }\n\nfunc (e Embedded) Promoted() string { return e.Name() }\n\n" +
		// Behind a pointer: a selected field hands the director to code that names neither, and fmt prints its fields.
		"type Behind struct{ d *a.Director }\n\nfunc ShowBehind(b Behind) string { return fmt.Sprintf(\"%v\", b.d) }\n\n" +
		// A holder of the pointer holder, by value.
		"type Route struct{ b Behind }\n\nfunc (r Route) Serve() string { return ShowBehind(r.b) }\n\n" +
		// A map key: comparison and hashing.
		"type Keyed map[a.Director]int\n\nfunc Count(k Keyed) int { return len(k) }\n\n" +
		// A generic instantiation.
		"type Box[T any] struct{ v T }\n\nfunc Boxed() Box[a.Director] { return Box[a.Director]{} }\n\n" +
		// A defined type over it: its size, seen by unsafe.
		"type Defined a.Director\n\nfunc Size() uintptr { return unsafe.Sizeof(Defined{}) }\n\n" +
		// A conversion, an alias, a composite literal and reflection.
		"func Convert(d Defined) a.Director { return a.Director(d) }\n\ntype Alias = a.Director\n\nfunc ViaAlias(d Alias) string { return d.Name() }\n\n" +
		"func Make() a.Director { return a.Director{} }\n\nfunc Fields() int { return reflect.TypeFor[a.Director]().NumField() }\n\n" +
		// A variable of it.
		"var Default a.Director\n\nfunc UsesDefault() string { return Default.Name() }\n\n" +
		// An interface's method set: embedded in another, and asserted.
		"type Both interface {\n\ta.Speaker\n\tClose() error\n}\n\nfunc UseBoth(x Both) error { return x.Close() }\n\n" +
		"func Asserts(v any) bool {\n\t_, ok := v.(a.Speaker)\n\treturn ok\n}\n\n" +
		// An iota neighbour's value, and a constant computed from it.
		"const Derived = c.Second + 1\n\nfunc UsesSecond() int { return c.Second }\n\nfunc UsesDerived() int { return Derived }\n\n" +
		"func Unrelated() int { return 2 }\n"
	typeReachTests = "package b\n\nimport \"testing\"\n\nfunc behind() Behind { return Behind{} }\n\n" +
		"func TestUsesBehind(t *testing.T) { _ = behind() }\n\nfunc TestNothing(t *testing.T) { _ = Unrelated() }\n"
)

// TestATypesChangeOwesTheTestsThatCouldSeeIt holds executed reach to every way the Go specification lets a change to a
// type or constant declaration alter code whose own text did not change (type-change-reach): a function naming the
// type, and through the name closure one naming a declaration that holds it by value, embeds it, holds it behind a
// pointer (a field selected from it hands the value to code that names neither, and this module's reflective walkers,
// artifact.DeepCopy among them, follow pointers), keys a map by it, instantiates a generic type with it, is defined
// over it or aliases it, or is a variable of it; an interface's added method reaches what embeds or asserts it; an
// inserted iota constant reaches what names the neighbour whose value moved and what is computed from it; and a test
// whose helper names a holder is owed. Code naming nothing changed is owed nothing. The closure stays this wide: over
// the 300 trunk commits to c19c50425 a type's name closure alone owed 579 of 41,461 executed-reach runs (0.9 of 264
// recorded hours), its second and later hops 523 (0.3 h), and e85d9d0e3's 370 closure functions owed no test that its
// directly changed functions did not; narrowing past a pointer holder rests on no reflective walker of the module
// rendering what it allocates behind one, which nothing in the tree holds.
func TestATypesChangeOwesTheTestsThatCouldSeeIt(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	write := func(field, method, inserted string) {
		writeModule(t, root, map[string]string{"go.mod": "module fixture\n\ngo 1.26\n", "a/a.go": fmt.Sprintf(typeReachA, field, method),
			"c/c.go": fmt.Sprintf(typeReachC, inserted), "b/b.go": typeReachHolders, "b/b_test.go": typeReachTests})
		git("add", "-A")
		git("commit", "-q", "-m", "commit")
	}
	write("", "", "")
	write("\tresident int\n", "\tQuiet() bool\n", "\t// Inserted moves Second.\n\tInserted\n")
	changes := testcheck.Must(changesSince(newTreeAt(t.Context(), root, git("rev-parse", "HEAD")), git("rev-parse", "HEAD^")))(t)
	for _, function := range []string{"a/a.go Director.Name", "b/b.go ShowValue", "b/b.go Embedded.Promoted", "b/b.go ShowBehind", "b/b.go Route.Serve",
		"b/b.go Count", "b/b.go Boxed", "b/b.go Size", "b/b.go Convert", "b/b.go ViaAlias", "b/b.go Make", "b/b.go Fields", "b/b.go UsesDefault",
		"b/b.go UseBoth", "b/b.go Asserts", "b/b.go UsesSecond", "b/b.go UsesDerived"} {
		if !changes.functions[function] {
			t.Errorf("%s can see the change and is not owed; changed functions %q", function, slices.Sorted(maps.Keys(changes.functions)))
		}
	}
	for _, function := range []string{"b/b.go Unrelated", "a/a.go Untouched"} {
		if changes.functions[function] {
			t.Errorf("%s names nothing changed and is owed", function)
		}
	}
	if !changes.testEntries["b TestUsesBehind"] || changes.testEntries["b TestNothing"] || changes.testPackages["b"] || len(changes.packages) > 0 {
		t.Errorf("tests owed %q, test packages %q, packages %q; want TestUsesBehind alone, through its helper", slices.Sorted(maps.Keys(changes.testEntries)),
			slices.Sorted(maps.Keys(changes.testPackages)), slices.Sorted(maps.Keys(changes.packages)))
	}
}
