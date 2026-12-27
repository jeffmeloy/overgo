package landing

import (
	"fmt"
	"go/ast"
	"go/parser"
	"maps"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// The fixture of TestAMethodSetChangeOwesTheTestsThatAskForIt: package a declares T, Quacker and Loud, which embeds it,
// Inner, which quacks, Outer, which embeds Inner, V, and asksHum, which asks for its own package's hum; package b holds each construct of the Go specification through
// which a method added to or removed from a type reaches code whose text did not change, and code that asks nothing.
const (
	methodSetA = "package a\n\n// T is a value.\ntype T struct{ n int }\n\n// N says n.\nfunc (t T) N() int { return %s }\n%s\n" +
		"// Quacker quacks.\ntype Quacker interface{ Quack() }\n\n// Loud quacks loudly.\ntype Loud interface {\n\tQuacker\n\tVolume() int\n}\n\n" +
		"// Inner quacks within.\ntype Inner struct{}\n\n// Quack quacks within.\nfunc (Inner) Quack() {}\n\n// Outer embeds Inner.\ntype Outer struct{ Inner }\n%s\n" +
		"// V hops.\ntype V struct{}\n%s\n// asksHum asks for its package's hum.\nfunc asksHum(v any) bool {\n\t_, ok := v.(interface{ hum() })\n\treturn ok\n}\n"
	methodSetB = "package b\n\nimport (\n\t\"fmt\"\n\t\"reflect\"\n\n\t\"fixture/a\"\n)\n\n" +
		"func Closes(v any) bool { _, ok := v.(interface{ Close() error }); return ok }\n\n" +
		// A type assertion to an interface literal, to a named interface, and to one that embeds it.
		"func Literal(v any) bool {\n\t_, ok := v.(interface{ Quack() })\n\treturn ok\n}\n\n" +
		"func Named(v any) bool {\n\t_, ok := v.(a.Quacker)\n\treturn ok\n}\n\n" +
		"func Embedded(v any) bool {\n\t_, ok := v.(a.Loud)\n\treturn ok\n}\n\n" +
		// A type switch, and an assertion in a generic function.
		"func Switch(v any) int {\n\tswitch v.(type) {\n\tcase a.Quacker:\n\t\treturn 1\n\t}\n\treturn 0\n}\n\n" +
		"func Generic[X any](x X) bool {\n\t_, ok := any(x).(a.Quacker)\n\treturn ok\n}\n\n" +
		// Reflection's lookup by name.
		"func Reflective(v any) bool {\n\t_, ok := reflect.TypeOf(v).MethodByName(\"Quack\")\n\treturn ok\n}\n\n" +
		// A promoted method a type's own may shadow, and the standard library's assertion (fmt asks for a Stringer).
		"func Calls(o a.Outer) { o.Quack() }\n\nfunc Shows(t a.T) string { return fmt.Sprint(t) }\n\n" +
		"func Bound(o a.Outer) func() { return o.Quack }\n\nfunc Expression() func(a.Outer) { return a.Outer.Quack }\n\n" +
		// A struct embedding a type, whose method set holds the type's methods.
		"type W struct{ a.V }\n\nfunc UsesW(w W) W { return w }\n\n" +
		// Code that asks for no method set: it passes a value on, names the type, or asks for its own package's hum.
		"func Passes(v any) any { return v }\n\nfunc Makes() a.T { return a.T{} }\n\n" +
		"func HumElsewhere(v any) bool {\n\t_, ok := v.(interface{ hum() })\n\treturn ok\n}\n"
)

// TestAMethodSetChangeOwesTheTestsThatAskForIt holds executed reach to every construct of the Go specification through
// which a method added to or removed from a type, or its signature changed, reaches code whose own text did not change
// (method-set-reach): a type assertion or a type switch case whose type is an interface declaring the method, a
// literal, a named one or one embedding it, in a generic function as elsewhere, and reflection's lookup of a method,
// each owed where it is, an unexported method's by its own package's interfaces alone; and, where an interface of the
// standard library or a dependency declares the method (fmt asks for a Stringer) or one of them looks methods up or
// counts them, the type itself changes, so what names it is owed. A promoted method that might be shadowed reaches
// its selectors, including method values and method expressions. A conversion or an
// assignment to an interface and a generic constraint are checked as the program compiles, so a method set change
// reaches none whose text did not change. A method no interface declares owes only what executes it, and an edit to a
// method's body alone changes no method set. Over the 300 trunk commits to d4e5ee82c the rule adds 4,094 of 43,766
// executed-reach runs (25.5 of 277.8 recorded hours) at 21 commits: the module's askers and the names abroad declare
// 877 (7.1 h), promotion 688 (0.6 h), and encoding/asn1's count of methods, which makes every exported method's type
// change, 2,529 (17.8 h).
func TestAMethodSetChangeOwesTheTestsThatAskForIt(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	write := func(body, methods, outer, hops string) string {
		writeModule(t, root, map[string]string{"go.mod": "module fixture\n\ngo 1.26\n", "a/a.go": fmt.Sprintf(methodSetA, body, methods, outer, hops),
			"b/b.go":         methodSetB,
			"other/other.go": "package other\ntype T struct{}\nfunc (T) Quack(){}\nfunc Call(t T){ t.Quack() }\n"})
		git("add", "-A")
		git("commit", "-q", "--allow-empty", "-m", "commit")
		return git("rev-parse", "HEAD")
	}
	base := write("t.n", "", "", "")
	askers := []string{"b/b.go Literal", "b/b.go Named", "b/b.go Embedded", "b/b.go Switch", "b/b.go Generic", "b/b.go Reflective"}
	for _, row := range []struct {
		name, body, methods, outer, hops string
		moved                            bool
		owed                             []string
	}{
		{name: "a new embedded receiver cannot change earlier calls", body: "t.n",
			methods: "\ntype Fresh struct{}\ntype Container struct{ Fresh }\nfunc (*Fresh) Close() error { return nil }\nfunc (Fresh) Quack() {}\nfunc Make() any { return Container{} }\n",
			owed:    []string{"a/a.go Fresh.Close", "a/a.go Fresh.Quack", "a/a.go Make"}},
		{name: "a new alias names an existing receiver", body: "t.n", methods: "\ntype Alias = T\nfunc (Alias) Quack() {}\n",
			owed: slices.Concat([]string{"a/a.go Alias.Quack", "b/b.go Bound", "b/b.go Calls", "b/b.go Expression"}, askers)},
		{name: "a method added to a moved receiver", moved: true, body: "t.n", methods: "\ntype Moved struct{}\nfunc (*Moved) Close() error { return nil }\n",
			owed: []string{"a/a.go Moved.Close", "b/b.go Closes"}},
		{name: "a method an interface the module asks for declares", body: "t.n", methods: "\n// Quack quacks.\nfunc (T) Quack() {}\n",
			owed: slices.Concat([]string{"a/a.go T.Quack"}, askers)},
		{name: "a method no interface declares", body: "t.n", methods: "\n// whisper is quiet.\nfunc (T) whisper() {}\n", owed: []string{"a/a.go T.whisper"}},
		{name: "a method the standard library asks for", body: "t.n", methods: "\n// String names it.\nfunc (t T) String() string { return \"t\" }\n",
			owed: []string{"a/a.go T.N", "a/a.go T.String", "b/b.go Makes", "b/b.go Shows"}},
		{name: "a method that shadows a promoted one", body: "t.n", outer: "\n// Quack quacks outside.\nfunc (Outer) Quack() {}\n",
			owed: slices.Concat([]string{"a/a.go Outer.Quack", "b/b.go Calls", "b/b.go Bound", "b/b.go Expression"}, askers)},
		{name: "an unexported method its own package asks for", body: "t.n", methods: "\n// hum hums.\nfunc (T) hum() {}\n",
			owed: []string{"a/a.go T.hum", "a/a.go asksHum"}},
		{name: "an unused method of a type a struct embeds", body: "t.n", hops: "\n// Hop hops.\nfunc (V) Hop() {}\n", owed: []string{"a/a.go V.Hop"}},
		{name: "an embedded type also asked for by a dependency", body: "t.n", hops: "\nfunc (V) String() string { return \"v\" }\n", owed: []string{"a/a.go V.String", "b/b.go UsesW"}},
		{name: "a method's body", body: "t.n + 1", owed: []string{"a/a.go T.N"}},
	} {
		git("checkout", "-q", "-B", "case", base)
		from := base
		if row.moved {
			writeModule(t, root, map[string]string{"a/moved.go": "package a\n type Moved struct{}\n"})
			git("add", "-A")
			git("commit", "-q", "-m", "declare receiver elsewhere")
			from = git("rev-parse", "HEAD")
			git("rm", "-q", "a/moved.go")
		}
		at := write(row.body, row.methods, row.outer, row.hops)
		changes := testcheck.Must(changesSince(newTreeAt(t.Context(), root, at), from))(t)
		if got := slices.Sorted(maps.Keys(changes.functions)); !slices.Equal(got, slices.Sorted(slices.Values(row.owed))) {
			t.Errorf("%s: owes %q; want %q", row.name, got, slices.Sorted(slices.Values(row.owed)))
		}
		if len(changes.packages)+len(changes.testPackages)+len(changes.packageLevel) > 0 {
			t.Errorf("%s: changes packages %q, test packages %q, at package level %q; want none", row.name, slices.Sorted(maps.Keys(changes.packages)),
				slices.Sorted(maps.Keys(changes.testPackages)), changes.packageLevel)
		}
	}
}

// TestACountOfAnInterfacesMethodsAsksForNoTypesMethodSet holds interfaceCounts: a NumMethod behind a test that the
// value counted is an interface counts what the interface declares, as encoding/asn1's two do; one behind no such
// test, behind a test of another value, or behind a test an || can skip, sees every exported method of what it is
// handed.
func TestACountOfAnInterfacesMethodsAsksForNoTypesMethodSet(t *testing.T) {
	t.Parallel()
	for _, row := range []struct {
		condition string
		counts    bool
	}{
		{"t.Kind() == reflect.Interface && t.NumMethod() == 0", true},
		{"v.Kind() == reflect.Interface && v.Type().NumMethod() == 0", true},
		{"ok && reflect.Interface == t.Kind() && t.NumMethod() == 0", true},
		{"t.NumMethod() == 0", false},
		{"ok && t.NumMethod() == 0", false},
		{"u.Kind() == reflect.Interface && t.NumMethod() == 0", false},
		{"(ok || t.Kind() == reflect.Interface) && t.NumMethod() == 0", false},
		{"t.Kind() == reflect.Interface || t.NumMethod() == 0", false},
		{"t.Kind() != reflect.Interface && t.NumMethod() == 0", false},
	} {
		parsed := testcheck.Must(parser.ParseExpr(row.condition))(t)
		counted, calls := map[*ast.CallExpr]bool{}, 0
		ast.Inspect(parsed, func(node ast.Node) bool {
			switch typed := node.(type) {
			case *ast.BinaryExpr:
				interfaceCounts(typed, counted)
			case *ast.CallExpr:
				if selector, isSelector := typed.Fun.(*ast.SelectorExpr); isSelector && selector.Sel.Name == "NumMethod" {
					calls++
					if counted[typed] != row.counts {
						t.Errorf("%s: its NumMethod counts an interface's own methods %v; want %v", row.condition, counted[typed], row.counts)
					}
				}
			}
			return true
		})
		if calls != 1 {
			t.Errorf("%s: read %d calls of NumMethod; want 1", row.condition, calls)
		}
	}
}

// TestOnlyAnEmbeddingTestCanPromoteTheCommandsMethod reproduces an
// unrelated GPU test being scheduled by a cmd/loop method rename.
func TestOnlyAnEmbeddingTestCanPromoteTheCommandsMethod(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	write := func(method string) string {
		writeModule(t, root, map[string]string{
			"go.mod":      "module fixture\n\ngo 1.26\n",
			"cmd/main.go": "package main\ntype runner struct{}\ntype profile struct{}\nfunc (profile) Finish(){}\nfunc End(p profile){ p.Finish() }\n" + method,
			"cmd/main_test.go": "package main\nimport (\"testing\"; \"fixture/h\")\ntype parent struct{profile}\ntype stub struct{runner; parent}\n" +
				"func TestFinish(t *testing.T){ stub{}.Finish() }\nfunc TestDrive(t *testing.T){ h.Drive(stub{}) }\n",
			"h/use.go":      "package h\ntype Finisher interface{ Finish() }\nfunc Drive(x Finisher){ x.Finish() }\n",
			"unused/use.go": "package unused\ntype Finisher interface{ Finish() }\nfunc Drive(x Finisher){ x.Finish() }\n",
			"gpu/gpu.go":    "package gpu\ntype timer struct{}\nfunc (timer) Finish(){}\nfunc Launch(t timer){ t.Finish() }\n",
		})
		git("add", "-A")
		git("commit", "-q", "-m", "edit")
		return git("rev-parse", "HEAD")
	}
	base := write("func (runner) Fill(){}\n")
	current := write("func (runner) Finish(){}\n")
	for _, pair := range [][2]string{{current, base}, {base, current}} {
		changes := testcheck.Must(changesSince(newTreeAt(t.Context(), root, pair[0]), pair[1]))(t)
		if !changes.testEntries["cmd TestFinish"] || !changes.functions["h/use.go Drive"] ||
			changes.functions["cmd/main.go End"] || changes.functions["gpu/gpu.go Launch"] || changes.functions["unused/use.go Drive"] {
			t.Errorf("the stub and its interface caller must change together, got tests %v and functions %v", changes.testEntries, changes.functions)
		}
	}
}

// TestRepeatedBasesReuseReachWithoutChangingStanding checks that separate bases share the target's syntax
// and only the target embedding V can change which Hop the method value selects.
func TestRepeatedBasesReuseReachWithoutChangingStanding(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	git := fixtureGit(t, root)
	git("init", "-q")
	write := func(method, field string) string {
		var alias string
		if field == "Alias" {
			alias = "type Alias = a.V\n"
		}
		writeModule(t, root, map[string]string{"go.mod": "module fixture\n\ngo 1.26\n",
			"a/a.go": "package a\n type V struct{}\n" + method + "\n" +
				"type Inner struct{}\n func (Inner) Turn() {}\n type Outer struct{ Inner }\n",
			"api/i.go": "package api\ntype Hopper interface { Hop() }\n",
			"drive/d.go": "package drive\nimport \"fixture/api\"\nfunc Use(h api.Hopper){ h.Hop() }\n" +
				"func Call(t interface{ Turn() }){ t.Turn() }\n",
			"b/run_test.go": "package b\nimport (\"testing\"; \"fixture/a\"; \"fixture/drive\"; \"fixture/api\")\n" +
				"func TestRun(t *testing.T){ if h, ok := any(W{}).(api.Hopper); ok { drive.Use(h) }; drive.Call(a.Outer{}) }\n",
			"b/b.go": "package b\n import \"fixture/a\"\n type Inner struct{}\n func (Inner) Hop() {}\n type Middle struct{ Inner }\n" +
				alias + "type W struct{ Middle; " + field + " }\n func Uses(w W) W { return w }\n func Select(w W) any { return w.Hop }\n",
			"c/c.go": "package c\n import \"fixture/b\"\n func Indirect(w b.W) any { return w.Hop }\n"})
		git("add", "-A")
		git("commit", "-q", "--allow-empty", "-m", "commit")
		return git("rev-parse", "HEAD")
	}
	for _, field := range []string{"a.V", "*a.V", "Alias", "named a.V"} {
		first, second := write("", field), write("func (V) Hop(int) {}", field)
		const shadow = "\nfunc (Outer) Turn() {}"
		tree := newTreeAt(t.Context(), root, write("func (V) Hop() {}"+shadow, field))
		var syntax *ast.File
		for _, base := range []string{first, second} {
			changes := testcheck.Must(changesSince(tree, base))(t)
			embedded := field != "named a.V"
			if !changes.functions["a/a.go V.Hop"] || changes.functions["b/b.go Uses"] || changes.functions["b/b.go Select"] != embedded || changes.functions["c/c.go Indirect"] != embedded {
				t.Fatalf("field %q owes %v", field, changes.functions)
			}
			// Removing the nearer method restores Inner.Hop. A call which
			// previously reached the nearer one must not keep its old pass.
			reverse := testcheck.Must(changesSince(newTreeAt(t.Context(), root, base), tree.at))(t)
			for _, delta := range []codeChanges{changes, reverse} {
				if delta.functions["drive/d.go Use"] != embedded || !delta.functions["drive/d.go Call"] {
					t.Errorf("field %q missed interface dispatch through an embedding: %v", field, delta.functions)
				}
			}
			if reverse.functions["b/b.go Uses"] || reverse.functions["b/b.go Select"] != embedded || reverse.functions["c/c.go Indirect"] != embedded {
				t.Fatalf("reversing field %q owes %v", field, reverse.functions)
			}
			testcheck.NoError(t, eachGoFileHolding(tree, "-w", []string{"V"}, func(file string, parsed *ast.File) {
				if file == "b/b.go" {
					if syntax != nil && syntax != parsed {
						t.Fatal("unchanged target parsed again for the next base")
					}
					syntax = parsed
				}
			}))
			if syntax == nil {
				t.Fatal("missing receiver user")
			}
		}
		// The signature already matches here. Reusing a different base's edit would owe Select again.
		same := write("func (V) Hop() { return }"+shadow, field)
		changes := testcheck.Must(changesSince(tree, same))(t)
		if !changes.functions["a/a.go V.Hop"] || changes.functions["b/b.go Uses"] || changes.functions["b/b.go Select"] {
			t.Fatalf("body-only edit owes %v", changes.functions)
		}
	}
}
