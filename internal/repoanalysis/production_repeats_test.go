package repoanalysis

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/types"
	"path"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/gitauthority"
	"overgo/internal/testcheck"
	"overgo/internal/testevidence"
)

// repeatLeast is the fewest syntax nodes a body holds for its repeats to count: a body smaller than that is an idiom,
// which a helper would not shorten.
const repeatLeast = 20

// parameterLeast is the most values two bodies of one skeleton may differ in and still be one repeat with those values
// as its parameters.
const parameterLeast = 3

// functionLocal says variable is declared within a function: it has a package, and a scope of its own that is not the
// package's.
func functionLocal(variable *types.Var) bool {
	owner, scope := variable.Pkg(), variable.Parent()
	return owner != nil && scope != nil && scope != owner.Scope()
}

// bodyShape reads a body as the checker resolves it: its skeleton, each node's kind and each operator, with each local
// variable named by the order it first appears and each literal and each other name a hole; and the values that fill
// the holes, in order. Two bodies that differ only in their locals' names have one skeleton and one list of values.
// A closure's signature is left out, since the function it is passed to fixes it: a one-line call of a shared helper
// with a closure is then the idiom it is and no repeat of every other such call.
func bodyShape(body ast.Node, info *types.Info) (skeleton string, values []string, nodes int) {
	var out strings.Builder
	locals := map[types.Object]int{}
	signatures := map[ast.Node]bool{}
	ast.Inspect(body, func(node ast.Node) bool {
		if node == nil {
			out.WriteString(")")
			return true
		}
		if closure, is := node.(*ast.FuncLit); is {
			signatures[closure.Type] = true
		}
		if _, comment := node.(*ast.CommentGroup); comment || signatures[node] {
			return false
		}
		nodes++
		out.WriteString("(" + reflect.TypeOf(node).Elem().Name())
		switch typed := node.(type) {
		case *ast.Ident:
			object := info.Defs[typed]
			if object == nil {
				object = info.Uses[typed]
			}
			if local, isVar := object.(*types.Var); isVar && !local.IsField() && functionLocal(local) {
				order, seen := locals[object]
				if !seen {
					order = len(locals)
					locals[object] = order
				}
				out.WriteString(" L" + strconv.Itoa(order))
			} else {
				out.WriteString(" ?")
				values = append(values, typed.Name)
			}
		case *ast.BasicLit:
			out.WriteString(" ?")
			values = append(values, typed.Value)
		case *ast.BinaryExpr:
			out.WriteString(" " + typed.Op.String())
		case *ast.UnaryExpr:
			out.WriteString(" " + typed.Op.String())
		case *ast.AssignStmt:
			out.WriteString(" " + typed.Tok.String())
		case *ast.IncDecStmt:
			out.WriteString(" " + typed.Tok.String())
		case *ast.BranchStmt:
			out.WriteString(" " + typed.Tok.String())
		}
		return true
	})
	return out.String(), values, nodes
}

// bodySite is one body of repeatLeast nodes or more: where it stands, its nodes and the values its skeleton holds.
type bodySite struct {
	at     string
	file   string
	nodes  int
	values []string
}

// bodyRepeatGroup is one group of repeated bodies along with its sites and node count.
type bodyRepeatGroup struct {
	skeleton string
	nodes    int
	sites    []bodySite
	at       []string
}

// linkedPackages loads the module at root and the import paths of the packages its commands link.
func linkedPackages(t *testing.T, root string) (*moduleLoad, map[string]bool) {
	t.Helper()
	load := testcheck.Must(loadModule(t.Context(), root))(t)
	linked := map[string]bool{}
	for importPath, checked := range load.module {
		if checked.listed.Name == "main" {
			for linkedPath := range load.closure(importPath) {
				linked[linkedPath] = true
			}
		}
	}
	return load, linked
}

// productionBodies reads the function and closure bodies of repeatLeast nodes or more of the loaded module's linked
// packages, outside generated files, by skeleton.
func productionBodies(load *moduleLoad, linked map[string]bool) map[string][]bodySite {
	skeletons := map[string][]bodySite{}
	for importPath, checked := range load.module {
		if !linked[importPath] {
			continue
		}
		for _, file := range checked.files {
			if ast.IsGenerated(file) {
				continue
			}
			ast.Inspect(file, func(node ast.Node) bool {
				var body *ast.BlockStmt
				switch typed := node.(type) {
				case *ast.FuncDecl:
					body = typed.Body
				case *ast.FuncLit:
					body = typed.Body
				}
				if body == nil {
					return true
				}
				if skeleton, values, nodes := bodyShape(body, checked.info); nodes >= repeatLeast {
					place := load.fset.Position(body.Pos())
					relative, _ := filepath.Rel(load.root, place.Filename)
					relSlash := filepath.ToSlash(relative)
					skeletons[skeleton] = append(skeletons[skeleton], bodySite{
						at: fmt.Sprintf("%s:%d", relSlash, place.Line), file: relSlash,
						nodes: nodes, values: values,
					})
				}
				return true
			})
		}
	}
	return skeletons
}

// differing counts the values two bodies of one skeleton differ in.
func differing(left, right []string) int {
	count := 0
	for index := range left {
		if left[index] != right[index] {
			count++
		}
	}
	return count
}

// bodyRepeatGroups groups the bodies of each skeleton into repeats, returning
// each group with its sites, and the total repeated nodes beyond
// one copy of each group.
func bodyRepeatGroups(skeletons map[string][]bodySite, most int) ([]bodyRepeatGroup, int) {
	var groups []bodyRepeatGroup
	repeated := 0
	for skeleton, sites := range skeletons {
		if len(sites) < 2 {
			continue
		}
		sites = slices.SortedFunc(slices.Values(sites), func(a, b bodySite) int { return strings.Compare(a.at, b.at) })
		var open [][]bodySite
		for _, site := range sites {
			at := slices.IndexFunc(open, func(group []bodySite) bool { return differing(group[0].values, site.values) <= most })
			if at < 0 {
				open = append(open, []bodySite{site})
			} else {
				open[at] = append(open[at], site)
			}
		}
		for _, group := range open {
			parameters := slices.ContainsFunc(group[1:], func(site bodySite) bool { return differing(group[0].values, site.values) > 0 })
			if len(group) < 2 || most > 0 && !parameters {
				continue
			}
			repeated += (len(group) - 1) * group[0].nodes
			sortedSites := slices.Clone(group)
			slices.SortFunc(sortedSites, func(a, b bodySite) int { return strings.Compare(a.at, b.at) })
			at := make([]string, len(sortedSites))
			for index, site := range sortedSites {
				at[index] = site.at
			}
			groups = append(groups, bodyRepeatGroup{skeleton: skeleton, nodes: group[0].nodes, sites: sortedSites, at: at})
		}
	}
	slices.SortFunc(groups, func(a, b bodyRepeatGroup) int { return strings.Compare(a.at[0], b.at[0]) })
	return groups, repeated
}

// bodyRepeats returns the string-slice view of bodyRepeatGroups.
func bodyRepeats(skeletons map[string][]bodySite, most int) ([][]string, int) {
	groups, repeated := bodyRepeatGroups(skeletons, most)
	formatted := make([][]string, len(groups))
	for index, group := range groups {
		formatted[index] = append([]string{strconv.Itoa(group.nodes)}, group.at...)
	}
	return formatted, repeated
}

// previousBodies reads only the changed production files at HEAD. A deletion alone
// can turn a function into a forwarder without adding a single line.
type previousBodies struct {
	changed map[string]bool
	copies  map[string]int
	calls   map[string]bool
}

func beforeEdit(t *testing.T, load *moduleLoad, linked map[string]bool) previousBodies {
	t.Helper()
	head, names, err := gitauthority.ChangedFiles(t.Context(), load.root)
	testcheck.NoError(t, err)
	before := previousBodies{changed: map[string]bool{}, copies: map[string]int{}, calls: map[string]bool{}}
	var objects []string
	for _, name := range names {
		if strings.HasSuffix(name, ".go") && !strings.HasSuffix(name, "_test.go") {
			before.changed[name] = true
			objects = append(objects, head+":"+name)
		}
	}
	if len(objects) == 0 {
		return before
	}
	blobs := testcheck.Must(gitauthority.Objects(t.Context(), load.root, objects))(t)
	byFolder := map[string][]string{}
	for name := range before.changed {
		if _, exists := blobs[head+":"+name]; exists {
			byFolder[path.Dir(name)] = append(byFolder[path.Dir(name)], name)
		}
	}
	for pkg, checked := range load.module {
		dir := filepath.ToSlash(testcheck.Must(filepath.Rel(load.root, checked.listed.Dir))(t))
		if !linked[pkg] || len(byFolder[dir]) == 0 {
			continue
		}
		var prior, same []*ast.File
		for _, file := range checked.files {
			absolute := load.fset.Position(file.Pos()).Filename
			name := filepath.ToSlash(testcheck.Must(filepath.Rel(load.root, absolute))(t))
			if !before.changed[name] {
				same = append(same, file)
			}
		}
		for _, name := range byFolder[dir] {
			absolute := filepath.Join(load.root, filepath.FromSlash(name))
			file := testcheck.Must(parser.ParseFile(load.fset, absolute, blobs[head+":"+name], parser.SkipObjectResolution|parser.ParseComments))(t)
			if !ast.IsGenerated(file) && file.Name.Name == checked.listed.Name {
				prior = append(prior, file)
			}
		}
		// An imported declaration may have changed in the same edit. Use the
		// available type information for locals and conversions in old bodies.
		_, info, _ := load.check(checked.listed, pkg, append(prior, same...), nil, nil)
		for _, file := range prior {
			ast.Inspect(file, func(node ast.Node) bool {
				var body *ast.BlockStmt
				switch f := node.(type) {
				case *ast.FuncDecl:
					if oneCall(f, info) {
						before.calls[pkg+"."+f.Name.Name] = true
					}
					body = f.Body
				case *ast.FuncLit:
					body = f.Body
				}
				if body != nil {
					if skeleton, values, nodes := bodyShape(body, info); nodes >= repeatLeast {
						before.copies[skeleton+"\x00"+strings.Join(values, "\x00")]++
					}
				}
				return true
			})
		}
	}
	return before
}

func (before previousBodies) newRepeat(group bodyRepeatGroup) bool {
	copies := before.copies[group.skeleton+"\x00"+strings.Join(group.sites[0].values, "\x00")]
	for _, site := range group.sites {
		if before.changed[site.file] {
			copies--
		}
	}
	return copies < 0
}

func (before previousBodies) newForwarder(f localForwarder) bool {
	return before.changed[f.file] && !before.calls[f.pkg+"."+f.name]
}

// repeatFixture is a module of bodies of one skeleton: A and B differ only in their locals' names, C from A in one
// literal and D from A in four, and E is too small to count. F and G call one helper with a closure each, which only
// the closures' signatures would lift over the floor.
func repeatFixture(t *testing.T) string {
	t.Helper()
	const body = "\tvar sum int\n\tfor _, each := range %s {\n\t\tif each > %d && each < %d && each != %d && each != %d {\n\t\t\tsum += each * each\n\t\t}\n\t}\n\treturn sum\n"
	return fixtureModule(t, map[string]string{
		"cmd/tool/main.go": "package main\n\nimport \"overgo/internal/lib\"\n\nfunc main() { println(lib.A(nil), lib.B(nil), lib.C(nil), lib.D(nil), lib.E(nil), lib.F(nil), lib.G(nil)) }\n",
		"internal/lib/lib.go": "package lib\n\n" +
			"func A(values []int) int {\n" + fmt.Sprintf(body, "values", 1, 9, 3, 5) + "}\n\n" +
			"func B(numbers []int) int {\n" + fmt.Sprintf(body, "numbers", 1, 9, 3, 5) + "}\n\n" +
			"func C(values []int) int {\n" + fmt.Sprintf(body, "values", 2, 9, 3, 5) + "}\n\n" +
			"func D(values []int) int {\n" + fmt.Sprintf(body, "values", 2, 8, 4, 6) + "}\n\n" +
			"func E(values []int) int { return len(values) }\n\n" +
			"func F(values []int) bool { return has(values, func(value int) bool { return value*value == 9 }) }\n\n" +
			"func G(values []int) bool { return has(values, func(value int) bool { return value*value == 25 }) }\n\n" +
			"func has(values []int, match func(int) bool) bool {\n\tfor _, value := range values {\n\t\tif match(value) {\n\t\t\treturn true\n\t\t}\n\t}\n\treturn false\n}\n",
	})
}

// TestNewProductionRepeats compares exact production copies across packages
// and one-call bodies outside the inference surface with their prior forms.
func TestNewProductionRepeats(t *testing.T) {
	t.Parallel()
	t.Run("changed bodies", checkBodyChanges)
	repeats, repeatsLinked := linkedPackages(t, repeatFixture(t))
	skeletons := productionBodies(repeats, repeatsLinked)
	groups, repeated := bodyRepeats(skeletons, 0)
	if len(groups) != 1 || !slices.Equal(groups[0][1:], []string{"internal/lib/lib.go:13", "internal/lib/lib.go:3"}) || repeated == 0 {
		t.Fatalf("the fixture's repeats are %q (%d nodes beyond one copy), want A and B alone, which differ in their locals' names", groups, repeated)
	}
	groups, repeated = bodyRepeats(skeletons, parameterLeast)
	if len(groups) != 1 || !slices.Equal(groups[0][1:], []string{"internal/lib/lib.go:13", "internal/lib/lib.go:23", "internal/lib/lib.go:3"}) || repeated == 0 {
		t.Fatalf("the fixture's parameter repeats are %q (%d nodes beyond one copy), want A, B and C, which differ in at most one value, and not D, which differs in four", groups, repeated)
	}
	for _, sites := range skeletons {
		slices.Reverse(sites)
	}
	if reversed, again := bodyRepeats(skeletons, parameterLeast); !reflect.DeepEqual(reversed, groups) || again != repeated {
		t.Fatalf("the fixture's parameter repeats read in reverse are %q (%d nodes), want %q (%d nodes), since C, read first, would take D", reversed, again, groups, repeated)
	}
	load, linked := linkedPackages(t, checkoutRoot)
	inside := surfaceDirectories(t)
	before := beforeEdit(t, load, linked)
	exact, count := bodyRepeatGroups(productionBodies(load, linked), 0)
	t.Logf("%sproduction_repeat=%d", testevidence.ShapeCountPrefix, count)
	for _, group := range exact {
		if before.newRepeat(group) {
			t.Errorf("added production code repeats %d nodes exactly at %s; fold the copies into one body", group.nodes, strings.Join(group.at, " "))
		}
	}
	t.Run("local forwarders", func(t *testing.T) {
		fixture := fixtureModule(t, map[string]string{
			"cmd/tool/main.go": "package main\n\nimport \"overgo/internal/lib\"\n\nfunc main() { println(lib.Run(), lib.Shared(1)) }\n",
			"internal/lib/lib.go": "package lib\n\nimport (\n\t\"slices\"\n\t\"strconv\"\n)\n\n" +
				"func Run() int { apply(each); return len(twice(1)+both(2)+many(1)+many(2)+many(3)+many(4)+Shared(5)) + literal(6) }\n\n" +
				"func twice(value int) string { return strconv.Itoa(value * 2) }\n\n" +
				"func both(value int) string { return strconv.Quote(strconv.Itoa(value)) }\n\n" +
				"func literal(value int) int { return slices.IndexFunc([]int{value}, func(int) bool { return true }) }\n\n" +
				"func many(value int) string { return strconv.Itoa(value) }\n\n" +
				"func each(value int) int { return len(strconv.Itoa(value)) }\n\n" +
				"func apply(step func(int) int) { step(1) }\n\n" +
				"func Shared(value int) string { return strconv.Itoa(value) }\n",
		})
		forwarders, forwardersLinked := linkedPackages(t, fixture)
		found, total := localForwarders(forwarders, forwardersLinked, func(string) bool { return false })
		if len(found) != 2 || !strings.Contains(found[0].summary, " twice ") || !strings.Contains(found[1].summary, " apply ") || total == 0 {
			t.Fatalf("the fixture's forwarders are %v (%d nodes), want twice and apply alone", found, total)
		}
		found, total = localForwarders(load, linked, func(directory string) bool { return inside[directory] })
		t.Logf("%slocal_forwarders=%d", testevidence.ShapeCountPrefix, total)
		for _, forwarder := range found {
			if before.newForwarder(forwarder) {
				t.Errorf("added production code declares local forwarder %s; inline the call", forwarder.summary)
			}
		}
	})
	tests := testBodies(t, load)
	for _, values := range []int{0, parameterLeast} {
		groups, _ := bodyRepeats(tests, values)
		for _, group := range groups {
			if len(group)-1 > testRepeatMost {
				t.Errorf("%s nodes x%d: %s; fold these test bodies into one body its cases share", group[0], len(group)-1, strings.Join(group[1:], " "))
			}
		}
	}
}
