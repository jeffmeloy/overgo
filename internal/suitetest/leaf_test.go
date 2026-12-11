package suitetest

import (
	"go/build/constraint"
	"go/parser"
	"go/token"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestSuitetestImportsNoLayerAboveIt holds suitetest to the module's leaves (SQA-765): every held suite's TestMain
// imports it, so each package of the module it reaches joins each held suite's test closure, and go test runs the
// suite again after an edit to any of them. It had read test logs through testevidence, which reached 51 of the
// module's packages, run records, stores, tensors and models among them: processcontrol's suite, of four packages of
// its own, missed its kept pass on every edit to one, and overgodb's could not end through suitetest at all, since run
// records import overgodb. Each package suitetest reaches, under any build (buildImports), imports none of the module's
// but envsetting, through which every package reads its settings, and envsetting none. It reads the folders of the
// packages it reaches, each of which suitetest's build holds already.
func TestSuitetestImportsNoLayerAboveIt(t *testing.T) {
	t.Parallel()
	directory := testcheck.Must(os.Getwd())(t)
	root := directory
	for _, err := os.Stat(filepath.Join(root, "go.mod")); err != nil; _, err = os.Stat(filepath.Join(root, "go.mod")) {
		if filepath.Dir(root) == root {
			t.Fatalf("no module holds %s: %v", directory, err)
		}
		root = filepath.Dir(root)
	}
	module := ""
	for line := range strings.Lines(string(testcheck.Must(os.ReadFile(filepath.Join(root, "go.mod")))(t))) {
		if named, found := strings.CutPrefix(strings.TrimSpace(line), "module "); found {
			module = strings.Trim(strings.TrimSpace(named), `"`)
		}
	}
	if module == "" {
		t.Fatalf("%s names no module", filepath.Join(root, "go.mod"))
	}
	self := path.Join(module, filepath.ToSlash(testcheck.Must(filepath.Rel(root, directory))(t)))
	settings := path.Join(module, "internal", "envsetting")
	imports := map[string][]string{}
	for pending := []string{self}; len(pending) > 0; {
		next := pending[0]
		pending = pending[1:]
		if _, read := imports[next]; read {
			continue
		}
		imports[next] = slices.DeleteFunc(buildImports(t, filepath.Join(root, filepath.FromSlash(strings.TrimPrefix(next, module+"/")))), func(imported string) bool {
			return imported != module && !strings.HasPrefix(imported, module+"/")
		})
		pending = append(pending, imports[next]...)
	}
	for _, reached := range slices.Sorted(maps.Keys(imports)) {
		above := slices.DeleteFunc(slices.Clone(imports[reached]), func(imported string) bool { return reached != settings && imported == settings })
		if reached != self && len(above) > 0 {
			t.Errorf("%s, which suitetest reaches, imports %s of the module: every held suite's tests would be built on them", reached, strings.Join(above, ", "))
		}
	}
	t.Logf("suitetest reaches %d of the module's packages besides itself", len(imports)-1)
}

// buildImports are the imports of the package in directory under any build: those of each of its files other than its
// tests whose build constraint some set of tags satisfies, ignore always unset, as no build takes a file it marks.
func buildImports(t *testing.T, directory string) []string {
	t.Helper()
	var imports []string
	for _, entry := range testcheck.Must(os.ReadDir(directory))(t) {
		name := entry.Name()
		if entry.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		parsed := testcheck.Must(parser.ParseFile(token.NewFileSet(), filepath.Join(directory, name), nil, parser.ImportsOnly|parser.ParseComments))(t)
		built := true
		for _, group := range parsed.Comments {
			for _, comment := range group.List {
				if comment.Pos() < parsed.Package && constraint.IsGoBuild(comment.Text) {
					expression := testcheck.Must(constraint.Parse(comment.Text))(t)
					built = satisfiable(expression, map[string]bool{})
				}
			}
		}
		for _, spec := range parsed.Imports {
			if built {
				imports = append(imports, testcheck.Must(strconv.Unquote(spec.Path.Value))(t))
			}
		}
	}
	slices.Sort(imports)
	return slices.Compact(imports)
}

// satisfiable says some setting of the tags expression names, beyond those set already, makes it true, ignore unset.
func satisfiable(expression constraint.Expr, set map[string]bool) bool {
	unset := ""
	holds := expression.Eval(func(tag string) bool {
		if _, decided := set[tag]; !decided && tag != "ignore" && unset == "" {
			unset = tag
		}
		return set[tag]
	})
	if holds || unset == "" {
		return holds
	}
	for _, value := range []bool{true, false} {
		next := map[string]bool{unset: value}
		maps.Copy(next, set)
		if satisfiable(expression, next) {
			return true
		}
	}
	return false
}
