//go:build wholetree

// The lane-switch rule reads every Go file under cmd/ and internal/, so go test would count the tree among this
// package's inputs: built apart, it runs in the landing's invariants stage.

package landing

import (
	"bytes"
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// switchSource is one Go file of the tree the lane-switch rule reads: its directory, slash and relative to the root,
// its name, its source, and its syntax once a name the rule follows is found in it.
type switchSource struct {
	directory, name string
	source          []byte
	parsed          *ast.File
}

// switchReferences are the names a source reads a lane's switch by, each to the switch it reads: a constant holding the
// switch's name and a function that reads the switch, itself or through another, each written bare in its own
// directory (directory + " " + name) and qualified by its package (package + "." + name) elsewhere.
type switchReferences struct {
	constants, readers map[string]string
}

// referenced is the switch named by expression, a constant or a function of references, or "" for none.
func (r switchReferences) referenced(names map[string]string, directory string, expression ast.Expr) string {
	switch named := expression.(type) {
	case *ast.Ident:
		return names[directory+" "+named.Name]
	case *ast.SelectorExpr:
		if owner, isOwner := named.X.(*ast.Ident); isOwner {
			return names[owner.Name+"."+named.Sel.Name]
		}
	}
	return ""
}

// reads is the switch that node, in directory, reads by the environment (os.Getenv, os.LookupEnv) or through a function
// that reads one, of the switches keys, or "" for none.
func (r switchReferences) reads(switches map[string]lane, directory string, node ast.Node) string {
	read := ""
	ast.Inspect(node, func(node ast.Node) bool {
		call, isCall := node.(*ast.CallExpr)
		if read != "" || !isCall {
			return read == ""
		}
		if read = r.referenced(r.readers, directory, call.Fun); read != "" {
			return false
		}
		selector, isSelector := call.Fun.(*ast.SelectorExpr)
		if !isSelector || len(call.Args) == 0 {
			return true
		}
		if owner, isOwner := selector.X.(*ast.Ident); !isOwner || owner.Name != "os" || selector.Sel.Name != "Getenv" && selector.Sel.Name != "LookupEnv" {
			return true
		}
		if literal, isLiteral := call.Args[0].(*ast.BasicLit); isLiteral {
			value, _ := strconv.Unquote(literal.Value)
			if _, isSwitch := switches[value]; isSwitch {
				read = value
			}
			return read == ""
		}
		read = r.referenced(r.constants, directory, call.Args[0])
		return read == ""
	})
	return read
}

// TestATestALaneSwitchesOnIsNamedAndPlacedForItsLane holds every test that reads a lane's own switch, an environment
// setting that a lane with a test prefix sets and no lane without one does, itself or through a function that reads it,
// to that lane's tests: its name begins with the lane's prefix and its package is one the lane runs. The lanes table
// says each lane's switch, prefix and packages. TestTheWorkbenchOffersTheUltraPresets read the browser lane's switch
// through requireWebUILane without the lane's prefix, so it skipped wherever it ran and its lane never selected it: no
// run of it was recorded in the three weeks after it landed (SQA-741).
func TestATestALaneSwitchesOnIsNamedAndPlacedForItsLane(t *testing.T) {
	t.Parallel()
	repo := testcheck.RepoRoot(t)
	shared := map[string]bool{}
	for _, candidate := range hostLanes() {
		for _, entry := range candidate.environment {
			key, _, _ := strings.Cut(entry, "=")
			shared[key] = shared[key] || candidate.testPrefix == ""
		}
	}
	switches := map[string]lane{}
	for _, candidate := range hostLanes() {
		if candidate.testPrefix == "" {
			continue
		}
		if candidate.find != nil {
			candidate.packages = testcheck.Must(candidate.find(repo))(t)
		}
		for _, entry := range candidate.environment {
			if key, _, _ := strings.Cut(entry, "="); !shared[key] {
				switches[key] = candidate
			}
		}
	}
	if len(switches) == 0 {
		t.Fatal("no lane with a test prefix sets a switch of its own; the rule holds nothing")
	}

	var sources []*switchSource
	for _, top := range []string{"internal", "cmd"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(repo, top), func(name string, entry fs.DirEntry, err error) error {
			// go builds no package under testdata, or a directory named with a leading dot or underscore.
			if err == nil && entry.IsDir() && (entry.Name() == "testdata" || strings.HasPrefix(entry.Name(), ".") || strings.HasPrefix(entry.Name(), "_")) {
				return fs.SkipDir
			}
			if err != nil || entry.IsDir() || !strings.HasSuffix(name, ".go") {
				return err
			}
			directory := filepath.ToSlash(testcheck.Must(filepath.Rel(repo, filepath.Dir(name)))(t))
			sources = append(sources, &switchSource{directory: directory, name: name, source: testcheck.Must(os.ReadFile(name))(t)})
			return nil
		}))
	}

	// What reads a switch is found from the switches' names outward, until a pass over the tree finds nothing more: a
	// file is parsed once a name the rule follows is in it.
	references := switchReferences{constants: map[string]string{}, readers: map[string]string{}}
	followed := slices.Collect(func(yield func(string) bool) {
		for key := range switches {
			if !yield(key) {
				return
			}
		}
	})
	type gated struct{ at, test, key string }
	var tests []gated
	for grown := true; grown; {
		grown = false
		learn := func(names map[string]string, file *switchSource, name, key string) {
			bare := file.directory + " " + name
			if key == "" || names[bare] != "" {
				return
			}
			names[bare], names[file.parsed.Name.Name+"."+name], grown = key, key, true
			followed = append(followed, name)
			if strings.HasSuffix(file.name, "_test.go") && strings.HasPrefix(name, "Test") {
				tests = append(tests, gated{testcheck.Must(filepath.Rel(repo, file.name))(t), name, key})
			}
		}
		for _, file := range sources {
			if file.parsed == nil && !slices.ContainsFunc(followed, func(name string) bool { return bytes.Contains(file.source, []byte(name)) }) {
				continue
			}
			if file.parsed == nil {
				file.parsed = testcheck.Must(parser.ParseFile(token.NewFileSet(), file.name, file.source, parser.SkipObjectResolution))(t)
			}
			for _, declaration := range file.parsed.Decls {
				switch declared := declaration.(type) {
				case *ast.GenDecl:
					if declared.Tok != token.CONST {
						continue
					}
					for _, spec := range declared.Specs {
						values := spec.(*ast.ValueSpec)
						for index, name := range values.Names {
							if index >= len(values.Values) {
								continue
							}
							if literal, isLiteral := values.Values[index].(*ast.BasicLit); isLiteral {
								value, _ := strconv.Unquote(literal.Value)
								if _, isSwitch := switches[value]; isSwitch {
									learn(references.constants, file, name.Name, value)
								}
							}
						}
					}
				case *ast.FuncDecl:
					if declared.Recv == nil && declared.Body != nil {
						learn(references.readers, file, declared.Name.Name, references.reads(switches, file.directory, declared.Body))
					}
				}
			}
		}
	}
	for _, test := range tests {
		owner := switches[test.key]
		if !strings.HasPrefix(test.test, owner.testPrefix) || !slices.Contains(owner.packages, "./"+filepath.ToSlash(filepath.Dir(test.at))) {
			t.Errorf("%s: %s reads %s, the %s lane's switch, which runs the tests named %s* of %v alone: name it so, in one of them, or it skips wherever it runs",
				test.at, test.test, test.key, owner.name, owner.testPrefix, owner.packages)
		}
	}
	if len(tests) == 0 {
		t.Fatal("no test reads a lane's switch; the rule reads none")
	}
}
