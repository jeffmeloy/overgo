package repoanalysis

import (
	"go/ast"
	"go/build/constraint"
	"go/parser"
	"go/token"
	"path"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// realDataTags are the build tags of the binaries that may open the live data root (dataroot.RealDataTests,
// runrecord.CycleTags): a test built without them is refused the live root when it runs (dataroot's testReach), so
// only a file built with them alone can load real weights. platformTags hold for every binary on the one platform the
// checkout builds for, so a file constrained by them alone is no real-data file.
var (
	realDataTags = []string{"modeltest", "integration"}
	platformTags = []string{"linux", "amd64", "unix", "cgo", "gc"}
)

// buildConstraint is the file's //go:build expression, nil where it has none.
func buildConstraint(file *ast.File) constraint.Expr {
	for _, group := range file.Comments {
		if group.Pos() >= file.Package {
			break
		}
		for _, comment := range group.List {
			if constraint.IsGoBuild(comment.Text) {
				expression, err := constraint.Parse(comment.Text)
				if err != nil {
					return nil
				}
				return expression
			}
		}
	}
	return nil
}

// realDataFile says a build constraint admits its file to a binary built with the real-data tags and to none without
// them; integrationFile says it admits the file to the integration lane's binary and to none without its tag.
func realDataFile(expression constraint.Expr) bool {
	return admitsOnlyWith(expression, realDataTags...)
}

func integrationFile(expression constraint.Expr) bool {
	return admitsOnlyWith(expression, "integration")
}

// admitsOnlyWith says expression holds on the platform with tags set and not without them.
func admitsOnlyWith(expression constraint.Expr, tags ...string) bool {
	if expression == nil {
		return false
	}
	with := expression.Eval(func(tag string) bool { return slices.Contains(tags, tag) || slices.Contains(platformTags, tag) })
	return with && !expression.Eval(func(tag string) bool { return slices.Contains(platformTags, tag) })
}

// A test's reasons to load real weights, each recognized by what its reach does:
//   - reference: it reads a recorded reference: the data root's references (upstream and ComfyUI captures), a
//     repository fixture or testdata file, or an exact pin, accepted output or parity record (mediatest)
//   - device: it runs on the card (cudatest, a device ordinal, the device's own counters)
//   - integration: it is built for the integration lane alone, or starts the program it tests (a process or an HTTP
//     server)
const (
	reasonReference   = "reference"
	reasonDevice      = "device"
	reasonIntegration = "integration"
)

// weightLoaders are the calls that open a registered model's own files (modeltest) or stage a live model into a
// test's root (overgodbtest.StageModel); referenceReaders are the calls that read a recorded reference; programStarters
// are the packages whose calls start the program a test drives.
var (
	weightLoaders    = []string{"modeltest.Directory", "modeltest.GGUF", "overgodbtest.StageModel"}
	referenceReaders = []string{"mediatest.HoldExactPin", "mediatest.AcceptedOutput", "mediatest.Parity", "testcheck.FixturePath"}
	programStarters  = []string{"processcontrol", "exec", "httptest"}
)

// testFunction is what one function of a package's test files does directly: the names it calls, the weight loads it
// makes by the line each is on, whether it resolves the live data root and reads a models or checkpoints root, the
// reasons it shows, and the lines it spans.
type testFunction struct {
	file        string
	calls       []string
	loads       map[int]string
	resolveLine int
	modelRoots  bool
	reasons     []string
	start, end  int
}

// realWeightTest is one test whose reach loads real weights: where it is declared, whether only the real-data tags
// build it, the loads its reach makes, the reasons its reach shows, and the lines of its declaration and of each load
// its reach makes.
type realWeightTest struct {
	Package, File, Name string
	RealData            bool
	Loads, Reasons      []string
	touched             []lineSite
}

// inspectTestFunction records what one function body does directly.
func inspectTestFunction(fset *token.FileSet, file string, body *ast.BlockStmt) *testFunction {
	facts := &testFunction{file: file, loads: map[int]string{}}
	reason := func(name string) {
		if !slices.Contains(facts.reasons, name) {
			facts.reasons = append(facts.reasons, name)
		}
	}
	ast.Inspect(body, func(node ast.Node) bool {
		switch node := node.(type) {
		case *ast.CallExpr:
			switch callee := node.Fun.(type) {
			case *ast.Ident:
				facts.calls = append(facts.calls, callee.Name)
			case *ast.SelectorExpr:
				facts.calls = append(facts.calls, callee.Sel.Name)
				qualified := callee.Sel.Name
				if owner, isIdent := callee.X.(*ast.Ident); isIdent {
					qualified = owner.Name + "." + callee.Sel.Name
					switch {
					case owner.Name == "cudatest":
						reason(reasonDevice)
					case slices.Contains(programStarters, owner.Name):
						reason(reasonIntegration)
					}
				}
				switch {
				case slices.Contains(weightLoaders, qualified):
					facts.loads[fset.Position(node.Pos()).Line] = qualified
				case qualified == "dataroot.Resolve":
					facts.resolveLine = fset.Position(node.Pos()).Line
				case callee.Sel.Name == "References", slices.Contains(referenceReaders, qualified):
					reason(reasonReference)
				case callee.Sel.Name == "ResolveModelPath":
					facts.modelRoots = true
				}
			}
		case *ast.BasicLit:
			if node.Kind == token.STRING && (strings.Contains(node.Value, "testdata") || strings.HasPrefix(node.Value, `"fixtures/`)) {
				reason(reasonReference)
			}
		case *ast.SelectorExpr:
			switch {
			case node.Sel.Name == "Models", node.Sel.Name == "Checkpoints":
				facts.modelRoots = true
			case strings.HasPrefix(node.Sel.Name, "Device"):
				reason(reasonDevice)
			}
		case *ast.KeyValueExpr:
			if key, isIdent := node.Key.(*ast.Ident); isIdent && strings.HasPrefix(key.Name, "Device") {
				reason(reasonDevice)
			}
		}
		return true
	})
	return facts
}

// realWeightCensus is every test of the snapshot whose reach within its package's test files loads real weights: it
// calls a weight loader, or resolves the live data root and reads its models or checkpoints root. A test's reach is
// the functions of its package's test files it calls, by name, and theirs in turn.
func realWeightCensus(snapshot gosyntax.Snapshot) ([]realWeightTest, error) {
	byPackage := map[string]map[string][]*testFunction{}
	var tests []realWeightTest
	for _, file := range snapshot.Files {
		if !strings.HasSuffix(file.Path, "_test.go") {
			continue
		}
		fset := token.NewFileSet()
		syntax, err := parser.ParseFile(fset, file.Path, file.Data, parser.ParseComments|parser.SkipObjectResolution)
		if err != nil {
			return nil, err
		}
		directory, expression := path.Dir(file.Path), buildConstraint(syntax)
		if byPackage[directory] == nil {
			byPackage[directory] = map[string][]*testFunction{}
		}
		for _, declaration := range syntax.Decls {
			function, isFunction := declaration.(*ast.FuncDecl)
			if !isFunction || function.Body == nil {
				continue
			}
			facts := inspectTestFunction(fset, file.Path, function.Body)
			facts.start, facts.end = fset.Position(function.Pos()).Line, fset.Position(function.End()).Line
			if integrationFile(expression) {
				facts.reasons = append(facts.reasons, reasonIntegration)
			}
			name := function.Name.Name
			byPackage[directory][name] = append(byPackage[directory][name], facts)
			if function.Recv == nil && strings.HasPrefix(name, "Test") && name != "TestMain" {
				tests = append(tests, realWeightTest{Package: directory, File: file.Path, Name: name, RealData: realDataFile(expression)})
			}
		}
	}
	var census []realWeightTest
	for _, test := range tests {
		functions := byPackage[test.Package]
		seen := map[string]bool{test.Name: true}
		queue := []string{test.Name}
		var resolves []lineSite
		modelRoots := false
		for ; len(queue) > 0; queue = queue[1:] {
			for _, facts := range functions[queue[0]] {
				for line, load := range facts.loads {
					test.Loads = append(test.Loads, load)
					test.touched = append(test.touched, lineSite{file: facts.file, line: line})
				}
				if facts.resolveLine != 0 {
					resolves = append(resolves, lineSite{file: facts.file, line: facts.resolveLine})
				}
				modelRoots = modelRoots || facts.modelRoots
				test.Reasons = append(test.Reasons, facts.reasons...)
				for _, callee := range facts.calls {
					if _, isDeclared := functions[callee]; isDeclared && !seen[callee] {
						seen[callee] = true
						queue = append(queue, callee)
					}
				}
				if queue[0] == test.Name && facts.file == test.File {
					for line := facts.start; line <= facts.end; line++ {
						test.touched = append(test.touched, lineSite{file: facts.file, line: line})
					}
				}
			}
		}
		if len(resolves) > 0 && modelRoots {
			test.Loads = append(test.Loads, "dataroot.Resolve with a models or checkpoints root")
			test.touched = append(test.touched, resolves...)
		}
		if len(test.Loads) == 0 {
			continue
		}
		slices.Sort(test.Loads)
		slices.Sort(test.Reasons)
		test.Loads, test.Reasons = slices.Compact(test.Loads), slices.Compact(test.Reasons)
		census = append(census, test)
	}
	return census, nil
}

// unreasonedLoads are the census's tests that only the real-data tags build and that load real weights with no
// reason their reach shows.
func unreasonedLoads(census []realWeightTest) []realWeightTest {
	var refused []realWeightTest
	for _, test := range census {
		if test.RealData && len(test.Reasons) == 0 {
			refused = append(refused, test)
		}
	}
	return refused
}

// TestOnlyANumericCheckLoadsRealWeights holds a test that loads real weights to a reason its reach shows: a numeric
// check against a recorded reference (an upstream or ComfyUI capture, a repository fixture, an exact pin or parity
// record), the card, or the integration lane's programs. A test without one is plumbing a tiny fixture holds at a
// fraction of the card's time (synthetic-plumbing). A load is recognized by what the test opens (the model openers, or
// the live data root's models or checkpoints), in a file only the real-data tags build, since the live root refuses
// every other test binary. The tree's census is the inventory: a change may neither add such a load nor touch a test
// that makes one and leave it without a reason; the census's other refusals, which no change has touched, are logged
// as owed, each to be replaced or deleted by its package's row.
func TestOnlyANumericCheckLoadsRealWeights(t *testing.T) {
	t.Parallel()
	census := testcheck.Must(realWeightCensus(gosyntax.Snapshot{Files: plantedRealWeightFiles()}))(t)
	got := map[string][]string{}
	for _, test := range census {
		got[test.Name] = test.Reasons
	}
	want := map[string][]string{
		"TestPlumbing":        nil,
		"TestParity":          {reasonReference},
		"TestOnTheCard":       {reasonDevice},
		"TestThroughAHelper":  nil,
		"TestTheCommand":      {reasonIntegration},
		"TestResolvedModels":  {reasonReference},
		"TestIntegrationFile": {reasonIntegration},
		"TestUntagged":        nil,
	}
	for name, reasons := range want {
		if found, inCensus := got[name]; !inCensus || !slices.Equal(found, reasons) {
			t.Errorf("planted %s: in the census %t with reasons %v; want %v", name, inCensus, found, reasons)
		}
	}
	if _, inCensus := got["TestNoLoad"]; inCensus {
		t.Error("planted TestNoLoad is in the census; it opens no weights")
	}
	refused := testcheck.Map(unreasonedLoads(census), func(test realWeightTest) string { return test.Name })
	if slices.Sort(refused); !slices.Equal(refused, []string{"TestPlumbing", "TestThroughAHelper"}) {
		t.Errorf("planted refusals %v; want TestPlumbing and TestThroughAHelper (TestUntagged cannot open the live root)", refused)
	}

	live := testcheck.Must(realWeightCensus(testcheck.Must(liveTree())(t)))(t)
	added := readAddedLines(t, checkoutRoot)
	owed := 0
	for _, test := range unreasonedLoads(live) {
		if slices.ContainsFunc(test.touched, func(site lineSite) bool { return added.has(site.file, site.line) }) {
			t.Errorf("%s (%s) loads real weights (%s) and reaches no recorded reference, card or integration program: check it against a recorded reference, or hold its plumbing on a tiny fixture", test.Name, test.File, strings.Join(test.Loads, ", "))
			continue
		}
		owed++
		t.Logf("owed: %s %s loads %s with no reason", test.Package, test.Name, strings.Join(test.Loads, ", "))
	}
	t.Logf("%d tests load real weights; %d of them show no reason and are untouched by this change", len(live), owed)
}

// plantedRealWeightFiles are test files the census's recognition is held to.
func plantedRealWeightFiles() []gosyntax.File {
	files := map[string]string{
		"internal/planted/plumbing_model_test.go": `//go:build modeltest

package planted

func TestPlumbing(t *testing.T)       { open(modeltest.GGUF(t, "qwen2")) }
func TestParity(t *testing.T)         { open(modeltest.Directory(t, "m")); compare(testcheck.FixturePath(t, "fixtures/m.json")) }
func TestOnTheCard(t *testing.T)      { open(modeltest.GGUF(t, "qwen2"), OpenOptions{DeviceOrdinal: 0}) }
func TestThroughAHelper(t *testing.T) { load(t) }
func load(t *testing.T)               { overgodbtest.StageModel(t, roots, "m") }
func TestTheCommand(t *testing.T)     { load(t); processcontrol.CombinedOutput(ctx, command) }
func TestResolvedModels(t *testing.T) {
	roots, _ := dataroot.Resolve()
	open(roots.Models, roots.References())
}
func TestNoLoad(t *testing.T) { roots, _ := dataroot.Resolve(); read(roots.Datasets) }
`,
		"internal/planted/lane_test.go": `//go:build integration

package planted

func TestIntegrationFile(t *testing.T) { open(modeltest.GGUF(t, "qwen2")) }
`,
		"internal/planted/untagged_test.go": `package planted

func TestUntagged(t *testing.T) { open(modeltest.GGUF(t, "qwen2")) }
`,
	}
	var planted []gosyntax.File
	for name, source := range files {
		planted = append(planted, gosyntax.File{Path: name, Test: true, Data: []byte(source)})
	}
	return planted
}
