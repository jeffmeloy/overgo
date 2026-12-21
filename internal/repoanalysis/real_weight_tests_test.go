package repoanalysis

import (
	"fmt"
	"go/ast"
	"go/build/constraint"
	"go/token"
	"go/types"
	"path"
	"slices"
	"strings"
	"testing"

	"overgo/internal/gitauthority"
	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// realDataTags are the build tags of the binaries that may open the live data root (dataroot.RealDataTests,
// verifycmd.CycleTags): a test built without them is refused the live root when it runs (dataroot's testReach), so
// only a file built with them alone can load real weights. platformTags hold for every binary on the one platform the
// checkout builds for, so a file constrained by them alone is no real-data file.
var (
	realDataTags = []string{"modeltest", "integration"}
	platformTags = []string{"linux", "amd64", "unix", "cgo", "gc"}
)

// buildConstraint is the file's //go:build expression, nil where it has none, or why its line cannot be read.
func buildConstraint(file *ast.File) (constraint.Expr, error) {
	for _, group := range file.Comments {
		if group.Pos() >= file.Package {
			break
		}
		for _, comment := range group.List {
			if constraint.IsGoBuild(comment.Text) {
				return constraint.Parse(comment.Text)
			}
		}
	}
	return nil, nil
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
//   - device: it runs on the card (cudatest, a device ordinal, the device's own counters: a reading or field named for
//     the device, a device worker's accounting reads (MemoryStats, ExecutionStats), the copies to the device they count)
//   - integration: it is built for the integration lane alone, or starts the program it tests (a process or an HTTP
//     server)
const (
	reasonReference   = "reference"
	reasonDevice      = "device"
	reasonIntegration = "integration"
)

// weightLoaders are the calls that find a model's own files by name (modeltest, testutil.ModelArtifactDir) or stage a
// live model into a test's root (overgodbtest.StageModel); referenceReaders are the calls that read a recorded
// reference; programStarters are the packages whose calls start the program a test drives. testutil.ModelArtifactDir
// had found a model by name unseen (store-pins/no-live-path).
var (
	weightLoaders    = []string{"modeltest.Directory", "modeltest.GGUF", "testutil.ModelArtifactDir", "overgodbtest.StageModel"}
	referenceReaders = []string{"mediatest.HoldExactPin", "mediatest.AcceptedOutput", "mediatest.Parity", "testcheck.FixturePath"}
	programStarters  = []string{"processcontrol", "exec", "httptest"}
)

// testFunction records direct calls and the model inputs and checks they reach.
type testFunction struct {
	calls, loads, roots, reasons []string
	resolves                     bool
}

// realWeightTest records a test's model loads and the checks that require them.
type realWeightTest struct {
	Package, File, Name string
	RealData            bool
	Loads, Reasons      []string
}

func inspectTestFunction(body *ast.BlockStmt) *testFunction {
	facts := &testFunction{}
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
					facts.loads = append(facts.loads, types.ExprString(node))
				case qualified == "dataroot.Resolve":
					facts.resolves = true
				case callee.Sel.Name == "References", slices.Contains(referenceReaders, qualified):
					reason(reasonReference)
				case callee.Sel.Name == "ResolveModelPath":
					facts.roots = append(facts.roots, types.ExprString(node))
				case qualified == "filepath.Join" && len(node.Args) != 0:
					if root, ok := node.Args[0].(*ast.SelectorExpr); ok && (root.Sel.Name == "Models" || root.Sel.Name == "Checkpoints") {
						facts.roots = append(facts.roots, types.ExprString(node))
					}
				}
			}
		case *ast.BasicLit:
			if node.Kind == token.STRING && (strings.Contains(node.Value, "testdata") || strings.HasPrefix(node.Value, `"fixtures/`)) {
				reason(reasonReference)
			}
		case *ast.SelectorExpr:
			switch {
			case node.Sel.Name == "Models", node.Sel.Name == "Checkpoints":
				facts.roots = append(facts.roots, node.Sel.Name)
			case deviceCounter(node.Sel.Name):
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

// deviceCounter says a selected name reads the device's own counters: a reading or field named for the device, a device
// worker's accounting reads, or the copies to the device they count. A test that reads them ran on the card, as one
// that names a device ordinal did.
func deviceCounter(name string) bool {
	return strings.HasPrefix(name, "Device") || strings.HasPrefix(name, "HostToDevice") || name == "MemoryStats" || name == "ExecutionStats"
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
		syntax, err := file.Syntax()
		if err != nil {
			return nil, err
		}
		expression, err := buildConstraint(syntax)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", file.Path, err)
		}
		directory := path.Dir(file.Path)
		if byPackage[directory] == nil {
			byPackage[directory] = map[string][]*testFunction{}
		}
		for _, declaration := range syntax.Decls {
			function, isFunction := declaration.(*ast.FuncDecl)
			if !isFunction || function.Body == nil {
				continue
			}
			facts := inspectTestFunction(function.Body)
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
		var roots []string
		resolves := false
		for ; len(queue) > 0; queue = queue[1:] {
			for _, facts := range functions[queue[0]] {
				test.Loads = append(test.Loads, facts.loads...)
				roots = append(roots, facts.roots...)
				resolves = resolves || facts.resolves
				test.Reasons = append(test.Reasons, facts.reasons...)
				for _, callee := range facts.calls {
					if _, isDeclared := functions[callee]; isDeclared && !seen[callee] {
						seen[callee] = true
						queue = append(queue, callee)
					}
				}
			}
		}
		if resolves {
			test.Loads = append(test.Loads, roots...)
		}
		if len(test.Loads) == 0 {
			continue
		}
		slices.Sort(test.Loads)
		slices.Sort(test.Reasons)
		test.Reasons = slices.Compact(test.Reasons)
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

// TestOnlyANumericCheckLoadsRealWeights refuses new real-weight loads and
// tests that lose their last reason to use them. Editing an existing test to
// reuse its inputs does not introduce a load.
func TestOnlyANumericCheckLoadsRealWeights(t *testing.T) {
	t.Parallel()
	census := testcheck.Must(realWeightCensus(fixtureSnapshot(t, plantedRealWeightFiles())))(t)
	got := map[string][]string{}
	for _, test := range census {
		got[test.Name] = test.Reasons
	}
	want := map[string][]string{
		"TestPlumbing":        nil,
		"TestParity":          {reasonReference},
		"TestOnTheCard":       {reasonDevice},
		"TestTheCardsLedger":  {reasonDevice},
		"TestTheCardsCounts":  {reasonDevice},
		"TestTheCardsUploads": {reasonDevice},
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

	for _, test := range newUnjustifiedLoads(t, checkoutRoot, testcheck.Must(liveTree())(t)) {
		t.Errorf("%s (%s) loads real weights (%s) and reaches no recorded reference, card or integration program: check it against a recorded reference, or hold its plumbing on a tiny fixture", test.Name, test.File, strings.Join(test.Loads, ", "))
	}
}

// newUnjustifiedLoads compares only packages with changed tests. Restore
// their changed files from HEAD together, including deleted helpers. Match
// each existing call once so a second identical load needs a reason too.
func newUnjustifiedLoads(t *testing.T, root string, tree gosyntax.Snapshot) []realWeightTest {
	t.Helper()
	head, changed, err := gitauthority.ChangedFiles(t.Context(), root)
	testcheck.NoError(t, err)
	packages := map[string]bool{}
	var objects []string
	for _, name := range changed {
		if strings.HasSuffix(name, "_test.go") {
			packages[path.Dir(name)] = true
			objects = append(objects, head+":"+name)
		}
	}
	if len(objects) == 0 {
		return nil
	}
	var current gosyntax.Snapshot
	for _, file := range tree.Files {
		if file.Test && packages[path.Dir(file.Path)] {
			current.Files = append(current.Files, file)
		}
	}
	original := testcheck.Must(gitauthority.Objects(t.Context(), root, objects))(t)
	restore := map[string][]byte{}
	for _, object := range objects {
		restore[strings.TrimPrefix(object, head+":")] = original[object]
	}
	base := testcheck.Must(current.Overlay(restore))(t)
	previous := map[string]map[string]int{}
	for _, test := range unreasonedLoads(testcheck.Must(realWeightCensus(base))(t)) {
		counts := map[string]int{}
		for _, load := range test.Loads {
			counts[load]++
		}
		previous[test.Package+"."+test.Name] = counts
	}
	var refused []realWeightTest
	for _, test := range unreasonedLoads(testcheck.Must(realWeightCensus(current))(t)) {
		counts := previous[test.Package+"."+test.Name]
		for _, load := range test.Loads {
			if counts[load] == 0 {
				refused = append(refused, test)
				break
			}
			counts[load]--
		}
	}
	return refused
}

// TestARequalifiedNameLeavesARealWeightTestUntouched distinguishes edits to
// setup from a new load, a changed model or loss of the reference check.
func TestARequalifiedNameLeavesARealWeightTestUntouched(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	git := fixtureGit(t, repo)
	write := func(body string) {
		testcheck.WriteTextFile(t, repo, "internal/p/load_model_test.go", "//go:build modeltest\n\npackage p\n"+body)
	}
	write(`
func TestMoves(t *testing.T) { open(modeltest.GGUF(t, "a"), old.Options{}) }
func TestReuse(t *testing.T) { identify(modeltest.Directory(t, "m"), nil) }
func TestEdits(t *testing.T) { open(modeltest.GGUF(t, "a")) }
func TestTwice(t *testing.T) { open(modeltest.GGUF(t, "a")) }
func TestLost(t *testing.T) { load(t); compare(testcheck.FixturePath(t, "fixtures/m.json")) }
func load(t *testing.T) { open(modeltest.GGUF(t, "m")) }
`)
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	write(`
func TestMoves(t *testing.T) { open(modeltest.GGUF(t, "a"), moved.Options{}) }
func TestReuse(t *testing.T) { identify(modeltest.Directory(t, "m"), memo.Identify) }
func TestEdits(t *testing.T) { open(modeltest.GGUF(t, "b")) }
func TestTwice(t *testing.T) { open(modeltest.GGUF(t, "a")); open(modeltest.GGUF(t, "a")) }
func TestLost(t *testing.T) { load(t) }
func TestNew(t *testing.T) { load(t) }
func load(t *testing.T) { open(modeltest.GGUF(t, "m")) }
`)
	refused := newUnjustifiedLoads(t, repo, testcheck.Must(gosyntax.DiscoverGo(repo, "internal"))(t))
	names := testcheck.Map(refused, func(test realWeightTest) string { return test.Name })
	slices.Sort(names)
	if !slices.Equal(names, []string{"TestEdits", "TestLost", "TestNew", "TestTwice"}) {
		t.Fatalf("new loads without a reason = %v", names)
	}
}

// plantedRealWeightFiles are test files the census's recognition is held to.
func plantedRealWeightFiles() map[string]string {
	return map[string]string{
		"internal/planted/plumbing_model_test.go": `//go:build modeltest

package planted

func TestPlumbing(t *testing.T)       { open(modeltest.GGUF(t, "qwen2")) }
func TestParity(t *testing.T)         { open(modeltest.Directory(t, "m")); compare(testcheck.FixturePath(t, "fixtures/m.json")) }
func TestOnTheCard(t *testing.T)      { open(modeltest.GGUF(t, "qwen2"), OpenOptions{DeviceOrdinal: 0}) }
func TestTheCardsLedger(t *testing.T) { open(modeltest.GGUF(t, "qwen2")); peak(worker.MemoryStats()) }
func TestTheCardsCounts(t *testing.T) { open(modeltest.GGUF(t, "qwen2")); launches(worker.ExecutionStats()) }
func TestTheCardsUploads(t *testing.T) {
	open(modeltest.Directory(t, "m"))
	copied(testcheck.Must(session.Stats())(t).Execution.HostToDeviceBytes)
}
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
}
