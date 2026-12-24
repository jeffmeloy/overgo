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

	"overgo/internal/gosyntax"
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
			if admitsOnlyWith(expression, "integration") {
				facts.reasons = append(facts.reasons, reasonIntegration)
			}
			name := function.Name.Name
			byPackage[directory][name] = append(byPackage[directory][name], facts)
			if function.Recv == nil && strings.HasPrefix(name, "Test") && name != "TestMain" {
				tests = append(tests, realWeightTest{Package: directory, File: file.Path, Name: name, RealData: admitsOnlyWith(expression, realDataTags...)})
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

// unjustifiedLoads matches each existing load once, so adding a second
// identical call or removing the last reference needs a new justification.
// A load whose own test no longer claims it passes to another test of its
// package, one for one: a fold that replaces tests takes over their loads.
// A test takes all its loads or none, and one that had a reason in the base
// takes none: a fold beside it does not excuse the reference it dropped.
func unjustifiedLoads(base, candidate gosyntax.Snapshot) ([]realWeightTest, error) {
	type load struct{ pkg, test, call string }
	previous, reasoned := map[load]int{}, map[load]bool{}
	var unclaimed []realWeightTest
	for _, tree := range []*gosyntax.Snapshot{&base, &candidate} {
		tests, err := realWeightCensus(*tree)
		if err != nil {
			return nil, err
		}
		for _, test := range tests {
			if !test.RealData {
				continue
			}
			if len(test.Reasons) != 0 {
				if tree == &base {
					reasoned[load{pkg: test.Package, test: test.Name}] = true
				}
				continue
			}
			var loads []string
			for _, call := range test.Loads {
				key := load{test.Package, test.Name, call}
				if tree == &base {
					previous[key]++
				} else if previous[key] == 0 {
					loads = append(loads, call)
				} else {
					previous[key]--
				}
			}
			if len(loads) > 0 {
				test.Loads = loads
				unclaimed = append(unclaimed, test)
			}
		}
	}
	freed := map[load]int{}
	for key, count := range previous {
		freed[load{pkg: key.pkg, call: key.call}] += count
	}
	return slices.DeleteFunc(unclaimed, func(test realWeightTest) bool {
		if reasoned[load{pkg: test.Package, test: test.Name}] {
			return false
		}
		needed := map[load]int{}
		for _, call := range test.Loads {
			needed[load{pkg: test.Package, call: call}]++
		}
		for key, count := range needed {
			if freed[key] < count {
				return false
			}
		}
		for key, count := range needed {
			freed[key] -= count
		}
		return true
	}), nil
}
