package repoanalysis

import (
	"errors"
	"fmt"
	"go/ast"
	"go/build/constraint"
	"go/parser"
	"go/scanner"
	"go/token"
	"io/fs"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/gomodule"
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
		fset := token.NewFileSet()
		syntax, err := parser.ParseFile(fset, file.Path, file.Data, parser.ParseComments|parser.SkipObjectResolution)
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

	live := testcheck.Must(realWeightCensus(testcheck.Must(liveTree())(t)))(t)
	touched, owed := realWeightTouches(t, checkoutRoot, live)
	for _, test := range touched {
		t.Errorf("%s (%s) loads real weights (%s) and reaches no recorded reference, card or integration program: check it against a recorded reference, or hold its plumbing on a tiny fixture", test.Name, test.File, strings.Join(test.Loads, ", "))
	}
	for _, test := range owed {
		t.Logf("owed: %s %s loads %s with no reason", test.Package, test.Name, strings.Join(test.Loads, ", "))
	}
	t.Logf("%d tests load real weights; %d of them show no reason and are untouched by this change", len(live), len(owed))
}

// realWeightTouches parts the census's tests that load real weights with no reason (unreasonedLoads) by the change in
// the checkout at root: those whose declaration, body or loads it touches, and the rest, owed. A line the change only
// requalifies (requalifiedLines) touches nothing: the test computes what it computed.
func realWeightTouches(t *testing.T, root string, census []realWeightTest) (touched, owed []realWeightTest) {
	t.Helper()
	added, requalified := readAddedLines(t, root), requalifiedLines(t, root)
	for _, test := range unreasonedLoads(census) {
		if slices.ContainsFunc(test.touched, func(site lineSite) bool { return added.has(site.file, site.line) && !requalified[site] }) {
			touched = append(touched, test)
		} else {
			owed = append(owed, test)
		}
	}
	return touched, owed
}

// requalifiedLines are the lines the change in the checkout at root adds that only requalify a moved declaration: each
// pairs with a line its hunk removes whose tokens differ from it only in the package of a selector, where the old
// package no longer declares the selected name and the new one does (runtime-types-apart/requalified-names). A type
// move rewrote inference.GenerateOptions as modelapi.GenerateOptions in four card tests, which then counted as edited.
func requalifiedLines(t *testing.T, root string) map[lineSite]bool {
	t.Helper()
	module := gomodule.Declared(root)
	declared := map[string]map[string]bool{}
	declares := func(importPath, name string) bool {
		// fileImports gives a package of this module by its directory, without the module's path (modulePrefix).
		directory := strings.TrimPrefix(importPath, module+"/")
		if declared[directory] == nil {
			declared[directory] = packageDeclarations(t, filepath.Join(root, filepath.FromSlash(directory)))
		}
		return declared[directory][name]
	}
	diff := testcheck.Must(exec.Command("git", "-C", root, "diff", "--no-ext-diff", "--no-color", "--src-prefix=a/", "--dst-prefix=b/", "--unified=0", "--ignore-space-change", "HEAD").Output())(t)
	requalified := map[lineSite]bool{}
	var previous, current string
	var before, after map[string]string
	var removed []string
	next := 0
	for line := range strings.Lines(string(diff)) {
		line = strings.TrimRight(line, "\r\n")
		switch {
		case strings.HasPrefix(line, "--- "):
			previous, current = "", ""
			if was, tracked := strings.CutPrefix(line, "--- a/"); tracked && strings.HasSuffix(was, ".go") {
				previous = was
			}
		case strings.HasPrefix(line, "+++ "):
			if is, kept := strings.CutPrefix(line, "+++ b/"); kept && previous != "" && strings.HasSuffix(is, ".go") {
				current = is
				old := testcheck.Must(exec.Command("git", "-C", root, "show", "HEAD:"+previous).Output())(t)
				before = fileImports(testcheck.Must(parser.ParseFile(token.NewFileSet(), previous, old, parser.ImportsOnly))(t))
				after = fileImports(testcheck.Must(parser.ParseFile(token.NewFileSet(), filepath.Join(root, filepath.FromSlash(is)), nil, parser.ImportsOnly))(t))
			}
		case current == "":
		case strings.HasPrefix(line, "@@ "):
			_, span, _ := strings.Cut(line, " +")
			span, _, _ = strings.Cut(span, " ")
			span, _, _ = strings.Cut(span, ",")
			next, removed = testcheck.Must(strconv.Atoi(span))(t), nil
		case strings.HasPrefix(line, "-"):
			removed = append(removed, line[1:])
		case strings.HasPrefix(line, "+"):
			for index, old := range removed {
				if requalifies(old, line[1:], func(oldPackage, newPackage, name string) bool {
					return before[oldPackage] != "" && after[newPackage] != "" && !declares(before[oldPackage], name) && declares(after[newPackage], name)
				}) {
					requalified[lineSite{file: current, line: next}] = true
					removed = slices.Delete(removed, index, index+1)
					break
				}
			}
			next++
		}
	}
	return requalified
}

// requalifies says the line added differs from the line removed only in selectors' packages, at least one, each of
// which moved accepts: the old package's name, the new one's and the name they select.
func requalifies(removed, added string, moved func(oldPackage, newPackage, name string) bool) bool {
	before, after := lineTokens(removed), lineTokens(added)
	if len(before) != len(after) {
		return false
	}
	changed := false
	for index := range before {
		if before[index] == after[index] {
			continue
		}
		selects := index+2 < len(before) && before[index].kind == token.IDENT && after[index].kind == token.IDENT &&
			before[index+1].kind == token.PERIOD && after[index+1].kind == token.PERIOD &&
			before[index+2].kind == token.IDENT && before[index+2] == after[index+2]
		if !selects || !moved(before[index].text, after[index].text, before[index+2].text) {
			return false
		}
		changed = true
	}
	return changed
}

// lexeme is one token of a line: its kind and, for a name or a literal, its text.
type lexeme struct {
	kind token.Token
	text string
}

// lineTokens are the tokens of one line of Go, its comments among them.
func lineTokens(line string) []lexeme {
	fset := token.NewFileSet()
	var lexer scanner.Scanner
	lexer.Init(fset.AddFile("", fset.Base(), len(line)), []byte(line), nil, scanner.ScanComments)
	var tokens []lexeme
	for {
		_, kind, text := lexer.Scan()
		if kind == token.EOF {
			return tokens
		}
		tokens = append(tokens, lexeme{kind: kind, text: text})
	}
}

// packageDeclarations are the names a package's production files in directory declare at the top level, none where
// the directory holds no Go.
func packageDeclarations(t *testing.T, directory string) map[string]bool {
	t.Helper()
	names := map[string]bool{}
	entries, err := os.ReadDir(directory)
	if errors.Is(err, fs.ErrNotExist) {
		return names
	}
	testcheck.NoError(t, err)
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".go") || strings.HasSuffix(entry.Name(), "_test.go") {
			continue
		}
		file := testcheck.Must(parser.ParseFile(token.NewFileSet(), filepath.Join(directory, entry.Name()), nil, parser.SkipObjectResolution))(t)
		for _, declaration := range file.Decls {
			switch typed := declaration.(type) {
			case *ast.FuncDecl:
				if typed.Recv == nil {
					names[typed.Name.Name] = true
				}
			case *ast.GenDecl:
				for _, specification := range typed.Specs {
					switch spec := specification.(type) {
					case *ast.TypeSpec:
						names[spec.Name.Name] = true
					case *ast.ValueSpec:
						for _, name := range spec.Names {
							names[name.Name] = true
						}
					}
				}
			}
		}
	}
	return names
}

// TestARequalifiedNameLeavesARealWeightTestUntouched holds the census's reading of a change to a test that loads real
// weights with no reason (runtime-types-apart/requalified-names): a line that only names a moved declaration by its new
// package leaves the test untouched, as a type move rewrote modelapi.GenerateOptions for inference.GenerateOptions in
// four card tests that compute what they computed; a line that also changes what the test does still touches it, and
// so does one that names another package's declaration of the same name where the old one stays.
func TestARequalifiedNameLeavesARealWeightTestUntouched(t *testing.T) {
	t.Parallel()
	repo := t.TempDir()
	git := fixtureGit(t, repo)
	loads := func(imported string, uses ...string) string {
		var tests strings.Builder
		for index, name := range []string{"TestMoves", "TestEdits", "TestSwitches"} {
			fmt.Fprintf(&tests, "\nfunc %s(t *testing.T) {\n\tdirectory := modeltest.Directory(t, \"model\")\n\t_, _ = directory, %s\n}\n", name, uses[index])
		}
		return "//go:build modeltest\n\npackage p\n\nimport (\n\t\"testing\"\n\n\t\"overgo/internal/modeltest\"\n\t\"overgo/internal/" + imported + "\"\n)\n" + tests.String()
	}
	testcheck.WriteTextFile(t, repo, "go.mod", "module overgo\n\ngo 1.26\n")
	testcheck.WriteTextFile(t, repo, "internal/old/old.go", "package old\n\ntype Options struct{ Steps int }\n\ntype Kept struct{ Steps int }\n")
	testcheck.WriteTextFile(t, repo, "internal/moved/moved.go", "package moved\n\ntype Kept struct{ Steps int }\n")
	testcheck.WriteTextFile(t, repo, "internal/p/load_model_test.go", loads("old", "old.Options{Steps: 1}", "old.Options{Steps: 1}", "old.Kept{Steps: 1}"))
	git("init", "-q")
	git("add", "-A")
	git("commit", "-q", "-m", "base")
	// Options moves from old to moved; Kept is declared in both before and after.
	testcheck.WriteTextFile(t, repo, "internal/old/old.go", "package old\n\ntype Kept struct{ Steps int }\n")
	testcheck.WriteTextFile(t, repo, "internal/moved/moved.go", "package moved\n\ntype Options struct{ Steps int }\n\ntype Kept struct{ Steps int }\n")
	testcheck.WriteTextFile(t, repo, "internal/p/load_model_test.go", loads("moved", "moved.Options{Steps: 1}", "moved.Options{Steps: 2}", "moved.Kept{Steps: 1}"))
	census := testcheck.Must(realWeightCensus(testcheck.Must(gosyntax.DiscoverGo(repo, "internal"))(t)))(t)
	touched, owed := realWeightTouches(t, repo, census)
	names := func(tests []realWeightTest) []string {
		named := testcheck.Map(tests, func(test realWeightTest) string { return test.Name })
		slices.Sort(named)
		return named
	}
	if got := names(touched); !slices.Equal(got, []string{"TestEdits", "TestSwitches"}) {
		t.Errorf("the change touches %v; want TestEdits, whose line changes what it builds, and TestSwitches, whose name the old package still declares, and not TestMoves, which only names Options where it moved", got)
	}
	if got := names(owed); !slices.Equal(got, []string{"TestMoves"}) {
		t.Errorf("the change leaves %v owed; want TestMoves alone", got)
	}
}

// plantedRealWeightFiles are test files the census's recognition is held to.
func plantedRealWeightFiles() []gosyntax.File {
	files := map[string]string{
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
	var planted []gosyntax.File
	for name, source := range files {
		planted = append(planted, gosyntax.File{Path: name, Test: true, Data: []byte(source)})
	}
	return planted
}
