package plan

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"

	"overgo/internal/dataroot"
	"overgo/internal/devicelibraries"
	"overgo/internal/envsetting"
	"overgo/internal/gosyntax"
	"overgo/internal/processcontrol"
)

// CoveredRun is one lane test's go test run with what its pass keeps of what it executed (retries-keep-passes), the one
// way the gate's lanes and the re-test run a test alone: Arguments write the coverage of the whole of the module to a
// profile Reach reads, in a folder of the run's own (Folder), where a run of its test binary also has every process of
// the module's code it starts through processcontrol, the binary run again among them, write its coverage and be named
// (coveredChildren), so the reach holds what its children executed. A test that starts a process some other way, by its
// own source (TestSpawns), or by the mark its last probe kept while that stands (StillSpawns), runs without coverage,
// and its reach says it spawns, which its package reach then judges (SQA-677: 76 spawning tests ran instrumented and
// their profiles were thrown away, 19.2 min on five cmd/evaluate tests at b5158e298).
type CoveredRun struct {
	Arguments                                []string
	root, module, pkg, test, folder, profile string
	// spawns says the run is not covered, as its test starts a process its coverage cannot see; standing, that it is so
	// because the run lets the mark its last probe kept stand, so it reads nothing (ExecutedReach.Standing).
	spawns, standing bool
	// unready is why the run's coverage folder could not be made, which leaves its reach unread.
	unready error
}

// NewCoveredRun is the run of the one test the step's arguments, its package last, name in the checkout at root of
// module, its coverage kept in a folder made in scratch (the system's temporary folder where empty); spawned says the
// spawning mark the test's last probe kept still stands (StillSpawns).
func NewCoveredRun(root, module, scratch string, arguments []string, pkg, test string, spawned bool) CoveredRun {
	run := CoveredRun{Arguments: arguments, root: root, module: module, pkg: pkg, test: test, standing: spawned}
	if run.spawns = spawned || TestSpawns(root, pkg, test); run.spawns || module == "" {
		return run
	}
	if folder, err := os.MkdirTemp(scratch, "overgo-cover-*"); err != nil {
		run.unready = err
	} else {
		run.folder, run.profile = folder, filepath.Join(folder, "profile.out")
		run.Arguments = coverArguments(arguments, root, module, run.profile)
	}
	return run
}

// Folder is the run's coverage folder, which a run of its test binary is handed (-test.gocoverdir and
// processcontrol.CoverFolderEnvironment); none for a run without coverage.
func (run CoveredRun) Folder() string { return run.folder }

// Reach is what the run's pass executed: the functions its profile names, with its children's where it started any
// (coveredChildren); or, for a test that starts a process whose code its coverage cannot see, that it spawns, with no
// functions, which its package reach then judges.
func (run CoveredRun) Reach() (ExecutedReach, error) {
	switch {
	case run.spawns:
		return ExecutedReach{Machine: MachineIdentity(), Spawns: true, Standing: run.standing}, nil
	case run.unready != nil:
		return ExecutedReach{}, fmt.Errorf("the run's coverage folder could not be made: %w", run.unready)
	case run.profile == "":
		return ExecutedReach{}, errors.New("the run wrote no coverage profile")
	}
	children, profile, err := coveredChildren(run.root, run.folder, run.profile)
	switch {
	case errors.Is(err, errChildUnread):
		return ExecutedReach{Machine: MachineIdentity(), Spawns: true, Children: children}, nil
	case err != nil:
		return ExecutedReach{Children: children}, err
	}
	reach, err := passReach(run.root, run.module, profile)
	reach.Children = children
	return reach, err
}

// Close removes the run's coverage.
func (run CoveredRun) Close() {
	if run.folder != "" {
		_ = os.RemoveAll(run.folder)
	}
}

// CommandReach is what one run of a command built covered executed (go build -coverpkg of module, processcontrol.CoverFlags), read from the
// coverage folder its processes wrote their counters to (coveredChildren), with no test profile: the functions of the
// checkout at root that ran in the command's top process and in every child of the module's code it named there, and
// the machine it ran on; the caller names the commit and what the run cost. A run whose processes' counters do not
// account for each of them (errChildUnread), one that started the module's code coverage cannot see (spawnStarters),
// and one that names no function, as a top process killed before it wrote its counters leaves, is an error: what it
// executed is not known, and its command is judged by everything it builds.
func CommandReach(root, module, folder string) (ExecutedReach, error) {
	children, profile, err := coveredChildren(root, folder, "")
	if err != nil {
		return ExecutedReach{Children: children}, err
	}
	executed, err := profileFunctions(root, module, profile, nil)
	switch {
	case err != nil:
		return ExecutedReach{Children: children}, err
	case slices.ContainsFunc(spawnStarters, func(starter string) bool { return slices.Contains(executed, starter) }):
		return ExecutedReach{Children: children}, fmt.Errorf("%w: it started a process of the module's code that wrote none", errChildUnread)
	case len(executed) == 0:
		return ExecutedReach{Children: children}, errors.New("the run's coverage names no function of the module")
	}
	return ExecutedReach{Machine: MachineIdentity(), Functions: executed, Children: children}, nil
}

// coverArguments are a step's go test arguments that also write the coverage of the whole of module that its one test
// executes, built in the checkout at root (processcontrol.CoverFlags), to profile: the record of what a pass executed,
// which decides whether a change reruns it.
func coverArguments(arguments []string, root, module, profile string) []string {
	pkg := len(arguments) - 1
	return slices.Concat(arguments[:pkg], processcontrol.CoverFlags(root, module), []string{"-coverprofile=" + profile}, arguments[pkg:])
}

// spawnStarters are the functions a process the module starts goes through when it runs the module's own Go code and
// writes no coverage to the run's folder (processcontrol's moduleChild): a pass that executed one started a process whose
// code its coverage cannot see. A process that runs other code, git, ffmpeg or a browser, goes through none, and its
// starter's reach stands (SQA-691: every process the module started had been counted, so 40 tests that started only git
// or ffmpeg lost their reach); nor does a child of the test's binary under the run's folder (CoveredRun).
var spawnStarters = []string{"internal/processcontrol/module_child.go moduleChild"}

// profileFunctions are the functions of the checkout at root, of module, a coverage profile says ran, each keyed by its
// file and name ("internal/x/file.go Name", "internal/x/file.go Recv.Name").
func profileFunctions(root, module, profile string, cases map[string]bool) ([]string, error) {
	data, err := os.ReadFile(profile)
	if err != nil {
		return nil, err
	}
	spans := map[string][]functionSpan{}
	// The function entry normally precedes its cases in a Go profile. Only
	// look for counters of dispatchers we saw run. Missing or reordered
	// counters give no evidence that a case was bypassed.
	active := map[string]string{}
	registered := map[string]bool{}
	var executed []string
	for line := range strings.Lines(string(data)) {
		// "overgo/internal/x/file.go:12.34,15.2 3 1": the block's file, its first line, and how many times it ran.
		fields := strings.Fields(line)
		if len(fields) != 3 {
			continue
		}
		location, _, cut := strings.Cut(fields[0], ",")
		if arm, ok := active[location]; ok {
			cases[arm] = cases[arm] || fields[2] != "0"
		}
		if fields[2] == "0" {
			continue
		}
		file, position, found := strings.Cut(location, ":")
		relative, inModule := strings.CutPrefix(file, module+"/")
		if !cut || !found || !inModule {
			continue
		}
		start, err := strconv.Atoi(strings.SplitN(position, ".", 2)[0])
		if err != nil {
			return nil, fmt.Errorf("plan: coverage profile %s: the block %q: %w", profile, fields[0], err)
		}
		known, read := spans[relative]
		if !read {
			if known, err = fileSpans(root, relative); err != nil {
				return nil, err
			}
			spans[relative] = known
		}
		for _, span := range known {
			if start >= span.first && start <= span.last {
				executed = append(executed, span.key)
				if cases != nil && len(span.cases) > 0 && !registered[span.key] {
					registered[span.key] = true
					for pos, arm := range span.cases {
						active[module+"/"+pos] = arm
					}
					if arm, ok := active[location]; ok {
						cases[arm] = true
					}
				}
				break
			}
		}
	}
	slices.Sort(executed)
	return slices.Compact(executed), nil
}

// fileSpans are the functions of the file relative to root, parsed once while the file is unchanged, by its path, size
// and time: each lane test's reach had parsed every file its profile covers again, 28,133 parses in one web UI lane and
// 105,394 in a cycle's lanes (SQA-717).
func fileSpans(root, relative string) ([]functionSpan, error) {
	path := filepath.Join(root, filepath.FromSlash(relative))
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	key := fmt.Sprintf("%s %d %d", path, info.Size(), info.ModTime().UnixNano())
	if kept, found := parsedFiles.Load(key); found {
		return kept.([]functionSpan), nil
	}
	source, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	spans, err := functionSpans(relative, source)
	if err == nil {
		parsedFiles.Store(key, spans)
	}
	return spans, err
}

// parsedFiles holds each parsed file's function spans by its path, size and time (fileSpans).
var parsedFiles sync.Map

// functionSpan is a function of a file by its key and the lines it spans.
type functionSpan struct {
	key         string
	first, last int
	cases       map[string]string
}

// DispatchCases identifies unambiguous operation names in a single
// top-level switch. A guard is never part of a case body.
func DispatchCases(fn *ast.FuncDecl) map[string]*ast.CaseClause {
	if fn.Body == nil {
		return nil
	}
	var arms map[string]*ast.CaseClause
	for _, stmt := range fn.Body.List {
		sw, ok := stmt.(*ast.SwitchStmt)
		if !ok {
			continue
		}
		if arms != nil || sw.Tag == nil {
			return nil
		}
		arms = map[string]*ast.CaseClause{}
		for _, item := range sw.Body.List {
			arm := item.(*ast.CaseClause)
			if len(arm.Body) == 0 || len(arm.List) != 1 {
				continue
			}
			name, ok := arm.List[0].(*ast.Ident)
			if !ok {
				continue
			}
			if arms[name.Name] != nil {
				return nil
			}
			arms[name.Name] = arm
		}
	}
	return arms
}

// functionSpans are the functions file declares, as parsed from source.
func functionSpans(file string, source []byte) ([]functionSpan, error) {
	fset := token.NewFileSet()
	parsed, err := parser.ParseFile(fset, file, source, parser.SkipObjectResolution)
	if err != nil {
		return nil, err
	}
	var spans []functionSpan
	for _, declaration := range parsed.Decls {
		if function, isFunction := declaration.(*ast.FuncDecl); isFunction {
			span := functionSpan{key: FunctionKey(file, function), first: fset.Position(function.Pos()).Line, last: fset.Position(function.End()).Line}
			for name, arm := range DispatchCases(function) {
				// Match the entry counter at the first statement, never the guard.
				pos := fset.Position(arm.Body[0].Pos())
				if span.cases == nil {
					span.cases = map[string]string{}
				}
				span.cases[fmt.Sprintf("%s:%d.%d", file, pos.Line, pos.Column)] = span.key + " case " + name
			}
			spans = append(spans, span)
		}
	}
	return spans, nil
}

// FunctionKey names a function of file by its receiver's type, where it has one, and its name.
func FunctionKey(file string, function *ast.FuncDecl) string {
	return file + " " + gosyntax.FunctionName(function)
}

// StillSpawns says the mark a test's last probe kept, that it starts a process whose code its coverage cannot read,
// stands for its next run in the checkout at root, which then runs without coverage and reads nothing (CoveredRun):
// nothing that decides the mark has changed since the commit the probe ran at (TestReach.ProbedAt). What decides it is
// the code that starts and ends the process: the test's package directory pkg and each package directory the probe
// executed code in, the process's starter and processcontrol among them; where the probe executed none it could read, a
// child that left no counters or a test whose own source starts the process, what decides it is not known, and any
// change reads it anew. Once one does, the test runs with coverage again, and a test whose child now writes its counters
// regains what it executes; the mark had stood for ever once a pass kept it (SQA-712), and then while the test's own
// package was unchanged since its last run, which a run that let the mark stand advanced, so a fix to the child in
// cmd/server, internal/modelswap or internal/processcontrol never read it again (SQA-814). A mark no probe kept, and
// one whose commit cannot be compared to, is read anew.
func StillSpawns(root, pkg string, kept TestReach) bool {
	if !kept.Spawns || kept.ProbedAt == "" {
		return false
	}
	// No path, where the probe executed none it could read: a change anywhere reads the mark anew.
	var decides []string
	for function := range kept.Functions() {
		file, _, _ := strings.Cut(function, " ")
		decides = append(decides, filepath.FromSlash(path.Dir(file)))
	}
	if decides != nil {
		decides = append(decides, filepath.Clean(filepath.FromSlash(strings.TrimPrefix(pkg, "./"))))
	}
	slices.Sort(decides)
	_, err := gitCommand(context.Background(), root, append([]string{"diff", "--quiet", kept.ProbedAt, "--"}, slices.Compact(decides)...)...)
	return err == nil
}

// TestSpawns says the test named in the package directory pkg of the checkout at root starts, by its own body or a
// function of its package's test files it calls or takes as a value, a process running the module's own Go code that
// its coverage cannot see (startsModuleCode). A process it starts through processcontrol is read from its run's coverage
// instead (spawnStarters), and one that runs git, ffmpeg or a browser starts none of the module's code.
func TestSpawns(root, pkg, test string) bool {
	graph := packageCalls(filepath.Join(root, filepath.FromSlash(strings.TrimPrefix(pkg, "./"))))
	// A package whose test files do not parse is read as one whose tests start the module's code, so they run.
	if graph.unreadable != nil {
		return true
	}
	reached, pending := map[string]bool{test: true}, []string{test}
	for len(pending) > 0 {
		key := pending[len(pending)-1]
		pending = pending[:len(pending)-1]
		if graph.spawning[key] {
			return true
		}
		for _, next := range graph.calls[key] {
			for _, callee := range graph.callees(next) {
				if !reached[callee] {
					reached[callee], pending = true, append(pending, callee)
				}
			}
		}
	}
	return false
}

// callGraph is what a package directory's test files declare: each function by its key (a function by its name, a
// method by its receiver's type and its name), the functions its body calls or takes as a value, and whether it starts
// the module's code itself (startsModuleCode); unreadable is why a file does not parse. A body's every identifier had
// been taken for a call, so a variable or field named as a method that starts a process, an audio fixture's profile,
// marked six tests of internal/audioparity that start none (SQA-746).
type callGraph struct {
	declared, spawning map[string]bool
	// methods are the keys of the methods declared under each name, which a call through a selector reaches whatever
	// its receiver, whose type is not read.
	methods map[string][]string
	// calls are, by each function's key, the functions its body calls or takes as a value: a function by its name, and
	// a method by its name after a dot, the methods of every receiver declaring it (callees).
	calls      map[string][]string
	unreadable error
}

// callees are the declared functions a call named so reaches (calls): a function by its name, and every method of the
// name a selector called.
func (graph callGraph) callees(called string) []string {
	if method, selected := strings.CutPrefix(called, "."); selected {
		return graph.methods[method]
	}
	if graph.declared[called] {
		return []string{called}
	}
	return nil
}

// packageCalls is the call graph of the test files in dir, parsed once while none of them changes: a lane of 266 tests
// in one package had parsed all its test files again for each test (SQA-711).
func packageCalls(dir string) callGraph {
	files, _ := filepath.Glob(filepath.Join(dir, "*_test.go"))
	var stamp strings.Builder
	for _, path := range files {
		// A file that cannot be stated stamps its failure, so no parse kept before stands for it.
		if info, err := os.Stat(path); err != nil {
			fmt.Fprintf(&stamp, "%s unreadable: %v\n", path, err)
		} else {
			fmt.Fprintf(&stamp, "%s %d %d\n", path, info.Size(), info.ModTime().UnixNano())
		}
	}
	if kept, found := parsedPackages.Load(stamp.String()); found {
		return kept.(callGraph)
	}
	graph := callGraph{declared: map[string]bool{}, spawning: map[string]bool{}, methods: map[string][]string{}, calls: map[string][]string{}}
	for _, file := range files {
		parsed, err := parser.ParseFile(token.NewFileSet(), file, nil, parser.SkipObjectResolution)
		if err != nil {
			graph.unreadable = err
			break
		}
		imports := map[string]bool{}
		for _, spec := range parsed.Imports {
			imported := gosyntax.ImportPath(spec)
			if spec.Name != nil {
				imported = spec.Name.Name
			}
			imports[path.Base(imported)] = true
		}
		for _, declaration := range parsed.Decls {
			function, isFunction := declaration.(*ast.FuncDecl)
			if !isFunction || function.Body == nil {
				continue
			}
			_, key, _ := strings.Cut(FunctionKey("", function), " ")
			graph.declared[key] = true
			if function.Recv != nil {
				graph.methods[function.Name.Name] = append(graph.methods[function.Name.Name], key)
			}
			graph.spawning[key], graph.calls[key] = bodyCalls(function, imports)
		}
	}
	parsedPackages.Store(stamp.String(), graph)
	return graph
}

// bodyCalls reads function's body: whether it starts the module's code itself (startsModuleCode), and what it calls or
// takes as a value (callGraph.calls): a function it calls by its name or names as a value, and a method it calls
// through a selector, one of a package its file imports aside. A name the function declares itself, a variable, a
// parameter or a closure, is its own and no function of the package; a selector it does not call, a field or a method
// value, a struct literal's field names and a struct's fields reach none.
func bodyCalls(function *ast.FuncDecl, imports map[string]bool) (spawns bool, calls []string) {
	own := map[string]bool{}
	declare := func(names ...*ast.Ident) {
		for _, name := range names {
			own[name.Name] = true
		}
	}
	fields := func(list *ast.FieldList) {
		if list != nil {
			for _, field := range list.List {
				declare(field.Names...)
			}
		}
	}
	fields(function.Recv)
	fields(function.Type.Params)
	fields(function.Type.Results)
	// What is not a value: a selector's name, a struct literal's field names, and the names declared.
	named := map[*ast.Ident]bool{}
	ast.Inspect(function.Body, func(node ast.Node) bool {
		switch value := node.(type) {
		case *ast.FuncLit:
			fields(value.Type.Params)
			fields(value.Type.Results)
		case *ast.AssignStmt:
			if value.Tok == token.DEFINE {
				for _, left := range value.Lhs {
					if identifier, isIdentifier := left.(*ast.Ident); isIdentifier {
						declare(identifier)
					}
				}
			}
		case *ast.RangeStmt:
			if value.Tok == token.DEFINE {
				for _, left := range []ast.Expr{value.Key, value.Value} {
					if identifier, isIdentifier := left.(*ast.Ident); isIdentifier {
						declare(identifier)
					}
				}
			}
		case *ast.ValueSpec:
			declare(value.Names...)
		case *ast.SelectorExpr:
			named[value.Sel] = true
		case *ast.KeyValueExpr:
			if identifier, isIdentifier := value.Key.(*ast.Ident); isIdentifier {
				named[identifier] = true
			}
		case *ast.Field:
			for _, name := range value.Names {
				named[name] = true
			}
		case *ast.CallExpr:
			spawns = spawns || startsModuleCode(value)
			if selector, isSelector := value.Fun.(*ast.SelectorExpr); isSelector {
				if base, isIdentifier := selector.X.(*ast.Ident); !isIdentifier || !imports[base.Name] || own[base.Name] {
					calls = append(calls, "."+selector.Sel.Name)
				}
			}
		}
		return true
	})
	ast.Inspect(function.Body, func(node ast.Node) bool {
		if identifier, isIdentifier := node.(*ast.Ident); isIdentifier && !named[identifier] && !own[identifier.Name] {
			calls = append(calls, identifier.Name)
		}
		return true
	})
	return spawns, calls
}

// parsedPackages holds each package directory's call graph by its test files' names, sizes and times (packageCalls).
var parsedPackages sync.Map

// startsModuleCode says call starts a process, by exec.Command, exec.CommandContext or os.StartProcess, that runs the
// module's own Go code: go run, go test or go generate, the test binary again (os.Args[0]), or a program the call does
// not name in its own words, which may be a binary built from the module. A program it names, git or ffmpeg, and go's
// other verbs run none.
func startsModuleCode(call *ast.CallExpr) bool {
	selector, isSelector := call.Fun.(*ast.SelectorExpr)
	if !isSelector {
		return false
	}
	base, isIdent := selector.X.(*ast.Ident)
	if !isIdent {
		return false
	}
	program := map[string]int{"exec.Command": 0, "exec.CommandContext": 1, "os.StartProcess": 0}
	at, starts := program[base.Name+"."+selector.Sel.Name]
	if !starts || len(call.Args) <= at {
		return false
	}
	literal, isLiteral := call.Args[at].(*ast.BasicLit)
	if !isLiteral {
		// os.Args[0], a variable, a lookup or a call: a program the call does not name, which may be the module's own.
		return true
	}
	if program, _ := strconv.Unquote(literal.Value); program != "go" {
		return false
	}
	// The go command's words up to the first the call does not say in its own: a verb among them decides; one it does
	// not say may be run or test.
	var words []string
	for _, argument := range call.Args[at+1:] {
		word, isWord := argument.(*ast.BasicLit)
		if !isWord || word.Kind != token.STRING {
			verb, named := processcontrol.GoVerb(words)
			return !named || processcontrol.GoVerbRunsCode(verb)
		}
		unquoted, _ := strconv.Unquote(word.Value)
		words = append(words, unquoted)
	}
	verb, named := processcontrol.GoVerb(words)
	return named && processcontrol.GoVerbRunsCode(verb)
}

// MachineIdentity names the machine a pass ran on as its tests see it: the GPU driver's version and each GPU's model,
// read from the driver's own report, and the device libraries a process there may load, the driver's, cuBLAS's and
// cuDNN's, as a change to each shows (devicelibraries.Files) where the CUDA libraries load from (the toolkit's
// directories under CUDA_PATH and CUDA_HOME, and the libraries beside overgo's data); empty where the machine has none,
// and a pass then holds only on a machine that has none either. A cell's credit names it too (cmd/validate), so a
// toolkit upgrade alone re-measures what ran on it: it had named the driver and the cards only, and every cell kept
// its credit through a cuBLAS or cuDNN upgrade (libraries-everywhere/credit-on-toolkit). Nothing is loaded to read it.
func MachineIdentity() string {
	var identity []string
	if report := devicelibraries.DriverReport(); report != "" {
		identity = append(identity, report)
	}
	models, _ := filepath.Glob("/proc/driver/nvidia/gpus/*/information")
	slices.Sort(models)
	for _, path := range models {
		// A card whose information cannot be read is named so, and the machine read with it is not one read without.
		file, err := os.Open(path)
		if err != nil {
			identity = append(identity, "card information unread: "+err.Error())
			continue
		}
		for lines := bufio.NewScanner(file); lines.Scan(); {
			if model, found := strings.CutPrefix(lines.Text(), "Model:"); found {
				identity = append(identity, strings.TrimSpace(model))
			}
		}
		_ = file.Close()
	}
	directories := devicelibraries.ToolkitSearchDirs(envsetting.Result("CUDA_PATH"), envsetting.Result("CUDA_HOME"))
	// A machine with no data root keeps no libraries there; one whose data root cannot be read is known by that.
	switch roots, held, err := dataroot.Held(); {
	case err != nil:
		identity = append(identity, "data root: "+err.Error())
	case held:
		directories = append(directories, roots.Libraries())
	}
	for library := range strings.Lines(devicelibraries.Files(devicelibraries.IdentityLibraries(), directories...)) {
		identity = append(identity, strings.TrimSpace(library))
	}
	return strings.Join(identity, "; ")
}

// passReach is what a covered pass in the checkout at root executed, read from the coverage profile of module its one go
// test wrote (coverArguments): the functions it ran, whether it started a process whose code that coverage cannot see
// (spawnStarters), and the machine it ran on; the caller names the commit it passed at. A test whose own source starts
// one runs uncovered (NewCoveredRun), and has no profile to read.
func passReach(root, module, profile string) (ExecutedReach, error) {
	cases := map[string]bool{}
	executed, err := profileFunctions(root, module, profile, cases)
	if err != nil {
		return ExecutedReach{}, err
	}
	spawns := slices.ContainsFunc(spawnStarters, func(starter string) bool { return slices.Contains(executed, starter) })
	// A profile that names no function of the module is no record of what ran: one the test binary never wrote, as a
	// run cut short leaves the file made for it, read as a test that executed nothing, which no change reaches
	// (SQA-678). Its test is judged by its lane's package reach.
	if !spawns && len(executed) == 0 {
		return ExecutedReach{}, errors.New("the coverage profile names no function of the module")
	}
	return ExecutedReach{Machine: MachineIdentity(), Spawns: spawns, Functions: executed, Cases: cases}, nil
}
