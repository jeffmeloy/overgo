package plan

import (
	"bufio"
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// CoveredRun is one lane test's go test run with what its pass keeps of what it executed (retries-keep-passes), the one
// way the gate's lanes and the re-test run a test alone: Arguments write the coverage of the whole of the module to a
// profile Reach reads, except for a test that starts a process, by its own source (TestSpawns) or by the reach its last
// pass kept, whose process's code its profile cannot hold. That test runs without coverage, whose counters, written by
// every block on every worker, slowed parallel code tenfold, and its reach says it spawns, which its package reach then
// judges (SQA-677: 76 spawning tests ran instrumented and their profiles were thrown away, 19.2 min on five cmd/evaluate
// tests at b5158e298).
type CoveredRun struct {
	Arguments                        []string
	root, module, pkg, test, profile string
	spawns                           bool
}

// NewCoveredRun is the run of the one test the step's arguments, its package last, name in the checkout at root of
// module, its profile made in scratch (the system's temporary folder where empty); spawned says the test's last kept
// reach started a process.
func NewCoveredRun(root, module, scratch string, arguments []string, pkg, test string, spawned bool) CoveredRun {
	run := CoveredRun{Arguments: arguments, root: root, module: module, pkg: pkg, test: test}
	if run.spawns = spawned || TestSpawns(root, pkg, test); run.spawns || module == "" {
		return run
	}
	if made, err := os.CreateTemp(scratch, "overgo-cover-*.out"); err == nil {
		run.profile = made.Name()
		_ = made.Close()
		run.Arguments = coverArguments(arguments, module, run.profile)
	}
	return run
}

// Reach is what the run's pass executed: the functions its profile names, or, for a test that starts a process, that
// it spawns, with no functions its coverage could not see.
func (run CoveredRun) Reach() (ExecutedReach, error) {
	switch {
	case run.spawns:
		return ExecutedReach{Machine: MachineIdentity(), Spawns: true}, nil
	case run.profile == "":
		return ExecutedReach{}, errors.New("the run wrote no coverage profile")
	}
	return passReach(run.root, run.module, run.pkg, run.test, run.profile)
}

// Close removes the run's profile.
func (run CoveredRun) Close() {
	if run.profile != "" {
		_ = os.Remove(run.profile)
	}
}

// coverArguments are a step's go test arguments that also write the coverage of the whole of module that its one test
// executes to profile: the record of what a pass executed, which decides whether a change reruns it.
func coverArguments(arguments []string, module, profile string) []string {
	pkg := len(arguments) - 1
	return slices.Concat(arguments[:pkg], []string{"-coverpkg=" + module + "/...", "-coverprofile=" + profile}, arguments[pkg:])
}

// spawnStarters are the functions every process the module starts goes through (processcontrol.Start, which Run calls,
// and StartDetached): a pass that executed one started a process whose code its coverage cannot see.
var spawnStarters = []string{"internal/processcontrol/supervisor.go Start", "internal/processcontrol/supervisor.go StartDetached"}

// ExecutedFunctions are the functions of the checkout at root, of module, a coverage profile says ran, each keyed by its
// file and name ("internal/x/file.go Name", "internal/x/file.go Recv.Name").
func ExecutedFunctions(root, module, profile string) ([]string, error) {
	data, err := os.ReadFile(profile)
	if err != nil {
		return nil, err
	}
	spans := map[string][]functionSpan{}
	var executed []string
	for line := range strings.Lines(string(data)) {
		// "overgo/internal/x/file.go:12.34,15.2 3 1": the block's file, its first line, and how many times it ran.
		fields := strings.Fields(line)
		if len(fields) != 3 || fields[2] == "0" {
			continue
		}
		location, _, cut := strings.Cut(fields[0], ",")
		file, position, found := strings.Cut(location, ":")
		relative, inModule := strings.CutPrefix(file, module+"/")
		if !cut || !found || !inModule {
			continue
		}
		start, err := strconv.Atoi(strings.SplitN(position, ".", 2)[0])
		if err != nil {
			continue
		}
		known, read := spans[relative]
		if !read {
			source, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(relative)))
			if err != nil {
				return nil, err
			}
			if known, err = functionSpans(relative, source); err != nil {
				return nil, err
			}
			spans[relative] = known
		}
		for _, span := range known {
			if start >= span.first && start <= span.last {
				executed = append(executed, span.key)
				break
			}
		}
	}
	slices.Sort(executed)
	return slices.Compact(executed), nil
}

// functionSpan is a function of a file by its key and the lines it spans.
type functionSpan struct {
	key         string
	first, last int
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
			spans = append(spans, functionSpan{FunctionKey(file, function), fset.Position(function.Pos()).Line, fset.Position(function.End()).Line})
		}
	}
	return spans, nil
}

// FunctionKey names a function of file by its receiver's type, where it has one, and its name.
func FunctionKey(file string, function *ast.FuncDecl) string {
	if function.Recv == nil || len(function.Recv.List) == 0 {
		return file + " " + function.Name.Name
	}
	receiver := function.Recv.List[0].Type
	for {
		switch typed := receiver.(type) {
		case *ast.StarExpr:
			receiver = typed.X
			continue
		case *ast.IndexExpr:
			receiver = typed.X
			continue
		case *ast.IndexListExpr:
			receiver = typed.X
			continue
		}
		break
	}
	if identifier, isIdentifier := receiver.(*ast.Ident); isIdentifier {
		return file + " " + identifier.Name + "." + function.Name.Name
	}
	return file + " " + function.Name.Name
}

// TestSpawns says the test named in the package directory pkg of the checkout at root starts a process, by its own
// body or a function of its package's test files it reaches by name: exec.Command, exec.CommandContext,
// os.StartProcess or processcontrol's Run, Start or StartDetached. The code such a process runs is not in the test's
// coverage, so its passes are judged by package reach as before.
func TestSpawns(root, pkg, test string) bool {
	files, _ := filepath.Glob(filepath.Join(root, filepath.FromSlash(strings.TrimPrefix(pkg, "./")), "*_test.go"))
	bodies, spawning := map[string][]ast.Node{}, map[string]bool{}
	names := map[string][]string{}
	for _, path := range files {
		parsed, err := parser.ParseFile(token.NewFileSet(), path, nil, parser.SkipObjectResolution)
		if err != nil {
			return true
		}
		for _, declaration := range parsed.Decls {
			function, isFunction := declaration.(*ast.FuncDecl)
			if !isFunction || function.Body == nil {
				continue
			}
			name := function.Name.Name
			bodies[name] = append(bodies[name], function.Body)
			ast.Inspect(function.Body, func(node ast.Node) bool {
				switch value := node.(type) {
				case *ast.SelectorExpr:
					if base, isIdent := value.X.(*ast.Ident); isIdent && spawningCall(base.Name, value.Sel.Name) {
						spawning[name] = true
					}
				case *ast.Ident:
					names[name] = append(names[name], value.Name)
				}
				return true
			})
		}
	}
	reached, pending := map[string]bool{test: true}, []string{test}
	for len(pending) > 0 {
		name := pending[len(pending)-1]
		pending = pending[:len(pending)-1]
		if spawning[name] {
			return true
		}
		for _, next := range names[name] {
			if _, declared := bodies[next]; declared && !reached[next] {
				reached[next], pending = true, append(pending, next)
			}
		}
	}
	return false
}

// spawningCall says package.function starts a process.
func spawningCall(pkg, function string) bool {
	switch pkg {
	case "exec":
		return function == "Command" || function == "CommandContext"
	case "os":
		return function == "StartProcess"
	case "processcontrol":
		return function == "Run" || function == "Start" || function == "StartDetached"
	}
	return false
}

// MachineIdentity names the machine a pass ran on as its tests see it: the GPU driver's version and each GPU's model,
// read from the driver's own report; empty where the machine has none, and a pass then holds only on a machine that
// has none either.
func MachineIdentity() string {
	var identity []string
	if version, err := os.ReadFile("/proc/driver/nvidia/version"); err == nil {
		first, _, _ := strings.Cut(string(version), "\n")
		identity = append(identity, strings.TrimSpace(first))
	}
	models, _ := filepath.Glob("/proc/driver/nvidia/gpus/*/information")
	slices.Sort(models)
	for _, path := range models {
		file, err := os.Open(path)
		if err != nil {
			continue
		}
		for lines := bufio.NewScanner(file); lines.Scan(); {
			if model, found := strings.CutPrefix(lines.Text(), "Model:"); found {
				identity = append(identity, strings.TrimSpace(model))
			}
		}
		_ = file.Close()
	}
	return strings.Join(identity, "; ")
}

// passReach is what the pass of test in the package directory pkg of the checkout at root executed, read from the
// coverage profile of module its one go test wrote (coverArguments): the functions it ran, whether it started a process
// whose code that coverage cannot see, and the machine it ran on; the caller names the commit it passed at.
func passReach(root, module, pkg, test, profile string) (ExecutedReach, error) {
	executed, err := ExecutedFunctions(root, module, profile)
	if err != nil {
		return ExecutedReach{}, err
	}
	spawns := TestSpawns(root, pkg, test) || slices.ContainsFunc(spawnStarters, func(starter string) bool { return slices.Contains(executed, starter) })
	// A profile that names no function of the module is no record of what ran: one the test binary never wrote, as a
	// run cut short leaves the file made for it, read as a test that executed nothing, which no change reaches
	// (SQA-678). Its test is judged by its lane's package reach.
	if !spawns && len(executed) == 0 {
		return ExecutedReach{}, errors.New("the coverage profile names no function of the module")
	}
	return ExecutedReach{Machine: MachineIdentity(), Spawns: spawns, Functions: executed}, nil
}
