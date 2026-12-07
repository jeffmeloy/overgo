package main

import (
	"bufio"
	"context"
	"go/ast"
	"go/parser"
	"go/scanner"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/plan"
)

// coverArguments are a step's go test arguments that also write the coverage of the whole of module that its one test
// executes to profile (retries-keep-passes): the record of what a pass executed, which decides whether a change reruns
// it.
func coverArguments(arguments []string, module, profile string) []string {
	pkg := len(arguments) - 1
	return slices.Concat(arguments[:pkg], []string{"-coverpkg=" + module + "/...", "-coverprofile=" + profile}, arguments[pkg:])
}

// spawnStarters are the functions every process the module starts goes through (processcontrol.Start, which Run calls,
// and StartDetached): a pass that executed one started a process whose code its coverage cannot see.
var spawnStarters = []string{"internal/processcontrol/supervisor.go Start", "internal/processcontrol/supervisor.go StartDetached"}

// executedFunctions are the functions of the checkout at root, of module, a coverage profile says ran, each keyed by its
// file and name ("internal/x/file.go Name", "internal/x/file.go Recv.Name").
func executedFunctions(root, module, profile string) ([]string, error) {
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
			spans = append(spans, functionSpan{functionKey(file, function), fset.Position(function.Pos()).Line, fset.Position(function.End()).Line})
		}
	}
	return spans, nil
}

// functionKey names a function of file by its receiver's type, where it has one, and its name.
func functionKey(file string, function *ast.FuncDecl) string {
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

// codeChanges are what changed in a checkout's Go code between two commits, as a pass's reach reads it: the functions
// whose declaration changed, the package directories whose package-level declarations, files or non-Go files changed
// (every function of which counts as changed), the package directories whose test files changed (whose own tests a
// change reaches, coverage leaving test code out), and the paths outside any package, which the record of what each
// lane reads decides (landing.CycleLanesReached).
type codeChanges struct {
	functions, packages, testPackages map[string]bool
	elsewhere                         []string
}

// changesSince reads what changed in the checkout at root between base and its HEAD.
func changesSince(ctx context.Context, root, base string) (codeChanges, error) {
	listed, err := gitauthority.Query(ctx, root, "diff", "--name-status", "--no-renames", base, "HEAD")
	if err != nil {
		return codeChanges{}, err
	}
	changes := codeChanges{functions: map[string]bool{}, packages: map[string]bool{}, testPackages: map[string]bool{}}
	for line := range strings.Lines(string(listed)) {
		status, path, found := strings.Cut(strings.TrimSpace(line), "\t")
		if !found {
			continue
		}
		directory := filepath.ToSlash(filepath.Dir(path))
		switch {
		case strings.HasSuffix(path, "_test.go"):
			changes.testPackages[directory] = true
		case strings.HasSuffix(path, ".go") && status == "M":
			before, err := gitauthority.Query(ctx, root, "show", base+":"+path)
			if err != nil {
				return codeChanges{}, err
			}
			after, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(path)))
			if err != nil {
				return codeChanges{}, err
			}
			changed, packageLevel, err := changedDeclarations(path, before, after)
			if err != nil {
				return codeChanges{}, err
			}
			for _, key := range changed {
				changes.functions[key] = true
			}
			if packageLevel {
				changes.packages[directory] = true
			}
		case strings.HasSuffix(path, ".go") || goPackageDirectory(root, directory):
			changes.packages[directory] = true
		default:
			changes.elsewhere = append(changes.elsewhere, path)
		}
	}
	return changes, nil
}

// goPackageDirectory says the directory of the checkout at root holds Go source, whose non-Go files (a kernel, an
// embedded asset) its code may read.
func goPackageDirectory(root, directory string) bool {
	matches, _ := filepath.Glob(filepath.Join(root, filepath.FromSlash(directory), "*.go"))
	return len(matches) > 0
}

// changedDeclarations are the functions of file whose declaration differs between before and after, read as their
// tokens so comments and layout change nothing, and whether a declaration that is no function (a type, a variable, a
// constant, init) differs.
func changedDeclarations(file string, before, after []byte) (functions []string, packageLevel bool, err error) {
	read := func(source []byte) (map[string]string, []string, error) {
		fset := token.NewFileSet()
		parsed, err := parser.ParseFile(fset, file, source, parser.SkipObjectResolution)
		if err != nil {
			return nil, nil, err
		}
		functions, others := map[string]string{}, []string(nil)
		for _, declaration := range parsed.Decls {
			tokens := declarationTokens(fset, source, declaration)
			function, isFunction := declaration.(*ast.FuncDecl)
			if isFunction && function.Name.Name != "init" {
				functions[functionKey(file, function)] = tokens
				continue
			}
			if general, isGeneral := declaration.(*ast.GenDecl); !isGeneral || general.Tok != token.IMPORT {
				others = append(others, tokens)
			}
		}
		slices.Sort(others)
		return functions, others, nil
	}
	old, oldOthers, err := read(before)
	if err != nil {
		return nil, false, err
	}
	now, nowOthers, err := read(after)
	if err != nil {
		return nil, false, err
	}
	for key, text := range now {
		if old[key] != text {
			functions = append(functions, key)
		}
	}
	for key := range old {
		if _, kept := now[key]; !kept {
			functions = append(functions, key)
		}
	}
	return functions, !slices.Equal(oldOthers, nowOthers), nil
}

// declarationTokens is a declaration of source as its tokens, a space between each, without its comments or layout.
func declarationTokens(fset *token.FileSet, source []byte, declaration ast.Decl) string {
	from, to := fset.Position(declaration.Pos()).Offset, fset.Position(declaration.End()).Offset
	text := source[from:to]
	var scan scanner.Scanner
	scan.Init(token.NewFileSet().AddFile("", -1, len(text)), text, nil, 0)
	var tokens []string
	for {
		_, kind, literal := scan.Scan()
		if kind == token.EOF {
			break
		}
		// The scanner inserts a semicolon where a line ends; a declaration laid out on more lines reads the same.
		if kind == token.SEMICOLON && literal == "\n" {
			continue
		}
		if literal == "" {
			literal = kind.String()
		}
		tokens = append(tokens, literal)
	}
	return strings.Join(tokens, " ")
}

// testSpawns says the test named in the package directory pkg of the checkout at root starts a process, by its own
// body or a function of its package's test files it reaches by name: exec.Command, exec.CommandContext,
// os.StartProcess or processcontrol's Run, Start or StartDetached. The code such a process runs is not in the test's
// coverage, so its passes are judged by package reach as before.
func testSpawns(root, pkg, test string) bool {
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

// machineIdentity names the machine a pass ran on as its tests see it: the GPU driver's version and each GPU's model,
// read from the driver's own report; empty where the machine has none, and a pass then holds only on a machine that
// has none either.
func machineIdentity() string {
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

// reachStillHolds says a pass of test in the package directory pkg, whose reach is reach, holds across changes: no
// function it executed changed, no package it executed code of changed beyond its functions, no test file of its own
// package changed, it ran on this machine and started no process; the paths outside any package are left to the
// lane's reads (elsewhere, answered by the caller).
func reachStillHolds(reach plan.ExecutedReach, pkg, machine string, changes codeChanges) bool {
	if reach.Spawns || reach.Machine != machine || changes.testPackages[strings.TrimPrefix(pkg, "./")] {
		return false
	}
	for _, function := range reach.Functions {
		file, _, _ := strings.Cut(function, " ")
		if changes.functions[function] || changes.packages[filepath.ToSlash(filepath.Dir(file))] {
			return false
		}
	}
	return true
}
