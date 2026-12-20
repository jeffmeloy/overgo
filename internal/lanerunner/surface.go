package lanerunner

import (
	"fmt"
	"go/ast"
	"maps"
	"path"
	"slices"
	"strings"

	"overgo/internal/gomodule"
	"overgo/internal/gosource"
	"overgo/internal/gosyntax"
)

// The contract a runner and its sweep pass between them: the runner starts the sweep with the file that names the
// commit due and with its pin, and the sweep reads them (plan.LanesDueEnvironment, plan.LanesPinnedEnvironment). A
// command's code that names either is its side of the runner, and the surface is read from there.
const contractPackage = "internal/plan"

var contractNames = []string{"LanesDueEnvironment", "LanesPinnedEnvironment"}

// declaration is one package-level declaration of a command: a function or method, a type, a variable or a constant.
type declaration struct {
	file string
	node ast.Node
	// kind is the declaration's: declaredType's methods are reached with it, and alwaysRun runs in every process.
	kind int
}

const (
	declaredName = iota
	declaredType
	alwaysRun
)

// commandSyntax is a command package's declarations by name, a method's by its receiver and name
// (gosyntax.FunctionName), its methods by their bare names and its files' syntax by file name.
type commandSyntax struct {
	declared map[string]declaration
	methods  map[string][]string
	files    map[string]*ast.File
	// contract is the name each file imports the contract's package under.
	contract map[string]string
}

// commandSurface names the Go files of the command package cmd that are the lanes' runner: the file that declares
// main, and the file of every declaration that leads to the contract or is reached from one that does. The rest are
// the command's other modes, which a pinned sweep runs on through (SQA-930: every file of cmd/validate and cmd/loop had
// counted, and an edit to a parity or a report stopped a sweep hours long as a runner change).
//
// The reading is of syntax, and errs toward the runner. A name is read wherever an identifier of the package's own
// scope spells it, a selector by name only when looking for callers of the contract. In the other
// direction a type brings all its methods, even implicit interface calls, without also bringing unrelated types'
// methods of the same name (SQA-936). An init function, a blank variable and a variable whose initializer
// calls into the package run in every process. What leads to the contract is every declaration that reads, by those terms, one that does. In the file
// that declares main, the dispatch, a branch that leads to nothing of the runner is another mode's and is not
// followed; a function elsewhere that leads to the contract is the runner's whole. A command in which nothing names
// the contract cannot be bound, and its sweep yields.
func commandSurface(root string, cmd gosource.Package) (map[string]bool, error) {
	syntax, err := readCommand(root, cmd)
	if err != nil {
		return nil, err
	}
	entry, found := syntax.declared["main"]
	if !found {
		return nil, fmt.Errorf("cannot bind the lane runner in %s: it declares no main", cmd.ImportPath)
	}
	// reads are each declaration's readings and readers its readers. A type's declaration reads none of its methods,
	// so who names a type leads nowhere by that.
	reads, readers, leading := map[string][]string{}, map[string][]string{}, map[string]bool{}
	var lead func(key string)
	lead = func(key string) {
		if leading[key] {
			return
		}
		leading[key] = true
		for _, reader := range readers[key] {
			lead(reader)
		}
	}
	var named []string
	for key, declared := range syntax.declared {
		read, contract := syntax.reads(declared.file, declared.node, nil)
		reads[key] = read
		for _, name := range read {
			readers[name] = append(readers[name], key)
		}
		if contract {
			named = append(named, key)
		}
	}
	if len(named) == 0 {
		return nil, fmt.Errorf("cannot bind the lane runner in %s: nothing in it names the runner's contract", cmd.ImportPath)
	}
	for _, key := range named {
		lead(key)
	}
	surface, reached := map[string]bool{entry.file: true}, map[string]bool{}
	var reach func(key string)
	reach = func(key string) {
		declared := syntax.declared[key]
		if reached[key] {
			return
		}
		reached[key], surface[declared.file] = true, true
		follow := reads[key]
		if leading[key] && declared.file == entry.file {
			follow, _ = syntax.reads(declared.file, declared.node, syntax.otherModes(declared, leading))
		}
		for _, name := range follow {
			// The receiver type brings its methods. A bare selector such as flags.String
			// cannot by itself make every String method part of the sweep.
			if !strings.Contains(name, ".") {
				reach(name)
			}
		}
		if declared.kind == declaredType {
			for method := range syntax.declared {
				if owner, _, isMethod := strings.Cut(method, "."); isMethod && owner == key {
					reach(method)
				}
			}
		}
	}
	for key, declared := range syntax.declared {
		if leading[key] || declared.kind == alwaysRun || syntax.initializes(declared) {
			reach(key)
		}
	}
	return surface, nil
}

// initializes says a variable's initializer calls a function of the package or a function it spells out, which then
// runs as every process of the command starts, the runner's too; a function it only names or wraps runs when read.
func (syntax commandSyntax) initializes(declared declaration) (calls bool) {
	spec, isValue := declared.node.(*ast.ValueSpec)
	if !isValue {
		return false
	}
	ast.Inspect(spec, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.FuncLit:
			return false
		case *ast.CallExpr:
			called := ast.Unparen(typed.Fun)
			name, isName := called.(*ast.Ident)
			_, spelled := called.(*ast.FuncLit)
			if isName {
				_, spelled = syntax.declared[name.Name].node.(*ast.FuncDecl)
			}
			calls = calls || spelled
		}
		return !calls
	})
	return calls
}

// readCommand parses the Go files a build of cmd compiles and gathers its package-level declarations. The command's
// folder is its import path under the module's, as the build's files are named (gosource.BuildFiles), and not the way
// from root to the folder go list names: a sweep names its checkout "." and go list names the folder from the file
// system's root, and no way leads from the one to the other (SQA-930).
func readCommand(root string, cmd gosource.Package) (commandSyntax, error) {
	module := gomodule.Declared(root)
	directory, inside := strings.CutPrefix(cmd.ImportPath, module+"/")
	if !inside {
		return commandSyntax{}, fmt.Errorf("%s is no package of the module %q at %s", cmd.ImportPath, module, root)
	}
	relatives := make([]string, len(cmd.GoFiles))
	for index, name := range cmd.GoFiles {
		relatives[index] = path.Join(directory, name)
	}
	snapshot, err := gosyntax.LoadGo(root, relatives)
	if err != nil {
		return commandSyntax{}, err
	}
	syntax := commandSyntax{declared: map[string]declaration{}, methods: map[string][]string{}, files: map[string]*ast.File{}, contract: map[string]string{}}
	contract := module + "/" + contractPackage
	for _, file := range snapshot.Files {
		parsed, err := file.Syntax()
		if err != nil {
			return commandSyntax{}, err
		}
		name := path.Base(file.Path)
		syntax.files[name] = parsed
		for _, imported := range parsed.Imports {
			if gosyntax.ImportPath(imported) != contract {
				continue
			}
			syntax.contract[name] = path.Base(contractPackage)
			if imported.Name != nil {
				syntax.contract[name] = imported.Name.Name
			}
		}
		for index, general := range parsed.Decls {
			// An init function and a blank variable have no name to be read by and run in every process.
			unnamed := fmt.Sprintf("%s %d", name, index)
			switch typed := general.(type) {
			case *ast.FuncDecl:
				key := gosyntax.FunctionName(typed)
				switch {
				case typed.Recv != nil:
					syntax.methods[typed.Name.Name] = append(syntax.methods[typed.Name.Name], key)
					syntax.declared[key] = declaration{file: name, node: typed}
				case key == "init":
					syntax.declared[unnamed] = declaration{file: name, node: typed, kind: alwaysRun}
				default:
					syntax.declared[key] = declaration{file: name, node: typed}
				}
			case *ast.GenDecl:
				for _, spec := range typed.Specs {
					switch spec := spec.(type) {
					case *ast.TypeSpec:
						syntax.declared[spec.Name.Name] = declaration{file: name, node: spec, kind: declaredType}
					case *ast.ValueSpec:
						for _, identifier := range spec.Names {
							if identifier.Name == "_" {
								syntax.declared[unnamed] = declaration{file: name, node: spec, kind: alwaysRun}
								continue
							}
							syntax.declared[identifier.Name] = declaration{file: name, node: spec}
						}
					}
				}
			}
		}
	}
	return syntax, nil
}

// reads are the package's declarations the syntax under node, in file, reads, outside the subtrees left names, and
// whether it names the contract.
func (syntax commandSyntax) reads(file string, node ast.Node, left map[ast.Node]bool) (read []string, contract bool) {
	scope, selected, seen := syntax.files[file].Scope, map[*ast.Ident]bool{}, map[string]bool{}
	ast.Inspect(node, func(node ast.Node) bool {
		if left[node] {
			return false
		}
		switch typed := node.(type) {
		case *ast.KeyValueExpr:
			// A package function cannot be a map key. In {run: ...} it is a field name.
			if key, ok := typed.Key.(*ast.Ident); ok {
				if _, function := syntax.declared[key.Name].node.(*ast.FuncDecl); function {
					selected[key] = true
				}
			}
		case *ast.SelectorExpr:
			selected[typed.Sel] = true
			if qualifier, isName := typed.X.(*ast.Ident); isName && qualifier.Name == syntax.contract[file] && slices.Contains(contractNames, typed.Sel.Name) {
				contract = true
			}
			for _, method := range syntax.methods[typed.Sel.Name] {
				seen[method] = true
			}
		case *ast.Ident:
			// An identifier the file's parse left unresolved is declared in another file of the package, and one it
			// resolved to the file's own scope is declared in this one; any other is a local of the same spelling.
			if _, declared := syntax.declared[typed.Name]; declared && !selected[typed] && (typed.Obj == nil || scope.Lookup(typed.Name) == typed.Obj) {
				seen[typed.Name] = true
			}
		}
		return true
	})
	return slices.Sorted(maps.Keys(seen)), contract
}

// otherModes are the branches of a dispatching declaration, the bodies of its if statements and the clauses of its
// switches and selects, that lead to nothing of the runner: neither the contract nor a declaration that leads to it.
func (syntax commandSyntax) otherModes(dispatch declaration, leading map[string]bool) map[ast.Node]bool {
	other := map[ast.Node]bool{}
	judge := func(branch ast.Node) {
		read, contract := syntax.reads(dispatch.file, branch, nil)
		other[branch] = !contract && !slices.ContainsFunc(read, func(name string) bool { return leading[name] })
	}
	ast.Inspect(dispatch.node, func(node ast.Node) bool {
		switch typed := node.(type) {
		case *ast.IfStmt:
			judge(typed.Body)
			if otherwise, isBlock := typed.Else.(*ast.BlockStmt); isBlock {
				judge(otherwise)
			}
		case *ast.CaseClause, *ast.CommClause:
			judge(typed)
		}
		return true
	})
	return other
}
