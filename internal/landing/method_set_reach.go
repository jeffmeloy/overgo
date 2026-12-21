package landing

import (
	"cmp"
	"context"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"

	"overgo/internal/gomodule"
	"overgo/internal/gosource"
	"overgo/internal/plan"
)

// A method added to or removed from a type, or whose signature changed, changes the type's method set, which the Go
// specification lets reach code whose own text did not change through these constructs alone:
//
//   - a type assertion, or a type switch case, whose type is an interface declaring the method, a literal or a named
//     one or one embedding it, which now holds or fails for the type's values (methodSetUsers marks the function holding
//     it, wherever it is, as nameUsers marks what names a changed name);
//   - reflection's lookup or count of methods (reflect's MethodByName, Method, NumMethod), which sees every exported
//     method: the module's call is marked where it is; one of the standard library or a dependency is reached as their
//     assertions are, but a count of an interface's own methods (interfaceCounts: encoding/asn1's);
//   - an assertion of the standard library or a dependency, which asks for an interface it declares (fmt for a Stringer,
//     errors for Unwrap), and which the module's code reaches by handing it the type's values: the type changes then, as
//     a change to its declaration does, so what names it, what makes its values among it, is owed (askedAbroad);
//   - a selector whose method is promoted through an embedded field: the type's own method now shadows the promoted one,
//     or the type's embedders gain, lose or shadow it at their depth (Selectors). Mark the selectors of that name
//     where promotion is possible (promotes), including calls through an interface whose package
//     need not import the concrete type.
//
// A conversion or an assignment to an interface, and a generic constraint, are checked as the program compiles: a
// change that lets one stand that did not, or breaks one that did, changes code whose text changed with it.

// methodSets are the methods the Go source declares, by receiver type and name (plan.FunctionKey's), each as
// the types of its receiver, parameters and results, which decide what a type's method set holds and which interfaces
// it satisfies whatever its body or the names of its parameters; and the file's package name.
func methodSets(file string, source []byte) (methods map[string]string, pkg string, err error) {
	methods = map[string]string{}
	fset := token.NewFileSet()
	parsed, err := parser.ParseFile(fset, file, source, parser.SkipObjectResolution)
	if err != nil {
		return nil, "", err
	}
	pkg = parsed.Name.Name
	for _, declaration := range parsed.Decls {
		function, isFunction := declaration.(*ast.FuncDecl)
		if !isFunction || function.Recv == nil {
			continue
		}
		var signature []string
		for _, fields := range []*ast.FieldList{function.Recv, function.Type.Params, function.Type.Results} {
			for _, field := range fieldsOf(fields) {
				for range max(1, len(field.Names)) {
					signature = append(signature, declarationTokens(fset, source, field.Type))
				}
			}
			signature = append(signature, "|")
		}
		_, name, _ := strings.Cut(plan.FunctionKey(file, function), " ")
		methods[name] = strings.Join(signature, " ")
	}
	return methods, pkg, nil
}

// fieldsOf are the fields of a list that may be absent.
func fieldsOf(fields *ast.FieldList) []*ast.Field {
	if fields == nil {
		return nil
	}
	return fields.List
}

// methodSetChanges finds methods that changed on types an earlier execution could hold.
// A new defined type reaches its constructors and embedders by name. An alias may
// name an old type, and a declaration can move between files or vary by build.
func methodSetChanges(base, tree treeAt, before, after map[string]map[string]string, named map[string][]string) (map[string][]string, error) {
	changed := map[string][]string{}
	for directory, now := range after {
		old := before[directory]
		var fresh map[string]bool
		for name, signature := range now {
			if old[name] == signature {
				continue
			}
			receiver, _, _ := strings.Cut(name, ".")
			if fresh == nil && slices.Contains(named[directory], receiver) {
				fresh = map[string]bool{}
				current, err := tree.packageTypes(directory)
				if err != nil {
					return nil, err
				}
				for _, spec := range current {
					alias := spec.Assign.IsValid()
					defined, seen := fresh[spec.Name.Name]
					fresh[spec.Name.Name] = !alias && (!seen || defined)
				}
				prior, err := base.packageTypes(directory)
				if err != nil {
					return nil, err
				}
				for _, spec := range prior {
					delete(fresh, spec.Name.Name)
				}
			}
			if !fresh[receiver] {
				changed[directory] = append(changed[directory], name)
			}
		}
		for name := range old {
			if _, kept := now[name]; !kept {
				changed[directory] = append(changed[directory], name)
			}
		}
	}
	return changed, nil
}

// methodSetUsers marks in c what a change to the method sets of changed (methodSetChanges) reaches, in the module at
// tree: the functions whose type assertions, type switches or reflective lookups ask for an interface declaring a
// changed method, as usersIn marks what names a changed name, the declarations that ask for one changing their names in
// turn (named); selectors that may have changed through promotion; and the receiver types whose change reaches
// dependencies (askedAbroad), as changed names (named). Unexported methods are local to their package.
func (c codeChanges) methodSetUsers(tree treeAt, module string, changed map[string][]string, named map[string][]string, packages map[string]string) (packageLevel []string, err error) {
	// asked are the changed methods by identity: an exported one's name, an unexported one's directory and name.
	asked, words := map[string]bool{}, map[string]bool{}
	promoted := map[string][]promotion{}
	exported := false
	for directory, methods := range changed {
		for _, method := range methods {
			receiver, name, _ := strings.Cut(method, ".")
			asked[methodIdentity(directory, name)], words[name] = true, true
			exported = exported || token.IsExported(name)
			embedded, err := kept(tree, func(reads *treeReads) map[string]treeRead[promotion] { return reads.promotion }, module+"\x00"+directory+"\x00"+receiver, func() (promotion, error) {
				return promotes(tree, module, directory, receiver)
			})
			if err != nil {
				return nil, err
			}
			if embedded.owner != "" || len(embedded.tests) > 0 {
				key := methodIdentity(directory, name)
				promoted[key] = append(promoted[key], embedded)
			}
			if token.IsExported(name) {
				abroad, err := askedAbroad(tree)
				if err != nil {
					return nil, err
				}
				if (abroad.enumerates || abroad.names[name]) && !slices.Contains(named[directory], receiver) {
					named[directory] = append(named[directory], receiver)
				}
			}
		}
	}
	interfaces := map[string]map[string]bool{}
	for key := range promoted {
		interfaces[key] = map[string]bool{}
	}
	declaring, err := declaringInterfaces(tree, module, asked, slices.Collect(maps.Keys(words)), interfaces)
	if err != nil {
		return nil, err
	}
	for _, names := range declaring {
		for name := range names {
			words[name] = true
		}
	}
	for _, word := range reflectiveLookups {
		words[word] = exported
	}
	words["error"] = asked["Error"]
	var listed []string
	for word, held := range words {
		if held {
			listed = append(listed, word)
		}
	}
	helpers := testHelpers{}
	var lookupErr error
	err = eachGoFileHolding(tree, "-w", listed, func(file string, parsed *ast.File) {
		directory := path.Dir(file)
		imports := moduleImports(parsed, module)
		asks := func(nodes ...ast.Node) bool {
			found := false
			local := map[string]bool{}
			for _, node := range nodes {
				ast.Inspect(node, func(node ast.Node) bool {
					switch typed := node.(type) {
					case *ast.TypeSpec:
						if face, isInterface := typed.Type.(*ast.InterfaceType); isInterface && declares(face, directory, imports, asked, declaring, local) {
							local[typed.Name.Name] = true
						}
					case *ast.TypeAssertExpr:
						found = found || typed.Type != nil && asking(typed.Type, directory, imports, asked, declaring, local)
					case *ast.SelectorExpr:
						key := methodIdentity(directory, typed.Sel.Name)
						for _, via := range promoted[key] {
							if found || lookupErr != nil {
								break
							}
							found, lookupErr = via.reaches(tree, module, file, packages, interfaces[key], key == "Error")
						}
					case *ast.CaseClause:
						found = found || slices.ContainsFunc(typed.List, func(expression ast.Expr) bool {
							return asking(expression, directory, imports, asked, declaring, local)
						})
					case *ast.CallExpr:
						found = found || exported && looksUpMethods(typed, parsed, asked)
					}
					return !found
				})
			}
			return found
		}
		follow, level := c.usersIn(file, parsed, asks, func(names ...string) { helpers.add(directory, names...) })
		if level {
			packageLevel = append(packageLevel, file)
		}
		if len(follow) > 0 {
			named[directory] = append(named[directory], follow...)
			packages[directory] = cmp.Or(packages[directory], parsed.Name.Name)
		}
	})
	if err != nil {
		return nil, err
	}
	if lookupErr != nil {
		return nil, lookupErr
	}
	return packageLevel, c.owe(tree, helpers)
}

// methodIdentity is what names a method among interfaces: an exported one's name, which any package's interface may
// declare, and an unexported one's directory and name, which only its own package's may.
func methodIdentity(directory, name string) string {
	if token.IsExported(name) {
		return name
	}
	return directory + " " + name
}

// reflectiveLookups are reflect's methods that look a type's methods up by name or by index, or count them, which see
// every exported method.
var reflectiveLookups = []string{"MethodByName", "Method", "NumMethod"}

// looksUpMethods says call, in file, is a reflective lookup of an asked method (reflectiveLookups): MethodByName of a
// literal asked name or of a computed one; Method and NumMethod in a file that imports reflect.
func looksUpMethods(call *ast.CallExpr, file *ast.File, asked map[string]bool) bool {
	selector, isSelector := call.Fun.(*ast.SelectorExpr)
	if !isSelector || !slices.Contains(reflectiveLookups, selector.Sel.Name) {
		return false
	}
	if selector.Sel.Name != "MethodByName" {
		return slices.ContainsFunc(file.Imports, func(spec *ast.ImportSpec) bool { return spec.Path.Value == `"reflect"` })
	}
	name, literal := lookedUpName(call)
	return !literal || asked[name]
}

// interfaceCounts adds to counted the calls of NumMethod on the right of conjunction that count an interface type's
// methods: the left side holds, as one of its conjuncts, that the Kind of the value counted, or of the value whose
// Type is counted, is reflect.Interface. An interface's methods are the ones it declares, which no other type's method
// set moves (encoding/asn1 asks so whether a field takes any value).
func interfaceCounts(conjunction *ast.BinaryExpr, counted map[*ast.CallExpr]bool) {
	if conjunction.Op != token.LAND {
		return
	}
	interfaces := map[string]bool{}
	for pending := []ast.Expr{conjunction.X}; len(pending) > 0; pending = pending[1:] {
		held, isBinary := ast.Unparen(pending[0]).(*ast.BinaryExpr)
		switch {
		case !isBinary:
		case held.Op == token.LAND:
			pending = append(pending, held.X, held.Y)
		case held.Op == token.EQL:
			for _, sides := range [][2]ast.Expr{{held.X, held.Y}, {held.Y, held.X}} {
				kind, isCall := sides[0].(*ast.CallExpr)
				if !isCall || len(kind.Args) != 0 || types.ExprString(sides[1]) != "reflect.Interface" {
					continue
				}
				if selector, isSelector := kind.Fun.(*ast.SelectorExpr); isSelector && selector.Sel.Name == "Kind" {
					interfaces[types.ExprString(selector.X)] = true
				}
			}
		}
	}
	ast.Inspect(conjunction.Y, func(node ast.Node) bool {
		call, isCall := node.(*ast.CallExpr)
		if !isCall || len(call.Args) != 0 {
			return true
		}
		if selector, isSelector := call.Fun.(*ast.SelectorExpr); isSelector && selector.Sel.Name == "NumMethod" {
			receiver := types.ExprString(selector.X)
			counted[call] = counted[call] || interfaces[receiver] || interfaces[strings.TrimSuffix(receiver, ".Type()")]
		}
		return true
	})
}

// lookedUpName is the method name a call of MethodByName spells as a literal, where it spells one.
func lookedUpName(call *ast.CallExpr) (string, bool) {
	selector, isSelector := call.Fun.(*ast.SelectorExpr)
	if !isSelector || selector.Sel.Name != "MethodByName" || len(call.Args) != 1 {
		return "", false
	}
	literal, isLiteral := call.Args[0].(*ast.BasicLit)
	if !isLiteral || literal.Kind != token.STRING {
		return "", false
	}
	name, err := strconv.Unquote(literal.Value)
	return name, err == nil
}

// moduleImports maps each name a file refers to a package of module by to the package's directory.
func moduleImports(file *ast.File, module string) map[string]string {
	directories := map[string]string{}
	for name, importPath := range importNames(file) {
		if directory, inModule := moduleDirectory(module, importPath); inModule {
			directories[name] = directory
		}
	}
	return directories
}

// asking says the type of an assertion or a type switch case, in a file of directory importing the module's packages
// as imports names them, is an interface declaring an asked method: a literal one (declares), a named one of declaring
// or of local (an interface its function declares), a generic one's instance, or error, which declares Error.
func asking(expression ast.Expr, directory string, imports map[string]string, asked map[string]bool, declaring map[string]map[string]bool, local map[string]bool) bool {
	switch typed := expression.(type) {
	case *ast.ParenExpr:
		return asking(typed.X, directory, imports, asked, declaring, local)
	case *ast.IndexExpr:
		return asking(typed.X, directory, imports, asked, declaring, local)
	case *ast.IndexListExpr:
		return asking(typed.X, directory, imports, asked, declaring, local)
	case *ast.InterfaceType:
		return declares(typed, directory, imports, asked, declaring, local)
	case *ast.Ident:
		return local[typed.Name] || declaring[directory][typed.Name] || typed.Name == "error" && asked["Error"]
	case *ast.SelectorExpr:
		packaged, isIdentifier := typed.X.(*ast.Ident)
		if !isIdentifier {
			return false
		}
		target, inModule := imports[packaged.Name]
		return inModule && declaring[target][typed.Sel.Name]
	}
	return false
}

// declares says an interface type of a file of directory declares an asked method: one of its methods, or one an
// interface it embeds declares (asking).
func declares(face *ast.InterfaceType, directory string, imports map[string]string, asked map[string]bool, declaring map[string]map[string]bool, local map[string]bool) bool {
	return slices.ContainsFunc(fieldsOf(face.Methods), func(field *ast.Field) bool {
		if len(field.Names) == 0 {
			return asking(field.Type, directory, imports, asked, declaring, local)
		}
		return slices.ContainsFunc(field.Names, func(name *ast.Ident) bool { return asked[methodIdentity(directory, name.Name)] })
	})
}

// declaringInterfaces are the module's named interfaces at tree that declare an asked method, by directory and name:
// those whose methods hold one, and those embedding one that does, in turn, found among the files that name a method
// or an interface found (eachGoFileHolding). Also keep the packages declaring each method,
// including in anonymous interfaces. A caller can receive one through another package.
func declaringInterfaces(tree treeAt, module string, asked map[string]bool, words []string, interfaces map[string]map[string]bool) (map[string]map[string]bool, error) {
	declaring := map[string]map[string]bool{}
	for len(words) > 0 {
		var found []string
		err := eachGoFileHolding(tree, "-w", words, func(file string, parsed *ast.File) {
			directory, imports := path.Dir(file), moduleImports(parsed, module)
			if len(interfaces) != 0 {
				for node := range ast.Preorder(parsed) {
					if face, ok := node.(*ast.InterfaceType); ok {
						interfaceMethods(face, func(name string) {
							if paths := interfaces[methodIdentity(directory, name)]; paths != nil {
								paths[path.Join(module, directory)] = true
							}
						})
					}
				}
			}
			for _, declaration := range parsed.Decls {
				general, isGeneral := declaration.(*ast.GenDecl)
				if !isGeneral || general.Tok != token.TYPE {
					continue
				}
				for _, spec := range general.Specs {
					typed := spec.(*ast.TypeSpec)
					face, isInterface := typed.Type.(*ast.InterfaceType)
					if !isInterface || declaring[directory][typed.Name.Name] || !declares(face, directory, imports, asked, declaring, nil) {
						continue
					}
					if declaring[directory] == nil {
						declaring[directory] = map[string]bool{}
					}
					declaring[directory][typed.Name.Name] = true
					found = append(found, typed.Name.Name)
				}
			}
		})
		if err != nil {
			return nil, err
		}
		words = found
		interfaces = nil // Only the first pass looks for method names.
	}
	return declaring, nil
}

// interfaceMethods visits the methods declared directly by face.
func interfaceMethods(face *ast.InterfaceType, visit func(string)) {
	for _, field := range fieldsOf(face.Methods) {
		for _, name := range field.Names {
			visit(name.Name)
		}
	}
}

// packageTypes lists production type declarations across all builds of a package.
func (tree treeAt) packageTypes(directory string) ([]*ast.TypeSpec, error) {
	files, err := tree.goFiles(directory)
	if err != nil {
		return nil, err
	}
	files = slices.DeleteFunc(slices.Clone(files), func(file string) bool { return strings.HasSuffix(file, "_test.go") })
	if err := tree.prefetch(files); err != nil {
		return nil, err
	}
	var specs []*ast.TypeSpec
	for _, file := range files {
		parsed, err := tree.syntax(file)
		if err != nil {
			return nil, err
		}
		for _, declaration := range parsed.Decls {
			general, isGeneral := declaration.(*ast.GenDecl)
			if !isGeneral || general.Tok != token.TYPE {
				continue
			}
			for _, spec := range general.Specs {
				specs = append(specs, spec.(*ast.TypeSpec))
			}
		}
	}
	return specs, nil
}

// promotion scopes a selector to the packages that can use an embedded
// receiver. An embedding in a test file can affect only that test binary.
type promotion struct {
	owner string
	tests map[string]bool
}

func (p promotion) reaches(tree treeAt, module, file string, packages map[string]string, interfaces map[string]bool, builtin bool) (bool, error) {
	directory, test := path.Dir(file), strings.HasSuffix(file, "_test.go")
	if directory == p.owner || test && p.tests[directory] {
		return true, nil
	}
	// A test stub can reach a production helper through an interface, but it
	// cannot be passed to a package absent from the embedding test's binary.
	if p.owner == "" && (test || len(interfaces) == 0 && !builtin) {
		return false, nil
	}
	caller := path.Join(module, directory)
	for _, tags := range laneBuildContexts(tree.ctx) {
		if p.owner == "" && !p.tests[directory] {
			linked := false
			for owner := range p.tests {
				deps, err := tree.closure(owner, true, tags)
				if err != nil {
					return false, err
				}
				if deps[caller] {
					linked = true
					break
				}
			}
			if !linked {
				continue
			}
		}
		if builtin || interfaces[caller] {
			return true, nil
		}
		links, err := tree.closure(directory, test, tags)
		if err != nil {
			return false, err
		}
		if p.owner != "" && packages[p.owner] != "main" && links[path.Join(module, p.owner)] {
			return true, nil
		}
		for face := range interfaces {
			if links[face] {
				return true, nil
			}
		}
	}
	return false, nil
}

// promotes finds embeddings or aliases of a receiver, including a
// receiver whose own method may shadow a promoted one.
func promotes(tree treeAt, module, directory, receiver string) (promotion, error) {
	specs, err := tree.packageTypes(directory)
	if err != nil {
		return promotion{}, err
	}
	production := promotion{owner: directory}
	declared := false
	for _, typed := range specs {
		if typed.Name.Name != receiver {
			continue
		}
		declared = true
		switch underlying := typed.Type.(type) {
		case *ast.StructType:
			if slices.ContainsFunc(fieldsOf(underlying.Fields), func(field *ast.Field) bool { return len(field.Names) == 0 }) {
				return production, nil
			}
		case *ast.Ident, *ast.SelectorExpr, *ast.IndexExpr, *ast.IndexListExpr, *ast.ParenExpr:
			if identifier, isIdentifier := underlying.(*ast.Ident); !isIdentifier || !universeType(identifier.Name) {
				return production, nil
			}
		}
	}
	if !declared {
		return production, nil
	}
	var scope promotion
	err = eachGoFileHolding(tree, "-w", []string{receiver}, func(file string, parsed *ast.File) {
		if scope.owner != "" {
			return
		}
		embedded := false
		imports := moduleImports(parsed, module)
		namesReceiver := func(name ast.Expr) bool {
			for {
				switch typed := ast.Unparen(name).(type) {
				case *ast.StarExpr:
					name = typed.X
				case *ast.IndexExpr:
					name = typed.X
				case *ast.IndexListExpr:
					name = typed.X
				case *ast.Ident:
					return (path.Dir(file) == directory || imports["."] == directory) && typed.Name == receiver
				case *ast.SelectorExpr:
					packaged, isIdentifier := typed.X.(*ast.Ident)
					return isIdentifier && imports[packaged.Name] == directory && typed.Sel.Name == receiver
				default:
					return false
				}
			}
		}
		ast.Inspect(parsed, func(node ast.Node) bool {
			if embedded {
				return false
			}
			switch spec := node.(type) {
			case *ast.TypeSpec:
				embedded = spec.Assign.IsValid() && namesReceiver(spec.Type)
			case *ast.StructType:
				embedded = slices.ContainsFunc(fieldsOf(spec.Fields), func(field *ast.Field) bool {
					return len(field.Names) == 0 && namesReceiver(field.Type)
				})
			}
			return !embedded
		})
		if !embedded {
			return
		}
		if !strings.HasSuffix(file, "_test.go") {
			scope = production
			return
		}
		if scope.tests == nil {
			scope.tests = map[string]bool{}
		}
		scope.tests[path.Dir(file)] = true
	})
	return scope, err
}

// universeType says name is a type the language declares, which has no fields to promote.
func universeType(name string) bool {
	_, isType := types.Universe.Lookup(name).(*types.TypeName)
	return isType
}

// methodsAbroad are the method names the packages outside the module that its builds link can ask for: those an
// interface of theirs declares, with error's Error; and whether one of them looks methods up or counts them by
// reflection, which sees every exported method (enumerates).
type methodsAbroad struct {
	names      map[string]bool
	enumerates bool
}

// abroad holds each tree root's methodsAbroad under its lanes' build contexts, read once a process.
var abroad sync.Map

// askedAbroad is what the packages outside the module at tree that a build of each of its lanes links, as the go
// command lists them with each lane's tags and their tests (laneBuildContexts), can ask of a method set
// (methodsAbroad), read from their sources once a process; where they cannot be read the error says so, and the
// changes are not read.
func askedAbroad(tree treeAt) (methodsAbroad, error) {
	contexts := laneBuildContexts(tree.ctx)
	key := fmt.Sprintf("%s %q", tree.root, contexts)
	// Listed apart from any one caller's context, as testingLinksIn's are, since every later caller reads what it gave.
	read, _ := abroad.LoadOrStore(key, sync.OnceValues(func() (methodsAbroad, error) {
		module := gomodule.Declared(tree.root)
		read := methodsAbroad{names: map[string]bool{"Error": true}}
		directories := map[string][]string{}
		for _, tags := range contexts {
			listed, err := gosource.ListGraph(context.Background(), tree.root, true, "-tags", strings.Join(tags, ","), "-test", "./...")
			if err != nil {
				return methodsAbroad{}, fmt.Errorf("listing what the module's builds link with tags %q: %w", tags, err)
			}
			for _, pkg := range listed {
				// reflect's own lookups are what the others call.
				if pkg.Module != nil && pkg.Module.Path == module || pkg.Dir == "" || pkg.ImportPath == "reflect" {
					continue
				}
				directories[pkg.Dir] = slices.Concat(pkg.GoFiles, pkg.CgoFiles)
			}
		}
		for directory, files := range directories {
			for _, name := range files {
				file := filepath.Join(directory, name)
				source, err := os.ReadFile(file)
				if err != nil {
					return methodsAbroad{}, fmt.Errorf("reading %s for the method sets it asks for: %w", file, err)
				}
				parsed, err := parser.ParseFile(token.NewFileSet(), file, source, parser.SkipObjectResolution)
				if err != nil {
					return methodsAbroad{}, fmt.Errorf("parsing %s for the method sets it asks for: %w", file, err)
				}
				counted := map[*ast.CallExpr]bool{}
				ast.Inspect(parsed, func(node ast.Node) bool {
					switch typed := node.(type) {
					case *ast.InterfaceType:
						interfaceMethods(typed, func(name string) { read.names[name] = true })
					case *ast.BinaryExpr:
						interfaceCounts(typed, counted)
					case *ast.CallExpr:
						// A lookup by a literal name asks for that method; any other sees them all, but a count of
						// an interface's own methods.
						if looksUpMethods(typed, parsed, nil) && !counted[typed] {
							if name, literal := lookedUpName(typed); literal {
								read.names[name] = true
							} else {
								read.enumerates = true
							}
						}
					}
					return true
				})
			}
		}
		return read, nil
	}))
	return read.(func() (methodsAbroad, error))()
}
