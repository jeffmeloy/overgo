package landing

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"go/ast"
	"go/build"
	"go/parser"
	"go/scanner"
	"go/token"
	"go/types"
	"io"
	"io/fs"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"overgo/internal/gitauthority"
	"overgo/internal/gosource"
	"overgo/internal/plan"
)

// codeChanges are what changed in a checkout's Go code between two commits, as a pass's reach reads it: the functions
// whose declaration changed, the package directories whose package-level declarations, files or non-Go files changed
// (every function of which counts as changed), the package directories whose test code changed beyond its tests' own
// functions (every test of which a change reaches, coverage leaving test code out), the tests whose own function alone
// changed (testEntries, by directory and name), the Go files whose edit reaches no package whole (narrow: a test file
// with the tests whose own functions it changed, and any Go file whose edit is only comments and layout, with none),
// every changed path, and the paths outside any package, which the record of what each lane reads decides
// (StillHolds).
type codeChanges struct {
	functions, packages, testPackages, testEntries map[string]bool
	narrow                                         map[string][]string
	paths, elsewhere                               []string
	// packageLevel are the paths of the changes that reach every function of their package (packages): a pass that
	// executed none of its functions is reached by them still where its test imports the package, which its lane's
	// package reach decides (SQA-667: a changed constant, variable or type of a package a test read without calling it
	// kept the test's pass current).
	packageLevel []string
}

// wholePaths are the changed paths that reach every test of a package: all but a Go file whose edit is narrower
// (narrow).
func (c codeChanges) wholePaths() []string {
	return slices.DeleteFunc(slices.Clone(c.paths), func(path string) bool {
		_, narrow := c.narrow[path]
		return narrow
	})
}

// silent says path is a Go file whose edit is only comments and layout, which changes no test.
func (c codeChanges) silent(path string) bool {
	tests, narrow := c.narrow[path]
	return narrow && len(tests) == 0
}

// treeAt is the checkout at root as the commit at holds it, or its working tree, where a landing's candidate stands,
// where at is empty; reads keeps what it has read of it, where the tree was made to keep it (newTreeAt).
type treeAt struct {
	ctx      context.Context
	root, at string
	reads    *treeReads
}

// treeReads is what has been read of a tree, each file, directory listing, set of test declarations and set of linked
// imports read once however many changed files and bases ask for it (SQA-686: each changed file had listed, read and
// parsed its test directory again, for each base, some 44 s of every working-tree judgment).
type treeReads struct {
	mu           sync.Mutex
	files        map[string]treeRead[[]byte]
	listings     map[string]treeRead[[]string]
	declarations map[string]treeRead[[]testDeclaration]
	linked       map[string]treeRead[map[string]bool]
}

// treeRead is one thing read of a tree and the error reading it gave.
type treeRead[T any] struct {
	value T
	err   error
}

// newTreeAt is the tree at root as the commit at holds it, its working tree where at is empty, keeping what is read of
// it.
func newTreeAt(ctx context.Context, root, at string) treeAt {
	return treeAt{ctx: ctx, root: root, at: at, reads: &treeReads{files: map[string]treeRead[[]byte]{}, listings: map[string]treeRead[[]string]{},
		declarations: map[string]treeRead[[]testDeclaration]{}, linked: map[string]treeRead[map[string]bool]{}}}
}

// kept is what read gives under key in reads, read once where the tree keeps its reads.
func kept[T any](tree treeAt, reads func(*treeReads) map[string]treeRead[T], key string, read func() (T, error)) (T, error) {
	if tree.reads == nil {
		return read()
	}
	tree.reads.mu.Lock()
	got, done := reads(tree.reads)[key]
	tree.reads.mu.Unlock()
	if !done {
		got.value, got.err = read()
		tree.reads.mu.Lock()
		reads(tree.reads)[key] = got
		tree.reads.mu.Unlock()
	}
	return got.value, got.err
}

// read is the file at the slash path of the tree.
func (tree treeAt) read(path string) ([]byte, error) {
	return kept(tree, func(reads *treeReads) map[string]treeRead[[]byte] { return reads.files }, path, func() ([]byte, error) {
		if tree.at == "" {
			return os.ReadFile(filepath.Join(tree.root, filepath.FromSlash(path)))
		}
		return gitauthority.Query(tree.ctx, tree.root, "show", tree.at+":"+path)
	})
}

// prefetch reads the files at the slash paths of a tree a commit holds in one git process (gitauthority.Objects), so
// each read of them after is kept; a path the commit lacks is read, when asked, as git says. The working tree reads its
// files from disk, and fetches nothing.
func (tree treeAt) prefetch(paths []string) error {
	if tree.at == "" || tree.reads == nil {
		return nil
	}
	tree.reads.mu.Lock()
	var names []string
	for _, path := range paths {
		if _, read := tree.reads.files[path]; !read {
			names = append(names, tree.at+":"+path)
		}
	}
	tree.reads.mu.Unlock()
	objects, err := gitauthority.Objects(tree.ctx, tree.root, names)
	if err != nil {
		return err
	}
	tree.reads.mu.Lock()
	defer tree.reads.mu.Unlock()
	for name, content := range objects {
		tree.reads.files[strings.TrimPrefix(name, tree.at+":")] = treeRead[[]byte]{value: content}
	}
	return nil
}

// goFiles are the slash paths of the Go files the tree holds in directory.
func (tree treeAt) goFiles(directory string) ([]string, error) {
	return kept(tree, func(reads *treeReads) map[string]treeRead[[]string] { return reads.listings }, directory, func() ([]string, error) {
		var listed []string
		if tree.at == "" {
			found, err := filepath.Glob(filepath.Join(tree.root, filepath.FromSlash(directory), "*.go"))
			for _, file := range found {
				listed = append(listed, path.Join(directory, filepath.Base(file)))
			}
			return listed, err
		}
		names, err := gitauthority.Query(tree.ctx, tree.root, "ls-tree", "--name-only", tree.at, directory+"/")
		for name := range strings.FieldsSeq(string(names)) {
			if strings.HasSuffix(name, ".go") {
				listed = append(listed, name)
			}
		}
		return listed, err
	})
}

// testFiles are the slash paths of the test files the tree holds in directory.
func (tree treeAt) testFiles(directory string) ([]string, error) {
	files, err := tree.goFiles(directory)
	return slices.DeleteFunc(slices.Clone(files), func(file string) bool { return !strings.HasSuffix(file, "_test.go") }), err
}

// buildContexts are the build tags the binaries of a change are built with, by the gate's checks and each lane: none,
// the cuda lane's, the cycle's lanes', and all the checks build at once (checkedTags).
var buildContexts = [][]string{nil, {cudaTag}, strings.Split(CycleTags, ","), strings.Split(checkedTags, ",")}

// linked are the import paths the binary of the package in directory links at the tree under tags, as go/build chooses
// its files by their names and build lines on this machine: the package's files', a test binary's test files' too
// (test), and testing's and what it imports (testingLinksIn).
func (tree treeAt) linked(directory string, test bool, tags []string) (map[string]bool, error) {
	key := fmt.Sprintf("%s %t %s", directory, test, strings.Join(tags, ","))
	return kept(tree, func(reads *treeReads) map[string]treeRead[map[string]bool] { return reads.linked }, key, func() (map[string]bool, error) {
		files, err := tree.goFiles(directory)
		if err != nil {
			return nil, err
		}
		context := build.Default
		context.BuildTags = tags
		context.JoinPath = path.Join
		context.OpenFile = func(name string) (io.ReadCloser, error) {
			source, err := tree.read(name)
			return io.NopCloser(bytes.NewReader(source)), err
		}
		links, err := testingLinksIn(tree.root)
		if err != nil {
			return nil, err
		}
		held := maps.Clone(links)
		for _, file := range files {
			if !test && strings.HasSuffix(file, "_test.go") {
				continue
			}
			if built, err := context.MatchFile(directory, path.Base(file)); err != nil || !built {
				if err != nil {
					return nil, err
				}
				continue
			}
			source, err := tree.read(file)
			if err != nil {
				return nil, err
			}
			parsed, err := parser.ParseFile(token.NewFileSet(), file, source, parser.ImportsOnly)
			if err != nil {
				return nil, err
			}
			for _, spec := range parsed.Imports {
				if quoted, err := strconv.Unquote(spec.Path.Value); err == nil {
					held[quoted] = true
				}
			}
		}
		return held, nil
	})
}

// linkedChanged says an edit of file that added or removed imports changes what a binary its directory builds into
// links: under some build the gate or a lane makes, a path the edit changed is linked at base and not at the tree, or the
// other way (linked), cgo's "C" always. An import the binary links anyway, through another file or testing, runs nothing
// it did not run (test-helper-reach); compared between the two trees, two files adding one import at once, or an import
// that a file this machine does not build held, change the binary (SQA-683: read in the tree alone, each file of two that
// added one import found the other holding it, and a _windows.go file's import read as linked on Linux).
func linkedChanged(base, tree treeAt, file string, imports []string) (bool, error) {
	directory, test := path.Dir(file), strings.HasSuffix(file, "_test.go")
	for _, tags := range buildContexts {
		before, err := base.linked(directory, test, tags)
		if err != nil {
			return true, err
		}
		after, err := tree.linked(directory, test, tags)
		if err != nil {
			return true, err
		}
		if slices.ContainsFunc(imports, func(importPath string) bool { return importPath == "C" || before[importPath] != after[importPath] }) {
			return true, nil
		}
	}
	return false, nil
}

// testingLinks holds, for each tree's root, the packages every test binary of the tree links (testingLinksIn), each
// listed once a process.
var testingLinks sync.Map

// testingLinksIn are the packages every test binary of the tree at root links, testing and what it imports, as the
// package graph lists them in that root (gosource.ListGraph): an import of one runs nothing a test binary did not run.
// They are listed in the tree's own root: listed in this process's folder, a fixture landing's test started go on this
// module, so go test kept each such test's package, and its cached pass, under the identity of the whole tree
// (SQA-721).
func testingLinksIn(root string) (map[string]bool, error) {
	links, _ := testingLinks.LoadOrStore(root, sync.OnceValues(func() (map[string]bool, error) {
		listed, err := gosource.ListGraph(context.Background(), root, false, "testing")
		if err != nil {
			return nil, err
		}
		links := map[string]bool{}
		for _, pkg := range listed {
			links[pkg.ImportPath] = true
			for _, dependency := range pkg.Deps {
				links[dependency] = true
			}
		}
		return links, nil
	}))
	return links.(func() (map[string]bool, error))()
}

// changesSince reads what changed in tree since base: up to its commit, or to its working tree.
func changesSince(tree treeAt, base string) (codeChanges, error) {
	arguments := []string{"diff", "--name-status", "--no-renames", base}
	if tree.at != "" {
		arguments = append(arguments, tree.at)
	}
	ctx, root := tree.ctx, tree.root
	baseTree := newTreeAt(ctx, root, base)
	listed, err := gitauthority.Query(ctx, root, arguments...)
	if err != nil {
		return codeChanges{}, err
	}
	changes := codeChanges{functions: map[string]bool{}, packages: map[string]bool{}, testPackages: map[string]bool{},
		testEntries: map[string]bool{}, narrow: map[string][]string{}}
	// The Go files the change touches are read from each commit in one process each, not one each (SQA-686).
	var touched []string
	for line := range strings.Lines(string(listed)) {
		if _, path, found := strings.Cut(strings.TrimSpace(line), "\t"); found && strings.HasSuffix(path, ".go") {
			touched = append(touched, path)
		}
	}
	if err := errors.Join(baseTree.prefetch(touched), tree.prefetch(touched)); err != nil {
		return codeChanges{}, err
	}
	// named are the package-level names changed in each package directory, and packages each directory's package name.
	named, packages := map[string][]string{}, map[string]string{}
	for line := range strings.Lines(string(listed)) {
		status, path, found := strings.Cut(strings.TrimSpace(line), "\t")
		if !found {
			continue
		}
		changes.paths = append(changes.paths, path)
		directory := filepath.ToSlash(filepath.Dir(path))
		// An added or deleted Go file is read as a changed one against an empty file for the side that lacks it, so a
		// file of comments and a package clause reaches nothing, and its functions, helpers, declarations, imports and
		// directives reach what a change to them would (SQA-666).
		sides := func() (before, after []byte, err error) {
			if status != "A" {
				if before, err = baseTree.read(path); err != nil {
					return nil, nil, err
				}
			}
			if status != "D" {
				after, err = tree.read(path)
			}
			return before, after, err
		}
		read := status == "M" || status == "A" || status == "D"
		switch {
		case strings.HasSuffix(path, "_test.go") && read:
			before, after, err := sides()
			if err != nil {
				return codeChanges{}, err
			}
			tests, whole, err := changedTests(baseTree, tree, path, before, after)
			if err != nil {
				return codeChanges{}, err
			}
			if whole {
				changes.testPackages[directory] = true
				continue
			}
			changes.narrow[path] = tests
			for _, test := range tests {
				changes.testEntries[directory+" "+test] = true
			}
		case strings.HasSuffix(path, "_test.go"):
			changes.testPackages[directory] = true
		case strings.HasSuffix(path, ".go") && read:
			before, after, err := sides()
			if err != nil {
				return codeChanges{}, err
			}
			changed, names, imports, packageLevel, err := changedDeclarations(path, before, after)
			if err != nil {
				return codeChanges{}, err
			}
			if len(imports) > 0 && !packageLevel {
				if packageLevel, err = linkedChanged(baseTree, tree, path, imports); err != nil {
					return codeChanges{}, err
				}
			}
			if len(changed) == 0 && len(names) == 0 && !packageLevel {
				changes.narrow[path] = nil
			}
			for _, key := range changed {
				changes.functions[key] = true
			}
			if packageLevel {
				changes.packages[directory] = true
				changes.packageLevel = append(changes.packageLevel, path)
			}
			named[directory] = append(named[directory], names...)
			if len(names) > 0 && packages[directory] == "" {
				source := after
				if len(source) == 0 {
					source = before
				}
				clause, err := parser.ParseFile(token.NewFileSet(), path, source, parser.PackageClauseOnly)
				if err != nil {
					return codeChanges{}, err
				}
				packages[directory] = clause.Name.Name
			}
		case strings.HasSuffix(path, ".go") || goPackageDirectory(root, directory):
			changes.packages[directory] = true
			changes.packageLevel = append(changes.packageLevel, path)
		default:
			changes.elsewhere = append(changes.elsewhere, path)
		}
	}
	for directory, names := range named {
		if len(names) == 0 {
			delete(named, directory)
		}
	}
	if len(named) > 0 {
		packageLevel, err := changes.nameUsers(tree, ModulePath(root), named, packages)
		if err != nil {
			return codeChanges{}, err
		}
		changes.packageLevel = append(changes.packageLevel, packageLevel...)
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
// tokens so comments and layout change nothing; the package-level names whose declaration differs, a constant, a type
// or a variable whose initializer computes nothing, whose change reaches what names them (nameUsers); the import paths
// one side holds and the other not, which change its package only where its binary did not link them anyway
// (linkedChanged), an alias or a layout of them changing nothing; and whether the
// file changed at its package's level, as init, a variable whose initializer runs the module's code (effectful),
// or a comment the toolchain reads as code (a //go: directive
// such as //go:embed or //go:build, a // +build line, or the cgo preamble with its #cgo lines above import "C") does,
// any of which changes what every function of the package does (SQA-659: a cgo preamble every recorded test executes,
// and 50 //go:embed directives, kept passes current).
func changedDeclarations(file string, before, after []byte) (functions, names, imports []string, packageLevel bool, err error) {
	type declarations struct {
		functions, named map[string]string
		imports          map[string]bool
		others           []string
	}
	read := func(source []byte) (declarations, error) {
		read := declarations{functions: map[string]string{}, named: map[string]string{}, imports: map[string]bool{}}
		if len(source) == 0 {
			return read, nil
		}
		fset := token.NewFileSet()
		parsed, err := parser.ParseFile(fset, file, source, parser.SkipObjectResolution|parser.ParseComments)
		if err != nil {
			return read, err
		}
		for _, declaration := range parsed.Decls {
			tokens := declarationTokens(fset, source, declaration)
			if function, isFunction := declaration.(*ast.FuncDecl); isFunction && function.Name.Name != "init" {
				read.functions[plan.FunctionKey(file, function)] = tokens
				continue
			}
			general, isGeneral := declaration.(*ast.GenDecl)
			if isGeneral && general.Tok == token.IMPORT {
				for _, spec := range general.Specs {
					if quoted, err := strconv.Unquote(spec.(*ast.ImportSpec).Path.Value); err == nil {
						read.imports[quoted] = true
					}
				}
				read.others = append(read.others, cgoPreambles(general)...)
				continue
			}
			if isGeneral {
				// Each spec of a grouped declaration is keyed alone, so one added or changed reaches what names it and
				// not what names its neighbours; a constant group whose values follow their order (iota, or a spec
				// that repeats the one above it) is one key (SQA-700: one lock name added to processlock's group made
				// 941 of 1,076 recorded lane tests owed).
				for _, single := range specsKeyedAlone(general) {
					specTokens := tokens
					if single != general {
						specTokens = general.Tok.String() + " " + declarationTokens(fset, source, single)
					}
					if effectful(single, parsed) {
						read.others = append(read.others, specTokens)
						continue
					}
					read.named[strings.Join(declaredNames(single), " ")] = specTokens
				}
				continue
			}
			read.others = append(read.others, tokens)
		}
		// The build line of a file one side lacks gates that file alone, whose declarations are all changed already.
		gatesItself := len(before) == 0 || len(after) == 0
		for _, group := range parsed.Comments {
			for _, comment := range group.List {
				constraint := strings.HasPrefix(comment.Text, "//go:build") || strings.HasPrefix(comment.Text, "// +build")
				if (strings.HasPrefix(comment.Text, "//go:") || constraint) && !(constraint && gatesItself) {
					read.others = append(read.others, comment.Text)
				}
			}
		}
		slices.Sort(read.others)
		return read, nil
	}
	old, err := read(before)
	if err != nil {
		return nil, nil, nil, false, err
	}
	now, err := read(after)
	if err != nil {
		return nil, nil, nil, false, err
	}
	differ := func(old, now map[string]string) (keys []string) {
		for key, text := range now {
			if old[key] != text {
				keys = append(keys, key)
			}
		}
		for key := range old {
			if _, kept := now[key]; !kept {
				keys = append(keys, key)
			}
		}
		return keys
	}
	for _, declared := range differ(old.named, now.named) {
		names = append(names, strings.Fields(declared)...)
	}
	for importPath := range now.imports {
		if !old.imports[importPath] {
			imports = append(imports, importPath)
		}
	}
	for importPath := range old.imports {
		if !now.imports[importPath] {
			imports = append(imports, importPath)
		}
	}
	slices.Sort(imports)
	return differ(old.functions, now.functions), names, imports, !slices.Equal(old.others, now.others), nil
}

// specsKeyedAlone are the declarations a general declaration's specs are keyed by: one for each spec, or the whole
// declaration where it is a constant group whose values follow their order (a spec that names iota or repeats the
// expression above it).
func specsKeyedAlone(general *ast.GenDecl) []*ast.GenDecl {
	ordered := general.Tok == token.CONST && slices.ContainsFunc(general.Specs, func(spec ast.Spec) bool {
		value := spec.(*ast.ValueSpec)
		follows := len(value.Values) == 0
		for _, expression := range value.Values {
			ast.Inspect(expression, func(node ast.Node) bool {
				if identifier, isIdentifier := node.(*ast.Ident); isIdentifier && identifier.Name == "iota" {
					follows = true
				}
				return !follows
			})
		}
		return follows
	})
	if ordered {
		return []*ast.GenDecl{general}
	}
	alone := make([]*ast.GenDecl, len(general.Specs))
	for index, spec := range general.Specs {
		alone[index] = &ast.GenDecl{Tok: general.Tok, TokPos: spec.Pos(), Specs: []ast.Spec{spec}}
	}
	return alone
}

// pureConstructors are the calls, by import path and name, that a variable's initializer makes acting on nothing as its
// package initializes: a sentinel error, a value made once, at its first use, whose users read it by name, and the
// standard library's functions that compute a value from their arguments alone. Code of the module's own runs at every
// test binary's start, so every test is recorded executing it and an edit to it owes them all (lazy-package-state).
var pureConstructors = map[string][]string{
	"errors": {"New"}, "fmt": {"Errorf"}, "hash/crc32": {"MakeTable"}, "math": {"Erfc", "Sqrt"},
	"net/netip": {"MustParsePrefix"}, "path/filepath": {"FromSlash"}, "reflect": {"TypeFor", "TypeOf"},
	"regexp": {"MustCompile"}, "slices": {"Index"}, "strings": {"Fields", "NewReplacer", "Split"},
	"sync": {"OnceFunc", "OnceValue", "OnceValues"},
}

// pureBuiltins are the builtins that compute a value from their arguments alone.
var pureBuiltins = []string{"append", "cap", "complex", "imag", "len", "make", "max", "min", "new", "real"}

// pureConstruction says call, in a file importing each package as imports names it, runs none of the module's code: one
// of pureConstructors, a pure builtin, or a conversion.
func pureConstruction(call *ast.CallExpr, imports map[string]string) bool {
	function := call.Fun
	// A generic call names its type arguments, one (sync.OnceValue[T]) or more (sync.OnceValues[A, B], SQA-700).
	switch generic := function.(type) {
	case *ast.IndexExpr:
		function = generic.X
	case *ast.IndexListExpr:
		function = generic.X
	}
	for paren, isParen := function.(*ast.ParenExpr); isParen; paren, isParen = function.(*ast.ParenExpr) {
		function = paren.X
	}
	switch typed := function.(type) {
	case *ast.ArrayType, *ast.ChanType, *ast.FuncType, *ast.InterfaceType, *ast.MapType, *ast.StarExpr:
		return true
	case *ast.Ident:
		switch types.Universe.Lookup(typed.Name).(type) {
		case *types.TypeName:
			return true
		case *types.Builtin:
			return slices.Contains(pureBuiltins, typed.Name)
		}
	case *ast.SelectorExpr:
		owner, isIdentifier := typed.X.(*ast.Ident)
		return isIdentifier && slices.Contains(pureConstructors[imports[owner.Name]], typed.Sel.Name)
	}
	return false
}

// importNames maps each name file refers to an imported package by to the package's import path.
func importNames(file *ast.File) map[string]string {
	names := map[string]string{}
	for _, spec := range file.Imports {
		if quoted, err := strconv.Unquote(spec.Path.Value); err == nil {
			name := path.Base(quoted)
			if spec.Name != nil {
				name = spec.Name.Name
			}
			names[name] = quoted
		}
	}
	return names
}

// effectful says a general declaration of file acts as its package initializes, or for every function of it, so its
// change reaches every test of an importing package: an import, or a variable whose initializer calls the module's
// code (pureConstruction). A function it builds runs when it is called, by what reads the variable, which names it.
func effectful(general *ast.GenDecl, file *ast.File) bool {
	if general.Tok == token.IMPORT {
		return true
	}
	if general.Tok != token.VAR {
		return false
	}
	imports := importNames(file)
	return slices.ContainsFunc(general.Specs, func(spec ast.Spec) bool {
		computes := false
		for _, expression := range spec.(*ast.ValueSpec).Values {
			ast.Inspect(expression, func(node ast.Node) bool {
				switch typed := node.(type) {
				case *ast.FuncLit:
					return false
				case *ast.CallExpr:
					computes = computes || !pureConstruction(typed, imports)
				}
				return !computes
			})
		}
		return computes
	})
}

// declaredNames are the names a constant, type or variable declaration declares.
func declaredNames(general *ast.GenDecl) (names []string) {
	for _, spec := range general.Specs {
		switch typed := spec.(type) {
		case *ast.ValueSpec:
			for _, name := range typed.Names {
				names = append(names, name.Name)
			}
		case *ast.TypeSpec:
			names = append(names, typed.Name.Name)
		}
	}
	return names
}

// nameUsers marks in c what names the package-level names changed in each package directory of the module at
// tree: a function that names one, in its package or by its package's name where its file imports it, counts as
// changed, which what each test executed then judges; a test function that names one is owed alone, and other test
// code that does makes its package's tests owed; and a declaration that names one changes its own names in turn, until
// none is new. A file that holds a name as a word is read, as git grep finds it (package-level-uses: a change of a
// package's declarations had made owed every test of every package that imports it, though most named nothing
// changed).
func (c codeChanges) nameUsers(tree treeAt, module string, changed map[string][]string, packages map[string]string) (packageLevel []string, err error) {
	pending, seen := changed, map[string]bool{}
	// helpers are the names of each directory's test declarations that name a changed name (testsNaming).
	helpers := map[string]map[string]bool{}
	helper := func(directory string, names ...string) {
		if helpers[directory] == nil {
			helpers[directory] = map[string]bool{}
		}
		for _, name := range names {
			helpers[directory][name] = true
		}
	}
	for len(pending) > 0 {
		var words []string
		for directory, names := range pending {
			for _, name := range names {
				seen[directory+" "+name] = true
				words = append(words, "-e", name)
			}
		}
		arguments := append([]string{"grep", "-l", "-w"}, words...)
		if tree.at != "" {
			arguments = append(arguments, tree.at)
		}
		listed, err := gitauthority.Matches(tree.ctx, tree.root, append(arguments, "--", "*.go")...)
		if err != nil {
			return nil, err
		}
		next := map[string][]string{}
		for line := range strings.Lines(string(listed)) {
			file := strings.TrimPrefix(strings.TrimSpace(line), tree.at+":")
			source, err := tree.read(file)
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			if err != nil {
				return nil, err
			}
			parsed, err := parser.ParseFile(token.NewFileSet(), file, source, parser.SkipObjectResolution)
			if err != nil {
				return nil, err
			}
			directory, test := path.Dir(file), strings.HasSuffix(file, "_test.go")
			if !test && packages[directory] == "" {
				packages[directory] = parsed.Name.Name
			}
			// The names a file sees: its own package's bare, and an imported package's by the name it is imported as.
			bare := map[string]bool{}
			if parsed.Name.Name == packages[directory] {
				for _, name := range pending[directory] {
					bare[name] = true
				}
			}
			qualified := map[string]map[string]bool{}
			for _, imported := range parsed.Imports {
				target, _ := strconv.Unquote(imported.Path.Value)
				directory, inModule := strings.CutPrefix(target, module+"/")
				if !inModule || len(pending[directory]) == 0 {
					continue
				}
				local := cmp.Or(packages[directory], path.Base(directory))
				if imported.Name != nil {
					local = imported.Name.Name
				}
				for _, name := range pending[directory] {
					if local == "." {
						bare[name] = true
						continue
					}
					if qualified[local] == nil {
						qualified[local] = map[string]bool{}
					}
					qualified[local][name] = true
				}
			}
			names := func(nodes ...ast.Node) bool {
				found := false
				var look func(node ast.Node) bool
				look = func(node ast.Node) bool {
					switch typed := node.(type) {
					case *ast.SelectorExpr:
						if packaged, isIdent := typed.X.(*ast.Ident); isIdent && qualified[packaged.Name][typed.Sel.Name] {
							found = true
						}
						ast.Inspect(typed.X, look)
						return false
					case *ast.Ident:
						found = found || bare[typed.Name]
					}
					return !found
				}
				for _, node := range nodes {
					ast.Inspect(node, look)
				}
				return found
			}
			for _, declaration := range parsed.Decls {
				switch typed := declaration.(type) {
				case *ast.FuncDecl:
					parts := []ast.Node{typed.Type}
					if typed.Recv != nil {
						parts = append(parts, typed.Recv)
					}
					if typed.Body != nil {
						parts = append(parts, typed.Body)
					}
					switch {
					case !names(parts...):
					case test && typed.Recv != nil:
						receiver, _, _ := strings.Cut(strings.TrimPrefix(plan.FunctionKey(file, typed), file+" "), ".")
						helper(directory, receiver)
					case test:
						helper(directory, typed.Name.Name)
					default:
						c.functions[plan.FunctionKey(file, typed)] = true
					}
				case *ast.GenDecl:
					var parts []ast.Node
					for _, spec := range typed.Specs {
						switch spec := spec.(type) {
						case *ast.ValueSpec:
							if spec.Type != nil {
								parts = append(parts, spec.Type)
							}
							for _, value := range spec.Values {
								parts = append(parts, value)
							}
						case *ast.TypeSpec:
							if spec.TypeParams != nil {
								parts = append(parts, spec.TypeParams)
							}
							parts = append(parts, spec.Type)
						}
					}
					switch {
					case typed.Tok == token.IMPORT || !names(parts...):
					case test && effectful(typed, parsed):
						c.testPackages[directory] = true
					case test:
						helper(directory, declaredNames(typed)...)
					case effectful(typed, parsed):
						// One that acts as its package initializes changes what every function of the package reads,
						// named or not, as a change to it there would (changedDeclarations): the package changes at its
						// level (SQA-681: a registration that read a changed constant left the tests of its package's
						// registry current).
						c.packages[directory] = true
						packageLevel = append(packageLevel, file)
					default:
						for _, name := range declaredNames(typed) {
							if !seen[directory+" "+name] {
								next[directory] = append(next[directory], name)
							}
						}
					}
				}
			}
		}
		pending = next
	}
	for directory, names := range helpers {
		tests, whole, err := testsNaming(tree, directory, names)
		if err != nil {
			return nil, err
		}
		if whole {
			c.testPackages[directory] = true
		}
		for _, test := range tests {
			c.testEntries[directory+" "+test] = true
		}
	}
	return packageLevel, nil
}

// cgoPreambles are the comments above import "C" in an import declaration, the cgo preamble whose C code and #cgo
// lines build into the package, each comment as written.
func cgoPreambles(imports *ast.GenDecl) []string {
	var preambles []string
	for _, spec := range imports.Specs {
		imported, isImport := spec.(*ast.ImportSpec)
		if !isImport || imported.Path.Value != `"C"` {
			continue
		}
		for _, doc := range []*ast.CommentGroup{imports.Doc, imported.Doc} {
			if doc == nil {
				continue
			}
			for _, comment := range doc.List {
				preambles = append(preambles, "cgo "+comment.Text)
			}
		}
	}
	return preambles
}

// changedTests are the tests of the test file file an edit between before and after changes, and whether it reaches
// every test of its package instead (SQA-666, test-helper-reach): a test file's comments and layout change no test; a
// changed or deleted Test, Benchmark, Fuzz or Example function changes that test; a changed helper, method, type or
// other declaration changes the test functions whose code names it, through the declarations that name it in turn, as
// a test another runs by its name changes the one that runs it, since coverage records no test code a test runs; and a
// change TestMain, an init or a variable computed as the package initializes names, a changed TestMain, a directive, or
// an import the test binary did not link anyway changes them all. A changed helper had owed every test of its package:
// one added beside a fixture's tests ran 28 tagged model tests of cmd/validate that named nothing of it, 8m39s on the card.
func changedTests(base, tree treeAt, file string, before, after []byte) (tests []string, whole bool, err error) {
	functions, names, imports, packageLevel, err := changedDeclarations(file, before, after)
	if err != nil || packageLevel {
		return nil, true, err
	}
	if len(imports) > 0 {
		if changed, err := linkedChanged(base, tree, file, imports); err != nil || changed {
			return nil, true, err
		}
	}
	changed := map[string]bool{}
	for _, name := range names {
		changed[name] = true
	}
	for _, key := range functions {
		_, name, _ := strings.Cut(key, " ")
		// A method changes its receiver's type, which whatever reaches the method names: its name alone, as Close,
		// would name half the package.
		receiver, _, _ := strings.Cut(name, ".")
		changed[receiver] = true
	}
	return testsNaming(tree, path.Dir(file), changed)
}

// testsNaming are the test functions of the test files the tree holds in directory that changed names, or whose code
// names one, through the declarations that name one in turn, and whether a change reaches every test of the package
// instead: TestMain, an init or a variable computed as the package initializes names one. A changed test helper and a
// test helper naming a changed name of the code alike are judged so (changedTests, nameUsers).
func testsNaming(tree treeAt, directory string, changed map[string]bool) (tests []string, whole bool, err error) {
	if changed["TestMain"] || changed["init"] {
		return nil, true, nil
	}
	if len(changed) == 0 {
		return nil, false, nil
	}
	declarations, err := testDeclarations(tree, directory)
	if err != nil {
		return nil, true, err
	}
	for grew := true; grew; {
		grew = false
		for _, declaration := range declarations {
			if !slices.ContainsFunc(declaration.uses, func(name string) bool { return changed[name] }) {
				continue
			}
			if declaration.whole {
				return nil, true, nil
			}
			for _, name := range declaration.names {
				grew = grew || !changed[name]
				changed[name] = true
			}
		}
	}
	for name := range changed {
		if testFunction(name) {
			tests = append(tests, name)
		}
	}
	slices.Sort(tests)
	return tests, false, nil
}

// testDeclaration is a package-level declaration of a test file: the names it declares (a method's with its
// receiver's type), the identifiers its code uses and the words its strings spell, where a test is run by its name
// (SQA-671), and whether its change or a change it names reaches every test of the package (TestMain, init, a variable
// computed as the package initializes).
type testDeclaration struct {
	names, uses []string
	whole       bool
}

// testDeclarations are the package-level declarations of the test files the tree holds in directory, imports aside.
func testDeclarations(tree treeAt, directory string) ([]testDeclaration, error) {
	return kept(tree, func(reads *treeReads) map[string]treeRead[[]testDeclaration] { return reads.declarations }, directory, func() ([]testDeclaration, error) {
		return readTestDeclarations(tree, directory)
	})
}

// readTestDeclarations reads the package-level declarations of the test files the tree holds in directory (testDeclarations).
func readTestDeclarations(tree treeAt, directory string) ([]testDeclaration, error) {
	files, err := tree.testFiles(directory)
	if err != nil {
		return nil, err
	}
	var declarations []testDeclaration
	for _, file := range files {
		source, err := tree.read(file)
		if err != nil {
			return nil, err
		}
		parsed, err := parser.ParseFile(token.NewFileSet(), file, source, parser.SkipObjectResolution)
		if err != nil {
			return nil, err
		}
		for _, declaration := range parsed.Decls {
			var read testDeclaration
			used := map[string]bool{}
			use := func(node ast.Node) bool {
				switch typed := node.(type) {
				case *ast.Ident:
					used[typed.Name] = true
				case *ast.BasicLit:
					if text, err := strconv.Unquote(typed.Value); typed.Kind == token.STRING && err == nil {
						for _, word := range strings.FieldsFunc(text, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_' }) {
							used[word] = true
						}
					}
				}
				return true
			}
			switch typed := declaration.(type) {
			case *ast.FuncDecl:
				read.names = []string{typed.Name.Name}
				read.whole = typed.Recv == nil && (typed.Name.Name == "TestMain" || typed.Name.Name == "init")
				if typed.Recv != nil {
					ast.Inspect(typed.Recv, use)
					if key := plan.FunctionKey(file, typed); strings.Contains(key, ".") {
						receiver, _, _ := strings.Cut(strings.TrimPrefix(key, file+" "), ".")
						read.names = append(read.names, receiver)
					}
				}
				ast.Inspect(typed.Type, use)
				if typed.Body != nil {
					ast.Inspect(typed.Body, use)
				}
			case *ast.GenDecl:
				if typed.Tok == token.IMPORT {
					continue
				}
				read.names, read.whole = declaredNames(typed), effectful(typed, parsed)
				ast.Inspect(typed, use)
			}
			read.uses = slices.Sorted(maps.Keys(used))
			declarations = append(declarations, read)
		}
	}
	return declarations, nil
}

// testFunction says name is a function go test runs on its own: Test, Benchmark, Fuzz or Example and what follows,
// which begins with no lower-case letter; TestMain, which runs them all, is none.
func testFunction(name string) bool {
	for _, prefix := range []string{"Test", "Benchmark", "Fuzz", "Example"} {
		if rest, found := strings.CutPrefix(name, prefix); found && name != "TestMain" {
			first, _ := utf8.DecodeRuneInString(rest)
			return rest == "" || !unicode.IsLower(first)
		}
	}
	return false
}

// declarationTokens is a declaration of source as its tokens, a space between each, without its comments or layout.
func declarationTokens(fset *token.FileSet, source []byte, declaration ast.Node) string {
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

// reachStillHolds says a pass of a test in the package directory pkg, whose reach is reach, holds across changes: no
// function it executed changed, no package it executed code of changed beyond its functions, no test code of its own
// package changed beyond other tests' own functions, it ran on this machine and started no process; a change to its
// own function (testEntries) and the paths outside any package are left to the caller (CurrentTestsAt, elsewhere).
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

// StillHolds says whether a result kept under key, a test of pkg in lane, or the lane itself run whole (pkg empty),
// still says what the test does, a pass or a failure alike: one whose commit's changes, as diff reads them, reach neither
// the package nor, for a lane run whole, the lane (the package reach of every lane, discovered once), and whose recorded
// external data digest matches dataDigest when dataDigest is non-empty (SQA-315, SQA-631). A test with no result, a
// yield, a changed external data root, and a commit whose changes diff cannot read never hold (lanes-record). Where judge
// answers for a test (what its run executed, retries-keep-passes), its answer replaces package reach for the code, and
// the changed paths it names, outside any package or changing one at its level, are read by the lane's reach as before.
// Its lanes' reach is discovered with the document census readers gives, nil taking one of its own (discover).
func StillHolds(root string, results map[string]plan.TestResult, dataDigest string, diff func(base string) ([]string, error), judge ReachJudge, readers func() (map[string][]string, error)) func(lane, pkg, key string) bool {
	// every lane a test can belong to, the cycle's and the gate's, by name, with their package reach, discovered once a
	// check (SQA-661: the fallback knew only the cycle's lanes, called the others' tests current, and discovered the
	// reach again for every commit a pass was kept at).
	type laneIndex struct {
		lanes   map[string]lane
		reaches func(lane, []string) reach
		// tags are every lane's build tags, by which a lane the index lacks is read (reachedBy).
		tags string
	}
	index := sync.OnceValues(func() (laneIndex, error) {
		all, err := lanesOf(root)
		if err != nil {
			return laneIndex{}, err
		}
		named := map[string]lane{}
		for _, candidate := range all {
			named[candidate.name] = candidate
		}
		reaches, err := discover(root, readers, all...)
		var tags []string
		for _, candidate := range all {
			tags = append(tags, strings.Split(candidate.tags, ",")...)
		}
		tags = slices.Compact(slices.Sorted(slices.Values(slices.DeleteFunc(tags, func(tag string) bool { return tag == "" }))))
		return laneIndex{lanes: named, reaches: reaches, tags: strings.Join(tags, ",")}, err
	})
	reached := map[[3]string]func(pkg string) bool{}
	// reachedBy says which packages of lane the paths reach, read once for each commit and lane (and kind of paths); the
	// empty package asks whether they reach the lane at all; no path is read as reaching nothing without a discovery,
	// whatever the lane. A package its lane does not own, as a result kept under a lane before its packages moved to
	// another holds, and a lane the index
	// lacks, as a retired lane's (the real-data lane's, SQA-707) and a result kept with none are, is the package's own: the paths reach it where they
	// enter its test closure built with every lane's tags, which hold each lane's code (SQA-679: such a result had
	// read as reached by every change, the plan's among them, and a failure kept so as owed even at the trunk's HEAD).
	// Paths that cannot be read reach every package, so its tests run.
	reachedBy := func(commit, laneName, kind string, paths func() ([]string, error)) func(pkg string) bool {
		at := [3]string{commit, laneName, kind}
		if decided, read := reached[at]; read {
			return decided
		}
		decided := func(string) bool { return true }
		listed, err := paths()
		if err == nil && len(listed) == 0 {
			decided = func(string) bool { return false }
			reached[at] = decided
			return decided
		}
		known, indexErr := index()
		candidate, indexed := known.lanes[laneName]
		if err == nil && indexErr == nil {
			got, owns := reach{}, map[string]bool{}
			if indexed {
				got = known.reaches(candidate, listed)
			}
			decided = func(pkg string) bool {
				if indexed && (pkg == "" || candidate.owns(strings.TrimPrefix(pkg, "./"))) {
					return got.by != "" && (pkg == "" || len(got.packages) == 0 || slices.Contains(got.packages, pkg))
				}
				if pkg == "" {
					return true
				}
				if held, read := owns[pkg]; read {
					return held
				}
				own := lane{name: "the package " + pkg, tags: known.tags, packages: []string{pkg}}
				reaches, err := discover(root, readers, own)
				owns[pkg] = err != nil || reaches(own, listed).by != ""
				return owns[pkg]
			}
		}
		reached[at] = decided
		return decided
	}
	// Each data path is read once a check: a lane's passes share the models they read.
	digests := map[string]string{}
	dataRead := func(path string) string {
		digest, read := digests[path]
		if !read {
			digest = plan.DataReadDigest(path)
			digests[path] = digest
		}
		return digest
	}
	return func(lane, pkg, key string) bool {
		result, held := results[key]
		if !held || result.Yielded || result.Commit == "" {
			return false
		}
		// A pass that kept what it read of the data holds while each path holds as it did; one that kept nothing holds
		// while the whole data root does (reads-key-real-data).
		if result.Reads != nil {
			for path, held := range result.Reads {
				if dataRead(path) != held {
					return false
				}
			}
		} else if dataDigest != "" && result.DataDigest != dataDigest {
			return false
		}
		if judge != nil && pkg != "" {
			if judged, holds, elsewhere := judge(pkg, key, result.Commit); judged {
				if !holds || len(elsewhere) == 0 {
					return holds
				}
				return !reachedBy(result.Commit, lane, "elsewhere", func() ([]string, error) { return elsewhere, nil })(pkg)
			}
		}
		return !reachedBy(result.Commit, lane, "all", func() ([]string, error) { return diff(result.Commit) })(pkg)
	}
}

// ReachJudge answers, for a test of pkg kept under key whose pass ran at base, whether what that pass executed decides
// it (judged), whether the pass holds across what changed in the code since, and which changed paths its lane's reach
// decides: those outside any package, left to the lane's reads, and those that changed a package at its level, which
// reach the test where its test imports the package (SQA-667).
type ReachJudge func(pkg, key, base string) (judged, holds bool, elsewhere []string)

// executedReach is the ReachJudge of the records kept at kept, over the changes since each base as changes reads them:
// a test with a record of what its pass at base executed, which started no process, is judged by it; any other is
// not.
func executedReach(changes func(base string) (codeChanges, error), kept string) (ReachJudge, error) {
	reaches, err := plan.ReadTestReach(kept)
	if err != nil {
		return nil, err
	}
	machine := plan.MachineIdentity()
	return func(pkg, key, base string) (bool, bool, []string) {
		// A record that names no function and starts no process is none: a run cut short, by a binary built before its
		// writer refused one, or one that ran no code of the module, is judged by its lane's package reach (SQA-678).
		reach, recorded := reaches[key]
		if !recorded || reach.Commit != base || reach.Spawns || len(reach.Functions) == 0 {
			return false, false, nil
		}
		// A pass whose changes since cannot be read holds nothing.
		changed, err := changes(base)
		return true, err == nil && reachStillHolds(reach, pkg, machine, changed), slices.Concat(changed.elsewhere, changed.packageLevel)
	}, nil
}

// changesAt reads the changes since each base in tree once (changesSince).
func changesAt(tree treeAt) func(base string) (codeChanges, error) {
	if tree.reads == nil {
		tree = newTreeAt(tree.ctx, tree.root, tree.at)
	}
	type read struct {
		changes codeChanges
		err     error
	}
	reads := map[string]read{}
	return func(base string) (codeChanges, error) {
		got, done := reads[base]
		if !done {
			got.changes, got.err = changesSince(tree, base)
			reads[base] = got
		}
		return got.changes, got.err
	}
}

// CurrentTestsAt is the one rule over records the landing and the re-test both read (one-rule-decides-what-runs), as
// a pass: whether the test kept under key, of the package directory pkg in lane, passed at a commit since which nothing
// it executed or reads changed, nor its own function, for the checkout at root at the commit at, its changes read up to
// that commit, or to the working tree where a landing's candidate stands where at is empty, against the results and
// reaches kept at kept (holdingAt), so a question about a commit, as -lanes-passed-at asks, reads the rule a run reads
// (SQA-672). A test file whose edit changed only some tests' own functions, or only comments and layout, reaches no
// other test, judged by what it executed or by its lane's package reach alike (SQA-666). A test kept as declared
// inapplicable here is current as a pass is, until what it reads changes, and is no pass to anything that counts passes
// (SQA-672).
func CurrentTestsAt(ctx context.Context, root, at, kept string, results map[string]plan.TestResult) (func(lane, pkg, key string) bool, error) {
	return holdingAt(ctx, root, at, kept, results, nil, false)
}

// holdingAt is the one rule, read of passes (failed false: CurrentTestsAt) and of failures (failed true: FailingTests)
// alike: whether the result kept under key is of that kind and still holds at the commit at of the checkout at root,
// nothing it executed or reads having changed since (StillHolds, executedReach), nor its test's own function; its lanes'
// reach is discovered with the document census readers gives (discover). A failure is judged as a pass is, so a change
// that would rerun a pass owes a failure its rerun, and one that would leave a pass current leaves the failure standing
// (SQA-679: a copy of part of the rule for failures read every changed path outside a package, the plan among them, as
// one that reached them, and an edit to the failing test itself as none).
func holdingAt(ctx context.Context, root, at, kept string, results map[string]plan.TestResult, readers census, failed bool) (func(lane, pkg, key string) bool, error) {
	holds, err := resultsHolding(ctx, root, at, kept, results, readers)
	if err != nil {
		return nil, err
	}
	return func(lane, pkg, key string) bool { return results[key].Failed == failed && holds(lane, pkg, key) }, nil
}

// resultsHolding is the one rule whatever a result says (holdingAt): whether the result kept under key, a pass or a
// failure, still says what the test does at the commit at of the checkout at root.
func resultsHolding(ctx context.Context, root, at, kept string, results map[string]plan.TestResult, readers census) (func(lane, pkg, key string) bool, error) {
	digest, err := plan.CurrentDataDigest()
	if err != nil {
		return nil, err
	}
	changes := changesAt(newTreeAt(ctx, root, at))
	judge, err := executedReach(changes, kept)
	if err != nil {
		return nil, err
	}
	holds := StillHolds(root, results, digest, func(base string) ([]string, error) {
		changed, err := changes(base)
		return changed.wholePaths(), err
	}, judge, readers)
	return func(lane, pkg, key string) bool {
		if !holds(lane, pkg, key) {
			return false
		}
		changed, err := changes(results[key].Commit)
		_, test, _ := strings.Cut(key, " ")
		return err == nil && !changed.testEntries[strings.TrimPrefix(pkg, "./")+" "+test]
	}, nil
}

// StandingResults is the one rule as a re-test reads it at the checkout at root, whose HEAD its tests run at, against
// the results and reaches kept at kept: whether the result kept under key still holds, and whether it is a failure. A
// pass that holds is current (CurrentTestsAt), and a failure that holds fails again at the inputs it failed at, so the
// re-test runs neither (no-rerun-at-same-inputs).
func StandingResults(ctx context.Context, root, kept string, results map[string]plan.TestResult) (func(lane, pkg, key string) (holds, failed bool), error) {
	holds, err := resultsHolding(ctx, root, "", kept, results, nil)
	if err != nil {
		return nil, err
	}
	return func(lane, pkg, key string) (bool, bool) { return holds(lane, pkg, key), results[key].Failed }, nil
}
