package landing

import (
	"bytes"
	"context"
	"fmt"
	"go/ast"
	"go/build"
	"go/parser"
	"go/token"
	"io"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"overgo/internal/gomodule"
	"overgo/internal/gosource"
	"overgo/internal/gosyntax"
)

// startupChanged says an edit of file that added or removed imports changes what runs as a binary its directory builds
// into starts, under some build the gate or a lane makes: cgo's "C" always; otherwise a package an import the edit
// changed links, itself or through what it imports, that the binary did not link at the other tree and that runs code
// as it initializes (startsCode), added or gone. A package the binary links anyway, through another file, another
// package or testing, runs as it ran, and one that runs nothing as it initializes runs only where a changed function
// calls it, which what each test executed judges (SQA-740: any import added or removed, cmp, crypto/sha256 and
// strictjson among them, had made owed every test whose binary links the package, 163 browser tests a landing).
// Compared between the two trees, two files adding one import at once, or an import that a file this machine does not
// build held, change the binary (SQA-683). A package one tree lacks links nothing at that tree: no binary of the base
// linked a package the change adds, so what its imports link starts only where an import of it, in a package the base
// held, is added, which is judged there; and no binary of the tree links a package the change deletes.
func startupChanged(base, tree treeAt, file string, imports []string) (bool, error) {
	if slices.Contains(imports, "C") {
		return true, nil
	}
	directory, test := path.Dir(file), strings.HasSuffix(file, "_test.go")
	before, err := base.goFiles(directory)
	if err != nil {
		return true, err
	}
	after, err := tree.goFiles(directory)
	if err != nil {
		return true, err
	}
	if len(before) == 0 || len(after) == 0 {
		return false, nil
	}
	for _, tags := range laneBuildContexts(tree.ctx) {
		before, err := base.closure(directory, test, tags)
		if err != nil {
			return true, err
		}
		after, err := tree.closure(directory, test, tags)
		if err != nil {
			return true, err
		}
		// Each side's packages that the other's binary does not link: an added import's at the tree, a removed one's at
		// the base.
		sides := []struct {
			at           treeAt
			links, other map[string]bool
		}{{tree, after, before}, {base, before, after}}
		for _, importPath := range imports {
			for _, side := range sides {
				if !side.links[importPath] {
					continue
				}
				reached, err := side.at.linksOf(importPath, tags)
				if err != nil {
					return true, err
				}
				for linked := range reached {
					if side.other[linked] {
						continue
					}
					if starts, err := side.at.startsCode(linked, tags); err != nil || starts {
						return true, err
					}
				}
			}
		}
	}
	return false, nil
}

// startsCode says the package importPath, linked at the tree under tags, runs code as a binary that links it starts: it
// uses cgo, or a file of it declares an init function or a variable whose initializer runs code (effectful), as a
// registration does. The module's packages are read from the tree, the rest from the toolchain's sources, which are the
// same at every commit.
func (tree treeAt) startsCode(importPath string, tags []string) (bool, error) {
	if importPath == "C" {
		return true, nil
	}
	if directory, inModule := moduleDirectory(gomodule.Declared(tree.root), importPath); inModule {
		key := directory + " " + strings.Join(tags, ",")
		return kept(tree, func(reads *treeReads) map[string]treeRead[bool] { return reads.starts }, key, func() (bool, error) {
			files, err := tree.builtFiles(directory, false, tags)
			if err != nil {
				return true, err
			}
			for _, file := range files {
				source, err := tree.read(file)
				if err != nil {
					return true, err
				}
				parsed, err := parser.ParseFile(token.NewFileSet(), file, source, parser.SkipObjectResolution)
				if err != nil {
					return true, err
				}
				if runsAtStart(file, parsed) {
					return true, nil
				}
			}
			return false, nil
		})
	}
	return outsideStartsCode(tree.ctx, tree.root, importPath)
}

// runsAtStart says a Go file runs code as its package initializes: it imports "C", or declares an init function or a
// variable whose initializer runs code beyond a declared read-only capture.
func runsAtStart(name string, file *ast.File) bool {
	for _, declaration := range file.Decls {
		switch typed := declaration.(type) {
		case *ast.FuncDecl:
			if typed.Recv == nil && typed.Name.Name == "init" {
				return true
			}
		case *ast.GenDecl:
			if typed.Tok == token.VAR {
				for _, single := range specsKeyedAlone(typed) {
					if effectful(single, file) && startCaptures[name+" "+strings.Join(declaredNames(single), ", ")] == "" {
						return true
					}
				}
			}
		}
	}
	return slices.ContainsFunc(file.Imports, func(spec *ast.ImportSpec) bool { return spec.Path.Value == `"C"` })
}

// linksOf are the packages a binary linking importPath at the tree under tags links through it: itself and what it
// imports, and theirs in turn.
func (tree treeAt) linksOf(importPath string, tags []string) (map[string]bool, error) {
	if directory, inModule := moduleDirectory(gomodule.Declared(tree.root), importPath); inModule {
		links, err := tree.closure(directory, false, tags)
		if err != nil {
			return nil, err
		}
		links = maps.Clone(links)
		links[importPath] = true
		return links, nil
	}
	listed, err := outsidePackages(tree.ctx, tree.root, []string{importPath})
	if err != nil {
		return nil, err
	}
	links := map[string]bool{importPath: true}
	for _, dependency := range listed[importPath].Deps {
		links[dependency] = true
	}
	return links, nil
}

// moduleDirectory is the slash directory of the module module that holds the package importPath, where the module
// holds it.
func moduleDirectory(module, importPath string) (string, bool) {
	if importPath == module {
		return ".", true
	}
	return strings.CutPrefix(importPath, module+"/")
}

// closure is every package the binary of the package in directory links at the tree under tags, a test binary's with
// its test files' imports (test): testing and what it imports (testingLinksIn), each package its files import and
// theirs in turn, the module's read from the tree's files level by level, the rest as the go command lists them
// (outsidePackages).
func (tree treeAt) closure(directory string, test bool, tags []string) (map[string]bool, error) {
	key := fmt.Sprintf("%s %t %s", directory, test, strings.Join(tags, ","))
	return kept(tree, func(reads *treeReads) map[string]treeRead[map[string]bool] { return reads.closures }, key, func() (map[string]bool, error) {
		links, err := testingLinksIn(tree.root)
		if err != nil {
			return nil, err
		}
		module, held := gomodule.Declared(tree.root), maps.Clone(links)
		var outside []string
		for pending, tested := []string{directory}, test; len(pending) > 0; tested = false {
			if err := tree.prefetchPackages(pending, tested); err != nil {
				return nil, err
			}
			var next []string
			for _, from := range pending {
				imported, err := tree.imports(from, tested, tags)
				if err != nil {
					return nil, err
				}
				for _, importPath := range imported {
					if held[importPath] {
						continue
					}
					held[importPath] = true
					if inside, inModule := moduleDirectory(module, importPath); inModule {
						next = append(next, inside)
					} else if importPath != "C" {
						outside = append(outside, importPath)
					}
				}
			}
			pending = next
		}
		listed, err := outsidePackages(tree.ctx, tree.root, outside)
		if err != nil {
			return nil, err
		}
		for _, importPath := range outside {
			for _, dependency := range listed[importPath].Deps {
				held[dependency] = true
			}
		}
		return held, nil
	})
}

// prefetchPackages reads the Go files of the package directories of a tree a commit holds in one git process, their
// test files too where tested.
func (tree treeAt) prefetchPackages(directories []string, tested bool) error {
	var files []string
	for _, directory := range directories {
		listed, err := tree.goFiles(directory)
		if err != nil {
			return err
		}
		files = append(files, slices.DeleteFunc(slices.Clone(listed), func(file string) bool { return !tested && strings.HasSuffix(file, "_test.go") })...)
	}
	return tree.prefetch(files)
}

// buildContext is the build go/build reads the tree's files by under tags, on this machine.
func (tree treeAt) buildContext(tags []string) build.Context {
	context := build.Default
	context.BuildTags = tags
	context.JoinPath = path.Join
	context.OpenFile = func(name string) (io.ReadCloser, error) {
		source, err := tree.read(name)
		return io.NopCloser(bytes.NewReader(source)), err
	}
	return context
}

// builtFiles are the slash paths of the Go files of the package in directory that a build under tags compiles at the
// tree, as go/build chooses them by their names and build lines on this machine, its test files too where test.
func (tree treeAt) builtFiles(directory string, test bool, tags []string) ([]string, error) {
	files, err := tree.goFiles(directory)
	if err != nil {
		return nil, err
	}
	context := tree.buildContext(tags)
	var built []string
	for _, file := range files {
		if !test && strings.HasSuffix(file, "_test.go") {
			continue
		}
		matched, err := context.MatchFile(directory, path.Base(file))
		if err != nil {
			return nil, err
		}
		if matched {
			built = append(built, file)
		}
	}
	return built, nil
}

// imports are the import paths the files of the package in directory that a build under tags compiles import at the
// tree, its test files' too where test (builtFiles).
func (tree treeAt) imports(directory string, test bool, tags []string) ([]string, error) {
	key := fmt.Sprintf("%s %t %s", directory, test, strings.Join(tags, ","))
	return kept(tree, func(reads *treeReads) map[string]treeRead[[]string] { return reads.imports }, key, func() ([]string, error) {
		files, err := tree.builtFiles(directory, test, tags)
		if err != nil {
			return nil, err
		}
		var imported []string
		for _, file := range files {
			source, err := tree.read(file)
			if err != nil {
				return nil, err
			}
			parsed, err := parser.ParseFile(token.NewFileSet(), file, source, parser.ImportsOnly)
			if err != nil {
				return nil, err
			}
			for _, spec := range parsed.Imports {
				imported = append(imported, gosyntax.ImportPath(spec))
			}
		}
		return slices.Compact(slices.Sorted(slices.Values(imported))), nil
	})
}

// outsideListing is what the go command has listed, in one tree's root, of the packages outside the module, by import
// path, and which of them run code as they initialize (outsideStartsCode); the toolchain's and the module cache's are
// the same at every commit of the tree.
type outsideListing struct {
	mu       sync.Mutex
	packages map[string]gosource.Package
	starts   map[string]bool
}

// outsideListings holds the listing of each tree's root, kept a process.
var outsideListings sync.Map

// outsideListingIn is the listing kept for the tree at root.
func outsideListingIn(root string) *outsideListing {
	held, _ := outsideListings.LoadOrStore(root, &outsideListing{packages: map[string]gosource.Package{}, starts: map[string]bool{}})
	return held.(*outsideListing)
}

// outsidePackages are the packages outside the module that importPaths name, each with what it imports in turn, as the
// go command lists them in root, listed once a process.
func outsidePackages(ctx context.Context, root string, importPaths []string) (map[string]gosource.Package, error) {
	listing := outsideListingIn(root)
	listing.mu.Lock()
	defer listing.mu.Unlock()
	missing := slices.DeleteFunc(slices.Clone(importPaths), func(importPath string) bool {
		_, listed := listing.packages[importPath]
		return listed
	})
	if len(missing) > 0 {
		graph, err := gosource.ListGraph(ctx, root, true, missing...)
		if err != nil {
			return nil, err
		}
		for _, listed := range graph {
			listing.packages[listed.ImportPath] = listed
		}
	}
	held := map[string]gosource.Package{}
	for _, importPath := range importPaths {
		held[importPath] = listing.packages[importPath]
	}
	return held, nil
}

// outsideStartsCode says the package importPath outside the module, as the go command lists it in root, runs code as a
// binary that links it starts: it has cgo files, or one of its Go files runs code as it initializes (runsAtStart).
func outsideStartsCode(ctx context.Context, root, importPath string) (bool, error) {
	listed, err := outsidePackages(ctx, root, []string{importPath})
	if err != nil {
		return true, err
	}
	listing := outsideListingIn(root)
	listing.mu.Lock()
	defer listing.mu.Unlock()
	if starts, read := listing.starts[importPath]; read {
		return starts, nil
	}
	pkg := listed[importPath]
	starts := len(pkg.CgoFiles) > 0
	for _, name := range pkg.GoFiles {
		if starts {
			break
		}
		file := filepath.Join(pkg.Dir, name)
		source, err := os.ReadFile(file)
		if err != nil {
			return true, err
		}
		parsed, err := parser.ParseFile(token.NewFileSet(), file, source, parser.SkipObjectResolution)
		if err != nil {
			return true, err
		}
		starts = runsAtStart(file, parsed)
	}
	listing.starts[importPath] = starts
	return starts, nil
}
