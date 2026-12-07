package main

import (
	"context"
	"go/ast"
	"go/parser"
	"go/scanner"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/gitauthority"
	"overgo/internal/plan"
)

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
// tokens so comments and layout change nothing, and whether the file changed at its package's level: a declaration
// that is no function (a type, a variable, a constant, init, an import), or a comment the toolchain reads as code (a
// //go: directive such as //go:embed or //go:build, a // +build line, or the cgo preamble with its #cgo lines above
// import "C"), any of which changes what every function of the package does (SQA-659: a cgo preamble every recorded
// test executes, and 50 //go:embed directives, kept passes current).
func changedDeclarations(file string, before, after []byte) (functions []string, packageLevel bool, err error) {
	read := func(source []byte) (map[string]string, []string, error) {
		fset := token.NewFileSet()
		parsed, err := parser.ParseFile(fset, file, source, parser.SkipObjectResolution|parser.ParseComments)
		if err != nil {
			return nil, nil, err
		}
		functions, others := map[string]string{}, []string(nil)
		for _, declaration := range parsed.Decls {
			tokens := declarationTokens(fset, source, declaration)
			function, isFunction := declaration.(*ast.FuncDecl)
			if isFunction && function.Name.Name != "init" {
				functions[plan.FunctionKey(file, function)] = tokens
				continue
			}
			others = append(others, tokens)
			if general, isGeneral := declaration.(*ast.GenDecl); isGeneral && general.Tok == token.IMPORT {
				others = append(others, cgoPreambles(general)...)
			}
		}
		for _, group := range parsed.Comments {
			for _, comment := range group.List {
				if strings.HasPrefix(comment.Text, "//go:") || strings.HasPrefix(comment.Text, "// +build") {
					others = append(others, comment.Text)
				}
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
