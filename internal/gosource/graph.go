package gosource

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"overgo/internal/gomodule"
)

// Package is one package of a package graph as go list reports it: the fields the code identities, the cycle's
// trigger and the lanes' reach read of it.
type Package struct {
	ImportPath, Dir string
	// BuildID is the package's build identity, which a list with -export fills: its sources, cgo and embedded files
	// decide it.
	BuildID                                                      string
	Imports, Deps                                                []string
	GoFiles, CgoFiles, TestGoFiles, XTestGoFiles, IgnoredGoFiles []string
	EmbedPatterns, EmbedFiles, TestEmbedFiles, XTestEmbedFiles   []string
	Module                                                       *struct{ Path, Version string }
	Error                                                        *struct{ Err string }
	DepsErrors                                                   []struct{ Err string }

	// The files beside its Go that a build compiles or links (Compiled).
	CFiles, CXXFiles, MFiles, HFiles, FFiles, SFiles, SwigFiles, SwigCXXFiles, SysoFiles []string
	// The sources beside its Go that this build's constraints leave out (Excluded).
	IgnoredOtherFiles []string
}

// Compiled are the files, by name in Dir, that a build of the package compiles or links, as go list names them: its Go
// and cgo sources, the assembly, C, C++, Objective-C, Fortran, header and SWIG files beside them, and its system
// objects (.syso), which go build links whole. The C, C++, Objective-C, Fortran and SWIG ones a package holds only with
// cgo; a non-cgo package compiles its Go, assembly (and the headers it includes) and .syso files. A file its build
// constraints leave out, a test, and a file it embeds are none of them. Every code identity, a cycle's trigger and a
// cell's reach read a package's sources here, so a change to a kernel in assembly counts as a change to its Go would
// (SQA-787: they had read Go files alone, and an edit of internal/hostexpert's AVX2 kernels moved nothing).
func (pkg Package) Compiled() []string {
	return slices.Concat(pkg.GoFiles, pkg.CgoFiles, pkg.CFiles, pkg.CXXFiles, pkg.MFiles, pkg.HFiles, pkg.FFiles, pkg.SFiles,
		pkg.SwigFiles, pkg.SwigCXXFiles, pkg.SysoFiles)
}

// Excluded are the package's sources this build's constraints leave out, as go list names them, tests aside. A build
// compiles none of them, so no identity holds them; a list of changed files counts them (scorecard.CommandClosure),
// since it says a file changed and not how: one edited so that its constraint now leaves it out was compiled until
// that edit.
func (pkg Package) Excluded() []string {
	return slices.DeleteFunc(slices.Concat(pkg.IgnoredGoFiles, pkg.IgnoredOtherFiles), func(name string) bool { return !Unlisted(name) })
}

// Unlisted says a changed file that no listing at hand names counts as compiled by the package of its directory: any
// but a Go test file or one under testdata, neither of which a package's build compiles. A file deleted from a tree or
// renamed away in it is one: only the other tree held it, and without a listing of that tree what its build compiled is
// unknown, so it is counted.
func Unlisted(name string) bool {
	return !strings.HasSuffix(name, "_test.go") && !strings.Contains("/"+name, "/testdata/")
}

// ListGraph is the package graph one go list of the checkout at root gives, in its order: the packages the arguments
// name and, with deps, every package they import, where a package or dependency that cannot load refuses the graph.
// Every code identity is a query over one: the inference surface's digest and its execution identities, the cycle's
// trigger and the lanes' reach (HostBuildClosure).
func ListGraph(ctx context.Context, root string, deps bool, arguments ...string) ([]Package, error) {
	return listGraphEnv(ctx, root, deps, nil, arguments...)
}

func listGraphEnv(ctx context.Context, root string, deps bool, env []string, arguments ...string) ([]Package, error) {
	flags := []string{"list", "-e", "-json"}
	if deps {
		flags = append(flags, "-deps")
	}
	output, err := goOutputEnv(ctx, root, env, append(flags, arguments...)...)
	if err != nil {
		return nil, err
	}
	var graph []Package
	decoder := json.NewDecoder(bytes.NewReader(output))
	for {
		var pkg Package
		if err := decoder.Decode(&pkg); errors.Is(err, io.EOF) {
			return graph, nil
		} else if err != nil {
			return nil, err
		}
		if deps && pkg.Error != nil {
			return nil, fmt.Errorf("dependency source selection: %s: %s", pkg.ImportPath, pkg.Error.Err)
		}
		if deps && len(pkg.DepsErrors) != 0 {
			return nil, fmt.Errorf("dependency source selection: %s: %s", pkg.ImportPath, pkg.DepsErrors[0].Err)
		}
		graph = append(graph, pkg)
	}
}

// BuildIdentity names what the binary of the packages patterns name at root is built from: every package it links and
// each one's build identity (its BuildID, which its sources, cgo and embedded files decide), read without the version
// control stamp a main package compiles in, which changes with every commit. Two checkouts whose binaries share it run
// the same code, whatever their commits (SQA-662: a main package's BuildID alone missed a dependency's function body).
func BuildIdentity(ctx context.Context, root string, patterns ...string) (string, error) {
	graph, err := ListGraph(ctx, root, true, append([]string{"-buildvcs=false", "-export"}, patterns...)...)
	if err != nil {
		return "", err
	}
	var built strings.Builder
	for _, pkg := range graph {
		fmt.Fprintf(&built, "%s %s\n", pkg.ImportPath, pkg.BuildID)
	}
	linked := sha256.Sum256([]byte(built.String()))
	return hex.EncodeToString(linked[:]), nil
}

// BuildFiles identifies module sources and embed patterns selected by a Go build.
func BuildFiles(root string, graph []Package) map[string]bool {
	closure, module := map[string]bool{}, gomodule.Declared(root)+"/"
	for _, pkg := range graph {
		// A package compiled for a test binary is listed as "path [tested.test]", and the tested package's external
		// tests as "tested_test [tested.test]", which stand in the tested package's directory.
		imported, binary, variant := strings.Cut(pkg.ImportPath, " [")
		if tested := strings.TrimSuffix(binary, testBinarySuffix); variant && imported == tested+testPackageSuffix {
			imported = tested
		}
		inside, found := strings.CutPrefix(imported, module)
		if !found {
			continue
		}
		closure[inside] = true
		// A test binary's variant of a package compiles its tests among its Go files. The sources this build's
		// constraints leave out are named too: the closure is read against changed files, and one changed into being
		// left out was compiled before (Package.Excluded).
		for _, file := range slices.Concat(pkg.Compiled(), pkg.Excluded(), pkg.EmbedFiles) {
			closure[path.Join(inside, file)] = true
		}
		for _, pattern := range pkg.EmbedPatterns {
			closure["embed:"+path.Join(inside, strings.TrimPrefix(pattern, "all:"))] = true
		}
	}
	return closure
}

// testPackageSuffix ends the import path of a package's external tests, and testBinarySuffix the bracketed name go list
// gives the test binary a package is compiled for.
const (
	testPackageSuffix = "_test"
	testBinarySuffix  = ".test]"
)

// TouchesBuild reports whether file changes a build, including module dependencies
// and files present in only one of the two trees.
func TouchesBuild(root, file string, closure map[string]bool) bool {
	if closure[file] || file == "go.mod" || file == "go.sum" {
		return true
	}
	// Existing files use the resolved list. A missing file, deleted or renamed away, is one only the tree before held:
	// it may have been a source of a package in the closure, or matched a directory or glob before deletion, so that
	// coverage is retained conservatively.
	if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(file))); !errors.Is(err, os.ErrNotExist) {
		return err != nil
	}
	if closure[path.Dir(file)] && Unlisted(file) {
		return true
	}
	for key := range closure {
		pattern, embedded := strings.CutPrefix(key, "embed:")
		if !embedded {
			continue
		}
		for candidate := file; candidate != "."; candidate = path.Dir(candidate) {
			if matched, _ := path.Match(pattern, candidate); matched {
				return true
			}
		}
	}
	return false
}
