package scorecard

import (
	"context"
	"fmt"
	"slices"
	"strings"

	"overgo/internal/gosource"
)

// A cycle measures what the commands its cells run execute, so a commit moves what it measures
// only when it changes a Go package in the closure of one of them, a file such a package embeds,
// the module's own requirements, or a file the kernels live in. The closure is what go list reports,
// not a list kept by hand. surfacePrefixes are the paths outside Go packages a cell's computation reads.
var surfacePrefixes = []string{"kernels/"}

// CommandClosure lists what the binary go builds for build, a go list's arguments, reads of the checkout at root: each
// package of the module root declares it links, by its directory under root, the files each compiles (gosource.Package.Compiled: its Go and assembly among them, and, where
// build asks for a test binary (-test), the test files compiled into it), its sources the build's constraints leave
// out, the files those embed and the patterns that named them. It is the closure a cell's reach
// (cmd/validate reachedCells) reads, through TouchesSurface, so a change inside a cell's command reaches that cell:
// reach had read a table of one package a task, which left out what cmd/evaluate and cmd/recipe import beside it
// (SQA-780).
func CommandClosure(ctx context.Context, root string, build ...string) (map[string]bool, error) {
	graph, err := gosource.ListGraph(ctx, root, true, build...)
	if err != nil {
		return nil, fmt.Errorf("go list the cycle's commands: %w", err)
	}
	return gosource.BuildFiles(root, graph), nil
}

// TouchesSurface reports whether a changed file moves what the commands of closure measure: a file the closure names as
// compiled (its Go, assembly and every other source gosource.Package.Compiled names, tests a test binary compiles
// among them) or embedded, the module's requirements, or a path under a surface prefix.
func TouchesSurface(root, file string, closure map[string]bool) bool {
	return slices.ContainsFunc(surfacePrefixes, func(prefix string) bool { return strings.HasPrefix(file, prefix) }) || gosource.TouchesBuild(root, file, closure)
}
