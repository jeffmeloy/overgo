package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// cudaDriver is the package that binds the card's driver: a package whose import closure holds it links the device
// runtime into every binary that imports it.
const cudaDriver = "overgo/internal/cuda/driver"

// TestNoRuntimePackageRunsAnInit refuses an init function in a runtime package's source: its setup happens once, at its
// first use (a sync.Once), so a binary that imports it - every one that imports internal/server, its browser tests
// among them - runs none of it at startup, and no test records it in its executed reach for having started (SQA-823).
// A runtime package is read from the tree's own import graph, not named: a library package (any but a main package)
// whose import closure holds the CUDA driver binding (cudaDriver), the line runtime-types-apart drew between the
// runtimes and the types the web UI layer shares with them. A command's main package keeps its own startup.
func TestNoRuntimePackageRunsAnInit(t *testing.T) {
	t.Parallel()
	root := testcheck.Must(filepath.Abs(checkoutRoot))(t)
	packages := testcheck.Must(goListEnv(t.Context(), root, nil, nil, "./..."))(t)
	imports := make(map[string][]string, len(packages))
	for _, listed := range packages {
		imports[listed.ImportPath] = listed.Imports
	}
	links := map[string]bool{}
	var linksDriver func(path string) bool
	linksDriver = func(path string) bool {
		if known, seen := links[path]; seen {
			return known
		}
		links[path] = path == cudaDriver
		if slices.ContainsFunc(imports[path], linksDriver) {
			links[path] = true
		}
		return links[path]
	}
	var runtimes []string
	for _, listed := range packages {
		if listed.Name == "main" || !linksDriver(listed.ImportPath) {
			continue
		}
		runtimes = append(runtimes, listed.ImportPath)
		for _, file := range listed.GoFiles {
			path := filepath.Join(listed.Dir, file)
			parsed := testcheck.Must(parser.ParseFile(token.NewFileSet(), path, nil, parser.SkipObjectResolution))(t)
			for _, declaration := range parsed.Decls {
				if function, isFunction := declaration.(*ast.FuncDecl); isFunction && function.Recv == nil && function.Name.Name == "init" {
					relative := testcheck.Must(filepath.Rel(root, path))(t)
					t.Errorf("%s: runtime package %s runs an init at every start of a binary that imports it; set it up once, at its first use (sync.Once)", filepath.ToSlash(relative), listed.ImportPath)
				}
			}
		}
	}
	// The graph names the runtimes: the driver binding itself, the server every browser test imports, and the libraries
	// between them.
	for _, want := range []string{cudaDriver, "overgo/internal/cuda/cublas", "overgo/internal/server"} {
		if !slices.Contains(runtimes, want) {
			t.Fatalf("the import graph names %d runtime packages, %s not among them", len(runtimes), want)
		}
	}
}
