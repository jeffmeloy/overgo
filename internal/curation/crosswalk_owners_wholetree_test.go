//go:build wholetree

// The owners check reads the Go files of every package the crosswalk names, so go test would key this package's suite
// on those packages: built apart, it runs where the whole-tree checks run.

package curation

import (
	"go/ast"
	"path"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/gosyntax"
	"overgo/internal/testcheck"
)

// declaredNames are the top-level names one package's production files declare: functions, types, variables and
// constants by name, methods as Type.Method.
func declaredNames(t *testing.T, root, pkg string) map[string]bool {
	t.Helper()
	snapshot := testcheck.Must(gosyntax.DiscoverGo(root, pkg))(t)
	names := map[string]bool{}
	for _, file := range snapshot.Files {
		if path.Dir(filepath.ToSlash(file.Path)) != pkg || strings.HasSuffix(file.Path, "_test.go") {
			continue
		}
		syntax := testcheck.Must(file.Syntax())(t)
		for _, declaration := range syntax.Decls {
			switch declaration := declaration.(type) {
			case *ast.FuncDecl:
				name := declaration.Name.Name
				if declaration.Recv != nil && len(declaration.Recv.List) == 1 {
					receiver := declaration.Recv.List[0].Type
					if star, ok := receiver.(*ast.StarExpr); ok {
						receiver = star.X
					}
					if index, ok := receiver.(*ast.IndexExpr); ok {
						receiver = index.X
					}
					if identifier, ok := receiver.(*ast.Ident); ok {
						name = identifier.Name + "." + name
					}
				}
				names[name] = true
			case *ast.GenDecl:
				for _, spec := range declaration.Specs {
					switch spec := spec.(type) {
					case *ast.TypeSpec:
						names[spec.Name.Name] = true
					case *ast.ValueSpec:
						for _, identifier := range spec.Names {
							names[identifier.Name] = true
						}
					}
				}
			}
		}
	}
	return names
}

// TestEveryCrosswalkOwnerIsDeclared resolves every existing Go place the crosswalk names by string against the tree,
// so a rename or deletion of an owner, a reused reader or a named duplicate fails here; the places internal/curation can
// import are bound by value and kept by the compiler. A package the crosswalk says an owner is to be made in may not
// exist yet.
func TestEveryCrosswalkOwnerIsDeclared(t *testing.T) {
	t.Parallel()
	root := filepath.Join("..", "..")
	declared := map[string]map[string]bool{}
	for _, entry := range Crosswalk() {
		for _, place := range append(append([]GoOwner{entry.Owner}, entry.Reuses...), entry.Duplicates...) {
			if place.State != OwnerExists || place.Bound != nil {
				continue
			}
			if declared[place.Package] == nil {
				declared[place.Package] = declaredNames(t, root, place.Package)
			}
			if !declared[place.Package][place.Symbol] {
				t.Errorf("entry %q names %s.%s, which the tree does not declare", entry.Name, place.Package, place.Symbol)
			}
		}
	}
}
