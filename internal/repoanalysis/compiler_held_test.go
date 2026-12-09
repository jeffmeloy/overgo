package repoanalysis

import (
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestTheCompilerHoldsWhatTheRulesHeld holds the boundaries that rules had read the tree for and the compiler now
// refuses to break (native-go-test/compiler-held): the active tool catalog's alias is agenttool's unexported
// constant, so no other package can bind it, where a rule had counted its bindings; and internal/server imports
// capabilityruntime, so the import back is a cycle, where a rule had listed it among the packages capabilityruntime's
// peers may not import. The rules whose types the tree no longer holds (modelrecipe.ModelPrototype,
// runrecord.RoutingDecision) had refused what no source could write.
func TestTheCompilerHoldsWhatTheRulesHeld(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	sources := testcheck.Must(parser.ParseDir(token.NewFileSet(), filepath.Join(root, "internal", "agenttool"), nil, parser.SkipObjectResolution))(t)
	for _, parsed := range sources {
		for name, file := range parsed.Files {
			for _, declaration := range file.Decls {
				general, isGeneral := declaration.(*ast.GenDecl)
				if !isGeneral {
					continue
				}
				for _, spec := range general.Specs {
					if value, isValue := spec.(*ast.ValueSpec); isValue && slices.ContainsFunc(value.Names, func(named *ast.Ident) bool { return named.Name == "ActiveCatalogAlias" }) {
						t.Errorf("%s exports the active tool catalog's alias: another package can bind it", name)
					}
				}
			}
		}
	}
	imports := func(directory string) (paths []string) {
		parsed := testcheck.Must(parser.ParseDir(token.NewFileSet(), filepath.Join(root, filepath.FromSlash(directory)), nil, parser.ImportsOnly))(t)
		for _, pkg := range parsed {
			for name, file := range pkg.Files {
				if !strings.HasSuffix(name, "_test.go") {
					for _, spec := range file.Imports {
						paths = append(paths, testcheck.Must(strconv.Unquote(spec.Path.Value))(t))
					}
				}
			}
		}
		return paths
	}
	if !slices.Contains(imports("internal/server"), "overgo/internal/capabilityruntime") {
		t.Error("internal/server no longer imports capabilityruntime: the cycle that refused capabilityruntime's import of it holds nothing, and the rule must name it again")
	}
}
