//go:build wholetree

// The lazy-state check reads the production sources of sixteen packages of the module, so go test would key this
// package's suite on each of them: built apart, it runs in the landing's invariants stage (SQA-721).

package landing

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestAnEditToAPackagesStateOwesOnlyItsReaders holds the shared packages' production state lazy: no package variable's
// initializer runs the module's code, which runs at every test binary's start, so every test is recorded executing it,
// and an edit to it, or to what it calls, owes them all (ee64ab11c's edit of cmd/validate owed all 353 of its model-lane
// tests). A value made at its first use (sync.OnceValue), plain data or a constant is read only by the tests that read
// it.
func TestAnEditToAPackagesStateOwesOnlyItsReaders(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	for _, directory := range []string{
		"cmd/loop", "cmd/validate", "internal/landing", "internal/latentimage", "internal/model", "internal/modelrecipe",
		"internal/gomodule", "internal/overgodb", "internal/plan", "internal/processcontrol", "internal/processlock", "internal/quant", "internal/recipe",
		"internal/tokenizer", "internal/trainingprogram", "internal/workflowrecipe",
	} {
		files := testcheck.Must(filepath.Glob(filepath.Join(root, filepath.FromSlash(directory), "*.go")))(t)
		for _, file := range files {
			if strings.HasSuffix(file, "_test.go") {
				continue
			}
			fset := token.NewFileSet()
			parsed := testcheck.Must(parser.ParseFile(fset, file, testcheck.Must(os.ReadFile(file))(t), parser.SkipObjectResolution))(t)
			for _, declaration := range parsed.Decls {
				general, isGeneral := declaration.(*ast.GenDecl)
				if !isGeneral || general.Tok != token.VAR {
					continue
				}
				for _, single := range specsKeyedAlone(general) {
					if effectful(single, parsed) {
						t.Errorf("%s: %s runs the module's code as its package initializes; make it a value made at its first use (sync.OnceValue), plain data or a constant",
							fset.Position(single.Pos()), strings.Join(declaredNames(single), ", "))
					}
				}
			}
		}
	}
}
