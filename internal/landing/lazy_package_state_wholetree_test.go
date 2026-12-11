//go:build wholetree

// The lazy-state check reads the production sources of every package of the module, so go test would key this
// package's suite on each of them: built apart, it runs in the landing's invariants stage (SQA-721).

package landing

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/testcheck"
)

// TestAnEditToAPackagesStateOwesOnlyItsReaders holds every production package's state under cmd/ and internal/ lazy: no
// package variable's initializer runs the module's code, which runs at every test binary's start, so every test is
// recorded executing it, and an edit to it, or to what it calls, owes them all (ee64ab11c's edit of cmd/validate owed all
// 353 of its model-lane tests). A value made at its first use (sync.OnceValue), plain data or a constant is read only by
// the tests that read it. The packages are found from the tree: a hand-kept list had let cac421021 give processcontrol,
// which 150 packages import, a package-level os.Getwd (SQA-759).
func TestAnEditToAPackagesStateOwesOnlyItsReaders(t *testing.T) {
	t.Parallel()
	root := testcheck.RepoRoot(t)
	captured := map[string]bool{}
	for _, top := range []string{"internal", "cmd"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(root, top), func(file string, entry fs.DirEntry, err error) error {
			// go builds no package under testdata, or a directory named with a leading dot or underscore.
			if err == nil && entry.IsDir() && (entry.Name() == "testdata" || strings.HasPrefix(entry.Name(), ".") || strings.HasPrefix(entry.Name(), "_")) {
				return fs.SkipDir
			}
			if err != nil || entry.IsDir() || !strings.HasSuffix(file, ".go") || strings.HasSuffix(file, "_test.go") {
				return err
			}
			fset := token.NewFileSet()
			parsed := testcheck.Must(parser.ParseFile(fset, file, testcheck.Must(os.ReadFile(file))(t), parser.SkipObjectResolution))(t)
			for _, declaration := range parsed.Decls {
				general, isGeneral := declaration.(*ast.GenDecl)
				if !isGeneral || general.Tok != token.VAR {
					continue
				}
				for _, single := range specsKeyedAlone(general) {
					key := filepath.ToSlash(testcheck.Must(filepath.Rel(root, file))(t)) + " " + strings.Join(declaredNames(single), ", ")
					if _, intended := startCaptures[key]; intended && effectful(single, parsed) {
						captured[key] = true
						continue
					}
					if effectful(single, parsed) {
						t.Errorf("%s: %s runs the module's code as its package initializes; make it a value made at its first use (sync.OnceValue), plain data or a constant",
							fset.Position(single.Pos()), strings.Join(declaredNames(single), ", "))
					}
				}
			}
			return nil
		}))
	}
	for key := range startCaptures {
		if !captured[key] {
			t.Errorf("%s no longer reads anything as its package starts; take it out of startCaptures", key)
		}
	}
}

// startCaptures are the package variables read as the process starts by intent, each with why its first use is too
// late, by file and name.
var startCaptures = map[string]string{
	"internal/dataroot/test_reach.go liveRoot": "the data root this process was started with: a test's t.Setenv changes the setting after, so read at its first use it would name a fixture's root",
}
