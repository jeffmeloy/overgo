//go:build wholetree

// The lazy-state check reads the production sources of every package of the module, so go test would key this
// package's suite on each of them: built apart, it runs in the landing's invariants stage (SQA-721).

package landing

import (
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
			name := filepath.ToSlash(testcheck.Must(filepath.Rel(root, file))(t))
			if err := checkInitializers(name, parsed, func(p token.Pos) int { return fset.PositionFor(p, false).Line }, captured); err != nil {
				t.Error(err)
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
