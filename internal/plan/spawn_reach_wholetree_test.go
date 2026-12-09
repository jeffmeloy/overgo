//go:build wholetree

// The spawn sweep reads every test file of every package of the tree, so go test would key this package's suite on the
// whole tree: built apart, it runs in the landing's invariants stage (SQA-721).

package plan

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/testcheck"
)

// TestEveryPackagesTestsAreReadForSpawnsWhole holds SQA-691's sweep: TestSpawns reads every test file of every package
// of the tree, each call to start a process among them, without failing on any shape a call takes (an index of a
// variable had panicked it on cmd/loop's tests).
func TestEveryPackagesTestsAreReadForSpawnsWhole(t *testing.T) {
	t.Parallel()
	root := filepath.Join("..", "..")
	for _, top := range []string{"cmd", "internal"} {
		testcheck.NoError(t, filepath.WalkDir(filepath.Join(root, top), func(path string, entry os.DirEntry, err error) error {
			if err != nil || !entry.IsDir() || entry.Name() == "testdata" {
				return err
			}
			if tests, _ := filepath.Glob(filepath.Join(path, "*_test.go")); len(tests) > 0 {
				relative := testcheck.Must(filepath.Rel(root, path))(t)
				TestSpawns(root, "./"+filepath.ToSlash(relative), "TestNoSuchTestReachesAnything")
			}
			return nil
		}))
	}
}
