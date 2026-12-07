//go:build wholetree

// The invariant packages' check reads the repository's folders, so go test would count the tree among this package's
// inputs: built apart, it runs in the landing's invariants stage (TestTheLoopsSuitesReadOnlyTheirOwnPackages).

package landing

import (
	"os"
	"path/filepath"
	"testing"
)

// TestInvariantPackagesExist holds the invariant stage to packages the tree
// has: a renamed one would let the stage pass over nothing.
func TestInvariantPackagesExist(t *testing.T) {
	t.Parallel()
	for _, pattern := range invariantPackages {
		if info, err := os.Stat(filepath.Join("..", "..", filepath.FromSlash(pattern))); err != nil || !info.IsDir() {
			t.Errorf("invariant package %s is not a directory of the tree: %v", pattern, err)
		}
	}
}
