package pathidentity

import (
	"path/filepath"
	"testing"
)

// TestAPathIsWithinARootOnlyWhereItIsSpelledFromIt holds Relative to containment by spelling: a root is within itself
// ("."), a descendant is within with its relative spelling, a sibling sharing the root's prefix, a parent and a name
// beginning ".." beside it are not, and a Windows-era root, which on Linux no absolute path can be spelled from, holds
// nothing and fails nothing.
func TestAPathIsWithinARootOnlyWhereItIsSpelledFromIt(t *testing.T) {
	t.Parallel()
	root := filepath.FromSlash("/data/models")
	for _, test := range []struct {
		root, path, relative string
		within               bool
	}{
		{root: root, path: root, relative: ".", within: true},
		{root: root, path: filepath.FromSlash("/data/models/Un-0/config.json"), relative: filepath.FromSlash("Un-0/config.json"), within: true},
		{root: root + string(filepath.Separator), path: filepath.FromSlash("/data/models/./Un-0/"), relative: "Un-0", within: true},
		{root: root, path: filepath.FromSlash("/data/models/..dots"), relative: "..dots", within: true},
		{root: root, path: filepath.FromSlash("/data/models-old/x"), within: false},
		{root: root, path: filepath.FromSlash("/data"), within: false},
		{root: root, path: filepath.FromSlash("/data/models/../datasets"), within: false},
		{root: `C:\Users\jeffm`, path: filepath.FromSlash("/data/models/Self-Forcing/checkpoints/self_forcing_dmd.pt"), within: false},
		{root: root, path: `C:\Users\jeffm\overgo_data\models`, within: false},
		{root: filepath.FromSlash("../elsewhere"), path: "here", within: false},
	} {
		relative, within := Relative(test.root, test.path)
		if relative != test.relative || within != test.within || Within(test.root, test.path) != test.within {
			t.Errorf("Relative(%q, %q) = %q, %t; want %q, %t", test.root, test.path, relative, within, test.relative, test.within)
		}
	}
}
