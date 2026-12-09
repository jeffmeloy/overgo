package suitetest

import (
	"io"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/envsetting"
	"overgo/internal/testevidence"
)

// TestASuiteIsHeldToItsOwnPackage holds a held suite's end (OwnReads) to what it read (SQA-721): a file of its own
// package, the go.mod files above it, a dependency it names, by a file or a folder, and a file outside the module pass;
// a file of another package and the tree's identity are each said and fail a passing run, and a failed run keeps its
// own code.
func TestASuiteIsHeldToItsOwnPackage(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	directory, other := filepath.Join(root, "internal", "held"), filepath.Join(root, "internal", "other")
	ownReads := func() testevidence.Reads {
		return testevidence.Reads{
			Opened: map[string]bool{filepath.Join(directory, "own.txt"): true, filepath.Join(root, "docs", "data", "a.json"): true,
				filepath.Join(root, "README.md"): true, filepath.Join(t.TempDir(), "elsewhere"): true},
			Looked:      map[string]bool{filepath.Join(root, "internal", "go.mod"): false, filepath.Join(root, "go.mod"): true},
			Environment: map[string]string{"HOME": "/home"},
		}
	}
	dependencies := []string{"docs/data/", "README.md"}
	var said strings.Builder
	if code := held(0, ownReads(), root, directory, dependencies, &said); code != 0 || said.Len() != 0 {
		t.Errorf("a suite that read its own package and its dependencies ended %d, saying %q", code, said.String())
	}
	reads := ownReads()
	reads.Opened[filepath.Join(other, "other.go")] = true
	reads.Looked[filepath.Join(other, "absent.go")] = false
	reads.Environment[envsetting.TreeIdentity] = "a tree"
	if code := held(0, reads, root, directory, dependencies, &said); code != 1 {
		t.Errorf("a passing suite that read outside its package ended %d, want 1", code)
	}
	for _, read := range []string{"internal/other/other.go", "internal/other/absent.go", "the tree's identity " + envsetting.TreeIdentity} {
		if !strings.Contains(said.String(), "read "+read+",") {
			t.Errorf("the end said %q, want %s named", said.String(), read)
		}
	}
	if strings.Count(said.String(), "\n") != 3 {
		t.Errorf("the end said %q, want the three reads outside alone", said.String())
	}
	if code := held(2, reads, root, directory, dependencies, io.Discard); code != 2 {
		t.Errorf("a failed suite that read outside its package ended %d, want its own 2", code)
	}
}
