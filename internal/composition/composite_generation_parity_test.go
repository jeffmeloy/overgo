//go:build modeltest

package composition_test

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

func TestCompositeGenerationParity(t *testing.T) {
	root := testcheck.RepoRoot(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	// Promotion trials are fixtures; keep their publications out of live authority.
	directory := t.TempDir()
	testcheck.NoError(t, os.MkdirAll(filepath.Join(directory, "overgodb-store"), 0o700))
	for name, target := range map[string]string{
		"models":      roots.Models,
		"checkpoints": roots.Checkpoints,
		"datasets":    roots.Datasets,
		"references":  roots.References(),
	} {
		if _, err := os.Stat(target); err == nil {
			testcheck.NoError(t, os.Symlink(target, filepath.Join(directory, name)))
		}
	}
	t.Setenv(dataroot.Env, directory)
	testcheck.NoError(t, runCompositeGeneration(root))
}
