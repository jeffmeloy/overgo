package dataroot

import (
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/testcheck"
)

// TestAdminTreesAreNotData holds a walk of the data root's trees to their data (SQA-752): WalkData gives no entry of a
// checkout's administration, .git or .cache at any depth, directory or file, nor anything under one, and walks a root
// that is itself so named.
func TestAdminTreesAreNotData(t *testing.T) {
	t.Parallel()
	root := t.TempDir()
	for _, name := range []string{
		"model.safetensors", "source/train.py", ".git/lfs/objects/weights", ".cache/huggingface/download/model.metadata",
		"source/.git/HEAD", "vendor/.git", "vendor/.cache", "vendor/code.py",
	} {
		testcheck.WriteTextFile(t, root, name, "x")
	}
	walked := func(root string) []string {
		t.Helper()
		var seen []string
		testcheck.NoError(t, WalkData(root, func(path string, entry fs.DirEntry, err error) error {
			if err != nil || entry.IsDir() {
				return err
			}
			seen = append(seen, filepath.ToSlash(testcheck.Must(filepath.Rel(root, path))(t)))
			return nil
		}))
		return seen
	}
	if got, want := walked(root), []string{"model.safetensors", "source/train.py", "vendor/code.py"}; !slices.Equal(got, want) {
		t.Errorf("WalkData gave %q, want the data alone, %q", got, want)
	}
	if got, want := walked(filepath.Join(root, ".git")), []string{"lfs/objects/weights"}; !slices.Equal(got, want) {
		t.Errorf("WalkData of an administration it was given gave %q, want %q", got, want)
	}
	if _, err := os.Stat(filepath.Join(root, ".git")); err != nil || !IsAdmin(".git") || !IsAdmin(".cache") || IsAdmin("source") {
		t.Error("IsAdmin names other than a checkout's administration")
	}
}
