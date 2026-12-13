package testcheck

import (
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// RepoRoot finds the nearest parent directory containing go.mod.
func RepoRoot(t testing.TB) string {
	t.Helper()
	directory, err := os.Getwd()
	NoError(t, err)
	for {
		_, err := os.Stat(filepath.Join(directory, "go.mod"))
		if err == nil {
			return directory
		}
		if !errors.Is(err, fs.ErrNotExist) {
			t.Fatal(err)
		}
		parent := filepath.Dir(directory)
		if parent == directory {
			t.Fatal("testcheck: repository root not found")
		}
		directory = parent
	}
}

// FixturePath resolves one repository fixture named by its whole path under
// fixtures/ (for example "fixtures/rae/decoder.json").
func FixturePath(t testing.TB, fixture string) string {
	t.Helper()
	if !strings.HasPrefix(fixture, "fixtures/") {
		t.Fatalf("testcheck.FixturePath: fixture %q must start with \"fixtures/\"", fixture)
	}
	return filepath.Join(RepoRoot(t), filepath.FromSlash(fixture))
}

// WriteTextFile writes a repository-relative text fixture, creating parents.
func WriteTextFile(t testing.TB, root, name, content string, permissions ...fs.FileMode) {
	t.Helper()
	path := filepath.Join(root, filepath.FromSlash(name))
	NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
	mode := fs.FileMode(0o644)
	if len(permissions) > 0 {
		mode = permissions[0]
	}
	NoError(t, os.WriteFile(path, []byte(content), mode))
}

// Tree is every path under root, root among them, in walk order: what a test compares before and after an act to show
// the act made nothing there (staging and activation leave the data root they read from as it was).
func Tree(t testing.TB, root string) []string {
	t.Helper()
	var paths []string
	NoError(t, filepath.WalkDir(root, func(path string, _ fs.DirEntry, err error) error {
		paths = append(paths, path)
		return err
	}))
	return paths
}
