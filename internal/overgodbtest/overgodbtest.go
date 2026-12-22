// Package overgodbtest opens the throwaway stores tests read and write, each in one call: the test ends at once when
// the store cannot open, and the store closes, its close checked, when the test and its subtests end.
package overgodbtest

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"syscall"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/gguf"
	"overgo/internal/overgodb"
	"overgo/internal/pathidentity"
	"overgo/internal/testcheck"
)

// DataRoot creates a temporary single-root layout (overgodb-store, models,
// checkpoints, datasets, references) and opens its store for the test.
func DataRoot(t testing.TB) (dataroot.Roots, *overgodb.Store) {
	t.Helper()
	return initDataRoot(t, t.TempDir())
}

// ScratchDataRootDir creates a temporary single-root layout in the test's own
// temporary folder (without opening its store yet), declaring that it reads
// files from the data root at sourceBase, read-only (dataroot.SourceDeclaration): its
// store records a live model it reads where it lies, as a source location, and
// a model staged into it (StageFile, StageDir, StageModel) is linked from its
// temporary folder, so nothing is created under the live data root. It had
// been made in that root's scratch, so its hard links crossed no device
// (SQA-622).
func ScratchDataRootDir(t testing.TB, sourceBase string) dataroot.Roots {
	t.Helper()
	if sourceBase == "" {
		t.Fatal("overgodbtest: a scratch data root names the data root it reads from")
	}
	base := t.TempDir()
	source := testcheck.Must(filepath.Abs(sourceBase))(t)
	testcheck.NoError(t, os.WriteFile(filepath.Join(base, dataroot.SourceDeclaration), []byte(source), 0o600))
	roots := dataroot.ForBase(base)
	for _, dir := range []string{roots.Models, roots.Checkpoints, roots.Datasets, roots.RoleRoot(dataroot.RoleReferences)} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}
	return roots
}

// ScratchDataRoot creates a temporary single-root layout reading from the data
// root at sourceBase (ScratchDataRootDir) and opens its store for the test.
func ScratchDataRoot(t testing.TB, sourceBase string) (dataroot.Roots, *overgodb.Store) {
	t.Helper()
	roots := ScratchDataRootDir(t, sourceBase)
	return roots, Create(t, roots.Store)
}

func initDataRoot(t testing.TB, base string) (dataroot.Roots, *overgodb.Store) {
	t.Helper()
	roots := dataroot.ForBase(base)
	for _, dir := range []string{roots.Models, roots.Checkpoints, roots.Datasets, roots.RoleRoot(dataroot.RoleReferences)} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}
	return roots, Create(t, roots.Store)
}

// Hard links change the source inode's ctime twice, at staging and cleanup.
// A scratch store can already read its declared source by symbolic link.
func stageLink(dst, src string) error {
	for dir := filepath.Dir(dst); dir != filepath.Dir(dir); dir = filepath.Dir(dir) {
		if !dataroot.ValidRole(dataroot.Role(filepath.Base(dir))) {
			continue
		}
		base, err := dataroot.ReadSource(filepath.Dir(dir))
		if err != nil {
			return err
		}
		if base != "" && pathidentity.Within(base, src) {
			return os.Symlink(src, dst)
		}
	}
	err := os.Link(src, dst)
	if errors.Is(err, syscall.EXDEV) {
		return os.Symlink(src, dst)
	}
	return err
}

// linkFile places src at dst without copying its bytes.
func linkFile(dst, src string) (string, error) {
	realSrc, err := pathidentity.Canonical(src)
	if err != nil {
		return "", err
	}
	srcInfo, err := os.Stat(realSrc)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o700); err != nil {
		return "", err
	}
	existing, held, err := pathidentity.Present(dst)
	if err != nil {
		return "", err
	}
	if held {
		if os.SameFile(srcInfo, existing) {
			return dst, nil
		}
		if err := os.Remove(dst); err != nil {
			return "", err
		}
	}
	if err := stageLink(dst, realSrc); err != nil {
		return "", fmt.Errorf("overgodbtest: link %s to %s: %w", realSrc, dst, err)
	}
	return dst, nil
}

// StageFile links src at dst inside a private data root (linkFile), failing the test on error.
func StageFile(t testing.TB, dst, src string) string {
	t.Helper()
	return testcheck.Must(linkFile(dst, src))(t)
}

// linkDir mirrors srcDir's directory tree at dstDir via linkFile, its checkout's administration left out
// (dataroot.WalkData): no model reads it, and linked it had staged thousands of .git/lfs and .cache/huggingface files
// into test scratch (SQA-752).
func linkDir(dstDir, srcDir string) (string, error) {
	realSrc, err := pathidentity.Canonical(srcDir)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(dstDir, 0o700); err != nil {
		return "", err
	}
	if err := walkCheckout(realSrc, func(path string, entry fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		rel, err := filepath.Rel(realSrc, path)
		if err != nil || rel == "." {
			return err
		}
		target := filepath.Join(dstDir, rel)
		if entry.IsDir() {
			return os.MkdirAll(target, 0o700)
		}
		_, err = linkFile(target, path)
		return err
	}); err != nil {
		return "", err
	}
	return dstDir, nil
}

// walkCheckout walks a checkout at root as filepath.WalkDir does, as a copy of it that must still prove where it came
// from reads it: its git metadata kept, since registration reads the source commit, origin and tracked bytes from it,
// and its LFS object store (.git/lfs, a second copy of the weights) and download caches (.cache) left out (SQA-752).
// Staging a model without .git had refused every registration a test made of it (TestASRCPUBaselineAcceptance at
// 1a58a108d).
func walkCheckout(root string, fn fs.WalkDirFunc) error {
	return filepath.WalkDir(root, func(path string, entry fs.DirEntry, err error) error {
		switch {
		case entry == nil || path == root || !entry.IsDir():
			return fn(path, entry, err)
		case entry.Name() == ".cache" || entry.Name() == "lfs" && filepath.Base(filepath.Dir(path)) == ".git":
			return filepath.SkipDir
		}
		return fn(path, entry, err)
	})
}

// StageDir mirrors srcDir's directory tree at dstDir inside a private data root.
func StageDir(t testing.TB, dstDir, srcDir string) string {
	t.Helper()
	return testcheck.Must(linkDir(dstDir, srcDir))(t)
}

// StageModel stages a read-only live model (file, multi-shard GGUF via
// gguf.File.SourcePaths, or directory) into roots.Models by links (linkFile),
// failing the test on error.
func StageModel(t testing.TB, roots dataroot.Roots, src string) string {
	t.Helper()
	realSrc := testcheck.Must(pathidentity.Canonical(src))(t)
	info := testcheck.Must(os.Stat(realSrc))(t)
	dst := filepath.Join(roots.Models, filepath.Base(realSrc))
	if info.IsDir() {
		return StageDir(t, dst, realSrc)
	}
	// A GGUF stages the shards it reads; a file of another kind stages itself.
	sources := []string{realSrc}
	switch file, openErr := gguf.Open(realSrc); {
	case errors.Is(openErr, gguf.ErrNotGGUF):
	case openErr != nil:
		t.Fatal(openErr)
	default:
		if paths := file.SourcePaths(); len(paths) > 0 {
			sources = paths
		}
		testcheck.NoError(t, file.Close())
	}
	for _, shard := range sources {
		realShard := testcheck.Must(pathidentity.Canonical(shard))(t)
		StageFile(t, filepath.Join(roots.Models, filepath.Base(realShard)), realShard)
	}
	return dst
}

// Open opens the store at directory, as overgodb.Open does, for the rest of the test.
func Open(t testing.TB, directory string) *overgodb.Store {
	t.Helper()
	return held(t, overgodb.Open, directory)
}

// Create creates the store at directory, as overgodb.Create does, for the rest of the test.
func Create(t testing.TB, directory string) *overgodb.Store {
	t.Helper()
	return held(t, overgodb.Create, directory)
}

// OpenReadOnly opens the store at directory for reading, as overgodb.OpenReadOnly does, for the rest of the test.
func OpenReadOnly(t testing.TB, directory string) *overgodb.Store {
	t.Helper()
	return held(t, overgodb.OpenReadOnly, directory)
}

// held opens the store at directory through open and closes it when the test ends.
func held(t testing.TB, open func(string) (*overgodb.Store, error), directory string) *overgodb.Store {
	t.Helper()
	store := testcheck.Must(open(directory))(t)
	t.Cleanup(func() { testcheck.NoError(t, store.Close()) })
	return store
}

// MainDataRoot runs a package's untagged tests, from its TestMain, on a data root of their own under the temporary
// directory, removed after them, and its tests built with the cycle's tags on the live one they read, its store withheld
// (dataroot.RealDataTests): a package whose tests run the gate's machinery, which keeps its temporary folder in the data
// root's scratch, or the page's, which finds FFmpeg through the data root's record of its runtimes, had used the live
// root, which an untagged test may not open (dataroot's testReach).
func MainDataRoot(m *testing.M) int {
	if dataroot.RealDataTests {
		return m.Run()
	}
	base, err := os.MkdirTemp("", "overgo-data-root-")
	if err == nil {
		err = errors.Join(os.Mkdir(dataroot.ForBase(base).Store, 0o700), os.Setenv(dataroot.Env, base))
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "overgodbtest:", err)
		return 1
	}
	defer func() { _ = os.RemoveAll(base) }()
	return m.Run()
}
