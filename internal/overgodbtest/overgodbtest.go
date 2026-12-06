// Package overgodbtest opens the throwaway stores tests read and write, each in one call: the test ends at once when
// the store cannot open, and the store closes, its close checked, when the test and its subtests end.
package overgodbtest

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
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

// CreateScratchDataRoot creates a temporary single-root directory layout under
// <liveBase>/scratch (without opening its store) so same-volume hard links
// (LinkFile, LinkDir, LinkModel) stage read-only live artifacts inside the
// private data root with no /tmp or copy fallback.
func CreateScratchDataRoot(liveBase string) (dataroot.Roots, func(), error) {
	if liveBase == "" {
		return dataroot.Roots{}, nil, errors.New("overgodbtest: scratch data root requires live data root base")
	}
	scratch := dataroot.ForBase(liveBase).Scratch()
	if err := os.MkdirAll(scratch, 0o755); err != nil {
		return dataroot.Roots{}, nil, err
	}
	base, err := os.MkdirTemp(scratch, fmt.Sprintf("pid-%d-overgodbtest-*", os.Getpid()))
	if err != nil {
		return dataroot.Roots{}, nil, err
	}
	cleanup := func() {
		_ = os.RemoveAll(base)
	}
	roots := dataroot.ForBase(base)
	for _, dir := range []string{roots.Models, roots.Checkpoints, roots.Datasets, roots.References()} {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			cleanup()
			return dataroot.Roots{}, nil, err
		}
	}
	return roots, cleanup, nil
}

// ScratchDataRootDir creates a temporary single-root directory layout under
// <liveBase>/scratch (without opening its store yet) and registers cleanup.
func ScratchDataRootDir(t testing.TB, liveBase string) dataroot.Roots {
	t.Helper()
	roots, cleanup, err := CreateScratchDataRoot(liveBase)
	testcheck.NoError(t, err)
	t.Cleanup(cleanup)
	return roots
}

// ScratchDataRoot creates a temporary single-root layout under
// <liveBase>/scratch and opens its store for the test.
func ScratchDataRoot(t testing.TB, liveBase string) (dataroot.Roots, *overgodb.Store) {
	t.Helper()
	roots := ScratchDataRootDir(t, liveBase)
	return roots, Create(t, roots.Store)
}

func initDataRoot(t testing.TB, base string) (dataroot.Roots, *overgodb.Store) {
	t.Helper()
	roots := dataroot.ForBase(base)
	for _, dir := range []string{roots.Models, roots.Checkpoints, roots.Datasets, roots.References()} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}
	return roots, Create(t, roots.Store)
}

// LinkFile places src at dst via a same-volume hard link with no copy fallback
// so canonical paths stay inside the private data root without copying bytes.
func LinkFile(dst, src string) (string, error) {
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
	if existing, err := os.Stat(dst); err == nil {
		if os.SameFile(srcInfo, existing) {
			return dst, nil
		}
		if err := os.Remove(dst); err != nil {
			return "", err
		}
	}
	if err := os.Link(realSrc, dst); err != nil {
		return "", fmt.Errorf("overgodbtest: link %s to %s: %w", realSrc, dst, err)
	}
	return dst, nil
}

// StageFile hard-links src at dst inside a private data root, failing the test on error.
func StageFile(t testing.TB, dst, src string) string {
	t.Helper()
	return testcheck.Must(LinkFile(dst, src))(t)
}

// LinkDir mirrors srcDir's directory tree at dstDir via LinkFile.
func LinkDir(dstDir, srcDir string) (string, error) {
	realSrc, err := pathidentity.Canonical(srcDir)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(dstDir, 0o700); err != nil {
		return "", err
	}
	if err := filepath.WalkDir(realSrc, func(path string, entry fs.DirEntry, walkErr error) error {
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
		_, err = LinkFile(target, path)
		return err
	}); err != nil {
		return "", err
	}
	return dstDir, nil
}

// StageDir mirrors srcDir's directory tree at dstDir inside a private data root.
func StageDir(t testing.TB, dstDir, srcDir string) string {
	t.Helper()
	return testcheck.Must(LinkDir(dstDir, srcDir))(t)
}

// LinkModel stages a read-only model directory, single file, or multi-shard
// GGUF (every split returned by gguf.File.SourcePaths) into roots.Models via
// same-volume hard links so registrations stay strictly within roots.Models.
func LinkModel(roots dataroot.Roots, src string) (string, error) {
	realSrc, err := pathidentity.Canonical(src)
	if err != nil {
		return "", err
	}
	info, err := os.Stat(realSrc)
	if err != nil {
		return "", err
	}
	dst := filepath.Join(roots.Models, filepath.Base(realSrc))
	if info.IsDir() {
		return LinkDir(dst, realSrc)
	}
	sources := []string{realSrc}
	if file, openErr := gguf.Open(realSrc); openErr == nil {
		if paths := file.SourcePaths(); len(paths) > 0 {
			sources = paths
		}
		_ = file.Close()
	}
	for _, shard := range sources {
		realShard, canonErr := pathidentity.Canonical(shard)
		if canonErr != nil {
			return "", canonErr
		}
		if _, err := LinkFile(filepath.Join(roots.Models, filepath.Base(realShard)), realShard); err != nil {
			return "", err
		}
	}
	return dst, nil
}

// StageModel stages a read-only live model (file, split GGUF, or directory)
// into roots.Models, failing the test on error.
func StageModel(t testing.TB, roots dataroot.Roots, src string) string {
	t.Helper()
	return testcheck.Must(LinkModel(roots, src))(t)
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
