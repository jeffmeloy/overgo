// Package overgodbtest opens the throwaway stores tests read and write, each in one call: the test ends at once when
// the store cannot open, and the store closes, its close checked, when the test and its subtests end.
package overgodbtest

import (
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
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

// ScratchDataRootDir creates a temporary single-root directory layout under
// <liveBase>/scratch (without opening its store yet) so same-volume hard links
// (StageFile, StageDir, StageModel) stage read-only live artifacts inside the
// private data root without copying bytes. When liveBase is empty it falls
// back to t.TempDir().
func ScratchDataRootDir(t testing.TB, liveBase string) dataroot.Roots {
	t.Helper()
	var base string
	if liveBase == "" {
		base = t.TempDir()
	} else {
		scratch := dataroot.ForBase(liveBase).Scratch()
		testcheck.NoError(t, os.MkdirAll(scratch, 0o755))
		base = testcheck.Must(os.MkdirTemp(scratch, "overgodbtest-*"))(t)
		t.Cleanup(func() {
			_ = os.RemoveAll(base)
			_ = os.Remove(scratch)
		})
	}
	roots := dataroot.ForBase(base)
	for _, dir := range []string{roots.Models, roots.Checkpoints, roots.Datasets, roots.References()} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}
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

// StageFile places src at dst inside a private data root using a hard link
// when on the same volume, falling back to a streamed copy across volumes so
// pathidentity.Canonical(dst) stays strictly inside the private data root.
func StageFile(t testing.TB, dst, src string) string {
	t.Helper()
	realSrc := testcheck.Must(pathidentity.Canonical(src))(t)
	srcInfo := testcheck.Must(os.Stat(realSrc))(t)
	testcheck.NoError(t, os.MkdirAll(filepath.Dir(dst), 0o700))
	if existing, err := os.Stat(dst); err == nil {
		if os.SameFile(srcInfo, existing) {
			return dst
		}
		testcheck.NoError(t, os.Remove(dst))
	}
	if err := os.Link(realSrc, dst); err == nil {
		return dst
	}
	in := testcheck.Must(os.Open(realSrc))(t)
	defer in.Close()
	out := testcheck.Must(os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, srcInfo.Mode().Perm()))(t)
	_, copyErr := io.Copy(out, in)
	closeErr := out.Close()
	testcheck.NoError(t, copyErr)
	testcheck.NoError(t, closeErr)
	return dst
}

// StageDir mirrors srcDir's directory tree at dstDir inside a private data
// root via StageFile so canonical paths stay under dstDir without copying
// bytes on the same volume.
func StageDir(t testing.TB, dstDir, srcDir string) string {
	t.Helper()
	realSrc := testcheck.Must(pathidentity.Canonical(srcDir))(t)
	testcheck.NoError(t, os.MkdirAll(dstDir, 0o700))
	testcheck.NoError(t, filepath.WalkDir(realSrc, func(path string, entry fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		rel, err := filepath.Rel(realSrc, path)
		if err != nil {
			return err
		}
		if rel == "." {
			return nil
		}
		target := filepath.Join(dstDir, rel)
		if entry.IsDir() {
			return os.MkdirAll(target, 0o700)
		}
		StageFile(t, target, path)
		return nil
	}))
	return dstDir
}

// StageModel places a read-only live model file or directory into
// roots.Models/<filepath.Base(src)> so registrations against the private store
// stay within roots.Models.
func StageModel(t testing.TB, roots dataroot.Roots, src string) string {
	t.Helper()
	realSrc := testcheck.Must(pathidentity.Canonical(src))(t)
	info := testcheck.Must(os.Stat(realSrc))(t)
	dst := filepath.Join(roots.Models, filepath.Base(realSrc))
	if info.IsDir() {
		return StageDir(t, dst, realSrc)
	}
	return StageFile(t, dst, realSrc)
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
