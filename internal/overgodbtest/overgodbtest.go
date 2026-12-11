// Package overgodbtest opens the throwaway stores tests read and write, each in one call: the test ends at once when
// the store cannot open, and the store closes, its close checked, when the test and its subtests end.
package overgodbtest

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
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

// ScratchDataRootDir creates a temporary single-root directory layout under
// <liveBase>/scratch (without opening its store yet) and registers cleanup.
// Real models staged via StageFile, StageDir, or StageModel live here with no
// /tmp or copy fallback (SQA-622).
func ScratchDataRootDir(t testing.TB, liveBase string) dataroot.Roots {
	t.Helper()
	if liveBase == "" {
		t.Fatal("overgodbtest: scratch data root requires live data root base")
	}
	scratch := dataroot.ForBase(liveBase).Scratch()
	testcheck.NoError(t, os.MkdirAll(scratch, 0o755))
	base := testcheck.Must(os.MkdirTemp(scratch, fmt.Sprintf("pid-%d-overgodbtest-*", os.Getpid())))(t)
	t.Cleanup(func() { _ = os.RemoveAll(base) })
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

// withinDir reports whether target lies inside root (including equality).
func withinDir(root, target string) bool {
	rel, err := filepath.Rel(root, target)
	if err != nil {
		return false
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

// requireScratchForLiveSource refuses staging a real artifact from
// OVERGO_DATA_ROOT outside OVERGO_DATA_ROOT/scratch so tests cannot depend on
// TMPDIR sharing a filesystem with the live data root (SQA-622).
func requireScratchForLiveSource(realSrc, dst string) error {
	liveRoots, err := dataroot.Resolve()
	if err != nil || liveRoots.Store == "" {
		return nil
	}
	liveBase, err := pathidentity.Canonical(filepath.Dir(liveRoots.Store))
	if err != nil || !withinDir(liveBase, realSrc) {
		return nil
	}
	liveScratch := dataroot.ForBase(liveBase).Scratch()
	if realScratch, err := pathidentity.Canonical(liveScratch); err == nil {
		liveScratch = realScratch
	}
	dstAbs, err := filepath.Abs(dst)
	if err != nil {
		return err
	}
	if realParent, err := pathidentity.Canonical(filepath.Dir(dstAbs)); err == nil {
		dstAbs = filepath.Join(realParent, filepath.Base(dstAbs))
	}
	if !withinDir(liveScratch, dstAbs) {
		return fmt.Errorf("overgodbtest: live artifact %s must stage under %s, not %s", realSrc, liveScratch, dstAbs)
	}
	return nil
}

// linkFile places src at dst via a same-volume hard link with no copy fallback
// so canonical paths stay inside the private data root without copying bytes.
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
	if err := requireScratchForLiveSource(realSrc, dst); err != nil {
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
// gguf.File.SourcePaths, or directory) into roots.Models via same-volume hard
// links, failing the test on error.
func StageModel(t testing.TB, roots dataroot.Roots, src string) string {
	t.Helper()
	realSrc := testcheck.Must(pathidentity.Canonical(src))(t)
	info := testcheck.Must(os.Stat(realSrc))(t)
	dst := filepath.Join(roots.Models, filepath.Base(realSrc))
	if info.IsDir() {
		return StageDir(t, dst, realSrc)
	}
	sources := []string{realSrc}
	if file, openErr := gguf.Open(realSrc); openErr == nil {
		if paths := file.SourcePaths(); len(paths) > 0 {
			sources = paths
		}
		_ = file.Close()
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
// directory, removed after them, and its tests built with the cycle's tags on the live one they read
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
