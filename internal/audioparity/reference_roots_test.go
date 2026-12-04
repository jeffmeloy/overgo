package audioparity

import (
	"cmp"
	"io"
	"io/fs"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/gosource"
	"overgo/internal/overgodb"
	"overgo/internal/pathidentity"
	"overgo/internal/testcheck"
	"overgo/internal/testskip"
)

// referenceRoots resolves the acceptances' reference locations from
// OVERGO_DATA_ROOT: the reference store (OVERGO_AUDIO_REFERENCE_STORE, else
// roots.Store), the datasets root, and the audio models beside the reference
// store.
type referenceRoots struct {
	store, datasets, models string
}

// Bind repository Go sources compiled into the acceptance and its CLI producers.
// Models, corpus, native artifacts and protocol identities remain separate inputs.
func audioSources(t *testing.T, root string) gosource.Snapshot {
	t.Helper()
	paths := map[string]bool{}
	for _, patterns := range [][]string{
		{"-test", "./internal/audioparity"},
		{"./cmd/evaluate", "./cmd/recipe"},
	} {
		selection := testcheck.Must(gosource.HostBuildClosure(root, patterns...))(t)
		for path, selected := range selection.Files {
			if selected {
				paths[path] = true
			}
		}
	}
	source := testcheck.Must(gosource.LoadGo(root, slices.Sorted(maps.Keys(paths))))(t)
	return source
}

// The acceptances judge the recorded models, corpus and reference store, not
// a change: go test skips them unless the store acceptance is opted into,
// and the improvement cycle's audio lane opts in when a change reaches this
// package.
func resolveReferenceRoots(t *testing.T) referenceRoots {
	t.Helper()
	testskip.StoreAcceptance(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	store := cmp.Or(os.Getenv("OVERGO_AUDIO_REFERENCE_STORE"), roots.Store)
	return referenceRoots{store: store, datasets: roots.Datasets, models: filepath.Join(filepath.Dir(store), "models")}
}

// librispeechPath locates one LibriSpeech clean shard under the datasets root.
func librispeechPath(t *testing.T, elements ...string) string {
	t.Helper()
	return filepath.Join(append([]string{resolveReferenceRoots(t).datasets, "librispeech_asr-clean-xet"}, elements...)...)
}

// retainedAudioFile resolves retained content independently of the checkout and verifies its identity.
func retainedAudioFile(t *testing.T, digest string, size uint64) string {
	t.Helper()
	testskip.StoreAcceptance(t)
	roots := testcheck.Must(dataroot.Resolve())(t)
	store := testcheck.Must(overgodb.OpenReadOnly(roots.Store))(t)
	defer store.Close()
	id := alignmentFileID(t, digest)
	path := testcheck.Must(artifact.AvailablePath(t.Context(), store, id, artifact.LocationFile))(t)
	verifyASRFile(t, path, id, size)
	return path
}

// newPrivateDataRoot creates an isolated single-root layout under the live
// data root's scratch directory so same-volume hard links stage read-only
// reference artifacts inside the private store's data root without copying.
func newPrivateDataRoot(t *testing.T) dataroot.Roots {
	t.Helper()
	scratch := filepath.Join(filepath.Dir(resolveReferenceRoots(t).store), "scratch")
	testcheck.NoError(t, os.MkdirAll(scratch, 0o755))
	base := testcheck.Must(os.MkdirTemp(scratch, "audioparity-*"))(t)
	t.Cleanup(func() {
		_ = os.RemoveAll(base)
		_ = os.Remove(scratch)
	})
	roots := dataroot.ForBase(base)
	for _, dir := range []string{roots.Models, roots.Checkpoints, roots.Datasets, roots.References()} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}
	return roots
}

// stageFileInRoot places src at dst inside a private data root using a hard
// link when on the same volume, falling back to a file copy across volumes.
func stageFileInRoot(t *testing.T, dst, src string) string {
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

// stageDirInRoot mirrors srcDir's directory tree at dstDir inside a private
// data root, hard-linking files so canonical paths stay under dstDir.
func stageDirInRoot(t *testing.T, dstDir, srcDir string) string {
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
		stageFileInRoot(t, target, path)
		return nil
	}))
	return dstDir
}

// commandInDataRoot runs name with OVERGO_DATA_ROOT bound to dataRootBase.
func commandInDataRoot(t *testing.T, dir, dataRootBase, name string, arguments ...string) string {
	t.Helper()
	command := exec.CommandContext(t.Context(), name, arguments...)
	command.Dir = dir
	command.Env = dataroot.EnvWith(os.Environ(), dataRootBase)
	output, err := command.CombinedOutput()
	if err != nil {
		t.Fatalf("%s %v: %v\n%s", name, arguments, err, output)
	}
	return string(output)
}
