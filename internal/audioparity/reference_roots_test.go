//go:build modeltest

package audioparity

import (
	"maps"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/gosource"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
)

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

// liveRoots are the live data root's folders, whose models, corpora, recordings and references the acceptances read by
// name, read-only; no acceptance opens its store (store-pins/audio-references: they had read their references through
// the store OVERGO_AUDIO_REFERENCE_STORE named, else the live one).
func liveRoots(t *testing.T) dataroot.Roots {
	t.Helper()
	return testcheck.Must(dataroot.Resolve())(t)
}

// librispeechPath locates one LibriSpeech clean shard under the datasets root.
func librispeechPath(t *testing.T, elements ...string) string {
	t.Helper()
	return filepath.Join(append([]string{liveRoots(t).Datasets, "librispeech_asr-clean-xet"}, elements...)...)
}

// electionCorpus is the LibriSpeech shard election ran on, read by name and held to the identity and size it names: it had
// been located through the store.
func electionCorpus(t *testing.T, election Election) string {
	t.Helper()
	path := librispeechPath(t, filepath.FromSlash(election.Dataset.Path))
	verifyASRFile(t, path, election.Dataset.Artifact, election.Dataset.Bytes)
	return path
}

// datasetFile is the file at path under the datasets root, read by name and held to the SHA-256 digest and size its
// record names: the AMI meetings and annotations and the speaker recording, which had been located through the store.
func datasetFile(t *testing.T, path, digest string, size uint64) string {
	t.Helper()
	file := filepath.Join(liveRoots(t).Datasets, filepath.FromSlash(path))
	verifyASRFile(t, file, alignmentFileID(t, digest), size)
	return file
}

// newPrivateDataRoot creates an isolated single-root layout reading the live
// data root's files via overgodbtest.ScratchDataRootDir.
func newPrivateDataRoot(t *testing.T) dataroot.Roots {
	t.Helper()
	return overgodbtest.ScratchDataRootDir(t, filepath.Dir(liveRoots(t).Store))
}

// stageFileInRoot places src at dst inside a private data root via overgodbtest.StageFile.
func stageFileInRoot(t *testing.T, dst, src string) string {
	t.Helper()
	return overgodbtest.StageFile(t, dst, src)
}

// stageDirInRoot mirrors srcDir at dstDir inside a private data root via overgodbtest.StageDir.
func stageDirInRoot(t *testing.T, dstDir, srcDir string) string {
	t.Helper()
	return overgodbtest.StageDir(t, dstDir, srcDir)
}

// commandInDataRoot runs name with OVERGO_DATA_ROOT bound to dataRootBase.
func commandInDataRoot(t *testing.T, dir, dataRootBase, name string, arguments ...string) string {
	t.Helper()
	output, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: name, Args: arguments, Dir: dir, Env: dataroot.EnvWith(os.Environ(), dataRootBase)})
	if err != nil {
		t.Fatalf("%s %v: %v\n%s", name, arguments, err, output)
	}
	return string(output)
}
