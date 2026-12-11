package overgodbtest

import (
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/testcheck"
)

// TestScratchDataRootAndStageModelKeepCanonicalPathsInRoot proves that a
// private store built with ScratchDataRoot stages live read-only model files
// and directories into its own models role folder so artifact.CommitBatch
// encodes them as managed locations while refusing unstaged external paths.
func TestScratchDataRootAndStageModelKeepCanonicalPathsInRoot(t *testing.T) {
	liveBase := t.TempDir()
	liveRoots := dataroot.ForBase(liveBase)
	liveModelDir := filepath.Join(liveRoots.Models, "demo-model")
	testcheck.NoError(t, os.MkdirAll(liveModelDir, 0o700))
	payload := []byte("demo weights")
	liveFile := filepath.Join(liveModelDir, "weights.bin")
	testcheck.NoError(t, os.WriteFile(liveFile, payload, 0o600))

	privateRoots, store := ScratchDataRoot(t, liveBase)
	stagedDir := StageModel(t, privateRoots, liveModelDir)
	stagedFile := filepath.Join(stagedDir, "weights.bin")
	liveInfo := testcheck.Must(os.Stat(liveFile))(t)
	stagedInfo := testcheck.Must(os.Stat(stagedFile))(t)
	if !os.SameFile(liveInfo, stagedInfo) {
		t.Fatalf("staged %s did not hard-link %s on same volume", stagedFile, liveFile)
	}

	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindTensorSet, payload))(t)
	_, err := artifact.CommitBatch(t.Context(), store, artifact.Batch{
		Key:       "overgodbtest/staged-file",
		Artifacts: []artifact.Descriptor{{ID: id, Size: uint64(len(payload))}},
		Locations: []artifact.LocationEvent{{
			Location: artifact.Location{Artifact: id, Kind: artifact.LocationFile, Value: stagedFile},
			Action:   artifact.LocationAdd,
		}},
	})
	testcheck.NoError(t, err)

	// Unstaged live path outside privateRoots must still be refused.
	if _, err := artifact.CommitBatch(t.Context(), store, artifact.Batch{
		Key:       "overgodbtest/external-file",
		Artifacts: []artifact.Descriptor{{ID: id, Size: uint64(len(payload))}},
		Locations: []artifact.LocationEvent{{
			Location: artifact.Location{Artifact: id, Kind: artifact.LocationFile, Value: liveFile},
			Action:   artifact.LocationAdd,
		}},
	}); err == nil {
		t.Fatal("external path outside private data root was accepted")
	}

	// Staging a live OVERGO_DATA_ROOT artifact outside OVERGO_DATA_ROOT/scratch
	// must be refused even when both paths live on the same volume (SQA-622).
	testcheck.NoError(t, os.MkdirAll(liveRoots.Store, 0o700))
	t.Setenv(dataroot.Env, liveBase)
	if _, err := linkFile(filepath.Join(t.TempDir(), "weights.bin"), liveFile); err == nil {
		t.Fatal("linkFile accepted staging a live OVERGO_DATA_ROOT file outside scratch")
	}
}

// TestAStagedCheckoutKeepsItsProvenance holds a staged model to what a copy of its checkout needs to prove where it
// came from: its git metadata, which registration reads (the source commit, origin and tracked bytes), at any depth,
// and not its LFS object store or download caches, of which thousands of files had been linked into test scratch
// (SQA-752). Staging without .git had refused every registration a test made of a staged model.
func TestAStagedCheckoutKeepsItsProvenance(t *testing.T) {
	t.Parallel()
	source, staged := t.TempDir(), filepath.Join(t.TempDir(), "model")
	for _, name := range []string{"model.safetensors", ".git/HEAD", ".git/lfs/objects/weights", ".cache/huggingface/download/model.metadata", "source/.git/HEAD", "source/train.py"} {
		testcheck.WriteTextFile(t, source, name, "x")
	}
	StageDir(t, staged, source)
	var linked []string
	testcheck.NoError(t, filepath.WalkDir(staged, func(path string, entry fs.DirEntry, err error) error {
		if err == nil && path != staged {
			linked = append(linked, filepath.ToSlash(testcheck.Must(filepath.Rel(staged, path))(t)))
		}
		return err
	}))
	if want := []string{".git", ".git/HEAD", "model.safetensors", "source", "source/.git", "source/.git/HEAD", "source/train.py"}; !slices.Equal(linked, want) {
		t.Errorf("staged %q, want the model's files and its git metadata %q", linked, want)
	}
}
