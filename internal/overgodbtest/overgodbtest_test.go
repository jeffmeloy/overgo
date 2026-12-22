package overgodbtest

import (
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/fsatomic"
	"overgo/internal/pathidentity"
	"overgo/internal/testcheck"
)

// TestStagingCreatesNothingUnderTheDataRoot holds a private root a test stages live models into to the test's own
// temporary folder (store-pins/staging): staging a model directory and a single file creates nothing under the data
// root it reads from; its store records the staged files and a live file it reads where it lies (a source location),
// each resolving to the live bytes; and a file under no root of its own or its source is refused. The private root had
// been made in the live root's scratch, so its hard links crossed no device (SQA-622).
func TestStagingCreatesNothingUnderTheDataRoot(t *testing.T) {
	t.Parallel()
	liveBase := t.TempDir()
	liveRoots := dataroot.ForBase(liveBase)
	liveModelDir := filepath.Join(liveRoots.Models, "demo-model")
	testcheck.WriteTextFile(t, liveModelDir, "weights.bin", "demo weights")
	testcheck.WriteTextFile(t, liveRoots.Checkpoints, "demo.gguf", "demo conversion")
	weights := filepath.Join(liveModelDir, "weights.bin")
	prior := testcheck.Must(os.Stat(weights))(t)
	before := testcheck.Tree(t, liveBase)
	privateRoots, store := ScratchDataRoot(t, liveBase)
	stagedDir := StageModel(t, privateRoots, liveModelDir)
	stagedFile := StageModel(t, privateRoots, filepath.Join(liveRoots.Checkpoints, "demo.gguf"))
	if !testcheck.Must(pathidentity.Contains(stagedDir, filepath.Join(stagedDir, "weights.bin")))(t) {
		t.Fatal("staged weights escape their model inventory")
	}
	if !fsatomic.SameFileVersion(prior, testcheck.Must(os.Stat(weights))(t)) {
		t.Fatal("staging changed the version of the live weights")
	}
	if after := testcheck.Tree(t, liveBase); !slices.Equal(after, before) {
		t.Fatalf("staging made %v under the data root it reads from, which held %v", after, before)
	}
	for path, want := range map[string]string{
		filepath.Join(stagedDir, "weights.bin"):           "demo weights",
		stagedFile:                                        "demo conversion",
		filepath.Join(liveRoots.Checkpoints, "demo.gguf"): "demo conversion",
		filepath.Join(liveModelDir, "weights.bin"):        "demo weights",
	} {
		id := testcheck.Must(artifact.IdentifyBytes(artifact.KindTensorSet, []byte(path)))(t)
		testcheck.Must(artifact.CommitBatch(t.Context(), store, artifact.Batch{
			Key:       "overgodbtest/staged/" + path,
			Artifacts: []artifact.Descriptor{{ID: id, Size: uint64(len(path))}},
			Locations: []artifact.LocationEvent{{Location: artifact.Location{Artifact: id, Kind: artifact.LocationFile, Value: path}, Action: artifact.LocationAdd}},
		}))(t)
		located := testcheck.Must(store.Locations(t.Context(), id))(t)
		if len(located) != 1 || string(testcheck.Must(os.ReadFile(located[0].Value))(t)) != want {
			t.Errorf("%s is recorded at %+v; want it read as %q", path, located, want)
		}
	}
	outside := filepath.Join(t.TempDir(), "weights.bin")
	testcheck.NoError(t, os.WriteFile(outside, []byte("elsewhere"), 0o600))
	id := testcheck.Must(artifact.IdentifyBytes(artifact.KindTensorSet, []byte("elsewhere")))(t)
	if _, err := artifact.CommitBatch(t.Context(), store, artifact.Batch{
		Key:       "overgodbtest/outside",
		Artifacts: []artifact.Descriptor{{ID: id, Size: 9}},
		Locations: []artifact.LocationEvent{{Location: artifact.Location{Artifact: id, Kind: artifact.LocationFile, Value: outside}, Action: artifact.LocationAdd}},
	}); err == nil {
		t.Fatal("a file under no root of the store's own or of its source was recorded")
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
