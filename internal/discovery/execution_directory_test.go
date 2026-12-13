package discovery

import (
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/pathidentity"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestExecutionDirectoryPrefersTheMostSpecificLiveDirectory records models
// the way their registrations do: a composite at the parent it shares with
// a sibling repository and at its own directory inside it, a model at one
// directory, and a model whose own directory is gone. The capability runs
// from the composite's own directory, from the one directory, and from the
// parent once its own directory is no longer live.
func TestExecutionDirectoryPrefersTheMostSpecificLiveDirectory(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	parent := testcheck.Must(pathidentity.Canonical(roots.Models))(t)
	child, dead := filepath.Join(parent, "LiveEdit"), filepath.Join(parent, "Moved")
	for _, directory := range []string{child, filepath.Join(parent, "Wan2.1-T2V-1.3B")} {
		testcheck.NoError(t, os.Mkdir(directory, 0o700))
	}
	record := func(name string, directories ...string) artifact.ID {
		t.Helper()
		component := testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte(name))
		manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
			Role: artifact.ComponentWeights, Name: "weights", Artifact: component,
		}}))(t)
		batch := artifact.Batch{
			Key:       "fixture/discovery/execution-directory/" + name,
			Artifacts: []artifact.Descriptor{{ID: component, Size: uint64(len(name))}},
			Manifests: []artifact.Manifest{manifest},
		}
		for _, directory := range directories {
			batch.Locations = append(batch.Locations, artifact.LocationEvent{Location: artifact.Location{
				Artifact: manifest.ID, Kind: artifact.LocationDirectory, Value: directory,
			}, Action: artifact.LocationAdd})
		}
		if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
			t.Fatal(err)
		}
		return manifest.ID
	}
	for _, want := range []struct {
		name        string
		directories []string
		directory   string
	}{
		{"composite", []string{parent, child}, child},
		{"single", []string{parent}, parent},
		{"moved", []string{parent, dead}, parent},
	} {
		model := record(want.name, want.directories...)
		if directory, err := ExecutionDirectory(ctx, store, model); err != nil || directory != want.directory {
			t.Errorf("%s recorded at %v runs from %q (%v), want %q", want.name, want.directories, directory, err, want.directory)
		}
	}
	if directory, err := ExecutionDirectory(ctx, store, record("gone", dead)); err == nil {
		t.Errorf("a model recorded only at a dead directory runs from %q", directory)
	}
}

func TestExecutionDirectoryResolvesCrossOSLocation(t *testing.T) {
	t.Parallel()
	dataRoot := t.TempDir()
	modelDir := filepath.Join(dataRoot, "models", "tabfm-1.0.0-pytorch")
	testcheck.NoError(t, os.MkdirAll(modelDir, 0o700))
	recorded := "managed:models/tabfm-1.0.0-pytorch"
	ctx := t.Context()
	store := overgodbtest.Create(t, filepath.Join(dataRoot, "overgodb-store"))
	component := testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte("tabfm"))
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: component,
	}}))(t)
	_ = testcheck.Must(store.Commit(ctx, artifact.Batch{
		Key:       "fixture/discovery/execution-directory/cross-os",
		Artifacts: []artifact.Descriptor{{ID: component, Size: uint64(len("tabfm"))}},
		Manifests: []artifact.Manifest{manifest},
		Locations: []artifact.LocationEvent{{
			Location: artifact.Location{Artifact: manifest.ID, Kind: artifact.LocationDirectory, Value: recorded},
			Action:   artifact.LocationAdd,
		}},
	}))(t)
	got := testcheck.Must(ExecutionDirectory(ctx, store, manifest.ID))(t)
	want := testcheck.Must(pathidentity.Canonical(modelDir))(t)
	if got != want {
		t.Fatalf("ExecutionDirectory(%q) = %q, want %q", recorded, got, want)
	}
}

func TestManagedLocationsResolveThroughBoundRoots(t *testing.T) {
	t.Parallel()
	dataRoot := t.TempDir()
	modelDir := filepath.Join(dataRoot, "models", "wan-portable")
	ckptDir := filepath.Join(dataRoot, "checkpoints", "overgo-hfconvert")
	for _, dir := range []string{modelDir, ckptDir} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}

	ctx := t.Context()
	store := overgodbtest.Create(t, filepath.Join(dataRoot, "overgodb-store"))
	record := func(name, value string) artifact.ID {
		t.Helper()
		component := testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte(name))
		manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
			Role: artifact.ComponentWeights, Name: "weights", Artifact: component,
		}}))(t)
		_ = testcheck.Must(store.Commit(ctx, artifact.Batch{
			Key:       "fixture/discovery/managed/" + name,
			Artifacts: []artifact.Descriptor{{ID: component, Size: uint64(len(name))}},
			Manifests: []artifact.Manifest{manifest},
			Locations: []artifact.LocationEvent{{
				Location: artifact.Location{Artifact: manifest.ID, Kind: artifact.LocationDirectory, Value: value},
				Action:   artifact.LocationAdd,
			}},
		}))(t)
		return manifest.ID
	}

	portableModel := record("portable", "managed:models/wan-portable")
	gotPortable := testcheck.Must(ExecutionDirectory(ctx, store, portableModel))(t)
	wantPortable := testcheck.Must(pathidentity.Canonical(modelDir))(t)
	if gotPortable != wantPortable {
		t.Fatalf("ExecutionDirectory(managed:models/wan-portable) = %q, want %q", gotPortable, wantPortable)
	}

	portableCkpt := record("portable-ckpt", "managed:checkpoints/overgo-hfconvert")
	gotCkpt := testcheck.Must(ExecutionDirectory(ctx, store, portableCkpt))(t)
	wantCkpt := testcheck.Must(pathidentity.Canonical(ckptDir))(t)
	if gotCkpt != wantCkpt {
		t.Fatalf("ExecutionDirectory(managed:checkpoints/overgo-hfconvert) = %q, want %q", gotCkpt, wantCkpt)
	}

	t.Run("filtered-selection-and-split-composite", testManagedSelectionAndSplitComposite)
}

func TestManagedDirectoryPresenceResolvesThroughBoundRoots(t *testing.T) {
	t.Parallel()
	dataRoot := t.TempDir()
	modelDir := filepath.Join(dataRoot, "models", "gemma-4-12B-it-fp8")
	testcheck.NoError(t, os.MkdirAll(modelDir, 0o700))

	ctx := t.Context()
	store := overgodbtest.Create(t, filepath.Join(dataRoot, "overgodb-store"))
	component := testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte("gemma-view"))
	descriptor := artifact.Descriptor{ID: component, Size: 10}
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: component,
	}}))(t)
	_ = testcheck.Must(store.Commit(ctx, artifact.Batch{
		Key:       "fixture/discovery/managed-dir-presence",
		Artifacts: []artifact.Descriptor{descriptor},
		Manifests: []artifact.Manifest{manifest},
		Locations: []artifact.LocationEvent{
			{Location: artifact.Location{Artifact: manifest.ID, Kind: artifact.LocationDirectory, Value: "managed:models/gemma-4-12B-it-fp8"}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: component, Kind: artifact.LocationDirectory, Value: "managed:models/gemma-4-12B-it-fp8"}, Action: artifact.LocationAdd},
		},
	}))(t)
	identities := map[string]fileIdentity{
		modelDir + "\x00" + artifact.KindTensorSet.String(): {present: true, id: component, size: descriptor.Size},
	}
	location, present, err := presence(ctx, store, store.DataRoots(), manifest, identities, nil)
	testcheck.NoError(t, err)
	if !present || location != modelDir {
		t.Fatalf("presence(managed:models/gemma-4-12B-it-fp8) = (%q, %t), want (%q, true)", location, present, modelDir)
	}
}

func testManagedSelectionAndSplitComposite(t *testing.T) {
	t.Parallel()
	dataRoot := t.TempDir()
	liveEditDir := filepath.Join(dataRoot, "models", "LiveEdit")
	qwenDir := filepath.Join(dataRoot, "models", "Qwen2.5-0.5B")
	for _, dir := range []string{qwenDir, liveEditDir} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}

	ctx := t.Context()
	store := overgodbtest.Create(t, filepath.Join(dataRoot, "overgodb-store"))

	qwenComp := testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte("qwen-managed"))
	qwenManifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: qwenComp,
	}}))(t)
	_ = testcheck.Must(store.Commit(ctx, artifact.Batch{
		Key:       "fixture/discovery/managed-select",
		Artifacts: []artifact.Descriptor{{ID: qwenComp, Size: 12}},
		Manifests: []artifact.Manifest{qwenManifest},
		Locations: []artifact.LocationEvent{
			{Location: artifact.Location{Artifact: qwenManifest.ID, Kind: artifact.LocationDirectory, Value: "managed:models/Qwen2.5-0.5B"}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: qwenComp, Kind: artifact.LocationDirectory, Value: "managed:models/Qwen2.5-0.5B"}, Action: artifact.LocationAdd},
		},
	}))(t)
	matched := testcheck.Must(matchesSelectedInput(ctx, store, qwenManifest, []string{qwenDir}))(t)
	if !matched {
		t.Fatalf("matchesSelectedInput(%q) = false against managed:models/Qwen2.5-0.5B, want true", qwenDir)
	}

	editComp := testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte("liveedit-managed"))
	editManifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: editComp,
	}}))(t)
	_ = testcheck.Must(store.Commit(ctx, artifact.Batch{
		Key:       "fixture/discovery/managed-composite-execdir",
		Artifacts: []artifact.Descriptor{{ID: editComp, Size: 16}},
		Manifests: []artifact.Manifest{editManifest},
		Locations: []artifact.LocationEvent{
			{Location: artifact.Location{Artifact: editManifest.ID, Kind: artifact.LocationDirectory, Value: "managed:models"}, Action: artifact.LocationAdd},
			{Location: artifact.Location{Artifact: editManifest.ID, Kind: artifact.LocationDirectory, Value: "managed:models/LiveEdit"}, Action: artifact.LocationAdd},
		},
	}))(t)
	gotDir := testcheck.Must(ExecutionDirectory(ctx, store, editManifest.ID))(t)
	wantDir := testcheck.Must(pathidentity.Canonical(liveEditDir))(t)
	if gotDir != wantDir {
		t.Fatalf("ExecutionDirectory(managed composite) = %q, want %q", gotDir, wantDir)
	}
}
