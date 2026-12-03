package discovery

import (
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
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
	store := overgodbtest.Open(t, t.TempDir())
	parent := testcheck.Must(pathidentity.Canonical(t.TempDir()))(t)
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
		if _, err := store.Commit(ctx, batch); err != nil {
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
	// Serial: sets OVERGO_DATA_ROOT to map a Windows-recorded model path onto this host.
	dataRoot := t.TempDir()
	modelDir := filepath.Join(dataRoot, "models", "tabfm-1.0.0-pytorch")
	testcheck.NoError(t, os.MkdirAll(modelDir, 0o700))
	t.Setenv("OVERGO_DATA_ROOT", dataRoot)
	recorded := `C:\Users\jeffm\overgo_data\models\tabfm-1.0.0-pytorch`
	if candidates := artifact.LocalLocationCandidates(recorded); len(candidates) == 0 || candidates[0] == recorded {
		return
	}
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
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
	// Serial: binds local-models.json via chdir with OVERGO_DATA_ROOT unset.
	t.Setenv(dataroot.Env, "")
	work := t.TempDir()
	modelsBase := filepath.Join(t.TempDir(), "models_base")
	checkpointsBase := filepath.Join(t.TempDir(), "checkpoints_base")
	modelDir := filepath.Join(modelsBase, "wan-portable")
	ckptDir := filepath.Join(checkpointsBase, "overgo-hfconvert")
	for _, dir := range []string{modelDir, ckptDir} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}
	config := `{"models":` + strconv.Quote(filepath.ToSlash(modelsBase)) + `,"checkpoints":` + strconv.Quote(filepath.ToSlash(checkpointsBase)) + `}`
	testcheck.NoError(t, os.WriteFile(filepath.Join(work, dataroot.ConfigFile), []byte(config), 0o600))
	t.Chdir(work)

	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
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

	legacyRecorded := `C:\Users\jeffm\legacy_home\checkpoints\overgo-hfconvert`
	if candidates := artifact.LocalLocationCandidates(legacyRecorded); len(candidates) > 0 && candidates[0] != legacyRecorded {
		legacyCkpt := record("legacy-ckpt", legacyRecorded)
		gotLegacy := testcheck.Must(ExecutionDirectory(ctx, store, legacyCkpt))(t)
		wantLegacy := testcheck.Must(pathidentity.Canonical(ckptDir))(t)
		if gotLegacy != wantLegacy {
			t.Fatalf("ExecutionDirectory(legacy checkpoint) = %q, want %q", gotLegacy, wantLegacy)
		}
	}

	t.Run("filtered-selection-and-split-composite", testManagedSelectionAndSplitComposite)
}

func TestManagedDirectoryPresenceResolvesThroughBoundRoots(t *testing.T) {
	// Serial: binds local-models.json via chdir with OVERGO_DATA_ROOT unset.
	t.Setenv(dataroot.Env, "")
	work := t.TempDir()
	modelsBase := filepath.Join(t.TempDir(), "models_base")
	modelDir := filepath.Join(modelsBase, "gemma-4-12B-it-fp8")
	testcheck.NoError(t, os.MkdirAll(modelDir, 0o700))
	config := `{"models":` + strconv.Quote(filepath.ToSlash(modelsBase)) + `}`
	testcheck.NoError(t, os.WriteFile(filepath.Join(work, dataroot.ConfigFile), []byte(config), 0o600))
	t.Chdir(work)

	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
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
	location, present := presence(ctx, store, manifest, identities, nil)
	if !present || location != modelDir {
		t.Fatalf("presence(managed:models/gemma-4-12B-it-fp8) = (%q, %t), want (%q, true)", location, present, modelDir)
	}
}

// testManagedSelectionAndSplitComposite holds filtered model discovery and composite
// execution directory resolution to portable managed: locations across split StoreModels/Models
// roots: matchesSelectedInput matches local paths against managed: locations, and
// ExecutionDirectory prefers a nested managed:models/LiveEdit directory in Models over its
// managed:models composite parent in StoreModels.
func testManagedSelectionAndSplitComposite(t *testing.T) {
	// Serial: binds local-models.json via chdir with OVERGO_DATA_ROOT unset.
	t.Setenv(dataroot.Env, "")
	work := t.TempDir()
	storeRoot := filepath.Join(t.TempDir(), "data")
	storeModels := filepath.Join(storeRoot, "models")
	modelsBase := filepath.Join(t.TempDir(), "models_base")
	liveEditDir := filepath.Join(modelsBase, "LiveEdit")
	qwenDir := filepath.Join(storeModels, "Qwen2.5-0.5B")
	for _, dir := range []string{filepath.Join(storeRoot, "overgodb-store"), qwenDir, liveEditDir} {
		testcheck.NoError(t, os.MkdirAll(dir, 0o700))
	}
	config := `{"store":` + strconv.Quote(filepath.ToSlash(filepath.Join(storeRoot, "overgodb-store"))) +
		`,"models":` + strconv.Quote(filepath.ToSlash(modelsBase)) + `}`
	testcheck.NoError(t, os.WriteFile(filepath.Join(work, dataroot.ConfigFile), []byte(config), 0o600))
	t.Chdir(work)

	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())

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
		t.Fatalf("ExecutionDirectory(managed composite across split roots) = %q, want %q", gotDir, wantDir)
	}
}
