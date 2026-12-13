package discovery

import (
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestADirectoryThatIsItsConversionsImageServesFromItself holds the catalog to serving a model from its own files where
// its directory's view is its conversion's image: Carbon-500M's view is its conversion's to the byte, one tensor set
// recorded at the GGUF and at the directory, and the catalog served the GGUF. A directory holding the component's bytes
// is served from ahead of the file; a directory that does not hold them leaves the file served.
func TestADirectoryThatIsItsConversionsImageServesFromItself(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, store := overgodbtest.DataRoot(t)
	conversion, directory := filepath.Join(roots.Models, "Tiny-LM-f16.gguf"), filepath.Join(roots.Models, "Tiny-LM")
	component := testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte("tiny-lm"))
	descriptor := artifact.Descriptor{ID: component, Size: 7}
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: component,
	}}))(t)
	batch := artifact.Batch{Key: "fixture/discovery/directory-image", Artifacts: []artifact.Descriptor{descriptor}, Manifests: []artifact.Manifest{manifest}}
	for _, location := range []artifact.Location{
		{Artifact: component, Kind: artifact.LocationFile, Value: conversion},
		{Artifact: component, Kind: artifact.LocationDirectory, Value: directory},
	} {
		batch.Locations = append(batch.Locations, artifact.LocationEvent{Location: location, Action: artifact.LocationAdd})
	}
	if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
		t.Fatal(err)
	}
	held := fileIdentity{present: true, id: component, size: descriptor.Size}
	key := func(path string) string { return path + "\x00" + artifact.KindTensorSet.String() }
	both := map[string]fileIdentity{key(conversion): held, key(directory): held}
	if location, present, err := presence(ctx, store, store.DataRoots(), manifest, both, nil); err != nil || !present || location != directory {
		t.Errorf("a component its directory and its conversion both hold is served from %q (present %t, %v), want its directory", location, present, err)
	}
	fileOnly := map[string]fileIdentity{key(conversion): held, key(directory): {present: true, id: testutil.ArtifactBytesID(t, artifact.KindTensorSet, []byte("other")), size: 5}}
	if location, present, err := presence(ctx, store, store.DataRoots(), manifest, fileOnly, nil); err != nil || !present || location != conversion {
		t.Errorf("a component its directory does not hold is served from %q (present %t, %v), want its file", location, present, err)
	}
}
