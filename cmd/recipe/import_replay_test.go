package main

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/modelintake"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
)

func TestFrozenComponentImportRegistration(t *testing.T) {
	root, _ := registrationFixture(t)
	path := filepath.Join(root, "fixture")
	testcheck.NoError(t, os.WriteFile(filepath.Join(path, "config.json"), []byte(`{"model_type":"unregistered","architectures":["RemoteModel"]}`), 0600))
	frozen := filepath.Join(t.TempDir(), "inspection.json")
	testcheck.NoError(t, inspectModel([]string{"-output", frozen, path}))
	expected := testcheck.Must(modelintake.InspectImport(t.Context(), path, ""))(t)
	dataRoot := filepath.Dir(root)
	repository := filepath.Join(dataRoot, "overgodb-store")
	t.Setenv(dataroot.Env, dataRoot)
	args := []string{"-inspection", frozen, path}
	testcheck.NoError(t, registerModels(args))
	readHead := func() artifact.CommitID {
		t.Helper()
		store := testcheck.Must(overgodb.OpenReadOnly(repository))(t)
		defer store.Close()
		retained, found, err := artifact.ReadContent(t.Context(), store, expected.Content.Descriptor.ID)
		if err != nil || !found || !bytes.Equal(retained.Data, expected.Content.Data) {
			t.Fatalf("retained description differs: %v", err)
		}
		result, err := store.Query(t.Context(), overgodb.Query{Kind: artifact.KindRecipe, MaxResults: 1, Projection: overgodb.ProjectArtifacts})
		if err != nil || result.Matched != 0 {
			t.Fatalf("structural import created recipe: %v", err)
		}
		head, _ := store.Head()
		return head
	}
	head := readHead()
	testcheck.NoError(t, registerModels(args))
	if readHead() != head {
		t.Fatal("repeat import changed database")
	}
	testcheck.NoError(t, os.WriteFile(filepath.Join(path, "config.json"), []byte(`{"model_type":"different","architectures":["RemoteModel"]}`), 0600))
	if err := registerModels(args); err == nil {
		t.Fatal("changed source was silently re-inspected and registered")
	}
	if readHead() != head {
		t.Fatal("rejected import changed database")
	}
	for _, invalid := range [][]string{
		{"-inspection", frozen},
		{"-inspection", frozen, "-spec", frozen, path},
		{"-inspection", frozen, "-root", root, path},
	} {
		if err := registerModels(invalid); err == nil {
			t.Fatalf("ambiguous or incomplete registration accepted: %v", invalid)
		}
	}
	t.Setenv(dataroot.Env, "")
	if err := registerModels([]string{"-inspection", frozen, path}); err == nil {
		t.Fatal("registration without OVERGO_DATA_ROOT accepted")
	}
}
