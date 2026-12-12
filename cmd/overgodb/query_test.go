package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/model"
	"overgo/internal/modelrecipe"
	"overgo/internal/modelrecipetest"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
)

func TestProfileCatalogQueryReportsExactCoverage(t *testing.T) {
	dataRoot := t.TempDir()
	repository := dataroot.ForBase(dataRoot).Store
	t.Setenv(dataroot.Env, dataRoot)
	store := testcheck.Must(overgodb.Create(repository))(t)
	testcheck.NoError(t, store.Close())
	var emptyOutput bytes.Buffer
	testcheck.NoError(t, runQuery([]string{"-profiles", "-json"}, &emptyOutput))
	var empty modelrecipe.ProfileCatalogCoverage
	testcheck.NoError(t, json.Unmarshal(emptyOutput.Bytes(), &empty))
	if empty.Complete || empty.Published != 0 || empty.Registered != len(model.SupportedArchitectures()) {
		t.Fatalf("empty coverage = %+v", empty)
	}
	store = testcheck.Must(overgodb.Create(repository))(t)
	if _, err := modelrecipetest.PublishArchitectureProfileCatalog(t.Context(), store); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, store.Close())
	var output bytes.Buffer
	testcheck.NoError(t, runQuery([]string{"-profiles", "-json"}, &output))
	var coverage modelrecipe.ProfileCatalogCoverage
	testcheck.NoError(t, json.Unmarshal(output.Bytes(), &coverage))
	if !coverage.Complete || coverage.Registered != len(model.SupportedArchitectures()) ||
		coverage.Published != coverage.Registered || len(coverage.Entries) != coverage.Registered {
		t.Fatalf("coverage = %+v", coverage)
	}
}

func TestDatasetCatalogQueryReportsExactCoverage(t *testing.T) {
	dataRoot := t.TempDir()
	roots := dataroot.ForBase(dataRoot)
	t.Setenv(dataroot.Env, dataRoot)
	corpus := filepath.Join(roots.Datasets, "fixture")
	testcheck.NoError(t, os.MkdirAll(corpus, 0o700))
	root, path := roots.Store, filepath.Join(corpus, "fixture.txt")
	testcheck.NoError(t, os.WriteFile(path, []byte("x"), 0o600))
	store := testcheck.Must(overgodb.Create(root))(t)
	if _, err := dataset.RegisterDirectoryDatasetAs(t.Context(), store, "fixture", corpus, ""); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, store.Close())
	var output bytes.Buffer
	testcheck.NoError(t, runQuery([]string{"-datasets", "-json"}, &output))
	var coverage dataset.CatalogCoverage
	testcheck.NoError(t, json.Unmarshal(output.Bytes(), &coverage))
	if !coverage.Complete || coverage.Published != coverage.Registered || coverage.Available != coverage.Registered {
		t.Fatalf("coverage = %+v", coverage)
	}
}

func TestRunQueriesSeededStore(t *testing.T) {
	dataRoot := t.TempDir()
	root := dataroot.ForBase(dataRoot).Store
	t.Setenv(dataroot.Env, dataRoot)
	store := testcheck.Must(overgodb.Create(root))(t)
	id, _ := artifact.IdentifyBytes(artifact.KindDataset, []byte("dataset"))
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key:       "fixture/query-cli",
		Artifacts: []artifact.Descriptor{{ID: id, Size: 7}},
		Aliases:   []artifact.AliasBinding{{Name: "dataset/current", Target: id}},
	}); err != nil {
		t.Fatal(err)
	}
	testcheck.NoError(t, store.Close())
	var text bytes.Buffer
	testcheck.NoError(t, runQuery([]string{"-kind", "dataset"}, &text))
	if !strings.Contains(text.String(), id.String()) || !strings.Contains(text.String(), "dataset/current") {
		t.Fatalf("text output = %q", text.String())
	}
	var encoded bytes.Buffer
	testcheck.NoError(t, runQuery([]string{"-alias", "dataset/current", "-json"}, &encoded))
	var result overgodb.QueryResult
	testcheck.NoError(t, json.Unmarshal(encoded.Bytes(), &result))
	if len(result.Artifacts) != 1 || result.Artifacts[0].ID != id {
		t.Fatalf("JSON result = %+v", result)
	}
}

func TestRunRejectsUnboundedAndInvalidFilters(t *testing.T) {
	t.Setenv(dataroot.Env, "")
	if err := runQuery(nil, &bytes.Buffer{}); err == nil {
		t.Fatal("missing OVERGO_DATA_ROOT accepted")
	}
	if err := runQuery([]string{"-limit", "0"}, &bytes.Buffer{}); err == nil {
		t.Fatal("zero result bound accepted")
	}
	if _, err := parseFollow("sideways"); err == nil {
		t.Fatal("invalid follow direction accepted")
	}
}
