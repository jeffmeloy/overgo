package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/testcheck"
)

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

func TestDatasetAuditIsReadOnly(t *testing.T) {
	base := t.TempDir()
	roots := dataroot.ForBase(base)
	t.Setenv(dataroot.Env, base)
	testcheck.WriteTextFile(t, roots.Datasets, "local/a.jsonl", `{"canary_string":"publisher marker"}`)
	testcheck.WriteTextFile(t, roots.Datasets, "ami-annotations/fixture.zip", "annotations")
	testcheck.WriteTextFile(t, roots.Datasets, "manifest.json", `{"datasets":[{"default_path":"datasets/missing"}]}`)
	store := testcheck.Must(overgodb.Create(roots.Store))(t)
	reg := testcheck.Must(dataset.RegisterDirectoryDatasetAs(t.Context(), store, "local", filepath.Join(roots.Datasets, "local"), ""))(t)
	coverage := testcheck.Must(dataset.InspectCatalog(t.Context(), store))(t)
	binding := dataset.CatalogSource{Name: "local", Dataset: reg.Dataset, Inventory: coverage.Entries[0].Entry.Inventory, Source: "publisher", Terms: "fixture", Use: "train", TrainingPermitted: true}
	input := filepath.Join(base, "sources.json")
	testcheck.NoError(t, os.WriteFile(input, testcheck.Must(json.Marshal([]dataset.CatalogSource{binding}))(t), 0o600))
	head, seq := store.Head()
	testcheck.NoError(t, store.Close())
	before := testcheck.Tree(t, base)
	var out bytes.Buffer
	testcheck.NoError(t, runQuery([]string{"-dataset-audit", "-dataset-sources", input}, &out))
	var report dataset.CatalogAudit
	testcheck.NoError(t, json.Unmarshal(out.Bytes(), &report))
	if report.Registered != 1 || len(report.Candidates) != 1 || report.Candidates[0].Name != "ami-annotations" || report.Manifest.Missing != 1 ||
		len(report.Sources) != 1 || !report.Sources[0].Bound || report.Sources[0].Canaries != 1 || report.Sources[0].TrainingEvidence {
		t.Fatalf("audit = %+v", report)
	}
	if !slices.Equal(before, testcheck.Tree(t, base)) {
		t.Fatal("audit changed inputs")
	}
	reopened := testcheck.Must(overgodb.OpenReadOnly(roots.Store))(t)
	defer reopened.Close()
	if after, n := reopened.Head(); after != head || n != seq {
		t.Fatal("audit published a change")
	}
}
