package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

func TestBrowseDatasetsUsesCatalog(t *testing.T) {
	t.Parallel()
	_, store := overgodbtest.DataRoot(t)
	publishDatasetFixture(t, store)
	handler := newTestHandlerForRepository(t, store, &fakeGenerator{})
	response := serveTestRequest(handler, http.MethodGet, "/datasets", "")
	if response.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", response.Code, response.Body.String())
	}
	var result browseDatasetsResponse
	testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
	if result.Count != 1 || len(result.Datasets) != result.Count || result.Datasets[0].Name != "fixture" ||
		result.Datasets[0].Source != "local" || !result.Datasets[0].Available || result.Catalog == "" {
		t.Fatalf("result = %+v", result)
	}
	// A workflow's dataset control takes the dataset's identity, which the listing names beside it.
	if id, err := artifact.ParseID(result.Datasets[0].Dataset); err != nil || id.Kind() != artifact.KindDataset {
		t.Fatalf("listed dataset id %q (%v), want a dataset identity", result.Datasets[0].Dataset, err)
	}
}

func TestBrowseDatasetsUnconfigured(t *testing.T) {
	t.Parallel()
	handler := newTestHandler(t, &fakeGenerator{})
	response := serveTestRequest(handler, http.MethodGet, "/datasets", "")
	if response.Code != http.StatusNotImplemented {
		t.Fatalf("status=%d, want 501", response.Code)
	}
}

func TestBrowseDatasetsRequiresActiveCatalog(t *testing.T) {
	t.Parallel()
	handler := newTestHandlerWithRepository(t, &fakeGenerator{})
	response := serveTestRequest(handler, http.MethodGet, "/datasets", "")
	if response.Code != http.StatusNotFound {
		t.Fatalf("status=%d, want 404", response.Code)
	}
}

func TestBrowseDatasetsRejectsNonGet(t *testing.T) {
	t.Parallel()
	handler := newTestHandlerWithRepository(t, &fakeGenerator{})
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, httptest.NewRequest(http.MethodPost, "/datasets", nil))
	if response.Code != http.StatusMethodNotAllowed {
		t.Fatalf("status=%d, want 405", response.Code)
	}
}

func publishDatasetFixture(t *testing.T, store *overgodb.Store) {
	t.Helper()
	corpus := filepath.Join(store.DataRoots().Datasets, "fixture")
	testcheck.NoError(t, os.MkdirAll(corpus, 0o755))
	path := filepath.Join(corpus, "fixture.txt")
	testcheck.NoError(t, os.WriteFile(path, []byte("x"), 0o600))
	_, err := dataset.RegisterDirectoryDatasetAs(t.Context(), store, "fixture", corpus, "")
	testcheck.NoError(t, err)
}

// TestBrowseDatasetsShowsCompositionRunsWithoutPreview exposes IDs apart from registered training data.
func TestBrowseDatasetsShowsCompositionRunsWithoutPreview(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	_, store := overgodbtest.DataRoot(t)
	handler := newTestHandlerForRepository(t, store, &fakeGenerator{})
	asset := testcheck.Must(artifact.JSONContent(artifact.JSONContract(artifact.KindDatasetShard, "overgo/fixture/v1"), "private case"))(t)
	version := testcheck.Must(dataset.NewVersion([]dataset.Asset{{Name: "composition", Artifact: asset.Descriptor.ID, Records: 1}}))(t)
	run := func(name string) artifact.ID {
		return testcheck.Must(artifact.IdentifyBytes(artifact.KindRun, []byte(name)))(t)
	}
	proof := dataset.Handoff{Release: version.ID, Continuation: run("scored"), Greedy: run("generated"), Retrieval: run("retrieval"), MOSS: run("moss")}
	receipt := testcheck.Must(proof.Content())(t)
	proof.Receipt = receipt.Descriptor.ID
	batch := testcheck.Must(dataset.PublicationBatch("test/handoff", []dataset.Document{version}, []artifact.AliasBinding{artifact.AliasMove(dataset.MixedReleaseAlias, version.ID, artifact.ID{})}))(t)
	batch.Contents = append(batch.Contents, asset, receipt)
	batch.Aliases = append(batch.Aliases, artifact.AliasMove(dataset.HandoffAlias, proof.Receipt, artifact.ID{}))
	testcheck.Must(store.Commit(ctx, batch))(t)
	response := serveTestRequest(handler, http.MethodGet, "/datasets", "")
	var result browseDatasetsResponse
	testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
	if response.Code != http.StatusOK || result.Handoff == nil || *result.Handoff != proof || result.Count != 0 || len(result.Datasets) != 0 || strings.Contains(response.Body.String(), "private case") {
		t.Fatalf("composition leaked or missing: %s", response.Body)
	}
}
