package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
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
		result.Datasets[0].Source != "test" || !result.Datasets[0].Available || result.Catalog == "" {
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
	datasetsDir := store.DataRoots().Datasets
	testcheck.NoError(t, os.MkdirAll(datasetsDir, 0o755))
	path := filepath.Join(datasetsDir, "fixture.txt")
	testcheck.NoError(t, os.WriteFile(path, []byte("x"), 0o600))
	inventory, err := dataset.NewInventory([]dataset.InventoryFile{{
		Path: filepath.Base(path), OriginalName: filepath.Base(path), Modality: "text", Format: "txt", Bytes: 1,
	}})
	testcheck.NoError(t, err)
	version, err := dataset.NewVersion([]dataset.Asset{{Name: "inventory", Artifact: inventory.ID, Records: 1}})
	testcheck.NoError(t, err)
	catalog, err := dataset.NewCatalog([]dataset.CatalogEntry{{
		Name: "fixture", Dataset: version.ID, Inventory: inventory.ID, StorageKind: "file",
		Source: "test", Modality: "text", Formats: []string{"txt"}, Files: 1, Bytes: 1,
	}})
	testcheck.NoError(t, err)
	location, err := artifact.CanonicalLocalLocation(version.ID, artifact.LocationFile, path)
	testcheck.NoError(t, err)
	_, err = dataset.PublishCatalog(t.Context(), store, dataset.CompiledCatalog{
		Catalog: catalog, Datasets: []dataset.Document{version}, Inventories: []dataset.Inventory{inventory},
		Locations: []artifact.Location{location},
	})
	testcheck.NoError(t, err)
}
