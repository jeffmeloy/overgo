package server

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// TestFrontPageLibrary pins the library lifecycle (professional GUI
// campaign, gui-library): a downloaded dataset directory registers under a
// name and lists in the catalog, a model register resolves the GGUF a
// download directory holds and refuses a directory that holds none or a
// file that is not a model, a validation is refused before its
// prerequisites (a registered model file, a committed Go tree). The dataset
// library leg drives the Library tab's register and validate.
func TestFrontPageLibrary(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	handler := newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{}))
	corpus := filepath.Join(roots.Datasets, "lane-notes")
	testcheck.NoError(t, os.MkdirAll(corpus, 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(corpus, "notes.txt"), []byte("the sea is wide\nthe sky is high\n"), 0o644))
	quoted := func(value string) string {
		data, _ := json.Marshal(value)
		return string(data)
	}
	registered := serveTestRequest(handler, http.MethodPost, "/library/register",
		`{"kind":"dataset","name":"lane-notes","directory":`+quoted(corpus)+`,"modality":"text"}`)
	if registered.Code != http.StatusOK {
		t.Fatalf("dataset register status = %d body=%s", registered.Code, registered.Body.String())
	}
	var receipt struct {
		Kind    string `json:"kind"`
		Dataset string `json:"dataset"`
		Files   uint64 `json:"files"`
	}
	testcheck.NoError(t, json.Unmarshal(registered.Body.Bytes(), &receipt))
	if receipt.Kind != "dataset" || receipt.Dataset == "" || receipt.Files != 1 {
		t.Fatalf("dataset receipt = %+v", receipt)
	}
	listed := serveTestRequest(handler, http.MethodGet, "/datasets", "")
	if listed.Code != http.StatusOK || !strings.Contains(listed.Body.String(), `"name":"lane-notes"`) {
		t.Fatalf("datasets status = %d body=%s", listed.Code, listed.Body.String())
	}

	empty := t.TempDir()
	for _, body := range []string{
		`{"kind":"model","path":` + quoted(empty) + `}`,
		`{"kind":"model","path":` + quoted(filepath.Join(corpus, "notes.txt")) + `}`,
		`{"kind":"plugin","path":"x"}`,
	} {
		if refused := serveTestRequest(handler, http.MethodPost, "/library/register", body); refused.Code == http.StatusOK {
			t.Fatalf("register accepted %s", body)
		}
	}
	refused := serveTestRequest(handler, http.MethodPost, "/library/validate", `{"path":`+quoted(empty)+`}`)
	if refused.Code != http.StatusBadRequest {
		t.Fatalf("validate of an empty directory = %d %s", refused.Code, refused.Body.String())
	}

	routes := serveTestRequest(handler, http.MethodGet, "/workspace/routes", "").Body.String()
	for _, path := range []string{"/library/register", "/library/validate"} {
		if !strings.Contains(routes, path) {
			t.Errorf("route table lacks %s", path)
		}
	}
}
