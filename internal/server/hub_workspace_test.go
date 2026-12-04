package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
)

// hubTestServer serves one model repository with a digest-declared file, the
// same shape the workbench's discovery surface consumes.
func hubTestServer(t *testing.T, weights []byte) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/models", func(response http.ResponseWriter, request *http.Request) {
		_ = json.NewEncoder(response).Encode([]map[string]any{{"id": "acme/tiny", "downloads": 3}})
	})
	mux.HandleFunc("GET /api/models/acme/tiny", testcheck.HubModelInfo("weights.bin", weights))
	mux.HandleFunc("GET /acme/tiny/resolve/rev0/weights.bin", func(response http.ResponseWriter, _ *http.Request) {
		_, _ = response.Write(weights)
	})
	server := httptest.NewServer(mux)
	t.Cleanup(server.Close)
	return server
}

func hubTestHandler(t *testing.T, endpoint string, store *overgodb.Store) *Handler {
	t.Helper()
	handler := testcheck.Must(New(Config{
		ModelID:            testModelID,
		MaxTokens:          testMaxTokens,
		DefaultTemperature: testNeutralTemperature,
		DefaultTopP:        testFullTopP,
		Analysis:           testAnalysisPolicy,
		Repository:         store,
		HubEndpoint:        endpoint,
	}, &fakeGenerator{}))(t)
	return handler
}

// TestWorkbenchAPIHubSearch proxies one bounded query and refuses an
// unbounded or oversized one.
func TestWorkbenchAPIHubSearch(t *testing.T) {
	t.Parallel()
	hub := hubTestServer(t, []byte("weights"))
	_, store := overgodbtest.DataRoot(t)
	handler := hubTestHandler(t, hub.URL, store)
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/hub/search?q=tiny", nil))
	if recorder.Code != http.StatusOK || !strings.Contains(recorder.Body.String(), "acme/tiny") {
		t.Fatalf("search status=%d body=%s", recorder.Code, recorder.Body.String())
	}
	recorder = httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/hub/search?limit=100000", nil))
	if recorder.Code != http.StatusBadRequest {
		t.Fatalf("oversized limit status=%d", recorder.Code)
	}
}

// TestWorkbenchAPIDownloadJob runs one verified download to completion and
// observes it through the job listing.
func TestWorkbenchAPIDownloadJob(t *testing.T) {
	t.Parallel()
	weights := []byte("downloadable weight bytes")
	hub := hubTestServer(t, weights)
	roots, store := overgodbtest.DataRoot(t)
	handler := hubTestHandler(t, hub.URL, store)
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodPost, "/hub/downloads",
		strings.NewReader(`{"kind":"models","repository":"acme/tiny","revision":"","directory":""}`)))
	if recorder.Code != http.StatusAccepted {
		t.Fatalf("start status=%d body=%s", recorder.Code, recorder.Body.String())
	}
	for {
		recorder = httptest.NewRecorder()
		handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/hub/downloads", nil))
		var listed struct {
			Downloads []downloadJob `json:"downloads"`
		}
		testcheck.NoError(t, json.Unmarshal(recorder.Body.Bytes(), &listed))
		if len(listed.Downloads) != 1 {
			t.Fatalf("downloads=%v", listed.Downloads)
		}
		job := listed.Downloads[0]
		if job.State == downloadStateFailed {
			t.Fatalf("download failed: %s", job.Error)
		}
		if job.State == downloadStateSucceeded {
			if job.Files != 1 || job.Revision != "rev0" {
				t.Fatalf("job=%+v", job)
			}
			break
		}
		// The job finishes once its goroutine has run; the scheduler paces the look.
		runtime.Gosched()
	}
	stored, err := os.ReadFile(filepath.Join(roots.Models, "tiny", "weights.bin"))
	if err != nil || string(stored) != string(weights) {
		t.Fatalf("stored=%q err=%v", stored, err)
	}
}

// TestWorkbenchAPIDownloadRefusals pins the refusal surface: no configured
// store, and a directory trying to escape the store's role root.
func TestWorkbenchAPIDownloadRefusals(t *testing.T) {
	t.Parallel()
	hub := hubTestServer(t, []byte("w"))
	handler := hubTestHandler(t, hub.URL, nil)
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodPost, "/hub/downloads",
		strings.NewReader(`{"kind":"models","repository":"acme/tiny","revision":"","directory":""}`)))
	if recorder.Code != http.StatusServiceUnavailable {
		t.Fatalf("no-store status=%d", recorder.Code)
	}
	_, store := overgodbtest.DataRoot(t)
	handler = hubTestHandler(t, hub.URL, store)
	recorder = httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodPost, "/hub/downloads",
		strings.NewReader(`{"kind":"models","repository":"acme/tiny","revision":"","directory":"../escape"}`)))
	if recorder.Code != http.StatusBadRequest {
		t.Fatalf("escape status=%d body=%s", recorder.Code, recorder.Body.String())
	}
}

// TestWorkbenchAPICatalogWithoutStore reports the absent repository as a
// typed unavailability rather than an empty catalog.
func TestWorkbenchAPICatalogWithoutStore(t *testing.T) {
	t.Parallel()
	handler := hubTestHandler(t, "", nil)
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/catalog/models", nil))
	if recorder.Code != http.StatusServiceUnavailable {
		t.Fatalf("catalog status=%d body=%s", recorder.Code, recorder.Body.String())
	}
}
