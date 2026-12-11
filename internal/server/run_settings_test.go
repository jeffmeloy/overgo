package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"overgo/internal/overgodbtest"
)

// TestTwoRunsAtOnceKeepTheirOwnSettings holds the measuring pass a server's Tensors tab runs to the server's own: two
// servers at once, each counting the full passes through its own measuring pass, each measure their model's spectra
// once and count only their own pass. The measuring pass had been a package variable a test replaced, so each test
// that counted passes ran alone (SQA-758).
func TestTwoRunsAtOnceKeepTheirOwnSettings(t *testing.T) {
	t.Parallel()
	passes := make([]fullPasses, 2)
	handlers := make([]*Handler, len(passes))
	for index := range passes {
		store := overgodbtest.Open(t, t.TempDir())
		handlers[index] = passes[index].through(newTestHandlerForRepository(t, store, tensorPathGenerator{fakeGenerator: &fakeGenerator{}, path: writeTensorFixture(t)}))
	}
	answered := make([]*httptest.ResponseRecorder, len(handlers))
	var requests sync.WaitGroup
	for index, handler := range handlers {
		requests.Go(func() {
			answered[index] = serveTestRequest(handler, http.MethodGet, "/analyze/tensors?wait=spectra", "")
		})
	}
	requests.Wait()
	for index := range handlers {
		var result analyzeTensorsResponse
		if answered[index].Code != http.StatusOK || json.Unmarshal(answered[index].Body.Bytes(), &result) != nil {
			t.Fatalf("server %d answered %d: %s", index, answered[index].Code, answered[index].Body.String())
		}
		if counted := passes[index].count.Load(); counted != 1 || result.Spectra != spectraComplete {
			t.Errorf("server %d counted %d full passes and answered %s; want its own one pass, complete", index, counted, result.Spectra)
		}
	}
}
