package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"overgo/internal/overgodbtest"
	"overgo/internal/server"
	"overgo/internal/testcheck"
	"path/filepath"
	"strings"
	"testing"
)

func TestIdleAudioWorkspace(t *testing.T) {
	folder := filepath.Join(t.TempDir(), "store")
	store := overgodbtest.Create(t, folder)
	// Exercise the actual launcher composition across the server package boundary.
	// One entry is enough to prove an empty catalog does not invent a runnable task.
	handler := testcheck.Must(idleWorkbench(store, folder, server.LibraryIntake{}, 1, nil))(t)
	defer handler.Close()
	response := httptest.NewRecorder()
	handler.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "/workspace/manifest", nil))
	var manifest struct {
		Tabs []struct {
			ID      string `json:"id"`
			Enabled bool   `json:"enabled"`
		}
	}
	if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &manifest) != nil {
		t.Fatalf("manifest: %d %s", response.Code, response.Body)
	}
	expected := map[string]bool{"chat": false, "generation": false, "model": false, "lens": false}
	for _, tab := range manifest.Tabs {
		if tab.ID == "bookstudio" && !tab.Enabled {
			t.Fatal("films need no chat model to be read, changed and made, and the launcher does not offer them")
		}
		if _, wanted := expected[tab.ID]; wanted {
			if tab.Enabled {
				t.Fatalf("empty launcher invents capability: %+v", tab)
			}
			expected[tab.ID] = true
		}
	}
	for id, found := range expected {
		if !found {
			t.Fatalf("manifest omitted expected tab %s", id)
		}
	}
	response = httptest.NewRecorder()
	handler.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "/generation/capabilities", nil))
	var refusal struct {
		Error struct {
			Type string `json:"type"`
		} `json:"error"`
	}
	if response.Code != http.StatusNotImplemented || json.Unmarshal(response.Body.Bytes(), &refusal) != nil || refusal.Error.Type != "unsupported_operation" {
		t.Fatalf("empty native audio catalog must retain its explicit refusal: %d %s", response.Code, response.Body)
	}
}

// TestFilmsAskTheSwapperForTheirModels: the launcher makes films in its own process, and what they need of a model is asked
// of whoever runs the one that is named.
func TestFilmsAskTheSwapperForTheirModels(t *testing.T) {
	folder := filepath.Join(t.TempDir(), "store")
	asked := make(chan string, 1)
	handler := testcheck.Must(idleWorkbench(overgodbtest.Create(t, folder), folder, server.LibraryIntake{}, 1, http.HandlerFunc(func(response http.ResponseWriter, request *http.Request) {
		var body struct {
			Model string `json:"model"`
		}
		testcheck.NoError(t, json.NewDecoder(request.Body).Decode(&body))
		asked <- request.URL.Path + " of " + body.Model
		http.Error(response, "no card is free", http.StatusServiceUnavailable)
	})))(t)
	defer handler.Close()
	post := func(path, body string) {
		request := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
		request.Header.Set("Content-Type", "application/json")
		response := httptest.NewRecorder()
		handler.ServeHTTP(response, request)
		if response.Code != http.StatusOK {
			t.Fatalf("%s: %d %s", path, response.Code, response.Body)
		}
	}
	post("/bookstudio/create", `{"title":"Crossing","book":"Chapter 1\n\nThe ferry was gone.","models":{"write":"qwen","draw":"","speak":""}}`)
	post("/bookstudio/make", `{"film":"crossing"}`)
	if got := <-asked; got != "/v1/chat/completions of qwen" {
		t.Fatalf("the film asked for %s", got)
	}
}
