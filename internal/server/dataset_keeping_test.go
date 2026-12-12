package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// keepReceipt is what the keep route answers.
type keepReceipt struct {
	Name     string `json:"name"`
	Response string `json:"response"`
	File     string `json:"file"`
	Dataset  string `json:"dataset"`
	Commit   string `json:"commit"`
	Files    uint64 `json:"files"`
	Changed  bool   `json:"changed"`
}

// registeredDirectory is the directory the store locates the version the dataset name resolves to in.
func registeredDirectory(t *testing.T, store artifact.Reader, name string) string {
	t.Helper()
	version, found, err := dataset.Resolve(t.Context(), store, dataset.RegisteredAliasPrefix+name)
	if err != nil || !found {
		t.Fatalf("dataset %s resolves to nothing: found=%v err=%v", name, found, err)
	}
	locations := testcheck.Must(store.Locations(t.Context(), version.ID))(t)
	if len(locations) != 1 {
		t.Fatalf("dataset %s is located at %+v, want one directory", name, locations)
	}
	return locations[0].Value
}

// TestAKeptReplyBecomesAnExample holds the keep route (page-teach/keep-turn) to making a stored reply one example of
// a conversation dataset the server holds. The example is the conversation the server stored up to the reply, the
// reply as it stands or as the request corrects it, in a file named for the response. A name no dataset holds makes
// a dataset of the one example; a name the server holds takes one more file and is a new version under the same
// name, with the earlier version's file left byte for byte, since a run that named the earlier version reads its
// own files and refuses one whose bytes changed. The same words kept again change nothing, and other words for the
// same response are another example. A reply is not written into a dataset registered from another place, a folder
// the server did not register, or a dataset whose files are not conversations; a turn that carries a picture is
// refused, as is a response the store does not hold and a server with no datasets directory.
func TestAKeptReplyBecomesAnExample(t *testing.T) {
	t.Parallel()
	roots, store := overgodbtest.DataRoot(t)
	datasets := roots.Datasets
	handler := newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{pieces: []string{"Paris, I think."}}), func(config *Config) {
		config.LibraryIntake.DatasetRoot = datasets
	})
	respond := func(input, previous string) string {
		t.Helper()
		body := testcheck.Must(json.Marshal(map[string]any{"input": input, "previous_response_id": previous, "max_output_tokens": 1}))(t)
		response := serveTestRequest(handler, http.MethodPost, "/v1/responses", string(body))
		var result responsesResponse
		if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &result) != nil {
			t.Fatalf("seed response: %d %s", response.Code, response.Body)
		}
		return result.ID
	}
	first := respond("What is the capital of France?", "")
	second := respond("And of Italy?", first)
	keep := func(fields map[string]string) (*httptest.ResponseRecorder, keepReceipt) {
		t.Helper()
		response := serveTestRequest(handler, http.MethodPost, "/datasets/keep", marshalTestJSON(t, fields))
		var receipt keepReceipt
		if response.Code == http.StatusOK {
			testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &receipt))
		}
		return response, receipt
	}
	conversation := func(name, file string) []dataset.ChatMessage {
		t.Helper()
		var held dataset.Conversation
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(os.ReadFile(filepath.Join(registeredDirectory(t, store, name), file)))(t), &held))
		return held.Messages
	}
	changed := workspacesTold(t, handler)

	// A name no dataset holds: a dataset of the one example, the reply corrected.
	made, receipt := keep(map[string]string{"name": " capitals ", "response": first, "reply": "Paris."})
	if made.Code != http.StatusOK || receipt.Name != "capitals" || receipt.Response != first || receipt.Files != 1 || !receipt.Changed || receipt.Dataset == "" ||
		!strings.HasPrefix(receipt.File, "kept-"+first+"-") || !strings.HasSuffix(receipt.File, ".json") {
		t.Fatalf("a reply kept under a new name: status=%d body=%s", made.Code, made.Body)
	}
	if told := changed(); !slices.Equal(told, []string{"/datasets"}) {
		t.Fatalf("the kept reply told the open workspaces that %v changed, want the datasets list alone", told)
	}
	want := []dataset.ChatMessage{{Role: "user", Content: "What is the capital of France?"}, {Role: "assistant", Content: "Paris."}}
	if held := conversation("capitals", receipt.File); !slices.Equal(held, want) {
		t.Fatalf("the example holds %+v, want %+v", held, want)
	}
	firstDirectory := registeredDirectory(t, store, "capitals")
	firstFile := testcheck.Must(os.ReadFile(filepath.Join(firstDirectory, receipt.File)))(t)
	var catalog browseDatasetsResponse
	listed := func() datasetEntry {
		t.Helper()
		response := serveTestRequest(handler, http.MethodGet, "/datasets", "")
		if response.Code != http.StatusOK || json.Unmarshal(response.Body.Bytes(), &catalog) != nil {
			t.Fatalf("catalog status=%d body=%s", response.Code, response.Body)
		}
		index := slices.IndexFunc(catalog.Datasets, func(entry datasetEntry) bool { return entry.Name == "capitals" })
		if index < 0 {
			t.Fatalf("the catalog lists %+v, none of them capitals", catalog.Datasets)
		}
		return catalog.Datasets[index]
	}
	if entry := listed(); entry.Dataset != receipt.Dataset || entry.Files != 1 || !entry.Keeps {
		t.Fatalf("the catalog lists %+v after the first example, the receipt names %s", entry, receipt.Dataset)
	}

	// A name the server holds: one more file, a new version, the reply as it stands after the conversation before it.
	joined, next := keep(map[string]string{"name": "capitals", "response": second})
	if joined.Code != http.StatusOK || next.Files != 2 || !next.Changed || next.Dataset == receipt.Dataset || next.File == receipt.File {
		t.Fatalf("a reply kept in a dataset the server holds: status=%d body=%s", joined.Code, joined.Body)
	}
	want = []dataset.ChatMessage{
		{Role: "user", Content: "What is the capital of France?"}, {Role: "assistant", Content: "Paris, I think."},
		{Role: "user", Content: "And of Italy?"}, {Role: "assistant", Content: "Paris, I think."},
	}
	if held := conversation("capitals", next.File); !slices.Equal(held, want) {
		t.Fatalf("the second example holds %+v, want %+v", held, want)
	}
	if after := testcheck.Must(os.ReadFile(filepath.Join(firstDirectory, receipt.File)))(t); !slices.Equal(after, firstFile) {
		t.Fatal("the earlier version's file changed when a reply joined the dataset, so a run that named that version is refused it")
	}
	if entry := listed(); entry.Dataset != next.Dataset || entry.Files != 2 {
		t.Fatalf("the catalog lists %+v after the second example, the receipt names %s", entry, next.Dataset)
	}

	// The same words again change nothing; other words for the same response are another example.
	if again, same := keep(map[string]string{"name": "capitals", "response": second}); again.Code != http.StatusOK || same.Changed || same.Files != 2 || same.Dataset != next.Dataset || same.File != next.File {
		t.Fatalf("the same reply kept again: status=%d body=%s", again.Code, again.Body)
	}
	if corrected, third := keep(map[string]string{"name": "capitals", "response": second, "reply": "Rome."}); corrected.Code != http.StatusOK || !third.Changed || third.Files != 3 || third.File == next.File {
		t.Fatalf("the reply kept again with other words: status=%d body=%s", corrected.Code, corrected.Body)
	}

	// A dataset registered from another place is not written to, and no folder is made for its name.
	outside := filepath.Join(roots.References(), "outside")
	testcheck.NoError(t, os.MkdirAll(outside, 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(outside, "1.json"), []byte(`{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]}`), 0o644))
	if _, err := dataset.RegisterDirectoryDatasetAs(t.Context(), store, "elsewhere", outside, dataset.ModalityStructured); err != nil {
		t.Fatal(err)
	}
	if refused, _ := keep(map[string]string{"name": "elsewhere", "response": first}); refused.Code != http.StatusUnprocessableEntity || !strings.Contains(refused.Body.String(), "outside this server's datasets directory") {
		t.Fatalf("a reply kept under a name registered from another place: status=%d body=%s", refused.Code, refused.Body)
	}
	if names := directoryNames(t, datasets); !slices.Equal(names, []string{"capitals"}) {
		t.Fatalf("the datasets directory holds %v after the refusal, want capitals alone", names)
	}
	// A folder the server did not register, and a registered folder of records that are not conversations.
	testcheck.NoError(t, os.MkdirAll(filepath.Join(datasets, "stray"), 0o755))
	if refused, _ := keep(map[string]string{"name": "stray", "response": first}); refused.Code != http.StatusUnprocessableEntity || !strings.Contains(refused.Body.String(), "not a conversation dataset this server holds") {
		t.Fatalf("a reply kept in a folder the server did not register: status=%d body=%s", refused.Code, refused.Body)
	}
	records := filepath.Join(datasets, "records")
	testcheck.NoError(t, os.MkdirAll(records, 0o755))
	testcheck.NoError(t, os.WriteFile(filepath.Join(records, "1.json"), []byte(`{"city":"Oslo","degrees":4}`), 0o644))
	if _, err := dataset.RegisterDirectoryDatasetAs(t.Context(), store, "records", records, dataset.ModalityStructured); err != nil {
		t.Fatal(err)
	}
	if refused, _ := keep(map[string]string{"name": "records", "response": first}); refused.Code != http.StatusUnprocessableEntity || !strings.Contains(refused.Body.String(), "is not a conversation") ||
		len(directoryNames(t, records)) != 1 {
		t.Fatalf("a reply kept in a dataset of other records: status=%d body=%s, the folder holds %v", refused.Code, refused.Body, directoryNames(t, records))
	}

	// A turn that carries a picture holds more than words.
	recipe, model := testutil.ArtifactID(t, artifact.KindRecipe, "kept-picture-recipe"), testutil.ArtifactID(t, artifact.KindModel, "kept-picture-model")
	if _, err := artifact.CommitBatch(t.Context(), store, artifact.Batch{Key: "kept/picture", Artifacts: []artifact.Descriptor{{ID: recipe}, {ID: model}}}); err != nil {
		t.Fatal(err)
	}
	if _, err := runrecord.PublishInteraction(t.Context(), store, runrecord.Interaction{Response: "resp_pictured", Recipe: recipe, Model: model, Node: "respond"},
		[]runrecord.InteractionMessage{
			{Role: "user", Content: "What is this?", Media: []runrecord.InteractionMedia{{Type: "image", Data: "https://example.invalid/image.png"}}},
			{Role: "assistant", Content: "A harbour."},
		}, runrecord.OutcomeSucceeded); err != nil {
		t.Fatal(err)
	}
	for _, refusal := range []struct {
		name   string
		fields map[string]string
		status int
		says   string
	}{
		{"a turn that carries a picture", map[string]string{"name": "capitals", "response": "resp_pictured"}, http.StatusBadRequest, "a picture or a sound"},
		{"a response the store does not hold", map[string]string{"name": "capitals", "response": "resp_none"}, http.StatusNotFound, "response not found"},
		{"a name that is no folder's", map[string]string{"name": "../capitals", "response": first}, http.StatusBadRequest, "dataset name"},
	} {
		if refused, _ := keep(refusal.fields); refused.Code != refusal.status || !strings.Contains(refused.Body.String(), refusal.says) {
			t.Errorf("%s: status=%d body=%s, want %d saying %q", refusal.name, refused.Code, refused.Body, refusal.status, refusal.says)
		}
	}
	if entry := listed(); entry.Files != 3 {
		t.Fatalf("the refusals left the dataset with %d files, want the 3 kept", entry.Files)
	}

	// A server with no datasets directory says what it needs.
	bare := newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{pieces: []string{"Paris."}}))
	if refused := serveTestRequest(bare, http.MethodPost, "/datasets/keep", marshalTestJSON(t, map[string]string{"name": "capitals", "response": first})); refused.Code != http.StatusNotImplemented ||
		!strings.Contains(refused.Body.String(), "datasets directory") {
		t.Fatalf("a server with no datasets directory: status=%d body=%s", refused.Code, refused.Body)
	}
}
