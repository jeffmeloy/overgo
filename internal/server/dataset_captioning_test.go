package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingworkflow"
)

// captionsReceipt is what the captions route answers.
type captionsReceipt struct {
	Name     string `json:"name"`
	Dataset  string `json:"dataset"`
	Files    uint64 `json:"files"`
	Pictures int    `json:"pictures"`
	Manifest string `json:"manifest"`
}

// TestCaptionedPicturesBecomeADatasetMOSSReads holds the captions route (page-teach/caption-pictures) to making, of
// stored pictures and the caption settled for each, a dataset in the form MOSS's adapter training reads: the reader
// that training uses (trainingworkflow.PictureManifest) reads the manifest the route wrote and finds each picture's
// bytes and its caption, in the request's order, a caption's tabs and line ends made single spaces since either
// would end it in the manifest. The dataset is registered as pictures, the open workspaces are told the datasets
// list changed, and it is not one the server keeps conversation examples in. A request that cannot be made whole is
// refused with nothing written: a taken name, no pictures, a picture named twice, a stored thing that is no picture,
// an id the store does not hold, a caption of no words; and a server with no datasets directory says what it needs.
func TestCaptionedPicturesBecomeADatasetMOSSReads(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	datasets := filepath.Join(t.TempDir(), "datasets")
	handler := newTestHandlerForRepository(t, store, &fakeGenerator{}, func(config *Config) { config.LibraryIntake.DatasetRoot = datasets })
	harbour, lighthouse, note := []byte("a picture of a harbour"), []byte("a picture of a lighthouse"), []byte("words, not a picture")
	stored := func(data []byte, mediaType string) artifact.Content {
		return artifact.Content{Descriptor: artifact.Descriptor{ID: testutil.ArtifactBytesID(t, artifact.KindOutput, data), Size: uint64(len(data)), MediaType: mediaType}, Data: data}
	}
	contents := []artifact.Content{stored(harbour, "image/png"), stored(lighthouse, "image/jpeg"), stored(note, "text/plain")}
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "captions/pictures", Contents: contents}))(t)
	harbourID, lighthouseID, noteID := contents[0].Descriptor.ID.String(), contents[1].Descriptor.ID.String(), contents[2].Descriptor.ID.String()
	caption := func(name string, pictures ...captionedPicture) (*httptest.ResponseRecorder, captionsReceipt) {
		t.Helper()
		response := serveTestRequest(handler, http.MethodPost, "/datasets/captions", marshalTestJSON(t, datasetCaptionsRequest{Name: name, Pictures: pictures}))
		var receipt captionsReceipt
		if response.Code == http.StatusOK {
			testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &receipt))
		}
		return response, receipt
	}
	changed := workspacesTold(t, handler)

	made, receipt := caption(" harbour ", captionedPicture{Image: harbourID, Caption: "  A harbour\tat dusk,\nin oils. "}, captionedPicture{Image: lighthouseID, Caption: "A lighthouse."})
	if made.Code != http.StatusOK || receipt.Name != "harbour" || receipt.Pictures != 2 || receipt.Files != 3 || receipt.Dataset == "" ||
		receipt.Manifest != filepath.Join(datasets, "harbour", captionManifest) {
		t.Fatalf("captioned dataset status=%d body=%s", made.Code, made.Body)
	}
	if told := changed(); !slices.Equal(told, []string{"/datasets"}) {
		t.Fatalf("the captioned dataset told the open workspaces that %v changed, want the datasets list alone", told)
	}
	pictures, _, err := trainingworkflow.PictureManifest(receipt.Manifest)
	if err != nil {
		t.Fatalf("MOSS's manifest reader refuses the manifest the route wrote: %v", err)
	}
	read := make([][3]string, len(pictures))
	for index, picture := range pictures {
		read[index] = [3]string{filepath.Base(picture.Path), picture.Caption, string(picture.Data)}
	}
	if want := [][3]string{{"1.png", "A harbour at dusk, in oils.", string(harbour)}, {"2.jpg", "A lighthouse.", string(lighthouse)}}; !slices.Equal(read, want) {
		t.Fatalf("MOSS's manifest reader reads %q, want %q", read, want)
	}
	var catalog browseDatasetsResponse
	if listed := serveTestRequest(handler, http.MethodGet, "/datasets", ""); listed.Code != http.StatusOK || json.Unmarshal(listed.Body.Bytes(), &catalog) != nil {
		t.Fatalf("catalog status=%d body=%s", listed.Code, listed.Body)
	}
	if index := slices.IndexFunc(catalog.Datasets, func(entry datasetEntry) bool { return entry.Name == "harbour" }); index < 0 ||
		catalog.Datasets[index].Dataset != receipt.Dataset || catalog.Datasets[index].Modality != pictureModality || catalog.Datasets[index].Files != 3 || catalog.Datasets[index].Keeps {
		t.Fatalf("the catalog lists %+v, the receipt names %s", catalog.Datasets, receipt.Dataset)
	}

	one := captionedPicture{Image: harbourID, Caption: "A harbour."}
	for _, refusal := range []struct {
		name     string
		dataset  string
		pictures []captionedPicture
		says     string
	}{
		{"a taken name", "harbour", []captionedPicture{one}, "already exists"},
		{"no pictures", "empty", nil, "between 1 and"},
		{"a picture named twice", "twice", []captionedPicture{one, one}, "picture 2 is picture 1 again"},
		{"a stored thing that is no picture", "words", []captionedPicture{one, {Image: noteID, Caption: "Words."}}, "picture 2 is text/plain"},
		{"an id the store does not hold", "absent", []captionedPicture{{Image: testutil.ArtifactBytesID(t, artifact.KindOutput, []byte("never stored")).String(), Caption: "Nothing."}}, "picture 1 is not stored"},
		{"a caption of no words", "wordless", []captionedPicture{one, {Image: lighthouseID, Caption: " \t\n"}}, "picture 2 has no caption"},
		{"a name that is no folder's", "../harbour", []captionedPicture{one}, "dataset name"},
	} {
		if refused, _ := caption(refusal.dataset, refusal.pictures...); refused.Code != http.StatusBadRequest || !strings.Contains(refused.Body.String(), refusal.says) {
			t.Errorf("%s: status=%d body=%s, want %d saying %q", refusal.name, refused.Code, refused.Body, http.StatusBadRequest, refusal.says)
		}
	}
	if names := directoryNames(t, datasets); !slices.Equal(names, []string{"harbour"}) {
		t.Fatalf("the datasets directory holds %v after the refusals, want harbour alone", names)
	}
	if told := changed(); len(told) != 0 {
		t.Fatalf("the refusals told the open workspaces that %v changed", told)
	}

	bare := newTestHandlerForRepository(t, store, &fakeGenerator{})
	if refused := serveTestRequest(bare, http.MethodPost, "/datasets/captions", marshalTestJSON(t, datasetCaptionsRequest{Name: "harbour", Pictures: []captionedPicture{one}})); refused.Code != http.StatusNotImplemented ||
		!strings.Contains(refused.Body.String(), "datasets directory") {
		t.Fatalf("a server with no datasets directory: status=%d body=%s", refused.Code, refused.Body)
	}
}
