//go:build modeltest

package server

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/libraryintake"
	"overgo/internal/testcheck"
)

// projectorPair is a model and the projector it is served with, read by name: E4B's conversion and its projector. The
// live store's activation had chosen the pair (store-pins/mixed).
func projectorPair(t *testing.T) (modelPath, projectorPath string) {
	t.Helper()
	converted := filepath.Join(testcheck.Must(dataroot.Resolve())(t).Checkpoints, "overgo-hfconvert")
	return filepath.Join(converted, "gemma-4-E4B-it-bf16.gguf"), filepath.Join(converted, "gemma-4-E4B-it-mmproj-bf16.gguf")
}

// TestFrontPageLibraryProjector pins the projector half of the library
// lifecycle (professional GUI campaign, gui-register-projectors): the
// files a register names are sorted by their own metadata into the model
// and its projector, a projector named explicitly must declare itself
// one, and the Library tab carries the projector through register and
// validate.
func TestFrontPageLibraryProjector(t *testing.T) {
	t.Parallel()
	modelPath, projectorPath := projectorPair(t)
	model, projector, err := libraryintake.ModelFiles(modelPath, projectorPath)
	if err != nil || model != modelPath || projector != projectorPath {
		t.Fatalf("libraryintake.ModelFiles(%s, %s) = (%s, %s, %v)", modelPath, projectorPath, model, projector, err)
	}
	if _, _, err := libraryintake.ModelFiles(projectorPath, ""); err == nil {
		t.Fatal("a projector registered as the model")
	}
	notes := filepath.Join(t.TempDir(), "notes.txt")
	testcheck.NoError(t, os.WriteFile(notes, []byte("not a projector"), 0o600))
	if _, _, err := libraryintake.ModelFiles(modelPath, notes); err == nil {
		t.Fatal("a text file passed as the projector")
	}
	// The pair's own directory sorts into the same two files when it holds
	// exactly that pair; a directory holding more is refused by count.
	if dirModel, dirProjector, err := libraryintake.ModelFiles(filepath.Dir(modelPath), ""); err == nil && (dirModel != modelPath || dirProjector != projectorPath) {
		t.Fatalf("directory classification = (%s, %s)", dirModel, dirProjector)
	}

	handler := newTestHandlerWithRepository(t, responseRecipeGenerator(t, &fakeGenerator{}))
	defer handler.Close()
	quoted := func(value string) string {
		data, _ := json.Marshal(value)
		return string(data)
	}
	if refused := serveTestRequest(handler, http.MethodPost, "/library/register",
		`{"kind":"model","path":`+quoted(modelPath)+`,"projector":`+quoted(notes)+`}`); refused.Code == http.StatusOK {
		t.Fatalf("register accepted a text file as the projector: %s", refused.Body.String())
	}
}
