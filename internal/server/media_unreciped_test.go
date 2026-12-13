package server

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAMediaModelWithNoRecipeSaysWhatItNeeds: a media model the store holds with no recipe at all is listed, not left off
// the page, with what it needs to run, and it cannot be run; the listing a page reads still passes its checks. One whose
// files no source profile names lists nothing. One whose files cannot be read is listed with no task and why, not left
// off the page unsaid.
func TestAMediaModelWithNoRecipeSaysWhatItNeeds(t *testing.T) {
	t.Parallel()
	directory := func(config string) string {
		path := t.TempDir()
		testcheck.NoError(t, os.WriteFile(filepath.Join(path, "config.json"), []byte(config), 0o600))
		return path
	}
	image, text, broken := directory(`{"model_type":"uvit"}`), directory(`{"model_type":"llama"}`), directory(`{"model_type":`)
	waiting := testutil.ArtifactID(t, artifact.KindModel, "waiting")
	got := unrecipedMedia(discovery.CatalogEntry{Model: waiting, Present: true, Location: filepath.Join(image, "model.safetensors")}, image)
	if len(got) != 1 || got[0].Model != waiting || got[0].Task != recipe.TaskImageGen || got[0].Recipe.Valid() ||
		!strings.Contains(got[0].Refusal, "validate -onboard "+filepath.ToSlash(image)) {
		t.Fatalf("listed %+v, want the waiting image model, saying what it needs", got)
	}
	if err := validateWorkflowCapabilities(got); err != nil {
		t.Fatalf("the page's listing refuses a model it shows: %v", err)
	}
	if other := unrecipedMedia(discovery.CatalogEntry{Model: testutil.ArtifactID(t, artifact.KindModel, "text"), Present: true,
		Location: filepath.Join(text, "model.safetensors")}, text); len(other) != 0 {
		t.Fatalf("listed %+v for a model no source profile names", other)
	}
	unread := testutil.ArtifactID(t, artifact.KindModel, "unread")
	listed := unrecipedMedia(discovery.CatalogEntry{Model: unread, Present: true, Location: filepath.Join(broken, "model.safetensors")}, broken)
	if len(listed) != 1 || listed[0].Model != unread || listed[0].Task != "" || listed[0].Name != filepath.Base(broken) ||
		!strings.Contains(listed[0].Refusal, "the workspace cannot say what this model would run: its files' identity:") {
		t.Fatalf("listed %+v, want the model whose files do not read, with no task and why", listed)
	}
	if err := validateWorkflowCapabilities(listed); err != nil {
		t.Fatalf("the page's listing refuses a model it shows: %v", err)
	}
}
