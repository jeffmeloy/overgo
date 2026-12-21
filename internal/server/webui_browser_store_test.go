package server

import (
	"maps"
	"os"
	"path/filepath"
	"testing"

	"overgo/internal/dataroot"
	"overgo/internal/discovery"
	"overgo/internal/jsonfile"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/servingtest/activated"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// browserJourneyModel is one model the browser journeys serve, as testdata/browser_journey.json lists it: the task it is
// activated for and its file or folder by name under the data root's models or checkpoints
// (dataroot.Roots.ResolveModelPath); a servable model also names the projector served with it and the folder whose
// model config it declares, where it has them.
type browserJourneyModel struct {
	Task      recipe.Task `json:"task"`
	Path      string      `json:"path"`
	Projector string      `json:"projector,omitzero"`
	Config    string      `json:"config,omitzero"`
}

const (
	firstRunModels = "browser_firstrun.json"
	realUseModels  = "browser_real_use.json"
)

// browserJourneyModels combines common models with only this journey's additional legs.
func browserJourneyModels(t *testing.T, journey string) []browserJourneyModel {
	t.Helper()
	var listed, extra []browserJourneyModel
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join("testdata", "browser_journey.json"), &listed))
	testcheck.NoError(t, jsonfile.DecodeStrict(filepath.Join("testdata", journey), &extra))
	return append(listed, extra...)
}

// browserJourneyStore makes the browser journeys' store: a data root of their own in which every model the journey list
// names is activated from its own files, read where they lie (activated.Inference, activated.Capability), and closed for
// the journey's own processes to open. The journeys had copied the live store's catalog into it
// (store-pins/browser-journey).
func browserJourneyStore(t *testing.T, journey string) dataroot.Roots {
	t.Helper()
	live := testcheck.Must(dataroot.Resolve())(t)
	roots, store := activated.Root(t)
	for _, model := range browserJourneyModels(t, journey) {
		if model.Task == recipe.TaskInference {
			activated.Inference(t, store, live.ResolveModelPath(model.Path), live.ResolveModelPath(model.Projector), live.ResolveModelPath(model.Config))
		} else {
			activated.Capability(t, store, live.ResolveModelPath(model.Path), model.Task)
		}
	}
	testcheck.NoError(t, store.Close())
	return roots
}

// TestBrowserJourneyStoreIsBuiltFromFixtures checks the two journeys' actual
// activation lists, including the picker, projection and picture prompt legs.
func TestBrowserJourneyStoreIsBuiltFromFixtures(t *testing.T) {
	for _, journey := range []string{firstRunModels, realUseModels} {
		want := map[recipe.Task]int{"inference": 1, "image-gen": 1, "video-gen": 1, "speech": 1, "vqa": 1, "transcription": 1}
		wantProjected := 0
		if journey == firstRunModels {
			wantProjected = 1
			want["inference"], want["video-gen"] = 3, 3 // model switch, projection, Wan and LiveEdit
		} else {
			want["image-gen"], want["forecast"], want["tabular"] = 2, 1, 1 // picture prompt, graph and table
		}
		got, seen := map[recipe.Task]int{}, map[[2]string]bool{}
		projected := 0
		for _, model := range browserJourneyModels(t, journey) {
			key := [2]string{string(model.Task), model.Path}
			if model.Path == "" || seen[key] {
				t.Errorf("%s has an empty or repeated model %v", journey, key)
			}
			seen[key] = true
			for _, name := range []string{model.Path, model.Projector, model.Config} {
				if name != "" && !filepath.IsLocal(name) {
					t.Errorf("%s names %q outside the data root", journey, name)
				}
			}
			got[model.Task]++
			if model.Projector != "" {
				projected++
			}
		}
		if !maps.Equal(got, want) || projected != wantProjected {
			t.Errorf("%s activates %v (%d projected), want only %v", journey, got, projected, want)
		}
	}
	// Opening the child catalog must reuse the same inventory, even when
	// it started with a cold GGUF in a private data root.
	live, source := overgodbtest.DataRoot(t)
	testcheck.NoError(t, source.Close())
	t.Setenv(dataroot.Env, filepath.Dir(live.Store))
	model := filepath.Join(live.Models, "tiny.gguf")
	testcheck.NoError(t, os.WriteFile(model, testcheck.Must(os.ReadFile(testutil.HermeticLlamaGGUF(t, 32)))(t), 0o600))
	_, store := activated.Root(t)
	candidate := activated.Inference(t, store, model, "", "").Inference
	want, size, ok := candidate.Inventory.Claim(model)
	got, bytes, found := discovery.LoadMemo(t.Context(), store).Claim(model)
	if !ok || !found || got != want || bytes != size {
		t.Fatalf("private server must reuse its activated GGUF: got %v (%d bytes, %t), want %v (%d bytes)", got, bytes, found, want, size)
	}
}
