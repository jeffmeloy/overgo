package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/latentvideo"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/safetensors"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func videoWorkspaceFixture(t *testing.T) (*Handler, *nativeMediaWorkspace, []byte) {
	t.Helper()
	store := testcheck.Must(overgodb.Open(t.TempDir()))(t)
	video := []byte("mp4-output-bytes")
	videoID := testutil.ArtifactBytesID(t, artifact.KindOutput, video)
	generateRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "video-generate-recipe")
	generateRun := testutil.ArtifactID(t, artifact.KindRun, "video-generate-run")
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key:       "native/video/outputs",
		Artifacts: []artifact.Descriptor{{ID: generateRecipe}, {ID: generateRun}},
		Contents: []artifact.Content{
			{Descriptor: artifact.Descriptor{ID: videoID, Size: uint64(len(video)), MediaType: "video/mp4"}, Data: video},
		},
	}); err != nil {
		t.Fatal(err)
	}
	workspace := &nativeMediaWorkspace{
		fakeGenerator: &fakeGenerator{},
		capabilities: []WorkflowCapability{
			{
				Task: recipe.TaskVideoGen, Recipe: generateRecipe,
				Stages: []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.video"}}},
				Controls: []workflowControl{
					{Name: "prompt", Type: workflowControlText, Required: true},
					{Name: "format", Type: workflowControlText, Choices: []string{"gif", "mp4"}, Default: "mp4"},
				},
			},
		},
		completion: map[recipe.Task]operation.Completion{
			recipe.TaskVideoGen: {Run: generateRun, Outputs: []artifact.ID{videoID}},
		},
	}
	handler := testcheck.Must(New(Config{Repository: store, Workflows: workspace}, workspace))(t)
	t.Cleanup(func() {
		_ = handler.Close()
		_ = store.Close()
	})
	return handler, workspace, video
}

// TestVideoGenerationWorkspace pins the text-to-video protocol: a
// prompt runs the registered video-gen capability as one workflow
// operation, the output must be a committed video artifact, and its
// content URL serves the exact bytes as video/mp4.
func TestVideoGenerationWorkspace(t *testing.T) {
	t.Parallel()
	handler, workspace, video := videoWorkspaceFixture(t)
	recipeID := workspace.capabilities[0].Recipe
	response := serveTestRequest(handler, http.MethodPost, "/v1/videos/generations",
		`{"model":"`+recipeID.String()+`","prompt":"a fox on a trail"}`)
	if response.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", response.Code, response.Body.String())
	}
	var result nativeImageResponse
	testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
	if len(result.Data) != 1 {
		t.Fatalf("videos=%+v", result.Data)
	}
	content := serveTestRequest(handler, http.MethodGet, result.Data[0].URL, "")
	if content.Code != http.StatusOK || content.Header().Get("Content-Type") != "video/mp4" ||
		!bytes.Equal(content.Body.Bytes(), video) {
		t.Fatalf("content status=%d type=%q", content.Code, content.Header().Get("Content-Type"))
	}
	if len(workspace.executed) != 1 || workspace.executed[0] != recipe.TaskVideoGen {
		t.Fatalf("executed=%v", workspace.executed)
	}
}

// TestAVideoRequestIsGivenItsFormatsDefault holds the intake to the default a
// control declares: a clip asked for in no format, or in a null one, runs with
// the control's "mp4" in its request, so the request recorded names what ran,
// and one that names "gif" keeps it. A default outside its control's choices,
// or on a control that is no text, is refused with the capability.
func TestAVideoRequestIsGivenItsFormatsDefault(t *testing.T) {
	t.Parallel()
	handler, workspace, _ := videoWorkspaceFixture(t)
	recipeID := workspace.capabilities[0].Recipe.String()
	for body, want := range map[string]string{
		`{"model":"` + recipeID + `","prompt":"a fox"}`:                 "mp4",
		`{"model":"` + recipeID + `","prompt":"a fox","format":null}`:   "mp4",
		`{"model":"` + recipeID + `","prompt":"a fox","format":"gif"}`:  "gif",
		`{"model":"` + recipeID + `","prompt":"an owl","format":"mp4"}`: "mp4",
	} {
		response := serveTestRequest(handler, http.MethodPost, "/v1/videos/generations", body)
		if response.Code != http.StatusOK {
			t.Fatalf("%s: status=%d body=%s", body, response.Code, response.Body.String())
		}
		workspace.mu.Lock()
		input := workspace.inputs[len(workspace.inputs)-1]
		workspace.mu.Unlock()
		var ran struct {
			Format string `json:"format"`
		}
		testcheck.NoError(t, json.Unmarshal(input, &ran))
		if ran.Format != want {
			t.Fatalf("%s ran with %s, want the format %q", body, input, want)
		}
	}
	for _, control := range []workflowControl{
		{Name: "format", Type: workflowControlText, Choices: []string{"gif", "mp4"}, Default: "webm"},
		{Name: "steps", Type: workflowControlInteger, Default: "4"},
	} {
		capability := workspace.capabilities[0]
		capability.Controls = []workflowControl{control}
		if err := validateWorkflowCapabilities([]WorkflowCapability{capability}); err == nil {
			t.Fatalf("a control %+v was admitted", control)
		}
	}
}

// TestTheWorkbenchOffersTheOfficialWanPreset holds the workbench's Wan video controls (wan-t2v-run/served):
// BindGenerationCatalog exposes comfy-official on the preset control with the official workflow settings, passes
// capability validation, keeps a preset-only request free of default overrides through intake, and validates cleanly
// as a Wan prompt-form request.
func TestTheWorkbenchOffersTheOfficialWanPreset(t *testing.T) {
	t.Parallel()
	wanDir := t.TempDir()
	cfg := `{"dim":16,"ffn_dim":32,"freq_dim":16,"in_dim":16,"out_dim":16,"num_heads":2,"num_layers":1,"text_len":512,"eps":1e-6}`
	testcheck.NoError(t, os.WriteFile(filepath.Join(wanDir, "config.json"), []byte(cfg), 0o600))
	testcheck.NoError(t, safetensors.Save(
		filepath.Join(wanDir, "diffusion_pytorch_model.safetensors"),
		map[string][]float32{"patch_embedding.weight": make([]float32, 16*16*1*2*2)},
		map[string][]int{"patch_embedding.weight": {16, 16, 1, 2, 2}},
		nil,
	))
	catalog := BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent)
	controls, refusal := catalog.Controls(modelrecipe.ModuleLatentVideoPrepare, wanDir)
	if refusal != "" {
		t.Fatal(refusal)
	}
	capability := WorkflowCapability{
		Task:     recipe.TaskVideoGen,
		Recipe:   testutil.ArtifactID(t, artifact.KindRecipe, "wan-official-preset-recipe"),
		Stages:   []recipe.Stage{{Node: recipe.Node{ID: "prepare", Module: modelrecipe.ModuleLatentVideoPrepare}}},
		Controls: controls,
	}
	testcheck.NoError(t, validateWorkflowCapabilities([]WorkflowCapability{capability}))
	presetAt := slices.IndexFunc(controls, func(c workflowControl) bool { return c.Name == "preset" })
	if presetAt < 0 || !slices.Contains(controls[presetAt].Choices, "comfy-official") {
		t.Fatalf("workbench Wan preset control missing comfy-official: %+v", controls)
	}
	var official struct {
		Frames     int     `json:"frames"`
		Width      int     `json:"width"`
		Height     int     `json:"height"`
		Steps      int     `json:"steps"`
		Shift      float64 `json:"shift"`
		GuideScale float64 `json:"guide_scale"`
		Sampler    string  `json:"sampler"`
		Schedule   string  `json:"schedule"`
	}
	testcheck.NoError(t, json.Unmarshal(controls[presetAt].Settings["comfy-official"], &official))
	if official.Frames != 33 || official.Width != 832 || official.Height != 480 || official.Steps != 30 ||
		official.Shift != 8 || official.GuideScale != 6 || official.Sampler != "uni_pc" || official.Schedule != "simple" {
		t.Fatalf("workbench comfy-official settings = %s", controls[presetAt].Settings["comfy-official"])
	}
	filled := testcheck.Must(withDefaults(controls, json.RawMessage(`{"prompt":"a red fox","preset":"comfy-official"}`)))(t)
	var req latentvideo.WanRequest
	testcheck.NoError(t, json.Unmarshal(filled, &req))
	testcheck.NoError(t, latentvideo.ValidateWanRequestForm(req))
	if req.Preset != "comfy-official" || req.Format != "mp4" || req.Frames != 0 || req.Steps != 0 || req.Width != 0 || req.Height != 0 {
		t.Fatalf("intake filled preset request as %+v (%s); want preset comfy-official, format mp4, and zero overrides", req, filled)
	}
}
