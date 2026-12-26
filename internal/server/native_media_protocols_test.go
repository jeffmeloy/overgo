package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"image/color"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/latentvideo"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type nativeMediaWorkspace struct {
	*fakeGenerator
	capabilities []WorkflowCapability
	completion   map[recipe.Task]operation.Completion
	mu           sync.Mutex
	executed     []recipe.Task
	inputs       []json.RawMessage
	sources      []artifact.ID
	// root is the directory of the store the outputs are committed to.
	root string
	// answer, where set, gives a run its completion from its capability and input; a run it does not answer is given
	// its task's completion.
	answer func(capability WorkflowCapability, input json.RawMessage) (operation.Completion, bool)
}

func (workspace *nativeMediaWorkspace) WorkflowCapabilities(context.Context, WorkflowKind) ([]WorkflowCapability, error) {
	return workspace.capabilities, nil
}

func (workspace *nativeMediaWorkspace) ExecuteWorkflow(
	ctx context.Context,
	_ WorkflowKind,
	capability WorkflowCapability,
	input json.RawMessage,
	reporter operation.Reporter,
) (operation.Completion, error) {
	workspace.mu.Lock()
	workspace.executed = append(workspace.executed, capability.Task)
	workspace.inputs = append(workspace.inputs, bytes.Clone(input))
	workspace.sources = workflowSources(ctx)
	workspace.mu.Unlock()
	reporter.Publishing()
	if workspace.answer != nil {
		if completion, answered := workspace.answer(capability, input); answered {
			return completion, nil
		}
	}
	return workspace.completion[capability.Task], nil
}

func nativeMediaProtocolFixture(t *testing.T) (*Handler, *nativeMediaWorkspace, []byte, []byte) {
	t.Helper()
	roots, store := overgodbtest.DataRoot(t)
	root := roots.Store
	image, audio := []byte("image-output"), tinyPCM16WAV()
	imageID := testutil.ArtifactBytesID(t, artifact.KindOutput, image)
	audioID := testutil.ArtifactBytesID(t, artifact.KindOutput, audio)
	imageRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "native-image-recipe")
	audioRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "native-audio-recipe")
	imageRun := testutil.ArtifactID(t, artifact.KindRun, "native-image-run")
	audioRun := testutil.ArtifactID(t, artifact.KindRun, "native-audio-run")
	if _, err := store.Commit(t.Context(), artifact.Batch{
		Key: "native/media/outputs",
		Artifacts: []artifact.Descriptor{
			{ID: imageRecipe}, {ID: audioRecipe}, {ID: imageRun}, {ID: audioRun},
		},
		Contents: []artifact.Content{
			{Descriptor: artifact.Descriptor{ID: imageID, Size: uint64(len(image)), MediaType: "image/png"}, Data: image},
			{Descriptor: artifact.Descriptor{ID: audioID, Size: uint64(len(audio)), MediaType: "audio/wav"}, Data: audio},
		},
	}); err != nil {
		t.Fatal(err)
	}
	workspace := &nativeMediaWorkspace{
		root:          root,
		fakeGenerator: &fakeGenerator{},
		capabilities: []WorkflowCapability{
			{
				Task: recipe.TaskImageGen, Recipe: imageRecipe, Outputs: []recipe.Output{{Name: "image", Data: recipe.DataImage}},
				Stages:   []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.image"}}},
				Controls: []workflowControl{{Name: "prompt", Type: workflowControlText, Required: true}},
			},
			{
				Task: recipe.TaskSpeech, Recipe: audioRecipe, Outputs: []recipe.Output{{Name: "audio", Data: recipe.DataAudio}},
				Stages:   []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.audio"}}},
				Controls: []workflowControl{{Name: "input", Type: workflowControlText, Required: true}},
			},
		},
		completion: map[recipe.Task]operation.Completion{
			recipe.TaskImageGen: {Run: imageRun, Outputs: []artifact.ID{imageID}},
			recipe.TaskSpeech:   {Run: audioRun, Outputs: []artifact.ID{audioID}},
		},
	}
	handler := testcheck.Must(New(Config{Repository: store, Workflows: workspace}, workspace))(t)
	t.Cleanup(func() {
		_ = handler.Close()
	})
	return handler, workspace, image, audio
}

func TestNativeImageProtocolUsesActiveRecipeSession(t *testing.T) {
	t.Parallel()
	handler, workspace, image, _ := nativeMediaProtocolFixture(t)
	recipeID := workspace.capabilities[0].Recipe
	response := serveTestRequest(handler, http.MethodPost, "/v1/images/generations",
		`{"model":"`+recipeID.String()+`","prompt":"test","response_format":"url"}`)
	requireStatus(t, response, http.StatusOK)
	var result nativeImageResponse
	testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
	if len(result.Data) != 1 {
		t.Fatalf("images=%+v", result.Data)
	}
	content := serveTestRequest(handler, http.MethodGet, result.Data[0].URL, "")
	if content.Code != http.StatusOK || !bytes.Equal(content.Body.Bytes(), image) {
		t.Fatalf("content status=%d body=%q", content.Code, content.Body.Bytes())
	}
	if len(workspace.executed) != 1 || workspace.executed[0] != recipe.TaskImageGen {
		t.Fatalf("executed=%v", workspace.executed)
	}
}

// TestNativeImageProtocolReturnsTheFinishedPicture holds the route to one picture where a run publishes the one its
// finishing began with before it, and what it was drawn from after it. Every text-to-image request was refused.
func TestNativeImageProtocolReturnsTheFinishedPicture(t *testing.T) {
	t.Parallel()
	handler, workspace, image, _ := nativeMediaProtocolFixture(t)
	finished := workspace.completion[recipe.TaskImageGen].Outputs[0]
	begun, drawnFrom := []byte("the picture before its finishing"), []byte(`{"prompt":"test","negative_prompt":""}`)
	ids := []artifact.ID{testutil.ArtifactBytesID(t, artifact.KindOutput, begun), finished, testutil.ArtifactBytesID(t, artifact.KindOutput, drawnFrom)}
	testcheck.Must(handler.repository.Commit(t.Context(), artifact.Batch{
		Key: "native/media/beside",
		Contents: []artifact.Content{
			{Descriptor: artifact.Descriptor{ID: ids[0], Size: uint64(len(begun)), MediaType: "image/png"}, Data: begun},
			{Descriptor: artifact.Descriptor{ID: ids[2], Size: uint64(len(drawnFrom)), MediaType: "application/json"}, Data: drawnFrom},
		},
	}))(t)
	workspace.completion[recipe.TaskImageGen] = operation.Completion{Run: workspace.completion[recipe.TaskImageGen].Run, Outputs: ids}
	response := serveTestRequest(handler, http.MethodPost, "/v1/images/generations", `{"model":"`+workspace.capabilities[0].Recipe.String()+`","prompt":"test"}`)
	requireStatus(t, response, http.StatusOK)
	var result nativeImageResponse
	testcheck.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
	if len(result.Data) != 1 {
		t.Fatalf("images=%+v", result.Data)
	}
	if got := serveTestRequest(handler, http.MethodGet, result.Data[0].URL, "").Body.Bytes(); !bytes.Equal(got, image) {
		t.Fatalf("the picture is %q", got)
	}
}

func TestNativeAudioProtocolUsesActiveRecipeSession(t *testing.T) {
	t.Parallel()
	handler, workspace, _, audio := nativeMediaProtocolFixture(t)
	recipeID := workspace.capabilities[1].Recipe
	workspace.capabilities[1].Controls = append(workspace.capabilities[1].Controls,
		workflowControl{Name: "voice", Type: workflowControlText},
		workflowControl{Name: "prepared_voice", Type: workflowControlArtifact},
		workflowControl{Name: "reference_audio", Type: workflowControlArtifact, Media: "audio"},
		workflowControl{Name: "reference_start_sample", Type: workflowControlInteger},
		workflowControl{Name: "reference_end_sample", Type: workflowControlInteger},
		workflowControl{Name: "voice_memory_bytes", Type: workflowControlInteger})
	recording := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "audio/wav", Schema: attachmentSchema}.OwnedContentBytes(audio))(t)
	testcheck.NoError(t, handler.publishAttachment(t.Context(), recording))
	voice := recording.Descriptor.ID
	// A stored voice in a named field is a source of the run it speaks.
	for index, selection := range []struct {
		fields  string
		sources []artifact.ID
	}{
		{fields: `"voice":"alba"`},
		{fields: `"prepared_voice":"` + voice.String() + `"`, sources: []artifact.ID{voice}},
		{fields: `"reference_audio":"` + voice.String() + `","reference_start_sample":1,"reference_end_sample":24000,"voice_memory_bytes":1048576`, sources: []artifact.ID{voice}},
	} {
		fields := selection.fields
		response := serveTestRequest(handler, http.MethodPost, "/v1/audio/speech", `{"model":"`+recipeID.String()+`","input":"test",`+fields+`}`)
		if response.Code != http.StatusOK || response.Header().Get("Content-Type") != "audio/wav" || !bytes.Equal(response.Body.Bytes(), audio) {
			t.Fatalf("status=%d type=%q body=%q", response.Code, response.Header().Get("Content-Type"), response.Body.Bytes())
		}
		if len(workspace.executed) != index+1 || workspace.executed[index] != recipe.TaskSpeech {
			t.Fatalf("executed=%v", workspace.executed)
		}
		var got, want map[string]any
		testcheck.NoError(t, json.Unmarshal(workspace.inputs[index], &got))
		testcheck.NoError(t, json.Unmarshal([]byte(`{"input":"test",`+fields+`}`), &want))
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("voice selection changed: %v != %v", got, want)
		}
		if !reflect.DeepEqual(workspace.sources, selection.sources) {
			t.Fatalf("%s: the run's sources are %v, want %v", fields, workspace.sources, selection.sources)
		}
	}
}

// abandonedPayloadBytes outgrows one io.Copy chunk, so a response whose client
// is gone stops with payload bytes still unread.
const abandonedPayloadBytes = 1 << 16

// abandonedResponse is a response whose client went away after the headers:
// every body write fails.
type abandonedResponse struct{ header http.Header }

func (response abandonedResponse) Header() http.Header { return response.header }

func (abandonedResponse) WriteHeader(int) {}

func (abandonedResponse) Write([]byte) (int, error) { return 0, errors.New("client went away") }

// TestAbortedContentResponsesReleaseTheirFiles: an artifact download and a
// speech response whose client goes away mid-payload release the blob file
// they stream from instead of holding it until the process ends; Windows
// refuses to remove a file a handle still holds open.
func TestAbortedContentResponsesReleaseTheirFiles(t *testing.T) {
	t.Parallel()
	handler, workspace, _, _ := nativeMediaProtocolFixture(t)
	image, audio := bytes.Repeat([]byte{1}, abandonedPayloadBytes), bytes.Repeat([]byte{2}, abandonedPayloadBytes)
	imageID := testutil.ArtifactBytesID(t, artifact.KindOutput, image)
	audioID := testutil.ArtifactBytesID(t, artifact.KindOutput, audio)
	if _, err := handler.repository.Commit(t.Context(), artifact.Batch{
		Key: "native/media/abandoned",
		Contents: []artifact.Content{
			{Descriptor: artifact.Descriptor{ID: imageID, Size: uint64(len(image)), MediaType: "image/png"}, Data: image},
			{Descriptor: artifact.Descriptor{ID: audioID, Size: uint64(len(audio)), MediaType: "audio/wav"}, Data: audio},
		},
	}); err != nil {
		t.Fatal(err)
	}
	speech := workspace.completion[recipe.TaskSpeech]
	workspace.completion[recipe.TaskSpeech] = operation.Completion{Run: speech.Run, Outputs: []artifact.ID{audioID}}
	for _, request := range []*http.Request{
		httptest.NewRequest(http.MethodGet, "/artifacts/content?id="+imageID.String(), nil),
		httptest.NewRequest(http.MethodPost, "/v1/audio/speech",
			strings.NewReader(`{"model":"`+workspace.capabilities[1].Recipe.String()+`","input":"test"}`)),
	} {
		handler.ServeHTTP(abandonedResponse{header: http.Header{}}, request)
	}
	removed := 0
	err := filepath.WalkDir(filepath.Join(workspace.root, "blobs"), func(path string, entry fs.DirEntry, err error) error {
		if err != nil || entry.IsDir() {
			return err
		}
		removed++
		return os.Remove(path)
	})
	if err != nil || removed < 2 {
		t.Fatalf("removed %d blobs after the aborted responses, want both: %v", removed, err)
	}
}

// TestMediaRequestResolvesItsCapabilityOnce: a native image request served
// the way cmd/server serves it, the store's generation workspace in a
// workspace set, lists the capabilities once and runs the capability as that
// listing resolved it. A listing resolves each capability and declares its
// controls once, so the declarations count the listings.
func TestMediaRequestResolvesItsCapabilityOnce(t *testing.T) {
	t.Parallel()
	_, store := overgodbtest.DataRoot(t)
	activatedImageModel(t, store)
	var listings, executions atomic.Int32
	catalog := map[recipe.Task]mediacapability.Capability{recipe.TaskImageGen: {
		Execute: func(context.Context, artifact.Repository, string, modelrecipe.CapabilityEvidenceSelection, string) (any, error) {
			executions.Add(1)
			return tinyPNG(t), nil
		},
	}}
	controls := func(entry recipe.ModuleID, directory string) ([]mediacapability.Control, string) {
		listings.Add(1)
		return mediacapability.Controls(entry, directory)
	}
	workspace := NewStoreGenerationWorkspace(store, BindGenerationCatalog(catalog, controls, mediacapability.OutputContent), 16)
	handler := testcheck.Must(New(Config{Repository: store, Workflows: WorkflowWorkspaceSet{workspace}}, &fakeGenerator{}))(t)
	t.Cleanup(func() { _ = handler.Close() })
	response := serveTestRequest(handler, http.MethodPost, "/v1/images/generations", `{"class":1,"seed":7}`)
	requireStatus(t, response, http.StatusOK)
	if listings.Load() != 1 || executions.Load() != 1 {
		t.Fatalf("one image request listed the capabilities %d times and executed %d times", listings.Load(), executions.Load())
	}
}

func TestBookStudioImageRequest(t *testing.T) {
	t.Parallel()
	h, ws, want, _ := nativeMediaProtocolFixture(t)
	c := &ws.capabilities[0]
	for _, name := range []string{"width", "height", "steps", "seed"} {
		c.Controls = append(c.Controls, workflowControl{Name: name, Type: workflowControlInteger})
	}
	c.Controls = append(c.Controls, workflowControl{Name: "guidance_scale", Type: workflowControlNumber, Role: "guidance"}, workflowControl{Name: "reference_1", Type: workflowControlArtifact, Media: "image"})
	pic := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "image/png", Schema: attachmentSchema}.OwnedContentBytes(tinyPNG(t).Data))(t)
	testcheck.NoError(t, h.publishAttachment(t.Context(), pic))
	id := pic.Descriptor.ID
	const route = "/v1/images/generations"
	body := `{"model":"` + c.Recipe.String() + `","prompt":"oak","size":"768x512","width":768,"height":512,"steps":24,"guidance":2.5,"seed":42,"response_format":"url","reference_images":[{"role":"identity_ref","label":"oak","path":"/client/oak.png","sha256":"` + id.DigestHex() + `"}]}`
	result := serveTestRequest(h, http.MethodPost, route, body)
	var resp nativeImageResponse
	if result.Code != 200 || json.Unmarshal(result.Body.Bytes(), &resp) != nil || len(resp.Data) != 1 || !bytes.Equal(serveTestRequest(h, http.MethodGet, resp.Data[0].URL, "").Body.Bytes(), want) {
		t.Fatalf("image response %d %s", result.Code, result.Body)
	}
	var got map[string]any
	testcheck.NoError(t, json.Unmarshal(ws.inputs[0], &got))
	if !reflect.DeepEqual(got, map[string]any{"prompt": "oak", "width": 768.0, "height": 512.0, "steps": 24.0, "seed": 42.0, "guidance_scale": 2.5, "reference_1": id.String()}) {
		t.Fatalf("workflow input %v", got)
	}
	// The numbered form names the same stored picture, which is a source of its run as the list form's is.
	numbered := strings.Replace(body, `"reference_images":[{"role":"identity_ref","label":"oak","path":"/client/oak.png","sha256":"`+id.DigestHex()+`"}]`, `"reference_1":"`+id.String()+`"`, 1)
	requireStatus(t, serveTestRequest(h, http.MethodPost, route, numbered), http.StatusOK)
	if !reflect.DeepEqual(ws.sources, []artifact.ID{id}) {
		t.Fatalf("the numbered form's run has sources %v", ws.sources)
	}
	unstored := strings.Repeat("0", 64)
	refused := []string{strings.Replace(numbered, id.DigestHex(), unstored, 1)}
	for old, replace := range map[string]string{"768x512": "512x768", id.DigestHex(): unstored, "identity_ref": "guide_audio", `"guidance":`: `"guidance_scale":1,"guidance":`} {
		refused = append(refused, strings.Replace(body, old, replace, 1))
	}
	for _, request := range refused {
		if bad := serveTestRequest(h, http.MethodPost, route, request); bad.Code != 400 {
			t.Fatalf("accepted %s (%d)", request, bad.Code)
		}
	}
	if len(ws.inputs) != 2 {
		t.Fatal("invalid request submitted work")
	}
}

func TestBookStudioShotRequest(t *testing.T) {
	t.Parallel()
	const route = "/v1/videos/generations"
	h, id := videoOutputFixture(t, "video/mp4", []byte("video"))
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	c := &ws.capabilities[0]
	root := t.TempDir()
	files, _ := latentvideo.FL2VAFiles(root)
	testcheck.NoError(t, os.WriteFile(files.Transformer, nil, 0600))
	catalog := BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent)
	c.Controls, c.Refusal = catalog.Controls(modelrecipe.ModuleLatentVideoPrepare, root)
	body := `{"model":"` + id.String() + `","engine":"minimax-h3-fl2va","mode":"t2v","prompt":"water","width":864,"height":480,"frames":56,"steps":4,"seed":42,"fps":24,"format":"mp4","silent_shot":true}`
	for _, pair := range [][2]string{{"24", "25"}, {"t2v", "continue"}, {"t2v", "i2v"}, {"minimax-h3-fl2va", "overgo-wan"}, {`"format":`, `"output_format":"webm","format":`}, {`"silent_shot"`, `"guide_audio"`}} {
		if got := serveTestRequest(h, http.MethodPost, route, strings.Replace(body, pair[0], pair[1], 1)); got.Code != 400 {
			t.Fatalf("accepted %q, status %d", pair[1], got.Code)
		}
	}
	send := func(req string) map[string]any {
		t.Helper()
		got := serveTestRequest(h, http.MethodPost, route, req)
		if got.Code != 200 {
			t.Fatalf("status %d %s", got.Code, got.Body)
		}
		var input map[string]any
		testcheck.NoError(t, json.Unmarshal(ws.inputs[len(ws.inputs)-1], &input))
		return input
	}
	if input := send(body); input["output_format"] != "mp4" || input["silent_shot"] != true || input["seed"] != 42.0 || input["steps"] != 4.0 {
		t.Fatal(input)
	}
	opening := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "image/png", Schema: attachmentSchema}.OwnedContentBytes(tinyPNG(t).Data))(t)
	testcheck.NoError(t, h.publishAttachment(t.Context(), opening))
	image := opening.Descriptor.ID
	edit := strings.Replace(body, `"t2v"`, `"i2v","start_image":"`+image.String()+`"`, 1)
	if input := send(edit); input["start_image"] != image.String() {
		t.Fatal(input)
	}
	wan := t.TempDir()
	writeWanDenoiser(t, wan)
	c.Controls, c.Refusal = catalog.Controls(modelrecipe.ModuleLatentVideoPrepare, wan)
	input := send(`{"engine":"overgo-wan","mode":"t2v","prompt":"waves","frames":49,"fps":16,"format":"mp4","silent_shot":true}`)
	var want map[string]any
	testcheck.NoError(t, json.Unmarshal(testcheck.Must(withDefaults(c.Controls, json.RawMessage(`{"prompt":"waves","frames":49,"format":"mp4"}`)))(t), &want))
	if len(ws.inputs) != 3 || !reflect.DeepEqual(input, want) {
		t.Fatalf("received %d operations, Wan input %v", len(ws.inputs), input)
	}
}

// The image builder uses the same project model for a still and its identity edit.
// Resolve both against the real catalog forms, including their fixed sampling.
func TestBookStudioMediaContractMapsToCapabilities(t *testing.T) {
	t.Parallel()
	h, ws, _, _ := nativeMediaProtocolFixture(t)
	catalog := BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent)
	for i, name := range []string{"flux1-krea-dev_fp8_scaled.safetensors", "flux1-dev-kontext_fp8_scaled.safetensors"} {
		root := t.TempDir()
		dir := filepath.Join(root, "diffusion_models")
		testcheck.NoError(t, os.Mkdir(dir, 0700))
		testcheck.NoError(t, os.WriteFile(filepath.Join(dir, name), nil, 0600))
		c := ws.capabilities[0]
		c.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, name)
		c.Controls, c.Refusal = catalog.Controls(modelrecipe.ModuleLatentImagePrepare, root)
		ws.capabilities[i] = c
	}
	pic := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: "image/png", Schema: attachmentSchema}.OwnedContentBytes(tinyPNG(t).Data))(t)
	testcheck.NoError(t, h.publishAttachment(t.Context(), pic))
	id := pic.Descriptor.ID
	const route = "/v1/images/generations"
	const common = `{"model":"flux-krea-dev","prompt":"Herbert","width":768,"height":1024,"size":"768x1024","seed":101,"response_format":"url",`
	still := common + `"steps":28,"guidance":3.5}`
	edit := common + `"steps":24,"guidance":2.5,"reference_images":[{"role":"identity_ref","path":"/client/face.png","sha256":"` + id.DigestHex() + `"}]}`
	for i, body := range []string{still, edit} {
		got := serveTestRequest(h, http.MethodPost, route, body)
		if got.Code != 200 {
			t.Fatalf("image %d: %d %s", i, got.Code, got.Body)
		}
		var input map[string]any
		testcheck.NoError(t, json.Unmarshal(ws.inputs[i], &input))
		if input["steps"] != []float64{28, 24}[i] || input["guidance_scale"] != []float64{3.5, 2.5}[i] || input["seed"] != 101.0 || i == 1 && input["reference_1"] != id.String() {
			t.Fatal(input)
		}
	}
	for _, bad := range []string{strings.Replace(edit, "2.5", "3.5", 1), strings.Replace(still, "28", "24", 1), strings.Replace(still, "101", "-1", 1), strings.Replace(edit, "url", "b64_json", 1), strings.Replace(edit, "flux-krea-dev", ws.capabilities[0].Recipe.String(), 1)} {
		if got := serveTestRequest(h, http.MethodPost, route, bad); got.Code != 400 {
			t.Fatalf("image %s: %d %s", bad, got.Code, got.Body)
		}
	}
	if len(ws.inputs) != 2 || !reflect.DeepEqual(ws.sources, []artifact.ID{id}) {
		t.Fatalf("got %d requests and sources %v", len(ws.inputs), ws.sources)
	}
	t.Run("shots", testBookStudioShots)
}

func testBookStudioShots(t *testing.T) {
	h, _ := videoOutputFixture(t, "video/mp4", []byte("take"))
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	c := &ws.capabilities[0]
	root := t.TempDir()
	files, adapter := latentvideo.FL2VAFiles(root)
	testcheck.NoError(t, os.WriteFile(files.Transformer, nil, 0600))
	catalog := BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent)
	c.Controls, c.Refusal = catalog.Controls(modelrecipe.ModuleLatentVideoPrepare, root)
	upload := func(kind string, data []byte) artifact.ID {
		t.Helper()
		content := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: kind, Schema: attachmentSchema}.OwnedContentBytes(data))(t)
		testcheck.NoError(t, h.publishAttachment(t.Context(), content))
		return content.Descriptor.ID
	}
	pic := upload("image/png", tinyPNG(t).Data)
	room := upload("image/png", syntheticSolidPNG(t, 4, 4, color.RGBA{R: 255, A: 255}))
	prop := upload("image/png", syntheticSolidPNG(t, 4, 4, color.RGBA{G: 255, A: 255}))
	audio := upload("audio/wav", tinyPCM16WAV())
	clip := upload("video/mp4", []byte("earlier take"))
	tail := upload("application/json", []byte(`{"shot_id":"sh00"}`))
	latent := upload("application/octet-stream", []byte("earlier latent"))
	testcheck.Must(h.repository.Commit(t.Context(), artifact.Batch{Key: "shot/inputs", Aliases: []artifact.AliasBinding{
		{Name: "video/sh00_tail.json", Target: tail}, {Name: "video/sh00.safetensors", Target: latent},
	}}))(t)
	ref := func(role string, id artifact.ID) string {
		return `{"role":"` + role + `","label":"card","path":"/client/local","sha256":"` + id.DigestHex() + `"}`
	}
	common := `{"model":"minimax-h3-fl2va","engine":"minimax-h3-fl2va","prompt":"Parlour","width":1344,"height":768,"fps":24,"seed":102,"format":"mp4",`
	const route = "/v1/videos/generations"
	send := func(body string, status int) map[string]any {
		t.Helper()
		before := len(ws.inputs)
		got := serveTestRequest(h, http.MethodPost, route, common+body+"}")
		if got.Code != status || status != 200 && before != len(ws.inputs) {
			t.Fatalf("%s: got %d %s", body, got.Code, got.Body)
		}
		if status != 200 {
			return nil
		}
		var input map[string]any
		testcheck.NoError(t, json.Unmarshal(ws.inputs[before], &input))
		return input
	}
	handoff := `"mode":"continue","frames":56,"steps":4,"silent_shot":true,"guide_video":` + ref("guide_video", pic) + `,"guide_overlap_frames":1,"loras":[{"id":"` + filepath.Base(adapter) + `","strength":1}]`
	if input := send(handoff, 200); input["start_image"] != pic.String() || input["turbo_adapter"] != filepath.Base(adapter) || input["silent_shot"] != true || !reflect.DeepEqual(ws.sources, []artifact.ID{pic}) {
		t.Fatal(input, ws.sources)
	}
	for old, replacement := range map[string]string{
		`"steps":4`: `"steps":8`, `"guide_overlap_frames":1`: `"guide_overlap_frames":22`,
		`"strength":1`: `"strength":0.5`, filepath.Base(adapter): "pika-h3-flex", pic.DigestHex(): audio.DigestHex(),
		`"role":"guide_video"`: `"role":"identity_ref"`, `"frames":56`: `"frames":56,"use_speed_lora":true`,
	} {
		send(strings.Replace(handoff, old, replacement, 1), 400)
	}
	continuation := `"mode":"continue","frames":56,"guide_overlap_frames":22,"tail_state":"video/sh00_tail.json","guide_video":` + ref("guide_video", pic) +
		`,"guide_audio":` + ref("guide_audio", audio) + `,"reference_images":[` + ref("character", pic) + "," + ref("location", room) + "," + ref("prop", prop) +
		`],"loras":[{"id":"camera-motion","strength":0.8}],"refine_width":1344,"refine_height":768,"refine_steps":4,"refine_denoise":0.5`
	source := `"source_video":` + ref("guide_video", clip)
	patch := `"mode":"range_patch","frames":56,"range_patch":{` + source + `,"source_latent":"video/sh00.safetensors","in_frame":17,"out_frame":39,"exit_mode":"keep_ending","fix_frame":` + ref("fix_frame", pic) + "}"
	face := `"mode":"face_refine","frames":0,"face_refine":{` + source + `,"character_name":"Herbert","face_image":` + ref("identity_ref", pic) + `,"strength":0.4,"use_plus":true}`
	sounds := `"mode":"t2v","frames":56,"reference_audios":[` + ref("reference_audio", audio) + "]"
	portrait := `"reference_images":[` + ref("character", pic) + "]"
	driven := `"mode":"t2v",` + portrait + `,"driving_audio":` + ref("driving_audio", audio)
	// The installed endpoint recipe must refuse every unsupported operation.
	for _, body := range []string{continuation, patch, face, sounds, driven} {
		send(body, 400)
	}
	// Exercise the same host route when a workspace explicitly offers these
	// slots. No additional controls are published for the installed model.
	slot := func(name, kind string) workflowControl {
		return workflowControl{Name: name, Type: workflowControlArtifact, Media: kind}
	}
	c.Controls = append(c.Controls, slot("guide_video", "image"), slot("guide_audio", "audio"), slot("tail_state", ""),
		slot("reference_1", "image"), slot("reference_2", "image"), slot("reference_3", "image"),
		workflowControl{Name: "refine_denoise", Type: workflowControlNumber},
		workflowControl{Name: "adapters", Type: workflowControlList, Item: &workflowControl{Type: workflowControlObject, Fields: []workflowControl{
			{Name: "name", Type: workflowControlText, Choices: []string{"camera-motion"}}, {Name: "strength", Type: workflowControlNumber},
		}}},
		workflowControl{Name: "range_patch", Type: workflowControlObject, Fields: []workflowControl{
			slot("source_video", "video"), slot("fix_frame", "image"), slot("source_latent", ""),
			{Name: "in_frame", Type: workflowControlInteger}, {Name: "out_frame", Type: workflowControlInteger}, {Name: "exit_mode", Type: workflowControlText},
		}},
		workflowControl{Name: "face_refine", Type: workflowControlObject, Fields: []workflowControl{
			slot("source_video", "video"), slot("face_image", "image"), {Name: "character_name", Type: workflowControlText},
			{Name: "strength", Type: workflowControlNumber}, {Name: "use_plus", Type: workflowControlBoolean},
		}})
	for _, name := range []string{"guide_overlap_frames", "refine_width", "refine_height", "refine_steps"} {
		c.Controls = append(c.Controls, workflowControl{Name: name, Type: workflowControlInteger})
	}
	input := send(continuation, 200)
	if input["reference_1"] != pic.String() || input["reference_2"] != room.String() || input["reference_3"] != prop.String() ||
		input["guide_audio"] != audio.String() || input["guide_video"] != pic.String() || input["tail_state"] != tail.String() ||
		input["guide_overlap_frames"] != 22.0 || input["refine_denoise"] != 0.5 ||
		!reflect.DeepEqual(input["adapters"], []any{map[string]any{"name": "camera-motion", "strength": 0.8}}) {
		t.Fatal(input)
	}
	if got := send(patch, 200)["range_patch"]; !reflect.DeepEqual(got, map[string]any{"source_video": clip.String(), "source_latent": latent.String(), "in_frame": 17.0, "out_frame": 39.0, "exit_mode": "keep_ending", "fix_frame": pic.String()}) {
		t.Fatal(got)
	}
	if got := send(face, 200)["face_refine"]; !reflect.DeepEqual(got, map[string]any{"source_video": clip.String(), "character_name": "Herbert", "face_image": pic.String(), "strength": 0.4, "use_plus": true}) {
		t.Fatal(got)
	}
	for _, bad := range []string{
		continuation + `,"silent_shot":true`,
		strings.Replace(continuation, "camera-motion", "face-swap", 1),
		strings.Replace(continuation, "sh00_tail", "missing", 1),
		strings.Replace(patch, "keep_ending", "bad", 1),
		strings.Replace(patch, `"out_frame":39`, `"out_frame":40`, 1),
		strings.Replace(face, "face_refine", "range_patch", 1),
		strings.Replace(face, "0.4", "1.1", 1),
		strings.Replace(face, clip.DigestHex(), pic.DigestHex(), 1),
	} {
		send(bad, 400)
	}

	// The two-pass reference shot's own recipe: a list of sounds fills its numbered slots as the pictures fill
	// theirs, its passes take only the steps they were measured at, and a silent shot takes no reference sound
	// under either spelling.
	shot := t.TempDir()
	testcheck.NoError(t, os.Mkdir(filepath.Join(shot, "diffusion_models"), 0700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(shot, "diffusion_models", "PRISM_DMAD_PDMD_int8.safetensors"), nil, 0600))
	c.Controls, c.Refusal = catalog.Controls(modelrecipe.ModuleLatentVideoPrepare, shot)
	common = strings.NewReplacer("fl2va", "ref2va", "1344", "960", "768", "544").Replace(common)
	sounds = `"mode":"t2v","frames":22,"steps":5,"refine_steps":3,"refine_denoise":0.45,"reference_images":[` + ref("character", pic) + "," + ref("prop", prop) + `],"reference_audios":[` + ref("reference_audio", audio) + "]"
	if input := send(sounds, 200); input["reference_1"] != pic.String() || input["reference_2"] != prop.String() || input["reference_audio_1"] != audio.String() {
		t.Fatal(input)
	}
	slotted := `"mode":"t2v","frames":22,"reference_audio_1":"` + audio.String() + `"`
	if input := send(`"mode":"t2v","frames":22,"silent_shot":true`, 200); input["silent_shot"] != true || send(slotted, 200)["reference_audio_1"] != audio.String() {
		t.Fatal(input)
	}
	location := `"mode":"t2v","frames":22,"platos_key":true,"location_reference":"` + clip.String() + `"`
	if input := send(location, 200); input["location_reference"] != clip.String() || input["reference_video"] != nil {
		t.Fatal(input)
	}
	send(strings.Replace(location, clip.String(), pic.String(), 1), 400)
	motion := `"mode":"t2v","frames":22,"reference_video":` + ref("reference_video", clip) + `,"reference_video_audio":` + ref("reference_video_audio", audio)
	stored := `"mode":"t2v","frames":22,"reference_video":"` + clip.String() + `","reference_video_audio":"` + audio.String() + `"`
	for _, request := range []string{motion, stored} {
		got := send(request, 200)
		if got["reference_video"] != clip.String() || got["reference_video_audio"] != audio.String() || got["reference_audio_1"] != nil {
			t.Fatal(got)
		}
		send(strings.Replace(request, clip.DigestHex(), pic.DigestHex(), 1), 400)
		send(strings.Replace(request, audio.DigestHex(), clip.DigestHex(), 1), 400)
	}
	send(strings.Replace(motion, `"role":"reference_video"`, `"role":"guide_video"`, 1), 400)
	// One attachment drives the shot. Its duration replaces the frame control, and its ID and the portrait's
	// must reach the run under both the native and the catalog spellings.
	ids := `"mode":"t2v","reference_1":"` + pic.String() + `","driving_audio":"` + audio.String() + `"`
	preset := nativeControl(c.Controls, "preset")
	if preset.Default != "final" || !reflect.DeepEqual(preset.Choices, []string{"final", "draft"}) || preset.Help == "" {
		t.Fatalf("missing final and draft controls: %+v", preset)
	}
	for _, choice := range preset.Choices {
		if input := send(driven+`,"preset":"`+choice+`"`, 200); input["preset"] != choice || input["driving_audio"] != audio.String() {
			t.Fatal(input)
		}
	}
	for _, body := range []string{driven, ids} {
		input := send(body, 200)
		if input["reference_1"] != pic.String() || input["driving_audio"] != audio.String() || input["frames"] != nil ||
			input["reference_audio_1"] != nil || !reflect.DeepEqual(ws.sources, []artifact.ID{pic, audio}) {
			t.Fatal(input, ws.sources)
		}
	}
	// A final, speech-driven take can save its tail for a continuation.
	// Give the route the same outputs as the renderer, including drift.
	saved := testcheck.Must(h3TailContract.OwnedContentBytes([]byte("reader tail")))(t)
	drift := testcheck.Must(artifact.JSONContent(h3DriftContract, [2][24]float32{}))(t)
	testcheck.Must(h.repository.Commit(t.Context(), artifact.Batch{Key: "reader/continuation", Contents: []artifact.Content{saved, drift}}))(t)
	done := ws.completion[recipe.TaskVideoGen]
	done.Outputs = append(done.Outputs, saved.Descriptor.ID, drift.Descriptor.ID)
	ws.completion[recipe.TaskVideoGen] = done
	if input := send(driven+`,"save_tail":true`, 200); input["save_tail"] != true || input["driving_audio"] != audio.String() {
		t.Fatal(input)
	}
	next := strings.Replace(driven, `"t2v"`, `"continue","continuation_latent_id":"`+saved.Descriptor.ID.String()+`","overlap_frames":22,"drift_stats":`+string(drift.Data), 1)
	if input := send(next, 200); input["overlap_frames"] != 22.0 || input["continuation_latent_id"] != saved.Descriptor.ID.String() || input["driving_audio"] != audio.String() {
		t.Fatal(input)
	}
	for _, bad := range []string{
		driven + `,"preset":"fast"`, sounds + `,"preset":"draft","save_tail":true`,
		strings.Replace(driven, portrait+",", "", 1),
		strings.Replace(driven, ref("driving_audio", audio), "["+ref("driving_audio", audio)+"]", 1),
		strings.Replace(driven, `"role":"driving_audio"`, `"role":"reference_audio"`, 1),
		strings.Replace(driven, audio.DigestHex(), pic.DigestHex(), 1),
		strings.Replace(ids, pic.String(), audio.String(), 1),
		strings.Replace(ids, audio.String(), pic.String(), 1),
		driven + `,"reference_2":"` + prop.String() + `"`,
		driven + `,"reference_audios":[` + ref("reference_audio", audio) + "]",
		driven + `,"silent_shot":true`, driven + `,"preset":"draft","save_tail":true`, driven + `,"frames":56`, driven + `,"frames":0`,
		strings.Replace(driven, `"t2v"`, `"continue","continuation_latent_id":"`+latent.String()+`","overlap_frames":22`, 1),
		sounds + `,"silent_shot":true`, slotted + `,"silent_shot":true`,
		strings.Replace(sounds, `"steps":5`, `"steps":6`, 1),
		strings.Replace(sounds, `"refine_steps":3`, `"refine_steps":4`, 1),
		strings.Replace(sounds, "0.45", "0.5", 1),
		strings.Replace(sounds, `"role":"reference_audio"`, `"role":"guide_audio"`, 1),
		strings.Replace(sounds, audio.DigestHex(), pic.DigestHex(), 1),
	} {
		send(bad, 400)
	}
}
