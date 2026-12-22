package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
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
	_ context.Context,
	_ WorkflowKind,
	capability WorkflowCapability,
	input json.RawMessage,
	reporter operation.Reporter,
) (operation.Completion, error) {
	workspace.mu.Lock()
	workspace.executed = append(workspace.executed, capability.Task)
	workspace.inputs = append(workspace.inputs, bytes.Clone(input))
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
	if response.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", response.Code, response.Body.String())
	}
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
	voice := testutil.ArtifactID(t, artifact.KindFile, "voice-input")
	for index, fields := range []string{
		`"voice":"alba"`,
		`"prepared_voice":"` + voice.String() + `"`,
		`"reference_audio":"` + voice.String() + `","reference_start_sample":1,"reference_end_sample":24000,"voice_memory_bytes":1048576`,
	} {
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
	if response.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", response.Code, response.Body.String())
	}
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
	for old, replace := range map[string]string{"768x512": "512x768", id.DigestHex(): strings.Repeat("0", 64), "identity_ref": "guide_audio", `"guidance":`: `"guidance_scale":1,"guidance":`} {
		if bad := serveTestRequest(h, http.MethodPost, route, strings.Replace(body, old, replace, 1)); bad.Code != 400 {
			t.Fatalf("accepted %q (%d)", replace, bad.Code)
		}
	}
	if len(ws.inputs) != 1 {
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
	image := testutil.ArtifactID(t, artifact.KindFile, "opening")
	edit := strings.Replace(body, `"t2v"`, `"i2v","start_image":"`+image.String()+`"`, 1)
	if input := send(edit); input["start_image"] != image.String() {
		t.Fatal(input)
	}
	c.Controls = []workflowControl{{Name: "prompt", Type: workflowControlText}, {Name: "frames", Type: workflowControlInteger, Bounds: &workflowControlBounds{Rate: 16}}, {Name: "guide_scale", Role: "guidance", Type: workflowControlNumber}, {Name: "format", Role: "format", Type: workflowControlText}}
	input := send(`{"engine":"overgo-wan","mode":"t2v","prompt":"waves","frames":49,"fps":16,"format":"mp4","silent_shot":true}`)
	if len(ws.inputs) != 3 || input["frames"] != 49.0 || input["format"] != "mp4" || len(input) != 3 {
		t.Fatalf("received %d operations, Wan input %v", len(ws.inputs), input)
	}
}
