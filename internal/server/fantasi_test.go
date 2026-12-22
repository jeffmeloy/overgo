package server

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image/color"
	"image/png"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/latentimage"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/processmeasure"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

type fantasiWorkspace struct {
	*nativeMediaWorkspace
	sampling chan struct{}
	preview  func(int, []byte)
	reporter operation.Reporter
	sources  []artifact.ID
}

func (w *fantasiWorkspace) ExecuteWorkflow(ctx context.Context, kind WorkflowKind, capability WorkflowCapability, input json.RawMessage, reporter operation.Reporter) (operation.Completion, error) {
	if bytes.Contains(input, []byte("cancel me")) {
		w.preview, w.reporter = processmeasure.Preview(ctx), reporter
		close(w.sampling)
		<-ctx.Done()
		return w.completion[capability.Task], ctx.Err()
	}
	if bytes.Contains(input, []byte("fail me")) {
		return w.completion[capability.Task], errors.New("sampling failed")
	}
	w.sources = workflowSources(ctx)
	return w.nativeMediaWorkspace.ExecuteWorkflow(ctx, kind, capability, input, reporter)
}

func fantasiCalls(t *testing.T, h *Handler) func(method, path, body, auth string, status int) []byte {
	return func(method, path, body, auth string, status int) []byte {
		t.Helper()
		req := httptest.NewRequest(method, path, strings.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", auth)
		response := httptest.NewRecorder()
		h.ServeHTTP(response, req)
		if response.Code != status {
			t.Fatalf("%s %s returned %d, want %d: %s", method, path, response.Code, status, response.Body)
		}
		return response.Body.Bytes()
	}
}

func TestFantasiProjectedPreviewsAndVideo(t *testing.T) {
	t.Parallel()
	t.Run("image", testFantasiSDCppCompatibility)
	t.Run("video", testFantasiVideoGeneration)
}

// Replay Fantasi d68ae03's paired request and read the fields its poller and history use.
func testFantasiSDCppCompatibility(t *testing.T) {
	h, native, _, _ := nativeMediaProtocolFixture(t)
	workspace := &fantasiWorkspace{nativeMediaWorkspace: native, sampling: make(chan struct{})}
	h.config.Workflows = workspace
	capability := &workspace.capabilities[0]
	capability.Name = "Drawing"
	capability.Verification = modelrecipe.StateVerified
	capability.Controls = append(capability.Controls,
		workflowControl{Name: "steps", Type: workflowControlInteger, Bounds: &workflowControlBounds{Default: 4}},
		workflowControl{Name: "width", Type: workflowControlInteger},
		workflowControl{Name: "height", Type: workflowControlInteger},
		workflowControl{Name: "seed", Type: workflowControlInteger},
		workflowControl{Name: "denoise", Type: workflowControlNumber})
	for _, name := range []string{"reference_1", "reference_2", "reference_3", "reference_4", "image"} {
		capability.Controls = append(capability.Controls, workflowControl{Name: name, Type: workflowControlArtifact, Media: "image"})
	}
	other := *capability
	other.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "other")
	other.Verification = modelrecipe.StateNotVerified
	workspace.capabilities = append(workspace.capabilities, other)
	picture := testcheck.Must(latentimage.PNGContent(tinyPNG(t)))(t)
	_, err := h.repository.Commit(t.Context(), artifact.Batch{Key: "fantasi/picture", Contents: []artifact.Content{picture}})
	testcheck.NoError(t, err)
	completion := workspace.completion[recipe.TaskImageGen]
	completion.Outputs = []artifact.ID{picture.Descriptor.ID, workspace.completion[recipe.TaskSpeech].Outputs[0]}
	workspace.completion[recipe.TaskImageGen] = completion
	call := fantasiCalls(t, h)
	const listing = "/local-ai/models.json"
	call("GET", listing, "", testBearerToken, 401)
	h.config.APIKey = testAPIKey
	call("GET", listing, "", "", 401)
	var models struct {
		Schema int
		Models []struct {
			Recipe, Kind, Unit, Name string
			Edit                     bool
		}
	}
	testcheck.NoError(t, json.Unmarshal(call("GET", listing, "", testBearerToken, 200), &models))
	if models.Schema != 1 || len(models.Models) != 1 || models.Models[0].Recipe != capability.Recipe.DigestHex() || models.Models[0].Kind != "image" || models.Models[0].Unit != "active" || !models.Models[0].Edit {
		t.Fatalf("listing %+v", models)
	}
	base := "/local-ai/" + models.Models[0].Recipe + "/sdcpp/v1/"
	otherBase := "/local-ai/" + other.Recipe.DigestHex() + "/sdcpp/v1/"
	call("GET", "/sdcpp/v1/models/status", "", testBearerToken, 200)
	call("GET", otherBase+"models/status", "", testBearerToken, 404)
	workspace.capabilities[2].Verification = modelrecipe.StateVerified
	call("GET", "/sdcpp/v1/models/status", "", testBearerToken, 404)
	call("GET", otherBase+"models/status", "", testBearerToken, 200)
	call("GET", base+"capabilities", "", "Bearer wrong", 401)
	call("GET", base+"img_gen", "", testBearerToken, 405)
	if result := call("GET", base+"models/status", "", testBearerToken, 200); !bytes.Contains(result, []byte(`"state":"ready"`)) {
		t.Fatalf("status %s", result)
	}
	if result := call("GET", base+"capabilities", "", testBearerToken, 200); !bytes.Contains(result, []byte(`"img_gen":{"sample_params":{"sample_steps":4}}`)) || !bytes.Contains(result, []byte(`"loras":[]`)) || !bytes.Contains(result, []byte(`"preview":true`)) {
		t.Fatalf("capabilities %s", result)
	}
	const probe = `{"batch_count":1,"embed_image_metadata":true,"height":1024,"output_format":"png","preview":"proj","preview_interval":1,"prompt":"A red cup on the table.","sample_params":{"sample_steps":4},"seed":42,"width":1024}`
	submit := func(body string) (artifact.ID, string) {
		t.Helper()
		var job struct {
			ID      artifact.ID
			PollURL string `json:"poll_url"`
		}
		testcheck.NoError(t, json.Unmarshal(call("POST", base+"img_gen", body, testBearerToken, 202), &job))
		if !job.ID.Valid() || job.PollURL != base+"jobs/"+job.ID.String() {
			t.Fatalf("submitted %+v", job)
		}
		return job.ID, job.PollURL
	}
	await := func(id artifact.ID) operation.Status {
		t.Helper()
		return testcheck.Must(h.operations.Wait(t.Context(), id))(t)
	}
	id, path := submit(probe)
	if done := await(id); done.State != operation.StateCompleted || done.Recipe != capability.Recipe || done.Run == nil || *done.Run != completion.Run {
		t.Fatalf("operation %+v", done)
	}
	if len(workspace.inputs) != 1 || string(workspace.inputs[0]) != `{"height":1024,"prompt":"A red cup on the table.","seed":42,"steps":4,"width":1024}` {
		t.Fatalf("inputs %s", workspace.inputs)
	}
	call("GET", path, "", "", 401)
	call("GET", strings.Replace(path, base, otherBase, 1), "", testBearerToken, 404)
	call("GET", strings.Replace(path, base, "/sdcpp/v1/", 1), "", testBearerToken, 404)
	var done struct {
		Status   string
		Preview  any
		Progress struct {
			Stage, Detail, Unit string
			Completed, Total    int
		}
		Result struct {
			Format string `json:"output_format"`
			Images []struct {
				Index *int
				PNG   []byte `json:"b64_json"`
			}
		}
	}
	testcheck.NoError(t, json.Unmarshal(call("GET", path, "", testBearerToken, 200), &done))
	if done.Status != "completed" || done.Preview != nil || done.Result.Format != "png" || len(done.Result.Images) != 1 ||
		done.Result.Images[0].Index == nil || *done.Result.Images[0].Index != 0 {
		t.Fatalf("result %+v", done)
	}
	if p := done.Progress; p.Stage != "encoding" || p.Detail != "image" || p.Unit != "images" || p.Completed != 1 || p.Total != 1 {
		t.Fatalf("image encoding progress %+v", p)
	}
	data := done.Result.Images[0].PNG
	_, err = png.Decode(bytes.NewReader(data))
	testcheck.NoError(t, err)
	if index := bytes.Index(data, []byte("parameters\x00")); index < 0 || index >= bytes.Index(data, []byte("IDAT")) || !bytes.Contains(data, []byte("A red cup on the table.\nSteps: 4, Seed: 42, Size: 1024x1024")) {
		t.Fatalf("history %q", data)
	}
	call("POST", base+"vid_gen", `{"output_format":"webm","vae_tiling_params":{"enabled":true},"lora":[]}`, testBearerToken, 501)
	for _, bad := range []string{
		strings.Replace(probe, "proj", "tae", 1), strings.Replace(probe, "png", "webp", 1),
		strings.Replace(probe, "A red cup", "<lora:unlisted:1>", 1), strings.Replace(probe, `"batch_count":1`, `"batch_count":2`, 1),
	} {
		call("POST", base+"img_gen", bad, testBearerToken, 400)
	}
	for _, add := range []string{
		`"model":"other"`, `"init_image":"https://other/a.png","strength":0.7`, `"ref_images":["/unavailable/a"]`,
		`"ref_images":["a","b","c","d","e"]`, `"strength":0.7`, `"lora":[{"path":"/unavailable/file"}]`,
		fmt.Sprintf(`"ref_images":[%q]`, base64.StdEncoding.EncodeToString(picture.Data[:len(picture.Data)-12])),
	} {
		call("POST", base+"img_gen", probe[:len(probe)-1]+","+add+"}", testBearerToken, 400)
	}
	if len(h.operations.List()) != 1 {
		t.Fatal("a refused request submitted work")
	}
	encoded := base64.StdEncoding.EncodeToString(picture.Data)
	second := syntheticSolidPNG(t, 2, 2, color.RGBA{G: 255, A: 255})
	id, _ = submit(probe[:len(probe)-1] + fmt.Sprintf(`,"ref_images":[%[1]q,%[2]q,%[1]q,%[2]q]}`, encoded, base64.StdEncoding.EncodeToString(second)))
	await(id)
	pngID := testutil.ArtifactBytesID(t, artifact.KindFile, picture.Data)
	secondID := testutil.ArtifactBytesID(t, artifact.KindFile, second)
	if len(workspace.sources) != 2 || workspace.sources[0] != pngID || workspace.sources[1] != secondID {
		t.Fatalf("sources %v", workspace.sources)
	}
	for i, source := range []artifact.ID{pngID, secondID, pngID, secondID} {
		if !bytes.Contains(workspace.inputs[1], []byte(fmt.Sprintf(`"reference_%d":%q`, i+1, source.String()))) {
			t.Fatalf("references %s", workspace.inputs[1])
		}
	}
	initProbe := probe[:len(probe)-1] + fmt.Sprintf(`,"init_image":%q,"strength":0.7}`, encoded)
	id, _ = submit(initProbe)
	await(id)
	if !bytes.Contains(workspace.inputs[2], []byte(`"denoise":0.7`)) || !bytes.Contains(workspace.inputs[2], []byte(`"image":"`+pngID.String()+`"`)) {
		t.Fatalf("init %s", workspace.inputs[2])
	}
	id, path = submit(strings.Replace(probe, "A red cup on the table.", "fail me", 1))
	await(id)
	if failed := call("GET", path, "", testBearerToken, 200); !bytes.Contains(failed, []byte(`"status":"failed"`)) || !bytes.Contains(failed, []byte("sampling failed")) {
		t.Fatalf("failure %s", failed)
	}
	// At strength 0.7 the init schedule keeps four of five requested steps.
	id, path = submit(strings.NewReplacer("A red cup on the table.", "cancel me", `"sample_steps":4`, `"sample_steps":5`).Replace(initProbe))
	<-workspace.sampling
	call("POST", path+"/cancel", "{}", "", 401)
	call("POST", strings.Replace(path, base, otherBase, 1)+"/cancel", "{}", testBearerToken, 404)
	if workspace.preview == nil {
		t.Fatal("proj request did not install a preview observer")
	}
	// The sampler publishes its projection before reporting the corresponding step.
	// Fantasi can poll between them, skip steps, or poll again after the sampler exits.
	total := uint64(4)
	for i, frame := range [][]byte{picture.Data, picture.Data, second} {
		step := i + 1
		workspace.preview(step, frame)
		if step == 3 && bytes.Contains(call("GET", path, "", testBearerToken, 200), []byte(`"preview"`)) {
			t.Fatal("projection preceded its sampling progress")
		}
		workspace.reporter.Progress(uint64(step), &total)
		if step == 2 {
			continue
		}
		var running struct {
			Preview struct {
				Pass, Step int
				Total      int    `json:"total_steps"`
				PNG        []byte `json:"b64_json"`
			}
			Status   string
			Progress struct {
				Stage, Unit            string
				Pass, Completed, Total int
			}
		}
		testcheck.NoError(t, json.Unmarshal(call("GET", path, "", testBearerToken, 200), &running))
		if p := running.Preview; p.Pass != 1 || p.Step != step || p.Total != 4 || !bytes.Equal(p.PNG, frame) {
			t.Fatalf("missing latest projection %+v", running)
		}
		if p := running.Progress; running.Status != "generating" || p.Stage != "sampling" || p.Unit != "steps" || p.Pass != 1 || p.Completed != step || p.Total != 4 {
			t.Fatalf("progress %+v", running)
		}
	}
	workspace.reporter.Progress(total, &total)
	workspace.preview(0, nil)
	if raw := call("GET", path, "", testBearerToken, 200); bytes.Contains(raw, []byte(`"preview"`)) || !bytes.Contains(raw, []byte(`"completed":4`)) {
		t.Fatalf("after sampling %s", raw)
	}
	if raw := call("POST", path+"/cancel", "{}", testBearerToken, 200); !bytes.Contains(raw, []byte(`"cancel_requested":true`)) {
		t.Fatalf("cancel request %s", raw)
	}
	if await(id).State != operation.StateCancelled {
		t.Fatal("operation was not cancelled")
	}
	cancelled := call("GET", path, "", testBearerToken, 200)
	if !bytes.Equal(cancelled, call("POST", path+"/cancel", "{}", testBearerToken, 200)) ||
		!bytes.Contains(cancelled, []byte(`"status":"cancelled"`)) || !bytes.Contains(cancelled, []byte(`"cancel_requested":true`)) ||
		bytes.Contains(cancelled, []byte(`"preview"`)) || bytes.Contains(cancelled, []byte(`"result"`)) {
		t.Fatalf("cancel %s", cancelled)
	}

	// The ordinary generation workspace binds the request and output to a durable run.
	f := newMOSSGenerationFixture(t, nil)
	_, activate, err := f.handler.config.LibraryIntake.Validate(t.Context(), f.store, f.root, "")
	testcheck.NoError(t, err)
	testcheck.Must(activate(t.Context(), &recordingReporter{}))(t)
	h = f.handler
	call = fantasiCalls(t, h)
	h.config.APIKey = testAPIKey
	base = "/sdcpp/v1/"
	call("POST", base+"img_gen", probe[:len(probe)-1]+fmt.Sprintf(`,"ref_images":[%q]}`, encoded), testBearerToken, 400)
	id, path = submit(strings.Replace(probe, `"seed":42`, `"seed":-1`, 1))
	operationStatus := await(id)
	if operationStatus.State != operation.StateCompleted || operationStatus.Run == nil || len(h.operations.List()) != 1 {
		t.Fatalf("stored operation %+v", operationStatus)
	}
	run := testcheck.Must(runrecord.RequireRun(t.Context(), f.store, *operationStatus.Run))(t)
	if !run.Request.Valid() || len(run.Outputs) == 0 || len(f.requests()) != 1 || f.requests()[0].Seed < 0 {
		t.Fatalf("run %+v, requests %+v", run, f.requests())
	}
	testcheck.NoError(t, json.Unmarshal(call("GET", path, "", testBearerToken, 200), &done))
	if !bytes.Contains(done.Result.Images[0].PNG, []byte(fmt.Sprintf("Seed: %d,", f.requests()[0].Seed))) {
		t.Fatal("history lost the resolved seed")
	}
}

// Replay Generator::makeVideo at d68ae03. The host
// output is 124 blue frames encoded with FFmpeg's libvpx-vp9 at 864x480, 24 fps.
func testFantasiVideoGeneration(t *testing.T) {
	const adapter = "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
	clip := testcheck.Must(os.ReadFile("testdata/fantasi.webm"))(t)
	h, id := videoOutputFixture(t, media.WebMMediaType, clip)
	workspace := &fantasiWorkspace{nativeMediaWorkspace: h.config.Workflows.(*nativeMediaWorkspace), sampling: make(chan struct{})}
	h.config.Workflows, h.config.APIKey = workspace, testAPIKey
	model := &workspace.capabilities[0]
	model.Verification = modelrecipe.StateVerified
	call := fantasiCalls(t, h)
	base := "/local-ai/" + id.DigestHex() + "/sdcpp/v1/"
	call("GET", base+"models/status", "", testBearerToken, 404)
	root := t.TempDir()
	files, _ := latentvideo.FL2VAFiles(root)
	testcheck.NoError(t, os.WriteFile(files.Transformer, nil, 0600))
	catalog := BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent)
	model.Controls, model.Refusal = catalog.Controls(modelrecipe.ModuleLatentVideoPrepare, root)
	var listing struct {
		Models []struct{ Recipe, Kind, Unit string }
	}
	testcheck.NoError(t, json.Unmarshal(call("GET", "/local-ai/models.json", "", testBearerToken, 200), &listing))
	if len(listing.Models) != 1 || listing.Models[0].Recipe != id.DigestHex() || listing.Models[0].Kind != "video" || listing.Models[0].Unit != "active" {
		t.Fatalf("listing %+v", listing)
	}
	var caps struct{ Loras []struct{ Path string } }
	testcheck.NoError(t, json.Unmarshal(call("GET", base+"capabilities", "", testBearerToken, 200), &caps))
	if len(caps.Loras) != 1 || caps.Loras[0].Path != adapter {
		t.Fatalf("adapters %+v", caps)
	}
	lora := fmt.Sprintf(`{"path":%q,"multiplier":1.0}`, caps.Loras[0].Path)
	probe := `{"prompt":"snow falls","width":864,"height":480,"video_frames":120,"fps":24,"seed":-1,"output_format":"webm","vae_tiling_params":{"enabled":true},"lora":[` + lora + `]}`
	call("POST", base+"vid_gen", probe, "", 401)
	call("POST", base+"img_gen", probe, testBearerToken, 501)
	for _, change := range [][2]string{
		{adapter, "../" + adapter}, {adapter, "other.safetensors"}, {`"multiplier":1.0`, `"multiplier":0.5`},
		{lora, ""}, {lora, lora + "," + lora}, {"120", "1441"},
		{"snow falls", "<lora:other:1>"}, {"webm", "mp4"}, {"480", "481"}, {"120", "0"}, {"24", "25"},
		{"true", "false"}, {`"seed":-1`, `"init_image":"/local.png"`}, {`"seed":-1`, `"end_image":"https://host/key.png"`},
	} {
		call("POST", base+"vid_gen", strings.Replace(probe, change[0], change[1], 1), testBearerToken, 400)
	}
	if len(h.operations.List()) != 0 {
		t.Fatal("a refused request submitted work")
	}
	submit := func(body string) (artifact.ID, string) {
		t.Helper()
		var job struct {
			ID      artifact.ID
			Kind    string
			PollURL string `json:"poll_url"`
		}
		testcheck.NoError(t, json.Unmarshal(call("POST", base+"vid_gen", body, testBearerToken, 202), &job))
		if job.Kind != "vid_gen" || job.PollURL != base+"jobs/"+job.ID.String() {
			t.Fatalf("submitted %+v", job)
		}
		return job.ID, job.PollURL
	}
	first, last := tinyPNG(t).Data, syntheticSolidPNG(t, 2, 2, color.RGBA{G: 255, A: 255})
	job, path := submit(probe[:len(probe)-1] + fmt.Sprintf(`,"init_image":%q,"end_image":%q}`, base64.StdEncoding.EncodeToString(first), base64.StdEncoding.EncodeToString(last)))
	if done := testcheck.Must(h.operations.Wait(t.Context(), job))(t); done.State != operation.StateCompleted || done.Recipe != id {
		t.Fatalf("operation %+v", done)
	}
	sources := []artifact.ID{testutil.ArtifactBytesID(t, artifact.KindFile, first), testutil.ArtifactBytesID(t, artifact.KindFile, last)}
	var input struct{ Seed int64 }
	testcheck.NoError(t, json.Unmarshal(workspace.inputs[0], &input))
	want := fmt.Sprintf(`{"end_image":%q,"frames":124,"height":480,"output_format":"webm","prompt":"snow falls","seed":%d,"start_image":%q,"steps":4,"turbo_adapter":%q,"width":864}`, sources[1], input.Seed, sources[0], adapter)
	if input.Seed < 0 || !slices.Equal(workspace.sources, sources) || string(workspace.inputs[0]) != want {
		t.Fatalf("sources %v, input %s", workspace.sources, workspace.inputs[0])
	}
	call("GET", path, "", "", 401)
	var done struct {
		Kind, Status string
		Progress     struct {
			Stage, Detail          string
			Unit, Completed, Total any
		}
		Result struct {
			Format string `json:"output_format"`
			MIME   string `json:"mime_type"`
			Frames int    `json:"frame_count"`
			FPS    int
			Clip   []byte `json:"b64_json"`
		}
	}
	testcheck.NoError(t, json.Unmarshal(call("GET", path, "", testBearerToken, 200), &done))
	if done.Kind != "vid_gen" || done.Status != "completed" || !bytes.Equal(done.Result.Clip, clip) {
		t.Fatalf("video poll %s %s, %d bytes", done.Kind, done.Status, len(done.Result.Clip))
	}
	if v := done.Result; v.Format != "webm" || v.MIME != "video/webm" || v.Frames != 124 || v.FPS != 24 {
		t.Fatalf("video metadata %q %q, %d frames at %d fps", v.Format, v.MIME, v.Frames, v.FPS)
	}
	if p := done.Progress; p.Stage != "encoding" || p.Detail != "video" || p.Unit != nil || p.Completed != nil || p.Total != nil {
		t.Fatalf("video encoding progress %+v", p)
	}
	for _, frames := range [][2]int{{1, 5}, {22, 22}, {48, 56}, {360, 362}} {
		job, path = submit(strings.Replace(probe, "120", fmt.Sprint(frames[0]), 1))
		testcheck.Must(h.operations.Wait(t.Context(), job))(t)
		got := workspace.inputs[len(workspace.inputs)-1]
		if len(workspace.sources) != 0 || !bytes.Contains(got, []byte(fmt.Sprintf(`"frames":%d,`, frames[1]))) {
			t.Fatalf("%d frames became %s", frames[0], got)
		}
	}
	// The fixture still holds 124 frames. Never return it for the longer job.
	call("GET", path, "", testBearerToken, 500)
	job, path = submit(strings.Replace(probe, "snow falls", "cancel me", 1))
	<-workspace.sampling
	total := uint64(4)
	workspace.reporter.Progress(2, &total)
	if raw := call("GET", path, "", testBearerToken, 200); workspace.preview != nil || !bytes.Contains(raw, []byte(`"completed":2`)) || !bytes.Contains(raw, []byte(`"total":4`)) {
		t.Fatalf("video sampling %s", raw)
	}
	call("POST", path+"/cancel", "{}", testBearerToken, 200)
	if testcheck.Must(h.operations.Wait(t.Context(), job))(t).State != operation.StateCancelled {
		t.Fatal("video job was not cancelled")
	}
}
