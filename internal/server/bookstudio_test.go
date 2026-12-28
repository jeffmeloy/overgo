package server

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"testing/synctest"

	"overgo/internal/agenttool"
	"overgo/internal/apimanifest"
	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/capabilityruntime"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/overgodb"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/speechsynth"
	"overgo/internal/strictjson"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

func TestStudioFinishesShareAdmission(t *testing.T) {
	// Serial: Studio evicts idle sessions process-wide. Evicting another test’s session here would bind its notification channel to this synctest bubble.
	synctest.Test(t, func(t *testing.T) {
		h := &Handler{}
		h.sessions = testcheck.Must(capabilityruntime.NewResidentModelSessionDirector("inference", "compiled", 2, servedModel{}))(t)
		h.config.OvergoDBPath = "store"
		entered, resume := make(chan struct{}), make(chan struct{})
		stopped := errors.New("stopped still")
		h.config.FinishStill = func(context.Context, image.Image, media.StillEnhancement) ([]byte, error) {
			close(entered)
			<-resume
			return nil, stopped
		}
		calls := 0
		h.config.FinishClip = func(context.Context, media.ClipEnhancement, int) (media.Encoding, func([]byte) ([]byte, media.Encoding, error), error) {
			return media.Encoding{}, func(data []byte) ([]byte, media.Encoding, error) {
				calls++
				return data, media.Encoding{}, nil
			}, nil
		}
		studio := newStudio(h, &overgodb.Store{})
		done := make(chan error, 1)
		go func() {
			_, err := studio.FinishStill(t.Context(), nil, media.StillEnhancement{Method: "rtx"})
			done <- err
		}()
		<-entered
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		_, render, err := studio.FinishClip(ctx, media.ClipEnhancement{VideoSR: 2}, 24)
		testcheck.NoError(t, err)
		waited := make(chan error, 1)
		go func() { _, _, err := render(nil); waited <- err }()
		synctest.Wait()
		cancel()
		err = <-waited
		close(resume)
		if !errors.Is(<-done, stopped) || !errors.Is(err, context.Canceled) || calls != 0 {
			t.Fatalf("clip ran alongside still or lost cancellation: %d calls, %v", calls, err)
		}
		_, render, err = studio.FinishClip(t.Context(), media.ClipEnhancement{Upscale: 2}, 24)
		testcheck.NoError(t, err)
		_, _, err = render(nil)
		testcheck.NoError(t, err)
		if calls != 1 || h.sessions.Available() != 2 {
			t.Fatal("failed or cancelled finish stranded a slot")
		}
	})
}

// ferry is a film of two shots, each a second long: a line that is spoken on screen before one that the same voice tells
// afterwards, which is recorded after the voice's own recording, and a boy who stands up.
const ferry = `{"title":"Crossing","titles":true,"models":{"write":"","draw":"%s","speak":"%s"},"script":{"title":"","look":{"medium":"ink drawing"},
"characters":[{"id":"ines","name":"Ines","look":"a woman of 34","outfits":[{"name":"coat","garments":["green coat"],"look":"a woman in a green coat"}]},{"id":"tomas","name":"Tomas","look":"a boy of 12"}],
"voices":[{"id":"ines","name":"Ines","of":"ines","sample":"I have crossed this river before."}],
"places":[{"id":"jetty","name":"the jetty","look":"a jetty in fog","outdoors":true}],"chapters":["The bell"],
"scenes":[{"id":"sc1","chapter":1,"place":"jetty","shots":[
{"id":"a","opens":"cut","seconds":1,"cast":[{"who":"ines","outfit":"coat"}],"action":"Ines waits.","camera":"still camera","light":"pale fog","sound":"water","beats":[{"who":"ines","does":"lifts her head","line":"Nobody is coming back."},{"voice":"ines","line":"I was wrong."}],
 "places":[{"who":"ines","place":"beside the post"}],"opening":{"size":"medium","side":"front","subject":"ines"},"closing":{"size":"medium","side":"front","subject":"ines"},"closes":"Ines looks at the river"},
{"id":"b","opens":"cut","seconds":1,"cast":[{"who":"tomas"}],"action":"Tomas waits.","camera":"still camera","light":"pale fog","sound":"water","beats":[{"who":"tomas","does":"stands up"}],
 "places":[{"who":"tomas","place":"on the bench"}],"opening":{"size":"wide","side":"front","subject":"tomas"},"closing":{"size":"wide","side":"front","subject":"tomas"},"closes":"Tomas stands"}]}]}}`

// studioFixture is a server that keeps films, and the request that starts one with its models. A line is recorded and a
// shot is drawn through the controls of the speech model's and H3's own recipes. What the speech model refuses fails the
// test, and a shot is a clip of FFmpeg's with the frames that were asked for. Another recipe that draws videos is listed
// before H3's.
func studioFixture(t *testing.T) (*Handler, string) {
	t.Helper()
	fixture, workspace, _, audio := nativeMediaProtocolFixture(t)
	store := fixture.config.Repository
	filming, run := testutil.ArtifactID(t, artifact.KindRecipe, "studio-filming"), testutil.ArtifactID(t, artifact.KindRun, "studio-run")
	other := testutil.ArtifactID(t, artifact.KindRecipe, "studio-other")
	testcheck.Must(store.Commit(t.Context(), artifact.Batch{Key: "studio/filming", Artifacts: []artifact.Descriptor{{ID: filming}, {ID: other}, {ID: run}}}))(t)
	model := t.TempDir()
	testcheck.NoError(t, os.Mkdir(filepath.Join(model, "diffusion_models"), 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(model, "diffusion_models", "PRISM_DMAD_PDMD_int8.safetensors"), nil, 0o600))
	controls := func(module recipe.ModuleID, folder string) []workflowControl {
		declared, refusal := BindGenerationCatalog(mediacapability.Catalog(), mediacapability.Controls, mediacapability.OutputContent).Controls(module, folder)
		if refusal != "" {
			t.Fatal(refusal)
		}
		return declared
	}
	for _, name := range []string{"width", "height", "seed"} {
		workspace.capabilities[0].Controls = append(workspace.capabilities[0].Controls, workflowControl{Name: name, Type: workflowControlInteger})
	}
	workspace.capabilities[1].Controls = controls(modelrecipe.ModuleSpeechTokenize, "")
	draws := WorkflowCapability{
		Task: recipe.TaskVideoGen, Recipe: other, Outputs: []recipe.Output{{Name: "clip", Data: recipe.DataVideo}},
		Stages:   []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.video"}}},
		Controls: []workflowControl{{Name: "prompt", Type: workflowControlText, Required: true}, {Name: "frames", Type: workflowControlInteger}},
	}
	workspace.capabilities = append(workspace.capabilities, draws)
	draws.Recipe, draws.Controls = filming, controls(modelrecipe.ModuleLatentVideoPrepare, model)
	workspace.capabilities = append(workspace.capabilities, draws)
	keep := func(data []byte, mediaType string) operation.Completion {
		id := testutil.ArtifactBytesID(t, artifact.KindOutput, data)
		testcheck.Must(artifact.Publish(t.Context(), store, artifact.Batch{Key: "studio/" + id.String(), Contents: []artifact.Content{
			{Descriptor: artifact.Descriptor{ID: id, Size: uint64(len(data)), MediaType: mediaType}, Data: data},
		}}))(t)
		return operation.Completion{Run: run, Outputs: []artifact.ID{id}}
	}
	workspace.answer = func(capability WorkflowCapability, input json.RawMessage) (operation.Completion, bool) {
		var asked struct {
			Frames int    `json:"frames"`
			Seed   int64  `json:"seed"`
			Preset string `json:"preset"`
		}
		testcheck.NoError(t, json.Unmarshal(input, &asked))
		switch capability.Task {
		case recipe.TaskImageGen:
			return keep(tinyPNG(t).Data, "image/png"), true
		case recipe.TaskSpeech:
			var line speechsynth.SynthesisRequest
			testcheck.NoError(t, strictjson.DecodeBytes(input, &line))
			if line.Voice == "" && !line.ReferenceAudio.Valid() {
				line.Voice = "the model's default voice" // which its executor names
			}
			testcheck.NoError(t, speechsynth.ValidateSynthesisRequest(line))
			return keep(audio, "audio/wav"), true
		}
		// Draft and final use the same seed, but produce distinct frames.
		colour := "gray"
		if asked.Preset == "draft" {
			colour = "silver"
		}
		file := filepath.Join(t.TempDir(), "clip.mp4")
		said, err := processcontrol.CombinedOutput(t.Context(), processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Args: []string{
			"-f", "lavfi", "-i", "color=c=" + colour + ":s=224x128:r=24,noise=alls=12:allf=t:all_seed=" + fmt.Sprint(asked.Seed%1000), "-f", "lavfi", "-i", "sine=f=500:r=48000",
			// End the test sources independently. A video frame limit must
			// never stop the audio encoder before the last fade samples.
			"-vf", fmt.Sprintf("trim=end_frame=%d", asked.Frames), "-af", fmt.Sprintf("atrim=end_sample=%d", asked.Frames*48000/24), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", file,
		}})
		if err != nil {
			t.Errorf("%v: %s", err, said)
		}
		return keep(testcheck.Must(os.ReadFile(file))(t), "video/mp4"), true
	}
	handler := testcheck.Must(New(Config{Repository: store, OvergoDBPath: workspace.root, Workflows: workspace}, workspace))(t)
	t.Cleanup(func() { testcheck.NoError(t, handler.Close()) })
	return handler, fmt.Sprintf(ferry, workspace.capabilities[0].Recipe, workspace.capabilities[1].Recipe)
}

// studioRun follows the film's run to its end, and gives what it left.
func studioRun(t *testing.T, handler *Handler) string {
	t.Helper()
	run := bookstudio.Progress{Running: true}
	for run.Running {
		answer := serveTestRequest(handler, http.MethodGet, fmt.Sprintf("/bookstudio/progress?film=crossing&after=%d", run.Lines), "")
		requireStatus(t, answer, http.StatusOK)
		testcheck.NoError(t, json.Unmarshal(answer.Body.Bytes(), &run))
	}
	return run.Left
}

// TestBookStudioIntegratedSlices makes a film through the server's own routes, each of which asks the models that the
// server runs: a script becomes pictures, a voice, two takes and a film with its subtitles and its export. Two callers
// who change the same shot, a page of another site, and an agent through the MCP client that Overgo's agents have.
func TestBookStudioIntegratedSlices(t *testing.T) {
	t.Parallel()
	handler, create := studioFixture(t)
	post := func(path, body string) *httptest.ResponseRecorder {
		return serveTestRequest(handler, http.MethodPost, "/bookstudio/"+path, body)
	}
	read := func(path string, into any) {
		t.Helper()
		answer := serveTestRequest(handler, http.MethodGet, "/bookstudio/"+path, "")
		requireStatus(t, answer, http.StatusOK)
		testcheck.NoError(t, json.Unmarshal(answer.Body.Bytes(), into))
	}
	requireStatus(t, post("create", create), http.StatusOK)
	requireStatus(t, post("make", `{"film":"crossing"}`), http.StatusOK)
	left := studioRun(t, handler)
	var film bookstudio.State
	read("film?film=crossing", &film)
	if left != "" || film.Cut == nil || len(film.Takes["a"]) != 1 || !film.Shown["b"].Clip.Valid() || len(film.Needs) != 0 {
		t.Fatalf("the run left %q, and the film is %+v, needing %v", left, film.Cut, film.Needs)
	}

	given := func(part string) []byte {
		t.Helper()
		answer := serveTestRequest(handler, http.MethodGet, "/bookstudio/file?film=crossing&part="+part, "")
		requireStatus(t, answer, http.StatusOK)
		return answer.Body.Bytes()
	}
	if !bytes.Contains(given("film")[:16], []byte("ftyp")) || !strings.Contains(string(given("subtitles")), "Nobody is coming back.") {
		t.Error("the film or its subtitles are not what was put together")
	}
	export := given("export")
	if files := testcheck.Must(zip.NewReader(bytes.NewReader(export), int64(len(export))))(t).File; len(files) != 5 {
		t.Errorf("the export has %d files, want two clips, a recorded line, a timeline and subtitles", len(files))
	}

	// Two callers read a shot and change it: the second learns that it is no longer what was read.
	const change = `{"film":"crossing","at":["script","scenes","sc1","shots","a","action"],"was":"Ines waits.","to":"%s"}`
	requireStatus(t, post("edit", fmt.Sprintf(change, "Ines listens.")), http.StatusOK)
	requireStatus(t, post("edit", fmt.Sprintf(change, "Ines sleeps.")), http.StatusConflict)
	var action string
	read("film?film=crossing&at=script&at=scenes&at=sc1&at=shots&at=a&at=action", &action)
	if action != "Ines listens." {
		t.Errorf("after two changes the shot says %q", action)
	}

	foreign := httptest.NewRequest(http.MethodPost, "/bookstudio/undo", strings.NewReader(`{"film":"crossing"}`))
	foreign.Header.Set("Content-Type", "application/json")
	foreign.Header.Set("Origin", "https://elsewhere.example")
	refused := httptest.NewRecorder()
	handler.ServeHTTP(refused, foreign)
	requireStatus(t, refused, http.StatusForbidden)
	for path, want := range map[string]int{
		"film?film=crossing&colour=red": http.StatusUnprocessableEntity, "film?film=sea": http.StatusUnprocessableEntity,
		"make?film=crossing": http.StatusMethodNotAllowed, "file?film=crossing&part=poster": http.StatusUnprocessableEntity,
	} {
		requireStatus(t, serveTestRequest(handler, http.MethodGet, "/bookstudio/"+path, ""), want)
	}

	routes := map[string]string{}
	for _, route := range apimanifest.Routes() {
		routes[route.Path] = route.Method
	}
	for _, operation := range bookstudio.Operations() {
		want := http.MethodPost
		if operation.Reads {
			want = http.MethodGet
		}
		if method := routes["/bookstudio/"+operation.Name]; method != want {
			t.Errorf("%s is served by %q, want %s", operation.Name, method, want)
		}
	}

	server := httptest.NewServer(handler)
	defer server.Close()
	tool := testcheck.Must(agenttool.NewManual(agenttool.Manual{
		Name: "bookstudio.undo", Description: "Takes back a film's last change.", Effect: agenttool.EffectMutation,
		Arguments: []agenttool.Field{{Name: "film", Kind: agenttool.FieldString, Required: true}},
		Transport: agenttool.Transport{Kind: agenttool.TransportMCPHTTP, URL: server.URL + "/bookstudio/mcp", Target: "undo", Protocol: "2025-06-18"},
	}))(t)
	testcheck.Must(agenttool.NewOperatorExecutor().Invoke(t.Context(), tool, json.RawMessage(`{"film":"crossing"}`)))(t)
	read("film?film=crossing&at=script&at=scenes&at=sc1&at=shots&at=a&at=action", &action)
	if action != "Ines waits." {
		t.Errorf("after an agent took the change back the shot says %q", action)
	}

	// Without a store there are no films, and a request that fails outright fails no more than itself.
	without := testcheck.Must(New(Config{}, &fakeGenerator{}))(t)
	defer without.Close()
	requireStatus(t, serveTestRequest(without, http.MethodGet, "/bookstudio/films", ""), http.StatusServiceUnavailable)
	if _, err := (ownRequests{}).RoundTrip(httptest.NewRequest(http.MethodGet, "/health", nil)); err == nil {
		t.Error("a request that failed outright was answered")
	}
}
func shotAttachment(t *testing.T, h *Handler, kind string, data []byte) artifact.ID {
	t.Helper()
	content := testcheck.Must(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: kind, Schema: attachmentSchema}.OwnedContentBytes(data))(t)
	testcheck.NoError(t, h.publishAttachment(t.Context(), content))
	return content.Descriptor.ID
}

// Serve the same saved portrait, speech and take through the real BookStudio client.
func avatarStudioFixture(t *testing.T, png, wav, clip []byte) (*Handler, string, artifact.ID) {
	t.Helper()
	h, create := studioFixture(t)
	workspace := h.config.Workflows.(*nativeMediaWorkspace)
	keep := func(task recipe.Task, kind string, data []byte) {
		id := testutil.ArtifactBytesID(t, artifact.KindOutput, data)
		testcheck.Must(artifact.Publish(t.Context(), h.config.Repository, artifact.Batch{Key: "studio/avatar/" + id.String(), Contents: []artifact.Content{
			{Descriptor: artifact.Descriptor{ID: id, Size: uint64(len(data)), MediaType: kind}, Data: data},
		}}))(t)
		workspace.completion[task] = operation.Completion{Run: testutil.ArtifactID(t, artifact.KindRun, "studio-run"), Outputs: []artifact.ID{id}}
	}
	keep(recipe.TaskImageGen, media.PNGMediaType, png)
	keep(recipe.TaskSpeech, media.WAVMediaType, wav)
	keep(recipe.TaskVideoGen, media.MP4MediaType, clip)
	workspace.answer = nil
	return h, create, workspace.completion[recipe.TaskVideoGen].Outputs[0]
}

// testBookStudioAvatarRoundTrip reopens a standalone take driven by the approved
// line. As in a movie, only the sound in the clip is heard for an on-screen beat.
func testBookStudioAvatarRoundTrip(t *testing.T, png, wav, clip []byte) {
	t.Helper()
	h, create, output := avatarStudioFixture(t, png, wav, clip)
	portrait := shotAttachment(t, h, media.PNGMediaType, png)
	line := shotAttachment(t, h, media.WAVMediaType, wav)
	workspace := h.config.Workflows.(*nativeMediaWorkspace)
	post := func(path, body string) {
		t.Helper()
		requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/"+path, body), http.StatusOK)
	}
	create = strings.Replace(create, `"id":"a"`, `"id":"a","drive_speech":true`, 1)
	create = strings.Replace(create, `,{"voice":"ines","line":"I was wrong."}`, "", 1)
	post("create", create)
	post("edit", fmt.Sprintf(`{"film":"crossing","at":["made"],"was":null,"to":{"picture/ines/coat":{"file":"%s"},"performance/a":{"file":"%s"}}}`, portrait, line))
	for range 2 {
		post("make", `{"film":"crossing","shot":"a","until":"shots"}`)
		if left := studioRun(t, h); left != "" {
			t.Fatal(left)
		}
		film := testcheck.Must(h.studio.State(t.Context(), "crossing"))(t)
		if takes := film.Takes["a"]; len(takes) != 1 || takes[0].Frames != 55 || film.Shown["a"].Clip != output || len(takes[0].Says) != 1 {
			t.Fatalf("reopened take: %+v", takes)
		}
	}
	if len(workspace.inputs) != 1 || workspace.executed[0] != recipe.TaskVideoGen {
		t.Fatalf("expected just the video request, got %v", workspace.executed)
	}
	var fields map[string]json.RawMessage
	testcheck.NoError(t, json.Unmarshal(workspace.inputs[0], &fields))
	for key, want := range map[string]artifact.ID{"reference_1": portrait, "driving_audio": line} {
		var got artifact.ID
		testcheck.NoError(t, json.Unmarshal(fields[key], &got))
		if got != want {
			t.Fatalf("%s = %v, want %v", key, got, want)
		}
	}
	if fields["reference_audio_1"] != nil || fields["frames"] != nil {
		t.Fatalf("voice or duration overrode the performance: %s", workspace.inputs[0])
	}
}
