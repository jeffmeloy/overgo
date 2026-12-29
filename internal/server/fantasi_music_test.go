package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

func submitMusic(t *testing.T, h *Handler, path, body string) artifact.ID {
	t.Helper()
	var response struct{ ID artifact.ID }
	testcheck.NoError(t, json.Unmarshal(fantasiCalls(t, h)("POST", path, body, testBearerToken, 200), &response))
	if !response.ID.Valid() {
		t.Fatal("missing job id")
	}
	return response.ID
}

func songResult(t *testing.T, h *Handler, base string, id artifact.ID) []byte {
	t.Helper()
	status := testcheck.Must(h.operations.Wait(t.Context(), id))(t)
	if status.State != operation.StateCompleted || status.Run == nil {
		t.Fatalf("song job %+v", status)
	}
	call := fantasiCalls(t, h)
	path := base + "job?id=" + id.String()
	if b := call("GET", path, "", testBearerToken, 200); !bytes.Contains(b, []byte(`"status":"done"`)) {
		t.Fatalf("status %s", b)
	}
	return call("GET", path+"&result=1", "", testBearerToken, 200)
}

// Follow Generator::followSong, including its first-line boundary parsing.
func fantasiMP3(t *testing.T, body []byte) []byte {
	t.Helper()
	line, rest, ok := bytes.Cut(body, []byte("\r\n"))
	headers, rest, part := bytes.Cut(rest, []byte("\r\n\r\n"))
	mp3, _, end := bytes.Cut(rest, append([]byte("\r\n"), line...))
	if !ok || !part || !end || !bytes.HasPrefix(line, []byte("--")) || string(headers) != "Content-Type: audio/mpeg" || len(mp3) == 0 {
		t.Fatal("unreadable song part")
	}
	return mp3
}

func TestFantasiMusicGateway(t *testing.T) {
	t.Parallel()
	h, native, _, _ := nativeMediaProtocolFixture(t)
	workspace := &fantasiWorkspace{nativeMediaWorkspace: native, sampling: make(chan struct{})}
	h.config.Workflows = workspace
	c := &workspace.capabilities[1]
	c.Task = recipe.TaskAudioGeneration
	c.Stages[0].Node.Module = modelrecipe.ModuleACEStepPlan
	controls, reason := mediacapability.Controls(modelrecipe.ModuleACEStepPlan, "")
	if reason != "" {
		t.Fatal(reason)
	}
	c.Controls = media.Resolved(controls)
	call := fantasiCalls(t, h)
	const listing = "/local-ai/models.json"
	const direct = `{"caption":"morning light","duration":1}`
	const vocal = `{"caption":"morning light","duration":1,"lyrics":"Blue dawn","vocal_language":"en"}`
	base := "/local-ai/" + c.Recipe.DigestHex() + "/"
	call("POST", "/lm", vocal, testBearerToken, 401)
	h.config.APIKey = testAPIKey
	c.Verification = modelrecipe.StateNotVerified
	call("POST", "/lm", vocal, testBearerToken, 404)
	c.Verification = modelrecipe.StateVerified
	var models struct {
		Models []struct {
			Kind, Recipe, Unit string
			Vocals             bool
		}
	}
	testcheck.NoError(t, json.Unmarshal(call("GET", listing, "", testBearerToken, 200), &models))
	if len(models.Models) != 1 || models.Models[0].Kind != "music" || models.Models[0].Unit != "active" || !models.Models[0].Vocals || models.Models[0].Recipe != c.Recipe.DigestHex() {
		t.Fatalf("music listing %+v", models)
	}
	for _, path := range []string{"lm", "synth", "job?id=x&cancel=1"} {
		call("POST", base+path, direct, "Bearer bad", 401)
	}
	call("GET", base+"job?id=x", "", "", 401)
	for _, body := range []string{`{"caption":"x","duration":181}`, `{"duration":30}`, `{"caption":"x","duration":1,"audio_codes":"1"}`, `{"caption":"x","duration":1,"duration":2}`} {
		call("POST", base+"lm", body, testBearerToken, 400)
		call("POST", base+"synth", body, testBearerToken, 400)
	}
	call("POST", base+"synth", vocal, testBearerToken, 400)
	call("POST", base+"job?id=x", "", testBearerToken, 400)
	call("GET", base+"job?id=x&cancel=1", "", testBearerToken, 400)
	if len(workspace.executed) > 0 {
		t.Fatal("invalid submission ran")
	}

	plan := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindOutput, MediaType: artifact.JSONMediaType, Schema: "overgo.music-plan.v1"},
		map[string]any{"caption": "morning light", "duration": 1, "lyrics": "Blue dawn", "vocal_language": "en", "bpm": 120, "keyscale": "C major", "timesignature": 4, "seed": 8, "audio_codes": "1,2,3,4,5"}))(t)
	wav := testcheck.Must(media.EncodePlanarWAVPCM16(make([]float32, 96000), 48000, 2))(t)
	audio := testcheck.Must(media.WAVContract.OwnedContentBytes(wav))(t)
	_, err := h.repository.Commit(t.Context(), artifact.Batch{Key: "fantasi/song", Contents: []artifact.Content{plan, audio}})
	testcheck.NoError(t, err)
	reply := func(out artifact.Content) {
		workspace.completion[c.Task] = operation.Completion{Run: workspace.completion[recipe.TaskSpeech].Run, Outputs: []artifact.ID{out.Descriptor.ID}}
	}
	reply(plan)
	id := submitMusic(t, h, base+"lm", vocal)
	var songs []json.RawMessage
	testcheck.NoError(t, json.Unmarshal(songResult(t, h, base, id), &songs))
	if len(songs) != 1 || !bytes.Contains(songs[0], []byte("1,2,3,4,5")) {
		t.Fatalf("unexpected plans %s", songs)
	}
	call("GET", "/job?id="+id.String(), "", testBearerToken, 404)
	call("GET", base+"sdcpp/v1/jobs/"+id.String(), "", testBearerToken, 404)
	call("POST", "/synth", string(songs[0]), testBearerToken, 400)
	call("POST", base+"synth", strings.Replace(string(songs[0]), "1,2,3", "9,2,3", 1), testBearerToken, 400)
	reply(audio)
	render := submitMusic(t, h, base+"synth", string(songs[0]))
	mp3 := fantasiMP3(t, songResult(t, h, base, render))
	if len(mp3) < 1000 || !slices.Equal(workspace.sources, []artifact.ID{plan.Descriptor.ID}) || len(workspace.inputs) != 2 || !bytes.Contains(workspace.inputs[1], []byte("1,2,3,4,5")) {
		t.Fatalf("render %s %v", workspace.inputs, workspace.sources)
	}
	songResult(t, h, "/", submitMusic(t, h, "/synth", direct))
	if !bytes.Contains(workspace.inputs[2], []byte(`"instrumental":true`)) {
		t.Fatal(string(workspace.inputs[2]))
	}
	reply(plan)
	songResult(t, h, base, submitMusic(t, h, base+"lm", strings.Replace(vocal, "Blue dawn", "[Instrumental]", 1)))
	if !bytes.Contains(workspace.inputs[3], []byte(`"instrumental":true`)) || bytes.Contains(workspace.inputs[3], []byte("vocal_language")) {
		t.Fatal(string(workspace.inputs[3]))
	}

	for _, state := range []string{"failed", "cancelled"} {
		caption := map[string]string{"failed": "fail me", "cancelled": "cancel me"}[state]
		job := submitMusic(t, h, base+"synth", strings.Replace(direct, "morning light", caption, 1))
		path := base + "job?id=" + job.String()
		if state == "cancelled" {
			<-workspace.sampling
			call("POST", "/job?id="+job.String()+"&cancel=1", "", testBearerToken, 404)
			if b := call("GET", path, "", testBearerToken, 200); !bytes.Contains(b, []byte("pending")) {
				t.Fatal(string(b))
			}
			call(http.MethodPost, path+"&cancel=1", "", testBearerToken, 200)
		}
		testcheck.Must(h.operations.Wait(t.Context(), job))(t)
		if b := call("GET", path, "", testBearerToken, 200); !bytes.Contains(b, []byte(state)) {
			t.Fatalf("%s, want %s", b, state)
		}
	}
}
