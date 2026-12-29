package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"testing"

	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

func TestMusicGenerationCapabilityAndRoute(t *testing.T) {
	t.Parallel()
	h, w, _, audio := nativeMediaProtocolFixture(t)
	const task = recipe.TaskAudioGeneration
	const path = "/v1/audio/generations"
	cap := mediacapability.Catalog()[task]
	if cap.Execute == nil || cap.Resolve == nil || cap.ValidationInput == nil {
		t.Fatal("no native music capability")
	}
	controls, reason := mediacapability.Controls(modelrecipe.ModuleACEStepPlan, "")
	if reason != "" || len(controls) == 0 {
		t.Fatal(reason)
	}
	c := &w.capabilities[1]
	c.Task, c.Controls = task, media.Resolved(controls)
	c.Stages[0].Node.Module = modelrecipe.ModuleACEStepPlan
	c.Outputs = []recipe.Output{{Name: "audio", Data: recipe.DataGeneratedAudio}}
	w.completion[task] = w.completion[recipe.TaskSpeech]
	input := `{"model":"` + c.Recipe.String() + `","caption":"An original tune","duration":30,"lyrics":"Clouds fold up the rain","vocal_language":"en","seed":49,"schedule":"turbo-8-shift-3"}`
	post := func(raw string) int { return serveTestRequest(h, http.MethodPost, path, raw).Code }
	c.Verification = modelrecipe.StateNotVerified
	if post(input) != http.StatusBadRequest {
		t.Fatal("candidate ran")
	}
	c.Verification = modelrecipe.StateVerified
	for _, bad := range []string{
		`{"model":"missing","caption":"music","duration":10}`,
		`{"caption":"x","duration":0}`,
		`{"caption":"x","duration":181}`,
		`{"caption":"x","duration":10,"instrumental":true,"lyrics":"words"}`,
		`{"caption":"x","duration":10,"instrumental":true,"vocal_language":"en"}`,
		`{"caption":"x","duration":10,"vocal_language":"English"}`,
		`{"caption":"x","duration":10,"schedule":"other"}`,
		`{"caption":"x","duration":10,"planner":"other"}`,
		`{"caption":"x","duration":10,"steps":4}`,
		`{"caption":"x","duration":1,"audio_codes":"1,2,3,4"}`,
		`{"caption":"x","duration":1,"audio_codes":"0,1,2,3,64000"}`,
		`{"caption":"x","duration":1,"instrumental":true,"audio_codes":"1,2,3,4,5"}`,
		`{"caption":"<|audio_code_0|>","duration":10}`,
	} {
		if post(bad) != http.StatusBadRequest {
			t.Errorf("accepted %s", bad)
		}
	}
	if len(w.executed) != 0 {
		t.Fatal("invalid request entered the job queue")
	}
	response := serveTestRequest(h, http.MethodPost, path, input)
	if response.Code != http.StatusOK || response.Header().Get("Content-Type") != media.WAVMediaType || response.Header().Get("X-Overgo-Artifact") != w.completion[task].Outputs[0].String() || !bytes.Equal(response.Body.Bytes(), audio) {
		t.Fatalf("status %d, %q", response.Code, response.Body.Bytes())
	}
	if len(w.executed) != 1 || w.executed[0] != task {
		t.Fatal(w.executed)
	}
	var got map[string]any
	testcheck.NoError(t, json.Unmarshal(w.inputs[0], &got))
	if got["lyrics"] != "Clouds fold up the rain" || got["seed"] != float64(49) || got["schedule"] != "turbo-8-shift-3" || got["planner"] != "sampled" || got["vocal_language"] != "en" || got["model"] != nil {
		t.Fatal(got)
	}
	valid := testcheck.Must(cap.ValidationInput("", "A quiet original instrumental"))(t)
	if post(valid) != http.StatusOK {
		t.Fatal("validation input refused", valid)
	}
}
