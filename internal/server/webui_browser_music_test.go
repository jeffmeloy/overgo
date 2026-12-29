package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioGenerateSong(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "reuse a generated recording on the movie timeline")
	h, create := studioFixture(t)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	c := &ws.capabilities[2]
	c.Task, c.Name, c.Verification = recipe.TaskAudioGeneration, "Music model", modelrecipe.StateVerified
	c.Stages[0].Node.Module = modelrecipe.ModuleACEStepPlan
	c.Outputs = []recipe.Output{{Name: "audio", Data: recipe.DataGeneratedAudio}}
	controls, reason := mediacapability.Controls(modelrecipe.ModuleACEStepPlan, "")
	if reason != "" {
		t.Fatal(reason)
	}
	c.Controls = media.Resolved(controls)
	raw := testcheck.Must(media.EncodePlanarWAVPCM16(make([]float32, 96000), 48000, 2))(t)
	wav := testcheck.Must(media.WAVContract.OwnedContentBytes(raw))(t)
	testcheck.Must(artifact.Publish(t.Context(), h.repository, artifact.Batch{Key: "test/song", Contents: []artifact.Content{wav}}))(t)
	ws.answer = nil
	ws.completion[c.Task] = operation.Completion{Run: ws.completion[recipe.TaskSpeech].Run, Outputs: []artifact.ID{wav.Descriptor.ID}}
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	server := httptest.NewServer(h)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=crossing")
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector("#panel-bookstudio .studio-workspaces") && document.querySelector("#panel-bookstudio").textContent.includes("Make the film")`)
	check(`(() => {
 window.panel=document.querySelector("#panel-bookstudio");
 window.music=panel.querySelector('[aria-label="Music generation"]');
 window.fieldIn=(box,name)=>box.querySelector('[aria-label="'+name+'"]');
 window.press=(label,box=panel)=>{const b=[...box.querySelectorAll("button")].find(b=>b.textContent===label&&laneShown(b));if(!b||b.disabled)return false;b.click();return true};
 window.enter=(name,value)=>{const f=fieldIn(music,name);if(!f)throw Error(name+" not in "+music.innerText);f.value=value;f.dispatchEvent(new Event("change",{bubbles:true}))};
 return press("Music")
 })()`)
	settle(`laneShown(music) && !!fieldIn(music,"Duration (seconds)")`)
	check(`(() => {
 music.querySelector(".advanced-controls").open=true;
 enter("Track description","An original piano miniature");enter("Duration (seconds)","1");enter("seed","74");enter("Lyrics","Hold this draft");
 enter("Instrumental","true");return fieldIn(music,"Lyrics").disabled&&press("Run",music);
 })()`)
	settle(`!!fieldIn(music,"Generated sound") && fieldIn(music,"Generated sound").readyState>0`)
	check(`press("Use this track",music) && (enter("Music level","18"),press("Add music",music))`)
	settle(`!!fieldIn(music,"Whole project music") && music.textContent.includes("18%")`)
	check(`(enter("Music destination","sc1"),enter("Music level","12"),press("Add music",music))`)
	settle(`!!fieldIn(music,"sc1 music") && music.textContent.includes("12%")`)
	state := func() []byte {
		f := testcheck.Must(h.studio.Film(t.Context(), "crossing"))(t)
		if f.Production.Recording.Valid() || f.Soundtrack != nil || len(f.Production.Stem) > 0 {
			t.Fatal("music replaced speech or a guide")
		}
		return testcheck.Must(json.Marshal(f.Production))(t)
	}
	if data := state(); bytes.Count(data, []byte(wav.Descriptor.ID.String())) != 2 || !bytes.Contains(data, []byte(`"scene":"sc1"`)) {
		t.Fatal(string(data))
	}
	check(`press("Undo the last change")`)
	settle(`!fieldIn(music,"sc1 music") && !!fieldIn(music,"Whole project music")`)
	if data := state(); bytes.Count(data, []byte(wav.Descriptor.ID.String())) != 1 || len(ws.inputs) != 1 || bytes.Contains(ws.inputs[0], []byte("lyrics")) || !bytes.Contains(ws.inputs[0], []byte(`"seed":74`)) {
		t.Fatalf("saved %s, generated %s", data, ws.inputs)
	}
	check(`press("Remove music",music)`)
	settle(`!fieldIn(music,"Whole project music")`)
}

func TestWebUIBrowserStudioMusicUnavailable(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "missing music recipe")
	h, _ := studioFixture(t)
	server := httptest.NewServer(h)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector("#panel-bookstudio .studio-workspaces")`)
	check(`(() => {const p=document.querySelector("#panel-bookstudio");[...p.querySelectorAll(".studio-workspaces button")].find(b=>b.textContent==="Music").click();const music=p.querySelector('[aria-label="Music generation"]');return laneShown(music)&&music.textContent.includes("Activate a verified music recipe")&&!music.querySelector(".workflow-form")})()`)
}
