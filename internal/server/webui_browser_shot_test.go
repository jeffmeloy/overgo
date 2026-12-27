package server

import (
	"encoding/json"
	"image/color"
	"maps"
	"net/http/httptest"
	"testing"

	"overgo/internal/media"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
)

func TestWebUIBrowserStudioShotInputs(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Studio composes video shots in Chromium")
	png, wav, clip := avatarClipFixture(t)
	h, _, _ := avatarStudioFixture(t, png, wav, clip)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	still := ws.completion[recipe.TaskImageGen].Outputs[0]
	room := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 96, 64, color.RGBA{B: 200, A: 255}))
	motion := shotAttachment(t, h, media.MP4MediaType, clip)
	sound := shotAttachment(t, h, media.WAVMediaType, wav)
	endpoints, references := &ws.capabilities[2], &ws.capabilities[3]
	endpoints.Name, references.Name = "Keyframes", "References"
	endpoints.Controls = []workflowControl{
		{Name: "prompt", Type: workflowControlText, Required: true},
		{Name: "preset", Type: workflowControlText, Choices: []string{"text", "pair"}, Default: "text",
			Shows: map[string][]string{"text": {}, "pair": {"start_image", "end_image"}}},
		{Name: "width", Type: workflowControlInteger, Bounds: &workflowControlBounds{Default: 640, Step: 16}},
		{Name: "height", Type: workflowControlInteger, Bounds: &workflowControlBounds{Default: 480, Step: 16}},
		{Name: "frames", Type: workflowControlInteger, Bounds: &workflowControlBounds{Default: 48, Rate: 24, Step: 1}},
		{Name: "start_image", Type: workflowControlArtifact, Media: "image"},
		{Name: "end_image", Type: workflowControlArtifact, Media: "image"},
	}
	endpoints.Controls = append(endpoints.Controls, clipFinishFields(t, "")...)
	server := httptest.NewServer(h)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?asset="+still.String())
	defer browser.Close()
	settle(`!!document.querySelector('#panel-bookstudio.active [aria-label="Video input"] option')`)
	check(`([...document.querySelectorAll('#panel-bookstudio .studio-workspaces button')].find(b=>b.textContent==="Video").click(),true)`)
	settle(`!!document.querySelector('#panel-bookstudio [aria-label="Video generation"] [aria-label="Video enhancement"]')`)
	check(`(() => {
  const box = document.querySelector('#panel-bookstudio [aria-label="Video enhancement"]');
  box.open = true;
  const pick = name => [...box.querySelectorAll("button")].find(b => b.textContent === name).click();
  pick("Enhance 2×");
  const doubled = box.querySelector("summary").textContent.includes("1280 × 960") &&
    box.querySelector('[aria-label="Upscale quality"]').value === "clean-high";
  pick("Restore footage");
  return doubled && box.querySelector('[aria-label="Noise reduction"]').value === "3" &&
    box.querySelector('[aria-label="Deblur"]').value === "2" && box.querySelector('[data-setting="upscale_level"]').hidden;
})()`)
	check(`(() => {
  window.animate = (recipe, role) => {
    const source = document.querySelector('[aria-label="Studio source"]');
    const choice = source.querySelector('[aria-label="Video input"]');
    const option = [...choice.options].find(o => o.text.includes(recipe) && o.text.includes(role));
    if (!option) return false;
    choice.value = option.value;
    [...source.querySelectorAll("button")].find(b => b.textContent === "Animate").click();
    return true;
  };
  return animate("Keyframes", "Opening frame");
})()`)
	settle(`!!document.querySelector('#panel-generation.active [aria-label="Shot inputs"]')`)
	check(`(() => {
  const panel = document.querySelector("#panel-generation");
  window.shot = () => panel.querySelector('[aria-label="Shot inputs"]');
  window.detail = () => shot().innerText;
  window.setting = name => panel.querySelector('[data-setting="'+name+'"]');
  window.input = name => setting(name).querySelector("input,select,textarea");
  window.set = (field, value) => {
    field.value = value;
    field.dispatchEvent(new Event("change", {bubbles:true}));
  };
  window.model = panel.querySelector('[aria-label="capability"]');
  window.role = name => [...shot().querySelectorAll("summary")].find(s => s.innerText.startsWith(name));
  window.pick = (name, id) => setting(name).querySelector('button[data-id="'+id+'"]');
  window.runShot = [...panel.querySelectorAll("button")].find(b => b.textContent === "Run");
  window.mustEnd = () => shot().querySelector('[aria-label="Require closing frame"]');
  return input("start_image").value === "` + still.String() + `" && !input("end_image").value &&
    detail().includes("Opening frame") && detail().includes("Closing frame") && detail().includes("2 s") && detail().includes("640 × 480");
})()`)
	// The desired ending survives a model change. A portrait cannot fill it.
	check(`(() => {
  mustEnd().click();
  set(model, "` + references.Recipe.String() + `");
  set(input("prompt"), "The visitor arrives.");
  return mustEnd().checked && detail().includes("cannot set a closing frame") && !setting("end_image") && !setting("upscale") &&
    ["Person", "Setting", "Motion", "Sound"].every(name => role(name)) && detail().includes("1344 × 768");
})()`)
	settle(`!!pick("reference_1", "` + room.String() + `")`)
	check(`(() => {
  role("Person").click();
  pick("reference_1", "` + room.String() + `").click();
  runShot.click();
  return !runShot.disabled && document.querySelector('#panel-generation [aria-label="run status"]').textContent.includes("closing frame");
})()`)
	// Reopen the held still as a reference, replacing the prior choice by ID.
	check(`(location.hash = "bookstudio?asset=` + still.String() + `", true)`)
	settle(`!!document.querySelector('#panel-bookstudio.active [aria-label="Video input"] option')`)
	check(`animate("References", "Person")`)
	settle(`!!document.querySelector("#panel-generation.active") && input("reference_1").value === "` + still.String() + `" &&
   !!pick("reference_2", "` + room.String() + `") && !!pick("reference_video", "` + motion.String() + `") && !!pick("reference_audio_1", "` + sound.String() + `")`)
	check(`(() => {
  if (mustEnd().checked) return false;
  set(input("prompt"), "The visitor in <Picture 1> enters <Picture 2>.");
  set(input("frames"), "56");
  for (const [label, name, id] of [
    ["Setting", "reference_2", "` + room.String() + `"],
    ["Motion", "reference_video", "` + motion.String() + `"],
    ["Sound · <Audio 1>", "reference_audio_1", "` + sound.String() + `"]
  ]) {
    role(label).click();
    if (!pick(name,id).closest("details").open) return false;
    pick(name,id).click();
  }
  set(input("silent_shot"), "true");
  if (!detail().includes("Remove reference sound")) return false;
  set(input("silent_shot"), "");
  if (!detail().includes("2.33 s") || detail().includes("Remove reference sound")) return false;
  runShot.click();
  return runShot.disabled;
})()`)
	settle(`!runShot.disabled && !!document.querySelector('#panel-generation .workbench-outputs video')`)
	check(`(() => {
  set(model, "` + endpoints.Recipe.String() + `");
  set(input("preset"), "pair");
  set(input("prompt"), "Dusk");
  set(input("width"), "800");
  set(input("frames"), "72");
  mustEnd().click();
  runShot.click();
  return !runShot.disabled && detail().includes("3 s") && detail().includes("800 × 480") &&
    !setting("reference_1") && !input("start_image").value && !input("end_image").value;
})()`)
	settle(`!!pick("end_image", "` + room.String() + `")`)
	check(`(() => {
  set(input("start_image"), "` + still.String() + `");
  pick("end_image", "` + room.String() + `").click();
  runShot.click();
  return runShot.disabled;
})()`)
	settle(`!runShot.disabled && !!document.querySelector('#panel-generation .workbench-outputs video')`)
	check(`(() => {
  mustEnd().click();
  set(input("preset"), "text");
  if (detail().includes("Opening frame") || !detail().includes("Text only")) return false;
  runShot.click();
  return runShot.disabled && !overgo.errors.length;
})()`)
	settle(`!runShot.disabled && !!document.querySelector('#panel-generation .workbench-outputs video')`)

	ws.mu.Lock()
	defer ws.mu.Unlock()
	want := []map[string]string{
		{"reference_1": still.String(), "reference_2": room.String(), "reference_video": motion.String(), "reference_audio_1": sound.String()},
		{"start_image": still.String(), "end_image": room.String()},
		{},
	}
	if len(ws.inputs) != len(want) {
		t.Fatalf("unexpected shot submissions: %s", ws.inputs)
	}
	for i, raw := range ws.inputs {
		var input map[string]any
		testcheck.NoError(t, json.Unmarshal(raw, &input))
		got := map[string]string{}
		for _, model := range []*WorkflowCapability{endpoints, references} {
			for _, c := range model.Controls {
				if value, sent := input[c.Name]; c.Type == workflowControlArtifact && sent {
					got[c.Name], _ = value.(string)
				}
			}
		}
		prompt, _ := input["prompt"].(string)
		if !maps.Equal(got, want[i]) || prompt == "" {
			t.Errorf("shot %d sent %s, want media %v", i, raw, want[i])
		}
	}
}
