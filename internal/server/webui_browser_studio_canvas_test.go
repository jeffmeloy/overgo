package server

import (
	"encoding/json"
	"image/color"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/latentimage"
	"overgo/internal/media"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioImageVariations(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Studio variations use stored pictures in Chromium")
	f := newMOSSGenerationFixture(t, nil)
	testcheck.NoError(t, os.MkdirAll(filepath.Join(f.root, "adapters"), 0o700))
	testcheck.NoError(t, os.WriteFile(filepath.Join(f.root, "adapters", "moss-control.safetensors"), nil, 0o600))
	f.before = syntheticSolidPNG(t, 2, 2, color.RGBA{G: 255, A: 255})
	f.drawn = func(r latentimage.Request) (string, string) { return r.Prompt, r.NegativePrompt }
	drawn := testutil.ArtifactBytesID(t, artifact.KindOutput, f.before)
	registered := serveTestRequest(f.handler, http.MethodPost, "/library/register", `{"kind":"model","path":`+string(testcheck.Must(json.Marshal(f.root))(t))+`}`)
	requireStatus(t, registered, http.StatusOK)
	second := WorkflowCapability{Task: recipe.TaskImageGen, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "references"),
		Name: "References", Outputs: []recipe.Output{{Name: "image", Data: recipe.DataImage}},
		Stages:   []recipe.Stage{{Node: recipe.Node{ID: "generate", Module: "test.image"}}},
		Controls: []workflowControl{{Name: "prompt", Type: workflowControlText, Required: true}, {Name: "tint", Type: workflowControlText}}}
	for _, role := range []string{"identity", "composition", "style"} {
		second.Controls = append(second.Controls, workflowControl{Name: role + "_ref", Role: role, Type: workflowControlArtifact, Media: "image"})
	}
	ws := &nativeMediaWorkspace{capabilities: []WorkflowCapability{second}}
	h := testcheck.Must(New(Config{Repository: f.store, OvergoDBPath: f.store.DataRoots().Store, Workflows: WorkflowWorkspaceSet{f.workspace, ws}}, &fakeGenerator{}))(t)
	defer h.Close()
	source := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 4, 4, color.RGBA{R: 255, A: 255}))
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", `{"title":"Reading","production":{"mode":"avatar-script","reading":"Here we are."}}`), http.StatusOK)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=reading")
	defer browser.Close()
	open := func() {
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Presenter ID"]')`)
		check(`(() => {
			window.canvas = document.querySelector('#panel-bookstudio [aria-label="Image variations"]');
			if(!canvas) return false;
			canvas.closest("details").open = true;
			window.find = selector => canvas.querySelector(selector);
			window.btn = label => [...canvas.querySelectorAll("button")].find(b=>b.textContent===label);
			window.setting = name => find('[data-setting="'+name+'"]')?.querySelector("textarea,input,select");
			window.set = (node,value) => { node.value=value; node.dispatchEvent(new Event("change",{bubbles:true})); };
			window.historyRows = () => canvas.querySelectorAll(".generation-history [data-run]");
			return true;
		})()`)
		settle(`!!find('[data-setting=control] [data-id="` + source.String() + `"]')`)
	}
	open()
	check(`(() => {
		set(setting("prompt"),"a lighthouse"); set(setting("seed"),"42");
		btn("3:2").click();
		set(find('[aria-label="Saved look"]'),"claymation");
		btn("Apply look").click();
		find(".advanced-controls").open=true;
		set(setting("adapter"),"moss-control");
		find('[data-setting=control] [data-id="` + source.String() + `"]').click();
		btn("Preview depth map").click();
		return !btn("Pin identity") && !btn("Pin style");
	})()`)
	settle(`find(".depth-preview img")?.naturalWidth===2`)
	check(`(btn("Run").click(),true)`)
	settle(`historyRows().length===1 && !!btn("Make another")`)
	check(`(set(setting("prompt"),"discard"),btn("Make another").click(),true)`)
	settle(`historyRows().length===2 && find(".ab-a")?.naturalWidth && find(".ab-b")?.naturalWidth`)
	check(`(() => {
		const divide = find(".ab-divide");
		divide.value = 25; divide.dispatchEvent(new Event("input"));
		return find(".ab-b").style.clipPath.includes("25%") && location.hash==="#bookstudio?film=reading";
	})()`)
	requests := f.requests()
	if len(requests) != 2 || requests[0].Seed != 42 || requests[1].Seed == 42 || requests[0].Width <= requests[0].Height ||
		!strings.HasPrefix(requests[0].Prompt, "a lighthouse") || !strings.Contains(requests[0].Prompt, "claymation") || requests[0].Control == nil || requests[0].Control.Picture != source.String() {
		t.Fatalf("variation requests %+v", requests)
	}
	requests[1].Seed = 42
	if !reflect.DeepEqual(requests[0], requests[1]) {
		t.Fatal("changing seed rewrote another control")
	}
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	settle(`historyRows().length===2 && [...historyRows()].every(row=>row.children.length===2 && [...row.children].every(img=>img.naturalWidth))`)
	check(`(historyRows()[1].querySelector('[data-picture="` + drawn.String() + `"]').click(),true)`)
	settle(`setting("seed").value==="42" && find('[aria-label="Variation"]')?.value==="` + drawn.String() + `"`)
	check(`(() => {
		const model=find('[aria-label="capability"]');
		set(setting("negative_prompt"),"unsaved");
		set(model,"` + second.Recipe.String() + `"); set(setting("tint"),"blue");
		const selected = find('[aria-label="Variation"]');
		btn("Pin identity").click();
		const identity = selected.value;
		set(selected, [...selected.options].find(o => o.value!==identity).value);
		btn("Pin composition").click(); btn("Pin style").click();
		if(!identity || setting("identity_ref").value!==identity ||
			setting("composition_ref").value!==selected.value || setting("style_ref").value!==selected.value) return false;
		historyRows()[1].click(); return true;
	})()`)
	settle(`setting("seed")?.value==="42" && !setting("negative_prompt").value && !setting("tint") && !setting("identity_ref") &&
		setting("adapter").value==="moss-control" && +setting("width").value > +setting("height").value &&
		find("[data-setting=control] input[type=hidden]").value==="` + source.String() + `" && setting("prompt").value.includes("claymation")`)
	check(`(() => {
		set(find('[aria-label="Variation"]'),"` + drawn.String() + `");
		btn("Use as presenter").click();
		const panel=document.querySelector("#panel-bookstudio");
		const rights=panel.querySelector('[aria-label="Permission to use this portrait"]');
		if(rights.checked || !rights.checkVisibility()) return false;
		panel.querySelector('[aria-label="Presenter ID"]').value="lead";
		rights.click(); const save = [...panel.querySelectorAll("button")].find(b=>b.textContent==="Save presenter");
		save.focus(); save.click();
		return true;
	})()`)
	settle(`document.querySelector('#panel-bookstudio [aria-label="Presenter"]').value==="lead"`)
	film := testcheck.Must(h.studio.Film(t.Context(), "reading"))(t)
	if p := film.Production.Presenters; len(p) != 1 || p[0].Portrait != drawn || !p[0].LikenessConsent || len(f.requests()) != 2 {
		t.Fatalf("wrong variation saved or replay submitted another run: %+v", p)
	}
	check(`(() => {
		const panel = document.querySelector("#panel-bookstudio");
		window.clickStudio = label => [...panel.querySelectorAll("button")].find(b=>b.textContent===label)?.click();
		window.cropField = label => panel.querySelector('[aria-label="'+label+'"]');
		clickStudio("Crop portrait");
		return !!cropField("Portrait crop");
	})()`)
	settle(`cropField("Crop width")?.value==="2"`)
	check(`(async () => {
		const file = await overgo.api.blob(overgo.contentURL("` + source.String() + `"));
		const files = new DataTransfer(), input = cropField("Portrait");
		files.items.add(new File([file],"new.png",{type:"image/png"}));
		input.files = files.files;
		input.dispatchEvent(new Event("change"));
		if (cropField("Crop width") || cropField("Permission to use this portrait").checked) return false;
		clickStudio("Crop portrait");
		return true;
	})()`)
	settle(`cropField("Crop width")?.value==="4"`)
	check(`(clickStudio("Use full portrait"),!cropField("Crop width"))`)
	check(`(cropField("Portrait").value="",cropField("Permission to use this portrait").click(),clickStudio("Crop portrait"),true)`)
	settle(`cropField("Crop height")?.value==="2"`)
	check(`(set(cropField("Crop width"),1),set(cropField("Crop left"),1),clickStudio("Save presenter"),true)`)
	settle(`!cropField("Crop width") && cropField("Presenter").value==="lead"`)
	cropped := testcheck.Must(h.studio.Film(ctx, "reading"))(t).Production.Presenters[0].Portrait
	if cropped == drawn || len(f.requests()) != 2 {
		t.Fatal("crop did not save a separate portrait or drew another variation")
	}
	check(`(async () => {
		const image = await createImageBitmap(await overgo.api.blob(overgo.contentURL("` + cropped.String() + `")));
		const c = document.createElement("canvas").getContext("2d");
		c.drawImage(image,0,0);
		return image.width===1 && image.height===2 && c.getImageData(0,1,1,1).data.join()==="0,255,0,255";
	})()`)
	check(`(clickStudio("Undo the last change"),true)`)
	settle(`(async () => (await overgo.api.get("/bookstudio/film?film=reading")).production.presenters[0].portrait==="` + drawn.String() + `")()`)
	check(`overgo.errors.length===0`)
}
