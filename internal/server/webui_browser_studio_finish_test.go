package server

import (
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioImageToShot(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Finish a masked still and reuse the approved pixels in Chromium")
	h, create := studioFixture(t)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	solid := func(w, hgt int, c color.RGBA) artifact.ID {
		return shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, w, hgt, c))
	}
	red, blue, green := color.RGBA{R: 255, A: 255}, color.RGBA{B: 255, A: 255}, color.RGBA{G: 255, A: 255}
	source, ref := solid(80, 60, red), solid(80, 60, blue)
	paint := solid(80, 60, green)
	cutout := image.NewNRGBA(image.Rect(0, 0, 160, 120))
	for y := range cutout.Rect.Dy() {
		for x := range cutout.Rect.Dx() {
			if x < 80 {
				cutout.Set(x, y, blue)
			} else {
				cutout.SetNRGBA(x, y, color.NRGBA{R: 255})
			}
		}
	}
	var encoded bytes.Buffer
	testcheck.NoError(t, png.Encode(&encoded, cutout))
	large := shotAttachment(t, h, media.PNGMediaType, encoded.Bytes())
	ink := color.RGBA{R: 32, G: 32, B: 32, A: 255}
	styled, enlargedInput := solid(80, 60, ink), solid(160, 120, ink)
	clip := shotAttachment(t, h, media.MP4MediaType, syntheticPlayableMP4(t, 160, 96, 24, 24))
	mask := bookstudio.TrackedSelection{Source: source, Reference: ref, Still: true, Label: "Crop", To: 1, Feather: 2,
		Keys: []bookstudio.MaskKeyframe{{Strokes: []bookstudio.MaskStroke{{Tool: "box", Points: []bookstudio.MaskPoint{{X: .5}, {X: 1, Y: 1}}}}}}}
	start := testcheck.Must(h.studio.Change(t.Context(), "crossing", func(f *bookstudio.Film) error {
		f.Production.Still = source
		f.Production.Selections = []bookstudio.TrackedSelection{mask}
		f.Takes["a"] = []bookstudio.Take{{Clip: clip, Frames: 24}}
		f.Keep["a"] = clip.String()
		return nil
	}))(t)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	editor := &ws.capabilities[0]
	editor.Controls[1].Bounds = &media.Bounds{Default: 80, Step: 4}
	editor.Controls[2].Bounds = &media.Bounds{Default: 60, Step: 4}
	editor.Controls = append(editor.Controls, media.Control{Name: "reference_1", Type: media.ControlArtifact, Media: "image"}, media.Control{Name: "reference_2", Type: media.ControlArtifact, Media: "image"})
	video := &ws.capabilities[2]
	video.Controls = append(video.Controls, media.Control{Name: "start_image", Label: "Opening still", Type: media.ControlArtifact, Media: "image"})
	big := *editor
	big.Recipe = ws.capabilities[3].Recipe
	big.Controls = append([]media.Control(nil), editor.Controls...)
	big.Controls[1].Bounds = &media.Bounds{Default: 160, Step: 4}
	big.Controls[2].Bounds = &media.Bounds{Default: 120, Step: 4}
	ws.capabilities[3] = big
	read := func(id artifact.ID) image.Image {
		t.Helper()
		content, found, err := artifact.ReadContent(t.Context(), h.config.Repository, id)
		if err != nil || !found {
			t.Fatalf("missing input %v: %v", id, err)
		}
		return testcheck.Must(png.Decode(bytes.NewReader(content.Data)))(t)
	}
	ws.answer = func(c WorkflowCapability, raw json.RawMessage) (operation.Completion, bool) {
		var q struct {
			Prompt              string
			Width, Height, Seed int
			Source              artifact.ID `json:"reference_1"`
			Reference           artifact.ID `json:"reference_2"`
		}
		if err := json.Unmarshal(raw, &q); err != nil {
			t.Errorf("invalid editor request %s: %v", raw, err)
		}
		out := paint
		switch q.Prompt {
		case "green jacket":
			if c.Recipe != editor.Recipe || q.Source != source || q.Reference != ref || q.Seed != 37 || q.Width != 80 || q.Height != 60 {
				t.Errorf("wrong mask source or replacement %s", raw)
			}
		case "ink":
			out = styled
			if c.Recipe != editor.Recipe || q.Reference.Valid() || q.Seed != 49 {
				t.Errorf("wrong restyle %s", raw)
			}
		case "fine lines":
			out = large
			if c.Recipe != big.Recipe || q.Source != enlargedInput || q.Reference.Valid() || q.Width != 160 || q.Height != 120 {
				t.Errorf("wrong upscale %s", raw)
			}
		case "refine ink":
			out = enlargedInput
			if c.Recipe != big.Recipe || q.Reference.Valid() || q.Width != 160 || q.Height != 120 {
				t.Errorf("wrong refinement %s", raw)
			}
		default:
			t.Errorf("unexpected generation %s", raw)
		}
		return operation.Completion{Run: ws.completion[recipe.TaskImageGen].Run, Outputs: []artifact.ID{out}}, true
	}
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=crossing")
	defer browser.Close()
	current := func() *bookstudio.Film { return testcheck.Must(h.studio.Film(ctx, start.ID))(t) }
	open := selectionPage(t, check, settle, `
  window.selected = () => get("Selection source").value;
  return true;
`)
	open()
	check(`(set("Edit instruction","green jacket"),set("Edit seed",37),press("Preview alternate"),true)`)
	settle(`panel.querySelector(".ab-b")?.naturalWidth===80`)
	check(`has("Actual pixels") && (press("Actual pixels"),true)`)
	settle(`["Before","After"].every(label=>get(label)?.naturalWidth===80 && get(label).clientWidth===80 && get(label).clientHeight===60)`)
	check(`(press("Use as project image"),true)`)
	settle(`selected()!=="` + source.String() + `" && !!get("Selection mask")`)
	first := current()
	approved := first.Production.Still
	pixels := read(approved)
	if pixels.Bounds() != image.Rect(0, 0, 80, 60) || pixels.At(10, 30) != red || pixels.At(70, 30) != green || !reflect.DeepEqual(first.Production.Selections, start.Production.Selections) {
		t.Fatal("the reviewed crop, mask or protected pixels changed")
	}
	check(`(set("Alternate kind","restyle"),set("Edit instruction","ink"),set("Edit seed",49),press("Preview alternate"),true)`)
	settle(`panel.querySelector(".ab-b")?.naturalWidth===80`)
	check(`(press("Use as project image"),true)`)
	settle(`selected()==="` + styled.String() + `" && !!get("Selection mask")`)
	check(`(set("Alternate kind","upscale"),get("Object editor").value==="` + big.Recipe.String() + `" &&
	  (set("Edit instruction","fine lines"),press("Preview alternate"),true))`)
	settle(`get("Upscaled image")?.naturalWidth===160`)
	check(`(press("Use as project image"),true)`)
	settle(`get("Selection picture")?.naturalWidth===160`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`selected()==="` + large.String() + `" && get("Image version").options.length===4 &&
	  ![...get("Alternate kind").options].some(o=>o.value==="upscale")`)
	check(`(set("Alternate kind","rtx"),set("Image scale","1"),press("Preview alternate"),
	  get("Alternate status").textContent.includes("noise reduction") && get("Image upscale quality").closest("label").hidden)`)
	check(`(set("Image noise reduction","2"),set("Image deblur","1"),press("Preview alternate"),true)`)
	settle(`get("Alternate status").textContent.includes("NVIDIA RTX image effects are unavailable")`)
	check(`(set("Alternate kind","imagesr"),get("Image scale").value==="1" && get("ImageSR creativity").value==="4" &&
	  [...get("Image scale").options].filter(o=>!o.disabled).map(o=>o.value).join()==="2,4,1" &&
	  (set("ImageSR creativity","0"),press("Preview alternate"),true))`)
	settle(`get("Alternate status").textContent.includes("Kandinsky ImageSR is unavailable")`)
	check(`(set("Alternate kind","enhance"),get("Image scale").value==="2" && (set("Image scale","3"),
	  get("Image scale").selectedOptions[0].text.includes("480 × 360") && (press("Preview alternate"),true)))`)
	settle(`get("Upscaled image")?.naturalWidth===480 && has("Use as project image")`)
	if current().Production.Still != large || len(ws.executed) != 3 {
		t.Fatal("Lanczos preview changed the project or ran the editor")
	}
	check(`(press("Use as project image"),true)`)
	settle(`get("Selection picture")?.naturalWidth===480 && get("Image version")?.options.length===5`)
	result := read(current().Production.Still)
	r, _, b, a := result.At(240, 100).RGBA()
	_, _, _, clear := result.At(470, 100).RGBA()
	if result.Bounds() != image.Rect(0, 0, 480, 360) || clear != 0 || r != 0 || b != a || a == 0 || a == 65535 {
		t.Fatalf("wrong dimensions or transparent edge: %v, red %d blue %d alpha %d clear %d", result.Bounds(), r, b, a, clear)
	}
	check(`(set("Image version","` + large.String() + `"),press("Restore image"),true)`)
	settle(`selected()==="` + large.String() + `" && has("Compare Lanczos · 3× · Version")`)
	check(`(press("Compare Lanczos · 3× · Version"),press("Use saved edit inputs"),get("Image scale").value==="3")`)
	check(`(set("Image version","` + source.String() + `"),press("Restore image"),true)`)
	settle(`selected()==="` + source.String() + `" && has("Compare green jacket · Version")`)
	check(`(press("Compare green jacket · Version"),press("Use saved edit inputs"),
	  get("Edit instruction").value==="green jacket" && get("Edit seed").valueAsNumber===37 &&
	  get("Replacement picture").value==="` + ref.String() + `" && get("Feather radius").valueAsNumber===2)`)
	check(`(set("Image version","` + approved.String() + `"),press("Restore image"),true)`)
	settle(`selected()==="` + approved.String() + `" && !!get("Selection mask")`)
	check(`(set("Character picture","picture/ines/coat"),press("Use as character"),true)`)
	settle(`panel.querySelector('img[alt="Ines, coat"]')?.naturalWidth===80`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`selected()==="` + approved.String() + `" && get("Image version").options.length===5 && !overgo.errors.length`)
	f := current()
	versions := f.Production.Alternates
	if len(versions) != 4 || f.Made["picture/ines/coat"].File != approved || f.Production.Still != approved ||
		!reflect.DeepEqual(f.Production.Selections, start.Production.Selections) || !reflect.DeepEqual(versions[0].Inputs.Mask, mask) ||
		versions[0].Inputs.Request.Object.Instruction != "green jacket" || versions[0].Inputs.Request.Object.Seed != 37 ||
		versions[1].Source != approved || versions[1].Picture != styled || versions[1].Inputs.Request.Object.Instruction != "ink" ||
		versions[2].Source != styled || versions[2].Picture != large || versions[2].Inputs.Request.Object.Recipe != big.Recipe ||
		!reflect.DeepEqual(f.Takes, start.Takes) || !reflect.DeepEqual(f.Keep, start.Keep) {
		t.Fatalf("lost versions or settings: %+v", f.Production)
	}
	var restyled struct {
		Source artifact.ID `json:"reference_1"`
	}
	testcheck.NoError(t, json.Unmarshal(ws.inputs[1], &restyled))
	if restyled.Source != approved {
		t.Fatalf("restyle used %v instead of approved composite %v", restyled.Source, approved)
	}
	dir := t.TempDir()
	testcheck.NoError(t, browser.DownloadTo(ctx, dir))
	check(`([...panel.querySelectorAll("a")].find(a=>a.textContent==="Export still").click(),true)`)
	testcheck.NoError(t, browser.AwaitDownload(ctx, "crossing.png"))
	data := testcheck.Must(os.ReadFile(filepath.Join(dir, "crossing.png")))(t)
	if testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, data))(t) != approved || current().Cut != nil || len(ws.executed) != 3 {
		t.Fatal("export changed the still or rendered a movie")
	}
	check(`![...get("Alternate kind").options].some(o=>o.value==="refine") &&
	  (set("Alternate kind","enhance"),set("Image scale","2"),press("Preview alternate"),true)`)
	settle(`get("Upscaled image")?.naturalWidth===160`)
	check(`(press("Use as project image"),true)`)
	settle(`get("Selection picture")?.naturalWidth===160 && [...get("Alternate kind").options].some(o=>o.value==="refine")`)
	pass := current().Production.Still
	check(`(set("Alternate kind","refine"),[...get("Object editor").options].filter(o=>!o.disabled).map(o=>o.value).join()==="` + big.Recipe.String() + `" &&
	  (set("Edit instruction","refine ink"),press("Preview alternate"),true))`)
	settle(`panel.querySelector(".ab-b")?.naturalWidth===160 && get("Edit method").textContent.includes("Second pass")`)
	check(`(press("Actual pixels"),true)`)
	settle(`["Before","After"].every(label=>get(label)?.naturalWidth===160)`)
	testcheck.NoError(t, json.Unmarshal(ws.inputs[3], &restyled))
	if restyled.Source != pass || current().Production.Still != pass {
		t.Fatal("refinement changed the approved source or used a different reference")
	}
	check(`(press("Discard alternate"),set("Image version","` + approved.String() + `"),press("Restore image"),true)`)
	settle(`selected()==="` + approved.String() + `" && !!get("Selection mask")`)
	check(`(press("Use as first frame"),true)`)
	settle(webuilane.TabBuilt("generation") + ` && [...document.querySelectorAll('#panel-generation label.control')].some(l=>l.querySelector("span")?.textContent==="Opening still" && l.querySelector("input")?.value==="` + approved.String() + `")`)
	check(`(overgo.openArtifact("` + approved.String() + `"),true)`)
	settle(webuilane.TabBuilt("artifacts") + ` && !!document.querySelector(".artifact-gallery details")`)
	check(`(window.finishPanel=document.querySelector(".artifact-gallery details"),finishPanel.open=true,true)`)
	settle(`!!finishPanel.querySelector('[aria-label="Image scale"]') && !finishPanel.querySelector("button").disabled`)
	check(`(() => {
    window.finishButton = text => [...finishPanel.querySelectorAll("button")].find(b=>b.textContent===text);
    const pick = finishPanel.querySelector('[aria-label="Finish method"]');
    if ([...pick.options].map(o=>o.value).join()!=="enhance,rtx,imagesr") return false;
    finishButton("Finish image").click();
    return true;
  })()`)
	settle(`finishPanel.querySelector('[aria-label="Finished image"]')?.naturalWidth===160 && !!finishPanel.querySelector("a[download]")`)
	check(`(finishButton("Actual pixels").click(),true)`)
	settle(`finishPanel.querySelector('[aria-label="Before"]')?.naturalWidth===80 && finishPanel.querySelector('[aria-label="After"]')?.naturalWidth===160`)
	check(`(finishButton("Finish image").click(),true)`)
	settle(`finishPanel.querySelector('[aria-label="Finished image"]')?.naturalWidth===160 &&
	  finishPanel.querySelector("a[download]").href.includes("` + pass.DigestHex() + `")`)
	check(`(document.querySelector('[aria-label="Artifact kind"]').value="file",overgo.openArtifact(null),true)`)
	settle(`[...document.querySelectorAll("#panel-artifacts summary")].some(s=>s.textContent==="Finish images")`)
	check(`(window.finishPanel=[...document.querySelectorAll("#panel-artifacts summary")].find(s=>s.textContent==="Finish images").parentElement,
	  finishPanel.open=true,true)`)
	settle(`!!finishButton("Finish image") && !finishButton("Finish image").disabled`)
	check(`(() => {
	  const choose = finishPanel.querySelector('[aria-label="Image to finish"]');
	  finishPanel.querySelector('[aria-label="Finish all images"]').click();
	  if (!choose.disabled || !finishPanel.querySelector('[aria-label="Image scale"]').selectedOptions[0].text.includes("each image")) return false;
	  const stop = new MutationObserver(() => {
	    if (!finishPanel.querySelector("a[download]")) return;
	    stop.disconnect();
	    finishButton("Cancel finish").click();
	  });
	  stop.observe(finishPanel,{childList:true,subtree:true});
	  finishButton("Finish "+choose.options.length+" images").click();
	  return true;
	})()`)
	settle(`finishPanel.textContent.includes("Cancelled") && finishPanel.querySelectorAll("a[download]").length===1`)
	if current().Production.Still != approved || len(ws.executed) != 4 {
		t.Fatal("standalone finish changed the film or ran a generative editor")
	}
}
