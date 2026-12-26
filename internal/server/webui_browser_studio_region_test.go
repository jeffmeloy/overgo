package server

import (
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"net/http"
	"net/http/httptest"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioImageRegion(t *testing.T) {
	// Serial: studioFixture sets the media root.
	requireWebUILane(t, "Edit the project image through a local reference recipe")
	h, create := studioFixture(t)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	source := image.NewRGBA(image.Rect(0, 0, 80, 60))
	draw.Draw(source, source.Rect, image.NewUniform(color.RGBA{B: 255, A: 255}), image.Point{}, draw.Src)
	draw.Draw(source, image.Rect(0, 0, 40, 60), image.NewUniform(color.RGBA{R: 255, A: 255}), image.Point{}, draw.Src)
	var buf bytes.Buffer
	testcheck.NoError(t, png.Encode(&buf, source))
	id := shotAttachment(t, h, media.PNGMediaType, buf.Bytes())
	film := testcheck.Must(h.studio.Change(t.Context(), "crossing", func(f *bookstudio.Film) error {
		f.Production.Still = id
		f.Production.Selections = []bookstudio.TrackedSelection{{Source: id, Still: true, Label: "Sign", To: 1,
			Keys: []bookstudio.MaskKeyframe{{Strokes: []bookstudio.MaskStroke{{Tool: "box", Points: []bookstudio.MaskPoint{{}, {X: .5, Y: 1}}}}}}}}
		return nil
	}))(t)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	editor := &ws.capabilities[0]
	editor.Controls[1].Bounds = &media.Bounds{Default: 80, Step: 4}
	editor.Controls[2].Bounds = &media.Bounds{Default: 60, Step: 4}
	editor.Controls = append(editor.Controls, media.Control{Name: "reference_1", Type: media.ControlArtifact, Media: "image"})
	green := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 80, 60, color.RGBA{G: 255, A: 255}))
	ws.answer = func(c WorkflowCapability, raw json.RawMessage) (operation.Completion, bool) {
		var q struct {
			Prompt string
			Source artifact.ID `json:"reference_1"`
		}
		if err := json.Unmarshal(raw, &q); err != nil || c.Recipe != editor.Recipe || !q.Source.Valid() {
			t.Errorf("wrong recipe or reference %s: %v", raw, err)
		}
		out := green
		switch q.Prompt {
		case "remove":
			// Echo the cleared reference. Red must be gone before generation.
			out = q.Source
		case "replace", "extend":
		default:
			t.Errorf("unexpected instruction %s", raw)
		}
		return operation.Completion{Run: ws.completion[recipe.TaskImageGen].Run, Outputs: []artifact.ID{out}}, true
	}
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Selection mask"]')`)
	check(`(()=>{
      window.panel=document.querySelector('#panel-bookstudio');
` + projectControls + `
      window.get=label=>inputOf(panel,label);
      window.set=(label,value)=>choose(get(label),value);
      window.press=name=>pressStudio(panel,name);
      window.pixel=(img,x,y)=> {
        const c=document.createElement("canvas").getContext("2d");
        c.drawImage(img,0,0); return c.getImageData(x,y,1,1).data.slice(0,3).join(",");
      };
      window.preview=mode=>{set("Canvas edit",mode);set("Edit instruction",mode);press("Preview alternate");return true;};
      window.result=()=>panel.querySelector(".ab-b");
      return laneShown(get("Canvas edit")) && panel.innerText.includes("native inpainting");
    })()`)
	check(`preview("replace")`)
	settle(`result()?.naturalWidth===80`)
	check(`pixel(result(),10,30)==="0,255,0" && pixel(result(),70,30)==="0,0,255" && preview("remove")`)
	settle(`result()?.naturalWidth===80`)
	check(`pixel(result(),10,30)==="0,0,255" && pixel(result(),70,30)==="0,0,255"`)
	check(`(set("Canvas edit","extend"),set("Extend left",16),set("Extend top",12),preview("extend"))`)
	settle(`get("Extended image")?.naturalWidth===96`)
	check(`(()=>{
        const img=get("Extended image");
        return img.naturalHeight===72 && pixel(img,15,12)==="0,255,0" && pixel(img,16,11)==="0,255,0" &&
          pixel(img,16,12)==="255,0,0" && pixel(img,95,71)==="0,0,255";
    })()`)
	for _, viewport := range webuilane.ScreenViewports {
		findings := testcheck.Must(webuilane.CaptureState(ctx, browser, "", viewport, "extended-image"))(t)
		if len(findings) != 0 {
			t.Errorf("%s: %v", viewport.Name, findings)
		}
	}
	current := func() *bookstudio.Film { return testcheck.Must(h.studio.Film(ctx, film.ID))(t) }
	if current().Revision != film.Revision || len(ws.executed) != 3 {
		t.Fatal("previews changed the project or ran the wrong number of generations")
	}
	check(`(press("Use as project image"),true)`)
	settle(`get("Selection picture")?.naturalWidth===96 && !overgo.errors.length`)
	if now := current(); now.Production.Still == id || now.Production.Selections[0].Source != id {
		t.Fatal("lost original selection or failed to use extended image")
	}
	// The new canvas has no saved selection. Extend again, this time to
	// another aspect. The fixture still returns 80x60 and must be refused.
	check(`get("Canvas edit").options.length===1 && preview("extend") &&
	  get("Alternate status").textContent.includes("whole pixels") && (set("Extend right",32),preview("extend"))`)
	settle(`get("Alternate status").textContent.includes("changed the image canvas")`)
	if len(ws.executed) != 4 || current().Revision != film.Revision+1 {
		t.Fatal("a zero-size extension ran or a mismatched result was applied")
	}
}
