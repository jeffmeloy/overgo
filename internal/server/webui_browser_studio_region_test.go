package server

import (
	"bytes"
	"encoding/base64"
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
	"overgo/internal/mediacapability"
	"overgo/internal/modelrecipe"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioImageRegion(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Edit the project image through a local reference recipe")
	for _, mode := range []string{"canvas", "detail", "counts", "strength"} {
		t.Run(mode, func(t *testing.T) { checkStudioImageRegion(t, mode) })
	}
}

func TestWebUIBrowserStudioStillTools(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Compare seeds on a saved still selection")
	t.Run("raster", func(t *testing.T) { checkStudioImageRegion(t, "raster") })
	t.Run("frame", func(t *testing.T) { checkStudioImageRegion(t, "frame") })
	t.Run("shapes", func(t *testing.T) { checkStudioImageRegion(t, "shapes") })
	t.Run("depth", func(t *testing.T) { checkStudioImageRegion(t, "depth") })
	t.Run("candidates", func(t *testing.T) {
		checkStudioImageRegion(t, "candidates")
		checkStudioImageRegion(t, "stop")
	})
}

func checkStudioImageRegion(t *testing.T, mode string) {
	t.Helper()
	bottom := 1.0
	if mode == "detail" || mode == "strength" {
		bottom = .5
	}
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
			Keys: []bookstudio.MaskKeyframe{{Strokes: []bookstudio.MaskStroke{{Tool: "box", Points: []bookstudio.MaskPoint{{}, {X: .5, Y: bottom}}}}}}}}
		return nil
	}))(t)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	editor := &ws.capabilities[0]
	editor.Controls[1].Bounds = &media.Bounds{Default: 80, Step: 4}
	editor.Controls[2].Bounds = &media.Bounds{Default: 60, Step: 4}
	editor.Controls = append(editor.Controls, media.Control{Name: "reference_1", Type: media.ControlArtifact, Media: "image"})
	green := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 80, 60, color.RGBA{G: 255, A: 255}))
	if mode == "raster" {
		draw.Draw(source, image.Rect(47, 15, 50, 20), image.White, image.Point{}, draw.Src)
		buf.Reset()
		testcheck.NoError(t, png.Encode(&buf, source))
		green = shotAttachment(t, h, media.PNGMediaType, buf.Bytes())
	}
	if mode == "strength" {
		root := testutil.ExtractTarGzip(t, testcheck.FixturePath(t, "fixtures/moss/generator-compact.tar.gz"), "150c4263057d72476ef4399a442c2b7dbadcb955670232fc2ea869c71f07c5db")
		controls, refusal := mediacapability.Controls(modelrecipe.ModuleLatentImagePrepare, root)
		if refusal != "" {
			t.Fatal(refusal)
		}
		editor.Controls = controls
		green = shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 64, 32, color.RGBA{G: 255, A: 255}))
	}
	release := make(chan struct{})
	ws.answer = func(c WorkflowCapability, raw json.RawMessage) (operation.Completion, bool) {
		var q struct {
			Prompt        string
			Seed          int
			Source        artifact.ID `json:"reference_1"`
			Image         artifact.ID
			Preset        string
			Denoise       float64
			Width, Height int
			Sharpen       *media.Sharpening
		}
		if err := json.Unmarshal(raw, &q); err != nil || c.Recipe != editor.Recipe || mode != "strength" && !q.Source.Valid() {
			t.Errorf("wrong recipe or reference %s: %v", raw, err)
		}
		if mode == "strength" && (q.Source.Valid() || !q.Image.Valid() || q.Denoise != .43 || q.Preset != "ultra-image-to-image-turbo" ||
			q.Width != 64 || q.Height != 32 || q.Sharpen == nil || *q.Sharpen != (media.Sharpening{Radius: 1, Sigma: .6})) {
			t.Errorf("wrong repaint request %s", raw)
		}
		if mode == "stop" {
			if q.Seed == 71 {
				<-release
			}
			if q.Seed > 71 {
				t.Errorf("ran seed %d after cancellation", q.Seed)
			}
		}
		out := green
		switch q.Prompt {
		case "remove":
			// Echo the cleared reference. Red must be gone before generation.
			out = q.Source
		case "replace", "extend":
			if mode == "detail" {
				ref, found, err := artifact.ReadContent(t.Context(), h.repository, q.Source)
				if err != nil || !found {
					t.Errorf("editor reference: %v, found %t", err, found)
				} else if pic, err := png.Decode(bytes.NewReader(ref.Data)); err != nil || pic.Bounds() != source.Bounds() || pic.At(75, 55) != source.At(10, 10) {
					t.Errorf("expected the red window to fill the editor canvas: %v", err)
				}
			}
		default:
			t.Errorf("unexpected instruction %s", raw)
		}
		return operation.Completion{Run: ws.completion[recipe.TaskImageGen].Run, Outputs: []artifact.ID{out}}, true
	}
	if mode == "depth" {
		h.studio.StillDepth = func(pic image.Image) ([]float32, error) {
			values := make([]float32, 80*60)
			for i := range values {
				values[i] = float32((i % 80) / 10)
			}
			return values, nil
		}
	}
	server := httptest.NewServer(h)
	defer server.Close()
	defer close(release)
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
      return (laneShown(get("Canvas edit")) || laneShown(get("Repaint strength"))) && panel.innerText.includes("native inpainting");
    })()`)
	if mode == "depth" {
		check(`(()=>{
			set("Mask tool","Depth");
			window.savedCanvas=get("Selection mask");
			window.alpha=(x,y)=>get("Selection mask").getContext("2d").getImageData(x,y,1,1).data[3];
			const b=savedCanvas.getBoundingClientRect();
			for (const [type,x] of [["down",25],["move",40],["up",55]]) savedCanvas.dispatchEvent(new PointerEvent("pointer"+type,
				{clientX:b.left+x*b.width/80,clientY:b.top+b.height/2}));
			return true;
		})()`)
		settle(`get("Near depth")?.value==="5" && get("Far depth").value==="2" && alpha(25,5)===255 && !alpha(15,5)`)
		check(`(set("Far depth",4),true)`)
		settle(`!alpha(25,5) && alpha(45,5)===255 && !alpha(60,5)`)
		check(`(press("Save selection"),true)`)
		settle(`!savedCanvas.isConnected && get("Selection status")?.textContent==="Selection saved." && alpha(45,5)===255 && !alpha(25,5)`)
		now := testcheck.Must(h.studio.Film(ctx, film.ID))(t)
		if !now.Production.Selections[0].Raster.Valid() || len(ws.executed) != 0 {
			t.Fatal("depth did not save a raster or ran a generation")
		}
		return
	}
	if mode == "shapes" {
		check(`(()=>{
			press("Clear mask");
			window.savedCanvas=get("Selection mask");
			window.alpha=(x,y)=>get("Selection mask").getContext("2d").getImageData(x,y,1,1).data[3];
			window.fire=(type,x,y)=>{
				const b=savedCanvas.getBoundingClientRect();
				savedCanvas.dispatchEvent(new PointerEvent("pointer"+type,{clientX:b.left+x*b.width/80,clientY:b.top+y*b.height/60}));
			};
			set("Mask tool","Polygon");
			fire("down",10,10);fire("down",50,10);press("Save selection");
			if (!get("Selection status").textContent.includes("Close the polygon")) return false;
			fire("down",50,50);fire("down",10,50);press("Close polygon");
			set("Mask tool","Ellipse");get("Subtract shape").click();
			fire("down",40,40);fire("up",20,20);
			return alpha(30,30)===0 && alpha(21,21)===255 && alpha(58,18)===0;
		})()`)
		check(`(()=>{
			set("Mask tool","Lasso");get("Subtract shape").click();
			fire("down",55,10);fire("move",75,10);fire("up",55,40);
			set("Grow or shrink",3);
			if (!alpha(8,20) || alpha(5,20) || !alpha(58,18)) return false;
			set("Grow or shrink",-3);
			if (alpha(11,20) || !alpha(14,20)) return false;
			press("Undo mask edit");
			press("Save selection");
			return true;
		})()`)
		settle(`!savedCanvas.isConnected && get("Selection status")?.textContent==="Selection saved." && get("Grow or shrink")?.value==="3"`)
		check(`alpha(30,30)===0 && alpha(8,20)===255 && alpha(58,18)===255`)
		now := testcheck.Must(h.studio.Film(ctx, film.ID))(t)
		s := now.Production.Selections[0]
		a := s.MaskAt(0, 80, 60)
		if s.Grow != 3 || len(s.Keys[0].Strokes) != 3 || a.AlphaAt(30, 30).A != 0 || a.AlphaAt(8, 20).A != 255 || a.AlphaAt(58, 18).A != 255 {
			t.Fatalf("reopened mask differs from the drawing: %+v", s)
		}
		return
	}
	if mode == "frame" {
		check(`(()=>{
			set("Alternate kind","crop");
			const view=get("Frame area");
			if (!laneShown(view)) return false;
			pressStudio(view.parentNode,"1:1");
			press("Preview alternate");
			return get("Frame size").textContent==="60 × 60 px" && get("Extend left").value==="-10" &&
				get("Extend right").value==="-10" && pixel(view,0,0)!=="255,0,0";
		})()`)
		settle(`get("Cropped image")?.naturalWidth===60 && panel.innerText.includes("stays with the original")`)
		check(`(set("Extend left",0),set("Extend right",-20),press("Preview alternate"),true)`)
		settle(`get("Cropped image")?.naturalWidth===60 && panel.innerText.includes("saved selection fits")`)
		check(`pixel(get("Cropped image"),39,0)==="255,0,0" && pixel(get("Cropped image"),40,0)==="0,0,255" &&
			(press("Use as project image"),true)`)
		settle(`get("Selection picture")?.naturalWidth===60 && get("Image version")?.options.length===2`)
		now := testcheck.Must(h.studio.Film(ctx, film.ID))(t)
		if len(now.Production.Selections) != 2 || now.Production.Selections[1].Source != now.Production.Still || len(ws.executed) != 0 {
			t.Fatal("crop lost its selection or called a model")
		}
		return
	}
	if mode == "raster" {
		gray := image.NewGray(source.Bounds())
		gray.SetGray(3, 5, color.Gray{Y: 123})
		buf.Reset()
		testcheck.NoError(t, png.Encode(&buf, gray))
		check(`(()=>{
			window.alpha=(x,y)=>get("Selection mask").getContext("2d").getImageData(x,y,1,1).data[3];
			attachStudio(panel,"Import mask","image/png","` + base64.StdEncoding.EncodeToString(buf.Bytes()) + `");
			return true;
		})()`)
		settle(`alpha(3,5)===123 && alpha(4,5)===0`)
		check(`(press("Invert mask"),alpha(3,5)===132 && alpha(4,5)===255 && (press("Undo mask edit"),alpha(3,5)===123))`)
		check(`(window.savedCanvas=get("Selection mask"),press("Save selection"),true)`)
		settle(`!savedCanvas.isConnected && get("Selection status")?.textContent==="Selection saved." && alpha(3,5)===123 && laneShown(get("Canvas edit"))`)
		check(`(set("Alternate kind","restyle"),set("Edit instruction","replace"),press("Preview alternate"),true)`)
		settle(`result()?.naturalWidth===80 && !!get("Difference threshold")`)
		check(`(press("Find changes"),true)`)
		settle(`get("Difference threshold").value==="0" && panel.querySelector('img[alt="Changed pixels"]')?.naturalWidth===80`)
		check(`(set("Difference threshold",10),press("Find changes"),true)`)
		settle(`!get("Difference threshold").disabled && panel.innerText.includes("Use changes as mask")`)
		check(`(press("Use changes as mask"),true)`)
		settle(`alpha(47,15)===255 && alpha(46,15)===0 && alpha(3,5)===0`)
		check(`(window.savedCanvas=get("Selection mask"),press("Save selection"),true)`)
		settle(`!savedCanvas.isConnected && get("Selection status")?.textContent==="Selection saved." && alpha(47,15)===255 && alpha(46,15)===0`)
		now := testcheck.Must(h.studio.Film(ctx, film.ID))(t)
		if now.Production.Still != id || now.Revision != film.Revision+2 || len(ws.inputs) != 1 {
			t.Fatal("mask previews changed the picture or repeated generation")
		}
		return
	}
	if mode == "strength" {
		check(`(()=>{
			const editors = [...get("Object editor").options].filter(o=>o.text.startsWith("Repaint"));
			window.turbo = editors.find(o=>o.text.includes("Turbo")).value;
			set("Object editor",editors.find(o=>!o.text.includes("Turbo")).value);
			set("Edit instruction","replace"); press("Preview alternate");
			return editors.length===2 && laneShown(get("Repaint strength")) && !get("Repaint strength").value &&
				get("Alternate status").textContent.includes("strength") && !laneShown(get("Canvas edit"));
		})()`)
		check(`(set("Object editor",turbo),get("Repaint strength").value==="0.72" &&
			(set("Repaint strength",0.43),press("Preview alternate"),true))`)
		settle(`result()?.naturalWidth===80`)
		check(`pixel(result(),39,29)==="0,255,0" && pixel(result(),39,30)==="255,0,0" && pixel(result(),40,29)==="0,0,255"`)
		pressOn(t, ctx, browser, `[...panel.querySelectorAll("button")].find(b => b.textContent === "Use as project image")`)
		settle(`get("Image version")?.options.length===2`)
		check(`(set("Image version","` + id.String() + `"),press("Restore image"),true)`)
		settle(`panel.innerText.includes("Compare replace · Version")`)
		check(`(press("Compare replace · Version"),press("Use saved edit inputs"),get("Object editor").value===turbo &&
			get("Repaint strength").value==="0.43")`)
		if len(ws.inputs) != 1 {
			t.Fatal("expected exactly one repaint")
		}
		return
	}
	if mode == "detail" {
		check(`laneShown(get("Detail")) && get("Detail").value==="1" && (set("Detail",3),preview("replace"))`)
		settle(`get("Alternate status").textContent.includes("1 to 2")`)
		check(`(set("Detail",2),preview("replace"))`)
		settle(`result()?.naturalWidth===80`)
		check(`pixel(result(),39,29)==="0,255,0" && pixel(result(),39,30)==="255,0,0" &&
			pixel(result(),40,29)==="0,0,255" && (set("Canvas edit","extend"),!laneShown(get("Detail")))`)
		if len(ws.executed) != 1 {
			t.Fatal("an oversized window reached the editor")
		}
		return
	}
	if mode == "stop" {
		check(`(set("Candidates",3),set("Edit seed",70),preview("replace"))`)
		settle(`!!get("Compare Seed 70") && get("Alternate status").textContent.includes("Seed 71")`)
		check(`(press("Cancel preview"),get("Compare Seed 70").click(),true)`)
		settle(`result()?.naturalWidth===80 && !get("Compare Seed 71") && !get("Compare Seed 72")`)
		if now := testcheck.Must(h.studio.Film(ctx, film.ID))(t); now.Revision != film.Revision {
			t.Fatal("cancelling saved a preview")
		}
		return
	}
	if mode == "candidates" {
		check(`get("Candidates").value==="1" && (set("Candidates",3),set("Edit seed",61),preview("replace"))`)
		settle(`get("Compare Seed 63") && !get("Compare Seed 63").disabled`)
		check(`[61,62,63].every(n=>{
			const b=get("Compare Seed "+n);
			return b.querySelector("img") && b.innerText.includes(" s") && b.innerText.includes("40 × 60 px");
		})`)
		if now := testcheck.Must(h.studio.Film(ctx, film.ID))(t); now.Revision != film.Revision || len(ws.inputs) != 3 {
			t.Fatal("a preview committed or missed a seed")
		}
		for i, raw := range ws.inputs {
			var q struct{ Seed int }
			testcheck.NoError(t, json.Unmarshal(raw, &q))
			if q.Seed != 61+i {
				t.Fatalf("candidate %d has seed %d", i, q.Seed)
			}
		}
		check(`(get("Compare Seed 61").click(),get("Compare Seed 62").click(),true)`)
		settle(`result()?.naturalWidth===80 && !!get("Selection changes")`)
		check(`(press("Use as project image"),true)`)
		settle(`get("Image version")?.options.length===2 && !get("Compare Seed 61")`)
		now := testcheck.Must(h.studio.Film(ctx, film.ID))(t)
		if now.Revision != film.Revision+1 || len(now.Production.Alternates) != 1 || now.Production.Alternates[0].Inputs.Request.Object.Seed != 62 || len(ws.inputs) != 3 {
			t.Fatal("the chosen candidate was not the only edit saved")
		}
		return
	}
	if mode == "counts" {
		check(`preview("replace")`)
		settle(`result()?.naturalWidth===80`)
		check(`get("Selection changes").textContent === (2400).toLocaleString()+" pixels changed · 40 × 60 px at (0, 0)" &&
			(press("Use as project image"),true)`)
		settle(`get("Image version")?.options.length===2 && !get("Selection changes") && !overgo.errors.length`)
		check(`(set("Image version","` + id.String() + `"),press("Restore image"),true)`)
		settle(`panel.innerText.includes("Compare replace · Version")`)
		check(`(press("Compare replace · Version"),get("Selection changes").textContent === (2400).toLocaleString()+" pixels changed · 40 × 60 px at (0, 0)")`)
		if len(ws.executed) != 1 {
			t.Fatal("restoring the comparison reran the editor")
		}
		return
	}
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
	// The extended canvas keeps the translated selection. Extend again to
	// another aspect. The fixture still returns 80x60 and must be refused.
	check(`get("Canvas edit").options.length===3 && preview("extend") &&
	  get("Alternate status").textContent.includes("whole pixels") && (set("Extend right",32),preview("extend"))`)
	settle(`get("Alternate status").textContent.includes("changed the image canvas")`)
	if len(ws.executed) != 4 || current().Revision != film.Revision+1 {
		t.Fatal("a zero-size extension ran or a mismatched result was applied")
	}
}
