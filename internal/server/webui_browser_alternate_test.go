package server

import (
	"encoding/base64"
	"encoding/json"
	"image/color"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

func alternateEditors(t *testing.T, ws *nativeMediaWorkspace) (*WorkflowCapability, *WorkflowCapability, WorkflowCapability) {
	t.Helper()
	image, video := &ws.capabilities[0], &ws.capabilities[2]
	image.Name, video.Name = "Still editor", "Clip editor"
	image.Controls[1].Bounds = &media.Bounds{Default: 80, Step: 4}
	image.Controls[2].Bounds = &media.Bounds{Default: 60, Step: 4}
	image.Controls = append(image.Controls, media.Control{Name: "reference_1", Type: media.ControlArtifact, Media: "image"})
	single := *image
	single.Name, single.Recipe = "One reference", testutil.ArtifactID(t, artifact.KindRecipe, "single")
	image.Controls = append(image.Controls, media.Control{Name: "reference_2", Type: media.ControlArtifact, Media: "image"})
	video.Controls = []media.Control{
		{Name: "prompt", Type: media.ControlText}, {Name: "seed", Type: media.ControlInteger}, {Name: "format", Type: media.ControlText},
		{Name: "source_artifact", Type: media.ControlArtifact, Media: "video", Shape: &media.FrameShape{
			Width: 160, Height: 96, Rate: 24, MinFrames: 12, MaxFrames: 24, Step: 12}},
	}
	refused := *video
	refused.Recipe, refused.Refusal = testutil.ArtifactID(t, artifact.KindRecipe, "refused"), "Unavailable"
	noGrid := *video
	noGrid.Recipe = testutil.ArtifactID(t, artifact.KindRecipe, "no-grid")
	noGrid.Controls = slices.Clone(video.Controls)
	noGrid.Controls[3].Shape = nil
	ws.capabilities = append(ws.capabilities, single, refused, noGrid)
	// Echo the prepared clip or second picture through the native routes.
	ws.answer = func(c WorkflowCapability, input json.RawMessage) (operation.Completion, bool) {
		var request struct {
			Prompt string
			Clip   artifact.ID `json:"source_artifact"`
			Still  artifact.ID `json:"reference_2"`
		}
		if err := json.Unmarshal(input, &request); err != nil || request.Prompt != "Replace the sign" {
			t.Errorf("unexpected edit %s: %v", input, err)
		}
		out := request.Clip
		if c.Task == recipe.TaskImageGen {
			out = request.Still
		}
		return operation.Completion{Run: ws.completion[recipe.TaskImageGen].Run, Outputs: []artifact.ID{out}}, true
	}
	return image, video, single
}

func TestWebUIBrowserBookStudioAlternateTakes(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "BookStudio compares saved edits in Chromium")
	h, create := studioFixture(t)
	h.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	clip := shotAttachment(t, h, media.MP4MediaType, syntheticPlayableMP4(t, 160, 96, 24, 24))
	edited := shotAttachment(t, h, media.MP4MediaType, syntheticPlayableMP4Variant(t, 160, 96, 24, 24, true))
	still := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 80, 60, color.RGBA{B: 255, A: 255}))
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	image, video, single := alternateEditors(t, ws)
	left := []bookstudio.MaskStroke{{Tool: "box", Points: []bookstudio.MaskPoint{{X: 0, Y: 0}, {X: .5, Y: 1}}}}
	before := testcheck.Must(h.studio.Change(t.Context(), "crossing", func(f *bookstudio.Film) error {
		f.Takes["a"] = []bookstudio.Take{{Clip: clip, Frames: 24}}
		f.Takes["b"] = []bookstudio.Take{{Clip: edited, Frames: 24}}
		f.Keep["a"], f.Keep["b"] = clip.String(), edited.String()
		// The same pixels are a main shot and an insert in another shot.
		f.Production.Cuts = []bookstudio.PictureCut{{Shot: "b", To: 24000, Picture: clip}}
		f.Production.Selections = []bookstudio.TrackedSelection{
			{Source: clip, Label: "Crossing", From: .25, To: .75, Keys: []bookstudio.MaskKeyframe{{At: .25, Strokes: left}}},
			{Source: still, Label: "Sign", Still: true, To: 1, Keys: []bookstudio.MaskKeyframe{{Strokes: left}}},
			{Source: edited, Label: "Paint", To: 1, Keys: []bookstudio.MaskKeyframe{
				{Strokes: left}, {At: .5, Strokes: []bookstudio.MaskStroke{{Tool: "paint", Width: .1, Points: []bookstudio.MaskPoint{{X: .5, Y: .5}}}}}}},
		}
		return nil
	}))(t)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	open := selectionPage(t, check, settle, `
  window.asset = name => [...get("Cutaway source").options].find(o => o.text.includes(name));
  window.pair = () => [get("A clip"),get("B clip")];
  window.ready = () => pair().every(v => v?.readyState>=2 && !v.seeking);
  window.screens = async () => (await overgo.api.get("/bookstudio/film?film=crossing")).screens;
  window.red = (picture,x) => {
    const c = document.createElement("canvas").getContext("2d");
    c.drawImage(picture,0,0);
    return c.getImageData(x,32,1,1).data[0];
  };
  window.scrub = n => {
    const s = get("Clip scrub");
    s.value = n;
    s.dispatchEvent(new Event("input"));
    return true;
  };
  return true;
`)

	open()
	check(`laneShown(get("Alternate kind")) && get("Use alternate in").value==="a" &&
  !get("Apply to all matching shots").checked && !has("Accept alternate")`)
	preview := func(kind, name string) {
		t.Helper()
		check(`(set("Alternate kind","` + kind + `"),set("Alternate name","` + name + `"),
  set("Edited take","` + edited.String() + `"),press("Preview alternate"),true)`)
		settle(`ready() && has("Accept alternate")`)
	}
	preview("person", "Visitor")
	check(`Math.abs(get("B clip").currentTime-.25)<.001`)
	check(`scrub(300)`)
	settle(`ready() && Math.abs(get("B clip").currentTime-.3)<.001`)
	check(`red(pair()[1],32)>red(pair()[0],32)+80 && Math.abs(red(pair()[1],120)-red(pair()[0],120))<5`)
	check(`scrub(900)`)
	settle(`ready() && Math.abs(get("B clip").currentTime-.9)<.001`)
	check(`Math.abs(red(pair()[1],32)-red(pair()[0],32))<5`)
	layout := func(state string) {
		t.Helper()
		for _, viewport := range webuilane.ScreenViewports {
			findings := testcheck.Must(webuilane.CaptureState(ctx, browser, "", viewport, state))(t)
			if len(findings) != 0 {
				t.Errorf("%s: %v", viewport.Name, findings)
			}
		}
	}
	layout("alternate")
	check(`(press("Discard alternate"),!get("B clip") && !has("Accept alternate"))`)
	film := func() *bookstudio.Film { return testcheck.Must(h.studio.Film(ctx, "crossing"))(t) }
	if film().Revision != before.Revision {
		t.Fatal("preview or discard edited the project")
	}
	preview("person", "Visitor")
	check(`(press("Accept alternate"),true)`)
	settle(`!!asset("Visitor") && has("Compare Visitor · a")`)
	first := film().Production.Alternates
	if len(first) != 1 || first[0].Shot != "a" || first[0].Kind != "person" || first[0].Source != clip || first[0].Picture == edited {
		t.Fatalf("the default must save just the masked shot: %+v", first)
	}
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`(async () => {
  const {screens:[a,b],production} = await overgo.api.get("/bookstudio/film?film=crossing");
  const {request,mask} = production.alternates[0].inputs;
  return request.candidate===b.clip && JSON.stringify(mask)===JSON.stringify(production.selections[0]) &&
    a.original_clip===a.sound && a.clip===asset("Visitor").value &&
    b.pictures[0].picture===a.original_clip && !b.pictures[0].original;
})()`)
	check(`(press("Compare Visitor · a"),true)`)
	settle(`ready() && get("B clip").dataset.output===asset("Visitor").value && !has("Accept alternate")`)
	preview("wardrobe", "Green coat")
	check(`(get("Apply to all matching shots").click(),press("Accept alternate"),true)`)
	settle(`has("Compare Green coat · a") && has("Compare Green coat · b") && has("Compare Visitor · Library")`)
	check(`(async () => {
  const [a,b] = await screens();
  return a.original_clip===b.pictures[0].original && a.clip===b.pictures[0].picture &&
    a.clip===asset("Green coat").value && !get("Apply to all matching shots").checked;
})()`)
	shared := film().Production.Alternates
	archived := first[0]
	archived.Shot = ""
	if len(shared) != 3 || !reflect.DeepEqual(shared[0], archived) || shared[1].Kind != "wardrobe" ||
		shared[2].Kind != "wardrobe" || shared[1].Picture != shared[2].Picture {
		t.Fatalf("propagation must keep the previous edit and change both uses: %+v", shared)
	}
	check(`(press("Undo the last change"),true)`)
	settle(`has("Compare Visitor · a") && !asset("Green coat")`)
	check(`(set("Selection source","` + still.String() + `"),true)`)
	settle(`get("Use alternate in")?.value==="" && !get("Scrub selection")`)
	png := syntheticSolidPNG(t, 80, 60, color.RGBA{R: 255, A: 255})
	check(`(set("Alternate kind","object"),set("Alternate name","New sign"),
  attachStudio(panel,"Edited file","image/png","` + base64.StdEncoding.EncodeToString(png) + `"),press("Preview alternate"),true)`)
	settle(`panel.querySelector(".ab-b")?.naturalWidth===80 && has("Accept alternate")`)
	check(`red(panel.querySelector(".ab-b"),10)>245 && red(panel.querySelector(".ab-b"),70)<10`)
	check(`(press("Accept alternate"),true)`)
	settle(`!!asset("New sign") && !!asset("Visitor") && !overgo.errors.length`)
	check(`(set("Selection source",asset("New sign").value),true)`)
	settle(`get("Selection picture")?.naturalWidth===80 && red(get("Selection picture"),10)>245 && !get("Alternate kind")`)
	check(`(set("Selection source","` + clip.String() + `"),true)`)
	settle(`has("Compare Visitor · a")`)
	check(`(press("Compare Visitor · a"),true)`)
	settle(`ready() && has("Restore original in a")`)
	check(`(press("Restore original in a"),true)`)
	settle(`!asset("Visitor") && !!asset("New sign")`)
	check(`(press("Undo the last change"),true)`)
	settle(`!!asset("Visitor") && has("Compare Visitor · a") && !overgo.errors.length`)
	f := film()
	if len(f.Production.Alternates) != 2 || f.Keep["a"] != clip.String() || f.Keep["b"] != edited.String() ||
		f.Production.Cuts[0].Picture != clip || len(ws.executed) != 0 {
		t.Fatal("accepting a library result disturbed the original film or started a model")
	}
	for _, a := range f.Production.Alternates {
		if !reflect.DeepEqual(a, first[0]) && (a.Source != still || a.Kind != "object" || a.Name != "New sign" || a.Shot != "") {
			t.Fatalf("unexpected library result: %+v", a)
		}
	}
	check(`(set("Alternate kind","object"),laneShown(get("Object editor")) && get("Object editor").options.length===4 &&
  Array.from(get("Object editor").options).filter(o => o.text.startsWith("Transfer hue")).length===2 &&
  get("Object editor").options[1].value==="` + video.Recipe.String() + `")`)
	check(`(set("Object editor","` + video.Recipe.String() + `"),press("Preview alternate"),
  !laneShown(get("Edited file")) && get("Alternate status").textContent.includes("instruction"))`)
	check(`(() => {
  set("Edit instruction"," Replace the sign ");
  set("Replacement picture","` + still.String() + `");
  press("Clear replacement");
  const post = overgo.api.post;
  overgo.api.post = (path, body, opts) => new Promise(resolve => {
    window.pending = {path, body, signal:opts.signal, resolve};
  });
  try {
    for (const [recipe,color,erase] of [["` + single.Recipe.String() + `",true,false],["` + video.Recipe.String() + `",false,false],["` + video.Recipe.String() + `",false,true]]) {
      set("Object editor",recipe);
      if (laneShown(get("Guide removal"))===color) return false;
      if (erase) {
        set("Replacement picture","` + still.String() + `");
        get("Guide removal").click();
        if (laneShown(get("Replacement picture"))) return false;
      }
      press("Preview alternate");
      const {candidate,object,wardrobe,character} = pending.body;
      if (!has("Cancel preview") || pending.path!=="/bookstudio/alternate" || candidate || wardrobe || character ||
          object.recipe!==recipe || !!object.color_only!==color || !!object.remove!==erase || object.replacement || object.instruction!=="Replace the sign") return false;
      press("Cancel preview");
      pending.resolve("` + edited.String() + `");
      if (!pending.signal.aborted || has("Cancel preview")) return false;
      if (erase) get("Guide removal").click();
    }
    return true;
  } finally { overgo.api.post = post; }
})()`)
	check(`(!has("Accept alternate") && (set("Replacement picture","` + still.String() + `"),press("Preview alternate"),true))`)
	settle(`ready() && has("Accept alternate")`)
	layout("object-edit")
	check(`red(pair()[1],32)<10 && red(pair()[0],32)>40 && (press("Discard alternate"),!get("B clip"))`)
	check(`(set("Selection source","` + edited.String() + `"),true)`)
	settle(`!!get("Alternate kind")`)
	check(`(set("Alternate kind","wardrobe"),[...get("Wardrobe editor").options].map(o=>o.value).join(",")===",corners")`)
	check(`(set("Alternate kind","object"),set("Object editor","` + video.Recipe.String() + `"),
  !laneShown(get("Replacement file")) && panel.innerText.includes("each visible keyframe with a box") && laneShown(get("Edit instruction")))`)
	check(`(set("Edit instruction","Replace the sign"),press("Preview alternate"),true)`)
	settle(`ready() && has("Accept alternate")`)
	check(`(set("Edit instruction","Remove the sign"),!has("Accept alternate"))`)
	check(`(set("Selection source","` + still.String() + `"),true)`)
	settle(`!!get("Alternate kind")`)
	check(`(set("Alternate kind","object"),set("Object editor","` + single.Recipe.String() + `"),
  get("Object editor").options.length===3 && !laneShown(get("Replacement file")))`)
	check(`(set("Object editor","` + image.Recipe.String() + `"),set("Edit instruction","Replace the sign"),set("Edit seed",17),
  attachStudio(panel,"Replacement file","image/png","` + base64.StdEncoding.EncodeToString(png) + `"),press("Preview alternate"),true)`)
	settle(`panel.querySelector(".ab-b")?.naturalWidth===80 && has("Accept alternate")`)
	check(`red(panel.querySelector(".ab-b"),10)>245 && red(panel.querySelector(".ab-b"),70)<10`)
	if film().Revision != f.Revision || !slices.Equal(ws.executed, []recipe.Task{recipe.TaskVideoGen, recipe.TaskVideoGen, recipe.TaskImageGen}) {
		t.Fatalf("preview changed the film or ran the wrong editors: %v", ws.executed)
	}
	check(`(press("Accept alternate"),true)`)
	settle(`has("Compare Replace the sign · Library") && has("Compare New sign · Library") && !overgo.errors.length`)
	check(`(press("Delete selection"),true)`)
	settle(`has("Restore mask from Replace the sign")`)
	check(`(press("Restore mask from Replace the sign"),true)`)
	settle(`has("Compare Replace the sign · Library")`)
	check(`(press("Compare Replace the sign · Library"),press("Use saved edit inputs"),
    get("Edit seed").value==="17" && get("Edit instruction").value==="Replace the sign" && !!get("Replacement picture").value)`)
	check(`(async () => {
  const f = await overgo.api.get("/bookstudio/film?film=crossing");
  const {mask,request} = f.production.alternates.find(a => a.name==="Replace the sign").inputs;
  return mask.source===request.source && mask.keys[0].strokes[0].points[1].x===.5 &&
    request.object.instruction==="Replace the sign" && request.object.recipe==="` + image.Recipe.String() + `" && !!request.object.replacement;
})()`)
}

func TestWebUIBrowserBookStudioPerformanceEdits(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "BookStudio fits portraits and clothes to saved video selections in Chromium")
	h, create := studioFixture(t)
	h.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	clip := shotAttachment(t, h, media.MP4MediaType, syntheticPlayableMP4(t, 160, 96, 20, 10))
	png := syntheticSolidPNG(t, 80, 60, color.RGBA{R: 255, A: 255})
	picture := shotAttachment(t, h, media.PNGMediaType, png)
	box := []bookstudio.MaskStroke{{Tool: "box", Points: []bookstudio.MaskPoint{{X: .1, Y: .1}, {X: .9, Y: .9}}}}
	before := testcheck.Must(h.studio.Change(t.Context(), "crossing", func(f *bookstudio.Film) error {
		f.Takes["a"] = []bookstudio.Take{{Clip: clip, Frames: 20}}
		f.Keep["a"] = clip.String()
		f.Made["picture/ines/coat"] = bookstudio.Made{File: picture}
		f.Production.Presenters = []bookstudio.Presenter{
			{ID: "Actor", Portrait: picture, LikenessConsent: true, Framing: "headshot", Layout: "full"},
			{ID: "Ines", Character: "ines", Outfit: "coat", Framing: "bust", Layout: "full"},
			{ID: "Missing", Character: "tomas", Framing: "bust", Layout: "full"},
		}
		f.Production.Selections = []bookstudio.TrackedSelection{
			{Source: clip, Label: "Performance", From: .25, To: .95, Keys: []bookstudio.MaskKeyframe{
				{At: .25, Strokes: box}, {At: .5, Occluded: true}, {At: .75, Strokes: box}}},
			{Source: picture, Label: "Coat", Still: true, To: 1, Keys: []bookstudio.MaskKeyframe{{Strokes: box}}},
		}
		return nil
	}))(t)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Alternate kind"]')`)
	check(`(() => {
  window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
  window.get = label => inputOf(panel,label);
  window.set = (label,value) => choose(get(label),value);
  window.press = name => pressStudio(panel,name);
  window.has = name => [...panel.querySelectorAll("button")].some(b => laneShown(b) && b.textContent===name);
  window.mark = (label,...points) => {
    const canvas = get(label), b = canvas.getBoundingClientRect();
    for (const [x,y] of points) canvas.dispatchEvent(new PointerEvent("pointerdown", {
      clientX:b.left+x*b.width, clientY:b.top+y*b.height
    }));
  };
  window.face = label => mark(label,[.3,.4],[.7,.4],[.5,.65]);
  // The MP4 may start at a nonzero presentation time. Compare decoded
  // samples relative to the first frame, independent of the seek clock.
  const scrub = get("Scrub selection");
  scrub.value = 0;
  scrub.dispatchEvent(new Event("input"));
  window.onFrame = n => {
    const stamp = label => {
      const v = get(label);
      if (!v || v.seeking || v.readyState<2) return NaN;
      const frame = new VideoFrame(v), t = frame.timestamp;
      frame.close();
      return t;
    };
    return stamp("Performance frame")-stamp("Selection picture")===n*100000;
  };
  const post = overgo.api.post;
  window.edits = [];
  overgo.api.post = (path,body,opts) => {
    if (path==="/bookstudio/alternate") edits.push(body);
    return post(path,body,opts);
  };
  return laneShown(get("Person editor"));
})()`)
	check(`(set("Person editor","character"), !laneShown(get("Edited file")) &&
  get("Person editor").selectedOptions[0].textContent==="Frontal portrait overlay" &&
  panel.innerText.includes("2D overlay") && panel.innerText.includes("head turn or profile") &&
  panel.innerText.includes("Missing · it waits for the picture of Tomas") && get("Replacement presenter").options.length===3 && !get("Replacement presenter").innerText.includes("Missing"))`)
	check(`(set("Replacement presenter","Actor"),get("Likeness permission").click(),
  set("Replacement presenter","Ines"),!get("Likeness permission").checked)`)
	settle(`get("Neutral frame")?.value==="5" && get("Replacement portrait")?.naturalWidth===80 && onFrame(5)`)
	for _, viewport := range webuilane.ScreenViewports {
		if findings := testcheck.Must(webuilane.CaptureState(ctx, browser, "", viewport, "character-edit"))(t); len(findings) != 0 {
			t.Errorf("%s: %v", viewport.Name, findings)
		}
	}
	check(`(set("Neutral frame",10),press("Preview alternate"),!edits.length && get("Alternate status").textContent.includes("visible"))`)
	check(`(set("Neutral frame",16),true)`)
	settle(`onFrame(16)`)
	check(`(face("Source points"),face("Portrait points"),press("Preview alternate"),
  !edits.length && get("Alternate status").textContent.includes("permission"))`)
	check(`(get("Likeness permission").click(),get("Undo point · Portrait points").click(),press("Preview alternate"),
  !edits.length && get("Alternate status").textContent.includes("mouth"))`)
	check(`(mark("Portrait points",[.5,.65]),press("Preview alternate"),true)`)
	settle(`has("Accept alternate") && get("B clip")?.readyState>=2`)
	check(`(() => {
  const {source,character:c,candidate,object,wardrobe}=edits[0];
  return source==="` + clip.String() + `" && !candidate && !object && !wardrobe &&
    c.presenter==="Ines" && c.likeness_consent && c.neutral===16 &&
    Math.abs(c.source.left.x-.3)<.01 && Math.abs(c.portrait.mouth.y-.65)<.01;
})()`)
	check(`(get("Likeness permission").click(),!has("Accept alternate") && !get("B clip"))`)
	check(`(set("Alternate kind","wardrobe"), set("Wardrobe editor","corners"),set("Garment picture","` + picture.String() + `"),
  press("Preview alternate"),edits.length===1 && get("Garment pose").options.length===2 &&
  get("Alternate status").textContent.includes("corners"))`)
	settle(`onFrame(5)`)
	check(`(mark("Garment corners",[.1,.1],[.9,.1],[.9,.9],[.1,.9]),set("Garment pose","1"),true)`)
	settle(`onFrame(15)`)
	check(`(mark("Garment corners",[.2,.2],[.8,.2],[.8,.8],[.2,.8]),press("Preview alternate"),true)`)
	settle(`has("Accept alternate") && get("B clip")?.readyState>=2`)
	check(`edits[1].wardrobe.fit.length===2 && Math.abs(edits[1].wardrobe.fit[1][0].x-.2)<.01 &&
  edits[1].wardrobe.garment==="` + picture.String() + `" && !edits[1].character`)
	check(`(set("Wardrobe editor","boxes"),!has("Accept alternate") && !laneShown(get("Garment corners")))`)
	check(`(attachStudio(panel,"Garment file","image/png","` + base64.StdEncoding.EncodeToString(png) + `"),
  set("Alternate name","Red vest"),press("Preview alternate"),true)`)
	settle(`has("Accept alternate") && get("B clip")?.readyState>=2`)
	check(`!edits[2].wardrobe.fit && !!edits[2].wardrobe.garment`)
	film := func() *bookstudio.Film { return testcheck.Must(h.studio.Film(ctx, "crossing"))(t) }
	if film().Revision != before.Revision {
		t.Fatal("preview changed the film")
	}
	check(`(press("Accept alternate"),true)`)
	settle(`has("Compare Red vest · a")`)
	f := film()
	if a := f.Production.Alternates; len(a) != 1 || a[0].Source != clip || a[0].Kind != "wardrobe" || a[0].Shot != "a" ||
		f.Keep["a"] != clip.String() || len(h.config.Workflows.(*nativeMediaWorkspace).executed) != 0 {
		t.Fatalf("unexpected edit or model execution: %+v", a)
	}
	check(`(set("Selection source","` + picture.String() + `"),true)`)
	settle(`!!get("Alternate kind") && !get("Scrub selection")`)
	check(`(!get("Person editor") && (set("Alternate kind","wardrobe"),!get("Wardrobe editor")) &&
  laneShown(get("Edited file")) && !overgo.errors.length)`)
}

func selectionPage(t *testing.T, check, settle func(string), controls string) func() {
	t.Helper()
	return func() {
		t.Helper()
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Selection mask"]')`)
		check(`(() => {
  window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
  window.get = label => inputOf(panel,label);
  window.set = (label,value) => choose(get(label),value);
  window.press = name => pressStudio(panel,name);
  window.has = name => [...panel.querySelectorAll("button")].some(b => laneShown(b) && b.textContent===name);
` + controls + `})()`)
	}
}

func TestWebUIBrowserStudioTrackedEdits(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Studio compares masked replacements on imported footage in Chromium")
	h, _ := studioFixture(t)
	h.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	clip := shotAttachment(t, h, media.MP4MediaType, selectionClip(t))
	other := syntheticPlayableMP4Variant(t, 160, 96, 30, 10, true)
	png := syntheticSolidPNG(t, 80, 60, color.RGBA{G: 255, A: 255})
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	image, video, _ := alternateEditors(t, ws)
	image.Controls[1].Bounds.Default, image.Controls[2].Bounds.Default = 160, 96
	video.Controls[3].Shape.MaxFrames = 36
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?asset="+clip.String())
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('[aria-label="Studio source"] video')`)
	check(`(() => {` + maskControls + `press("Start editing"); return true; })()`)
	settle(`location.hash.startsWith("#bookstudio?film=") && mask()?.width===160`)
	var id string
	testcheck.NoError(t, browser.Evaluate(ctx, `new URLSearchParams(location.hash.split("?")[1]).get("film")`, &id))
	film := func() *bookstudio.Film { return testcheck.Must(h.studio.Film(ctx, id))(t) }
	check(`(stroke("Box",10,38,30,58),scrub(500),stroke("Move",20,48,40,48),
  choose(get("Brush size"),10),stroke("Protect",46,20,46,56),scrub(900),
  stroke("Move",40,48,56,48),stroke("Move foreground",46,48,38,48),
  scrub(1000),press("Mark hidden"),scrub(1500),stroke("Box",70,38,90,58),press("Save selection"),true)`)
	settle(`!!get("Alternate kind")`)
	check(`(() => {
  window.set = (label,value) => choose(get(label),value);
  window.has = name => [...panel.querySelectorAll("button")].some(b => laneShown(b) && b.textContent===name);
  window.pair = () => [get("A clip"),get("B clip")];
  window.ready = () => pair().every(v => v?.readyState>=2 && !v.seeking) && !get("Clip scrub").disabled;
  window.seekPair = n => {
    const scrub = get("Clip scrub");
    scrub.value = n;
    scrub.dispatchEvent(new Event("input"));
    return true;
  };
  window.rgb = (v,x,y) => {
    const c = document.createElement("canvas").getContext("2d");
    c.drawImage(v,0,0);
    return c.getImageData(x,y,1,1).data;
  };
  window.same = (x,y) => {
    const [a,b] = pair().map(v=>rgb(v,x,y));
    return a.every((c,i)=>Math.abs(c-b[i])<5);
  };
  set("Alternate kind","background");
  return get("Alternate kind").value==="background" && panel.innerText.includes("Protect the subject");
})()`)
	before := film()
	check(`(set("Alternate name","Sunset"),attachStudio(panel,"Edited file","video/mp4","` + base64.StdEncoding.EncodeToString(other) + `"),press("Preview alternate"),true)`)
	settle(`ready() && has("Accept alternate")`)
	check(`get("Edit method").textContent==="Background · Aligned take composite" && seekPair(250)`)
	settle(`ready() && Math.abs(pair()[1].currentTime-.75)<.001`)
	check(`rgb(pair()[0],54,48)[0]>200 && same(54,48) && same(42,30) &&
  rgb(pair()[0],42,30)[1]>130 && rgb(pair()[1],120,48)[0]>150 && !same(120,48)`)
	check(`seekPair(400)`)
	settle(`ready() && Math.abs(pair()[1].currentTime-1.2)<.001`)
	check(`same(60,48) && same(120,48) && (press("Accept alternate"),true)`)
	settle(`has("Compare Sunset · Library")`)
	first := film()
	if first.Book.Valid() || first.Production.Footage != clip || len(first.Production.Alternates) != 1 ||
		first.Production.Alternates[0].Kind != "background" || !reflect.DeepEqual(first.Production.Selections, before.Production.Selections) {
		t.Fatal("background edit lost the imported footage or changed its saved subject")
	}
	check(`(set("Alternate kind","wardrobe"),set("Wardrobe editor","boxes"),press("Preview alternate"),
  get("Alternate status").textContent.includes("garment") && !has("Accept alternate"))`)
	check(`(attachStudio(panel,"Garment file","image/png","` + base64.StdEncoding.EncodeToString(png) + `"),true)`)
	settle(`get("Pinned reference")?.naturalWidth===80`)
	check(`get("Pinned reference").getBoundingClientRect().left>=picture().getBoundingClientRect().right &&
  (set("Alternate name","Shirt"),press("Preview alternate"),true)`)
	settle(`ready() && has("Accept alternate")`)
	check(`get("Edit method").textContent==="Garment warp" && seekPair(250)`)
	settle(`ready() && Math.abs(pair()[1].currentTime-.75)<.001`)
	check(`same(42,48) && same(120,48) && !same(54,48) && (press("Accept alternate"),true)`)
	settle(`has("Compare Shirt · Library") && has("Compare Sunset · Library")`)
	both := film()
	if len(both.Production.Alternates) != 2 || !reflect.DeepEqual(both.Production.Alternates[0], first.Production.Alternates[0]) {
		t.Fatal("accepting wardrobe displaced the background take")
	}
	check(`(press("Compare Shirt · Library"),true)`)
	settle(`ready() && get("Pinned reference")?.naturalWidth===80`)
	check(`get("Edit method").textContent==="Garment warp" && (press("Undo the last change"),true)`)
	settle(`has("Compare Sunset · Library") && !has("Compare Shirt · Library")`)
	check(`(press("Compare Sunset · Library"),true)`)
	settle(`ready()`)
	check(`get("Edit method").textContent==="Background · Aligned take composite" && (press("Use saved edit inputs"),
  get("Alternate kind").value==="background" && !!get("Edited take").value) && !overgo.errors.length`)
	if !reflect.DeepEqual(film().Production, first.Production) {
		t.Fatal("undo did not restore the original comparison")
	}
	// The square moves out of the last box. Carry its original red pixels
	// there, without painting over the moving hand or the hidden interval.
	check(`(set("Alternate kind","person"),set("Person editor","hold"),set("Alternate name","Pause"),
  !laneShown(get("Edited file")) && (press("Preview alternate"),true))`)
	settle(`ready() && has("Accept alternate")`)
	check(`get("Edit method").textContent==="Hold tracked region" && seekPair(250)`)
	settle(`ready() && Math.abs(pair()[1].currentTime-.75)<.001`)
	check(`same(42,48) && same(120,48) && seekPair(400)`)
	settle(`ready() && Math.abs(pair()[1].currentTime-1.2)<.001`)
	check(`same(60,48) && seekPair(700)`)
	settle(`ready() && Math.abs(pair()[1].currentTime-2.1)<.001`)
	check(`rgb(pair()[1],80,48)[0]>200 && !same(80,48) && same(105,48) && (press("Accept alternate"),true)`)
	settle(`has("Compare Pause · Library")`)
	check(`(press("Undo the last change"),true)`)
	settle(`has("Compare Sunset · Library") && !has("Compare Pause · Library")`)
	if !reflect.DeepEqual(film().Production, first.Production) || len(ws.executed) != 0 {
		t.Fatal("holding a region ran a model or lost the original edit")
	}
	// A movie imported without a book has no saved cast or presenter card.
	check(`(set("Alternate kind","person"),set("Person editor","character"),set("New presenter name","Visitor"),
  attachStudio(panel,"New portrait","image/png","` + base64.StdEncoding.EncodeToString(png) + `"),
  get("Portrait permission").click(),press("Save portrait"),true)`)
	settle(`!!get("Person editor") && !get("New portrait")`)
	check(`(set("Person editor","character"),set("Replacement presenter","Visitor"),true)`)
	settle(`get("Replacement portrait")?.naturalWidth===80 && !get("Neutral frame").disabled &&
  get("Performance frame").readyState>=2 && !get("Performance frame").seeking`)
	check(`(() => {
  for (const [label,points] of [["Source points",[[15,43],[25,43],[20,53]]],["Portrait points",[[20,20],[60,20],[40,40]]]]) {
    const c=get(label), b=c.getBoundingClientRect();
    for (const [x,y] of points) c.dispatchEvent(new PointerEvent("pointerdown",{
      clientX:b.left+x*b.width/c.width, clientY:b.top+y*b.height/c.height
    }));
  }
  get("Likeness permission").click();
  press("Preview alternate");
  return true;
})()`)
	settle(`ready() && has("Accept alternate")`)
	check(`get("Edit method").textContent==="Frontal portrait overlay" && !same(20,48) && same(120,48)`)
	// The fixture echoes the prepared clip or the reference. Both paths
	// still run the real masking, alignment and encoding operations.
	reference := syntheticSolidPNG(t, 160, 96, color.RGBA{G: 255, A: 255})
	check(`(set("Alternate kind","object"),set("Object editor","` + video.Recipe.String() + `"),
  set("Edit instruction","Replace the sign"),
  attachStudio(panel,"Replacement file","image/png","` + base64.StdEncoding.EncodeToString(reference) + `"),true)`)
	settle(`get("Pinned reference")?.naturalWidth===160`)
	check(`(press("Preview alternate"),true)`)
	settle(`ready() && has("Accept alternate")`)
	check(`get("Edit method").textContent==="Generative replacement" && rgb(pair()[1],20,48)[1]>200 && same(120,48)`)
	check(`(set("Alternate kind","background"),press("Preview alternate"),true)`)
	settle(`ready() && has("Accept alternate")`)
	check(`get("Edit method").textContent==="Background · Generative replacement" &&
  same(20,48) && rgb(pair()[1],120,48)[1]>200`)
	check(`(set("Alternate kind","object"),set("Object editor","` + image.Recipe.String() + `"),press("Preview alternate"),true)`)
	settle(`ready() && has("Accept alternate")`)
	check(`get("Edit method").textContent==="Recoloring · Hue transfer" && !same(20,48) && same(120,48) &&
  (press("Clear replacement"),!get("Pinned reference") && !has("Accept alternate")) && !overgo.errors.length`)
	if !slices.Equal(ws.executed, []recipe.Task{recipe.TaskVideoGen, recipe.TaskVideoGen, recipe.TaskImageGen}) ||
		!reflect.DeepEqual(film().Production.Alternates, first.Production.Alternates) {
		t.Fatalf("preview changed the library or ran the wrong editor: %v", ws.executed)
	}
}
