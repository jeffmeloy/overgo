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

func TestWebUIBrowserBookStudioAlternateTakes(t *testing.T) {
	// Serial: studioFixture sets the media root.
	requireWebUILane(t, "BookStudio compares saved edits in Chromium")
	h, create := studioFixture(t)
	h.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	clip := shotAttachment(t, h, media.MP4MediaType, syntheticPlayableMP4(t, 160, 96, 24, 24))
	edited := shotAttachment(t, h, media.MP4MediaType, syntheticPlayableMP4Variant(t, 160, 96, 24, 24, true))
	still := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 80, 60, color.RGBA{B: 255, A: 255}))
	ws := h.config.Workflows.(*nativeMediaWorkspace)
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
	settle(`has("Compare Green coat · a") && has("Compare Green coat · b") && !asset("Visitor")`)
	check(`(async () => {
  const [a,b] = await screens();
  return a.original_clip===b.pictures[0].original && a.clip===b.pictures[0].picture &&
    a.clip===asset("Green coat").value && !get("Apply to all matching shots").checked;
})()`)
	shared := film().Production.Alternates
	if len(shared) != 2 || shared[0].Kind != "wardrobe" || shared[1].Kind != "wardrobe" || shared[0].Picture != shared[1].Picture {
		t.Fatalf("explicit propagation must replace the first use and include the insert: %+v", shared)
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
	settle(`has("Compare Replace the sign · Library") && !asset("New sign") && !overgo.errors.length`)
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
	// Serial: studioFixture sets the media root.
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
