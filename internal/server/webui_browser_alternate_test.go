package server

import (
	"encoding/base64"
	"image/color"
	"net/http"
	"net/http/httptest"
	"testing"

	"overgo/internal/bookstudio"
	"overgo/internal/media"
	"overgo/internal/testcheck"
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
		}
		return nil
	}))(t)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	open := func() {
		t.Helper()
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Selection mask"]')`)
		check(`(() => {
  window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
  window.get = label => inputOf(panel,label);
  window.set = (label,value) => choose(get(label),value);
  window.press = name => pressStudio(panel,name);
  window.has = name => [...panel.querySelectorAll("button")].some(b => laneShown(b) && b.textContent===name);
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
})()`)
	}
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
	for _, viewport := range webuilane.ScreenViewports {
		findings := testcheck.Must(webuilane.CaptureState(ctx, browser, "", viewport, "alternate"))(t)
		if len(findings) != 0 {
			t.Errorf("%s: %v", viewport.Name, findings)
		}
	}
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
  const [a,b] = await screens();
  return a.original_clip===a.sound && a.clip===asset("Visitor").value &&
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
	settle(`!!asset("Visitor") && !overgo.errors.length`)
	f := film()
	if len(f.Production.Alternates) != 2 || f.Keep["a"] != clip.String() || f.Keep["b"] != edited.String() ||
		f.Production.Cuts[0].Picture != clip || len(h.config.Workflows.(*nativeMediaWorkspace).executed) != 0 {
		t.Fatal("accepting a library result disturbed the original film or started a model")
	}
	for _, a := range f.Production.Alternates {
		if a != first[0] && (a.Source != still || a.Kind != "object" || a.Name != "New sign" || a.Shot != "") {
			t.Fatalf("unexpected library result: %+v", a)
		}
	}
}
