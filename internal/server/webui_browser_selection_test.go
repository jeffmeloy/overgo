package server

import (
	"encoding/base64"
	"image/color"
	"net/http"
	"net/http/httptest"
	"testing"

	"overgo/internal/bookstudio"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// A red square moves behind a white foreground obstruction. The blue
// bystander never moves and must never acquire the mask. After the
// reappearance the backdrop cuts to grey, leaving the subject unchanged.
func selectionClip(t *testing.T) []byte {
	t.Helper()
	const w, h = 160, 96
	encoder := testcheck.Must(latentvideo.NewMP4Encoder(t.Context(), testcheck.Must(media.FFmpeg())(t), 10, latentvideo.UnitPixels))(t)
	defer encoder.Close()
	buf := make([]float32, 3*w*h)
	for frame := range 30 {
		clear(buf)
		for y := range h {
			for x := range w {
				i := y*w + x
				if x >= 10+frame*4 && x < 30+frame*4 && y >= 38 && y < 58 {
					buf[i] = 1
				}
				if x >= 12 && x < 32 && y >= 70 && y < 90 {
					buf[2*w*h+i] = 1
				}
				if frame >= 10 && frame < 15 && x >= 40 && x < 90 && y >= 24 && y < 66 {
					buf[i], buf[w*h+i], buf[2*w*h+i] = 1, 1, 1
				}
				if frame >= 23 && buf[i] == 0 && buf[2*w*h+i] == 0 {
					buf[i], buf[w*h+i], buf[2*w*h+i] = .6, .6, .6
				}
			}
		}
		testcheck.NoError(t, encoder.Add(frame, buf, h, w))
	}
	return testcheck.Must(encoder.Finish())(t).Data
}

func TestWebUIBrowserBookStudioTrackedSelection(t *testing.T) {
	// Serial: studioFixture sets the media root.
	requireWebUILane(t, "BookStudio mask review and correction use Chromium")
	h, create := studioFixture(t)
	h.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	clip := selectionClip(t)
	take := shotAttachment(t, h, media.MP4MediaType, clip)
	testcheck.Must(h.studio.Change(t.Context(), "crossing", func(f *bookstudio.Film) error {
		f.Takes["a"] = []bookstudio.Take{{Clip: take, Frames: 30}}
		f.Keep["a"] = take.String()
		return nil
	}))(t)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	open := func() {
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Selection source"]')`)
		check(`(() => {
  window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
  window.get = label => inputOf(panel,label);
  window.press = name => pressStudio(panel,name);
  window.mask = () => get("Selection mask");
  window.picture = () => get("Selection picture");
  window.scrub = ms => {
    const seek = get("Scrub selection");
    seek.value = ms;
    seek.dispatchEvent(new Event("input"));
    return true;
  };
  window.stroke = (tool,x,y,u=x,v=y) => {
    choose(get("Mask tool"),tool);
    const m = mask(), b = m.getBoundingClientRect();
    const event = (type,a,b0) => m.dispatchEvent(new PointerEvent(type,{
      clientX:b.left+a*b.width/m.width,clientY:b.top+b0*b.height/m.height}));
    event("pointerdown",x,y);
    event("pointermove",u,v);
    event("pointerup",u,v);
    return true;
  };
  window.marked = (x,y) => mask().getContext("2d").getImageData(x,y,1,1).data[3] > 128;
  window.colour = (x,y) => {
    const c = document.createElement("canvas").getContext("2d");
    c.drawImage(picture(),0,0);
    return c.getImageData(x,y,1,1).data;
  };
  return true;
})()`)
	}
	open()
	check(`(press("Select in this take"),get("Selection source").value==="` + take.String() + `")`)
	settle(`mask()?.width===160 && picture().readyState>=2`)
	check(`(scrub(200),press("Set selection in"),choose(get("Selection out"),2.6),
  stroke("Box",18,38,38,58),scrub(900),stroke("Move",28,48,56,48),scrub(500),
  marked(40,48) && !marked(20,48) && !marked(22,80))`)
	settle(`!picture().seeking && colour(40,48)[0]>200`)
	review := func() {
		t.Helper()
		testcheck.NoError(t, browser.Call(ctx, "Runtime.evaluate", map[string]any{
			"userGesture": true, "awaitPromise": true,
			"expression": `new Promise(resolve => {
  picture().addEventListener("pause",() => resolve(true),{once:true});
  press("Review selection");
  if (picture().paused) resolve(false);
})`,
		}, nil))
	}
	review()
	settle(`picture().paused && get("Selection status").textContent.includes("Picture changed") &&
  get("Scrub selection").valueAsNumber>=1000 && get("Scrub selection").valueAsNumber<1500`)
	check(`(scrub(1000),press("Mark hidden"),scrub(1500),stroke("Box",70,38,90,58),
  stroke("Erase",74,42),stroke("Paint",89,48,93,48),scrub(2500),stroke("Move",80,48,120,48),
  scrub(2000),true)`)
	check(`marked(100,48)`)
	check(`!marked(94,42)`)
	check(`marked(112,48)`)
	check(`(press("Save selection"),true)`)
	settle(`get("Selection source").selectedOptions[0]?.text.startsWith("Saved ·") && mask()?.width===160`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	settle(`mask()?.width===160 && picture().readyState>=2`)
	check(`get("Selection in").valueAsNumber===0.2 && get("Selection out").valueAsNumber===2.6 &&
  scrub(100) && !marked(28,48) && scrub(500) && marked(40,48) && scrub(1200) &&
  !mask().getContext("2d").getImageData(0,0,160,96).data.some(Boolean)`)
	settle(`!picture().seeking && colour(68,48)[1]>200`)
	check(`scrub(2000) && marked(100,48) && !marked(94,42) && marked(112,48) && !marked(22,80) && !marked(40,48)`)
	settle(`!picture().seeking && colour(100,48)[0]>200 && colour(100,48)[1]<50 && colour(22,80)[2]>200`)
	review()
	check(`picture().paused && get("Selection status").textContent.includes("Picture changed") &&
  get("Scrub selection").valueAsNumber>=2300 && get("Scrub selection").valueAsNumber<2600 && marked(112,48)`)
	for _, viewport := range webuilane.ScreenViewports {
		findings := testcheck.Must(webuilane.CaptureState(ctx, browser, "", viewport, "selection"))(t)
		if len(findings) != 0 {
			t.Errorf("%s: %v", viewport.Name, findings)
		}
	}
	check(`scrub(2600) && !marked(120,48) && !overgo.errors.length`)
	png := syntheticSolidPNG(t, 80, 60, color.RGBA{B: 255, A: 255})
	check(`(attachStudio(panel,"Selection file","image/png","` + base64.StdEncoding.EncodeToString(png) + `"),true)`)
	settle(`mask()?.width===80 && !get("Scrub selection")`)
	check(`(stroke("Paint",20,20,40,20),press("Save selection"),true)`)
	settle(`get("Selection source").selectedOptions[0]?.text.startsWith("Saved ·") && mask()?.width===80 && marked(30,20)`)
	check(`(attachStudio(panel,"Selection file","video/mp4","` + base64.StdEncoding.EncodeToString(clip) + `"),true)`)
	settle(`mask()?.width===160 && scrub(2000) && marked(100,48)`)
	check(`(press("Undo the last change"),true)`)
	settle(`get("Selection source").options.length===2 && mask()?.width===160 && !overgo.errors.length`)
	check(`(async () => {
  const {selections} = (await overgo.api.get("/bookstudio/film?film=crossing")).production;
  return selections.length===1 && selections[0].source==="` + take.String() + `" && selections[0].keys[2].occluded;
})()`)
	f := testcheck.Must(h.studio.Film(t.Context(), "crossing"))(t)
	if f.Keep["a"] != take.String() || len(h.config.Workflows.(*nativeMediaWorkspace).executed) != 0 {
		t.Fatal("reopening or undo lost the selection, changed the approved take or ran a model")
	}
}
