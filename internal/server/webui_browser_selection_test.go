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
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

// A red square passes a moving hand, then disappears behind a white wall. The blue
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
				// The hand moves left two pixels as the square moves right four.
				if dx := x - (56 - 2*frame); frame >= 5 && frame < 10 && dx >= -3 && dx < 3 &&
					(y >= 20 && y < 52 || y >= 52 && y < 57 && dx%2 == 0) {
					buf[i], buf[w*h+i], buf[2*w*h+i] = 1, .75, .5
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

const maskControls = `  window.panel = document.querySelector('#panel-bookstudio');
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
`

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
		check(`(() => {` + maskControls + `return true; })()`)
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

func TestWebUIBrowserStudioTrackSelection(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Studio tracks imported footage in Chromium")
	root := t.TempDir()
	h := testcheck.Must(New(Config{Repository: overgodbtest.Open(t, root), OvergoDBPath: root}, &fakeGenerator{}))(t)
	defer h.Close()
	clip := shotAttachment(t, h, media.MP4MediaType, selectionClip(t))
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?asset="+clip.String())
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('[aria-label="Studio source"] video')`)
	check(`(() => {` + maskControls + `press("Start editing"); return true; })()`)
	settle(`location.hash.startsWith("#bookstudio?film=") && !!get("Selection source")`)
	check(`get("Selection source").value==="` + clip.String() + `"`)
	settle(`mask()?.width===160 && picture().readyState>=2`)
	var id string
	testcheck.NoError(t, browser.Evaluate(ctx, `new URLSearchParams(location.hash.split("?")[1]).get("film")`, &id))
	check(`panel.innerText.includes("Manual tracking")`)
	check(`(stroke("Box",10,38,30,58),scrub(500),stroke("Move",20,48,40,48),
  choose(get("Brush size"),8),stroke("Protect",46,20,46,56),stroke("Paint",40,48,51,48),
  !marked(46,48) && marked(52,48))`)
	check(`(scrub(900),stroke("Move",40,48,56,48),stroke("Move foreground",46,48,38,48),
  scrub(700),!marked(42,48) && marked(54,48) && marked(60,48) && !marked(24,48))`)
	settle(`!picture().seeking && colour(42,48)[1]>130 && colour(54,48)[1]<50`)
	check(`(get("Show foreground").click(),mask().getContext("2d").getImageData(42,30,1,1).data[0]===255 &&
  (get("Show foreground").click(),!marked(42,30) && !marked(42,48)))`)
	check(`(scrub(1000),press("Mark hidden"),scrub(1500),stroke("Box",70,38,90,58),
  stroke("Erase",75,44),scrub(1200),!marked(68,48))`)
	settle(`!picture().seeking && colour(68,48)[1]>200`)
	check(`(press("Save selection"),true)`)
	saved := `get("Selection source")?.selectedOptions[0]?.text.startsWith("Saved ·") && mask()?.width===160`
	settle(saved)
	testcheck.NoError(t, browser.Reload(ctx))
	settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('[aria-label="Selection mask"]')`)
	check(`(() => {` + maskControls + `window.before = mask().getBoundingClientRect().width; return true; })()`)
	testcheck.NoError(t, browser.Call(ctx, "Emulation.setDeviceMetricsOverride", map[string]any{
		"width": 390, "height": 840, "deviceScaleFactor": 2, "mobile": false,
	}, nil))
	check(`mask().getBoundingClientRect().width!==before && mask().width===160 && mask().height===96 &&
  scrub(1500) && !marked(75,44) && marked(84,48) && scrub(1499) && !marked(84,48) &&
  scrub(700) && !marked(42,48) && marked(54,48) && marked(60,48)`)
	settle(`!picture().seeking && colour(42,48)[1]>130`)
	check(`(press("Clear protection"),marked(42,48) && (press("Remove keyframe"),!marked(42,48)))`)
	check(`(scrub(500),press("Clear protection"),window.edited = mask(),press("Save selection"),true)`)
	settle(saved + ` && mask()!==edited`)
	check(`scrub(500) && marked(46,48) && (window.edited = mask(),press("Undo the last change"),true)`)
	settle(saved + ` && mask()!==edited`)
	check(`scrub(500) && !marked(46,48) && !overgo.errors.length`)
	film := testcheck.Must(h.studio.Film(t.Context(), id))(t)
	if film.Book.Valid() || film.Production.Footage != clip || len(film.Production.Selections) != 1 {
		t.Fatalf("lost standalone footage: %+v", film.Production)
	}
	s := film.Production.Selections[0]
	if s.Source != clip || len(s.Keys) != 5 || !s.Keys[3].Occluded {
		t.Fatalf("wrong source or motion after undo: %+v", s)
	}
	for _, p := range []struct {
		frame, x, y int
		alpha       byte
	}{
		{7, 42, 48, 0}, {7, 54, 48, 255}, {7, 60, 48, 255}, {12, 68, 48, 0}, {15, 75, 44, 0}, {15, 84, 48, 255},
	} {
		if got := s.MaskAt(float64(p.frame)/30, 160, 96).AlphaAt(p.x, p.y).A; got != p.alpha {
			t.Errorf("frame %d at (%d,%d) alpha %d, want %d", p.frame, p.x, p.y, got, p.alpha)
		}
	}
}
