package server

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/color"
	"image/jpeg"
	"net/http"
	"net/http/httptest"
	"testing"

	"overgo/internal/bookstudio"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioImageMask(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Studio edits a saved still in Chromium")
	root := t.TempDir()
	h := testcheck.Must(New(Config{Repository: overgodbtest.Open(t, root), OvergoDBPath: root}, &fakeGenerator{}))(t)
	defer h.Close()
	// A camera JPEG with orientation 6. Go decodes the stored landscape
	// pixels while the browser normally shows the rotated portrait.
	var photo bytes.Buffer
	testcheck.NoError(t, jpeg.Encode(&photo, image.NewGray(image.Rect(0, 0, 128, 64)), nil))
	exif := "\xff\xe1\x00\x22Exif\x00\x00MM\x00\x2a\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03\x00\x00\x00\x01\x00\x06\x00\x00\x00\x00\x00\x00"
	source := shotAttachment(t, h, "image/jpeg", bytes.Join([][]byte{photo.Bytes()[:2], photo.Bytes()[2:]}, []byte(exif)))
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create",
		`{"title":"Mask","production":{"mode":"movie","still":"`+source.String()+`"}}`), http.StatusOK)
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=mask")
	defer browser.Close()
	testcheck.NoError(t, browser.Call(ctx, "Emulation.setDeviceMetricsOverride", map[string]any{
		"width": 1024, "height": 820, "deviceScaleFactor": 2, "mobile": false,
	}, nil))
	open := func() {
		t.Helper()
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Selection mask"]')`)
		check(`(() => {
  window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
  window.get = label => inputOf(panel,label);
  window.press = name => pressStudio(panel,name);
  window.mask = () => get("Selection mask");
  window.bounds = () => mask().getBoundingClientRect();
  window.alpha = (x,y) => mask().getContext("2d").getImageData(x,y,1,1).data[3];
  window.drag = (tool,x,y,u=x,v=y) => {
    choose(get("Mask tool"),tool);
    const b = bounds();
    const fire = (type,a,c) => mask().dispatchEvent(new PointerEvent(type,
      {clientX:b.left+a*b.width,clientY:b.top+c*b.height}));
    fire("pointerdown",x,y);
    fire("pointermove",u,v);
    fire("pointerup",u,v);
  };
  return get("Selection source").value === "` + source.String() + `" && devicePixelRatio === 2;
})()`)
	}
	open()
	check(`mask().width===128 && mask().height===64 && bounds().width!==128`)
	check(`(() => {
  const before = bounds();
  choose(get("Mask zoom"),150);
  const zoomed = bounds();
  drag("Pan",.5,.5,.5625,.4375);
  const b = bounds(), img = get("Selection picture").getBoundingClientRect();
  return zoomed.width===1.5*before.width && b.left>zoomed.left && b.top<zoomed.top &&
    b.left===img.left && b.top===img.top && b.width===img.width && b.height===img.height;
})()`)
	// Clockwise quarter turn maps (u,v) on screen to (v,1-u) on disk.
	check(`(drag("Box",.75,.25,.25,.75), choose(get("Brush size"),12),
  drag("Erase",.5,.5), drag("Paint",.5,.1875),
  alpha(64,32)===0 && alpha(24,32)===255 && alpha(40,32)===255 && !alpha(31,20))`)
	check(`(press("Clear mask"),!alpha(40,32) && (press("Undo mask edit"),alpha(40,32)===255))`)
	check(`(get("Show protected area").click(),alpha(64,32)===255 && !alpha(40,32))`)
	check(`(get("Show protected area").click(),press("Invert mask"),choose(get("Feather radius"),2),true)`)
	const result = `alpha(64,32)===255 && !alpha(24,32) && !alpha(45,32) &&
  alpha(31,20)===153 && alpha(32,20)===102 && alpha(44,16)===102`
	check(result)
	ref := syntheticSolidPNG(t, 48, 32, color.RGBA{B: 255, A: 255})
	check(`(attachStudio(panel,"Replacement reference","image/png","` + base64.StdEncoding.EncodeToString(ref) + `"),true)`)
	const together = `panel.querySelector('img[alt="Replacement reference"]')?.naturalWidth===48 &&
  panel.querySelector('img[alt="Replacement reference"]').getBoundingClientRect().left >= get("Selection picture").parentElement.getBoundingClientRect().right`
	settle(together)
	check(`(press("Save selection"),true)`)
	settle(`get("Selection source").selectedOptions[0]?.text.startsWith("Saved ·") && !!mask()`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	settle(together)
	check(`!!get("Replacement picture").value && get("Feather radius").valueAsNumber===2 && ` + result)
	film := testcheck.Must(h.studio.Film(t.Context(), "mask"))(t)
	s := film.Production.Selections[0]
	strokes := s.Keys[0].Strokes
	if s.Source != source || !s.Still || len(strokes) != 3 || strokes[0].Points[0] != (bookstudio.MaskPoint{X: .25, Y: .25}) ||
		strokes[0].Points[1] != (bookstudio.MaskPoint{X: .75, Y: .75}) || strokes[1].Points[0] != (bookstudio.MaskPoint{X: .5, Y: .5}) ||
		strokes[2].Points[0] != (bookstudio.MaskPoint{X: .1875, Y: .5}) {
		t.Fatalf("saved in display coordinates: %+v", s)
	}
	mask := s.MaskAt(0, 128, 64)
	for point, want := range map[image.Point]byte{{64, 32}: 255, {24, 32}: 0, {45, 32}: 0, {31, 20}: 153, {32, 20}: 102, {44, 16}: 102} {
		if got := mask.AlphaAt(point.X, point.Y).A; got != want {
			t.Errorf("source mask at %v = %d, want %d", point, got, want)
		}
	}
	// Keep the old editor active while another caller crops the project.
	check(`(press("Invert mask"),get("Mask tool").focus(),true)`)
	crop := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 96, 64, color.RGBA{A: 255}))
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/edit",
		`{"film":"mask","at":["production","still"],"was":"`+source.String()+`","to":"`+crop.String()+`"}`), http.StatusOK)
	check(`(press("Save selection"),true)`)
	settle(`get("BookStudio's answer").textContent.includes("someone changed it meanwhile")`)
	check(`(document.activeElement.blur(),true)`)
	settle(`get("Selection source").value==="` + crop.String() + `" && mask()?.width===96 && !alpha(64,32) && !overgo.errors.length`)
	// On plain HTTP the original remains editable in stored orientation.
	check(`(delete window.VideoFrame,choose(get("Selection source"),"` + source.String() + `"),true)`)
	settle(`mask()?.width===128 && mask().height===64 && bounds().width===2*bounds().height && ` + result)
}
