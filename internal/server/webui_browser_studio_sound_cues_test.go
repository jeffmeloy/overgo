package server

import (
	"image/color"
	"math"
	"math/rand/v2"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"testing"

	"overgo/internal/bookstudio"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioSoundCues(t *testing.T) {
	// Serial: studioFixture sets the data root for FFmpeg.
	requireWebUILane(t, "review a synthetic drum hit in Chromium and decode the cutaway")
	h, _ := studioFixture(t)
	ctx := t.Context()
	const rate = 48000
	// Quiet room noise, one unpitched drum strike, then digital silence.
	pcm := make([]float32, 2*rate)
	noise := rand.New(rand.NewPCG(17, 23))
	for i := range pcm[:rate] {
		level := .002
		if i >= rate/2 && i < 3*rate/4 {
			level += .9 * math.Exp(-float64(i-rate/2)/(rate/10))
		}
		pcm[i] = float32(level * (2*noise.Float64() - 1))
	}
	mix := shotAttachment(t, h, media.WAVMediaType, testcheck.Must(media.EncodeWAVPCM16(pcm, rate))(t))
	still := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 160, 90, color.RGBA{G: 255, A: 255}))
	film := testcheck.Must(h.studio.Create(ctx, bookstudio.Film{Script: bookstudio.Script{Title: "Room"},
		Production: bookstudio.Production{Mode: "avatar-audio", Recording: mix, Still: still}}, ""))(t)
	state := func() *bookstudio.State { return testcheck.Must(h.studio.State(ctx, film.ID))(t) }
	server := httptest.NewServer(h)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=room")
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('[aria-label="Recording waveform"]')`)
	check(`(() => {
 window.panel = document.querySelector('#panel-bookstudio');
 ` + projectControls + `
 window.get = name => inputOf(panel,name);
 window.set = (name,value) => choose(get(name),value);
 window.btn = name => [...panel.querySelectorAll("button")].find(b => b.textContent===name);
 window.hit = name => { const b=btn(name); if (!b || b.disabled) return false; b.focus(); b.click(); return true; };
 window.picture = () => panel.querySelector('img[alt="Cutaway"]');
 return !get("Sound cue") && !get("Active presenter") && hit("Render preview");
 })()`)
	settle(`get("Rendered output")?.videoHeight>0`)
	decode := func(path string) []float32 {
		t.Helper()
		raw := testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t),
			Args: []string{"-v", "error", "-i", path, "-ac", "1", "-f", "f32le", "pipe:1"}}))(t)
		return testcheck.Must(media.DecodeFloat32LE(raw))(t)
	}
	original := state()
	reference := decode(filepath.Join(h.studio.Folder, film.ID, original.Cut.Film))
	check(`(window.originalRender = get("Rendered output").src, hit("Suggest sound cues"))`)
	settle(`get("Sound cue")?.options.length===1 && get("Cue time").valueAsNumber===.5 && get("Timeline sound").readyState>0`)
	check(`get("Cue intensity").valueAsNumber>50 && (set("Cutaway source","` + still.String() + `"),
 set("Cue time",.625),set("Cue intensity",40),hit("Preview cue"))`)
	settle(`picture()?.naturalWidth>0 && !picture().hidden && picture().style.filter==="brightness(40%)" && get("Timeline sound").currentTime===.625`)
	if view := state(); view.Revision != original.Revision || len(view.Production.Cuts) != 0 {
		t.Fatal("preview changed the project")
	}
	check(`hit("Save cue")`)
	settle(`get("Sequence tracks").textContent.includes("Cue 40%") && btn("Lock cue")`)
	check(`hit("Lock cue")`)
	settle(`btn("Unlock cue") && get("Cue time").disabled && get("Cue intensity").disabled && btn("Remove cue").disabled`)
	check(`hit("Suggest sound cues")`)
	settle(`get("Sound cue status").textContent.includes("0 new") && get("Sound cue").options.length===1 && get("Cue time").valueAsNumber===.625`)
	check(`!overgo.errors.length && hit("Render preview")`)
	settle(`get("Rendered output")?.videoHeight>0 && get("Rendered output").src !== originalRender`)
	view := state()
	if len(view.Recorded)+len(view.Takes)+len(view.Production.Ranges)+len(h.config.Workflows.(*nativeMediaWorkspace).executed) != 0 ||
		view.Cut.Subtitles != "" || view.Soundtrack.Mix[0].File != mix || view.Output.Samples != len(pcm) || len(view.Screens) != 1 ||
		view.Screens[0].Caption != "" || view.Screens[0].Clip.Valid() || len(view.Screens[0].Pictures) != 1 {
		t.Fatalf("changed the mix, added a performance or lost a cue: %+v", view.Screens)
	}
	c := view.Screens[0].Pictures[0]
	if c.Picture != still || c.From != 5*rate/8 || c.To != 7*rate/8 {
		t.Fatalf("unexpected cutaway: %+v", c)
	}
	path := filepath.Join(h.studio.Folder, film.ID, view.Cut.Film)
	frames := testcheck.Must(media.DecodeVideoFileAt(ctx, path, "", 24, 60, 32, 18))(t)
	if len(frames) != 48 {
		t.Fatalf("got %d frames", len(frames))
	}
	for i, frame := range frames {
		_, green, _, _ := frame.At(16, 9).RGBA()
		want := 0
		if i >= 15 && i < 21 {
			want = 102 // 40% of green
		}
		if math.Abs(float64(int(green>>8)-want)) > 5 {
			t.Fatalf("frame %d green %d, want %d", i, green>>8, want)
		}
	}
	// Compare decoded samples with the same render before the picture
	// edit. Check that the reference itself has the attack in the expected
	// video frame and a silent tail after AAC block overlap.
	heard := decode(path)
	if len(heard) < len(pcm) || len(heard)-len(pcm) >= 1024 || !slices.Equal(heard, reference) {
		t.Fatalf("the cue changed the sound (%d samples, reference %d)", len(heard), len(reference))
	}
	peak := 0
	for i, sample := range heard {
		if math.Abs(float64(sample)) > math.Abs(float64(heard[peak])) {
			peak = i
		}
		if i >= 3*rate/2 && sample != 0 {
			t.Fatalf("sound continued into silence at %d", i)
		}
	}
	if peak/(rate/24) != 12 || heard[peak] == 0 {
		t.Fatalf("expected the drum at half a second, peak at sample %d", peak)
	}
}
