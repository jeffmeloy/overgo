package server

import (
	"fmt"
	"image/color"
	"math"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioSequenceEdit(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "edit a two-speaker sequence in Chromium and decode the exported cut")
	h, _ := studioFixture(t)
	ctx := t.Context()
	const rate = 44100
	const fps = 24
	pcm := make([]float32, 3*rate)
	for i := range pcm {
		// Each quarter second has a distinct tone. The inserted movie and
		// presenter takes have their own unrelated sound, which must be absent.
		pcm[i] = float32(.25 * math.Sin(2*math.Pi*float64((200+40*(i/(rate/4)))*i)/rate))
	}
	wav := func(samples []float32) artifact.ID {
		return shotAttachment(t, h, media.WAVMediaType, testcheck.Must(media.EncodeWAVPCM16(samples, rate))(t))
	}
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	clip := func(filter string) artifact.ID {
		path := filepath.Join(t.TempDir(), "shot.mp4")
		args := []string{"-v", "error", "-f", "lavfi", "-i", "color=s=160x90:r=24:d=1:c=" + filter, "-f", "lavfi", "-i", "sine=f=2200:r=48000:d=1", "-c:v", "libx264", "-c:a", "aac", path}
		testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Path: ffmpeg, Args: args}))(t)
		return shotAttachment(t, h, media.MP4MediaType, testcheck.Must(os.ReadFile(path))(t))
	}
	shots := []artifact.ID{clip("blue"), clip("red"), clip("yellow,drawbox=c=cyan:t=fill:enable='gte(n,12)+eq(n,9)'")}
	insert := clip("white,drawbox=c=black:t=fill:enable='gte(n,9)'")
	first, second := wav(pcm[:rate]), wav(pcm[rate:])
	portrait := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 160, 90, color.RGBA{G: 255, A: 255}))
	p := bookstudio.Production{Mode: "avatar-audio", Recording: first, Footage: insert, Avatar: h.config.Workflows.(*nativeMediaWorkspace).capabilities[3].Recipe.String(),
		Sources: []bookstudio.AudioSource{{Title: "One", Parts: []artifact.ID{first}}, {Title: "Two", Parts: []artifact.ID{second}}},
		Ranges:  []bookstudio.AudioRange{{To: rate, Speaker: "Lee", Text: "Who?"}, {From: rate, To: 2 * rate, Speaker: "Vic", Text: "Me."}, {From: 2 * rate, To: 3 * rate, Speaker: "Lee", Text: "Look here."}},
	}
	for _, name := range []string{"Lee", "Vic"} {
		p.Presenters = append(p.Presenters, bookstudio.Presenter{ID: name, Portrait: portrait, LikenessConsent: true, Layout: "full", Framing: "bust"})
	}
	film := testcheck.Must(h.studio.Create(ctx, bookstudio.Film{Script: bookstudio.Script{Title: "Duet"}, Production: p}, ""))(t)
	state := func() *bookstudio.State { return testcheck.Must(h.studio.State(ctx, film.ID))(t) }
	recorded := state().Recorded
	saved := testcheck.Must(h.studio.Change(ctx, film.ID, func(f *bookstudio.Film) error {
		for i, r := range recorded {
			key := fmt.Sprintf("recording/%d", r.From)
			f.Takes[key] = []bookstudio.Take{{Asked: strings.TrimPrefix(r.TakeKey, key+"/"), Clip: shots[i], Frames: fps}}
			f.Keep[r.TakeKey] = shots[i].String()
		}
		return nil
	}))(t)
	server := httptest.NewServer(h)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=duet")
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('[aria-label="Timeline shot"]')`)
	check(`(() => {
 window.panel = document.querySelector('#panel-bookstudio');
 ` + projectControls + `
 window.get = name => inputOf(panel,name);
 window.set = (name,value) => choose(get(name),value);
 window.btn = name => [...panel.querySelectorAll("button")].find(b => b.textContent===name);
 window.hit = name => { const b=btn(name); if (!b || b.disabled) return false; b.focus(); b.click(); return true; };
 window.order = () => [...get("Timeline shot").options].map(o=>o.value);
 window.scrub = n => {const seek=get("Scrub timeline"); seek.value=n; seek.dispatchEvent(new Event("input"));};
 return laneShown(get("Sequence tracks")) && order().length===3 && hit("Lock sound");
 })()`)
	settle(`btn("Unlock sound") && btn("Move scene").disabled && !btn("Place picture").disabled`)
	check(`(set("Apply picture to","Timeline"),set("Snap to","Frame"),set("Picture in",.749),set("Picture out",1.251),
 set("Insert offset",.125),set("Presenter width (%)",25),set("Cutaway source","` + insert.String() + `"),hit("Place picture"))`)
	settle(`get("Sequence tracks").textContent.includes("Inset 25%") && get("Timeline sound").readyState>0`)
	check(`(scrub(42000),true)`)
	settle(`!get("Cutaway movie").hidden && get("Cutaway movie").readyState>0 && get("Cutaway movie").muted && get("Original picture").muted && !get("Timeline sound").muted`)
	check(`hit("Unlock sound")`)
	settle(`btn("Lock sound") && !btn("Move scene").disabled`)
	check(`(set("Timeline shot","recording/88200"),true)`)
	settle(`get("Timeline sound").readyState>0 && get("Timeline sound").currentTime===1`)
	check(`!!btn("Hold current frame") && hit("Lock picture")`)
	settle(`btn("Unlock picture") && get("Original picture").readyState>=2 && btn("Hold current frame")?.disabled`)
	check(`hit("Unlock picture")`)
	settle(`btn("Lock picture") && get("Timeline sound").currentTime===1`)
	// Hold the cyan frame over part of the yellow opening. The trim below
	// removes the first half of the hold. Slip leaves the insert in place.
	check(`(set("Snap to","Frame"),scrub(5512),hit("Set in") && hit("Set out") &&
		get("Picture in").valueAsNumber===5512/44100 && get("Picture out").valueAsNumber===4/24)`)
	check(`(() => {
		const seek=get("Scrub timeline");
		const step=key=>!seek.dispatchEvent(new KeyboardEvent("keydown",{key,cancelable:true}));
		scrub(42262);
		if (!step("ArrowRight") || seek.value!=="42262" || !hit("Set out") || get("Picture out").valueAsNumber!==1) return false;
		scrub(14700);
		return step("ArrowLeft") && seek.value==="12862" && step("ArrowRight") && seek.value==="14700" &&
			hit("Set out") && get("Picture out").valueAsNumber===16537/44100;
	})()`)
	// Frame 9 is a cyan flash outside the retained edit. Its mark
	// is at 16537.5 samples. Seeking to the integer sample freezes yellow.
	check(`(scrub(16537),true)`)
	settle(`Math.floor(get("Original picture").currentTime*24)===9 && !btn("Hold current frame").disabled`)
	check(`hit("Hold current frame")`)
	settle(`get("Sequence tracks").textContent.includes("Insert") && get("Timeline sound").currentTime===1`)
	check(`(scrub(12000),true)`)
	settle(`panel.querySelector('img[alt="Cutaway"]')?.naturalWidth===160 && btn("Hold current frame").disabled`)
	check(`hit("Undo the last change")`)
	settle(`!get("Sequence tracks").textContent.includes("Insert") && !!btn("Hold current frame")`)
	check(`hit("Redo the last change")`)
	settle(`get("Sequence tracks").textContent.includes("Insert") && get("Timeline sound").currentTime===1`)
	check(`(set("Snap to","Word"),scrub(21900),get("Scrub timeline").value==="22050" && hit("Split at playhead"))`)
	settle(`order().length===4 && get("Scrub timeline").max==="22049"`)
	check(`(set("Snap to","Frame"),set("Picture in",.251),hit("Trim shot"))`)
	settle(`get("Scrub timeline").max==="11024" && get("Timeline sound").currentTime===1.25`)
	check(`(set("Slip seconds",-.25),hit("Slip shot"))`)
	settle(`get("Slip seconds").value==="0" && get("Timeline sound").currentTime===1`)
	check(`(set("Shot caption","Over here."),hit("Save caption"))`)
	settle(`get("Sequence tracks").textContent.includes("Over here.")`)
	check(`hit("Insert copy")`)
	settle(`order().length===5`)
	check(`hit("Undo the last change")`)
	settle(`order().length===4`)
	check(`(set("Snap to","Chapter"),set("Place before","recording/0"),hit("Move scene"))`)
	const moved = `order()[0]==="recording/88200" && order()[1].startsWith("edit/") && order()[2]==="recording/0" && order()[3]==="recording/44100"`
	settle(moved)
	check(`hit("Undo the last change")`)
	settle(`order()[0]==="recording/0" && order()[2]==="recording/88200"`)
	check(`hit("Redo the last change")`)
	settle(moved)
	check(`!overgo.errors.length && hit("Render preview")`)
	settle(`get("Rendered output")?.videoHeight>0`)
	view := state()
	if len(view.Output.Chapters) != 2 || view.Output.Chapters[1].At != 7*rate/4 || !reflect.DeepEqual(saved.Takes, view.Takes) || !reflect.DeepEqual(saved.Keep, view.Keep) || len(h.config.Workflows.(*nativeMediaWorkspace).executed) != 0 {
		t.Fatalf("changed approvals, ran a model or misplaced a chapter: %+v", view.Output)
	}
	dir := filepath.Join(h.studio.Folder, film.ID)
	path := filepath.Join(dir, view.Cut.Film)
	captions := string(testcheck.Must(os.ReadFile(filepath.Join(dir, view.Cut.Subtitles)))(t))
	if !strings.Contains(captions, "00:00:00,000 --> 00:00:00,250\nOver here.") || !strings.Contains(captions, "00:00:01,750 --> 00:00:02,750\nMe.") {
		t.Fatalf("misplaced captions: %s", captions)
	}
	frames := testcheck.Must(media.DecodeVideoFileAt(ctx, path, "", fps, 100, 32, 18))(t)
	if len(frames) != 66 {
		t.Fatalf("decoded %d frames", len(frames))
	}
	for i, frame := range frames {
		// RGB thresholded at half intensity. Inspect the insert and presenter independently.
		rgb := func(x, y int) int {
			r, g, b, _ := frame.At(x, y).RGBA()
			return int(r>>15)*4 + int(g>>15)*2 + int(b>>15)
		}
		want := 4
		switch {
		case i >= 3 && i < 6:
			want = 6
		case i < 18:
			want = 3
		case i < 42:
			want = 1
		}
		back := want
		if i >= 36 && i < 42 {
			back = 7
		} else if i >= 42 && i < 48 {
			back = 0
		}
		if rgb(8, 8) != back || rgb(28, 15) != want {
			t.Fatalf("frame %d background/presenter %d/%d, want %d/%d", i, rgb(8, 8), rgb(28, 15), back, want)
		}
	}
	streams := testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Path: "ffprobe", Args: []string{"-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", path}}))(t)
	if strings.TrimSpace(string(streams)) != "audio" {
		t.Fatalf("want a single audible mix, got %q", streams)
	}
	raw := testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Path: ffmpeg, Args: []string{"-v", "error", "-i", path, "-ac", "1", "-f", "f32le", "pipe:1"}}))(t)
	heard := testcheck.Must(media.DecodeFloat32LE(raw))(t)
	expected := append([]float32{}, pcm[2*rate:9*rate/4]...)
	expected = append(expected, pcm[5*rate/2:]...)
	expected = append(expected, pcm[:2*rate]...)
	if len(heard) < len(expected) || len(heard)-len(expected) >= 1024 {
		t.Fatalf("decoded %d samples, want %d plus AAC padding", len(heard), len(expected))
	}
	for i := range frames {
		start := i * rate / fps
		var residual, energy float64
		for j, v := range expected[start : (i+1)*rate/fps] {
			diff := float64(v - heard[start+j])
			residual += diff * diff
			energy += float64(v * v)
		}
		if !(4*residual < energy) {
			t.Fatalf("audio at sample %d closer to silence or a doubled mix: residual %g energy %g", start, residual, energy)
		}
	}
}
