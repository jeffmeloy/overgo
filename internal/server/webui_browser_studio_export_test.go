package server

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/media"
	"overgo/internal/processcontrol"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioLongExport(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "export a saved movie across chapters and resume in Chromium")
	h, _ := exportMovie(t)
	ctx := t.Context()
	// Hold the job at a durable checkpoint until the page stops it.
	waiting, release := context.WithCancel(ctx)
	defer release()
	changed := h.studio.Changed
	h.studio.Changed = func() {
		changed()
		s, err := h.studio.State(ctx, "crossing")
		if err != nil {
			t.Error(err)
			release()
			return
		}
		if s.Pending != nil && s.Pending.Scope == "production" && s.Run.Running && s.Run.Lines == 1 {
			<-waiting.Done()
		}
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		h.ServeHTTP(w, r)
		if r.URL.Path == "/bookstudio/stop" {
			release()
		}
	}))
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=crossing")
	defer browser.Close()
	open := studioPage(t, check, settle, webuilane.TabBuilt("bookstudio")+` && !!document.querySelector('[aria-label="Timeline shot"]')`, `
			window.set=(name,v)=>choose(get(name),v);
			window.btn=name=>[...panel.querySelectorAll("button")].find(b=>b.textContent===name);
			return !!get("Output range");`)
	open()
	check(`btn("Render preview").disabled && get("Output duration").textContent.includes("Approve shot a")`)
	state := func() *bookstudio.State { return testcheck.Must(h.studio.State(ctx, "crossing"))(t) }
	before := state()
	body := fmt.Sprintf(`{"film":"crossing","output":{"revision":%d,"quality":"final","scope":"production","height":768,"captions":true}}`, before.Revision)
	blocked := serveTestRequest(h, http.MethodPost, "/bookstudio/make", body)
	requireStatus(t, blocked, http.StatusUnprocessableEntity)
	if !strings.Contains(blocked.Body.String(), "shot a") || state().Run.Job != "" || state().Pending != nil {
		t.Fatalf("started work before approval: %s", blocked.Body.String())
	}
	check(`([...panel.querySelectorAll("button")].find(b=>b.textContent.startsWith("Take 1 ·")).click(),press("Keep this take"),true)`)
	settle(`!btn("Render preview").disabled && get("Output chapter").options[1].text.includes("The river")`)
	saved := state()
	const title, shot = 77, 48
	const join = title + shot
	const step = 48000 / 24
	if saved.Output.Samples != 2*join*step || saved.Output.Chapters[1].At != join*step {
		t.Fatalf("title cards missed in %v", saved.Output)
	}
	dir := t.TempDir()
	testcheck.NoError(t, browser.DownloadTo(ctx, dir))
	download := func(name string) string {
		t.Helper()
		check(fmt.Sprintf(`(panel.querySelector('a[download="%s"]').click(),!overgo.errors.length)`, name))
		testcheck.NoError(t, browser.AwaitDownload(ctx, name))
		return filepath.Join(dir, name)
	}
	// Trim the last second of red and first second of blue around the
	// second card. The archive should keep the source in and out points.
	check(`(set("Timeline shot","a"),set("Picture in",1),press("Send selection to output"),get("Output start sample").value==="202000" && get("Output end sample").value==="250000")`)
	check(`(set("Output end sample",452001),btn("Render preview").disabled)`)
	check(`(set("Output end sample",452000),press("Render preview"),true)`)
	settle(`get("Rendered output")?.videoHeight===544 && !btn("Render preview").disabled`)
	preview := download("crossing-selection.mp4")
	shape := testcheck.Must(media.DecodeMP4Shape(testcheck.Must(os.ReadFile(preview))(t)))(t)
	if shape.Frames != join || shape.FPS != 24 || shape.Height != 544 {
		t.Fatalf("preview %+v", shape)
	}
	archive := testcheck.Must(zip.OpenReader(download("crossing-selection.zip")))(t)
	defer archive.Close()
	read := func(name string) string {
		t.Helper()
		in := testcheck.Must(archive.Open(name))(t)
		defer in.Close()
		return string(testcheck.Must(io.ReadAll(in))(t))
	}
	var timeline struct {
		Duration int `xml:"sequence>duration"`
		Shots    []struct {
			Name  string `xml:"name"`
			Start int    `xml:"start"`
			End   int    `xml:"end"`
			In    int    `xml:"in"`
			Out   int    `xml:"out"`
		} `xml:"sequence>media>video>track>clipitem"`
	}
	testcheck.NoError(t, xml.Unmarshal([]byte(read("timeline.xml")), &timeline))
	v := timeline.Shots
	if timeline.Duration != join || len(v) != 2 || v[0].Name != "a.mp4" || v[0].Start != 0 || v[0].End != 24 || v[0].In != 24 || v[0].Out != 48 ||
		v[1].Name != "b.mp4" || v[1].Start != 101 || v[1].End != join || v[1].In != 0 || v[1].Out != 24 || read("clips/a.mp4") == "" || read("clips/b.mp4") == "" {
		t.Fatalf("wrong edit list %+v", timeline)
	}
	if words := read("subtitles.srt"); words != "1\n00:00:00,000 --> 00:00:01,000\nNobody is coming back.\n\n2\n00:00:04,208 --> 00:00:05,208\nThe ferry is here.\n\n" {
		t.Fatalf("wrong selection captions %q", words)
	}
	check(`(set("Output range","chapter"),set("Output chapter",2),set("Output quality","final"),set("Resolution",768),press("Export MP4"),true)`)
	settle(`get("Rendered output")?.videoHeight===768 && !btn("Export MP4").disabled`)
	chapter := state().Cut
	if chapter.Output.From != join*step || chapter.Output.To != 2*join*step || chapter.Seconds != float64(join)/24 {
		t.Fatalf("chapter %+v", chapter)
	}
	if text := string(testcheck.Must(os.ReadFile(download("crossing-chapter.srt")))(t)); text != "1\n00:00:03,208 --> 00:00:05,208\nThe ferry is here.\n\n" {
		t.Fatalf("chapter captions %q", text)
	}
	check(`(set("Output range","production"),press("Export MP4"),true)`)
	settle(`get("Output progress").textContent==="Rendered chapter 1 of 2"`)
	check(`(press("Stop render"),true)`)
	settle(`get("Output progress").textContent==="it was stopped"`)
	stopped := state()
	if stopped.Pending == nil || stopped.Cut.Asked != chapter.Asked {
		t.Fatal("partial output replaced the previous cut")
	}
	home := filepath.Join(h.studio.Folder, "crossing")
	files := testcheck.Must(filepath.Glob(filepath.Join(home, "*.mov")))(t)
	kept := map[string]os.FileInfo{}
	for _, name := range files {
		kept[name] = testcheck.Must(os.Stat(name))(t)
	}
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`get("Output range").value==="production" && get("Output quality").value==="final" && (press("Resume render"),true)`)
	settle(`panel.querySelector('a[download="crossing-production.mp4"]') && get("Rendered output")?.readyState>0 && !btn("Export MP4").disabled`)
	progress := testcheck.Must(h.studio.Progress(ctx, "crossing", 0))(t)
	if len(progress.Said) < 2 || progress.Said[0] != "Reused chapter 1 of 2" || progress.Said[1] != "Reused chapter 2 of 2" {
		t.Fatalf("resume %+v", progress)
	}
	reused := 0
	for name, info := range kept {
		current, err := os.Stat(name)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		testcheck.NoError(t, err)
		if os.SameFile(info, current) {
			reused++
		}
	}
	after := state()
	if reused != 2 || after.Pending != nil || after.Cut.Seconds != float64(2*join)/24 || !reflect.DeepEqual(saved.Takes, after.Takes) || !reflect.DeepEqual(saved.Keep, after.Keep) || len(h.config.Workflows.(*nativeMediaWorkspace).executed) != 0 {
		t.Fatalf("reused %d chapters, changed takes, ran a model or published wrong duration: %+v", reused, after.Cut)
	}
	final := download("crossing-production.mp4")
	path := filepath.Join(home, after.Cut.Film)
	prior := testcheck.Must(os.Stat(path))(t)
	check(`(press("Export MP4"),true)`)
	settle(`get("Output progress").textContent==="Reused MP4" && !btn("Export MP4").disabled`)
	if !os.SameFile(prior, testcheck.Must(os.Stat(path))(t)) {
		t.Fatal("identical export replaced the MP4")
	}
	text := string(testcheck.Must(os.ReadFile(download("crossing-production.srt")))(t))
	if text != "1\n00:00:03,208 --> 00:00:05,208\nNobody is coming back.\n\n2\n00:00:08,417 --> 00:00:10,417\nThe ferry is here.\n\n" {
		t.Fatalf("final captions %q", text)
	}
	decode := func(args ...string) []byte {
		t.Helper()
		return testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Args: append([]string{"-v", "error", "-i", final}, args...)}))(t)
	}
	if embedded := string(decode("-map", "0:s", "-f", "srt", "pipe:1")); embedded != text {
		t.Fatalf("embedded captions %q", embedded)
	}
	frames := testcheck.Must(media.DecodeVideoFileAt(ctx, final, "", 24, 2*join+2, 224, 128))(t)
	if len(frames) != 2*join {
		t.Fatalf("decoded %d frames", len(frames))
	}
	heard := testcheck.Must(media.DecodeFloat32LE(decode("-map", "0:a", "-ac", "1", "-f", "f32le", "pipe:1")))(t)
	if len(heard) < len(frames)*step || len(heard)-len(frames)*step >= 1024 {
		t.Fatalf("decoded %d samples", len(heard))
	}
	for i, frame := range frames {
		r, g, b, _ := frame.At(80, 64).RGBA()
		at := i % join
		if at < title {
			if at == title/2 {
				// One centered line on the second title, two on the first.
				rows := 0
				lit := false
				for y := range 128 {
					row := false
					for x := range 224 {
						v, _, _, _ := frame.At(x, y).RGBA()
						row = row || v > 20000
					}
					if row && !lit {
						rows++
					}
					lit = row
				}
				if rows != 2-i/join {
					t.Fatalf("frame %d has %d title rows", i, rows)
				}
			}
			if at > 0 && at < title-1 {
				for _, sample := range heard[i*step : (i+1)*step] {
					if sample != 0 {
						t.Fatalf("sound leaked into title at %d: %g", i, sample)
					}
				}
			}
			continue
		}
		if at >= title+2 && at < join-2 && (g > 5000 || i < join && r <= b || i >= join && b <= r) {
			t.Fatalf("frame %d RGB %d %d %d", i, r, g, b)
		}
		if at == title+24 {
			var power, dot float64
			for n, sample := range heard[i*step : (i+1)*step] {
				v := float64(sample)
				power += v * v
				dot += v * math.Sin(2*math.Pi*float64(440*(1+i/join)*n)/48000)
			}
			if !(dot*dot > .4*step*power) {
				t.Fatalf("wrong tone or offset at %d power %g dot %g", i, power, dot)
			}
		}
	}
}

func exportMovie(t *testing.T) (*Handler, func(string, int) artifact.ID) {
	t.Helper()
	h, create := studioFixture(t)
	ctx := t.Context()
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	clip := func(colour string, frequency int) artifact.ID {
		path := filepath.Join(t.TempDir(), "take.mp4")
		args := []string{"-v", "error", "-f", "lavfi", "-i", "color=s=224x128:r=24:d=2:c=" + colour,
			"-f", "lavfi", "-i", fmt.Sprintf("sine=f=%d:r=48000:d=2", frequency), "-c:v", "libx264", "-c:a", "aac", path}
		testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Args: args}))(t)
		return shotAttachment(t, h, media.MP4MediaType, testcheck.Must(os.ReadFile(path))(t))
	}
	a, b := clip("red", 440), clip("blue", 880)
	testcheck.Must(h.studio.Change(ctx, "crossing", func(f *bookstudio.Film) error {
		s := &f.Script
		shots := s.Scenes[0].Shots
		shots[0].Beats = shots[0].Beats[:1]
		shots[1].Beats[0].Line = "The ferry is here."
		s.Voices = append(s.Voices, bookstudio.Voice{ID: "tomas", Of: "tomas", Name: "Tomas", Sample: "The ferry is here."})
		s.Chapters = []string{"The bell", "The river"}
		s.Scenes[0].Shots = shots[:1:1]
		s.Scenes = append(s.Scenes, bookstudio.Scene{ID: "sc2", Chapter: 2, Place: "jetty", Shots: shots[1:]})
		f.Takes["a"] = []bookstudio.Take{{Clip: a, Frames: 48}}
		f.Takes["b"] = []bookstudio.Take{{Clip: b, Frames: 48}}
		f.Keep["b"] = b.String()
		return nil
	}))(t)
	return h, clip
}

func TestWebUIBrowserStudioFinishProduction(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "Finish approved shots once across a stop, resume and override")
	h, clip := exportMovie(t)
	ctx := t.Context()
	before := testcheck.Must(h.studio.Change(ctx, "crossing", func(f *bookstudio.Film) error {
		f.Keep["a"] = f.Takes["a"][0].Clip.String()
		return nil
	}))(t)
	a, b := before.Takes["a"][0].Clip, before.Takes["b"][0].Clip
	// Different tones in the processed clips must never replace the mix.
	green, white := clip("lime", 110), clip("white", 220)
	started := make(chan struct{})
	var first, second atomic.Int32
	h.studio.FinishClip = func(job context.Context, e media.ClipEnhancement, fps int) (media.Encoding, func([]byte) ([]byte, media.Encoding, error), error) {
		enc := media.Encoding{Tool: a, Finish: &media.Finish{Scale: 1, Runtime: []artifact.ID{a}}}
		return enc, func([]byte) ([]byte, media.Encoding, error) {
			out := green
			switch e.Source {
			case a:
				if e != (media.ClipEnhancement{Source: a, Denoise: 2}) || fps != 24 || first.Add(1) != 1 {
					t.Errorf("unexpected first finish %+v at %d fps", e, fps)
				}
			case b:
				if e != (media.ClipEnhancement{Source: b, Deblur: 2}) || fps != 24 {
					t.Errorf("unexpected second finish %+v at %d fps", e, fps)
				}
				if second.Add(1) == 1 {
					close(started)
					select {
					case <-job.Done():
						return nil, enc, job.Err()
					case <-ctx.Done():
						return nil, enc, ctx.Err()
					}
				}
				out = white
			default:
				t.Errorf("finished a derivative or unapproved take %v", e.Source)
			}
			content, ok, err := artifact.ReadContent(job, h.config.Repository, out)
			if err != nil || !ok {
				return nil, enc, errors.Join(err, errors.New("missing finished fixture"))
			}
			return content.Data, enc, nil
		}, nil
	}
	server := httptest.NewServer(h)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=crossing")
	defer browser.Close()
	open := studioPage(t, check, settle, webuilane.TabBuilt("bookstudio")+` && !!document.querySelector('[aria-label="Project finish"]')`, `
		window.set=(name,v)=>choose(get(name),v);
		window.rendered=()=>get("Rendered output")?.readyState>0 && ![...panel.querySelectorAll("button")].find(b=>b.textContent==="Render preview").disabled;
		return !!get("Finish shot");`)
	open()
	check(`get("Project finish").value==="none" && (set("Project finish","denoise"),set("Finish shot","b"),set("Shot finish","deblur"),
	  get("Finish estimate").textContent.includes("544") && get("Finish estimate").textContent.includes("1 shot override") && (press("Render preview"),true))`)
	settle(`get("Output progress").textContent==="Finishing take b"`)
	select {
	case <-started:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	check(`(press("Stop render"),true)`)
	settle(`get("Output progress").textContent==="it was stopped"`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`get("Project finish").value==="denoise" && get("Finish shot").value==="b" && get("Shot finish").value==="deblur" && (press("Resume render"),true)`)
	settle(`rendered()`)
	state := func() *bookstudio.State { return testcheck.Must(h.studio.State(ctx, "crossing"))(t) }
	cut := state().Cut
	if cut.Output.Scope != "production" || first.Load() != 1 || second.Load() != 2 {
		t.Fatalf("incomplete finish or lost checkpoint %+v %d/%d", cut, first.Load(), second.Load())
	}
	home := filepath.Join(h.studio.Folder, "crossing")
	decode := func(name string, args ...string) []byte {
		t.Helper()
		return testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Args: append([]string{"-v", "error", "-i", filepath.Join(home, name)}, args...)}))(t)
	}
	sound := func(name string) []byte { return decode(name, "-map", "0:a", "-ac", "1", "-f", "f32le", "pipe:1") }
	original := sound(cut.Film)
	subtitles := decode(cut.Film, "-map", "0:s", "-f", "srt", "pipe:1")
	const join = 77 + 48
	frame := func(name string, i int) (uint32, uint32, uint32) {
		t.Helper()
		frames := testcheck.Must(media.DecodeVideoFileAt(ctx, filepath.Join(home, name), "", 24, 2*join+2, 224, 128))(t)
		if len(frames) != 2*join {
			t.Fatalf("finished %d frames", len(frames))
		}
		r, g, b, _ := frames[i].At(80, 64).RGBA()
		return r, g, b
	}
	if r, g, b := frame(cut.Film, join-24); g <= r || g <= b {
		t.Fatal("first shot missed the project finish")
	}
	if r, _, b := frame(cut.Film, 2*join-24); r < b/2 {
		t.Fatal("second shot missed its override")
	}
	check(`(window.prior=get("Rendered output").src,set("Finish shot","b"),set("Shot finish","none"),press("Render preview"),true)`)
	settle(`rendered() && get("Rendered output").src!==prior`)
	after := state()
	if r, g, b := frame(after.Cut.Film, 2*join-24); b <= r || b <= g {
		t.Fatal("original blue take did not return")
	}
	check(`get("Finish estimate").textContent.includes("Estimated MP4") &&
	  (window.prior=get("Rendered output").src,set("Project finish","none"),set("Finish shot","b"),set("Shot finish",""),press("Render preview"),true)`)
	settle(`rendered() && get("Rendered output").src!==prior`)
	after = state()
	check(`get("Project finish").value==="none" && get("Shot finish").value===""`)
	if r, g, b := frame(after.Cut.Film, join-24); r <= g || r <= b {
		t.Fatal("original red take did not return")
	}
	if !bytes.Equal(original, sound(after.Cut.Film)) || !bytes.Equal(subtitles, decode(after.Cut.Film, "-map", "0:s", "-f", "srt", "pipe:1")) || !bytes.Contains(subtitles, []byte("The ferry is here.")) {
		t.Fatal("finish changed the original mix or captions")
	}
	if !reflect.DeepEqual(before.Keep, after.Keep) || !reflect.DeepEqual(before.Takes, after.Takes) || first.Load() != 1 || second.Load() != 2 || len(h.config.Workflows.(*nativeMediaWorkspace).executed) != 0 {
		t.Fatal("a finish changed approvals, repeated work or generated another take")
	}
}

func TestWebUIBrowserStudioShotBoundaries(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "review and merge a suggested split on an imported cutaway")
	h, clip := exportMovie(t)
	ctx := t.Context()
	insert := clip("green", 250)
	testcheck.Must(h.studio.Change(ctx, "crossing", func(f *bookstudio.Film) error {
		f.Keep["a"] = f.Takes["a"][0].Clip.String()
		f.Production.Cuts = []bookstudio.PictureCut{{Shot: "a", Picture: insert, From: 24000, To: 72000}}
		return nil
	}))(t)
	server := httptest.NewServer(h)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=crossing")
	defer browser.Close()
	studioPage(t, check, settle, webuilane.TabBuilt("bookstudio")+` && !!document.querySelector('[aria-label="Timeline shot"]')`, `
 window.btn=name=>[...panel.querySelectorAll("button")].find(b=>b.textContent===name);
 return !!btn("Find shot boundaries");`)()
	settle(`get("Timeline sound").readyState>0`)
	check(`(press("Find shot boundaries"),true)`)
	settle(`get("Suggested split")?.options.length===2 && get("Scrub timeline").value==="24000"`)
	check(`(press("Before"),true)`)
	settle(`get("Scrub timeline").value==="22000"`)
	check(`(press("After"),true)`)
	settle(`get("Scrub timeline").value==="24000"`)
	check(`(press("Split here"),true)`)
	settle(`get("Timeline shot").options.length===3 && !!btn("Merge with next")`)
	check(`(press("Merge with next"),true)`)
	settle(`get("Timeline shot").options.length===2 && !btn("Merge with next")`)
	after := testcheck.Must(h.studio.State(ctx, "crossing"))(t)
	if len(after.Screens) != 2 || after.Screens[0].Samples != 96000 || len(after.Screens[0].Pictures) != 1 || after.Screens[0].Pictures[0].Picture != insert || after.Screens[0].Pictures[0].From != 24000 {
		t.Fatalf("lost source interval %+v", after.Screens)
	}
}
