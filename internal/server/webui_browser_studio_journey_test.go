package server

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"image/color"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/evaluation"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/overgodbtest"
	"overgo/internal/processcontrol"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioCrossMediaProject(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "continue and export a saved performance across a Studio restart")
	ctx := t.Context()
	voice := testcheck.Must(os.ReadFile(testcheck.FixturePath(t, "fixtures/pockettts/_go_generated.wav")))(t)
	ffmpeg := testcheck.Must(media.FFmpeg())(t)
	// The saved performance follows the Pocket TTS fixture ("Hello world.").
	// End the streams independently. The last frame extends just beyond the WAV.
	clip := func(filter string, audio ...string) []byte {
		t.Helper()
		path := filepath.Join(t.TempDir(), "take.mp4")
		args := append([]string{"-v", "error", "-f", "lavfi", "-i", "color=s=224x128:r=24:c=" + filter}, audio...)
		args = append(args, "-c:v", "libx264", "-c:a", "aac", path)
		testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Path: ffmpeg, Args: args, Stdin: bytes.NewReader(voice)}))(t)
		return testcheck.Must(os.ReadFile(path))(t)
	}
	portrait := syntheticSolidPNG(t, 224, 128, color.RGBA{R: 255, A: 255})
	h, create, performance := avatarStudioFixture(t, portrait, voice, clip("red,trim=end_frame=25", "-i", "pipe:0"))
	h.config.FFmpegPath = ffmpeg
	alternate := shotAttachment(t, h, media.MP4MediaType, clip("white,trim=end_frame=25", "-i", "pipe:0"))
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	editor := &ws.capabilities[0]
	editor.Controls[1].Bounds = &media.Bounds{Default: 224, Step: 4}
	editor.Controls[2].Bounds = &media.Bounds{Default: 128, Step: 4}
	editor.Controls = append(editor.Controls, media.Control{Name: "reference_1", Type: media.ControlArtifact, Media: "image"})
	source := shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 224, 128, color.RGBA{B: 255, A: 255}))
	variation := ws.completion[recipe.TaskImageGen].Outputs[0]
	video := func(filter string) artifact.ID {
		return shotAttachment(t, h, media.MP4MediaType, clip(filter+",trim=end_frame=124", "-f", "lavfi", "-i", "sine=f=500:r=48000,atrim=end_sample=248000"))
	}
	// A repeated blue lead-in makes the continuation's source offset visible.
	first, next := video("blue"), video("blue,drawbox=c=yellow:t=fill:enable='gte(n,22)'")
	tail := testcheck.Must(h3TailContract.OwnedContentBytes([]byte("river")))(t)
	end := testcheck.Must(h3TailContract.OwnedContentBytes([]byte("shore")))(t)
	drift := testcheck.Must(artifact.JSONContent(h3DriftContract, [2][24]float32{{1}, {2}}))(t)
	testcheck.Must(h.repository.Commit(ctx, artifact.Batch{Key: "journey/ends", Contents: []artifact.Content{tail, end, drift}}))(t)
	ws.answer = func(c WorkflowCapability, input json.RawMessage) (operation.Completion, bool) {
		if c.Task == recipe.TaskVideoGen {
			var r latentvideo.Ref2VAShot
			testcheck.NoError(t, json.Unmarshal(input, &r))
			made := ws.completion[c.Task]
			if r.Prompt == "Look away" {
				made.Outputs = []artifact.ID{alternate}
			} else if r.Continuation.Valid() {
				made.Outputs = []artifact.ID{next, end.Descriptor.ID}
			} else if r.Video.Valid() {
				made.Outputs = []artifact.ID{first, tail.Descriptor.ID, drift.Descriptor.ID}
			}
			return made, true
		}
		req := testcheck.Must(artifact.JSONContent(artifact.DocumentContract{Kind: artifact.KindFile, MediaType: artifact.JSONMediaType, Schema: "overgo.image-input.v1"}, input))(t)
		run := testcheck.Must(runrecord.NewRunWithRequest(c.Recipe, runrecord.OutcomeSucceeded, []artifact.ID{source, req.Descriptor.ID}, req.Descriptor.ID, []artifact.ID{variation}, ""))(t)
		batch := testcheck.Must(run.Batch("journey/image"))(t)
		batch.Contents = append(batch.Contents, req)
		testcheck.Must(artifact.Publish(ctx, h.config.Repository, batch))(t)
		return operation.Completion{Run: run.ID, Outputs: run.Outputs}, true
	}

	// Import a one-line script through New Project. Make and approve every take in the editor.
	var movie struct{ Script bookstudio.Script }
	testcheck.NoError(t, json.Unmarshal([]byte(create), &movie))
	scene := &movie.Script.Scenes[0]
	scene.Shots = scene.Shots[:1]
	shot := &scene.Shots[0]
	shot.DriveSpeech = true
	shot.Beats = shot.Beats[:1]
	shot.Beats[0].Line = "Hello world."
	script := string(testcheck.Must(json.Marshal(movie.Script))(t))
	state := func() *bookstudio.State { return testcheck.Must(h.studio.State(ctx, "crossing"))(t) }
	const controls = `(() => {` + maskControls + `
	window.btn = name => [...panel.querySelectorAll("button")].find(b=>(b.textContent===name || b.textContent.startsWith(name+" · ")) && laneShown(b));
	window.hit = name => { const b=btn(name); if (!b || b.disabled) return false; b.focus(); b.click(); return true; };
	window.set = (name,value) => choose(get(name),value);
	window.fold = title => [...panel.querySelectorAll("summary")].find(s=>s.textContent===title).click();
	return true;
	})()`
	footage := syntheticPlayableMP4(t, 160, 96, 24, 24)
	var projectLink, generationLink string
	func() {
		server := httptest.NewServer(h)
		defer server.Close()
		_, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
		defer browser.Close()
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Start with"]')`)
		check(controls)
		check(`(set("Start with","script"),set("Title","Crossing"),set("Script JSON",JSON.stringify(` + script + `)),hit("Create project"))`)
		settle(`project()?.value==="crossing" && !!btn("Make only this shot")`)
		check(`(fold("Image variations"),true)`)
		settle(`!!panel.querySelector('[data-setting=reference_1] [data-id="` + source.String() + `"]')`)
		check(`(() => {
		  const canvas=get("Image variations");
		  const more=canvas.querySelector(".advanced-controls");
		  if(more) more.open=true;
		  const source=canvas.querySelector('[data-setting=reference_1] [data-id="` + source.String() + `"]');
		  if(!laneShown(source)) return false;
		  source.click();
		  choose(canvas.querySelector('[data-setting=prompt] textarea, [data-setting=prompt] input'),"red coat");
		  return hit("Run");
		})()`)
		settle(`get("Variation")?.value==="` + variation.String() + `"`)
		testcheck.NoError(t, browser.Evaluate(ctx, `get("Image variations").querySelector(".run-link").hash`, &generationLink))
		testcheck.NoError(t, browser.Evaluate(ctx, `location.hash`, &projectLink))
		check(`hit("Use as project image")`)
		settle(`get("Selection source")?.value==="` + variation.String() + `" && !!mask()`)
		check(`(set("Character picture","picture/ines/coat"),hit("Use as character"))`)
		settle(`panel.querySelector('img[alt="Ines, coat"]')?.naturalWidth===224`)
		check(`(fold("What happens in the shot"),!!get("beat 1").querySelector('input[type="file"]'))`)
		check(`(attachStudio(get("beat 1"),"Your own recording","audio/wav","` + base64.StdEncoding.EncodeToString(voice) + `"),true)`)
		settle(`get("beat 1").querySelector("audio")?.readyState>0`)
		check(`hit("Make only this shot")`)
		settle(`get("shot a")?.readyState>0 && !statusOfFilm().includes("Being made")`)
		check(`(() => {
		  const prompt=get("Branch prompt");
		  prompt.value="Look away"; prompt.dispatchEvent(new Event("input"));
		  return hit("Rewrite prompt");
		})()`)
		settle(`!!btn("Compare takes") && !statusOfFilm().includes("Being made")`)
		check(`hit("Take 1 · 25 frames") && hit("Keep this take")`)
		settle(`!!btn("Let BookStudio choose the take")`)
		check(`(fold("Project Settings"),attachStudio(btn("Save settings").closest("details"),"Footage","video/mp4","` + base64.StdEncoding.EncodeToString(footage) + `"),hit("Save settings"))`)
		settle(`get("Source footage")?.readyState>0`)
		check(`(set("New shot from footage","The river"),set("Shot length",124),hit("Reference restart"))`)
		settle(`!!btn("shot-1 · has a take") && !statusOfFilm().includes("Being made")`)
		check(`hit("shot-1 · has a take") && !!btn("Continue natively") && hit("Keep this take")`)
		settle(`!!btn("Let BookStudio choose the take")`)
	}()
	before := state()
	if projectLink != "#bookstudio?film=crossing" || len(ws.inputs) != 4 || before.Keep["a"] != performance.String() || before.Keep["shot-1"] != first.String() ||
		len(before.Takes["a"]) != 2 || before.Takes["a"][1].Clip != alternate || before.Production.Still != variation || before.Made["picture/ines/coat"].File != variation {
		t.Fatalf("unexpected inputs or approvals: %v %v", ws.executed, before.Keep)
	}
	videoRequest := func(n int) latentvideo.Ref2VAShot {
		t.Helper()
		if n >= len(ws.inputs) {
			t.Fatalf("missing request %d, executed %v", n, ws.executed)
		}
		var r latentvideo.Ref2VAShot
		testcheck.NoError(t, json.Unmarshal(ws.inputs[n], &r))
		testcheck.NoError(t, r.Validate())
		return r
	}
	var image struct {
		Source artifact.ID `json:"reference_1"`
	}
	testcheck.NoError(t, json.Unmarshal(ws.inputs[0], &image))
	lead, other, river := videoRequest(1), videoRequest(2), videoRequest(3)
	if image.Source != source || lead.Picture1 != variation || lead.DrivingAudio != testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, voice))(t) ||
		other.Picture1 != lead.Picture1 || other.DrivingAudio != lead.DrivingAudio || river.Video != testcheck.Must(artifact.IdentifyBytes(artifact.KindFile, footage))(t) || !river.SaveTail {
		t.Fatalf("source lost: %s", ws.inputs)
	}

	// Reopen the store in a fresh server. Interleave another editor's save
	// after the browser has sent the continuation with the reviewed revision.
	testcheck.NoError(t, h.Close())
	testcheck.NoError(t, h.config.Repository.Close())
	h = testcheck.Must(New(Config{FFmpegPath: ffmpeg, Repository: overgodbtest.Open(t, ws.root), OvergoDBPath: ws.root, Workflows: ws}, ws))(t)
	defer h.Close()
	var competing sync.Once
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/bookstudio/make" {
			competing.Do(func() {
				other := serveTestRequest(h, http.MethodPost, "/bookstudio/edit", `{"film":"crossing","at":["script","title"],"was":"Crossing","to":"Ferry"}`)
				if other.Code != http.StatusOK {
					t.Error(other.Body.String())
				}
			})
		}
		h.ServeHTTP(w, r)
	}))
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/"+projectLink)
	defer browser.Close()
	settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('[aria-label="shot a"]')`)
	check(controls)
	check(`project().value==="crossing" && hit("shot-1 · has a take") && !!btn("Let BookStudio choose the take")`)
	const extend = `(set("What happens next","The shore"),choose(inputOf(get("What happens next settings"),"Shot length"),124),hit("Continue natively"))`
	check(extend)
	settle(`get("Media Studio status").textContent.includes("someone changed it meanwhile") && project().selectedOptions[0].text.includes("Ferry") && get("What happens next").value===""`)
	if now := state(); now.Revision != before.Revision+1 || !reflect.DeepEqual(now.Takes, before.Takes) || len(ws.inputs) != 4 {
		t.Fatal("stale continuation changed the movie")
	}
	check(extend)
	settle(`!!btn("shot-2 · has a take") && !statusOfFilm().includes("Being made")`)
	check(`hit("shot-2 · has a take") && hit("Keep this take")`)
	settle(`!!btn("Let BookStudio choose the take") && !btn("Render preview").disabled`)
	shore := videoRequest(4)
	if shore.Continuation != tail.Descriptor.ID || shore.Overlap != 22 || !reflect.DeepEqual(shore.DriftStats, before.Takes["shot-1"][0].Drift) {
		t.Fatalf("wrong continuation: %+v", shore)
	}

	// Mask the left half of the portrait. Keep the edited still in the library
	// and insert it over the middle of the speech, leaving the sound locked.
	check(`hit("Lock sound")`)
	settle(`!!btn("Unlock sound") && btn("Trim shot").disabled && !!mask()`)
	check(`hit("Let BookStudio choose the take")`)
	settle(`get("Media Studio status").textContent.includes("unlock the linked tracks")`)
	check(`stroke("Box",0,0,112,128) && hit("Save selection")`)
	settle(`get("Selection source").selectedOptions[0].text.startsWith("Saved ·") && !!mask()`)
	green := syntheticSolidPNG(t, 224, 128, color.RGBA{G: 255, A: 255})
	check(`(set("Object editor",""),set("Alternate name","Signal"),laneShown(get("Edited file")) &&
	  (attachStudio(panel,"Edited file","image/png","` + base64.StdEncoding.EncodeToString(green) + `"),hit("Preview alternate")))`)
	settle(`panel.querySelector(".ab-b")?.naturalWidth===224`)
	check(`hit("Accept alternate")`)
	settle(`!!btn("Compare Signal · Library")`)
	check(`(() => {
	  set("Timeline shot","a");
	  const edited=[...get("Cutaway source").options].find(o=>o.text.startsWith("Signal ·"));
	  set("Cutaway source",edited.value);set("Picture in",.25);set("Picture out",.75);
	  return hit("Place picture");
	})()`)
	settle(`get("Sequence tracks").textContent.includes("Insert")`)
	check(`hit("Lock picture")`)
	settle(`!!btn("Unlock picture") && !!btn("Unlock sound") && btn("Restore original picture").disabled`)
	check(`(set("Output range","production"),set("Output quality","final"),hit("Export MP4"))`)
	settle(`get("Rendered output")?.readyState>0 && !btn("Export MP4").disabled`)
	final := state()
	p := final.Production
	if final.Script.Title != "Ferry" || len(final.Script.Scenes) != 2 || len(final.Screens) != 3 ||
		final.Keep["a"] != performance.String() || final.Keep["shot-1"] != first.String() || final.Keep["shot-2"] != next.String() ||
		final.Takes["shot-2"][0].Parent != first || final.Takes["shot-2"][0].Tail != end.Descriptor.ID {
		t.Fatalf("lost a scene, edit or approved take: %s %+v %+v", final.Script.Title, final.Keep, final.Screens)
	}
	if !p.Locks.Sound || !p.Locks.Picture || len(p.Alternates) != 1 || p.Alternates[0].Source != variation ||
		len(p.Cuts) != 1 || p.Cuts[0].Shot != "a" || p.Cuts[0].Picture != p.Alternates[0].Picture {
		t.Fatalf("wrong cutaway or locks: %+v", p)
	}
	dir := t.TempDir()
	testcheck.NoError(t, browser.DownloadTo(ctx, dir))
	const name = "crossing-production.mp4"
	check(`(panel.querySelector('a[download="` + name + `"]').click(),!overgo.errors.length)`)
	testcheck.NoError(t, browser.AwaitDownload(ctx, name))

	// The old Generation result still opens the same picture and restores
	// its input. Following the original project link preserves the finished cut.
	check(`(location.hash="` + generationLink + `",true)`)
	settle(`!!document.querySelector("#panel-runs.active .saved-run button")`)
	check(`new URLSearchParams(document.querySelector(".saved-run .run-link").hash.split("?")[1]).get("output")==="` + variation.String() + `" &&
	  (pressStudio(document.querySelector(".saved-run"),"Edit settings"),true)`)
	settle(`document.querySelector('#panel-generation.active [data-setting=reference_1] input[type=hidden]')?.value==="` + source.String() + `" &&
	  document.querySelector('#panel-generation [data-setting=prompt] textarea, #panel-generation [data-setting=prompt] input')?.value==="red coat"`)
	check(`(location.hash="` + projectLink + `",true)`)
	settle(`laneShown(get("Rendered output")) && project().value==="crossing" && !!btn("Unlock sound") && !!btn("Unlock picture")`)
	if now := state(); now.Revision != final.Revision || now.Cut.Asked != final.Cut.Asked || len(ws.inputs) != 5 {
		t.Fatal("bookmark replay changed the project or ran a model")
	}
	checkJourneyMovie(t, filepath.Join(dir, name), voice)
}

func checkJourneyMovie(t *testing.T, path string, voice []byte) {
	t.Helper()
	ctx := t.Context()
	const total = 25 + 124 + (124 - 22)
	frames := testcheck.Must(media.DecodeVideoFileAt(ctx, path, "", 24, total+1, 56, 32))(t)
	if len(frames) != total {
		t.Fatalf("decoded %d frames, want %d", len(frames), total)
	}
	for i, frame := range frames {
		// Check the dominant channels on both sides of the mask, even
		// through the chapter fades. The first frame is black.
		if i == 0 {
			continue
		}
		for _, x := range []int{14, 42} {
			r, g, b, _ := frame.At(x, 16).RGBA()
			want := r > g+b
			switch {
			case i >= 25+124:
				want = r > b && g > b
			case i >= 25:
				want = b > r+g
			case i >= 6 && i < 18 && x == 14:
				want = g > r+b
			}
			if !want {
				t.Fatalf("frame %d at x=%d RGB %d %d %d", i, x, r, g, b)
			}
		}
	}
	raw := testcheck.Must(processcontrol.Output(ctx, processcontrol.Command{Path: testcheck.Must(media.FFmpeg())(t), Args: []string{"-v", "error", "-i", path, "-ac", "1", "-ar", "24000", "-f", "f32le", "pipe:1"}}))(t)
	heard := testcheck.Must(media.DecodeFloat32LE(raw))(t)
	speech, _, err := media.DecodeAudio(ctx, voice, artifact.MaxContentBytes)
	testcheck.NoError(t, err)
	if len(heard) < total*1000 || len(heard) >= total*1000+512 {
		t.Fatalf("decoded %d samples", len(heard))
	}
	// The original speech must explain more energy than the residual after
	// allowing for the opening fade and overall gain.
	cos := evaluation.Cosine(speech.Samples[6000:18000], heard[6000:18000])
	if !(cos > 0 && 2*cos*cos > 1) {
		t.Fatalf("lost or shifted speech: correlation %.3f", cos)
	}
}
