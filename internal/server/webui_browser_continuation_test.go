package server

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"sync"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/bookstudio"
	"overgo/internal/latentvideo"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioContinuation(t *testing.T) {
	// Serial: studioFixture sets the media root.
	requireWebUILane(t, "Studio extends saved video in Chromium")
	h, _ := studioFixture(t)
	h.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	// Stand in only for model execution. The generation route must associate
	// each saved tail with its own clip and return drift only on the first hop.
	tails := []artifact.Content{
		testcheck.Must(h3TailContract.OwnedContentBytes([]byte("first end")))(t),
		testcheck.Must(h3TailContract.OwnedContentBytes([]byte("second end")))(t),
	}
	drift := testcheck.Must(artifact.JSONContent(h3DriftContract, [2][24]float32{{1}, {2}}))(t)
	testcheck.Must(h.repository.Commit(t.Context(), artifact.Batch{Key: "studio/ends", Contents: append(tails, drift)}))(t)
	answer := ws.answer
	ws.answer = func(c WorkflowCapability, input json.RawMessage) (operation.Completion, bool) {
		var request latentvideo.Ref2VAShot
		testcheck.NoError(t, json.Unmarshal(input, &request))
		testcheck.NoError(t, request.Validate())
		made, ok := answer(c, input)
		if request.SaveTail {
			if request.Continuation.Valid() {
				made.Outputs = append(made.Outputs, tails[1].Descriptor.ID)
			} else {
				made.Outputs = append(made.Outputs, tails[0].Descriptor.ID, drift.Descriptor.ID)
			}
		}
		return made, ok
	}
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	open := studioPage(t, check, settle, webuilane.TabBuilt("bookstudio")+` && !!document.querySelector('#panel-bookstudio [aria-label="Start with"]')`, `
  window.nextShot = () => inputOf(panel, "What happens next") || inputOf(panel, "New shot from footage");
  window.clipForm = () => nextShot().closest('[role="group"]');
  window.start = (words, frames, action) => {
    nextShot().value = words;
    choose(inputOf(clipForm(), "Shot length"), String(frames));
    pressStudio(clipForm(), action);
    return true;
  };
  return true;`)
	open()
	clip := syntheticPlayableMP4(t, 160, 96, 24, 24)
	check(`(() => {
  const form = inputOf(panel, 'Start with').closest("details");
  choose(inputOf(form, 'Start with'), 'footage');
  inputOf(form, 'Title').value = 'Crossing';
  attachStudio(form, 'Footage', 'video/mp4', '` + base64.StdEncoding.EncodeToString(clip) + `');
  pressStudio(form, 'Create project');
  return true;
})()`)
	settle(`inputOf(panel, "Source footage")?.readyState > 0`)
	check(`!!nextShot() && clipForm().textContent.includes("Reference restart") && !clipForm().textContent.includes("Continue natively")`)
	check(`start("The ferry sets out", 124, "Reference restart")`)
	settle(`!!inputOf(panel, "shot shot-1") && !statusOfFilm().includes("Being made")`)
	state := func() *bookstudio.State {
		t.Helper()
		return testcheck.Must(h.studio.State(t.Context(), "crossing"))(t)
	}
	first := state()
	original := first.Takes["shot-1"][0]
	read := func(n int) latentvideo.Ref2VAShot {
		t.Helper()
		var shot latentvideo.Ref2VAShot
		testcheck.NoError(t, json.Unmarshal(ws.inputs[n], &shot))
		return shot
	}
	source := first.Production.Footage
	if shot := read(0); shot.Video != source || !source.Valid() || shot.PlatosKey || shot.Continuation.Valid() || !shot.SaveTail || original.From != 0 || original.Tail != tails[0].Descriptor.ID {
		t.Fatalf("imported clip was not an independent reference: %+v", shot)
	}
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	settle(`!!inputOf(panel, "shot shot-1")`)
	check(`(choose([...panel.querySelectorAll("label.control")].find(l => l.firstChild.textContent === "To frame").querySelector("input"), 100), true)`)
	settle(`clipForm().textContent.includes("before the saved tail") && !clipForm().textContent.includes("Continue natively")`)
	check(`(pressStudio(panel,"Undo the last change"), true)`)
	settle(`clipForm().textContent.includes("Continue natively")`)
	check(`(() => {
  choose(inputOf(clipForm(), "Shot length"), "124");
  return clipForm().textContent.includes("frame 124") && clipForm().textContent.includes("22 repeated") &&
    clipForm().textContent.includes("102 new frames") && clipForm().textContent.includes("4.25 s");
})()`)
	check(`start("The ferry rounds the bend", 124, "Continue natively")`)
	settle(`panel.textContent.includes("shot-2 · has a take") && !statusOfFilm().includes("Being made")`)
	second := state()
	continued := second.Takes["shot-2"][0]
	if shot := read(1); shot.Video.Valid() || shot.Continuation != original.Tail || !reflect.DeepEqual(shot.DriftStats, original.Drift) ||
		shot.Overlap != 22 || !shot.SaveTail || shot.Prompt != "The ferry rounds the bend" || continued.Tail != tails[1].Descriptor.ID ||
		continued.Parent != original.Clip || !reflect.DeepEqual(continued.Drift, original.Drift) || !reflect.DeepEqual(second.Takes["shot-1"][0], original) {
		t.Fatalf("native continuation changed its source or lost state: %+v %+v", shot, continued)
	}
	a, b := second.Screens[0], second.Screens[1]
	if b.At != a.At+a.Samples || b.Offset*24 != b.Rate*22 || b.SoundOffset != b.Offset || b.Samples*24 != b.Rate*102 {
		t.Fatalf("picture and sound must both skip the repeated boundary: %+v", second.Screens)
	}
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/edit", `{"film":"crossing","at":["takes","shot-2","0","from"],"was":22,"to":0}`), http.StatusUnprocessableEntity)
	check(`clipForm().textContent.includes("Alternate ending for shot-2") && start("A gull flies past", 141, "Continue natively")`)
	check(`(pressStudio(panel, "shot-2 · has a take"), true)`)
	settle(`panel.textContent.includes("Compare takes") && panel.textContent.includes("102 usable frames") && !statusOfFilm().includes("Being made")`)
	alternate := state()
	if len(alternate.Screens) != 2 || alternate.Screens[1].Clip != continued.Clip || alternate.Takes["shot-2"][1].Parent != original.Clip ||
		read(2).Continuation != original.Tail || read(2).Frames != 141 {
		t.Fatal("alternate ending replaced the original or continued the wrong take")
	}
	missing := testcheck.Must(h.studio.Change(t.Context(), "crossing", func(f *bookstudio.Film) error {
		f.Takes["shot-2"][0].Drift = nil
		return nil
	}))(t)
	settle(`clipForm().textContent.includes("missing drift") && !clipForm().textContent.includes("Continue natively")`)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/make", fmt.Sprintf(`{"film":"crossing","shot":"shot-2","extend":{"revision":%d,"take":1,"method":"native","frames":124,"prompt":"Past the bend"}}`, missing.Revision)), http.StatusUnprocessableEntity)
	check(`(choose(inputOf(clipForm(), "Shot quality"), "draft"), clipForm().textContent.includes("cannot save a tail"))`)
	check(`start("Back to shore", 124, "Reference restart")`)
	settle(`panel.textContent.includes("shot-3 · has a take") && !statusOfFilm().includes("Being made")`)
	check(`(pressStudio(panel, "shot-3 · has a take"), clipForm().textContent.includes("Draft") && !clipForm().textContent.includes("Continue natively") && !overgo.errors.length)`)
	final := state()
	if shot := read(3); len(ws.inputs) != 4 || shot.Preset != "draft" || shot.SaveTail || shot.Video != continued.Clip ||
		shot.Continuation.Valid() || shot.Overlap != 0 || shot.DriftStats != nil || final.Production.Footage != source || final.Screens[2].Offset != 0 {
		t.Fatalf("draft restart inherited a continuation or lost the original: %+v", shot)
	}

	check(`(pressStudio(panel,"Refine this draft"),true)`)
	settle(`panel.textContent.includes("Take 2 · 124 frames · final") && !statusOfFilm().includes("Being made")`)
	finished := state()
	draft := final.Takes["shot-3"][0]
	refined := finished.Takes["shot-3"][1]
	if len(ws.inputs) != 5 || read(4).Seed != read(3).Seed || read(4).Prompt != read(3).Prompt || read(4).Video != read(3).Video ||
		!read(4).SaveTail || refined.Parent != draft.Clip || refined.Clip == draft.Clip || finished.Screens[2].Clip != draft.Clip {
		t.Fatal("finishing changed the chosen draft, seed or reference")
	}
}

func TestWebUIBrowserStudioApprovedChain(t *testing.T) {
	// Serial: studioFixture sets the media root.
	requireWebUILane(t, "Studio saves a bounded continuation in Chromium")
	h, _ := studioFixture(t)
	h.config.FFmpegPath = testcheck.Must(media.FFmpeg())(t)
	ws := h.config.Workflows.(*nativeMediaWorkspace)
	post := func(path, body string) *httptest.ResponseRecorder {
		t.Helper()
		return serveTestRequest(h, http.MethodPost, "/bookstudio/"+path, body)
	}
	// A different tail per clip makes replaying any earlier hop observable.
	var tails []artifact.Content
	for i := range 8 {
		tails = append(tails, testcheck.Must(h3TailContract.OwnedContentBytes([]byte{byte(i)}))(t))
	}
	drift := testcheck.Must(artifact.JSONContent(h3DriftContract, [2][24]float32{{1}, {2}}))(t)
	testcheck.Must(h.repository.Commit(t.Context(), artifact.Batch{Key: "studio/chain", Contents: append(tails, drift)}))(t)
	var file attachmentIntake
	video := intakeRequest(h, "video/mp4", string(syntheticPlayableMP4(t, 224, 128, 124, 24)))
	requireStatus(t, video, http.StatusOK)
	testcheck.NoError(t, json.Unmarshal(video.Body.Bytes(), &file))
	answer := ws.answer
	ws.answer = func(c WorkflowCapability, input json.RawMessage) (operation.Completion, bool) {
		var r latentvideo.Ref2VAShot
		testcheck.NoError(t, json.Unmarshal(input, &r))
		testcheck.NoError(t, r.Validate())
		made, ok := answer(c, input)
		if r.Prompt == "Jump" {
			made.Outputs[0] = testcheck.Must(artifact.ParseID(file.ID))(t)
		}
		made.Outputs = append(made.Outputs, tails[len(ws.inputs)-1].Descriptor.ID)
		if !r.Continuation.Valid() {
			made.Outputs = append(made.Outputs, drift.Descriptor.ID)
		}
		return made, ok
	}
	release := make(chan struct{})
	unblock := sync.OnceFunc(func() { close(release) })
	var attempts int
	h.studio.Client.Transport = ownRequests{http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		attempts++
		switch attempts {
		case 2, 9, 10:
			http.Error(w, "interrupted generation", http.StatusServiceUnavailable)
			return
		case 11:
			http.Error(w, "missing reference", http.StatusUnprocessableEntity)
			return
		case 4:
			<-release
		}
		h.ServeHTTP(w, r)
	})}
	requireStatus(t, post("create", `{"title":"Crossing","production":{"footage":"`+file.ID+`"}}`), http.StatusOK)
	requireStatus(t, post("make", `{"film":"crossing","extend":{"revision":1,"method":"reference","prompt":"River\nFog","frames":124}}`), http.StatusOK)
	if left := studioRun(t, h); left != "" {
		t.Fatal(left)
	}
	state := func() *bookstudio.State {
		t.Helper()
		return testcheck.Must(h.studio.State(t.Context(), "crossing"))(t)
	}
	server := httptest.NewServer(h)
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio")
	defer browser.Close()
	defer func() { unblock(); h.studio.Close() }()
	open := studioPage(t, check, settle, webuilane.TabOpen("bookstudio")+` && !!document.querySelector('#panel-bookstudio [aria-label="shot shot-1"]')`, `
  window.progress = () => get("Chain progress")?.textContent || "";
  window.queueClips = (prompt,clips,seconds,stop) => {
    get("What happens next").value = prompt;
    choose(get("Shot length"),"124");
    choose(get("Clip limit"),clips);
    choose(get("New footage limit (s)"),seconds);
    choose(get("Retries per clip"),"1");
    choose(get("Stop condition"),stop);
    press("Start chain");
    return true;
  };
  return true;`)
	open()
	check(`!!get("Clip limit") && get("Chain quality").querySelector('[value="draft"]').disabled`)
	check(`(() => {
  get("Lock line 1").click();
  const prompt = get("Branch prompt");
  prompt.value = "Sea\nDawn";
  prompt.dispatchEvent(new Event("input"));
  const btn = [...panel.querySelectorAll("button")].find(b=>b.textContent==="Rewrite prompt");
  if (!btn.disabled || !get("Prompt changes").textContent.includes("− River")) return false;
  prompt.value = "River\nDawn";
  prompt.dispatchEvent(new Event("input"));
  return !btn.disabled && get("Prompt changes").textContent.includes("+ Dawn");
})()`)
	initial := state()
	requireStatus(t, post("make", fmt.Sprintf(`{"film":"crossing","shot":"shot-1","branch":{"revision":%d,"take":1,"locked":[1],"prompt":"Sea"}}`, initial.Revision)), http.StatusUnprocessableEntity)
	native := func(shot string, revision int, draft bool) *httptest.ResponseRecorder {
		return post("make", fmt.Sprintf(`{"film":"crossing","shot":"%s","extend":{"revision":%d,"take":1,"method":"native","prompt":"Next","frames":124,"draft":%t,"chain":{"clips":2,"retries":1,"stop":"faults"}}}`, shot, revision, draft))
	}
	requireStatus(t, native("shot-1", initial.Revision, true), http.StatusUnprocessableEntity)
	check(`queueClips("Follow the boat",5,12.75,"faults")`)
	settle(`progress().includes("1 of 5 clips") && statusOfFilm().includes("Clip 2")`)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	settle(`statusOfFilm().includes("Clip 2")`)
	requireStatus(t, post("stop", `{"film":"crossing","job":"`+state().Run.Job+`"}`), http.StatusOK)
	unblock()
	settle(`progress().includes("2 of 5 clips") && progress().includes("Paused")`)
	if f := state(); len(f.Screens) != 3 || len(f.Keep) != 0 || attempts != 4 {
		t.Fatalf("stop lost the in-flight clip, ran ahead or approved it: %d screens, %v kept, %d calls", len(f.Screens), f.Keep, attempts)
	}
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`(press("Resume chain"),true)`)
	settle(`progress().includes("Duration limit reached") && !statusOfFilm().includes("Being made")`)
	auto := state()
	if len(auto.Screens) != 4 || len(auto.Keep) != 0 || len(ws.inputs) != 4 || attempts != 5 {
		t.Fatalf("wrong automatic range: %d screens, %v kept, %d calls", len(auto.Screens), auto.Keep, attempts)
	}
	for i := 1; i < 4; i++ {
		var r latentvideo.Ref2VAShot
		testcheck.NoError(t, json.Unmarshal(ws.inputs[i], &r))
		if r.Continuation != tails[i-1].Descriptor.ID || r.Prompt != "Follow the boat" || r.Overlap != 22 || !r.SaveTail ||
			auto.Screens[i].Samples*24 != 102*auto.Screens[i].Rate || auto.Takes[auto.Screens[i].Shot][0].Parent != auto.Screens[i-1].Clip {
			t.Fatalf("clip %d did not continue its predecessor: %+v", i, r)
		}
	}
	check(`(press("Review shot-4"),queueClips("Reach shore",2,0,"review"))`)
	settle(`progress().includes("Review this take") && !statusOfFilm().includes("Being made")`)
	pending := state()
	if len(pending.Keep) != 0 || len(pending.Screens) != 5 {
		t.Fatal("review must pause without approving")
	}
	requireStatus(t, post("make", fmt.Sprintf(`{"film":"crossing","shot":"shot-5","extend":{"revision":%d,"take":1,"method":"resume"}}`, pending.Revision)), http.StatusUnprocessableEntity)
	check(`(press("Review shot-5"),press("Approve and continue"),true)`)
	settle(`progress().includes("Clip limit reached") && !statusOfFilm().includes("Being made")`)
	reviewed := state()
	if len(reviewed.Screens) != 6 || len(reviewed.Keep) != 1 || reviewed.Keep["shot-5"] != pending.Screens[4].Clip.String() {
		t.Fatal("approval extended beyond the reviewed take")
	}
	check(`(press("Review shot-6"),queueClips("Jump",3,0,"faults"))`)
	settle(`progress().includes("failed join") && !statusOfFilm().includes("Being made")`)
	check(`progress().includes("brightness") && !overgo.errors.length`)
	if f := state(); len(f.Screens) != 6 || attempts != 8 {
		t.Fatalf("failed join advanced or retried: %d screens, %d attempts", len(f.Screens), attempts)
	}
	check(`queueClips("Interrupted",2,0,"faults")`)
	settle(`progress().includes("interrupted generation") && !statusOfFilm().includes("Being made")`)
	if attempts != 10 {
		t.Fatalf("retry allowance exceeded or unused: %d attempts", attempts)
	}
	check(`queueClips("Unavailable",2,0,"faults")`)
	settle(`progress().includes("missing reference") && !statusOfFilm().includes("Being made")`)
	missing := testcheck.Must(h.studio.Change(t.Context(), "crossing", func(f *bookstudio.Film) error {
		f.Takes["shot-6"][0].Tail = artifact.ID{}
		return nil
	}))(t)
	requireStatus(t, native("shot-6", missing.Revision, false), http.StatusUnprocessableEntity)
	if attempts != 11 {
		t.Fatal("missing inputs were retried or missing motion state reached generation")
	}
}
