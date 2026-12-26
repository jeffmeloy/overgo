package server

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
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
	open := func() {
		t.Helper()
		settle(webuilane.TabBuilt("bookstudio") + ` && !!document.querySelector('#panel-bookstudio [aria-label="Start with"]')`)
		check(`(() => {
  window.panel = document.querySelector('#panel-bookstudio');
` + projectControls + `
  window.nextShot = () => inputOf(panel, "What happens next") || inputOf(panel, "New shot from footage");
  window.clipForm = () => nextShot().closest('[role="group"]');
  window.start = (words, frames, action) => {
    nextShot().value = words;
    choose(inputOf(clipForm(), "Shot length"), String(frames));
    pressStudio(clipForm(), action);
    return true;
  };
  return true;
})()`)
	}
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
}
