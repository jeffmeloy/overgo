package server

import (
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"overgo/internal/bookstudio"
	"overgo/internal/media"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioStoryLocks(t *testing.T) {
	// Serial: studioFixture sets the media root.
	requireWebUILane(t, "direct a saved script and a new idea without a writing model")
	h, create := studioFixture(t)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	clip := shotAttachment(t, h, media.MP4MediaType, syntheticPlayableMP4(t, 160, 96, 24, 24))
	ctx := t.Context()
	original := testcheck.Must(h.studio.Change(ctx, "crossing", func(f *bookstudio.Film) error {
		f.Script.Scenes[0].Shots[0].Source = "She waited in the mist."
		f.Takes["a"] = []bookstudio.Take{{Clip: clip, Frames: 24, Prompt: "Wake behind Ines", Says: []string{"Nobody is coming back."}}}
		f.Keep["a"] = clip.String()
		return nil
	}))(t)
	server := httptest.NewServer(h)
	defer server.Close()
	_, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=crossing")
	defer browser.Close()
	open := studioPage(t, check, settle, webuilane.TabBuilt("bookstudio")+` && !!document.querySelector('[aria-label="What happens"]')`, `
			window.btn = name => [...panel.querySelectorAll("button")].find(b => b.textContent === name);
			window.hit = name => { const b = btn(name); if (!b || b.disabled) return false; b.focus(); b.click(); return true; };
			window.set = (name,value) => choose(get(name),value);
			const plan = [...panel.querySelectorAll("summary")].find(s => s.textContent === "Plan a shot");
			if (!plan) return false;
			plan.click();
			return get("Story mode").value === "faithful" && get("Story context").textContent.includes("Wake behind Ines") &&
				get("Story context").textContent.includes("She waited in the mist.") && btn("Apply plan").disabled;`)
	open()
	for _, name := range []string{"dialogue", "casting", "continuity"} {
		check(`hit("Lock ` + name + `")`)
		settle(`!!btn("Unlock ` + name + `")`)
	}
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	check(`!!btn("Unlock dialogue") && !!btn("Unlock casting") && !!btn("Unlock continuity")`)
	check(`hit("Lock passage")`)
	settle(`!!btn("Unlock passage")`)
	check(`(set("Story mode","free"),set("Proposed action","Nobody remains."),hit("Preview plan"))`)
	settle(`get("Story changes").textContent.includes("locked passage") && btn("Apply plan").disabled`)
	check(`hit("Unlock passage")`)
	settle(`!!btn("Lock passage") && get("Story mode").value === "faithful"`)
	current := func() *bookstudio.Film { return testcheck.Must(h.studio.Film(ctx, original.ID))(t) }
	locked := current()
	check(`(set("Proposed action","Ines turns."), set("Proposed camera","Slow push"), set("Proposed sound","Ferry bell"), hit("Preview plan"))`)
	settle(`!btn("Apply plan").disabled`)
	check(`["Ines waits.", "Ines turns.", "still camera", "Slow push", "water", "Ferry bell"].every(s => get("Story changes").textContent.includes(s)) &&
		get("Proposed prompt").textContent.includes("Nobody is coming back.") && get("Proposed prompt").textContent.includes("Slow push")`)
	if !reflect.DeepEqual(current(), locked) {
		t.Fatal("preview changed the film")
	}
	check(`(set("Proposed sound","Two bells"), btn("Apply plan").disabled && hit("Preview plan"))`)
	settle(`!btn("Apply plan").disabled && get("Proposed prompt").textContent.includes("Two bells")`)
	check(`(window.reviewed = get("Proposed prompt").textContent,hit("Apply plan"))`)
	settle(`get("What happens").value === "Ines turns." && get("Current shot prompt").textContent === reviewed`)
	for _, fields := range []string{
		`"beats","0","line"],"was":"Nobody is coming back."`,
		`"cast","0","who"],"was":"ines"`,
		`"closes"],"was":"Ines looks at the river"`,
		`"source"],"was":"She waited in the mist."`,
	} {
		body := `{"film":"crossing","at":["script","scenes","sc1","shots","a",` + fields + `,"to":"changed"}`
		reply := serveTestRequest(h, http.MethodPost, "/bookstudio/edit", body)
		requireStatus(t, reply, http.StatusUnprocessableEntity)
		if !strings.Contains(reply.Body.String(), "locked") {
			t.Fatal(reply.Body.String())
		}
	}
	check(`(set("Story mode","next"),set("Proposed action","A gull dives."),hit("Preview plan"))`)
	settle(`!btn("Apply plan").disabled && get("Story changes").textContent.includes("A gull dives.")`)
	check(`hit("Apply plan")`)
	settle(`get("Shot outline").textContent.includes("shot-1")`)
	got := current()
	shots := got.Script.Scenes[0].Shots
	if got.Revision != locked.Revision+2 || len(shots) != 3 || shots[1].Action != "A gull dives." ||
		shots[1].FromClip == nil || shots[1].FromClip.Reference != clip || shots[1].Source != "" ||
		!reflect.DeepEqual(shots[0].Beats, original.Script.Scenes[0].Shots[0].Beats) ||
		!reflect.DeepEqual(shots[2], original.Script.Scenes[0].Shots[1]) ||
		!reflect.DeepEqual(got.Keep, original.Keep) || !reflect.DeepEqual(got.Takes, original.Takes) {
		t.Fatalf("unexpected story or approvals at revision %d: %+v", got.Revision, shots)
	}
	check(`(() => {
		const form = [...panel.querySelectorAll("details")].find(d => d.firstChild.textContent === "New Project");
		form.open = true;
		inputOf(form,"Title").value = "Flight";
		choose(inputOf(form,"Start with"), "idea");
		inputOf(form,"Story idea").value = "A kite escapes.";
		inputOf(form,"Setting").value = "Red dunes";
		pressStudio(form,"Create project");
		return true;
	})()`)
	settle(`project().value === "flight" && get("Proposed action").value === "A kite escapes."`)
	check(`get("Story mode").value === "free" && (set("Proposed camera","Follow the kite"),hit("Preview plan"))`)
	settle(`!btn("Apply plan").disabled && get("Proposed prompt").textContent.includes("Red dunes")`)
	check(`hit("Apply plan")`)
	settle(`get("Camera").value === "Follow the kite" && !overgo.errors.length`)
	idea := testcheck.Must(h.studio.Film(ctx, "flight"))(t)
	if idea.Book.Valid() || idea.Script.Scenes[0].Shots[0].Source != "" || idea.Script.Scenes[0].Shots[0].Seconds <= 0 || len(h.config.Workflows.(*nativeMediaWorkspace).executed) != 0 {
		t.Fatal("free direction attributed to a book or ran a model")
	}
}
