package server

import (
	"encoding/base64"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"sync/atomic"
	"testing"

	"overgo/internal/bookstudio"
	"overgo/internal/media"
	"overgo/internal/testcheck"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioLongProject(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "navigate a saved book with Chromium")
	h, create := studioFixture(t)
	requireStatus(t, serveTestRequest(h, http.MethodPost, "/bookstudio/create", create), http.StatusOK)
	portrait, _, clip := avatarClipFixture(t)
	source := shotAttachment(t, h, media.MP4MediaType, clip)
	unseen := shotAttachment(t, h, media.MP4MediaType, syntheticPlayableMP4(t, 160, 96, 24, 24))
	picture := shotAttachment(t, h, media.PNGMediaType, portrait)
	saved := testcheck.Must(h.studio.Change(t.Context(), "crossing", func(f *bookstudio.Film) error {
		s := &f.Script
		template := s.Scenes[0].Shots[0]
		s.Scenes, s.Chapters = nil, nil
		for ch := 1; ch <= 40; ch++ {
			s.Chapters = append(s.Chapters, fmt.Sprintf("Crossing %d", ch))
			place := fmt.Sprintf("pier-%d", ch)
			s.Places = append(s.Places, bookstudio.Place{ID: place, Name: place, Look: "Weathered boards"})
			f.Made["picture/"+place] = bookstudio.Made{File: picture}
			for scene := 1; scene <= 2; scene++ {
				row := bookstudio.Scene{ID: fmt.Sprintf("ch%d-sc%d", ch, scene), Chapter: ch, Place: "jetty"}
				for i := 1; i <= 4; i++ {
					shot := template
					shot.ID = fmt.Sprintf("%s-%d", row.ID, i)
					shot.Source = "The ferry sailed past " + place + "."
					row.Shots = append(row.Shots, shot)
					take := bookstudio.Take{Clip: source, Frames: 55, From: 2}
					if ch > 1 && ch < 40 {
						take = bookstudio.Take{Clip: unseen, Frames: 24}
					}
					f.Keep[shot.ID] = take.Clip.String()
					f.Takes[shot.ID] = []bookstudio.Take{take}
				}
				s.Scenes = append(s.Scenes, row)
			}
		}
		const last = "ch40-sc2-4"
		f.Takes[last] = append(f.Takes[last], bookstudio.Take{Clip: source, Seed: 17, Frames: 55,
			Found: []bookstudio.Finding{{Code: "motion", Detail: "Check the wake", Fix: "Review motion"}}})
		return nil
	}))(t)
	var offscreen atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/artifacts/content" && r.URL.Query().Get("id") == unseen.String() {
			offscreen.Add(1)
		}
		h.ServeHTTP(w, r)
	}))
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#bookstudio?film=crossing")
	defer browser.Close()
	open := studioPage(t, check, settle, webuilane.TabBuilt("bookstudio")+` && !!document.querySelector('[aria-label="Timeline shot"]')`, `
			window.rows = () => [...get("Shot outline").querySelectorAll("button")];
			window.bounded = () => rows().length <= 10 && panel.querySelectorAll("img,video,audio").length <= 12 &&
				panel.querySelectorAll("*").length < 1100 && [...panel.querySelectorAll("select")].every(m => m.length <= 34);
			window.search = (name, text) => { const input = get(name); input.value = text; input.dispatchEvent(new Event("input")); };
			return !!get("Shot outline") && bounded();`)
	open()
	check(`(() => {
		window.remaining = [...panel.querySelectorAll("details")].find(d => d.firstElementChild.textContent === "What still has to be made");
		if (remaining.querySelector("table")) return false;
		remaining.open = true;
		return true;
	})()`)
	settle(`!!remaining.querySelector("table") && remaining.textContent.includes("Waits for")`)
	check(`(remaining.open = false, true)`)
	settle(`!remaining.querySelector("table") && bounded()`)
	check(`(() => {
		const chapter = get("Chapter");
		choose(chapter, chapter.options[chapter.length-1].value);
		if (chapter.value !== "1" || ![...chapter.options].some(o => o.value === "40")) return false;
		choose(chapter, "40");
		choose(get("Scene"), "ch40-sc2");
		if (get("Timeline shot").value !== "ch40-sc2-1") return false;
		choose(chapter, chapter.options[0].value);
		choose(chapter, "1");
		search("Find shots", "pier-40.");
		if (rows().length !== 8 || !rows().every(b => b.textContent.startsWith("ch40-"))) return false;
		search("Find shots", "Check the wake");
		if (rows().length !== 1 || !rows()[0].textContent.startsWith("ch40-sc2-4")) return false;
		search("Find shots", "");
		rows()[0].focus();
		return true;
	})()`)
	pressKey(t, ctx, browser, "End", 35)
	check(`document.activeElement.textContent.startsWith("ch40-sc2-4") && get("Chapter").value === "1"`)
	pressKey(t, ctx, browser, "Enter", 13)
	check(`get("Chapter").value === "40" && get("Scene").value === "ch40-sc2" &&
		get("Source passage").textContent.includes("pier-40.") && get("Timeline shot").value === "ch40-sc2-4"`)
	settle(`get("shot ch40-sc2-4")?.readyState > 1 && get("Timeline waveform").getContext("2d").getImageData(0,0,720,54).data.some(v=>v)`)
	check(`(() => {
		for (const term of ["coat", "Tomas", "voice", "claymation", "pier-40"]) {
			search("Find project cards", term);
			if (!get("Project cards").textContent.toLowerCase().includes(term.toLowerCase())) return false;
		}
		if (!bounded()) return false;
		[...panel.querySelectorAll("button")].find(b=>b.textContent.startsWith("Take 2 ·")).click();
		return panel.textContent.includes("Check the wake");
	})()`)
	settle(`get("shot ch40-sc2-4").readyState > 1 && !!get("Source frame")`)
	check(`(get("Source frame").focus(), choose(get("Source frame"), "37"), true)`)
	const focused = `document.activeElement === get("Source frame") && get("Source frame").value === "37" &&
		!get("shot ch40-sc2-4").seeking && Math.abs(get("shot ch40-sc2-4").currentTime*24-37.5)<0.01`
	settle(focused)
	testcheck.NoError(t, browser.Reload(ctx))
	open()
	settle(`get("Chapter").value === "40" && get("Timeline shot").value === "ch40-sc2-4" &&
		panel.textContent.includes("Check the wake") && ` + focused)
	if got := testcheck.Must(h.studio.Film(t.Context(), saved.ID))(t); got.Revision != saved.Revision {
		t.Fatal("navigation changed the film")
	}
	check(`(() => { search("Find project cards", "pier-40"); pressStudio(get("Project cards"), "Use for scene"); return true; })()`)
	settle(`get("The scene is in").value === "pier-40" && bounded() && !overgo.errors.length`)
	got := testcheck.Must(h.studio.Film(t.Context(), saved.ID))(t)
	if offscreen.Load() != 0 || len(h.config.Workflows.(*nativeMediaWorkspace).executed) != 0 ||
		got.Revision != saved.Revision+1 || !reflect.DeepEqual(got.Keep, saved.Keep) || !reflect.DeepEqual(got.Takes, saved.Takes) ||
		got.Script.Scenes[79].Place != "pier-40" || got.Script.Scenes[78].Place != "jetty" {
		t.Fatalf("unexpected media loads (%d), generation, changed approvals or misplaced edit at revision %d", offscreen.Load(), got.Revision)
	}
	// Each starting point goes through the existing project form. A saved
	// script supplies the screenplay, never another project's approvals.
	check(`(async () => {
		window.starting = [...panel.querySelectorAll("details")].find(d => d.firstChild.textContent === "New Project");
		window.start = (title, source) => {
			starting.open = true;
			inputOf(starting, "Title").value = title;
			choose(inputOf(starting, "Start with"), source);
		};
		window.createProject = () => pressStudio(starting, "Create project");
		start("Copy", "script");
		const script = (await overgo.api.get("/bookstudio/film?film=crossing")).script;
		inputOf(starting, "Script JSON").value = JSON.stringify(script);
		createProject();
		return true;
	})()`)
	settle(`project().value === "copy" && get("Source passage").textContent.includes("pier-1.") && !get("Source frame") && bounded()`)
	check(`(start("Prose", "book"), inputOf(starting, "Text of the book").value = "Chapter 1\nThe ferry sailed.", createProject(), true)`)
	settle(`project().value === "prose" && panel.textContent.includes("once the script is written")`)
	check(`(() => {
		start("Sound", "recording");
		attachStudio(starting, "Recording", "audio/wav", "` + base64.StdEncoding.EncodeToString(tinyPCM16WAV()) + `");
		createProject();
		return true;
	})()`)
	settle(`project().value === "sound" && get("Source recording")?.readyState > 0`)
	if f := testcheck.Must(h.studio.Film(t.Context(), "copy"))(t); len(f.Script.Scenes) != 80 || len(f.Keep)+len(f.Takes) != 0 {
		t.Fatal("script import lost scenes or copied take decisions")
	}
	if f := testcheck.Must(h.studio.Film(t.Context(), "prose"))(t); !f.Book.Valid() || len(h.config.Workflows.(*nativeMediaWorkspace).executed) != 0 {
		t.Fatal("plain text was lost or opening a project ran a model")
	}
}
