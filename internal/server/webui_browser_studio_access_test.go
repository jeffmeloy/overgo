package server

import (
	"context"
	"image/color"
	"net/http/httptest"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/operation"
	"overgo/internal/recipe"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

func TestWebUIBrowserStudioAccess(t *testing.T) {
	// Serial: studioFixture sets OVERGO_DATA_ROOT for FFmpeg.
	requireWebUILane(t, "keyboard and narrow-screen review of saved media")
	image, sound, clip := avatarClipFixture(t)
	h, _, source := avatarStudioFixture(t, image, sound, clip)
	for n := range 8 {
		shotAttachment(t, h, media.PNGMediaType, syntheticSolidPNG(t, 16, 16, color.RGBA{R: uint8(n), A: 255}))
	}
	server := httptest.NewServer(h)
	defer server.Close()
	address := "bookstudio?asset=" + source.String()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#"+address)
	defer browser.Close()
	setup := `(() => {
    window.studio = document.querySelector(".studio-source");
    window.byName = label => studio?.querySelector('[aria-label="'+label+'"]');
    window.movie = studio?.querySelector("video");
    window.seconds = byName("Source time in seconds");
    window.titleDraft = byName("Project name");
    window.drawers = studio?.querySelectorAll(":scope > details");
    return !!studio && (!seconds || movie?.readyState >= 2 && !seconds.disabled);
  })()`
	settle(setup)
	testcheck.NoError(t, webuilane.SettleViewport(ctx, browser, webuilane.ScreenViewports[0]))
	check(`!!seconds && !!titleDraft && drawers[0].open && drawers[1].open && !studio.querySelector(".err-banner")`)
	testcheck.NoError(t, browser.Call(ctx, "Emulation.setEmulatedMedia", map[string]any{"features": []map[string]string{{"name": "prefers-reduced-motion", "value": "reduce"}}}, nil))
	testcheck.NoError(t, webuilane.SettleViewport(ctx, browser, webuilane.ScreenViewports[1]))
	check(`(() => {
    if (drawers[0].open || drawers[1].open || studio.scrollWidth > studio.clientWidth ||
        getComputedStyle(drawers[0]).transitionDuration !== "0s") return false;
    drawers[0].firstChild.focus();
    return document.activeElement === drawers[0].firstChild;
  })()`)
	key := func(name string, code int) { t.Helper(); pressKey(t, ctx, browser, name, code) }
	key("Enter", 13)
	settle(`drawers[0].open && laneShown(byName("Media library"))`)
	key("Tab", 9)
	check(`document.activeElement.matches(".studio-item[aria-current]")`)
	check(`(window.shelf=byName("Media library"),shelf.scrollTop=65,shelf.scrollTop===65)`)
	settle(`JSON.parse(sessionStorage.getItem("overgo.studio.source.` + source.String() + `")||"{}").scroll===65`)
	key("Escape", 27)
	check(`!drawers[0].open && document.activeElement === drawers[0].firstChild`)
	key("Enter", 13)
	settle(`drawers[0].open && shelf.scrollTop===65`)
	check(`(drawers[1].firstChild.focus(),true)`)
	key("Enter", 13)
	settle(`drawers[1].open && laneShown(titleDraft)`)
	check(`(() => {
    titleDraft.value="Rain on the dock";
    titleDraft.dispatchEvent(new Event("input",{bubbles:true}));
    window.seekTo = n => { seconds.value=n; seconds.dispatchEvent(new Event("change")); };
    seekTo(-1);
    const status=byName("Playback status");
    if(status.role!=="status" || !status.textContent.includes("Enter a time") || seconds.getAttribute("aria-invalid")!=="true") return false;
    seekTo(1.125);
    return !seconds.hasAttribute("aria-invalid");
  })()`)
	settle(`!movie.seeking && movie.currentTime===1.125`)
	// A 200% page zoom halves the available CSS width.
	testcheck.NoError(t, webuilane.SettleViewport(ctx, browser, webuilane.Viewport{Name: "zoom", Width: 640, Height: 400}))
	check(`studio.scrollWidth<=studio.clientWidth && movie.currentTime===1.125 && titleDraft.value==="Rain on the dock"`)
	testcheck.NoError(t, browser.Reload(ctx))
	settle(setup)
	settle(`!movie.seeking && movie.currentTime===1.125 && titleDraft.value==="Rain on the dock" && drawers[1].open`)
	check(`(window.review=movie,location.hash="artifacts",true)`)
	settle(webuilane.TabBuilt("artifacts"))
	check(`(location.hash="` + address + `",true)`)
	settle(`laneShown(movie) && review===document.querySelector(".studio-source video")`)
	check(`movie.paused && movie.currentTime===1.125 && titleDraft.value==="Rain on the dock" && byName("Media library").scrollTop===65`)
	check(`(async () => {
      titleDraft.focus();
      movie.muted=true;
      movie.playbackRate=0.5;
      window.advancing = async from => {
        while (!movie.paused && movie.currentTime<=from) await new Promise(requestAnimationFrame);
        return !movie.paused && movie.currentTime>from;
      };
      await movie.play();
      return advancing(1.125);
    })()`)
	reported := make(chan struct{})
	run := testutil.ArtifactID(t, artifact.KindRun, "review progress")
	job := testcheck.Must(h.operations.Submit(ctx, operation.Request{Task: recipe.TaskVideoGen, Recipe: testutil.ArtifactID(t, artifact.KindRecipe, "review progress")}, func(ctx context.Context, reporter operation.Reporter) (operation.Completion, error) {
		total := uint64(10)
		reporter.Progress(3, &total)
		close(reported)
		<-ctx.Done()
		return operation.Completion{Run: run}, ctx.Err()
	}))(t)
	defer h.operations.Cancel(job)
	<-reported
	settle(`overgo.operationStatus("` + job.String() + `")?.progress?.completed===3`)
	check(`document.activeElement===titleDraft && !movie.paused && titleDraft.value==="Rain on the dock"`)
	check(`(window.beforeHide=movie.currentTime,location.hash="artifacts",true)`)
	settle(`!laneShown(movie) && movie.paused`)
	check(`(location.hash="` + address + `",true)`)
	settle(`laneShown(movie) && !movie.paused`)
	check(`advancing(beforeHide)`)
	check(`review===movie && !overgo.errors.length`)
	testcheck.NoError(t, browser.Reload(ctx))
	settle(setup)
	settle(`!movie.paused && movie.currentTime>=1.125`)
	check(`movie.muted && movie.playbackRate===0.5 && titleDraft.value==="Rain on the dock" && !overgo.errors.length`)
}
