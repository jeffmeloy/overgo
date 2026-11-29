package server

import (
	"net/http/httptest"
	"os"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/webuilane"
)

// TestWebUIBrowserTablesAlike drives what made tables disagree: a failed
// run's status tag keeps its own size in the caution tone where it once took
// the form-field grid of the tokenizer class it borrowed; an identifier link
// button reads in monospace where a later rule reset its font; a measured
// span reads in the unit that fits it; the Library heads its status column;
// and every disclosure opens on the drawn chevron.
func TestWebUIBrowserTablesAlike(t *testing.T) {
	t.Parallel()
	requireWebUILane(t, "the tables leg uses Chromium through cmd/webui-lane")
	store := overgodbtest.Open(t, t.TempDir())
	// A succeeded run and a failed one, so the Runs table shows both tones.
	for _, outcome := range []runrecord.Outcome{runrecord.OutcomeSucceeded, runrecord.OutcomeFailed} {
		recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "tables-recipe-"+string(outcome))
		outputID := testutil.ArtifactID(t, artifact.KindOutput, "tables-output-"+string(outcome))
		if _, err := store.Commit(t.Context(), artifact.Batch{Key: "fixture/facts/" + string(outcome), Artifacts: []artifact.Descriptor{{ID: recipeID}, {ID: outputID}}}); err != nil {
			t.Fatal(err)
		}
		failure := ""
		if outcome == runrecord.OutcomeFailed {
			failure = "fixture-failure"
		}
		run := testcheck.Must(runrecord.NewRun(recipeID, outcome, nil, []artifact.ID{outputID}, failure))(t)
		batch := testcheck.Must(run.Batch("fixture/run/" + string(outcome)))(t)
		if _, err := store.Commit(t.Context(), batch); err != nil {
			t.Fatal(err)
		}
	}
	server := httptest.NewServer(newTestHandlerForRepository(t, store, responseRecipeGenerator(t, &fakeGenerator{})))
	defer server.Close()
	ctx, browser, check, settle := openBrowserLeg(t, server.URL+"/#runs")
	defer browser.Close()

	// Runs: each status tag at its own size and tone; the recipe link in monospace.
	settle(`[...document.querySelectorAll('#panel-runs table.grid .tag')].length === 2`)
	check(`(() => {
  const tags = [...document.querySelectorAll('#panel-runs table.grid .tag')];
  const failed = tags.find(tag => tag.textContent === 'failed'), succeeded = tags.find(tag => tag.textContent === 'succeeded');
  const tone = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const colour = (node) => { const probe = document.createElement('span'); probe.style.color = node; document.body.append(probe); const value = getComputedStyle(probe).color; probe.remove(); return value; };
  return !!failed && !!succeeded && failed.classList.contains('caution') && succeeded.classList.contains('ok')
    && getComputedStyle(failed).display === 'inline-block' && failed.getBoundingClientRect().width < failed.closest('td').getBoundingClientRect().width * 0.8
    && getComputedStyle(failed).color === colour(tone('--amber')) && getComputedStyle(succeeded).color === colour(tone('--ok'));
})()`)
	check(`(() => { const link = document.querySelector('#panel-runs table.grid .link-button.mono'); return !!link && getComputedStyle(link).fontFamily.includes('monospace'); })()`)

	// A measured span reads in the unit that fits it.
	check(`overgo.fmt.elapsed(189.02) === '189.0 ms' && overgo.fmt.elapsed(11082.79) === '11.08 s' && overgo.fmt.elapsed(90876) === '91 s' && overgo.fmt.elapsed(600000) === '10m'`)

	// Every disclosure, folded section or not, opens on the drawn chevron.
	check(`(() => {
  const probe = (open) => {
    const details = document.createElement('details'), summary = document.createElement('summary');
    details.open = open; summary.textContent = 'Details'; details.append(summary); document.body.append(details);
    const style = getComputedStyle(summary), before = getComputedStyle(summary, '::before');
    const result = { listStyle: style.listStyleType, content: before.content, transform: before.transform };
    details.remove();
    return result;
  };
  const closed = probe(false), opened = probe(true);
  return closed.listStyle === 'none' && closed.content === '""' && closed.transform !== opened.transform;
})()`)

	// The Library heads every column, its status column included.
	check(`(() => { location.hash = 'library'; return true; })()`)
	settle(`!!document.querySelector('#panel-library.active')`)
	check(`[...document.querySelectorAll('#panel-library table.grid th')].map(th => th.textContent).join(',').startsWith('Model,Capabilities,Identity,Status')`)
	for _, viewport := range webuilane.ScreenViewports {
		findings, err := webuilane.CaptureState(ctx, browser, os.Getenv("OVERGO_WEBUI_LANE_SCREENS"), viewport, "tables-alike")
		if err != nil || len(findings) != 0 {
			t.Fatalf("%s: %v %v", viewport.Name, findings, err)
		}
	}
	webuilane.Leg(t, "tables leg", "a failed run's tag kept its own size in the caution tone and a succeeded one read ok; the recipe link read in monospace; measured spans read in the unit that fits; every disclosure opened on the drawn chevron; the Library headed its status column")
}
