package main

import (
	"bytes"
	"maps"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
)

// TestADeclineIsFixedOrWaitsOnTheOwner holds a decline to the row the publication files for it (retire-declared-trades).
// The fixture's forecast model reads 20 ms to its first output after five readings near 10 ms: the publication's gaps hold
// the decline, to be restored to what those readings allow. -declare, which wrote such a decline into a trades file the
// scorecard then read as the cell's accepted level, is no flag, and nothing is written beneath -root. The row's verifier
// (-gap with -target) fails while the store's cell is worse than its target and passes once the cell is back at it; and
// the plan holds the row while a decision whose answer is the owner's names it, dispatching it to be fixed once the
// owner answers so, and holding it for a rewrite or retirement once the owner answers otherwise.
func TestADeclineIsFixedOrWaitsOnTheOwner(t *testing.T) {
	t.Parallel()
	roots, repo := measuredFixture(t)
	var output bytes.Buffer
	testcheck.NoError(t, runArgsIn(t.Context(), roots, []string{"-scorecard", "-publish", "-root", repo}, &output))
	directory := scorecard.Directory(roots.Store)
	measured := testcheck.Must(scorecard.OpenHistory(t.Context(), roots.Store))(t).Records()
	if len(measured) != 1 {
		t.Fatalf("published %d records, want the store's one", len(measured))
	}
	at := slices.IndexFunc(measured[0].Rows, func(row scorecard.Row) bool { return row.Task == recipe.TaskForecast })
	if at < 0 || !measured[0].Rows[at].Cells[metric.FirstOutput].Measured() {
		t.Fatalf("the store's scorecard has no measured forecast first output: %+v", measured[0].Rows)
	}
	now := measured[0].Rows[at].Cells[metric.FirstOutput].Value
	published, _ := measured[0].Published()
	// Each earlier reading is a record published an hour before the next, the store's own the newest.
	readings := []float64{10, 10.4, 10.1, 10.6, 10.2}
	for index, value := range readings {
		earlier := measured[0]
		earlier.Rows = slices.Clone(earlier.Rows)
		earlier.Rows[at].Cells = maps.Clone(earlier.Rows[at].Cells)
		cell := earlier.Rows[at].Cells[metric.FirstOutput]
		cell.Value = value
		earlier.Rows[at].Cells[metric.FirstOutput] = cell
		testcheck.Must(scorecard.Publish(directory, published.Add(-time.Duration(len(readings)-index)*time.Hour), earlier))(t)
	}
	history := testcheck.Must(scorecard.OpenHistory(t.Context(), roots.Store))(t)
	newest, _ := history.Newest()
	gaps := slices.DeleteFunc(newest.Gaps(scorecard.Reference(history)), func(gap scorecard.Gap) bool { return gap.Kind != metric.Regressed })
	if len(gaps) != 1 || !gaps[0].Restore || gaps[0].Target >= now {
		t.Fatalf("the publication's declines = %+v, want the forecast first output's, to be restored below %g ms", gaps, now)
	}
	decline := gaps[0]
	target := strconv.FormatFloat(decline.Target, 'g', -1, 64)

	root := t.TempDir()
	output.Reset()
	err := runArgsIn(t.Context(), roots, []string{"-root", root, "-scorecard", "-declare", decline.Key, "-bought", "a faster decode"}, &output)
	if err == nil || !strings.Contains(err.Error(), "flag provided but not defined: -declare") {
		t.Errorf("declaring the decline away = (%v, %q), want -declare refused as no flag", err, output.String())
	}
	if written := testcheck.Must(os.ReadDir(root))(t); len(written) != 0 {
		t.Errorf("declaring the decline away wrote %v beneath -root", written)
	}

	output.Reset()
	if err := runArgsIn(t.Context(), roots, []string{"-scorecard", "-root", repo, "-gap", decline.Key, "-target", target}, &output); err == nil || !strings.Contains(err.Error(), decline.Key+" is open") {
		t.Errorf("the decline's verifier at %g ms against its target %s = (%v, %q), want it open", now, target, err, output.String())
	}
	output.Reset()
	if err := runArgsIn(t.Context(), roots, []string{"-scorecard", "-root", repo, "-gap", decline.Key, "-target", strconv.FormatFloat(now, 'g', -1, 64)}, &output); err != nil || !strings.Contains(output.String(), decline.Key+" is closed") {
		t.Errorf("the decline's verifier with the cell back at its target = (%v, %q), want it closed", err, output.String())
	}

	const restore, accept = "restore the cell", "take the new level as the cell's baseline"
	document := plan.Plan{
		Items: []plan.Item{{ID: decline.Key, Title: decline.Title, Steps: []plan.Step{{
			ID: "do", Title: decline.Title, Verify: "go run ./cmd/validate -scorecard -gap " + decline.Key + " -target " + target,
		}}}},
		Decisions: []plan.Decision{{
			ID: "keep-the-decline", Question: decline.Title + ", or take its new level?", Options: []string{restore, accept},
			Recommendation: restore, Blocks: []string{decline.Key}, Asked: "2026-12-10", OwnersAct: plan.OwnersActScopeChange,
		}},
	}
	if waiting := plan.DispatchOf(document); waiting.Item != "" || !strings.Contains(waiting.Waiting, decline.Key+" is held by decision keep-the-decline") {
		t.Errorf("with the owner's decision open, dispatch = %+v, want the row held for the owner's answer", waiting)
	}
	if fixed := plan.DispatchOf(testcheck.Must(plan.Answer(document, "keep-the-decline", restore))(t)); fixed.Item != decline.Key || fixed.Verify != document.Items[0].Steps[0].Verify {
		t.Errorf("answered %q, dispatch = %+v, want the row dispatched to be fixed", restore, fixed)
	}
	if held := plan.DispatchOf(testcheck.Must(plan.Answer(document, "keep-the-decline", accept))(t)); held.Item != "" || !strings.Contains(held.Waiting, "rewrite or retire it") {
		t.Errorf("answered %q, dispatch = %+v, want the row held to be rewritten or retired", accept, held)
	}
}
