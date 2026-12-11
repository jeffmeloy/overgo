package main

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/discovery"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	llamaserver "overgo/internal/server"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestServerScorecardReadsTheStore: the launcher's scorecard reader builds
// the scorecard from a real store; one with no activated model scores none.
func TestServerScorecardReadsTheStore(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	head, _ := store.Head()
	rows, err := serverScorecard(t.Context(), store, discovery.NewMemo())
	if err != nil || len(rows) != 0 {
		t.Fatalf("an empty store scored %+v, %v", rows, err)
	}
	if after, _ := store.Head(); after != head {
		t.Fatal("a read of the scorecard wrote to the store")
	}
}

// TestShownCellCarriesWhatTheScorecardKnows: a held-out quality reaches the
// page with the metric it measures, the direction it improves in and, for a
// trained model, its base's value; a gap keeps its reason and carries no
// base.
func TestShownCellCarriesWhatTheScorecardKnows(t *testing.T) {
	t.Parallel()
	base := 10.4
	quality := shownCell(metric.Quality, scorecard.Cell{Value: 9.1, Label: "perplexity, wikitext (raw)", Direction: runrecord.DirectionMinimize, Base: &base,
		Contract: scorecard.Contract{Metric: "perplexity", Origin: "evaluation"}})
	if quality.Metric != "held-out-quality" || quality.Value != 9.1 || quality.Measure != "perplexity" || quality.Direction != "minimize" || quality.Base == nil || *quality.Base != base {
		t.Fatalf("a trained quality reached the page as %+v", quality)
	}
	if gap := shownCell(metric.Load, scorecard.Cell{Reason: "no record measures it"}); gap.Reason != "no record measures it" || gap.Base != nil || gap.Direction != "" {
		t.Fatalf("a gap reached the page as %+v", gap)
	}
}

// TestScorecardHistoryReadsPublishedRecords: the launcher's history reader
// has nothing until two scorecards are published beside the store, then
// gives what moved between the newest two, as the store it is handed judges
// them, a faster throughput as better, and refuses a record the scorecard
// refuses rather than reading around it.
func TestScorecardHistoryReadsPublishedRecords(t *testing.T) {
	t.Parallel()
	storeRoot := filepath.Join(t.TempDir(), "overgodb-store")
	store := overgodbtest.Create(t, storeRoot)
	reader := scorecardHistory(storeRoot)
	read := func() (*llamaserver.ScorecardHistory, error) { return reader(t.Context(), store) }
	model := testutil.ArtifactID(t, artifact.KindModel, "alpha")
	evidence := testutil.ArtifactID(t, artifact.KindEvidence, "measured")
	published := time.Date(2026, time.September, 29, 10, 0, 0, 0, time.UTC)
	publish := func(commit string, cell scorecard.Cell) {
		t.Helper()
		cells := map[metric.Name]scorecard.Cell{}
		for _, column := range metric.Columns {
			cells[column] = scorecard.Cell{Reason: "no record measures it"}
		}
		cells[metric.Throughput] = cell
		record := scorecard.Record{Commit: commit, Rows: []scorecard.Row{{Model: model, Name: "alpha", Task: recipe.TaskInference, Cells: cells}}}
		published = published.Add(time.Hour)
		if _, err := scorecard.Publish(scorecard.Directory(storeRoot), published, record); err != nil {
			t.Fatal(err)
		}
	}
	throughput := func(value float64) scorecard.Cell {
		return scorecard.Cell{Value: value, Unit: "tok/s", Source: evidence, Contract: scorecard.Contract{Metric: "throughput", Origin: "serving"}}
	}
	publish("first", throughput(40))
	if history, err := read(); err != nil || history != nil {
		t.Fatalf("one record gave %+v, %v", history, err)
	}
	publish("second", throughput(45))
	history, err := read()
	if err != nil || history == nil || history.Previous != "first" || history.Current != "second" || len(history.Moves) != 1 ||
		history.Moves[0].Kind != "better" || history.Moves[0].Before != 40 || history.Moves[0].After != 45 {
		t.Fatalf("history = %+v, %v", history, err)
	}
	// A record from before the scorecard's own rules (a cell nothing explains) is refused.
	refused := filepath.Join(scorecard.Directory(storeRoot), "scorecard-"+published.Add(time.Hour).UTC().Format("20060102T150405Z")+".json")
	testcheck.NoError(t, os.WriteFile(refused, []byte(`{"commit":"third","rows":[{"name":"alpha","task":"inference","cells":{"throughput":{"value":1}}}]}`), 0o644))
	if history, err := read(); err == nil || history != nil {
		t.Fatalf("a record with an unexplained cell read as %+v, %v", history, err)
	}
	if scorecardHistory("") != nil {
		t.Fatal("a server without a store read a history")
	}
}
