package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecordtest"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	llamaserver "overgo/internal/server"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestNoPublishedRecordIsReadUnjudged holds the web UI's /scorecard history to the store's judgement of the readings it
// compares (scorecard-history-boundary, SQA-764): a serving reading the store set aside after its record was published
// is no move. A model's throughput reads 40 tok/s, then 52 from an attempt read beside other work, then 40 again; once
// the store sets the 52 aside, the newest 40 is compared with the 40 before it and nothing moved. The history had read
// the published records raw and shown the 52 falling to 40 as worse. The records are published beside a root that holds
// no store and the history is judged by the store the handler holds, so a request that opened or replayed a store of its
// own would answer with no history.
func TestNoPublishedRecordIsReadUnjudged(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Create(t, filepath.Join(t.TempDir(), "overgodb-store"))
	storeRoot := filepath.Join(t.TempDir(), "overgodb-store")
	model := testutil.ArtifactID(t, artifact.KindModel, "server-history-model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "server-history-environment")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "server-history-recipe")
	attempt := runrecordtest.ServingAttempts(t, store, served, environment, model)
	published := time.Date(2026, time.December, 10, 6, 0, 0, 0, time.UTC)
	publish := func(commit string, value float64, source artifact.ID) {
		t.Helper()
		cells := map[metric.Name]scorecard.Cell{}
		for _, column := range metric.Columns {
			cells[column] = scorecard.Cell{Reason: "not read by this test", NotApplicable: true}
		}
		cells[metric.Throughput] = scorecard.Cell{Value: value, Unit: "tok/s", Source: source, Environment: environment,
			Contract: scorecard.Contract{Metric: "throughput", Origin: "serving", Scope: served}}
		published = published.Add(time.Hour)
		testcheck.Must(scorecard.Publish(scorecard.Directory(storeRoot), published, scorecard.Record{Commit: commit,
			Rows: []scorecard.Row{{Model: model, Name: "history-model", Task: recipe.TaskInference, Cells: cells}}}))(t)
	}
	contended := attempt(model)
	publish("quiet", 40, attempt(model))
	publish("contended", 52, contended)
	publish("newest", 40, attempt(model))

	policy, found, err := modelrecipe.CatalogRuntimePolicy(recipe.TaskInference)
	if err != nil || !found {
		t.Fatalf("the catalog's inference policy: %v, found %t", err, found)
	}
	handler := testcheck.Must(llamaserver.New(llamaserver.Config{
		RuntimePolicy: policy, Repository: store, Scorecard: serverScorecard, ScorecardHistory: scorecardHistory(storeRoot),
	}, llamaserver.GenerationRefused{Reason: "this test serves no text"}))(t)
	t.Cleanup(func() { testcheck.NoError(t, handler.Close()) })
	history := func() *llamaserver.ScorecardHistory {
		t.Helper()
		response := httptest.NewRecorder()
		handler.ServeHTTP(response, httptest.NewRequestWithContext(ctx, http.MethodGet, "/scorecard", nil))
		var answer struct {
			History *llamaserver.ScorecardHistory `json:"history"`
		}
		if err := json.Unmarshal(response.Body.Bytes(), &answer); err != nil || response.Code != http.StatusOK {
			t.Fatalf("/scorecard answered %d %s: %v", response.Code, response.Body.String(), err)
		}
		if answer.History == nil || answer.History.Unavailable != "" {
			t.Fatalf("/scorecard answered the history %+v; want it judged by the store the handler holds, which opens none", answer.History)
		}
		return answer.History
	}
	if moved := history(); len(moved.Moves) != 1 || moved.Moves[0].Kind != "worse" || moved.Moves[0].Before != 52 {
		t.Fatalf("before the store set the 52 tok/s reading aside, the history is %+v; want it the one move, worse", moved)
	}
	testcheck.Must(scorecard.SetAsideContended(ctx, store, []artifact.ID{contended}, []string{"go.exe"}))(t)
	if moved := history(); len(moved.Moves) != 0 || moved.Previous != "contended" || moved.Current != "newest" {
		t.Errorf("once the store set the 52 tok/s reading aside, the history from %q to %q is %+v; want no move, the 40 compared with the 40 before it",
			moved.Previous, moved.Current, moved.Moves)
	}
}
