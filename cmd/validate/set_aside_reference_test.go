package main

import (
	"bytes"
	"fmt"
	"maps"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestASetAsideReadingIsNoReference holds a decline's verifier to the store's judgement of the readings it compares with
// (set-aside-references): a reading the store set aside after its record was published is no baseline. d0d0199's
// Qwen3.5-4B peak memory, read beside other work and set aside since (SQA-739), stood as the baseline of two false
// declines. Here the forecast model's first output reads 20 ms, as the scorecard reads it now, in one record, and 5 ms
// from an attempt read beside other work in the next, which the store has set aside since; another model's first
// output, read the same five times, is its column's judged cell, which allows nothing. The decline of 20 ms from 5 ms is
// closed.
func TestASetAsideReadingIsNoReference(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	roots, repo := measuredFixture(t)
	store := testcheck.Must(overgodb.Open(roots.Store))(t)
	current := testcheck.Must(scorecard.Build(ctx, store))(t)
	at := slices.IndexFunc(current.Rows, func(row scorecard.Row) bool { return row.Task == recipe.TaskForecast })
	if at < 0 || !current.Rows[at].Cells[metric.FirstOutput].Measured() {
		t.Fatalf("the fixture's scorecard reads no forecast first output: %+v", current.Rows)
	}
	forecast := current.Rows[at]
	quiet := forecast.Cells[metric.FirstOutput]
	const contendedPrefill = 5 * time.Millisecond
	observation := testcheck.Must(runrecord.PublishServingObservation(ctx, store, runrecord.ServingObservation{
		Version: artifact.InitialDocumentVersion, Model: forecast.Model, Recipe: quiet.Contract.Scope, Environment: quiet.Environment,
		Task: recipe.TaskForecast, Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: int64(time.Hour),
		MeasuredNS: uint64(contendedPrefill), Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: uint64(contendedPrefill)}},
	}))(t)
	testcheck.Must(scorecard.SetAsideContended(ctx, store, []artifact.ID{observation.ID}, []string{"go.exe"}))(t)
	testcheck.NoError(t, store.Close())
	contended := quiet
	contended.Value, contended.Source = float64(contendedPrefill.Milliseconds()), observation.ID

	// reading is a record of the forecast row reading first, none where it is not measured, beside a steady model's
	// first output.
	reads := func(first scorecard.Cell) scorecard.Row {
		row := forecast
		row.Cells = maps.Clone(forecast.Cells)
		row.Cells[metric.FirstOutput] = first
		return row
	}
	steady := testutil.ArtifactID(t, artifact.KindModel, "validate-steady-model")
	reading := func(index int, first scorecard.Cell) scorecard.Record {
		steadyCells := map[metric.Name]scorecard.Cell{}
		for _, column := range metric.Columns {
			steadyCells[column] = scorecard.Cell{Reason: "not read by this test", NotApplicable: true}
		}
		steadyCells[metric.FirstOutput] = scorecard.Cell{Value: quiet.Value, Unit: quiet.Unit, Environment: quiet.Environment, Contract: quiet.Contract,
			Source: testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprint("validate-steady-reading-", index))}
		return scorecard.Record{Commit: fmt.Sprint("reading ", index), Machine: current.Machine,
			Rows: []scorecard.Row{reads(first), {Model: steady, Name: "steady", Task: recipe.TaskForecast, Cells: steadyCells}}}
	}
	unmeasured := scorecard.Cell{Reason: "not measured by this test"}
	published := time.Date(2026, time.December, 10, 6, 29, 2, 0, time.UTC)
	for index, first := range []scorecard.Cell{unmeasured, unmeasured, unmeasured, quiet, contended} {
		testcheck.Must(scorecard.Publish(scorecard.Directory(roots.Store), published.Add(time.Duration(index)*time.Hour), reading(index, first)))(t)
	}
	filed := slices.DeleteFunc(current.Gaps(&scorecard.Record{Rows: []scorecard.Row{reads(contended)}}), func(gap scorecard.Gap) bool {
		return gap.Kind != metric.Regressed || !strings.Contains(gap.Title, string(metric.FirstOutput))
	})
	if len(filed) != 1 {
		t.Fatalf("the first output against the set-aside reading files %+v, want its one decline", filed)
	}
	var output bytes.Buffer
	if err := runArgsIn(ctx, roots, []string{"-scorecard", "-root", repo, "-gap", filed[0].Key}, &output); err != nil || !strings.Contains(output.String(), "is closed") {
		t.Fatalf("the decline of the forecast's %g ms from the set-aside %g ms reads (%v, %q); want it closed, the set-aside reading no baseline",
			quiet.Value, contended.Value, err, output.String())
	}
}
