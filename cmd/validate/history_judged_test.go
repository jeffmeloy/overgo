package main

import (
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/dataroot"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/runrecordtest"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestNoPublishedRecordIsReadUnjudged holds the README and the record a run reaches its cells from to the store's
// judgement of the readings they read (scorecard-history-boundary, SQA-764): a serving reading the store set aside
// after its record was published is no figure of the README's and no reading of its cell. A model's warm decode rate
// reads 2,540 tok/s in the one record this machine published, its only reading; while it stands, -readme writes it
// into the speed table and a run given no model leaves the cell to it. Once the store sets the attempt aside, the
// README writes no row of the model and the run measures the cell again. Both had read the published record raw: the
// README kept the figure, and the run counted the cell as measured and skipped it.
func TestNoPublishedRecordIsReadUnjudged(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	root := t.TempDir()
	roots := dataroot.ForBase(t.TempDir())
	store := overgodbtest.Create(t, roots.Store)
	model := testutil.ArtifactID(t, artifact.KindModel, "validate-history-model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "validate-history-environment")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "validate-history-recipe")
	read := runrecordtest.ServingAttempts(t, store, served, environment, model)(model)
	cells := map[metric.Name]scorecard.Cell{}
	for _, column := range metric.Columns {
		cells[column] = scorecard.Cell{Reason: "not read by this test", NotApplicable: true}
	}
	cells[metric.Throughput] = scorecard.Cell{Value: 2540, Unit: "tok/s", Source: read, Environment: environment,
		Contract: scorecard.Contract{Metric: "output tokens over decode time, a request again on a loaded model", Origin: "serving", Scope: served}}
	testcheck.Must(scorecard.Publish(scorecard.Directory(roots.Store), time.Date(2026, time.December, 10, 6, 0, 0, 0, time.UTC), scorecard.Record{
		Commit: strings.Repeat("c", 40), Machine: testcheck.Must(runrecord.ThisMachine())(t),
		Rows: []scorecard.Row{{Model: model, Name: "judged-model", Task: recipe.TaskInference, Cells: cells}},
	}))(t)

	readme := filepath.Join(root, readmeFile)
	written := func() string {
		t.Helper()
		testcheck.NoError(t, os.WriteFile(readme, []byte(readmeSpeedBegin+"\n"+readmeSpeedEnd+"\n"), readmeMode))
		testcheck.NoError(t, runArgsIn(ctx, roots, []string{"-root", root, "-readme"}, io.Discard))
		return string(testcheck.Must(os.ReadFile(readme))(t))
	}
	cell := Selected{ModelValidation: ModelValidation{Model: model, Kind: recipe.TaskInference, Validation: servingValidation}}
	chosen := func() Plan {
		t.Helper()
		return Plan{Run: []Selected{cell}}.Chosen(func(ModelValidation) bool { return false }, testcheck.Must(reachedFrom(ctx, root, roots.Store))(t))
	}
	if table := written(); !strings.Contains(table, "| judged-model |") || !strings.Contains(table, "2,540 tok/s") {
		t.Fatalf("while the reading stands, -readme wrote\n%s\nwant the model's 2,540 tok/s", table)
	}
	if plan := chosen(); len(plan.Run) != 0 || len(plan.NotChosen) != 1 {
		t.Fatalf("while the reading stands, a run given no model runs %+v; want the cell left to its reading", plan.Run)
	}

	testcheck.Must(scorecard.SetAsideContended(ctx, store, []artifact.ID{read}, []string{"go.exe"}))(t)
	if table := written(); strings.Contains(table, "judged-model") {
		t.Errorf("once the store set the reading aside, -readme wrote\n%s\nwant no row of the model, which nothing measures now", table)
	}
	if plan := chosen(); len(plan.Run) != 1 || len(plan.NotChosen) != 0 {
		t.Errorf("once the store set the reading aside, a run given no model runs %+v and leaves %+v; want the cell measured again, its only reading gone",
			plan.Run, plan.NotChosen)
	}
}
