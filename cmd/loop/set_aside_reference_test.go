package main

import (
	"fmt"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodb"
	"overgo/internal/plan"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestASetAsideReadingIsNoReference holds the rows a publication files to the store's judgement of the readings its
// cells are compared with (set-aside-references): a reading the store set aside after its record was published is no
// baseline and widens no allowance. d0d0199's Qwen3.5-4B peak memory, read beside other work and set aside since
// (SQA-739), stood as the baseline of two false declines, and would have allowed the peak at 4096 tokens 571 MB. Here
// the model's peak reads quiet once and then beside other work, and its peak at 4096 tokens quiet four times with a
// contended reading among them; the publication reads the quiet peak again, and 200 MB more at 4096 tokens. The one
// row filed restores the peak at 4096 tokens to the quiet level.
func TestASetAsideReadingIsNoReference(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	storeRoot := filepath.Join(t.TempDir(), "store")
	store := testcheck.Must(overgodb.Create(storeRoot))(t)
	model := testutil.ArtifactID(t, artifact.KindModel, "loop-set-aside-model")
	steady := testutil.ArtifactID(t, artifact.KindModel, "loop-steady-model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "loop-set-aside-environment")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "loop-set-aside-recipe")
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "set-aside/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: steady}, {ID: environment}, {ID: served}}}))(t)
	started := int64(0)
	attempt := func(of artifact.ID) artifact.ID {
		t.Helper()
		started++
		observation := testcheck.Must(runrecord.NewServingObservation(runrecord.ServingObservation{
			Model: of, Recipe: served, Environment: environment, Task: recipe.TaskInference, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: started, MeasuredNS: uint64(time.Millisecond), Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Millisecond)}},
		}))(t)
		testcheck.Must(store.Commit(ctx, testcheck.Must(observation.Batch("set-aside/"+observation.ID.String()))(t)))(t)
		return observation.ID
	}
	const quiet, contended, larger, steadyPeak, prompt = 9905024640, 9762234880, 10105024640, 5000000000, 4096
	lengthMetric := fmt.Sprintf("peak device memory, a fresh prompt of %d tokens, its size read once before on the loaded model", prompt)
	peak := func(value float64, source artifact.ID, metricName string, at int) scorecard.Cell {
		return scorecard.Cell{Value: value, Unit: "bytes", Source: source, Environment: environment, Prompt: at,
			Contract: scorecard.Contract{Metric: metricName, Origin: "serving", Scope: served}}
	}
	unread := func() map[metric.Name]scorecard.Cell {
		cells := map[metric.Name]scorecard.Cell{}
		for _, column := range metric.Columns {
			cells[column] = scorecard.Cell{Reason: "not read by this test", NotApplicable: true}
		}
		return cells
	}
	// record is a record whose model reads own, nothing where it is zero, and length at the prompt, beside the steady
	// model's peak, read the same in every record: its column's judged cell, which allows nothing.
	var aside []artifact.ID
	record := func(commit string, own, length float64) scorecard.Record {
		cells, steadyCells := unread(), unread()
		if own != 0 {
			source := attempt(model)
			cells[metric.PeakMemory] = peak(own, source, "peak device memory", 0)
			if own == contended {
				aside = append(aside, source)
			}
		}
		source := attempt(model)
		if length == contended {
			aside = append(aside, source)
		}
		steadyCells[metric.PeakMemory] = peak(steadyPeak, attempt(steady), "peak device memory", 0)
		return scorecard.Record{Commit: commit, Rows: []scorecard.Row{
			{Model: model, Name: "Qwen3.5-4B", Task: recipe.TaskInference, Cells: cells, Lengths: []scorecard.Cell{peak(length, source, lengthMetric, prompt)}},
			{Model: steady, Name: "steady", Task: recipe.TaskInference, Cells: steadyCells},
		}}
	}
	records := filepath.Join(t.TempDir(), "scorecards")
	published := time.Date(2026, time.December, 10, 6, 29, 2, 0, time.UTC)
	for index, read := range [][2]float64{{0, quiet}, {0, quiet}, {0, quiet}, {quiet, contended}, {contended, quiet}, {quiet, larger}} {
		testcheck.Must(scorecard.Publish(records, published.Add(time.Duration(index)*time.Hour), record("measured", read[0], read[1])))(t)
	}
	testcheck.Must(scorecard.SetAsideContended(ctx, store, aside, []string{"go.exe"}))(t)
	testcheck.NoError(t, store.Close())

	world := improvement{ctx: ctx, root: t.TempDir(), plan: emptyPlan(t), records: records, store: storeRoot}
	testcheck.NoError(t, world.file("measured"))
	document := testcheck.Must(plan.Load(world.plan))(t)
	filed := slices.DeleteFunc(document.Items, func(item plan.Item) bool { return !strings.HasPrefix(item.ID, "scorecard-regressed-") })
	restore := " -target " + strconv.FormatFloat(quiet, 'g', -1, targetBits)
	if len(filed) != 1 || !strings.HasSuffix(filed[0].Steps[0].Verify, restore) || !strings.Contains(filed[0].Steps[0].Rationale, fmt.Sprint(prompt)) {
		var rows []string
		for _, item := range filed {
			rows = append(rows, item.Steps[0].Verify+": "+item.Steps[0].Rationale)
		}
		t.Fatalf("the publication filed %d decline(s):\n%s\nwant one, the peak at %d tokens restored to the quiet %s; a peak compared with the set-aside reading is no decline, and one 200 MB larger at %d tokens is not allowed by it",
			len(filed), strings.Join(rows, "\n"), prompt, restore, prompt)
	}
}
