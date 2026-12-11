package scorecard

import (
	"cmp"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestASetAsideReadingIsNoReference holds a comparison to the store's judgement of the readings it compares with
// (set-aside-references): a reading whose attempt the store set aside after its record was published neither stands as
// the baseline nor enters the window an allowance is read from. d0d0199's Qwen3.5-4B peak memory at 4096 tokens read
// 9762234880 bytes beside other work, between readings of 9905024640, and was set aside once its record was published
// (SQA-739). It stood as the baseline of two false declines, and the next publication would have allowed the cell 571 MB,
// eight times the median move it made.
func TestASetAsideReadingIsNoReference(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	root := t.TempDir()
	store := overgodbtest.Open(t, root)
	model := testutil.ArtifactID(t, artifact.KindModel, "set-aside-model")
	steady := testutil.ArtifactID(t, artifact.KindModel, "steady-model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "set-aside-environment")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "set-aside-recipe")
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "set-aside/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: steady}, {ID: environment}, {ID: served}}}))(t)
	started := int64(0)
	// attempt commits a serving attempt of the model that succeeded and timed its load, newer than every one before it.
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
	const quiet, contended, steadyPeak, prompt = 9905024640, 9762234880, 5000000000, 4096
	// rows are a record's two rows: the model's peak memory, a gap where own is zero, and its peak at the prompt, each
	// read from an attempt of its own, and the steady model's peak.
	rows := func(own, length float64) (sources []artifact.ID, read []Row) {
		cells := map[metric.Name]Cell{metric.PeakMemory: gap("not read")}
		sources = []artifact.ID{attempt(model), attempt(model)}
		if own != 0 {
			cells[metric.PeakMemory] = Cell{Value: own, Unit: "bytes", Source: sources[0], Environment: environment, Contract: Contract{Metric: "peak device memory", Origin: originServing, Scope: served}}
		}
		lengths := []Cell{{Value: length, Unit: "bytes", Source: sources[1], Environment: environment, Prompt: prompt, Contract: Contract{Metric: lengthPeakMetric(prompt), Origin: originServing, Scope: served}}}
		steadyCell := Cell{Value: steadyPeak, Unit: "bytes", Source: attempt(steady), Environment: environment, Contract: Contract{Metric: "peak device memory", Origin: originServing, Scope: served}}
		return sources, []Row{
			{Model: model, Name: "Qwen3.5-4B", Task: recipe.TaskInference, Cells: cells, Lengths: lengths},
			{Model: steady, Name: "steady", Task: recipe.TaskInference, Cells: map[metric.Name]Cell{metric.PeakMemory: steadyCell}},
		}
	}
	// The model's peak reads quiet in the fourth record and beside other work in the fifth; its peak at the prompt reads
	// quiet in each but the fourth, read beside other work. The steady model's peak reads the same in all five, the
	// column's one judged cell, which allows nothing and lends a young peak no share of it.
	var records []Record
	var aside []artifact.ID
	for index, read := range [][2]float64{{0, quiet}, {0, quiet}, {0, quiet}, {quiet, contended}, {contended, quiet}} {
		sources, published := rows(read[0], read[1])
		for at, value := range read {
			if value == contended {
				aside = append(aside, sources[at])
			}
		}
		records = append(records, Record{Commit: fmt.Sprint("reading ", index), Rows: published})
	}
	testcheck.Must(SetAsideContended(ctx, store, aside, []string{"go.exe"}))(t)
	_, next := rows(quiet, quiet)
	current := Record{Commit: "next", Rows: next}

	history := testcheck.Must(ReadHistory(ctx, root, append(slices.Clone(records), current)))(t)
	if published := records[len(records)-1].Rows[0].Cells[metric.PeakMemory]; published.Value != contended {
		t.Fatalf("judging the records changed the published record's reading to %+v, want it as published", published)
	}
	reference := Reference(history)
	if reference == nil || len(reference.Rows) == 0 || reference.Rows[0].Model != model {
		t.Fatalf("the reference is %+v, want the model's row first", reference)
	}
	if baseline := reference.Rows[0].Cells[metric.PeakMemory]; slices.Contains(aside, baseline.Source) || baseline.Value != quiet {
		t.Errorf("the peak memory's baseline is %.0f bytes from %s, set aside %t; want the quiet %d bytes read before it",
			baseline.Value, baseline.Source, slices.Contains(aside, baseline.Source), int64(quiet))
	}
	if filed := slices.DeleteFunc(current.Gaps(reference), func(gap Gap) bool { return gap.Kind != metric.Regressed }); len(filed) != 0 {
		t.Errorf("a quiet reading at the quiet level filed %d decline(s), against the set-aside reading: %+v", len(filed), filed)
	}
	lengths := reference.Rows[0].LengthCells(metric.PeakMemory)
	if len(lengths) != 1 {
		t.Fatalf("the reference reads the peak at %d tokens as %+v, want one cell", prompt, lengths)
	}
	// The four quiet readings, all of one value, move nothing, and are too few to judge the cell, which is Unknown and
	// takes no share from the steady model's. With the contended reading among them the five would judge it: the median
	// of their four moves is half of 142789760 bytes, and eight times it 571159040.
	if at := lengths[0]; at.allowed != 0 || at.Value != quiet || !strings.Contains(at.unjudged, "4 earlier readings") {
		t.Errorf("the peak at %d tokens holds %.0f bytes and is allowed %.0f (%s); want the quiet %d, unknown for its four quiet readings",
			prompt, at.Value, at.allowed, cmp.Or(at.unjudged, "judged by its own readings"), int64(quiet))
	}
}
