package scorecard

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestASlowQualityDeclineIsFiledAgainstItsLevel: a model that loses one case a run never loses enough from one reading to
// the next to be filed. Judged against the best of its newest readings and by that reading's cases, five cases gone stay
// unfiled, and six, the fewest the paired test lets stand, are filed on each of its qualities, the headline and the others.
func TestASlowQualityDeclineIsFiledAgainstItsLevel(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	root, store, model, read := pairedReadings(t)
	var records []Record
	for lost, commit := range []string{"a", "b", "c", "d", "e", "f", "1"} {
		cells := map[metric.Name]Cell{}
		for _, column := range metric.Columns {
			cells[column] = inapplicable("not measured in this fixture")
		}
		cells[metric.Quality] = read(commit, 0, 10+lost)
		second := cells[metric.Quality]
		second.Contract.Suite = "second"
		records = append(records, Record{Commit: commit, Rows: []Row{{
			Model: model, Name: "paired", Task: recipe.TaskInference, Cells: cells, Heldout: []Cell{second},
		}}})
	}
	testcheck.NoError(t, store.Close())
	// declines is what the record's quality gaps come to against a reference, after Supported has judged them by their cases.
	declines := func(record Record, reference *Record) ([]Gap, []string) {
		t.Helper()
		gaps := slices.DeleteFunc(record.Gaps(reference), func(gap Gap) bool { return gap.quality() == nil })
		if len(gaps) != len(record.Rows[0].Measured(metric.Quality)) {
			t.Fatalf("%s moved %d qualities: %+v", record.Commit, len(gaps), gaps)
		}
		return Supported(ctx, root, gaps)
	}
	last := len(records) - 1
	if kept, dropped := declines(records[last], Earlier(History{records: records})); len(kept) != 0 || !strings.Contains(dropped[0], "1 of the 40 cases") {
		t.Fatalf("one case against the reading before it: kept %+v and dropped %q, want it dropped", kept, dropped)
	}
	if kept, dropped := declines(records[last-1], Reference(History{records: records[:last]})); len(kept) != 0 || !strings.Contains(dropped[0], "5 of the 40 cases") {
		t.Fatalf("five cases gone from the level: kept %+v and dropped %q, want them dropped", kept, dropped)
	}
	kept, dropped := declines(records[last], Reference(History{records: records}))
	if len(kept) != 2 || len(dropped) != 0 {
		t.Fatalf("six cases gone from the level: kept %+v and dropped %q, want both qualities filed", kept, dropped)
	}
	// The row filed for the decline finds its cell by the key and reads it not yet back at its target.
	if err := (History{records: records}).Restored(records[last].Rows, map[string]Target{kept[0].Key: {Value: kept[0].Target}}); err == nil || !strings.Contains(err.Error(), "not back at its restoration target") {
		t.Fatalf("the decline's verifier reads %v, want its cell found and not restored", err)
	}
	for _, gap := range kept {
		if !strings.Contains(gap.Detail, "6 of the 40 cases") || gap.Target != records[0].Rows[0].Cells[metric.Quality].Value {
			t.Fatalf("the decline reads %+v, want it judged from the first reading", gap)
		}
	}
}

// TestAPerfectZeroIsAQualitysLevel: a rate of errors that read zero stays the level a later rise is judged against, on the
// headline and on a model's other suites.
func TestAPerfectZeroIsAQualitysLevel(t *testing.T) {
	t.Parallel()
	model := testutil.ArtifactID(t, artifact.KindModel, "speech")
	contract := func(suite string) Contract {
		return Contract{Metric: "word_error_rate", Origin: originEvaluation, Suite: suite, Comparison: testutil.ArtifactID(t, artifact.KindProfile, suite)}
	}
	read := func(suite string, value float64) Cell {
		return Cell{
			Value: value, Direction: runrecord.DirectionMinimize, Contract: contract(suite),
			Source: testutil.ArtifactID(t, artifact.KindEvaluation, fmt.Sprintf("%s %g", suite, value)),
		}
	}
	var records []Record
	for _, value := range []float64{0, 0.01, 0.02} {
		cells := map[metric.Name]Cell{metric.Quality: read("store/first", value)}
		records = append(records, Record{Rows: []Row{{
			Model: model, Name: "speech", Task: recipe.TaskSpeech, Cells: cells, Heldout: []Cell{read("store/second", value)},
		}}})
	}
	reference := Reference(History{records: records})
	headline := reference.Rows[0].Cells[metric.Quality]
	if headline.Value != 0 || headline.Source != records[0].Rows[0].Cells[metric.Quality].Source {
		t.Fatalf("the headline's level is %+v, want the zero it read first", headline)
	}
	if other := reference.Rows[0].Heldout; len(other) != 1 || other[0].Value != 0 {
		t.Fatalf("the other suite's level is %+v, want the zero it read first", other)
	}
}
