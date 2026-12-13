package scorecard

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestADeclineIsFixedOrWaitsOnTheOwner holds a decline to its own environment's earlier readings and nothing else
// (retire-declared-trades). A trades file the scorecard read accepted Qwen3.8-27B's drafting memory at 23986858944
// bytes and filed the cell only past that level. Read at that level after readings near 22.7 GB, the cell is a decline,
// filed to be restored to what those readings allow; a later publication files it under the same key, so the row filed
// for it, and an owner's decision that names that row, keep naming it; and the row's verifier reads the cell open at that
// level and closed once it is back. Against readings already at that level, as the Linux baseline holds each past trade's,
// the same reading files nothing: the level is the baseline.
func TestADeclineIsFixedOrWaitsOnTheOwner(t *testing.T) {
	t.Parallel()
	// The model the retired trades file named for Qwen3.8-27B, and the level it accepted the drafting memory at.
	model := testcheck.Must(artifact.ParseID("model:sha256:73dc8d6fd4500f7b9bb76b801e4de3c0e8df971c86163e3cd348e64e2bc74ea6"))(t)
	const accepted = 23986858944.0
	contract := Contract{Metric: "peak device memory", Origin: originServing, Scope: testutil.ArtifactID(t, artifact.KindRecipe, "drafting")}
	row := func(value float64) Row {
		served := measuredFixture(model, map[metric.Name]Cell{metric.PeakMemory: {Value: value, Unit: "bytes", Contract: contract}})
		served.Name = "Qwen3.8-27B"
		return served
	}
	// published is a record of each of readings, then one of newest; declines is what the publication of newest files of
	// the cell.
	published := func(readings []float64, newest float64) History {
		var records []Record
		for _, value := range append(slices.Clone(readings), newest) {
			records = append(records, Record{Commit: "measured", Rows: []Row{row(value)}})
		}
		return History{records: records}
	}
	declines := func(readings []float64, newest float64) []Gap {
		history := published(readings, newest)
		latest, _ := history.Newest()
		return slices.DeleteFunc(latest.Gaps(Reference(history)), func(gap Gap) bool { return gap.Kind != metric.Regressed })
	}
	plain := []float64{22.70e9, 22.73e9, 22.71e9, 22.72e9, 22.70e9, 22.73e9}
	filed := declines(plain, accepted)
	if len(filed) != 1 || !filed[0].Restore || !strings.HasPrefix(filed[0].Title, "Restore Qwen3.8-27B") {
		t.Fatalf("the accepted level after readings near 22.7 GB filed %+v, want one decline to restore", filed)
	}
	decline := filed[0]
	// The row keeps the target it was filed with (Gap), so only the key need be the same.
	if again := declines(append(slices.Clone(plain), accepted), accepted); len(again) != 1 || again[0].Key != decline.Key {
		t.Errorf("the next publication at that level filed %+v, want the same decline under %s", again, decline.Key)
	}
	// Its target is below the accepted level: the row's verifier reads the cell open there.
	filing, target := published(plain, accepted), map[string]Target{decline.Key: {Value: decline.Target}}
	if err := filing.Restored([]Row{row(accepted)}, target); err == nil || !strings.Contains(err.Error(), "not back at its restoration target") {
		t.Errorf("the decline's verifier at the accepted level reads %v, want it open", err)
	}
	if err := filing.Restored([]Row{row(plain[0])}, target); err != nil {
		t.Errorf("the decline's verifier back at %g reads %v, want it closed", plain[0], err)
	}
	level := []float64{23.98e9, 24.00e9, 23.99e9, 23.97e9, 24.00e9, 23.98e9}
	if held := declines(level, accepted); len(held) != 0 {
		t.Errorf("the accepted level after readings already at it filed %+v, want nothing", held)
	}
}
