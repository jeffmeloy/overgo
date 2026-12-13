package scorecard

import (
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testutil"
)

// TestAServedModelsDeclineIsFiledAcrossARecipeChange holds a served model's cell to its readings under every recipe it
// served. After five readings near 1128 ms under one recipe, a first output of 1742 ms on the recipe a new activation
// made is a decline, judged against the level the earlier recipe held and allowed what its readings step by; a move
// within that files nothing. The decline is keyed without its recipe, so the cell declined under a later recipe is found
// under the same key, and its key with the recipe in it, which a row filed before the key left the recipe out carries,
// still finds the cell.
//
// Qwen3.8 Flash Next's first output read 936 and 1128 ms on the records of 2026-10-25 and 2026-10-28, then 1742 on the
// recipe e0a7e5113 activated. Two readings say neither where the cell stands nor how far it moves, and the median share
// the column's judged cells were allowed, 352 ms of it, filed the 1742 as a decline: its own readings since allow it 6703
// ms. It is Unknown beside a model whose readings judge its own cell, which lends it nothing.
func TestAServedModelsDeclineIsFiledAcrossARecipeChange(t *testing.T) {
	t.Parallel()
	flash, steady := testutil.ArtifactID(t, artifact.KindModel, "flash"), testutil.ArtifactID(t, artifact.KindModel, "steady")
	recipe := func(name string) Contract {
		return Contract{Metric: "time to prefill", Origin: originServing, Scope: testutil.ArtifactID(t, artifact.KindRecipe, name)}
	}
	first, activated, later := recipe("first"), recipe("activated"), recipe("later")
	steadyRecipe := recipe("steady")
	cell := func(value float64, contract Contract) Cell {
		return Cell{Value: value, Unit: "ms", Contract: contract}
	}
	row := func(model artifact.ID, value float64, contract Contract) Row {
		return measuredFixture(model, map[metric.Name]Cell{metric.FirstOutput: cell(value, contract)})
	}
	// records are six readings of the steady model, the flash model's earlier readings under its first recipe in the last
	// of them, and then the newest record's readings of each.
	records := func(earlier []float64, newest float64, contract Contract) []Record {
		var built []Record
		for index, value := range []float64{100, 101, 99, 100, 101, 100} {
			record := Record{Commit: "earlier", Rows: []Row{row(steady, value, steadyRecipe)}}
			if from := 6 - len(earlier); index >= from {
				record.Rows = append(record.Rows, row(flash, earlier[index-from], first))
			}
			built = append(built, record)
		}
		return append(built, Record{Commit: "newest", Rows: []Row{row(flash, newest, contract), row(steady, 100, steadyRecipe)}})
	}
	newest := func(records []Record) Record { return records[len(records)-1] }
	declines := func(records []Record) []Gap {
		return slices.DeleteFunc(newest(records).Gaps(Reference(History{records: records})), func(gap Gap) bool { return gap.Kind != metric.Regressed })
	}
	settled := []float64{1128.1, 1131.0, 1125.2, 1129.4, 1127.8}

	filed := declines(records(settled, 1742.1, activated))
	if len(filed) != 1 || !strings.Contains(filed[0].Detail, "measured under "+activated.Scope.String()) || !strings.Contains(filed[0].Title, "to 1156.2 ms") || !strings.Contains(filed[0].Detail, "allowed 28.4;") {
		t.Fatalf("1742 ms under a new recipe after five readings near 1128 under the first = %+v, want one decline judged across the recipes by their readings, to be restored to the 1127.8 ms they held and the 28.4 they allow", filed)
	}
	if within := declines(records(settled, 1150, activated)); len(within) != 0 {
		t.Errorf("1150 ms under a new recipe after five readings near 1128 = %+v, want none: they allow eight times the 3.55 ms they step by", within)
	}
	if again := declines(records(settled, 1800, later)); len(again) != 1 || again[0].Key != filed[0].Key {
		t.Errorf("the decline under a later recipe = %+v, want it filed under the key of the decline under the activated recipe, %s", again, filed[0].Key)
	}
	flashRow := newest(records(settled, 1742.1, activated)).Rows[0]
	withRecipe := recipeRegressionKey(flashRow, metric.FirstOutput, flashRow.Cells[metric.FirstOutput])
	if err := (History{records: records(settled, 1742.1, activated)}).Restored([]Row{flashRow}, map[string]Target{withRecipe: {Value: filed[0].Target}}); err == nil || !strings.Contains(err.Error(), "not back at its restoration target") {
		t.Errorf("the cell found by its key with the recipe in it = %v, want found and not restored", err)
	}
	if withRecipe == filed[0].Key || !slices.Equal(filed[0].Aliases, []string{withRecipe}) {
		t.Errorf("the decline's other keys = %q beside %s, want the key with the activated recipe in it", filed[0].Aliases, filed[0].Key)
	}

	young := records([]float64{936.2, 1128.1}, 1742.1, activated)
	reference := Reference(History{records: young})
	var compared []Comparison
	for _, pair := range newest(young).Pairs(*reference) {
		if pair.After != nil && pair.After.Model == flash {
			compared = pair.Compare(metric.FirstOutput)
		}
	}
	if len(declines(young)) != 0 || len(compared) != 1 || compared[0].Verdict != Unknown || !strings.Contains(compared[0].Why, "2 earlier readings") {
		t.Errorf("Flash Next's 1742 ms after its 936 and 1128 = %+v and %+v, want no decline and the comparison unknown for its two readings", declines(young), compared)
	}
}
