package scorecard

import (
	"slices"
	"strconv"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testutil"
)

// TestServingEnvironmentChangeIsUnknown holds a serving value to the environment it was measured
// in: a throughput measured on one recipe in one environment and again in another is Unknown, not
// a change a user would read as a gain or a loss, and so is one whose environment only one of the
// two cells names. A baseline published before environments were recorded says nothing of where it
// ran, so neither a gain nor a decline is read against it, and the reason shows the missing name as
// empty. The same environment still compares, and so do two cells that both name none: a loss
// between those is still a decline. That last rule is kept on purpose. Two serving cells that
// both name none are two records published before environments were recorded, which only the
// page's history reads side by side; a record built now names an environment on every serving
// cell. Reading such a pair as Unknown would say nothing more of where either ran, and would
// drop a decline the two numbers do show.
func TestServingEnvironmentChangeIsUnknown(t *testing.T) {
	t.Parallel()
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "served")
	process, device := testutil.ArtifactID(t, artifact.KindEvidence, "process"), testutil.ArtifactID(t, artifact.KindEvidence, "device")
	cell := func(value float64, environment artifact.ID) Cell {
		return Cell{Value: value, Unit: "tok/s", Environment: environment, Contract: Contract{Metric: string(metric.Throughput), Origin: originServing, Scope: recipeID}}
	}
	for name, test := range map[string]struct {
		before, after Cell
		verdict       Verdict
		why           string
	}{
		"another environment":              {cell(40, process), cell(45, device), Unknown, "the reference under " + strconv.Quote(process.String())},
		"the same environment":             {cell(40, device), cell(45, device), holding, ""},
		"a baseline with none":             {cell(40, artifact.ID{}), cell(45, device), Unknown, `the reference under ""`},
		"a loss from a baseline with none": {cell(40, artifact.ID{}), cell(30, device), Unknown, `the reference under ""`},
		"a record measured with none":      {cell(40, device), cell(45, artifact.ID{}), Unknown, `measured under environment ""`},
		"neither names one":                {cell(40, artifact.ID{}), cell(45, artifact.ID{}), holding, ""},
		"a loss where neither names one":   {cell(40, artifact.ID{}), cell(30, artifact.ID{}), regressed, "-25.0%"},
		"another environment and loss":     {cell(40, process), cell(30, device), Unknown, ""},
	} {
		if verdict, why := holds(metric.Throughput, test.before, test.after); verdict != test.verdict || !strings.Contains(why, test.why) {
			t.Errorf("%s: holds = %q (%s), want %q with a reason containing %q", name, verdict, why, test.verdict, test.why)
		}
	}
	// A like-for-like driver comparison has a recorded source and the same
	// policy and request. Only the previous measurements supply variation.
	before, after := cell(40, process), cell(41, device)
	before.CodeCommit, after.CodeCommit = "same-source", "same-source"
	before.Driver, after.Driver = "driver one", "driver two"
	before.allowed = 1
	if got, why := holds(metric.Throughput, before, after); got != holding {
		t.Fatalf("one reading inside prior variation: %s %s", got, why)
	}
	after.Value, after.Spread = 36, 0.5
	if got, why := holds(metric.Throughput, before, after); string(got) != "environment change" || !strings.Contains(why, "40 to 36") {
		t.Fatalf("same code moved outside the prior variation: %s %s", got, why)
	}
	for _, change := range []func(*Cell){
		func(c *Cell) { c.CodeCommit = "other-source" },
		func(c *Cell) { c.Driver = before.Driver },
		func(c *Cell) { c.Policy = testutil.ArtifactID(t, artifact.KindProfile, "another") },
		func(c *Cell) { c.Start = runrecord.LoadStartResident },
		func(c *Cell) { c.Contract.Scope = testutil.ArtifactID(t, artifact.KindRecipe, "another") },
	} {
		mixed := after
		change(&mixed)
		if got, _ := holds(metric.Throughput, before, mixed); got != Unknown {
			t.Fatalf("mixed or unidentified change earned %s", got)
		}
	}

	// Without provenance, moving environments still yields Unknown.
	model := testutil.ArtifactID(t, artifact.KindModel, "served-model")
	row := func(throughput Cell) Row {
		cells := map[metric.Name]Cell{metric.Throughput: throughput}
		for _, column := range metric.Columns {
			if _, found := cells[column]; !found {
				cells[column] = Cell{Reason: "no record measures it"}
			}
		}
		return Row{Model: model, Name: "served", Task: recipe.TaskInference, Cells: cells}
	}
	matched := History{records: []Record{{Commit: "a", Rows: []Row{row(before)}}, {Commit: "b", Rows: []Row{row(after)}}}}
	if moves := Moves(matched); len(moves) != 1 || string(moves[0].Kind) != "environment change" || moves[0].Advantage() != 0 {
		t.Fatalf("a shift under a new driver was counted as a product change: %+v", moves)
	}
	moves := Moves(History{records: []Record{{Commit: "a", Rows: []Row{row(cell(40, process))}}, {Commit: "b", Rows: []Row{row(cell(45, device))}}}})
	if len(moves) != 1 || moves[0].Kind != MoveUnknown {
		t.Fatalf("moves = %+v, want the one throughput move read as unknown, not changed", moves)
	}
}

// TestMovesBetweenRecords compares a history of two published records through
// the promotion's comparison: a value that changed on one contract, a cell that
// gained or lost its measure, a cell measured on another contract (Unknown,
// never better or worse), a row that came and one that went; a rising
// throughput improved and a rising cost did not, a held-out quality by its
// own direction; and rows pair by model, so two sharing a name never trade
// baselines.
func TestMovesBetweenRecords(t *testing.T) {
	t.Parallel()
	model := func(name string) artifact.ID { return testutil.ArtifactID(t, artifact.KindModel, name) }
	cell := func(column metric.Name, value float64, unit string) Cell {
		return Cell{Value: value, Unit: unit, Contract: Contract{Metric: string(column), Origin: originServing}}
	}
	// A published record carries a cell for every column, a gap naming its reason.
	row := func(id artifact.ID, name string, cells map[metric.Name]Cell) Row {
		for _, column := range metric.Columns {
			if _, found := cells[column]; !found {
				cells[column] = Cell{Reason: "no record measures it"}
			}
		}
		return Row{Model: id, Name: name, Task: recipe.TaskInference, Cells: cells}
	}
	quality := func(value float64, suite string) Cell {
		return Cell{Value: value, Unit: "accuracy", Direction: runrecord.DirectionMinimize,
			Contract: Contract{Metric: "perplexity", Origin: originServing, Suite: suite}}
	}
	alpha, twin, retired := model("alpha"), model("twin"), model("retired")
	before := Record{Commit: "a", Rows: []Row{
		row(alpha, "alpha", map[metric.Name]Cell{
			metric.Throughput: cell(metric.Throughput, 40, "tok/s"), metric.FirstOutput: cell(metric.FirstOutput, 100, "ms"),
			metric.Quality: quality(12, "wikitext"), metric.PeakMemory: {Reason: "no benchmark record"}, metric.Load: cell(metric.Load, 5, "ms"),
		}),
		row(twin, "same name", map[metric.Name]Cell{metric.Throughput: cell(metric.Throughput, 10, "tok/s")}),
		row(retired, "retired", map[metric.Name]Cell{metric.Throughput: cell(metric.Throughput, 9, "tok/s")}),
	}}
	elsewhere := cell(metric.Load, 6, "ms")
	elsewhere.Contract.Scope = model("other recipe")
	after := Record{Commit: "b", Rows: []Row{
		row(alpha, "alpha", map[metric.Name]Cell{
			metric.Throughput: cell(metric.Throughput, 45, "tok/s"), metric.FirstOutput: cell(metric.FirstOutput, 130, "ms"),
			metric.Quality: quality(10, "wikitext"), metric.PeakMemory: cell(metric.PeakMemory, 8, "bytes"), metric.Load: elsewhere,
		}),
		row(twin, "same name", map[metric.Name]Cell{metric.Throughput: cell(metric.Throughput, 10, "tok/s")}),
		row(model("beta"), "same name", map[metric.Name]Cell{metric.Throughput: cell(metric.Throughput, 30, "tok/s")}),
	}}
	moves := Moves(History{records: []Record{before, after}})
	var got []string
	for _, move := range moves {
		got = append(got, move.Name+" "+string(move.Column)+" "+string(move.Kind))
	}
	want := []string{"alpha first-output changed", "alpha throughput changed", "alpha held-out-quality changed",
		"alpha load-time unknown", "alpha peak-device-memory measured", "same name  added", "retired  removed"}
	if !slices.Equal(got, want) {
		t.Fatalf("moves = %q, want %q", got, want)
	}
	if moves[0].Advantage() >= 0 || moves[1].Advantage() <= 0 || moves[2].Advantage() <= 0 {
		t.Fatalf("a slower first output improved, a faster throughput or a lower perplexity did not: %+v", moves[:3])
	}
	if moves[3].Reason == "" || moves[3].Advantage() != 0 {
		t.Fatalf("a cell measured on another contract moved as better or worse: %+v", moves[3])
	}
	if none := Moves(History{records: []Record{after, after}}); len(none) != 0 {
		t.Fatalf("a record moved against itself: %+v", none)
	}
}

// TestMovesCompareEachCellWithItsEarlierReading holds the moves of a history of three records to the newest record and
// the one before it: a cell is compared with its newest earlier reading, so one the store set aside in the record
// before the newest (judgedHistory) is compared with the reading before that and has not moved; a row the record
// before the newest held and the newest does not was removed, one it did not hold was added, though an older record
// held it, and a row gone before it moved before it, not now.
func TestMovesCompareEachCellWithItsEarlierReading(t *testing.T) {
	t.Parallel()
	model := func(name string) artifact.ID { return testutil.ArtifactID(t, artifact.KindModel, name) }
	row := func(id artifact.ID, name string, throughput Cell) Row {
		cells := map[metric.Name]Cell{metric.Throughput: throughput}
		for _, column := range metric.Columns {
			if _, found := cells[column]; !found {
				cells[column] = Cell{Reason: "no record measures it"}
			}
		}
		return Row{Model: id, Name: name, Task: recipe.TaskInference, Cells: cells}
	}
	rate := func(value float64) Cell {
		return Cell{Value: value, Unit: "tok/s", Contract: Contract{Metric: string(metric.Throughput), Origin: originServing}}
	}
	aside := Cell{Reason: "set aside since it was published"}
	alpha, gone, back, left := model("alpha"), model("gone long ago"), model("back again"), model("left now")
	history := History{records: []Record{
		{Commit: "a", Rows: []Row{row(alpha, "alpha", rate(40)), row(gone, "gone long ago", rate(9)), row(back, "back again", rate(20))}},
		{Commit: "b", Rows: []Row{row(alpha, "alpha", aside), row(left, "left now", rate(30))}},
		{Commit: "c", Rows: []Row{row(alpha, "alpha", rate(40)), row(back, "back again", rate(25))}},
	}}
	var got []string
	for _, move := range Moves(history) {
		got = append(got, move.Name+" "+string(move.Column)+" "+string(move.Kind))
	}
	if want := []string{"back again  added", "left now  removed"}; !slices.Equal(got, want) {
		t.Fatalf("moves = %q, want %q", got, want)
	}
}
