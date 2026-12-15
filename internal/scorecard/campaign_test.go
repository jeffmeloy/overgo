package scorecard

import (
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestTheCampaignClosesOnlyWhenEveryCellHolds holds a campaign's close (History.CheckCampaign) to every cell of the
// newest record, judged three ways, each refusal naming the way that refused it:
//   - against the frozen baseline: a load that crept up a millisecond a record, each step inside what its readings
//     allow and the rolling level following it, is refused once it passes what the baseline's readings allowed
//   - against the rolling reference: a load that reached a better level after the baseline and lost it, while still
//     better than the baseline, is refused
//   - against its restoration target: a load the frozen and rolling references both hold, but short of the target its
//     decline was filed with, is refused, as is a target nothing in the history set
//
// A row or cell lost, one measured on another environment, load start or protocol, one too few readings judge, a stale
// row and a carried reading are each refused as unresolved, never passed. A load back at its target, holding every
// reference, closes.
func TestTheCampaignClosesOnlyWhenEveryCellHolds(t *testing.T) {
	t.Parallel()
	model := testutil.ArtifactID(t, artifact.KindModel, "served")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "device")
	// record is one publication of the served row: its load, timed from its files dropped, its first output at a long
	// prompt and its warm rate, each a reading of its own with five equal attempts, and its held-out accuracy.
	record := func(name string, load float64) Record {
		timing := func(measure string, value float64) Cell {
			return Cell{Source: testutil.ArtifactID(t, artifact.KindEvidence, name+measure), Environment: environment,
				Contract: Contract{Metric: measure, Origin: originServing}, Value: value, Repeats: slices.Repeat([]float64{value}, fewestReadings)}
		}
		loaded := timing("load", load)
		loaded.Start = runrecord.LoadStartDropped
		row := measuredFixture(model, map[metric.Name]Cell{metric.Load: loaded})
		row.Lengths = []Cell{timing(lengthFirstMetric(4096), 80)}
		row.Warm = []Cell{timing(warmRateMetric, 50)}
		row.Cells[metric.Quality] = Cell{Contract: Contract{Metric: "accuracy", Origin: originEvaluation, Suite: "choices", Protocol: "original",
			Comparison: testutil.ArtifactID(t, artifact.KindProfile, "judge")}, Source: testutil.ArtifactID(t, artifact.KindEvidence, name+"answer"),
			Direction: runrecord.DirectionMaximize, Value: 1}
		return Record{Name: name, Rows: []Row{row}}
	}
	check := func(why string, records []Record, targets map[string]Target, want, not string) {
		t.Helper()
		err := (History{records: records}).CheckCampaign("frozen", targets)
		switch {
		case want == "" && err != nil:
			t.Errorf("%s: the campaign does not close: %v", why, err)
		case want != "" && (err == nil || !strings.Contains(err.Error(), want)):
			t.Errorf("%s: the campaign closes or refuses with %v; want a refusal saying %q", why, err, want)
		case not != "" && err != nil && strings.Contains(err.Error(), not):
			t.Errorf("%s: the campaign refuses with %v; want nothing said %q", why, err, not)
		}
	}
	// The baseline filed its load as a decline from the 99 ms the record before it read five times, to be restored to 99.
	set, frozen := record("set", 99), record("frozen", 100)
	key := regressionKey(frozen.Rows[0], metric.Load, frozen.Rows[0].Cells[metric.Load])
	target := map[string]Target{key: {Value: 99}}

	// The baseline may be the newest record itself, the publication the close adopts (SQA-850): it holds against itself,
	// still owes each target its cell, and its rolling reference reads each cell's level from the records before it.
	check("a baseline that is the newest record", []Record{set, frozen}, nil, "", "")
	check("a baseline that is the newest record, its load short of its target", []Record{set, frozen}, target,
		key+" is open: its cell reads 100, not back at its restoration target 99", "frozen")
	check("a baseline not among the records", []Record{set}, nil, `the campaign needs its baseline "frozen"`, "")
	var level []Record
	for index := range 6 {
		level = append(level, record(fmt.Sprintf("level %d", index), float64(90+index%2)))
	}
	check("a baseline that is the newest record, its load past the level before it", append(level, frozen), nil, "rolling: served inference load-time regressed", "frozen:")
	check("a load back at its target", []Record{set, frozen, record("restored", 99)}, target, "", "")
	check("a load short of its target", []Record{set, frozen, record("short", 100)}, target, key+" is open: its cell reads 100, not back at its restoration target 99", "frozen")
	check("a target nothing filed and no cell carries", []Record{set, frozen, record("restored", 99)}, map[string]Target{"scorecard-regressed-0123456789abcdef": {Value: 99}},
		"scorecard-regressed-0123456789abcdef is open: no measured cell carries its key", "")
	elsewhere := record("elsewhere", 99)
	elsewhere.Machine = runrecord.Machine{Host: "other", OS: "linux", Arch: "amd64"}
	check("a record of another machine", []Record{frozen, elsewhere}, nil, "were read on different machines", "")

	// Before the baseline the load read 100 and 101 by turns, which allows it 8 ms; after it the load gains a millisecond
	// a record. Twelve records on, each step and the rolling level hold, and the load stands 12 ms over the baseline.
	var drift []Record
	for index := range 6 {
		drift = append(drift, record(fmt.Sprintf("before %d", index), float64(100+index%2)))
	}
	drift = append(drift, frozen)
	for index := range 12 {
		drift = append(drift, record(fmt.Sprintf("after %d", index), float64(101+index)))
	}
	check("a load that crept past the baseline", drift, nil, "frozen: served inference load-time regressed", "rolling")
	// After the baseline the load reached 90 and held it; then it read 99, still under the baseline's 100 and at the
	// target, but a loss of the level the campaign reached.
	improved := []Record{set, frozen}
	for index := range referenceWindow + 1 {
		improved = append(improved, record(fmt.Sprintf("improved %d", index), 90))
	}
	check("a load that lost a level reached since", append(improved, record("slipped", 99)), target, "rolling: served inference load-time regressed", "frozen")

	for _, test := range []struct {
		name, want string
		change     func(*Row)
	}{
		{"a long prompt read on another environment", "measured under environment", func(row *Row) { row.Lengths[0].Environment = artifact.ID{} }},
		{"a load timed from another start", "its load started from", func(row *Row) {
			cell := row.Cells[metric.Load]
			cell.Start = runrecord.LoadStartResident
			row.Cells[metric.Load] = cell
		}},
		{"an accuracy scored under another protocol", "the protocol is", func(row *Row) {
			cell := row.Cells[metric.Quality]
			cell.Contract.Protocol = "changed"
			row.Cells[metric.Quality] = cell
		}},
		{"a long prompt lost", "first-output unknown: no current value", func(row *Row) { row.Lengths = nil }},
		{"a warm request lost", "throughput unknown: no current value", func(row *Row) { row.Warm = nil }},
		{"a stale row", "row: served inference unknown: the row is stale: changed recipe", func(row *Row) { row.Stale = "changed recipe" }},
		{"a carried reading", "row: served inference throughput unknown: carried from its reading of", func(row *Row) { row.Warm[0].Carried = true }},
	} {
		now := record(test.name, 99)
		test.change(&now.Rows[0])
		check(test.name, []Record{set, frozen, now}, target, test.want, "")
	}
	lost := record("another model", 99)
	lost.Rows[0].Model = testutil.ArtifactID(t, artifact.KindModel, "other")
	check("a row lost", []Record{frozen, lost}, nil, "the record has no row for this model and task", "")
	young := record("frozen", 100)
	young.Rows[0].Lengths[0].Repeats = nil
	check("a cell too few readings judge", []Record{young, record("young", 99)}, target, "each fewer than the 5 that say what it holds", "")

	t.Run("selective serving measurements", func(t *testing.T) {
		now := record("standing decline", 120)
		row := &now.Rows[0]
		row.Warm[0].Newest = 1
		row.Warm = append(row.Warm, Cell{Newest: 1, Contract: Contract{Origin: originServing, Metric: userSizeTimeMetric}})
		for _, userSize := range []bool{false, true} {
			read := now.CarrySelected(time.Unix(1, 0), func(_ Row, cell Cell) bool { return cell.AtUserSize() == userSize })
			if warm := read.Rows[0].Warm; warm[0].Carried == userSize || warm[1].Carried != userSize {
				t.Errorf("user-size selected %t, carried warm %t and user-size %t", userSize, warm[0].Carried, warm[1].Carried)
			}
		}
		standing := now.CarrySelected(time.Unix(1, 0), func(Row, Cell) bool { return false })
		if standing.Rows[0].Warm[0].Carried || standing.Rows[0].Warm[1].Carried {
			t.Fatal("an empty selection demanded new serving measurements")
		}
		for _, against := range []string{"frozen", "rolling"} {
			check("an unreached listed model", []Record{frozen, standing}, nil, against+": served inference load-time regressed", "carried")
		}
	})

	// A row the run's list leaves out, or measures once, is read by no cycle again, so a cell of it too few readings judge
	// holds, as its carried readings are owed none; a chosen row's such cell, and a row the record lost, are still refused
	// (SQA-851: 66 cells of six such rows kept scorecard-20261214T200235Z from closing against itself).
	t.Run("a row no cycle reads again", func(t *testing.T) {
		for _, test := range []struct {
			name, want string
			mark       func(*Row)
			lost       bool
		}{
			{name: "an unchosen row", mark: func(row *Row) { row.Unchosen = true }},
			{name: "a row measured once", mark: func(row *Row) { row.MeasuredOnce = true }},
			{name: "a chosen row", mark: func(*Row) {}, want: "each fewer than the 5 that say what it holds"},
			{name: "an unchosen row the record lost", mark: func(row *Row) { row.Unchosen = true }, lost: true, want: "the record has no row for this model and task"},
		} {
			young, now := record("frozen", 100), record("young", 100)
			young.Rows[0].Lengths[0].Repeats = nil
			test.mark(&young.Rows[0])
			test.mark(&now.Rows[0])
			if test.lost {
				now.Rows[0].Model = testutil.ArtifactID(t, artifact.KindModel, "other")
			}
			err := (History{records: []Record{young, now}}).CheckCampaign("frozen", nil)
			switch {
			case test.want == "" && err != nil:
				t.Errorf("%s: the campaign does not close: %v", test.name, err)
			case test.want != "" && (err == nil || !strings.Contains(err.Error(), test.want)):
				t.Errorf("%s: the campaign closes or refuses with %v; want a refusal saying %q", test.name, err, test.want)
			}
		}
	})
}

// TestPairedQualityDeclineIsJudgedByItsCases holds a campaign's close (History.CheckCampaign) to judging a held-out
// quality's decline as a filed one is judged (Supported): by the cases its two readings answered, in the store the
// history is read from (ReadHistory). One model answers a suite of 40 cases into a real store; a shift of 8 cases right
// to wrong and 4 wrong to right holds, and 8 right to wrong with none back is refused, saying why the decline stands
// (SQA-849: Flash Next's mmlu-pro, 13 cases right to wrong against 9 back, filed nothing and had kept the campaign from
// closing).
func TestPairedQualityDeclineIsJudgedByItsCases(t *testing.T) {
	t.Parallel()
	_, store, model, read := pairedReadings(t)
	baseline, bothWays, eightLost := read("a", 0, 10), read("d", 4, 18), read("c", 0, 18)
	scored := func(quality Cell) Record {
		cells := map[metric.Name]Cell{metric.Quality: quality}
		for _, column := range metric.Columns {
			if _, read := cells[column]; !read {
				cells[column] = inapplicable("not measured in this fixture")
			}
		}
		return Record{Rows: []Row{{Model: model, Name: "paired", Task: recipe.TaskInference, Cells: cells}}}
	}
	for _, test := range []struct {
		name, want string
		now        Cell
	}{
		{"eight answered wrong and four right", "", bothWays},
		{"eight answered wrong", "the decline stands because 8 of the 40 cases both readings answered went from right to wrong and 0 from wrong to right", eightLost},
	} {
		t.Run(test.name, func(t *testing.T) {
			directory := t.TempDir()
			frozen := filepath.Base(testcheck.Must(Publish(directory, time.Unix(1, 0), scored(baseline)))(t))
			testcheck.Must(Publish(directory, time.Unix(2, 0), scored(test.now)))(t)
			err := testcheck.Must(ReadHistory(t.Context(), store, directory))(t).CheckCampaign(frozen, nil)
			switch {
			case test.want == "" && err != nil:
				t.Errorf("the campaign does not close: %v", err)
			case test.want != "" && (err == nil || !strings.Contains(err.Error(), "paired inference held-out-quality regressed") || !strings.Contains(err.Error(), test.want)):
				t.Errorf("the campaign closes or refuses with %v; want the decline refused, saying %q", err, test.want)
			}
		})
	}
}

// TestHistoricalReplayCannotCertifyMissingEvidence replays a campaign's close over history (History.CheckCampaign), the
// baseline against itself and a later record against it, and holds the replay to what the records can say. Modelled on
// scorecard-20261211T004147Z: a load published as the median of attempts its record does not name, and a first output
// with two readings, stay unknown against the baseline itself, each saying why, as they would against any record: a
// replay certifies no cell its evidence cannot judge. A host model's peak device memory, sampled at zero in every one of
// its seven readings, is judged and holds: a zero peak is a reading (peakMemoryCell), and the replay had counted none of
// them, leaving every host model's peak unknown for ever. A later record measured under another environment, and a
// held-out accuracy scored under another comparison authority, are unknown, never holding.
func TestHistoricalReplayCannotCertifyMissingEvidence(t *testing.T) {
	t.Parallel()
	served, host, scored := testutil.ArtifactID(t, artifact.KindModel, "replay-served"), testutil.ArtifactID(t, artifact.KindModel, "replay-host"), testutil.ArtifactID(t, artifact.KindModel, "replay-scored")
	before, after := testutil.ArtifactID(t, artifact.KindEvidence, "replay-environment"), testutil.ArtifactID(t, artifact.KindEvidence, "replay-library-aware")
	judge, recalibrated := testutil.ArtifactID(t, artifact.KindProfile, "replay-judge"), testutil.ArtifactID(t, artifact.KindProfile, "replay-recalibrated")
	// record is one publication: the served model's load, a median its record names no attempts of, and, from the record
	// before the baseline on, its first output of one attempt; the host model's peak, sampled at zero; and an accuracy.
	record := func(name string, index int, environment, authority artifact.ID) Record {
		attempt := func(measure string) artifact.ID { return testutil.ArtifactID(t, artifact.KindEvidence, name+measure) }
		servedRow := measuredFixture(served, map[metric.Name]Cell{metric.Load: {Value: float64(100 + index%2), Unit: "ms", Spread: 0.01, Source: attempt("load"), Environment: environment,
			Contract: Contract{Metric: "load phase", Origin: originServing}}})
		servedRow.Name = "unnamed"
		if index >= 5 {
			servedRow.Cells[metric.FirstOutput] = Cell{Value: 50, Unit: "ms", Source: attempt("first"), Environment: environment, Contract: Contract{Metric: "time to prefill", Origin: originServing}}
		}
		hostRow := measuredFixture(host, map[metric.Name]Cell{metric.PeakMemory: {Unit: "bytes", Label: "0 bytes: runs on the host", Source: attempt("peak"), Environment: environment,
			Contract: Contract{Metric: "peak device memory", Origin: originServing}}})
		hostRow.Name, hostRow.Task = "host", recipe.TaskForecast
		scoredRow := measuredFixture(scored, map[metric.Name]Cell{metric.Quality: {Value: 0.8, Direction: runrecord.DirectionMaximize, Source: attempt("answer"),
			Contract: Contract{Metric: "accuracy", Origin: originEvaluation, Suite: "choices", Protocol: "original", Comparison: authority}}})
		scoredRow.Name, scoredRow.Task = "scored", recipe.TaskVQA
		return Record{Name: name, Rows: []Row{servedRow, hostRow, scoredRow}}
	}
	var records []Record
	for index := range 6 {
		records = append(records, record(fmt.Sprint("earlier ", index), index, before, judge))
	}
	baseline := record("baseline", 6, before, judge)
	records = append(records, baseline)

	itself := (History{records: append(slices.Clone(records), baseline)}).CheckCampaign("baseline", nil)
	for _, want := range []string{
		"frozen: unnamed inference load-time unknown: the reference is a median of attempts its record does not name",
		"rolling: unnamed inference load-time unknown: the reference is a median of attempts its record does not name",
		"frozen: unnamed inference first-output unknown: 2 earlier readings on its contract and 0 attempts of its own, each fewer than the 5",
	} {
		if itself == nil || !strings.Contains(itself.Error(), want) {
			t.Errorf("the baseline replayed against itself = %v; want it to say %q", itself, want)
		}
	}
	if itself != nil && strings.Contains(itself.Error(), "host forecast peak-device-memory") {
		t.Errorf("the baseline replayed against itself = %v; want the host model's peak, seven readings of zero, judged and holding", itself)
	}

	later := (History{records: append(slices.Clone(records), record("later", 7, after, recalibrated))}).CheckCampaign("baseline", nil)
	for _, want := range []string{
		"frozen: unnamed inference load-time unknown: measured under environment",
		"frozen: host forecast peak-device-memory unknown: measured under environment",
		"frozen: scored vqa held-out-quality unknown: measured on another contract: the comparison authority is",
	} {
		if later == nil || !strings.Contains(later.Error(), want) {
			t.Errorf("a later record of another environment and judge = %v; want it to say %q", later, want)
		}
	}
}
