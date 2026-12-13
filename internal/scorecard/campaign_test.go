package scorecard

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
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
	// record is one publication of the served row: its load, its first output at a long prompt and its warm rate, each
	// a reading of its own with five equal attempts, and its held-out accuracy.
	record := func(name string, load float64) Record {
		timing := func(measure string, value float64) Cell {
			return Cell{Source: testutil.ArtifactID(t, artifact.KindEvidence, name+measure), Environment: environment,
				Contract: Contract{Metric: measure, Origin: originServing}, Value: value, Repeats: slices.Repeat([]float64{value}, fewestReadings)}
		}
		row := measuredFixture(model, map[metric.Name]Cell{metric.Load: timing("load", load)})
		row.Lengths = []Cell{timing(lengthFirstMetric(4096), 80)}
		row.Warm = []Cell{timing(warmRateMetric, 50)}
		row.Cells[metric.Quality] = Cell{Contract: Contract{Metric: "accuracy", Origin: originEvaluation, Suite: "choices", Protocol: "original",
			Comparison: testutil.ArtifactID(t, artifact.KindProfile, "judge")}, Source: testutil.ArtifactID(t, artifact.KindEvidence, name+"answer"),
			Direction: runrecord.DirectionMaximize, Value: 1}
		return Record{Name: name, Rows: []Row{row}}
	}
	check := func(why string, records []Record, targets map[string]float64, want, not string) {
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
	target := map[string]float64{key: 99}

	check("a baseline with nothing after it", []Record{set, frozen}, nil, "a record published after it", "")
	check("a load back at its target", []Record{set, frozen, record("restored", 99)}, target, "", "")
	check("a load short of its target", []Record{set, frozen, record("short", 100)}, target, key+" is open: its cell reads 100, not back at its restoration target 99", "frozen")
	check("a target nothing filed and no cell carries", []Record{set, frozen, record("restored", 99)}, map[string]float64{"scorecard-regressed-0123456789abcdef": 99},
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
			cell.Start = runrecord.LoadStartDropped
			row.Cells[metric.Load] = cell
		}},
		{"an accuracy scored under another protocol", "the protocol is", func(row *Row) {
			cell := row.Cells[metric.Quality]
			cell.Contract.Protocol = "changed"
			row.Cells[metric.Quality] = cell
		}},
		{"a long prompt lost", "first-output unknown: no current value", func(row *Row) { row.Lengths = nil }},
		{"a warm request lost", "throughput unknown: no current value", func(row *Row) { row.Warm = nil }},
		{"a stale row", "served inference is stale: changed recipe", func(row *Row) { row.Stale = "changed recipe" }},
		{"a carried reading", "throughput is carried", func(row *Row) { row.Warm[0].Carried = true }},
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
}
