package scorecard

import (
	"encoding/json"
	"fmt"
	"slices"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
)

// TestAFillingResidencyIsJudgedWithoutItsExperts follows a measured peak through publication, judgement and restoration.
func TestAFillingResidencyIsJudgedWithoutItsExperts(t *testing.T) {
	t.Parallel()
	type peak struct{ raw, working uint64 }
	record := func(readings ...peak) Record {
		t.Helper()
		var attempts []runrecord.ServingObservation
		for _, reading := range readings {
			var sample runrecord.ServingHardwareSample
			testcheck.NoError(t, json.Unmarshal([]byte(fmt.Sprintf(`{"stage":"finish","device_peak_bytes":%d,"device_current_bytes":80,"device_expert_bytes":70,"device_peak_without_filling_experts":%d}`, reading.raw, reading.working)), &sample))
			attempts = append(attempts, runrecord.ServingObservation{MeasuredNS: uint64(time.Second), Hardware: []runrecord.ServingHardwareSample{sample},
				Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Millisecond)}}})
		}
		model, summary := servedAttempts(t, attempts)
		cell := peakMemoryCell(evaluation.BenchmarkSummary{}, false, summary)
		if cell.Value != float64(readings[len(readings)-1].raw) {
			t.Fatalf("published peak = %v, want the raw bytes", cell.Value)
		}
		var published Cell
		testcheck.NoError(t, json.Unmarshal(testcheck.Must(json.Marshal(cell))(t), &published))
		return Record{Rows: []Row{measuredFixture(model, map[metric.Name]Cell{metric.PeakMemory: published})}}
	}
	compare := func(before, after Record) []Comparison {
		t.Helper()
		ref := Reference(History{records: []Record{before, after}})
		return after.Pairs(*ref)[0].Compare(metric.PeakMemory)
	}
	// Different slot counts spread the raw peak. The independent peak stayed flat.
	base := record(peak{90, 30}, peak{110, 30}, peak{100, 30}, peak{120, 30}, peak{100, 30})
	smaller := record(peak{500, 29})
	if got := compare(base, smaller); len(got) != 0 {
		t.Fatalf("more slots with fewer working bytes filed a decline: %+v", got)
	}
	larger := record(peak{95, 31})
	got := compare(base, larger)
	if len(got) != 1 || got[0].Verdict != regressed || got[0].Then.Value != 30 || got[0].Now.Value != 31 {
		t.Fatalf("a real buffer increase with fewer slots gave %+v, want 30 to 31", got)
	}
	// Distinct publications with one attempt each form a level without borrowing a legacy reading.
	var earlier []Record
	for _, raw := range []uint64{105, 109, 101, 111, 106} {
		earlier = append(earlier, record(peak{raw, 30}))
	}
	earlier = append(earlier, record(peak{100, 0}), record(peak{130, 35}))
	records := History{records: append(slices.Clone(earlier), larger)}
	if got := larger.Pairs(*Reference(records))[0].Compare(metric.PeakMemory); len(got) != 1 || got[0].Then.Value != 30 || got[0].Verdict != regressed {
		t.Fatalf("rolling reference lost its working level: %+v", got)
	}
	frozen := Earlier(records)
	frozen.judge(earlier, true)
	if got := larger.Pairs(*frozen)[0].Compare(metric.PeakMemory); len(got) != 0 {
		t.Fatalf("frozen reference moved from its published working peak: %+v", got)
	}
	if moves := Moves(History{records: []Record{base, smaller}}); len(moves) != 1 || moves[0].Before != 30 || moves[0].After != 29 {
		t.Fatalf("moves disagree with the comparison: %+v", moves)
	}
	key := regressionKey(larger.Rows[0], metric.PeakMemory, larger.Rows[0].Cells[metric.PeakMemory])
	larger.Name, larger.Digest = "filed", "digest"
	history := History{records: []Record{base, larger}}
	targets := map[string]Target{key: {Value: 30, Record: larger.Name, Digest: larger.Digest}}
	testcheck.NoError(t, history.Restored(smaller.Rows, targets))
	if history.Restored(larger.Rows, targets) == nil || history.Restored(record(peak{100, 0}).Rows, targets) == nil {
		t.Fatal("restored without a working peak back at its target")
	}
	legacy := record(slices.Repeat([]peak{{100, 0}}, fewestReadings)...)
	filling := record(slices.Repeat([]peak{{100, 30}}, fewestReadings)...)
	for _, pair := range [][2]Record{{legacy, smaller}, {filling, record(peak{110, 0})}} {
		if got := compare(pair[0], pair[1]); len(got) != 1 || got[0].Verdict != regressed || got[0].Then.Value != 100 {
			t.Fatalf("one side lacks a filling peak, want the raw comparison, got %+v", got)
		}
	}
	mixed := record(peak{100, 0}, peak{100, 30}, peak{100, 30}, peak{100, 30}, peak{100, 30})
	if got := compare(mixed, larger); len(got) != 1 || got[0].Verdict != Unknown {
		t.Fatalf("four adjusted attempts borrowed a fifth raw reading: %+v", got)
	}
	aside := record(peak{100, 30}, peak{100, 30}, peak{100, 30}, peak{100, 30}, peak{100, 30}, peak{100, 50})
	cell := aside.Rows[0].Cells[metric.PeakMemory]
	aside.Rows[0].Cells[metric.PeakMemory] = testcheck.Must(cell.withoutAside(metric.PeakMemory, func(id artifact.ID) (bool, error) { return id == cell.Source, nil }))(t)
	if got := compare(aside, larger); len(got) != 1 || got[0].Then.Value != 30 || got[0].Verdict != regressed {
		t.Fatalf("set-aside peak still judged: %+v", got)
	}
}
