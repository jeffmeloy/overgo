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

// TestEveryAllowanceIsDerivedForItsColumn holds what each column's cell is allowed to what its own readings say of it, or
// to a rule its column names, and never to another cell's readings or to how many digits the scorecard prints. Each
// published record is judged against the records before it, as a measurement cycle judges its record.
//
// A timing whose five readings repeat is allowed nothing: a load time 0.4 ms slower than 1000 ms, a first output 0.04 ms
// slower than 100 and a throughput 0.004 tok/s slower than 50 are declines, which the scorecard's four printed digits had
// hidden. A young timing borrows no share of its column's: after two readings of 1000 ms, 1500 ms is Unknown beside a judged
// cell whose readings allow it 8% of its value, the share whose declines its own five readings later allowed 17 times in 20.
//
// A peak memory that read 5650920832 bytes five times and then 508 more, as Qwen2.5-0.5B's did, is a decline allowed 0,
// and is not restored at those 508 bytes. A young peak memory borrows nothing either, its column's share being zero:
// Qwen3.5-4B's peaks at 4096 and 16384 tokens read quiet three times and then beside other work, and read quiet again in
// scorecard-20261211T004147Z, are Unknown, where the 500000 and 5000000 bytes the printed digits allowed filed them. A peak
// memory whose readings step by megabytes is allowed eight times its median step.
//
// A held-out quality is allowed what its float32 logits state: an accuracy 1e-5 lower is a decline the printed digits had
// hidden, and Carbon-500M's DNA perplexity 910.3211336 read again as 910.3211401 is none. A count of setup steps allows
// nothing, and a failed share is judged by its attempts. Every column of the scorecard is one of these.
func TestEveryAllowanceIsDerivedForItsColumn(t *testing.T) {
	t.Parallel()
	model, peer := testutil.ArtifactID(t, artifact.KindModel, "allowed-model"), testutil.ArtifactID(t, artifact.KindModel, "allowed-peer")
	here := testutil.ArtifactID(t, artifact.KindEvidence, "allowed-here")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "allowed-recipe")
	comparison := testutil.ArtifactID(t, artifact.KindProfile, "allowed-comparison")
	serving := func(name string) Contract { return Contract{Metric: name, Origin: originServing, Scope: served} }
	// series is one record per value, each the model's reading of column under the environment, beside the peer's reading
	// where peers holds one.
	series := func(column metric.Name, contract Contract, environment artifact.ID, values []float64, peers []float64) []Record {
		var records []Record
		for index, value := range values {
			record := Record{Commit: fmt.Sprint("reading ", index), Rows: []Row{measuredFixture(model, map[metric.Name]Cell{
				column: {Value: value, Contract: contract, Environment: environment},
			})}}
			if index < len(peers) {
				peerRow := measuredFixture(peer, map[metric.Name]Cell{column: {Value: peers[index], Contract: contract, Environment: environment}})
				peerRow.Name = "peer"
				record.Rows = append(record.Rows, peerRow)
			}
			records = append(records, record)
		}
		return records
	}
	// judged is how the model's cell of column in the newest record compares with what the records before it give.
	judged := func(column metric.Name, records []Record) (Verdict, string) {
		newest := records[len(records)-1]
		for _, pair := range newest.Pairs(*Reference(History{records: records})) {
			if pair.After != nil && pair.After.Model == model {
				for _, compared := range pair.Compare(column) {
					return compared.Verdict, compared.Why
				}
			}
		}
		return holding, ""
	}
	repeat := func(value float64) []float64 { return slices.Repeat([]float64{value}, fewestReadings) }
	moving := []float64{100, 101, 99, 100, 101, 100}
	const quiet4096, contended4096, quiet16384, contended16384, steadyPeak = 9905024640, 9762234880, 11083541760, 11022672384, 5000000000

	covered := map[metric.Name]bool{}
	for _, test := range []struct {
		name    string
		column  metric.Name
		records []Record
		want    Verdict
		why     string
	}{
		{"a load time 0.4 ms slower than five readings of 1000 ms", metric.Load,
			series(metric.Load, serving("load"), here, append(repeat(1000), 1000.4), nil), regressed, "allowed 0;"},
		{"a first output 0.04 ms slower than five readings of 100 ms", metric.FirstOutput,
			series(metric.FirstOutput, serving("time to prefill"), here, append(repeat(100), 100.04), nil), regressed, "allowed 0;"},
		{"a throughput 0.004 tok/s slower than five readings of 50", metric.Throughput,
			series(metric.Throughput, serving("decode rate"), here, append(repeat(50), 49.996), nil), regressed, "allowed 0;"},
		{"a young load time beside a judged cell of its column", metric.Load,
			series(metric.Load, serving("load"), here, []float64{0, 0, 0, 0, 1000, 1000, 1500}, moving), Unknown, "2 earlier readings"},
		{"a peak memory 508 bytes above five readings that repeat", metric.PeakMemory,
			series(metric.PeakMemory, serving("peak device memory"), here, append(repeat(5650920832), 5650921340), nil), regressed, "+508, +0.0%, allowed 0;"},
		{"a peak memory at 4096 tokens read quiet after a newest reading beside other work", metric.PeakMemory,
			series(metric.PeakMemory, serving("peak device memory, 4096"), here, []float64{0, quiet4096, quiet4096, quiet4096, contended4096, quiet4096}, repeat(steadyPeak)), Unknown, "4 earlier readings"},
		{"a peak memory at 16384 tokens read quiet after a newest reading beside other work", metric.PeakMemory,
			series(metric.PeakMemory, serving("peak device memory, 16384"), here, []float64{0, quiet16384, quiet16384, quiet16384, contended16384, quiet16384}, repeat(steadyPeak)), Unknown, "4 earlier readings"},
		{"a peak memory within eight of the megabyte steps its readings make", metric.PeakMemory,
			series(metric.PeakMemory, serving("peak device memory"), here, []float64{27011693312, 27015888128, 27016323840, 27013561088, 27012845056, 27020000000}, nil), holding, ""},
		{"an accuracy 1e-5 lower", metric.Quality,
			series(metric.Quality, Contract{Metric: "accuracy", Origin: originEvaluation, Suite: "store/mmlu-pro", Comparison: comparison}, here, []float64{0.2855, 0.28549}, nil), regressed, "allowed 2.98"},
		{"Carbon-500M's DNA perplexity read again", metric.Quality,
			series(metric.Quality, Contract{Metric: "perplexity", Origin: originEvaluation, Suite: "store/dna", Comparison: comparison}, here, []float64{910.3211336361902, 910.3211401459798}, nil), holding, ""},
		{"one setup step more", metric.SetupSteps,
			series(metric.SetupSteps, Contract{Metric: "transitions", Origin: originLifecycle}, artifact.ID{}, []float64{3, 4}, nil), regressed, "allowed 0;"},
	} {
		covered[test.column] = true
		if test.column == metric.Quality {
			for index := range test.records {
				cell := test.records[index].Rows[0].Cells[metric.Quality]
				cell.Direction = map[string]runrecord.Direction{"accuracy": runrecord.DirectionMaximize, "perplexity": runrecord.DirectionMinimize}[cell.Contract.Metric]
				test.records[index].Rows[0].Cells[metric.Quality] = cell
			}
		}
		// A zero is no reading: it stands for a record that had not read the cell yet.
		for index := range test.records {
			if cell := test.records[index].Rows[0].Cells[test.column]; cell.Value == 0 && cell.Contract.Origin == originServing {
				test.records[index].Rows[0].Cells[test.column] = gap("not read yet")
			}
		}
		if verdict, why := judged(test.column, test.records); verdict != test.want || !strings.Contains(why, test.why) {
			t.Errorf("%s: %q (%s), want %q saying %q", test.name, verdict, why, test.want, test.why)
		}
	}

	// A decline is restored at its target, and not at the bytes or the printed digit beyond it.
	peaks := series(metric.PeakMemory, serving("peak device memory"), here, append(repeat(5650920832), 5650921340), nil)
	declined := peaks[len(peaks)-1].Rows[0]
	key := regressionKey(declined, metric.PeakMemory, declined.Cells[metric.PeakMemory])
	if err := (History{records: peaks}).Restored([]Row{declined}, map[string]Target{key: {Value: 5650920832}}); err == nil || !strings.Contains(err.Error(), "not back at its restoration target") {
		t.Errorf("a peak memory 508 bytes above its target = %v, want it open, not back at its target", err)
	}

	// A failed share is judged by the attempts it counts.
	failed := func(failures, attempts int) Cell {
		return Cell{Value: float64(failures) / float64(attempts), Attempts: attempts, Contract: Contract{Metric: "failed share", Origin: originServing}}
	}
	covered[metric.Failures] = true
	if verdict, why := holds(metric.Failures, failed(1, 100), failed(3, 100)); verdict != regressed {
		t.Errorf("three failures in a hundred against one = %q (%s), want %q", verdict, why, regressed)
	}
	for _, column := range metric.Columns {
		if !covered[column] {
			t.Errorf("the %s column's allowance is held by no case here", column)
		}
	}
}
