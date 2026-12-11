package scorecard

import (
	"fmt"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/media"
	"overgo/internal/recipe"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testutil"
)

// TestATimingAtAnotherRequestJudgesNoDecline holds a generated picture's timing to readings of the request it ran
// (preset-reference): Un-0's whole output at its 8 x 8 picture in 4 steps, about 31 ms, is no decline from readings of
// 2026-10-31 that recorded no request, about 13 ms, while a reading at the same request that doubles is one.
// SimpleDiffusion's peak memory and Un-0's clip were filed at 3a7b3877d as declines from such unrecorded readings.
func TestATimingAtAnotherRequestJudgesNoDecline(t *testing.T) {
	t.Parallel()
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "environment")
	model := testutil.ArtifactID(t, artifact.KindModel, "Un-0")
	contract := Contract{Metric: "time to the whole output", Origin: originServing}
	ran := media.Preset{Width: 8, Height: 8, Steps: 4, Sampler: "Kuramoto Euler"}
	record := func(name string, value float64, preset media.Preset) Record {
		return Record{Commit: name, Rows: []Row{{Model: model, Name: "Un-0", Task: recipe.TaskImageGen, Cells: map[metric.Name]Cell{
			metric.FirstOutput: {Value: value, Unit: "ms", Source: testutil.ArtifactID(t, artifact.KindEvidence, name), Environment: environment, Contract: contract, Preset: preset},
		}}}}
	}
	declines := func(records []Record) int {
		count := 0
		for _, pair := range records[len(records)-1].Pairs(*Reference(History{records: records})) {
			for _, comparison := range pair.Compare(metric.FirstOutput) {
				if comparison.Verdict == regressed {
					count++
				}
			}
		}
		return count
	}
	var unrecorded []Record
	for index, value := range []float64{12.3, 12.4, 13.8, 12.4, 12.5, 13.1} {
		unrecorded = append(unrecorded, record(fmt.Sprint("unrecorded ", index), value, media.Preset{}))
	}
	if got := declines(append(unrecorded, record("at the preset", 30.9, ran))); got != 0 {
		t.Errorf("a reading at its recorded request is filed as %d declines from readings that recorded none", got)
	}
	var same []Record
	for index, value := range []float64{30.1, 30.9, 31.2, 30.4, 30.7, 31.0} {
		same = append(same, record(fmt.Sprint("at the preset ", index), value, ran))
	}
	if got := declines(append(same, record("doubled", 62, ran))); got != 1 {
		t.Errorf("a reading at the same request that doubled is filed as %d declines; want 1", got)
	}
}
