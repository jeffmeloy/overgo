package scorecard

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestALoadReadingIsJudgedAgainstReadingsTimedItsWay holds a load's reading to the population of loads that started
// from the page-cache state its own did (load-from-dropped-files): 12 of 17 regressed rows of 2026-12-12 traced to
// what an earlier cell had left cached, which no record named, and a primed load reads half an evicted one's time. Its
// state is read from its attempts' own record (runrecord.LoadCache), and a reading whose attempts record none, every
// reading stored before attempts recorded one, is of a state nobody knows and joins no recorded one.
//
// Six readings of a legacy load near 100 ms and five of loads from dropped files near 200 ms stand side by side: the
// reference of the newest recorded reading reads the five alone, so a reading of 203 ms holds, where the eleven had
// set the reference at 100 ms and filed it as a decline. A first reading from dropped files after six legacy ones is
// Unknown, not a decline: no reading of its population judges it. Records holding both still publish and read back,
// each reading with its own state. And the attempts a reading is the median of, which judge a cell its records are too
// few for (Cell.Repeats), are those whose loads started as its own did: an attempt from dropped files after five legacy
// ones holds one attempt of its own, which judges nothing, so a run measures it again (OwnAttempts).
func TestALoadReadingIsJudgedAgainstReadingsTimedItsWay(t *testing.T) {
	t.Parallel()
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "load start environment")
	contract := Contract{Metric: "load phase", Origin: originServing, Scope: testutil.ArtifactID(t, artifact.KindRecipe, "load start recipe")}
	row := Row{Model: testutil.ArtifactID(t, artifact.KindModel, "load start model"), Name: "load start", Task: recipe.TaskImageGen}
	sources := 0
	// record is a record whose row's load reads value, from dropped files where dropped says so, and states why each
	// other column holds no reading, as a published record must.
	record := func(value float64, dropped bool) Record {
		sources++
		cell := Cell{Value: value, Unit: "ms", Source: testutil.ArtifactID(t, artifact.KindEvidence, fmt.Sprintf("load start attempt %d", sources)),
			Environment: environment, Contract: contract}
		if dropped {
			testcheck.NoError(t, json.Unmarshal([]byte(`{"start":"dropped"}`), &cell))
		}
		held := row
		held.Cells = map[metric.Name]Cell{metric.Load: cell}
		for _, column := range metric.Columns {
			if column != metric.Load {
				held.Cells[column] = gap("not read by this test")
			}
		}
		return Record{Rows: []Row{held}}
	}
	legacy := []float64{100, 101, 99, 100, 102, 100}
	var records []Record
	for _, value := range legacy {
		records = append(records, record(value, false))
	}
	declines := func(history History) []Gap {
		newest := history.records[len(history.records)-1]
		return slices.DeleteFunc(newest.Gaps(Reference(history)), func(gap Gap) bool { return gap.Kind != metric.Regressed })
	}

	first := History{records: append(slices.Clone(records), record(203, true))}
	reference := Reference(first)
	pair := first.records[len(first.records)-1].Pairs(*reference)[0]
	if compared := pair.Compare(metric.Load); len(compared) != 1 || compared[0].Verdict != Unknown {
		t.Errorf("the first load from dropped files after legacy ones compares %+v; want Unknown, no reading of its population judging it", compared)
	}
	if filed := declines(first); len(filed) != 0 {
		t.Errorf("the first load from dropped files after legacy ones files %+v; want no decline across populations", filed)
	}

	for _, value := range []float64{200, 202, 198, 201, 199} {
		records = append(records, record(value, true))
	}
	side := History{records: append(slices.Clone(records), record(203, true))}
	if judged := Reference(side).Rows[0].Cells[metric.Load]; judged.Value < 198 || judged.unjudged != "" {
		t.Errorf("the reference of a load from dropped files holds %v (%s); want the level of the five readings from dropped files, 199, the legacy ones at 100 read by none", judged.Value, judged.unjudged)
	}
	if filed := declines(side); len(filed) != 0 {
		t.Errorf("a load of 203 ms from dropped files beside five from dropped files near 200 ms files %+v; want none", filed)
	}

	directory := t.TempDir()
	published := time.Date(2026, 12, 12, 0, 0, 0, 0, time.UTC)
	for index, one := range []Record{records[0], records[len(records)-1]} {
		testcheck.Must(Publish(directory, published.Add(time.Duration(index)*time.Second), one))(t)
	}
	read := testcheck.Must(readRecords(directory))(t)
	var stated []bool
	for _, one := range read {
		stated = append(stated, bytes.Contains(testcheck.Must(json.Marshal(one.Rows[0].Cells[metric.Load]))(t), []byte(`"start":"dropped"`)))
	}
	if !slices.Equal(stated, []bool{false, true}) {
		t.Errorf("records of a legacy load and one from dropped files read back stating a start %v; want the second alone", stated)
	}

	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	machine := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	served := testutil.ArtifactID(t, artifact.KindRecipe, "load start served")
	testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "load-start/authorities", Artifacts: []artifact.Descriptor{{ID: row.Model}, {ID: served}}}))(t)
	testcheck.Must(store.Commit(ctx, testcheck.Must(machine.Batch("load-start/environment"))(t)))(t)
	commit := strings.Repeat("a", 40)
	for index := range len(legacy) {
		observation := runrecord.ServingObservation{
			Model: row.Model, Recipe: served, Environment: machine.ID, Task: recipe.TaskImageGen, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: int64(index + 1), MeasuredNS: uint64(time.Second), CodeCommit: commit,
			Phases: []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Second)}},
		}
		if index == len(legacy)-1 {
			testcheck.NoError(t, json.Unmarshal([]byte(`{"load_cache":{"file_bytes":4096,"resident_bytes":0}}`), &observation))
		}
		testcheck.Must(runrecord.PublishServingObservation(ctx, store, observation))(t)
	}
	testcheck.NoError(t, store.Refresh(ctx))
	if own := testcheck.Must(OwnAttempts(ctx, store))(t)(served, false); own.Readings != 1 || own.Judged {
		t.Errorf("a load from dropped files after five legacy ones holds %d attempts of its own, judged %t; want one, which judges nothing", own.Readings, own.Judged)
	}
	summaries := testcheck.Must(servingByRecipe(ctx, store, onMachine{machine.ID: true}))(t)
	load := loadCell(evaluation.BenchmarkSummary{}, false, summaries[served])
	if !bytes.Contains(testcheck.Must(json.Marshal(load))(t), []byte(`"start":"dropped"`)) || len(load.Repeats) != 1 {
		t.Errorf("the load cell of a load from dropped files after five legacy ones is %+v; want it read from dropped files, of its one attempt", load)
	}
}
