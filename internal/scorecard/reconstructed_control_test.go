package scorecard

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestReconstructedControlsRequireMatchedAttempts holds a reconstructed control's attempts to its matched judgement
// alone: a live cell reads none of them. A control's run publishes, on the cell its targets were set on, its historical
// arm's attempts and its candidate's, each started from dropped files under the run's own drop, the candidate's at the
// very commit the cycle measured: read as the cell's newest run, they would set its reading, and a failed trial would
// count in its failure rate, as though a cycle had measured them. The record of the control, which depends on every
// attempt its trials handed off, sets each of them aside, failed or not, so the cell keeps the cycle's own reading; an
// attempt no such record depends on stays live. The record is written as its wire contract states it, by its schema.
func TestReconstructedControlsRequireMatchedAttempts(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "control-model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "control-environment")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "control-recipe")
	protocol := testutil.ArtifactID(t, artifact.KindEvidence, "control-protocol")
	if _, err := store.Commit(ctx, artifact.Batch{Key: "control/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: environment}, {ID: served}, {ID: protocol}}}); err != nil {
		t.Fatal(err)
	}
	cycle, historical := strings.Repeat("c", 40), strings.Repeat("a", 40)
	started := int64(0)
	// attempt commits one attempt of the cell, newer than every one before, by code: a success whose whole output took
	// so many milliseconds, its load one of them, from dropped files, or, given none, a failure.
	attempt := func(code string, took uint64) artifact.ID {
		t.Helper()
		started++
		observation := runrecord.ServingObservation{
			Model: model, Recipe: served, Environment: environment, Task: recipe.TaskImageGen, CodeCommit: code,
			Outcome: runrecord.OutcomeFailed, Failure: "device-lost", StartedUnixNS: started, MeasuredNS: uint64(time.Millisecond),
			LoadCache: runrecord.LoadCache{FileBytes: 1000}, Preset: media.Preset{Width: 8, Height: 8, Steps: 4, Sampler: "Euler"},
		}
		if took != 0 {
			observation.Outcome, observation.Failure, observation.MeasuredNS = runrecord.OutcomeSucceeded, "", took*uint64(time.Millisecond)
			observation.Phases = []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(time.Millisecond)}}
		}
		observation = testcheck.Must(runrecord.NewServingObservation(observation))(t)
		if _, err := store.Commit(ctx, testcheck.Must(observation.Batch("control/"+observation.ID.String()))(t)); err != nil {
			t.Fatal(err)
		}
		return observation.ID
	}
	// read is the cell's whole output and its count of failures, as the scorecard reads them now.
	read := func() (Cell, int) {
		t.Helper()
		summaries, err := servingByRecipe(ctx, store, onMachine{environment: true})
		if err != nil || summaries[served] == nil {
			t.Fatalf("the recipe's attempts read as %v (%v)", summaries[served], err)
		}
		return firstOutputCell(recipe.TaskImageGen, evaluation.BenchmarkSummary{}, false, summaries[served]), summaries[served].failures
	}

	live := []artifact.ID{attempt(cycle, 100), attempt(cycle, 100), attempt(cycle, 100)}
	if cell, failures := read(); cell.Value != 100 || failures != 0 {
		t.Fatalf("the cycle's run reads %v ms with %d failures, want 100 and none", cell.Value, failures)
	}
	type trial struct {
		Sequence int         `json:"sequence"`
		Arm      string      `json:"arm"`
		Cache    any         `json:"cache"`
		SetupNS  uint64      `json:"setup_ns"`
		Attempt  artifact.ID `json:"attempt"`
		WallNS   uint64      `json:"wall_ns"`
		Failure  string      `json:"failure,omitempty"`
	}
	var trials []trial
	var handed []artifact.ID
	for index := range 10 {
		arm, code, took := "control", historical, uint64(50)
		if index%2 == 1 {
			arm, code, took = "candidate", cycle, 900
		}
		failure := ""
		if index == 9 {
			took, failure = 0, "exit 1: device lost"
		}
		id := attempt(code, took)
		handed = append(handed, id)
		trials = append(trials, trial{Sequence: index + 1, Arm: arm, Cache: map[string]uint64{"file_bytes": 1000, "resident_bytes": 0}, SetupNS: 1, Attempt: id, WallNS: 1, Failure: failure})
	}
	if cell, failures := read(); cell.Value == 100 && failures == 0 {
		t.Fatalf("with the control's attempts live the cell reads %v ms with %d failures: the fixture's trials would not move it", cell.Value, failures)
	}
	data := testcheck.Must(json.Marshal(map[string]any{"version": 1, "protocol": protocol, "candidate": cycle,
		"builds": []map[string]any{{"arm": "control", "commit": historical, "setup_ns": 1}, {"arm": "candidate", "commit": cycle, "setup_ns": 1}}, "trials": trials}))(t)
	contract := artifact.DocumentContract{Kind: artifact.KindEvidence, MediaType: "application/vnd.overgo.restoration-control+json", Schema: "overgo/restoration-control/v1"}
	content := testcheck.Must(contract.ContentBytes(data))(t)
	batch := testcheck.Must(artifact.NewDocumentBatch("control/record", []artifact.Content{content},
		artifact.DependencyLineage(content.Descriptor.ID, append([]artifact.ID{protocol}, handed...)...), nil))(t)
	if _, err := store.Commit(ctx, batch); err != nil {
		t.Fatal(err)
	}

	cell, failures := read()
	if cell.Value != 100 || failures != 0 || !slices.Contains(live, cell.Source) {
		t.Fatalf("with the control's record published the cell reads %v ms from %s with %d failures, want the cycle's 100 ms from one of %v and no failure: a reconstructed control's attempts are judged against their protocol alone",
			cell.Value, cell.Source, failures, live)
	}
	for _, id := range append(slices.Clone(live), handed...) {
		aside, err := setAside(ctx, store, id)
		if want := slices.Contains(handed, id); err != nil || aside != want {
			t.Errorf("attempt %s set aside = %t (%v), want %t: the control's every attempt, failed or not, and no attempt of the cycle's", id, aside, err, want)
		}
	}
}
