package scorecard

import (
	"maps"
	"slices"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestAScorecardReadsOneMachinesReadings holds linux-baseline/one-environment: a scorecard is read from the readings
// its own machine took, under any device or backend there, and from no other machine's. scorecard-20261204T142017Z
// carried 57 cells measured on Windows beside 176 taken on Linux, so a Linux regression could hide behind a Windows
// number. A recipe measured here and then, newer, on another machine reads the attempt taken here; a benchmark and an
// evaluation another machine took, or one whose environment is unnamed, stand in no cell; and a published record, and
// the README written from it, name the machine its readings were taken on.
func TestAScorecardReadsOneMachinesReadings(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	machine := testcheck.Must(runrecord.ThisMachine())(t)
	host := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	device := testcheck.Must(runrecord.CurrentEnvironment("cuda:0", "cuda"))(t)
	other := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{
		Version: artifact.InitialDocumentVersion, Host: machine.Host + "-elsewhere", OS: "windows", Arch: machine.Arch, Device: "cpu", Backend: "host", Driver: "process",
	}))(t)
	model := testutil.ArtifactID(t, artifact.KindModel, "one-machine-model")
	served := testutil.ArtifactID(t, artifact.KindRecipe, "one-machine-recipe")
	if _, err := store.Commit(ctx, artifact.Batch{Key: "one-machine/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: served}}}); err != nil {
		t.Fatal(err)
	}
	for _, environment := range []runrecord.Environment{host, device, other} {
		if _, err := store.Commit(ctx, testcheck.Must(environment.Batch("one-machine/"+environment.ID.String()))(t)); err != nil {
			t.Fatal(err)
		}
	}
	environments := testcheck.Must(environmentsOf(ctx, store, machine))(t)
	if want := (onMachine{host.ID: true, device.ID: true}); !maps.Equal(environments, want) {
		t.Fatalf("the environments of %s = %v, want its two, %s and %s, and not %s", machine, environments, host.ID, device.ID, other.ID)
	}

	attempt := func(environment artifact.ID, started int64, loadMS float64) artifact.ID {
		t.Helper()
		observation := testcheck.Must(runrecord.NewServingObservation(runrecord.ServingObservation{
			Model: model, Recipe: served, Environment: environment, Task: recipe.TaskInference, Outcome: runrecord.OutcomeSucceeded,
			StartedUnixNS: started, MeasuredNS: uint64(2 * loadMS * float64(time.Millisecond)),
			Usage:    runrecord.ServingUsage{InputTokens: 1, OutputTokens: 1},
			Phases:   []runrecord.PhaseMetric{{Phase: runrecord.PhaseLoad, DurationNS: uint64(loadMS * float64(time.Millisecond))}},
			Hardware: []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: uint64(time.Millisecond)}},
		}))(t)
		if _, err := store.Commit(ctx, testcheck.Must(observation.Batch("one-machine/"+observation.ID.String()))(t)); err != nil {
			t.Fatal(err)
		}
		return observation.ID
	}
	here := attempt(host.ID, 1, 900)
	attempt(other.ID, 2, 300)
	load := loadCell(evaluation.BenchmarkSummary{}, false, testcheck.Must(servingByRecipe(ctx, store, environments))(t)[served])
	if load.Value != 900 || load.Source != here || load.Environment != host.ID {
		t.Errorf("a load of 900 ms here, then 300 ms on another machine, reads %v from %s under %s; want the 900 ms from %s under %s", load.Value, load.Source, load.Environment, here, host.ID)
	}

	index := environments.evidence(evaluation.EvidenceIndex{
		BenchmarksByLocation: map[string]evaluation.BenchmarkSummary{
			"here.gguf": {Environment: device.ID}, "there.gguf": {Environment: other.ID}, "unnamed.gguf": {},
		},
		EvaluationsByRecipe: map[artifact.ID][]evaluation.EvalSummary{
			served: {{Suite: "there", Environment: other.ID}, {Suite: "here", Environment: host.ID}, {Suite: "unnamed"}},
		},
	})
	if locations := slices.Sorted(maps.Keys(index.BenchmarksByLocation)); !slices.Equal(locations, []string{"here.gguf"}) {
		t.Errorf("benchmarks kept at %v, want here.gguf's alone", locations)
	}
	if evaluations := index.EvaluationsByRecipe[served]; len(evaluations) != 1 || evaluations[0].Suite != "here" {
		t.Errorf("evaluations kept %+v, want the one taken here", evaluations)
	}

	directory := t.TempDir()
	testcheck.Must(Publish(directory, time.Date(2026, time.December, 8, 12, 0, 0, 0, time.UTC), Record{Commit: strings.Repeat("a", 40), Machine: machine}))(t)
	published := testcheck.Must(Records(directory))(t)
	if len(published) != 1 || published[0].Machine != machine {
		t.Fatalf("published %+v, want one record naming %s", published, machine)
	}
	if summary := published[0].HighlightsSummary(); !strings.Contains(summary, "measured on "+machine.String()+" alone") {
		t.Errorf("the README's summary reads %q, want it to name %s", summary, machine)
	}
}
