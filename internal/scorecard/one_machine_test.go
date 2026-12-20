package scorecard

import (
	"maps"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/devicelibraries"
	"overgo/internal/evaluation"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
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

	// The readers keep only what this machine's environments hold, before each keeps its newest
	// (evaluation.TestTheNewestRecordIsThisMachines).
	if !environments.holds(host.ID) || !environments.holds(device.ID) || environments.holds(other.ID) || environments.holds(artifact.ID{}) {
		t.Error("the environments the readers keep are not this machine's alone")
	}

	directory := t.TempDir()
	testcheck.Must(Publish(directory, time.Date(2026, time.December, 8, 12, 0, 0, 0, time.UTC), Record{Commit: strings.Repeat("a", 40), Machine: machine}))(t)
	published := testcheck.Must(readRecords(directory))(t)
	if len(published) != 1 || published[0].Machine != machine {
		t.Fatalf("published %+v, want one record naming %s", published, machine)
	}
	if summary := published[0].HighlightsSummary(); !strings.Contains(summary, "measured on "+machine.String()+" alone") {
		t.Errorf("the README's summary reads %q, want it to name %s", summary, machine)
	}
}

// TestEachReadingNamesItsOwnDriver holds every reading a row keeps, its columns', its longer prompts' and those at a
// person's size, which a workflow reference judges, to the driver its own environment's record names (SQA-933): two
// readings of one row taken before and after this machine's driver moved each name theirs, whichever is read first, one
// whose work loaded no driver and one with no environment name none, and one whose environment the store does not hold
// is an error, never a reading of no driver.
func TestEachReadingNamesItsOwnDriver(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	taken := func(driver string) artifact.ID {
		t.Helper()
		environment := testcheck.Must(runrecord.CurrentEnvironment("cuda:0", "cuda"))(t)
		environment.Libraries = devicelibraries.Libraries{}
		if driver != "" {
			environment.Libraries = devicelibraries.Libraries{Driver: driver, CUDA: 13040, Numeric: []devicelibraries.NumericEnvironment{devicelibraries.Numeric(130800, 8, 9, 114)}}
		}
		environment = testcheck.Must(runrecord.NewEnvironment(environment))(t)
		testcheck.Must(store.Commit(ctx, testcheck.Must(environment.Batch("own-driver/"+environment.ID.String()))(t)))(t)
		return environment.ID
	}
	const earlier, now = "driver 615.78.08", "driver 620.85.02"
	before, after, none := taken(earlier), taken(now), taken("")
	row := Row{Cells: map[metric.Name]Cell{metric.Load: {Environment: before}, metric.Throughput: {Environment: after}, metric.Quality: {}},
		Lengths: []Cell{{Environment: after}, {Environment: before}}, Warm: []Cell{{Environment: before}, {Environment: after}, {Environment: none}}}
	testcheck.NoError(t, nameDrivers(ctx, store, []Row{row}))
	for name, pair := range map[string][2]string{
		"the load": {row.Cells[metric.Load].Driver, earlier}, "the throughput": {row.Cells[metric.Throughput].Driver, now}, "a cell with no environment": {row.Cells[metric.Quality].Driver, ""},
		"the first longer prompt": {row.Lengths[0].Driver, now}, "the second longer prompt": {row.Lengths[1].Driver, earlier},
		"the first reading at a person's size": {row.Warm[0].Driver, earlier}, "the second": {row.Warm[1].Driver, now}, "one that loaded no driver": {row.Warm[2].Driver, ""},
	} {
		if pair[0] != pair[1] {
			t.Errorf("%s names the driver %q; want its own, %q", name, pair[0], pair[1])
		}
	}
	unknown := testutil.ArtifactID(t, artifact.KindEvidence, "an environment the store does not hold")
	if err := nameDrivers(ctx, store, []Row{{Warm: []Cell{{Environment: unknown}}}}); err == nil {
		t.Error("a reading whose environment the store does not hold was read as one of no driver")
	}
}
